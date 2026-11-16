"""
train.py — Train the LatentPredictor on cached V-JEPA latents
==============================================================
Protocol:
    - Splits are log-disjoint (src/splits.py): train logs for gradient updates,
      an inner-validation log for checkpoint selection, and the official
      held-out scenes as test (never touched here; see eval_test.py).
    - Checkpoint selection uses inner-validation R² (relative to the
      training-set centroid).
    - Validation metrics are computed over the full inner-val set at once.
    - Each seed writes to its own run directory: results/runs/seed_<seed>/.

Modelling options (all off by default, which reproduces the original model):
    --context_len K   feed the K most recent non-overlapping clips
    --pooling grid    predict a grid × grid map of spatial tokens (needs a grid cache)
    --standardize     train on per-dimension standardized latents
    --use_ego_motion  add past ego displacement (odometry) as an input token

Outputs (in the run directory):
    best_model.pt / last_model.pt   predictor weights + predictor_config + data_config + cache path
    training_log.csv                per-epoch train and val metrics
    tb/                             TensorBoard logs
"""

import argparse
import csv
import os
import shutil
import sys
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.cache import get_or_build_cache, latent_stats, prepare_split
from src.common import default_cache_path, default_run_dir, get_device, get_git_revision_hash, set_seed
from src.config import DataConfig, PredictorConfig
from src.metrics import centered_cosine_similarity, effective_rank, normalized_l2_error, r2_score_latent
from src.model import (
    StandardizedPredictor,
    build_predictor,
    predictor_checkpoint_payload,
    to_vector,
    unwrap_predictor,
)
from src.regularizer import SigReg
from src.splits import get_splits, split_masks

CSV_FIELDS = [
    "epoch", "train_loss", "val_loss", "train_cos", "val_cos",
    "val_centered_rho", "val_r2", "val_rank", "val_nle",
    "loss_pred", "loss_var", "loss_cov", "lr", "time_s",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_loader(split, batch_size: int, shuffle: bool, drop_last: bool) -> DataLoader:
    dataset = TensorDataset(split.x, split.z_future, split.ego_past)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def prediction_loss(model: nn.Module, z_pred: torch.Tensor, z_true: torch.Tensor) -> torch.Tensor:
    """MSE in the space the predictor operates in (standardized when --standardize)."""
    if isinstance(model, StandardizedPredictor):
        return F.mse_loss(model.standardize(z_pred), model.standardize(z_true))
    return F.mse_loss(z_pred, z_true)


def save_checkpoint(path, model, cfg, epoch, metrics, run_info, optimizer=None, scheduler=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        **predictor_checkpoint_payload(model, cfg),
        **run_info,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, path)


def init_csv_log(path: str, resume: bool = False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if resume and os.path.exists(path):
        print(f"[Log] Resuming from existing CSV log: {path}")
        return
    if os.path.exists(path) and os.path.getsize(path) > 0:
        backup_path = path.replace(".csv", f"_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        shutil.copy2(path, backup_path)
        print(f"[Log] Archived previous log to: {backup_path}")
    with open(path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def append_csv_log(path: str, row: dict):
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)


# ---------------------------------------------------------------------------
# Epoch routines
# ---------------------------------------------------------------------------
def run_train_epoch(model, loader, optimizer, reg, device, lambda_pred) -> dict:
    model.train()
    sums = {"loss_total": 0.0, "loss_pred": 0.0, "loss_var": 0.0, "loss_cov": 0.0, "raw_cos": 0.0}
    n_batches = 0

    for x_b, z_future_b, ego_b in loader:
        x_b, z_future_b, ego_b = x_b.to(device), z_future_b.to(device), ego_b.to(device)

        z_pred = model(x_b, ego_b)
        loss_pred = prediction_loss(model, z_pred, z_future_b)
        # Regularizer acts only on the trainable predictions, never on the frozen targets
        loss_var, loss_cov = reg(to_vector(z_pred))
        loss_total = lambda_pred * loss_pred + loss_var + loss_cov

        optimizer.zero_grad()
        loss_total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        raw_cos = F.cosine_similarity(to_vector(z_pred.detach()), to_vector(z_future_b), dim=1).mean().item()
        sums["loss_total"] += loss_total.item()
        sums["loss_pred"] += loss_pred.item()
        sums["loss_var"] += loss_var.item()
        sums["loss_cov"] += loss_cov.item()
        sums["raw_cos"] += raw_cos
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate_validation(model, loader, mu_train, device) -> dict:
    """Metrics over the whole validation set at once (no per-batch averaging)."""
    model.eval()
    preds, targets = [], []
    loss_sum, n = 0.0, 0
    for x_b, z_future_b, ego_b in loader:
        x_b, z_future_b, ego_b = x_b.to(device), z_future_b.to(device), ego_b.to(device)
        z_pred = model(x_b, ego_b)
        loss_sum += prediction_loss(model, z_pred, z_future_b).item() * x_b.shape[0]
        n += x_b.shape[0]
        preds.append(to_vector(z_pred).cpu())
        targets.append(to_vector(z_future_b).cpu())

    z_pred_all, z_future_all = torch.cat(preds), torch.cat(targets)
    mu = mu_train.cpu()
    return {
        "val_loss": loss_sum / n,
        "raw_cos": F.cosine_similarity(z_pred_all, z_future_all, dim=1).mean().item(),
        "centered_rho": centered_cosine_similarity(z_pred_all, z_future_all, mu=mu),
        "r2_score": r2_score_latent(z_pred_all, z_future_all, mu=mu),
        "effective_rank": effective_rank(z_pred_all),
        "norm_l2_error": normalized_l2_error(z_pred_all, z_future_all),
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def train(args):
    set_seed(args.seed)
    device = get_device()

    data_cfg = DataConfig(
        version=args.version,
        data_root=os.path.abspath(args.data_root),
        clip_len=args.clip_len,
        step=args.step,
        use_sweeps=args.use_sweeps,
        target_hz=args.target_hz,
    )
    pred_cfg = PredictorConfig(
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        max_seq_len=max(16, args.context_len),
        pooling=args.pooling,
        grid=args.grid,
        context_len=args.context_len,
        use_ego_motion=args.use_ego_motion,
        standardize=args.standardize,
    )
    cache_path = os.path.abspath(args.cache_path or default_cache_path(data_cfg, pred_cfg.pooling, pred_cfg.grid))
    out_dir = args.out_dir or default_run_dir(args.seed)

    print(f"\n{'='*75}")
    print("  LatentDrive — Predictor Training (log-disjoint train / inner-val)")
    print(f"{'='*75}")
    print(f"  Device      : {device} | Seed: {args.seed} | Run dir: {out_dir}")
    print(f"  Data        : {data_cfg}")
    print(f"  Predictor   : {pred_cfg}")
    print(f"  Optimiser   : epochs={args.epochs} batch={args.batch_size} lr={args.lr} wd={args.weight_decay}")
    print(f"  Regularizer : SigReg(target_std={args.target_std}, α={args.alpha_var}, β={args.beta_cov})")

    # 1. Latents
    cache = get_or_build_cache(cache_path, data_cfg, pred_cfg.pooling, pred_cfg.grid, args.encoder_ckpt, device)
    print(f"  [Cache] {len(cache['scene_names'])} pairs | dt={cache['dt']:.4f}s | "
          f"lookahead={cache['dt'] * cache['clip_len']:.2f}s | z={tuple(cache['z_past'].shape)}")

    # 2. Log-disjoint splits
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=data_cfg.version, dataroot=data_cfg.data_root, verbose=False)
    split_info = get_splits(nusc, data_cfg.version, data_cfg.data_root)
    masks = split_masks(cache["scene_names"], split_info)
    print(f"  [Splits] Train     : {sorted(split_info['train'])} ({len(split_info['train_logs'])} logs)")
    print(f"           Inner-Val : {sorted(split_info['inner_val'])} ({len(split_info['val_logs'])} logs)")
    print(f"           Test      : {len(split_info['test'])} scenes ({len(split_info['test_logs'])} logs) — not used here")

    train_split = prepare_split(cache, masks["train"], pred_cfg)
    val_split = prepare_split(cache, masks["inner_val"], pred_cfg)
    if len(train_split) == 0 or len(val_split) == 0:
        raise RuntimeError(f"Empty split (train={len(train_split)}, inner_val={len(val_split)}); "
                           f"context_len={pred_cfg.context_len} may need more history than the scenes have.")

    mu_train = to_vector(train_split.z_future).mean(dim=0, keepdim=True).to(device)
    mean, std = latent_stats(train_split) if pred_cfg.standardize else (None, None)
    model = build_predictor(pred_cfg, mean=mean, std=std).to(device)
    print(f"  Train pairs : {len(train_split)} | Inner-val pairs: {len(val_split)} | "
          f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    train_loader = make_loader(train_split, args.batch_size, shuffle=True,
                               drop_last=len(train_split) > args.batch_size)
    val_loader = make_loader(val_split, args.batch_size, shuffle=False, drop_last=False)

    # 3. Optimisation
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    reg = SigReg(target_std=args.target_std, alpha=args.alpha_var, beta=args.beta_cov)

    run_info = {
        "data_config": data_cfg.to_dict(),
        "cache_path": cache_path,
        "seed": args.seed,
        "git_hash": get_git_revision_hash(),
        "train_args": vars(args),
    }

    start_epoch, best_val_r2 = 1, -float("inf")
    is_resuming = args.resume is not None and os.path.exists(args.resume)
    if is_resuming:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if PredictorConfig.from_dict(ckpt.get("predictor_config", {})) != pred_cfg:
            raise ValueError("Resume checkpoint was trained with a different predictor configuration")
        unwrap_predictor(model).load_state_dict(ckpt["predictor"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_r2 = ckpt.get("metrics", {}).get("val_r2", -float("inf"))
        print(f"\n[*] Resuming from {args.resume} at epoch {start_epoch}")

    # 4. Logging
    from torch.utils.tensorboard import SummaryWriter

    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb"))
    log_csv = os.path.join(out_dir, "training_log.csv")
    init_csv_log(log_csv, resume=is_resuming)

    print(f"\n{'Epoch':>5} | {'TrLoss':>7} | {'ValLoss':>7} | {'TrCos':>6} | {'ValCos':>6} | "
          f"{'Centered ρ':>10} | {'Val R²':>8} | {'ValRank':>7} | {'ValNLE':>6} | {'LR':>8}")
    print("-" * 92)

    t_start = time.time()
    m_tr = m_val = None
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        m_tr = run_train_epoch(model, train_loader, optimizer, reg, device, args.lambda_pred)
        scheduler.step()
        m_val = evaluate_validation(model, val_loader, mu_train, device)
        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"{epoch:>5} | {m_tr['loss_total']:>7.4f} | {m_val['val_loss']:>7.4f} | "
            f"{m_tr['raw_cos']:>6.4f} | {m_val['raw_cos']:>6.4f} | "
            f"{m_val['centered_rho']:>10.4f} | {m_val['r2_score']:>8.4f} | "
            f"{m_val['effective_rank']:>7.1f} | {m_val['norm_l2_error']:>6.4f} | {current_lr:.1e}",
            flush=True,
        )

        writer.add_scalar("loss/train", m_tr["loss_total"], epoch)
        writer.add_scalar("loss/val", m_val["val_loss"], epoch)
        writer.add_scalar("cossim/train_raw", m_tr["raw_cos"], epoch)
        writer.add_scalar("cossim/val_raw", m_val["raw_cos"], epoch)
        writer.add_scalar("metric/val_centered_rho", m_val["centered_rho"], epoch)
        writer.add_scalar("metric/val_r2", m_val["r2_score"], epoch)
        writer.add_scalar("metric/val_rank", m_val["effective_rank"], epoch)
        writer.add_scalar("metric/val_nle", m_val["norm_l2_error"], epoch)

        append_csv_log(log_csv, {
            "epoch": epoch,
            "train_loss": round(m_tr["loss_total"], 6),
            "val_loss": round(m_val["val_loss"], 6),
            "train_cos": round(m_tr["raw_cos"], 6),
            "val_cos": round(m_val["raw_cos"], 6),
            "val_centered_rho": round(m_val["centered_rho"], 6),
            "val_r2": round(m_val["r2_score"], 6),
            "val_rank": round(m_val["effective_rank"], 4),
            "val_nle": round(m_val["norm_l2_error"], 6),
            "loss_pred": round(m_tr["loss_pred"], 6),
            "loss_var": round(m_tr["loss_var"], 6),
            "loss_cov": round(m_tr["loss_cov"], 6),
            "lr": round(current_lr, 8),
            "time_s": round(elapsed, 4),
        })

        metrics = {
            "train_cos": m_tr["raw_cos"],
            "val_cos": m_val["raw_cos"],
            "val_centered_rho": m_val["centered_rho"],
            "val_r2": m_val["r2_score"],
            "val_rank": m_val["effective_rank"],
        }
        if m_val["r2_score"] > best_val_r2:
            best_val_r2 = m_val["r2_score"]
            save_checkpoint(os.path.join(out_dir, "best_model.pt"), model, pred_cfg, epoch, metrics, run_info,
                            optimizer, scheduler)

    if m_val is not None:
        save_checkpoint(os.path.join(out_dir, "last_model.pt"), model, pred_cfg, args.epochs, {
            "train_cos": m_tr["raw_cos"],
            "val_cos": m_val["raw_cos"],
            "val_centered_rho": m_val["centered_rho"],
            "val_r2": m_val["r2_score"],
            "val_rank": m_val["effective_rank"],
        }, run_info, optimizer, scheduler)
    writer.close()

    print(f"\n{'='*75}")
    print(f"  Training complete in {time.time() - t_start:.1f}s")
    print(f"  Best inner-val R² : {best_val_r2:.4f}")
    print(f"  Checkpoint        : {os.path.join(out_dir, 'best_model.pt')}")
    print(f"{'='*75}\n")


def parse_target_hz(value: str) -> float | None:
    return None if value.lower() in ("none", "full", "native") else float(value)


def build_parser() -> argparse.ArgumentParser:
    data_defaults, pred_defaults = DataConfig(), PredictorConfig()
    p = argparse.ArgumentParser(description="Train the LatentDrive predictor on cached latents")
    # Data / cache
    p.add_argument("--data_root", type=str, default=data_defaults.data_root)
    p.add_argument("--version", type=str, default=data_defaults.version)
    p.add_argument("--clip_len", type=int, default=data_defaults.clip_len)
    p.add_argument("--step", type=int, default=data_defaults.step)
    p.add_argument("--use_sweeps", action=argparse.BooleanOptionalAction, default=data_defaults.use_sweeps)
    p.add_argument("--target_hz", type=parse_target_hz, default=data_defaults.target_hz,
                   help="Sweep subsampling rate; 'none' keeps the native ~12 Hz rate")
    p.add_argument("--cache_path", type=str, default=None,
                   help="Latent cache; defaults to a path that encodes the data settings")
    p.add_argument("--encoder_ckpt", type=str, default=None, help="Only used if the cache must be extracted")
    # Predictor
    p.add_argument("--num_heads", type=int, default=pred_defaults.num_heads)
    p.add_argument("--num_layers", type=int, default=pred_defaults.num_layers)
    p.add_argument("--hidden_dim", type=int, default=pred_defaults.hidden_dim)
    p.add_argument("--dropout", type=float, default=pred_defaults.dropout)
    p.add_argument("--context_len", type=int, default=pred_defaults.context_len)
    p.add_argument("--pooling", choices=["mean", "grid"], default=pred_defaults.pooling)
    p.add_argument("--grid", type=int, default=3, help="Grid size for --pooling grid")
    p.add_argument("--standardize", action="store_true")
    p.add_argument("--use_ego_motion", action="store_true",
                   help="Add past ego displacement (odometry) as an input; results are vision + odometry")
    # Optimisation
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lambda_pred", type=float, default=1.0)
    p.add_argument("--target_std", type=float, default=0.20)
    p.add_argument("--alpha_var", type=float, default=0.0, help="SigReg variance weight (0 = off)")
    p.add_argument("--beta_cov", type=float, default=0.0, help="SigReg covariance weight (0 = off)")
    # Run
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out_dir", type=str, default=None, help="Defaults to results/runs/seed_<seed>")
    p.add_argument("--resume", type=str, default=None)
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
