"""
train.py — LatentDrive Training with Formal Train/Validation Split
===================================================================
Trains a LatentPredictor on 8 driving scenes and rigorously
evaluates generalization on 2 completely unseen validation scenes.

Validation Protocol:
    - Train Scenes (0 to 7) : gradient updates
    - Val Scenes   (8 to 9) : LOCKED during training, unseen roads
    - Evaluation            : Evaluated globally across full validation distribution
    - Checkpoint selection  : Saved based on peak VALIDATION Centered Correlation (ρ) / R²

Pillar 4 Mathematical Rigor:
    - Target std calibrated to empirical V-JEPA latent spread (γ = 0.20)
    - Loss scaling balanced: Prediction loss is primary driver (>85% of gradient)
    - One-sided regularizer: Reg applied strictly to z_pred (zero gradient halving)
    - Gradient clipping safely bounds total norm without crushing prediction signal
    - Validation metrics computed globally over full unseen distribution

Outputs:
    results/checkpoints/best_model.pt     — checkpoint with best generalization on unseen roads
    results/checkpoints/last_model.pt     — final epoch checkpoint
    results/training_log.csv              — per-epoch train and val metrics
    results/runs/                         — TensorBoard logs
"""

import os
import sys
import csv
import time
import warnings
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from src.dataset import NuScenesLatentDataset
from src.model import LatentWorldModel
from src.regularizer import SigReg
from src.common import set_seed, get_device, validate_cache
from src.splits import get_mini_splits, get_trainval_splits
from src.metrics import (
    centered_cosine_similarity,
    r2_score_latent,
    effective_rank,
    normalized_l2_error,
)
from nuscenes.nuscenes import NuScenes


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class Config:
    # Determinism
    seed          = 7      # Standardized global seed

    # Dataset
    data_root     = os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
    version       = "v1.0-mini"
    clip_len      = 8
    step          = 2
    use_sweeps    = True

    # Pretrained cache
    cache_path    = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")

    # Model
    embed_dim     = 768
    hidden_dim    = 512
    num_layers    = 3
    dropout       = 0.1

    # Training
    epochs        = 25
    batch_size    = 16
    lr            = 2e-4
    weight_decay  = 1e-4
    num_workers   = 0

    # Loss: Pure Residual Dynamics (SigReg ablated off per P2-3 audit)
    lambda_pred   = 1.0
    target_std    = 0.20
    alpha_var     = 0.0    # Ablated off: frozen targets cannot collapse
    beta_cov      = 0.0    # Ablated off: pure residual prediction

    # Logging
    save_dir      = os.path.join(_PROJECT_ROOT, "results", "checkpoints")
    tb_dir        = os.path.join(_PROJECT_ROOT, "results", "runs")
    log_csv       = os.path.join(_PROJECT_ROOT, "results", "training_log.csv")

    @staticmethod
    def get_device():
        return get_device()


# ---------------------------------------------------------------------------
# Latent Caching & Data Helpers
# ---------------------------------------------------------------------------

def get_or_create_latent_cache(model: LatentWorldModel, cfg: Config, device: torch.device):
    if os.path.exists(cfg.cache_path):
        data = torch.load(cfg.cache_path, map_location="cpu")
        print(f"[Cache] Found pre-extracted latents at: {cfg.cache_path}")
        # Verify resolution integrity
        if data.get("resolution", 384) != 384:
            raise ValueError(f"Cache at {cfg.cache_path} was generated with {data.get('resolution')}px. Native 384px is required.")
        return data

    print(f"[Cache] First-time setup: Pre-extracting latents (sweeps={cfg.use_sweeps}, step={cfg.step})...")
    raw_dataset = NuScenesLatentDataset(
        dataroot=cfg.data_root,
        version=cfg.version,
        clip_len=cfg.clip_len,
        step=cfg.step,
        use_sweeps=cfg.use_sweeps,
        target_hz=2.0,
        verbose=False,
    )
    raw_loader = DataLoader(raw_dataset, batch_size=8, shuffle=False, num_workers=0, drop_last=False)

    model.eval()
    z_past_list, z_future_list = [], []

    with torch.no_grad():
        for i, batch in enumerate(raw_loader):
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            zp = model.encoder(past)
            zf = model.encoder(future)
            z_past_list.append(zp.cpu())
            z_future_list.append(zf.cpu())
            if (i + 1) % 15 == 0 or (i + 1) == len(raw_loader):
                processed = min((i + 1) * 8, len(raw_dataset))
                print(f"    Progress: {processed}/{len(raw_dataset)} pairs encoded")

    z_past = torch.cat(z_past_list, dim=0)
    z_future = torch.cat(z_future_list, dim=0)

    # Collect scene names for dynamic, non-hardcoded splitting
    scene_names = [p["scene_name"] for p in raw_dataset.pairs_records]

    cache_payload = {
        "z_past": z_past,
        "z_future": z_future,
        "model_id": "vjepa2_1_vitb_dist_vitG_384",
        "target_hz": 2.0,
        "resolution": 384,
        "clip_len": cfg.clip_len,
        "scene_names": scene_names,
    }

    os.makedirs(os.path.dirname(cfg.cache_path), exist_ok=True)
    torch.save(cache_payload, cfg.cache_path)
    print(f"[Cache] Saved pre-extracted latents ({z_past.shape}) to: {cfg.cache_path}\n")
    return cache_payload


def build_latent_dataloader(z_past: torch.Tensor, z_future: torch.Tensor, batch_size: int, shuffle: bool, drop_last: bool):
    dataset = TensorDataset(z_past, z_future)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    return dataset, loader


def save_checkpoint(model: LatentWorldModel, path: str, epoch: int, metrics: dict, optimizer=None, scheduler=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "epoch":     epoch,
        "predictor": model.predictor.state_dict(),
        "metrics":   metrics,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, path)


def load_checkpoint(model: LatentWorldModel, path: str, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.predictor.load_state_dict(ckpt["predictor"], strict=True)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    print(f"  Loaded checkpoint from epoch {ckpt['epoch']} | {path}")
    return ckpt["epoch"], ckpt.get("metrics", {})


def init_csv_log(path: str, resume: bool = False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if resume and os.path.exists(path):
        print(f"[Log] Resuming from existing CSV log: {path}")
        return

    # Archive previous log to prevent silent data loss (Point 27)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = path.replace(".csv", f"_{timestamp}.csv")
        try:
            import shutil
            shutil.copy2(path, backup_path)
            print(f"[Log] Archived previous log to: {backup_path}")
        except Exception as e:
            print(f"[Log] Warning: Could not archive previous log: {e}")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "epoch", "train_loss", "val_loss", "train_cos", "val_cos",
            "val_centered_rho", "val_r2", "val_rank", "val_nle",
            "loss_pred", "loss_var", "loss_cov", "lr", "time_s"
        ])
        writer.writeheader()


def append_csv_log(path: str, row: dict):
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Training Epoch Routine
# ---------------------------------------------------------------------------

def run_train_epoch(
    model:        LatentWorldModel,
    loader:       DataLoader,
    optimizer:    torch.optim.Optimizer,
    reg:          SigReg,
    pred_loss_fn: nn.Module,
    device:       torch.device,
    cfg:          Config,
) -> dict:
    model.train()
    total_loss_sum = 0.0
    pred_loss_sum  = 0.0
    var_loss_sum   = 0.0
    cov_loss_sum   = 0.0
    raw_cos_sum    = 0.0
    n_batches      = 0

    for z_past_b, z_future_b in loader:
        z_past_b   = z_past_b.to(device)
        z_future_b = z_future_b.to(device)

        z_pred = model.predictor(z_past_b)

        loss_pred = pred_loss_fn(z_pred, z_future_b)
        # Point 10: One-sided regularizer strictly on trainable predictions (z_pred only!)
        loss_var, loss_cov = reg(z_pred)
        loss_total = cfg.lambda_pred * loss_pred + loss_var + loss_cov

        optimizer.zero_grad()
        loss_total.backward()
        # Point 11: Gradient clipping safely caps total norm
        nn.utils.clip_grad_norm_(model.predictor.parameters(), max_norm=1.0)
        optimizer.step()

        raw_cos = F.cosine_similarity(z_pred.detach(), z_future_b.detach(), dim=1).mean().item()

        total_loss_sum += loss_total.item()
        pred_loss_sum  += loss_pred.item()
        var_loss_sum   += loss_var.item()
        cov_loss_sum   += loss_cov.item()
        raw_cos_sum    += raw_cos
        n_batches      += 1

    return {
        "loss_total": total_loss_sum / n_batches,
        "loss_pred":  pred_loss_sum  / n_batches,
        "loss_var":   var_loss_sum   / n_batches,
        "loss_cov":   cov_loss_sum   / n_batches,
        "raw_cos":    raw_cos_sum    / n_batches,
    }


# ---------------------------------------------------------------------------
# Validation Evaluation Routine (Global Distribution, Zero Batch Crushing)
# ---------------------------------------------------------------------------

def evaluate_validation(
    model:        LatentWorldModel,
    loader:       DataLoader,
    mu_train:     torch.Tensor,
    pred_loss_fn: nn.Module,
    device:       torch.device,
) -> dict:
    """
    Points 12 & 13: Computes validation metrics globally across the full
    validation set rather than averaging over non-shuffled mini-batches.
    """
    model.eval()
    z_pred_list   = []
    z_future_list = []
    total_loss_sum = 0.0

    with torch.no_grad():
        for z_past_b, z_future_b in loader:
            z_past_b   = z_past_b.to(device)
            z_future_b = z_future_b.to(device)

            z_pred = model.predictor(z_past_b)
            loss   = pred_loss_fn(z_pred, z_future_b)

            total_loss_sum += loss.item() * z_past_b.shape[0]
            z_pred_list.append(z_pred.cpu())
            z_future_list.append(z_future_b.cpu())

    z_pred_all   = torch.cat(z_pred_list, dim=0)
    z_future_all = torch.cat(z_future_list, dim=0)
    N = z_pred_all.shape[0]

    mu_cpu = mu_train.cpu()
    raw_cos = F.cosine_similarity(z_pred_all, z_future_all, dim=1).mean().item()
    centered_rho = centered_cosine_similarity(z_pred_all, z_future_all, mu=mu_cpu)
    r2 = r2_score_latent(z_pred_all, z_future_all, mu=mu_cpu)
    rank = effective_rank(z_pred_all)
    nle = normalized_l2_error(z_pred_all, z_future_all)

    return {
        "val_loss":       total_loss_sum / N,
        "raw_cos":        raw_cos,
        "centered_rho":   centered_rho,
        "r2_score":       r2,
        "effective_rank": rank,
        "norm_l2_error":  nle,
    }


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def train(cfg: Config, resume_from: str | None = None):
    # Enforce global determinism (Point 29)
    set_seed(cfg.seed)
    device = cfg.get_device()

    print(f"\n{'='*75}")
    print(f"  LatentDrive — Generalization Benchmark (Train / Val Split)")
    print(f"{'='*75}")
    print(f"  Device           : {device}")
    print(f"  Random Seed      : {cfg.seed}")
    print(f"  Split Mode       : {cfg.split_mode}")
    print(f"  Epochs           : {cfg.epochs}")
    print(f"  Batch size       : {cfg.batch_size}")
    print(f"  Learning Rate    : {cfg.lr}")
    print(f"  Regularizer      : SigReg (target_std={cfg.target_std}, α={cfg.alpha_var}, β={cfg.beta_cov})")

    # 1. Model
    print(f"\n[1/4] Building LatentWorldModel...")
    model = LatentWorldModel(
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
    ).to(device)

    # 2. Data & Split (P0-1 Fix: Strict Log-Disjoint Partitions)
    print(f"\n[2/4] Partitioning Train & Validation splits...")
    cache_data = get_or_create_latent_cache(model, cfg, device)
    validate_cache(cache_data, cfg)

    z_past = cache_data["z_past"]
    z_future = cache_data["z_future"]
    scene_names = cache_data["scene_names"]
    dt = cache_data.get("dt", 0.0843)
    print(f"  [Cache Provenance] Model: {cache_data.get('model_id')} | Resolution: {cache_data.get('resolution')} | dt: {dt:.4f}s")

    nusc = NuScenes(version=cfg.version, dataroot=cfg.data_root, verbose=False)
    split_info = get_mini_splits(nusc) if "mini" in cfg.version else get_trainval_splits(nusc, dataroot=cfg.data_root)

    train_scenes     = set(split_info["train"])
    inner_val_scenes = set(split_info["inner_val"])
    test_scenes      = set(split_info["test"])

    print(f"  [Log-Disjoint Splits]")
    print(f"    Train     : {sorted(list(train_scenes))} ({len(split_info['train_logs'])} logs)")
    print(f"    Inner-Val : {sorted(list(inner_val_scenes))} ({len(split_info['val_logs'])} logs)")
    print(f"    Test      : {sorted(list(test_scenes))} ({len(split_info['test_logs'])} logs - UNTOUCHED)")

    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    val_mask   = torch.tensor([s in inner_val_scenes for s in scene_names], dtype=torch.bool)
    test_mask  = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    train_past, val_past = z_past[train_mask], z_past[val_mask]
    train_future, val_future = z_future[train_mask], z_future[val_mask]

    # Compute training centroid strictly from training scenes (zero val leakage)
    mu_train = train_future.float().mean(dim=0, keepdim=True).to(device)

    train_ds, train_loader = build_latent_dataloader(
        train_past, train_future, batch_size=cfg.batch_size, shuffle=True, drop_last=True
    )
    val_ds, val_loader = build_latent_dataloader(
        val_past, val_future, batch_size=cfg.batch_size, shuffle=False, drop_last=False
    )

    print(f"  Train Set : {len(train_ds)} pairs ({len(train_loader)} batches/epoch)")
    print(f"  Inner-Val : {len(val_ds)} pairs ({len(val_loader)} batches, UNSEEN LOG)")

    # 3. Optimizer, Scheduler & Losses
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05
    )
    reg = SigReg(target_std=cfg.target_std, alpha=cfg.alpha_var, beta=cfg.beta_cov)
    pred_loss_fn = nn.MSELoss()

    start_epoch = 1
    best_val_r2 = -float("inf")
    is_resuming = resume_from is not None and os.path.exists(resume_from)
    if is_resuming:
        print(f"\n[*] Resuming from: {resume_from}")
        start_epoch, prev_metrics = load_checkpoint(model, resume_from, optimizer=optimizer, scheduler=scheduler)
        start_epoch += 1
        best_val_r2 = prev_metrics.get("val_r2", prev_metrics.get("r2_score", -float("inf")))

    # 4. Logging
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.tb_dir,   exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.tb_dir)
    init_csv_log(cfg.log_csv, resume=is_resuming)

    print(f"\n[3/4] Training & Evaluating across {cfg.epochs} epochs...\n")
    print(f"{'Epoch':>5} | {'TrLoss':>7} | {'ValLoss':>7} | {'TrCos':>6} | {'ValCos':>6} | "
          f"{'Centered ρ':>10} | {'Val R²':>8} | {'ValRank':>7} | {'ValNLE':>6} | {'LR':>8}")
    print("-" * 92)

    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        # Train on 8 training scenes
        m_tr = run_train_epoch(model, train_loader, optimizer, reg, pred_loss_fn, device, cfg)
        scheduler.step()

        # Evaluate globally on held-out unseen scenes
        m_val = evaluate_validation(model, val_loader, mu_train, pred_loss_fn, device)

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"{epoch:>5} | {m_tr['loss_total']:>7.4f} | {m_val['val_loss']:>7.4f} | "
            f"{m_tr['raw_cos']:>6.4f} | {m_val['raw_cos']:>6.4f} | "
            f"{m_val['centered_rho']:>10.4f} | {m_val['r2_score']:>8.4f} | "
            f"{m_val['effective_rank']:>7.1f} | {m_val['norm_l2_error']:>6.4f} | {current_lr:.1e}",
            flush=True
        )

        # TensorBoard
        writer.add_scalar("loss/train",          m_tr["loss_total"],      epoch)
        writer.add_scalar("loss/val",            m_val["val_loss"],       epoch)
        writer.add_scalar("cossim/train_raw",    m_tr["raw_cos"],         epoch)
        writer.add_scalar("cossim/val_raw",      m_val["raw_cos"],        epoch)
        writer.add_scalar("metric/val_centered_rho", m_val["centered_rho"], epoch)
        writer.add_scalar("metric/val_r2",       m_val["r2_score"],       epoch)
        writer.add_scalar("metric/val_rank",     m_val["effective_rank"], epoch)
        writer.add_scalar("metric/val_nle",      m_val["norm_l2_error"],  epoch)

        # CSV log
        append_csv_log(cfg.log_csv, {
            "epoch":            epoch,
            "train_loss":       round(m_tr["loss_total"], 6),
            "val_loss":         round(m_val["val_loss"], 6),
            "train_cos":        round(m_tr["raw_cos"], 6),
            "val_cos":          round(m_val["raw_cos"], 6),
            "val_centered_rho": round(m_val["centered_rho"], 6),
            "val_r2":           round(m_val["r2_score"], 6),
            "val_rank":         round(m_val["effective_rank"], 4),
            "val_nle":          round(m_val["norm_l2_error"], 6),
            "loss_pred":        round(m_tr["loss_pred"], 6),
            "loss_var":         round(m_tr["loss_var"], 6),
            "loss_cov":         round(m_tr["loss_cov"], 6),
            "lr":               round(current_lr, 8),
            "time_s":           round(elapsed, 4),
        })

        # Save checkpoint strictly on best UNSEEN VALIDATION R² score
        if m_val["r2_score"] > best_val_r2:
            best_val_r2 = m_val["r2_score"]
            save_checkpoint(model, os.path.join(cfg.save_dir, "best_model.pt"), epoch, {
                "train_cos":        m_tr["raw_cos"],
                "val_cos":          m_val["raw_cos"],
                "val_centered_rho": m_val["centered_rho"],
                "val_r2":           m_val["r2_score"],
                "val_rank":         m_val["effective_rank"],
            }, optimizer=optimizer, scheduler=scheduler)

    save_checkpoint(model, os.path.join(cfg.save_dir, "last_model.pt"), cfg.epochs, {
        "train_cos":        m_tr["raw_cos"],
        "val_cos":          m_val["raw_cos"],
        "val_centered_rho": m_val["centered_rho"],
        "val_r2":           m_val["r2_score"],
        "val_rank":         m_val["effective_rank"],
    }, optimizer=optimizer, scheduler=scheduler)
    total_time = time.time() - t_start

    print(f"\n{'='*75}")
    print(f"  Training Complete in {total_time:.1f}s!")
    print(f"  Best Unseen Val R² Score: {best_val_r2:.4f}")
    print(f"  Checkpoint: {cfg.save_dir}/best_model.pt")
    print(f"{'='*75}\n")

    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LatentDrive Transformer Predictor")
    parser.add_argument("--data_root", type=str, default=None, help="Path to nuScenes dataset root directory")
    parser.add_argument("--version", type=str, default=None, help="nuScenes dataset version (e.g. v1.0-mini, v1.0-trainval)")
    parser.add_argument("--cache_path", type=str, default=None, help="Path to pre-extracted latent cache file (.pt)")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate")
    parser.add_argument("--seed", type=int, default=7, help="Global deterministic random seed (default: 7)")
    parser.add_argument("--split_mode", type=str, default="standard", choices=["standard", "three_way"], help="Partition strategy: standard (0-7 train, 8-9 val) or three_way (0-6 train, 7 val, 8-9 test)")
    parser.add_argument("--use_sweeps", action=argparse.BooleanOptionalAction, default=True, help="Use dense sweeps")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    args = parser.parse_args()

    cfg = Config()
    if args.data_root  is not None: cfg.data_root  = args.data_root
    if args.version    is not None: cfg.version    = args.version
    if args.cache_path is not None: cfg.cache_path = args.cache_path
    if args.epochs     is not None: cfg.epochs     = args.epochs
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.lr         is not None: cfg.lr         = args.lr
    if args.seed       is not None: cfg.seed       = args.seed
    if args.split_mode is not None: cfg.split_mode = args.split_mode
    if args.use_sweeps is not None: cfg.use_sweeps = args.use_sweeps

    train(cfg, resume_from=args.resume)
