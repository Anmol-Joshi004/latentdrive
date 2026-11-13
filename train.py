"""
train.py — LatentDrive Training with Formal Train/Validation Split
===================================================================
Trains a LatentPredictor on 8 driving scenes (204 pairs) and rigorously
evaluates generalization on 2 completely unseen validation scenes (50 pairs).

Validation Protocol:
    - Train Scenes (0 to 7) : 204 pairs (used for gradient updates)
    - Val Scenes   (8 to 9) : 50 pairs  (LOCKED during training, unseen roads)
    - Checkpoint selection  : Saved based on peak VALIDATION cosine alignment.

Usage:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python train.py --epochs 50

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
from src.metrics import compute_all_metrics


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class Config:
    # Dataset
    data_root     = os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
    version       = "v1.0-mini"
    clip_len      = 8
    step          = 1
    use_sweeps    = False
    cache_path    = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")
    n_train_pairs = 204        # Scenes 0 to 7 (8 scenes)
    n_val_pairs   = 50         # Scenes 8 to 9 (2 unseen scenes)

    # Model
    embed_dim     = 768
    hidden_dim    = 512
    num_layers    = 3

    # Training
    epochs        = 50
    batch_size    = 8
    lr            = 1e-4
    weight_decay  = 1e-4
    num_workers   = 0

    # Loss weights
    lambda_pred   = 1.0
    alpha_var     = 25.0
    beta_cov      = 1.0

    # Logging
    save_dir      = os.path.join(_PROJECT_ROOT, "results", "checkpoints")
    tb_dir        = os.path.join(_PROJECT_ROOT, "results", "runs")
    log_csv       = os.path.join(_PROJECT_ROOT, "results", "training_log.csv")

    @staticmethod
    def get_device():
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")


# ---------------------------------------------------------------------------
# Latent Caching & Data Helpers
# ---------------------------------------------------------------------------

def get_or_create_latent_cache(model: LatentWorldModel, cfg: Config, device: torch.device):
    if os.path.exists(cfg.cache_path):
        data = torch.load(cfg.cache_path, map_location="cpu")
        if "encoder" in data:
            print(f"[Cache] Found pre-extracted latents & deterministic encoder at: {cfg.cache_path}")
            model.encoder.load_state_dict(data["encoder"])
            return data["z_past"], data["z_future"]
        print("[Cache] Legacy cache detected without encoder weights. Re-extracting with deterministic seed...")

    # If using pretrained model, model.encoder already holds the official Meta weights
    pretrained_ckpt = os.path.join(_PROJECT_ROOT, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt")
    is_pretrained = os.path.exists(pretrained_ckpt)
    if is_pretrained:
        print("[Cache] Using official Meta V-JEPA 2 pretrained weights for latent extraction.")
    else:
        base_cache = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")
        if os.path.exists(base_cache):
            base_data = torch.load(base_cache, map_location="cpu")
            if "encoder" in base_data:
                model.encoder.load_state_dict(base_data["encoder"])
                print("[Cache] Loaded matching frozen encoder weights from base cache.")

    print(f"[Cache] First-time setup: Pre-extracting latents (sweeps={cfg.use_sweeps}, step={cfg.step})...")
    raw_dataset = NuScenesLatentDataset(
        dataroot=cfg.data_root,
        version=cfg.version,
        clip_len=cfg.clip_len,
        step=cfg.step,
        use_sweeps=cfg.use_sweeps,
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

    os.makedirs(os.path.dirname(cfg.cache_path), exist_ok=True)
    torch.save({
        "z_past": z_past,
        "z_future": z_future,
        "encoder": model.encoder.state_dict(),
        "n_train_pairs": cfg.n_train_pairs,
        "n_val_pairs": cfg.n_val_pairs,
    }, cfg.cache_path)
    print(f"[Cache] Saved pre-extracted latents ({z_past.shape}) & encoder to: {cfg.cache_path}\n")
    return z_past, z_future


def build_latent_dataloader(z_past: torch.Tensor, z_future: torch.Tensor, batch_size: int, shuffle: bool, drop_last: bool):
    dataset = TensorDataset(z_past, z_future)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    return dataset, loader


def save_checkpoint(model: LatentWorldModel, path: str, epoch: int, metrics: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":     epoch,
        "predictor": model.predictor.state_dict(),
        "metrics":   metrics,
    }, path)


def load_checkpoint(model: LatentWorldModel, path: str):
    ckpt = torch.load(path, map_location="cpu")
    model.predictor.load_state_dict(ckpt["predictor"])
    print(f"  Loaded checkpoint from epoch {ckpt['epoch']} | {path}")
    return ckpt["epoch"], ckpt.get("metrics", {})


def init_csv_log(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "epoch", "train_loss", "val_loss", "train_cos", "val_cos",
            "val_rank", "val_nle", "loss_pred", "loss_var", "loss_cov", "time_s"
        ])
        writer.writeheader()


def append_csv_log(path: str, row: dict):
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Single Epoch Routine (Train or Eval)
# ---------------------------------------------------------------------------

def run_epoch(
    model:     LatentWorldModel,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer | None,
    reg:       SigReg,
    device:    torch.device,
    cfg:       Config,
    train:     bool = True,
) -> dict:
    model.train(train)
    pred_loss_fn = nn.SmoothL1Loss()

    total_loss_sum = 0.0
    pred_loss_sum  = 0.0
    var_loss_sum   = 0.0
    cov_loss_sum   = 0.0
    cos_sum        = 0.0
    rank_sum       = 0.0
    nle_sum        = 0.0
    n_batches      = 0

    ctx = torch.no_grad() if not train else torch.enable_grad()

    with ctx:
        for z_past_b, z_future_b in loader:
            z_past_b   = z_past_b.to(device)
            z_future_b = z_future_b.to(device)

            z_pred = model.predictor(z_past_b)

            loss_pred = pred_loss_fn(z_pred, z_future_b)
            loss_var, loss_cov = reg(z_pred, z_future_b)
            loss_total = cfg.lambda_pred * loss_pred + loss_var + loss_cov

            if train and optimizer is not None:
                optimizer.zero_grad()
                loss_total.backward()
                nn.utils.clip_grad_norm_(model.predictor.parameters(), max_norm=1.0)
                optimizer.step()

            m = compute_all_metrics(z_pred.detach(), z_future_b.detach())

            total_loss_sum += loss_total.item()
            pred_loss_sum  += loss_pred.item()
            var_loss_sum   += loss_var.item()
            cov_loss_sum   += loss_cov.item()
            cos_sum        += m["cosine_sim"]
            rank_sum       += m["effective_rank"]
            nle_sum        += m["norm_l2_error"]
            n_batches      += 1

    return {
        "loss_total":    total_loss_sum / n_batches,
        "loss_pred":     pred_loss_sum  / n_batches,
        "loss_var":      var_loss_sum   / n_batches,
        "loss_cov":      cov_loss_sum   / n_batches,
        "cosine_sim":    cos_sum        / n_batches,
        "effective_rank": rank_sum      / n_batches,
        "norm_l2_error": nle_sum        / n_batches,
    }


# ---------------------------------------------------------------------------
# Main Training Loop with Validation Split
# ---------------------------------------------------------------------------

def train(cfg: Config, resume_from: str | None = None):
    device = cfg.get_device()
    print(f"\n{'='*65}")
    print(f"  LatentDrive — Generalization Benchmark (Train / Val Split)")
    print(f"{'='*65}")
    print(f"  Device           : {device}")
    print(f"  Epochs           : {cfg.epochs}")
    print(f"  Batch size       : {cfg.batch_size}")
    print(f"  LR               : {cfg.lr}")
    print(f"  Regularizer      : SigReg (α={cfg.alpha_var}, β={cfg.beta_cov})")

    # 1. Model
    print(f"\n[1/4] Building LatentWorldModel...")
    model = LatentWorldModel(
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
    ).to(device)

    # 2. Data & Split
    print(f"\n[2/4] Partitioning Train & Validation splits...")
    z_past, z_future = get_or_create_latent_cache(model, cfg, device)

    # Strict scene separation
    train_past, val_past = z_past[:cfg.n_train_pairs], z_past[cfg.n_train_pairs:]
    train_future, val_future = z_future[:cfg.n_train_pairs], z_future[cfg.n_train_pairs:]

    train_ds, train_loader = build_latent_dataloader(
        train_past, train_future, batch_size=cfg.batch_size, shuffle=True, drop_last=True
    )
    val_ds, val_loader = build_latent_dataloader(
        val_past, val_future, batch_size=cfg.batch_size, shuffle=False, drop_last=False
    )

    print(f"  Train Set (Scenes 0-7) : {len(train_ds)} pairs ({len(train_loader)} batches/epoch)")
    print(f"  Val Set   (Scenes 8-9) : {len(val_ds)} pairs ({len(val_loader)} batches, UNSEEN ROADS)")

    # 3. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01
    )
    reg = SigReg(alpha=cfg.alpha_var, beta=cfg.beta_cov)

    start_epoch = 1
    best_val_cos = -1.0
    if resume_from and os.path.exists(resume_from):
        print(f"\n[*] Resuming from: {resume_from}")
        start_epoch, prev_metrics = load_checkpoint(model, resume_from)
        start_epoch += 1
        best_val_cos = prev_metrics.get("val_cos", -1.0)

    # 4. Logging
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.tb_dir,   exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.tb_dir)
    init_csv_log(cfg.log_csv)

    print(f"\n[3/4] Training & Evaluating across {cfg.epochs} epochs...\n")
    print(f"{'Epoch':>5} | {'TrLoss':>7} | {'ValLoss':>7} | {'TrCos':>6} | {'ValCos':>6} | "
          f"{'ValRank':>7} | {'ValNLE':>6} | {'LR':>8}")
    print("-" * 75)

    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        # Train on 8 training scenes
        m_tr = run_epoch(model, train_loader, optimizer, reg, device, cfg, train=True)
        scheduler.step()

        # Evaluate on 2 held-out unseen scenes
        m_val = run_epoch(model, val_loader, None, reg, device, cfg, train=False)

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"{epoch:>5} | {m_tr['loss_total']:>7.3f} | {m_val['loss_total']:>7.3f} | "
            f"{m_tr['cosine_sim']:>6.4f} | {m_val['cosine_sim']:>6.4f} | "
            f"{m_val['effective_rank']:>7.1f} | {m_val['norm_l2_error']:>6.4f} | {current_lr:.1e}",
            flush=True
        )

        # TensorBoard
        writer.add_scalar("loss/train",          m_tr["loss_total"],    epoch)
        writer.add_scalar("loss/val",            m_val["loss_total"],   epoch)
        writer.add_scalar("cossim/train",        m_tr["cosine_sim"],    epoch)
        writer.add_scalar("cossim/val_unseen",   m_val["cosine_sim"],   epoch)
        writer.add_scalar("metric/val_rank",     m_val["effective_rank"], epoch)
        writer.add_scalar("metric/val_nle",      m_val["norm_l2_error"], epoch)

        # CSV log
        append_csv_log(cfg.log_csv, {
            "epoch":      epoch,
            "train_loss": round(m_tr["loss_total"], 6),
            "val_loss":   round(m_val["loss_total"], 6),
            "train_cos":  round(m_tr["cosine_sim"], 6),
            "val_cos":    round(m_val["cosine_sim"], 6),
            "val_rank":   round(m_val["effective_rank"], 4),
            "val_nle":    round(m_val["norm_l2_error"], 6),
            "loss_pred":  round(m_val["loss_pred"], 6),
            "loss_var":   round(m_val["loss_var"], 6),
            "loss_cov":   round(m_val["loss_cov"], 6),
            "time_s":     round(elapsed, 4),
        })

        # Save checkpoint strictly on best UNSEEN VALIDATION alignment
        if m_val["cosine_sim"] > best_val_cos:
            best_val_cos = m_val["cosine_sim"]
            save_checkpoint(model, os.path.join(cfg.save_dir, "best_model.pt"), epoch, {
                "train_cos": m_tr["cosine_sim"],
                "val_cos":   m_val["cosine_sim"],
                "val_rank":  m_val["effective_rank"],
            })

    save_checkpoint(model, os.path.join(cfg.save_dir, "last_model.pt"), cfg.epochs, m_val)
    total_time = time.time() - t_start

    print(f"\n{'='*65}")
    print(f"  Generalization Benchmark Complete in {total_time:.1f}s!")
    print(f"  Best Unseen Val Cosine Alignment: {best_val_cos:.4f}")
    print(f"  Checkpoint: {cfg.save_dir}/best_model.pt")
    print(f"{'='*65}\n")

    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--use_sweeps", action="store_true", help="Use dense sweeps frames (1099 pairs)")
    args = parser.parse_args()

    cfg = Config()
    pretrained_ckpt = os.path.join(_PROJECT_ROOT, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt")
    if args.use_sweeps:
        cfg.use_sweeps = True
        cfg.step = 2
        cache_name = "latents_pretrained_cache.pt" if os.path.exists(pretrained_ckpt) else "latents_sweeps_cache.pt"
        cfg.cache_path = os.path.join(_PROJECT_ROOT, "data", cache_name)
        cfg.n_train_pairs = 881
        cfg.n_val_pairs = 218
        cfg.batch_size = 16  # Default to 16 for the larger dataset unless overridden

    if args.epochs     is not None: cfg.epochs     = args.epochs
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.lr         is not None: cfg.lr         = args.lr

    train(cfg)
