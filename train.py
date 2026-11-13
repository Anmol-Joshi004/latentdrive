"""
train.py — LatentDrive Training Loop
======================================
Trains a LatentPredictor to predict future driving scene latents
from past driving scene latents, using a frozen V-JEPA 2 encoder.

Architecture:
    past_clip  → [Frozen Encoder] → z_past → [Predictor] → z_pred
    future_clip → [Frozen Encoder, no_grad] → z_future     (teacher / target)

Loss (3 terms):
    L_pred  = SmoothL1(z_pred, z_future)       main prediction loss
    L_var   = SigReg variance penalty           prevents collapse (all-zeros)
    L_cov   = SigReg covariance penalty         prevents redundancy (correlated dims)
    L_total = L_pred + L_var + L_cov

Only the LatentPredictor parameters are optimised (encoder is always frozen).

Usage:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    .venv/bin/python train.py

Outputs:
    results/checkpoints/best_model.pt     — best predictor checkpoint
    results/checkpoints/last_model.pt     — final epoch checkpoint
    results/training_log.csv              — per-epoch metrics CSV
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
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# ---------------------------------------------------------------------------
# Fix import paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

# Suppress the timm FutureWarning (cosmetic, doesn't affect functionality)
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
# Configuration  (edit these to change hyperparameters)
# ---------------------------------------------------------------------------
class Config:
    # Dataset
    data_root     = os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
    version       = "v1.0-mini"
    clip_len      = 8          # frames per clip (must match model.py NUM_FRAMES)
    step          = 1          # sliding window step

    # Model
    embed_dim     = 768        # ViT-Base latent dimension
    hidden_dim    = 512        # Predictor hidden size
    num_layers    = 3          # Predictor Transformer depth

    # Training
    epochs        = 50
    batch_size    = 8
    lr            = 1e-4
    weight_decay  = 1e-4
    num_workers   = 0          # 0 = no multiprocessing (safe on Mac MPS)

    # Loss weights
    lambda_pred   = 1.0        # prediction loss (SmoothL1) weight
    alpha_var     = 25.0       # SigReg variance loss weight
    beta_cov      = 1.0        # SigReg covariance loss weight

    # Logging
    log_every     = 1          # log metrics every N epochs
    save_dir      = os.path.join(_PROJECT_ROOT, "results", "checkpoints")
    tb_dir        = os.path.join(_PROJECT_ROOT, "results", "runs")
    log_csv       = os.path.join(_PROJECT_ROOT, "results", "training_log.csv")

    # Device
    @staticmethod
    def get_device():
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def build_dataloader(cfg: Config):
    """Create the nuScenes dataset and DataLoader."""
    dataset = NuScenesLatentDataset(
        dataroot=cfg.data_root,
        version=cfg.version,
        clip_len=cfg.clip_len,
        step=cfg.step,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=False,   # pin_memory not supported on MPS
        drop_last=True,     # drop incomplete batches for stable covariance computation
    )
    return dataset, loader


def save_checkpoint(model: LatentWorldModel, path: str, epoch: int, metrics: dict):
    """Save the predictor state dict and training metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":          epoch,
        "predictor":      model.predictor.state_dict(),
        "metrics":        metrics,
    }, path)


def load_checkpoint(model: LatentWorldModel, path: str):
    """Load a previously saved predictor checkpoint."""
    ckpt = torch.load(path, map_location="cpu")
    model.predictor.load_state_dict(ckpt["predictor"])
    print(f"  Loaded checkpoint from epoch {ckpt['epoch']} | {path}")
    return ckpt["epoch"], ckpt.get("metrics", {})


def init_csv_log(path: str):
    """Create the CSV file and write the header row."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "epoch", "loss_total", "loss_pred", "loss_var", "loss_cov",
            "cosine_sim", "effective_rank", "norm_l2_error", "time_s",
        ])
        writer.writeheader()


def append_csv_log(path: str, row: dict):
    """Append one row to the CSV log."""
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Single epoch train / eval
# ---------------------------------------------------------------------------

def run_epoch(
    model:     LatentWorldModel,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    reg:       SigReg,
    device:    torch.device,
    cfg:       Config,
    train:     bool = True,
) -> dict:
    """
    Run one full pass over the dataset.

    Args:
        train: if True, computes gradients and updates weights.
               if False, runs in eval mode (no gradient).

    Returns:
        dict of averaged metrics over the epoch.
    """
    model.train(train)
    pred_loss_fn = nn.SmoothL1Loss()

    # Accumulators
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
        for batch in loader:
            past_clip   = batch["past"].to(device)    # [B, T, C, H, W]
            future_clip = batch["future"].to(device)  # [B, T, C, H, W]

            # ---- Forward pass ----
            z_past, z_pred, z_future = model(past_clip, future_clip)

            # ---- Losses ----
            loss_pred = pred_loss_fn(z_pred, z_future)
            loss_var, loss_cov = reg(z_pred, z_future)
            loss_total = cfg.lambda_pred * loss_pred + loss_var + loss_cov

            # ---- Backward pass (training only) ----
            if train:
                optimizer.zero_grad()
                loss_total.backward()
                # Gradient clipping — prevents exploding gradients
                nn.utils.clip_grad_norm_(model.predictor.parameters(), max_norm=1.0)
                optimizer.step()

            # ---- Accumulate metrics ----
            m = compute_all_metrics(z_pred.detach(), z_future.detach())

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
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg: Config, resume_from: str | None = None):
    """
    Full training loop.

    Args:
        cfg         : Config object with all hyperparameters
        resume_from : optional path to a checkpoint to resume from
    """
    device = cfg.get_device()
    print(f"\n{'='*60}")
    print(f"  LatentDrive Training")
    print(f"{'='*60}")
    print(f"  Device       : {device}")
    print(f"  Epochs       : {cfg.epochs}")
    print(f"  Batch size   : {cfg.batch_size}")
    print(f"  LR           : {cfg.lr}")
    print(f"  Loss weights : pred={cfg.lambda_pred}, var={cfg.alpha_var}, cov={cfg.beta_cov}")

    # ---- Dataset ----
    print(f"\n[1/4] Loading dataset...")
    dataset, loader = build_dataloader(cfg)
    print(f"  Pairs  : {len(dataset)}")
    print(f"  Batches: {len(loader)} per epoch (drop_last=True)")

    # ---- Model ----
    print(f"\n[2/4] Building model...")
    model = LatentWorldModel(
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
    ).to(device)
    print(f"  Trainable params (predictor): {model.num_trainable_params():,}")
    print(f"  Total params (enc + pred)   : {model.num_total_params():,}")

    # ---- Optimizer & Regulariser ----
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    # Cosine annealing: lr decays smoothly from lr → 0 over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01
    )
    reg = SigReg(alpha=cfg.alpha_var, beta=cfg.beta_cov)

    # ---- Resume from checkpoint ----
    start_epoch = 1
    best_cos    = -1.0
    if resume_from and os.path.exists(resume_from):
        print(f"\n[*] Resuming from: {resume_from}")
        start_epoch, prev_metrics = load_checkpoint(model, resume_from)
        start_epoch += 1
        best_cos = prev_metrics.get("cosine_sim", -1.0)

    # ---- Logging setup ----
    print(f"\n[3/4] Setting up logging...")
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.tb_dir,   exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.tb_dir)
    init_csv_log(cfg.log_csv)
    print(f"  TensorBoard: {cfg.tb_dir}")
    print(f"  CSV log    : {cfg.log_csv}")

    # ---- Training ----
    print(f"\n[4/4] Training for {cfg.epochs} epochs...\n")
    print(f"{'Epoch':>5} | {'Loss':>8} | {'Pred':>7} | {'Var':>7} | {'Cov':>7} | "
          f"{'CosSim':>7} | {'Rank':>6} | {'NLE':>6} | {'LR':>8}")
    print("-" * 80)

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        # --- One epoch of training ---
        m = run_epoch(model, loader, optimizer, reg, device, cfg, train=True)
        scheduler.step()

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        # --- Print to console ---
        print(
            f"{epoch:>5} | {m['loss_total']:>8.4f} | {m['loss_pred']:>7.4f} | "
            f"{m['loss_var']:>7.4f} | {m['loss_cov']:>7.4f} | "
            f"{m['cosine_sim']:>7.4f} | {m['effective_rank']:>6.1f} | "
            f"{m['norm_l2_error']:>6.4f} | {current_lr:.2e}"
        )

        # --- TensorBoard ---
        writer.add_scalar("loss/total",      m["loss_total"],    epoch)
        writer.add_scalar("loss/pred",       m["loss_pred"],     epoch)
        writer.add_scalar("loss/var",        m["loss_var"],      epoch)
        writer.add_scalar("loss/cov",        m["loss_cov"],      epoch)
        writer.add_scalar("metric/cosine_sim",    m["cosine_sim"],    epoch)
        writer.add_scalar("metric/effective_rank", m["effective_rank"], epoch)
        writer.add_scalar("metric/norm_l2_error", m["norm_l2_error"], epoch)
        writer.add_scalar("train/lr",        current_lr,         epoch)

        # --- CSV ---
        append_csv_log(cfg.log_csv, {
            "epoch":         epoch,
            "loss_total":    round(m["loss_total"], 6),
            "loss_pred":     round(m["loss_pred"], 6),
            "loss_var":      round(m["loss_var"], 6),
            "loss_cov":      round(m["loss_cov"], 6),
            "cosine_sim":    round(m["cosine_sim"], 6),
            "effective_rank": round(m["effective_rank"], 4),
            "norm_l2_error": round(m["norm_l2_error"], 6),
            "time_s":        round(elapsed, 2),
        })

        # --- Save best checkpoint ---
        if m["cosine_sim"] > best_cos:
            best_cos = m["cosine_sim"]
            save_checkpoint(model, os.path.join(cfg.save_dir, "best_model.pt"), epoch, m)
            print(f"       └─ 🏆 New best! cosine_sim={best_cos:.4f} → saved best_model.pt")

    # --- Save final checkpoint ---
    save_checkpoint(model, os.path.join(cfg.save_dir, "last_model.pt"), cfg.epochs, m)
    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best cosine_sim : {best_cos:.4f}")
    print(f"  Checkpoints     : {cfg.save_dir}")
    print(f"  TensorBoard     : tensorboard --logdir {cfg.tb_dir}")
    print(f"{'='*60}\n")

    writer.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LatentDrive latent predictor")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a checkpoint to resume training from")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of epochs from Config")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size from Config")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate from Config")
    args = parser.parse_args()

    cfg = Config()
    if args.epochs     is not None: cfg.epochs     = args.epochs
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.lr         is not None: cfg.lr         = args.lr

    train(cfg, resume_from=args.resume)
