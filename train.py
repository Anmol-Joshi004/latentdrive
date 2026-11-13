"""
train.py — LatentDrive Training Loop (Optimized with Latent Caching)
====================================================================
Trains a LatentPredictor to predict future driving scene latents
from past driving scene latents, using a frozen V-JEPA 2 encoder.

Speed Optimization:
    Since the V-JEPA encoder is 100% frozen, the latent representations
    for all 254 pairs are pre-extracted ONCE into `data/latents_cache.pt`.
    Training the 3-layer predictor on cached latents takes ~5 seconds for 50 epochs!

Architecture:
    z_past [768] → [Predictor (trainable)] → z_pred [768]
    Target: z_future [768] (from frozen V-JEPA 2 teacher)

Loss (3 terms):
    L_pred  = SmoothL1(z_pred, z_future)       main prediction loss
    L_var   = SigReg variance penalty           prevents collapse (all-zeros)
    L_cov   = SigReg covariance penalty         prevents redundancy (correlated dims)
    L_total = L_pred + L_var + L_cov

Usage:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python train.py --epochs 50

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
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

# ---------------------------------------------------------------------------
# Fix import paths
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
    clip_len      = 8          # frames per clip (must match model.py NUM_FRAMES)
    step          = 1          # sliding window step
    cache_path    = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")

    # Model
    embed_dim     = 768        # ViT-Base latent dimension
    hidden_dim    = 512        # Predictor hidden size
    num_layers    = 3          # Predictor Transformer depth

    # Training
    epochs        = 50
    batch_size    = 8
    lr            = 1e-4
    weight_decay  = 1e-4
    num_workers   = 0

    # Loss weights
    lambda_pred   = 1.0        # prediction loss (SmoothL1) weight
    alpha_var     = 25.0       # SigReg variance loss weight
    beta_cov      = 1.0        # SigReg covariance loss weight

    # Logging
    log_every     = 1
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
    """
    Extract latents once with the frozen encoder and cache to disk.
    If cache already exists, load directly for instant training.
    """
    if os.path.exists(cfg.cache_path):
        print(f"[Cache] Found pre-extracted latents at: {cfg.cache_path}")
        data = torch.load(cfg.cache_path, map_location="cpu")
        z_past = data["z_past"]
        z_future = data["z_future"]
        print(f"  Loaded {len(z_past)} cached pairs ({z_past.shape[1]} dims)")
        return z_past, z_future

    print(f"[Cache] First-time setup: Pre-extracting latents from nuScenes mini clips...")
    raw_dataset = NuScenesLatentDataset(
        dataroot=cfg.data_root,
        version=cfg.version,
        clip_len=cfg.clip_len,
        step=cfg.step,
        verbose=False,
    )
    raw_loader = DataLoader(raw_dataset, batch_size=8, shuffle=False, num_workers=0, drop_last=False)

    model.eval()
    z_past_list, z_future_list = [], []

    print(f"  Extracting representations for {len(raw_dataset)} temporal pairs...")
    with torch.no_grad():
        for i, batch in enumerate(raw_loader):
            past = batch["past"].to(device)
            future = batch["future"].to(device)

            zp = model.encoder(past)
            zf = model.encoder(future)

            z_past_list.append(zp.cpu())
            z_future_list.append(zf.cpu())
            if (i + 1) % 5 == 0 or (i + 1) == len(raw_loader):
                processed = min((i + 1) * 8, len(raw_dataset))
                print(f"    Progress: {processed}/{len(raw_dataset)} pairs encoded")

    z_past = torch.cat(z_past_list, dim=0)
    z_future = torch.cat(z_future_list, dim=0)

    os.makedirs(os.path.dirname(cfg.cache_path), exist_ok=True)
    torch.save({"z_past": z_past, "z_future": z_future}, cfg.cache_path)
    print(f"[Cache] Saved pre-extracted latents ({z_past.shape}) to: {cfg.cache_path}\n")
    return z_past, z_future


def build_latent_dataloader(z_past: torch.Tensor, z_future: torch.Tensor, cfg: Config):
    """Build fast in-memory DataLoader over cached latent vectors."""
    dataset = TensorDataset(z_past, z_future)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
    )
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
            "epoch", "loss_total", "loss_pred", "loss_var", "loss_cov",
            "cosine_sim", "effective_rank", "norm_l2_error", "time_s",
        ])
        writer.writeheader()


def append_csv_log(path: str, row: dict):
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
            z_past_b   = z_past_b.to(device)    # [B, 768]
            z_future_b = z_future_b.to(device)  # [B, 768]

            # Forward pass through LatentPredictor only (fast!)
            z_pred = model.predictor(z_past_b)

            # Compute losses
            loss_pred = pred_loss_fn(z_pred, z_future_b)
            loss_var, loss_cov = reg(z_pred, z_future_b)
            loss_total = cfg.lambda_pred * loss_pred + loss_var + loss_cov

            # Optimization step
            if train:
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
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg: Config, resume_from: str | None = None):
    device = cfg.get_device()
    print(f"\n{'='*60}")
    print(f"  LatentDrive Training (Cached Latents)")
    print(f"{'='*60}")
    print(f"  Device       : {device}")
    print(f"  Epochs       : {cfg.epochs}")
    print(f"  Batch size   : {cfg.batch_size}")
    print(f"  LR           : {cfg.lr}")
    print(f"  Loss weights : pred={cfg.lambda_pred}, var={cfg.alpha_var}, cov={cfg.beta_cov}")

    # ---- Model ----
    print(f"\n[1/4] Building model...")
    model = LatentWorldModel(
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
    ).to(device)
    print(f"  Trainable params (predictor): {model.num_trainable_params():,}")
    print(f"  Total params (enc + pred)   : {model.num_total_params():,}")

    # ---- Dataset & Cache ----
    print(f"\n[2/4] Setting up latent representations...")
    z_past, z_future = get_or_create_latent_cache(model, cfg, device)
    dataset, loader = build_latent_dataloader(z_past, z_future, cfg)
    print(f"  Pairs  : {len(dataset)}")
    print(f"  Batches: {len(loader)} per epoch (drop_last=True)")

    # ---- Optimizer & Regulariser ----
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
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

    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        m = run_epoch(model, loader, optimizer, reg, device, cfg, train=True)
        scheduler.step()

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"{epoch:>5} | {m['loss_total']:>8.4f} | {m['loss_pred']:>7.4f} | "
            f"{m['loss_var']:>7.4f} | {m['loss_cov']:>7.4f} | "
            f"{m['cosine_sim']:>7.4f} | {m['effective_rank']:>6.1f} | "
            f"{m['norm_l2_error']:>6.4f} | {current_lr:.2e}",
            flush=True
        )

        writer.add_scalar("loss/total",           m["loss_total"],     epoch)
        writer.add_scalar("loss/pred",            m["loss_pred"],      epoch)
        writer.add_scalar("loss/var",             m["loss_var"],       epoch)
        writer.add_scalar("loss/cov",             m["loss_cov"],       epoch)
        writer.add_scalar("metric/cosine_sim",    m["cosine_sim"],     epoch)
        writer.add_scalar("metric/effective_rank", m["effective_rank"], epoch)
        writer.add_scalar("metric/norm_l2_error", m["norm_l2_error"],  epoch)
        writer.add_scalar("train/lr",             current_lr,          epoch)

        append_csv_log(cfg.log_csv, {
            "epoch":          epoch,
            "loss_total":     round(m["loss_total"], 6),
            "loss_pred":      round(m["loss_pred"], 6),
            "loss_var":       round(m["loss_var"], 6),
            "loss_cov":       round(m["loss_cov"], 6),
            "cosine_sim":     round(m["cosine_sim"], 6),
            "effective_rank": round(m["effective_rank"], 4),
            "norm_l2_error":  round(m["norm_l2_error"], 6),
            "time_s":         round(elapsed, 4),
        })

        if m["cosine_sim"] > best_cos:
            best_cos = m["cosine_sim"]
            save_checkpoint(model, os.path.join(cfg.save_dir, "best_model.pt"), epoch, m)

    save_checkpoint(model, os.path.join(cfg.save_dir, "last_model.pt"), cfg.epochs, m)
    total_time = time.time() - t_start

    print(f"\n{'='*60}")
    print(f"  Training complete in {total_time:.1f} seconds!")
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
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.epochs     is not None: cfg.epochs     = args.epochs
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.lr         is not None: cfg.lr         = args.lr

    train(cfg, resume_from=args.resume)
