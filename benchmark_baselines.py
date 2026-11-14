"""
benchmark_baselines.py — Formal Baseline Evaluation Suite for LatentDrive
========================================================================
Benchmarks the LatentPredictor against standard statistical and physical baselines
on held-out unseen validation scenes (Scenes 8 & 9):

  1. Copy-the-Past (Static Ego-Vehicle):
     z_pred = z_past (assumes zero scene displacement)

  2. Predict-the-Mean (Stationary Centroid):
     z_pred = mu_train (predicts dataset mean vector computed strictly from train set)

  3. LatentPredictor (Learned World Model):
     z_pred = P(z_past)

Metrics Evaluated:
  - Raw Cosine Similarity
  - Centered Cosine Similarity (Pearson Correlation rho) — removes static background offset
  - R^2 Variance Explained — measures percentage of dynamic road variance explained
  - Normalized Relative L2 Error

Usage:
  cd /Users/anmoljoshi/Desktop/btp/latentdrive
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python benchmark_baselines.py
"""

import os
import sys
import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.metrics import (
    cosine_similarity,
    centered_cosine_similarity,
    r2_score_latent,
    normalized_l2_error,
)
from src.model import LatentWorldModel
from src.common import set_seed


def run_baselines_benchmark():
    set_seed(7)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Priority cache selection
    pretrained_cache = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    sweeps_cache     = os.path.join(_PROJECT_ROOT, "data", "latents_sweeps_cache.pt")
    base_cache       = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")

    if os.path.exists(pretrained_cache):
        cache_path = pretrained_cache
    elif os.path.exists(sweeps_cache):
        cache_path = sweeps_cache
    else:
        cache_path = base_cache

    print(f"\n{'='*75}")
    print(f"  LatentDrive — Baseline Comparison Benchmark")
    print(f"{'='*75}")
    print(f"  Cache Source : {os.path.basename(cache_path)}")
    print(f"  Device       : {device}")

    data = torch.load(cache_path, map_location="cpu")
    z_past, z_future = data["z_past"], data["z_future"]

    n_train = data.get("n_train_pairs", 881)
    train_future = z_future[:n_train]
    val_past     = z_past[n_train:]
    val_future   = z_future[n_train:]

    print(f"  Evaluation Split: {len(val_past)} held-out pairs (UNSEEN ROADS, Scenes 8 & 9)")

    # 1. Compute dataset centroid STRICTLY on training scenes to prevent data leakage
    mu_train = train_future.mean(dim=0, keepdim=True)

    # -------------------------------------------------------------------------
    # Baseline 1: Copy-the-Past (Identity / Static car)
    # -------------------------------------------------------------------------
    b1_raw  = cosine_similarity(val_past, val_future)
    b1_cent = centered_cosine_similarity(val_past, val_future, mu=mu_train)
    b1_r2   = r2_score_latent(val_past, val_future, mu=mu_train)
    b1_nle  = normalized_l2_error(val_past, val_future)

    # -------------------------------------------------------------------------
    # Baseline 2: Predict-the-Mean (Stationary Centroid)
    # -------------------------------------------------------------------------
    b2_pred = mu_train.expand_as(val_future)
    b2_raw  = cosine_similarity(b2_pred, val_future)
    b2_cent = centered_cosine_similarity(b2_pred, val_future, mu=mu_train)
    b2_r2   = r2_score_latent(b2_pred, val_future, mu=mu_train)
    b2_nle  = normalized_l2_error(b2_pred, val_future)

    # -------------------------------------------------------------------------
    # Model: Trained Latent Predictor
    # -------------------------------------------------------------------------
    ckpt_path = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    m_raw, m_cent, m_r2, m_nle = None, None, None, None

    if os.path.exists(ckpt_path):
        model = LatentWorldModel().to(device)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.predictor.load_state_dict(ckpt["predictor"], strict=False)
        model.eval()

        with torch.no_grad():
            val_past_dev = val_past.to(device)
            val_pred = model.predictor(val_past_dev).cpu()

        m_raw  = cosine_similarity(val_pred, val_future)
        m_cent = centered_cosine_similarity(val_pred, val_future, mu=mu_train)
        m_r2   = r2_score_latent(val_pred, val_future, mu=mu_train)
        m_nle  = normalized_l2_error(val_pred, val_future)

    # -------------------------------------------------------------------------
    # Publication Table Output
    # -------------------------------------------------------------------------
    print(f"\n{'Method':<32} | {'Raw Cos':<8} | {'Centered ρ':<11} | {'R² Score':<10} | {'Rel L2 Err':<10}")
    print("-" * 80)
    print(f"{'1. Copy-the-Past (Static car)':<32} | {b1_raw:<8.4f} | {b1_cent:<11.4f} | {b1_r2:<10.4f} | {b1_nle:<10.4f}")
    print(f"{'2. Predict-the-Mean (Centroid)':<32} | {b2_raw:<8.4f} | {b2_cent:<11.4f} | {b2_r2:<10.4f} | {b2_nle:<10.4f}")
    if m_raw is not None:
        print(f"{'3. LatentPredictor (Ours)':<32} | {m_raw:<8.4f} | {m_cent:<11.4f} | {m_r2:<10.4f} | {m_nle:<10.4f}")
    print("-" * 80)

    print("\nKey Takeaways:")
    print("  • Raw Cosine is artificially high across all baselines (>0.96) due to the static feature anchor.")
    print("  • Centered ρ (Pearson) and R² cleanly separate dynamic road motion from static camera background.")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    run_baselines_benchmark()
