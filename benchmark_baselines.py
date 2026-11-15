"""
benchmark_baselines.py — Formal Baseline Evaluation Suite for LatentDrive
========================================================================
Benchmarks the LatentPredictor against standard statistical and physical baselines
on held-out log-disjoint partitions (Inner-Val and Test):

  1. Predict-the-Mean (Stationary Centroid):
     z_pred = mu_train (predicts dataset mean vector computed strictly from train set)

  2. Copy-the-Past (Static Ego-Vehicle):
     z_pred = z_past (assumes zero scene displacement)

  3. LatentPredictor (Learned World Model):
     z_pred = P(z_past) = z_past + delta(z_past)

Metrics Evaluated:
  - Raw Cosine Similarity
  - Centered Cosine Similarity (Pearson Correlation rho)
  - R^2 Variance Explained (overall & per-dimension)
  - Normalized Relative L2 Error
  - Effective Representation Rank

Usage:
  cd /Users/anmoljoshi/Desktop/btp/latentdrive
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python benchmark_baselines.py
"""

import os
import sys
import torch
import torch.nn as nn
from nuscenes.nuscenes import NuScenes

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.metrics import (
    cosine_similarity,
    centered_cosine_similarity,
    r2_score_latent,
    normalized_l2_error,
    effective_rank,
)
from src.model import LatentPredictor
from src.splits import get_mini_splits, get_trainval_splits
from src.common import validate_cache, get_device, set_seed


def evaluate_split(name: str, z_past: torch.Tensor, z_future: torch.Tensor, mu_train: torch.Tensor, predictor: LatentPredictor | None, device: torch.device):
    # Baseline 1: Copy-the-Past
    b1_raw  = cosine_similarity(z_past, z_future)
    b1_cent = centered_cosine_similarity(z_past, z_future, mu=mu_train)
    b1_r2   = r2_score_latent(z_past, z_future, mu=mu_train)
    b1_nle  = normalized_l2_error(z_past, z_future)
    b1_rank = effective_rank(z_past)

    # Baseline 2: Predict-the-Mean
    b2_pred = mu_train.expand_as(z_future)
    b2_raw  = cosine_similarity(b2_pred, z_future)
    b2_cent = centered_cosine_similarity(b2_pred, z_future, mu=mu_train)
    b2_r2   = r2_score_latent(b2_pred, z_future, mu=mu_train)
    b2_nle  = normalized_l2_error(b2_pred, z_future)
    b2_rank = effective_rank(b2_pred)

    m_raw, m_cent, m_r2, m_nle, m_rank = None, None, None, None, None
    if predictor is not None:
        with torch.no_grad():
            z_pred = predictor(z_past.to(device)).cpu()
        m_raw  = cosine_similarity(z_pred, z_future)
        m_cent = centered_cosine_similarity(z_pred, z_future, mu=mu_train)
        m_r2   = r2_score_latent(z_pred, z_future, mu=mu_train)
        m_nle  = normalized_l2_error(z_pred, z_future)
        m_rank = effective_rank(z_pred)

    print(f"\n[{name} Partition — N = {len(z_past)} pairs]")
    print(f"{'Method':<32} | {'Raw Cos':<8} | {'Centered ρ':<11} | {'R² Score':<10} | {'Rel L2':<8} | {'Rank':<6}")
    print("-" * 88)
    print(f"{'1. Predict-the-Mean (Centroid)':<32} | {b2_raw:<8.4f} | {b2_cent:<11.4f} | {b2_r2:<10.4f} | {b2_nle:<8.4f} | {b2_rank:<6.1f}")
    print(f"{'2. Copy-the-Past (Static car)':<32} | {b1_raw:<8.4f} | {b1_cent:<11.4f} | {b1_r2:<10.4f} | {b1_nle:<8.4f} | {b1_rank:<6.1f}")
    if m_raw is not None:
        print(f"{'3. LatentPredictor (Ours)':<32} | {m_raw:<8.4f} | {m_cent:<11.4f} | {m_r2:<10.4f} | {m_nle:<8.4f} | {m_rank:<6.1f}")
    print("-" * 88)


def run_baselines_benchmark():
    set_seed(7)
    device = get_device()

    cache_path = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Latent cache missing at: {cache_path}")

    data = torch.load(cache_path, map_location="cpu")
    validate_cache(data)

    dt = data.get("dt", 0.0843)
    clip_len = data.get("clip_len", 8)
    step_lookahead = dt * clip_len

    print(f"\n{'='*78}")
    print(f"  LatentDrive — Baseline Comparison Benchmark")
    print(f"{'='*78}")
    print(f"  Cache Source : {os.path.basename(cache_path)}")
    print(f"  Model ID     : {data.get('model_id')}")
    print(f"  Sampling dt  : {dt:.4f}s ({step_lookahead:.2f}s lookahead)")
    print(f"  Device       : {device}")

    z_past, z_future = data["z_past"], data["z_future"]
    scene_names = data["scene_names"]

    # Log-disjoint splits
    nusc = NuScenes(version="v1.0-mini", dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"), verbose=False)
    split_info = get_mini_splits(nusc)

    train_scenes     = set(split_info["train"])
    inner_val_scenes = set(split_info["inner_val"])
    test_scenes      = set(split_info["test"])

    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    val_mask   = torch.tensor([s in inner_val_scenes for s in scene_names], dtype=torch.bool)
    test_mask  = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    tr_past, tr_future     = z_past[train_mask], z_future[train_mask]
    val_past, val_future   = z_past[val_mask], z_future[val_mask]
    test_past, test_future = z_past[test_mask], z_future[test_mask]

    print(f"  Split counts : Train={len(tr_past)} | Inner-Val={len(val_past)} | Test={len(test_past)}")

    # 1. Compute training centroid STRICTLY on training scenes
    mu_train = tr_future.float().mean(dim=0, keepdim=True)

    # 2. Load predictor only (P2-8)
    ckpt_path = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    predictor = None
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        m_cfg = ckpt.get("config", {})
        predictor = LatentPredictor(
            embed_dim=m_cfg.get("embed_dim", 768),
            hidden_dim=m_cfg.get("hidden_dim", 512),
            num_layers=m_cfg.get("num_layers", 3),
            num_heads=m_cfg.get("num_heads", 4),
        ).to(device)
        predictor.load_state_dict(ckpt["predictor"], strict=True)
        predictor.eval()
        print(f"  Loaded predictor weights from: {ckpt_path}")

    # Evaluate across partitions
    evaluate_split("Inner-Val (Unseen Log)", val_past, val_future, mu_train, predictor, device)
    evaluate_split("Test Set (Untouched Benchmark)", test_past, test_future, mu_train, predictor, device)

    print("\nKey Takeaways:")
    print("  • Predict-the-Mean yields exactly 0.0 Centered ρ and 0.0 R² by definition of the metric.")
    print("  • Raw Cosine is artificially elevated (>0.96) across all methods by static background representation.")
    print("  • Effective Rank measures dimensional participation; healthy representation avoids dimensional collapse.")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    run_baselines_benchmark()
