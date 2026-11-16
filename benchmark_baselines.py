"""
benchmark_baselines.py — Baseline Comparison Suite for LatentDrive
==================================================================
Compares the LatentPredictor against simple baselines on one held-out,
log-disjoint split (inner-val by default; `--split test` must be explicit):

  1. Predict-the-mean : z_pred = μ_train (training-set centroid)
  2. Copy-the-past    : z_pred = z_past (assumes nothing changes)
  3. Ridge Δz         : z_pred = z_past + Ridge(z_past), a linear model of the
                        change, fit on training scenes with alpha chosen by
                        GroupKFold over training scenes
  4. LatentPredictor  : z_pred = predictor(context), rebuilt from its checkpoint

All methods are scored on the same pairs (non-overlapping by default).
R² is measured relative to the training-set centroid, so predict-the-mean
scores exactly 0 by construction.

Usage:
  python benchmark_baselines.py
  python benchmark_baselines.py --split test
"""

import argparse
import os
import sys

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.common import get_device, set_seed
from src.evaluation import add_eval_args, load_eval_context, predict, split_summary, warn_if_test
from src.metrics import (
    centered_cosine_similarity,
    cosine_similarity,
    effective_rank,
    normalized_l2_error,
    r2_score_latent,
)
from src.model import to_vector

RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def fit_ridge_delta(z_past: np.ndarray, z_future: np.ndarray, groups: list[str]):
    """Ridge regression of Δz = z_future − z_past on z_past, alpha chosen by GroupKFold over scenes."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    delta = z_future - z_past
    scene_ids = np.array([sorted(set(groups)).index(g) for g in groups])
    n_splits = min(5, len(set(groups)))
    best_alpha, best_score = RIDGE_ALPHAS[0], -np.inf
    if n_splits >= 2:
        for alpha in RIDGE_ALPHAS:
            scores = []
            for tr, va in GroupKFold(n_splits=n_splits).split(z_past, delta, scene_ids):
                model = Ridge(alpha=alpha).fit(z_past[tr], delta[tr])
                pred = z_past[va] + model.predict(z_past[va])
                scores.append(-np.mean((pred - z_future[va]) ** 2))
            if np.mean(scores) > best_score:
                best_alpha, best_score = alpha, float(np.mean(scores))
    return Ridge(alpha=best_alpha).fit(z_past, delta), best_alpha


def report(name, pred, target, mu):
    print(f"{name:<34} | {cosine_similarity(pred, target):<8.4f} | "
          f"{centered_cosine_similarity(pred, target, mu=mu):<11.4f} | "
          f"{r2_score_latent(pred, target, mu=mu):<10.4f} | {normalized_l2_error(pred, target):<8.4f} | "
          f"{effective_rank(pred):<6.1f}")


def main():
    parser = add_eval_args(argparse.ArgumentParser(description="LatentDrive baseline comparison"))
    args = parser.parse_args()
    set_seed(7)
    device = get_device()

    ctx = load_eval_context(args.ckpt_path, args.cache_path, args.data_root, device)
    warn_if_test(args.split, "benchmark_baselines.py")
    split = ctx.split(args.split, non_overlapping=not args.all_pairs)
    if len(split) == 0:
        sys.exit(f"No {args.split} pairs available for this configuration.")

    mu = ctx.mu_train
    target = to_vector(split.z_future)
    copy_pred = to_vector(split.z_past)

    tr_past = to_vector(ctx.train.z_past).numpy()
    tr_future = to_vector(ctx.train.z_future).numpy()
    ridge, alpha = fit_ridge_delta(tr_past, tr_future, ctx.train.scenes)
    ridge_pred = copy_pred + torch.from_numpy(ridge.predict(copy_pred.numpy())).float()

    model_pred = to_vector(predict(ctx.model, split, device))

    print(f"\n{'='*92}")
    print("  LatentDrive — Baseline Comparison Benchmark")
    print(f"{'='*92}")
    print(f"  Cache      : {ctx.cache_path} (dt={ctx.dt:.4f}s, lookahead={ctx.lookahead_s:.2f}s)")
    print(f"  Predictor  : {ctx.cfg}")
    print(f"  Train      : {len(ctx.train)} pairs | Ridge alpha (GroupKFold over train scenes): {alpha:g}")
    print(f"  {split_summary(ctx, args.split, split)}{'' if args.all_pairs else ' (non-overlapping)'}")

    print(f"\n{'Method':<34} | {'Raw cos':<8} | {'Centered ρ':<11} | {'R² vs μ_train':<10} | {'Rel L2':<8} | {'Rank':<6}")
    print("-" * 92)
    report("1. Predict-the-mean (centroid)", mu.expand_as(target), target, mu)
    report("2. Copy-the-past", copy_pred, target, mu)
    report("3. Ridge Δz from z_past", ridge_pred, target, mu)
    report("4. LatentPredictor", model_pred, target, mu)
    print("-" * 92)
    print("  • Predict-the-mean scores 0 centered ρ and 0 R² by construction.")
    print("  • Raw cosine is inflated (> 0.96) for every method by the component all frames share.")
    print("  • If the ridge row matches the LatentPredictor, the transformer adds nothing over a linear model.")
    print(f"{'='*92}\n")


if __name__ == "__main__":
    main()
