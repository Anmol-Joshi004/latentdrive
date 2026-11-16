"""
eval_probe_pose.py — Metric Ego-Motion Probe
============================================
Decodes the ego vehicle's future displacement [Δx_long, Δy_lat] (meters, in the
ego frame at the prediction anchor) from latent representations.

Probes (ridge and a 2-layer MLP) are fit on TRUE future latents of the training
scenes, then applied to:
  1. true z_future   (upper bound for this representation)
  2. predicted z     (the LatentPredictor)
  3. z_past          (feature baseline: the current clip)
Grid-pooled latents are flattened before probing.

Physical baselines:
  - Zero motion (static car)
  - Mean training trajectory
  - Constant velocity: past displacement scaled by future/past duration
    (8 vs 7 frame intervals for 8-frame clips)

Ego displacements come from the latent cache, so labels always line up with
the cached latents. Evaluates inner-val by default; `--split test` must be explicit.
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.common import get_device, set_seed
from src.evaluation import add_eval_args, ensure_results_dir, load_eval_context, predict, split_summary, warn_if_test


class MLPProbe(nn.Module):
    """2-layer MLP probe mapping a latent to 2D metric displacement [Δx_long, Δy_lat]."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def probe_features(z: torch.Tensor) -> np.ndarray:
    return z.flatten(1).numpy()


def constant_velocity(ego_past: torch.Tensor, past_dur: torch.Tensor, future_dur: torch.Tensor) -> np.ndarray:
    scale = (future_dur / past_dur.clamp_min(1e-6)).unsqueeze(1)
    return (ego_past * scale).numpy()


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import pearsonr

    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(pearsonr(a, b)[0])


def row(name, y_true, y_hat, r=None):
    fde = np.linalg.norm(y_true - y_hat, axis=1).mean()
    fwd = np.abs(y_true[:, 0] - y_hat[:, 0]).mean()
    lat = np.abs(y_true[:, 1] - y_hat[:, 1]).mean()
    r_txt = "N/A" if r is None else f"{r:.4f}"
    print(f"{name:<38} | {fde:<12.2f} | {fwd:<12.2f} | {lat:<12.2f} | {r_txt:<11}")
    return fde


def main():
    args = add_eval_args(argparse.ArgumentParser(description="LatentDrive metric ego-motion probe")).parse_args()
    set_seed(7)
    device = get_device()

    ctx = load_eval_context(args.ckpt_path, args.cache_path, args.data_root, device)
    warn_if_test(args.split, "eval_probe_pose.py")
    split = ctx.split(args.split, non_overlapping=not args.all_pairs)
    if len(split) == 0:
        sys.exit(f"No {args.split} pairs available for this configuration.")
    train = ctx.train

    print(f"\n{'='*92}")
    print("  LatentDrive — Metric Ego-Motion Probe")
    print(f"{'='*92}")
    print(f"  Predictor : {ctx.cfg}")
    if ctx.cfg.use_ego_motion:
        print("  [!] This predictor receives past ego motion as input: results are vision + odometry.")
    print(f"  Train     : {len(train)} pairs across {len(set(train.scenes))} scenes")
    print(f"  {split_summary(ctx, args.split, split)} | lookahead {ctx.lookahead_s:.2f}s")

    y_tr = train.ego_future.numpy()
    y = split.ego_future.numpy()
    X_tr = probe_features(train.z_future)
    X_true = probe_features(split.z_future)
    X_past = probe_features(split.z_past)
    X_pred = probe_features(predict(ctx.model, split, device))

    # Ridge probe fit on true training latents, alpha chosen by GroupKFold over training scenes
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_tr)
    Xs_tr = scaler.transform(X_tr)
    scene_order = sorted(set(train.scenes))
    groups = np.array([scene_order.index(s) for s in train.scenes])
    best_alpha, best_score = 10.0, -np.inf
    n_splits = min(5, len(scene_order))
    if n_splits >= 2:
        for alpha in (1.0, 10.0, 100.0, 1000.0):
            scores = [Ridge(alpha=alpha).fit(Xs_tr[tr], y_tr[tr]).score(Xs_tr[va], y_tr[va])
                      for tr, va in GroupKFold(n_splits=n_splits).split(Xs_tr, y_tr, groups)]
            if np.mean(scores) > best_score:
                best_alpha, best_score = alpha, float(np.mean(scores))
    ridge = Ridge(alpha=best_alpha).fit(Xs_tr, y_tr)
    y_from_true = ridge.predict(scaler.transform(X_true))
    y_from_past = ridge.predict(scaler.transform(X_past))
    y_from_pred = ridge.predict(scaler.transform(X_pred))

    # 2-layer MLP probe on true training latents
    mlp = MLPProbe(in_dim=X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xs_tr).float(), torch.from_numpy(y_tr).float()),
                        batch_size=32, shuffle=True)
    mlp.train()
    for _ in range(40):
        for bx, by in loader:
            loss = nn.functional.mse_loss(mlp(bx.to(device)), by.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    mlp.eval()
    with torch.no_grad():
        y_mlp_pred = mlp(torch.from_numpy(scaler.transform(X_pred)).float().to(device)).cpu().numpy()

    mean_motion = y_tr.mean(axis=0, keepdims=True)
    y_cv = constant_velocity(split.ego_past, split.past_duration, split.future_duration)

    print(f"\n  Ridge alpha (GroupKFold over train scenes): {best_alpha:g}")
    print(f"\n{'Method / representation':<38} | {'FDE (m)':<12} | {'Fwd err (m)':<12} | {'Lat err (m)':<12} | {'Pearson r':<11}")
    print("-" * 96)
    row("Static (zero motion)", y, np.zeros_like(y))
    fde_mean = row("Mean training trajectory", y, np.repeat(mean_motion, len(y), axis=0))
    fde_cv = row("Constant velocity (odometry)", y, y_cv, pearson(y[:, 0], y_cv[:, 0]))
    print("-" * 96)
    row("Ridge probe on true z_future (bound)", y, y_from_true, pearson(y[:, 0], y_from_true[:, 0]))
    row("Ridge probe on z_past", y, y_from_past, pearson(y[:, 0], y_from_past[:, 0]))
    fde_pred = row("Ridge probe on predicted z", y, y_from_pred, pearson(y[:, 0], y_from_pred[:, 0]))
    row("MLP probe on predicted z", y, y_mlp_pred, pearson(y[:, 0], y_mlp_pred[:, 0]))
    print("-" * 96)
    print("  Constant velocity uses ego odometry; the probes decode motion from vision latents only.")
    print(f"{'='*92}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_fig = os.path.join(ensure_results_dir(), f"pose_probe_{args.split}.png")
    fde_pred_all = np.linalg.norm(y - y_from_pred, axis=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    ax1.scatter(y[:, 0], y_from_pred[:, 0], alpha=0.6, edgecolors="none", s=35, label=f"{args.split} (N={len(y)})")
    lo, hi = min(y[:, 0].min(), y_from_pred[:, 0].min()), max(y[:, 0].max(), y_from_pred[:, 0].max())
    ax1.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="1:1")
    ax1.set_xlabel("Ground-truth forward displacement (m)")
    ax1.set_ylabel("Probe-decoded displacement (m)")
    ax1.set_title(f"Decoded forward motion from predicted z (r = {pearson(y[:, 0], y_from_pred[:, 0]):.3f})")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax2.hist(fde_pred_all, bins=25, alpha=0.7, edgecolor="black", label="Ridge probe on predicted z")
    ax2.axvline(fde_pred, color="red", linestyle="--", linewidth=2.0, label=f"Probe FDE {fde_pred:.2f} m")
    ax2.axvline(fde_cv, color="blue", linestyle="-.", linewidth=2.0, label=f"Constant velocity {fde_cv:.2f} m")
    ax2.axvline(fde_mean, color="gray", linestyle=":", linewidth=2.0, label=f"Mean trajectory {fde_mean:.2f} m")
    ax2.set_xlabel("Final displacement error (m)")
    ax2.set_ylabel("Pair count")
    ax2.set_title(f"FDE over {ctx.lookahead_s:.2f}s on {args.split}")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved figure to: {out_fig}")


if __name__ == "__main__":
    main()
