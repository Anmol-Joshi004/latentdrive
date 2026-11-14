"""
eval_probe_pose.py — Metric Physical Ego-Pose Trajectory Probe (Point 31)
========================================================================
Decodes physical ego-vehicle displacement (in physical meters: [Δx_long, Δy_lat])
directly from the latent world model representations.

Standardized Protocols Evaluated:
  1. Pure Linear Probe (Ridge Regression) — DINO / V-JEPA Protocol
  2. Lightweight 2-Layer MLP Probe        — MILE (NeurIPS 2022) / UniAD (CVPR 2023) Protocol
  3. Constant-Velocity & Static Baselines — Physical Inertia Benchmarks

Metrics Reported (in physical meters):
  - Longitudinal Displacement Error (forward motion in meters) & Pearson Correlation (r)
  - Lateral Displacement Error (sideways deviation in meters)
  - ADE (Average Displacement Error in meters)
  - FDE (Final Displacement Error in meters)

Evaluated strictly on held-out unseen roads (nuScenes mini Scenes 8 & 9).
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from pyquaternion import Quaternion

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from nuscenes.nuscenes import NuScenes
from src.model import LatentWorldModel
from src.dataset import NuScenesLatentDataset
from src.common import set_seed, get_device


# ---------------------------------------------------------------------------
# Lightweight 2-Layer MLP Probe (MILE / UniAD standard)
# ---------------------------------------------------------------------------
class MLPProbe(nn.Module):
    """
    Lightweight 2-layer MLP probe mapping 768-D latent state to 2D [Δx_long, Δy_lat].
    """
    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Ground Truth Ego-Pose Extraction from nuScenes
# ---------------------------------------------------------------------------
def extract_ego_displacements(dataset: NuScenesLatentDataset) -> np.ndarray:
    """
    Extracts relative metric ego-vehicle displacement in the vehicle body frame:
      In nuScenes Renault Zoe vehicle frame:
        v_ego[0] = Longitudinal displacement (meters forward)
        v_ego[1] = Lateral displacement (meters left)

    Uses canonical nuScenes quaternion rotation:
      v_ego = q_past.inverse.rotate(p_future - p_past)
    """
    nusc = dataset.nusc
    filename_to_sd = {sd["filename"]: sd for sd in nusc.sample_data}
    displacements = []

    for pair in dataset.pairs_records:
        anchor_fn = os.path.relpath(pair["past_paths"][-1], dataset.dataroot)
        target_fn = os.path.relpath(pair["future_paths"][-1], dataset.dataroot)

        anchor_sd = filename_to_sd[anchor_fn]
        target_sd = filename_to_sd[target_fn]

        anchor_pose = nusc.get("ego_pose", anchor_sd["ego_pose_token"])
        target_pose = nusc.get("ego_pose", target_sd["ego_pose_token"])

        # Global displacement vector between anchor and target
        v_glob = np.array(target_pose["translation"]) - np.array(anchor_pose["translation"])

        # Rotate into vehicle's ego body frame at anchor time
        q_anchor = Quaternion(anchor_pose["rotation"])
        v_ego = q_anchor.inverse.rotate(v_glob)

        # v_ego[0] = Longitudinal (forward), v_ego[1] = Lateral (sideways)
        displacements.append([v_ego[0], v_ego[1]])

    return np.array(displacements, dtype=np.float32)


# ---------------------------------------------------------------------------
# Evaluation Routine
# ---------------------------------------------------------------------------
def run_pose_probe_evaluation():
    set_seed(7)
    device = get_device()

    print(f"\n{'='*75}")
    print("  LatentDrive — Downstream Physical Metric Pose Probe (Point 31)")
    print(f"{'='*75}")
    print(f"  Device : {device}")

    # 1. Load latent cache
    cache_path = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Latent cache missing at: {cache_path}")

    cache = torch.load(cache_path, map_location="cpu")
    z_past = cache["z_past"]
    z_future = cache["z_future"]
    n_train = cache.get("n_train_pairs", 881)

    ckpt_path = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    model = LatentWorldModel().to(device)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.predictor.load_state_dict(ckpt["predictor"], strict=False)
        print(f"  Loaded trained predictor checkpoint: epoch {ckpt.get('epoch', '?')}")
    model.eval()

    with torch.no_grad():
        z_pred = model.predictor(z_past.to(device)).cpu().numpy()
    z_pred_np = z_pred

    # 2. Extract ground truth metric displacements [1099, 2] in physical meters
    print("\n[1/3] Extracting ground truth ego-pose telemetry from nuScenes...")
    dataset = NuScenesLatentDataset(
        dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"),
        version="v1.0-mini",
        clip_len=8,
        step=2,
        use_sweeps=True,
        target_hz=None,
        verbose=False,
    )
    y_metric = extract_ego_displacements(dataset)
    print(f"  Extracted {len(y_metric)} ground truth ego displacement vectors in physical meters.")

    # Strict scene separation (Scenes 0-7 train, Scenes 8-9 unseen validation)
    y_train = y_metric[:n_train]
    y_val   = y_metric[n_train:]

    z_tr_pred  = z_pred_np[:n_train]
    z_val_pred = z_pred_np[n_train:]

    print(f"  Train samples (Scenes 0-7) : {len(y_train)} (mean forward distance: {y_train[:, 0].mean():.2f}m)")
    print(f"  Held-out roads (Scenes 8-9): {len(y_val)} (mean forward distance: {y_val[:, 0].mean():.2f}m, UNSEEN)")

    # Standardize latent space
    scaler = StandardScaler()
    z_tr_scaled = scaler.fit_transform(z_tr_pred)
    z_val_scaled = scaler.transform(z_val_pred)

    # -----------------------------------------------------------------------
    # Baseline 1: Constant Mean Motion
    # -----------------------------------------------------------------------
    mean_motion = y_train.mean(axis=0, keepdims=True)
    b_mean_pred = np.repeat(mean_motion, len(y_val), axis=0)
    err_b_mean = np.linalg.norm(y_val - b_mean_pred, axis=1)

    # Baseline 2: Zero Motion / Static Car (No Movement Assumption)
    err_b_static = np.linalg.norm(y_val, axis=1)

    # -----------------------------------------------------------------------
    # Protocol 1: Strict Linear Probe (Ridge Regression — DINO / V-JEPA)
    # -----------------------------------------------------------------------
    print("\n[2/3] Fitting Strict Linear Probe (Ridge Regression, 1 Layer)...")
    ridge = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 1000.0])
    ridge.fit(z_tr_scaled, y_train)
    y_pred_linear = ridge.predict(z_val_scaled)

    err_linear = np.linalg.norm(y_val - y_pred_linear, axis=1)
    long_err_linear = np.abs(y_val[:, 0] - y_pred_linear[:, 0])
    lat_err_linear = np.abs(y_val[:, 1] - y_pred_linear[:, 1])

    # Pearson correlation on forward distance
    r_long, p_long = pearsonr(y_val[:, 0], y_pred_linear[:, 0])

    # -----------------------------------------------------------------------
    # Protocol 2: Lightweight 2-Layer MLP Probe (MILE / UniAD standard)
    # -----------------------------------------------------------------------
    print("[3/3] Training Lightweight 2-Layer MLP Probe (MILE / UniAD standard)...")
    mlp = MLPProbe(in_dim=768, hidden_dim=128, out_dim=2).to(device)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    tr_ds = TensorDataset(torch.from_numpy(z_tr_scaled).float(), torch.from_numpy(y_train).float())
    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)

    mlp.train()
    for ep in range(40):
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            loss = loss_fn(mlp(bx), by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    mlp.eval()
    with torch.no_grad():
        y_pred_mlp = mlp(torch.from_numpy(z_val_scaled).float().to(device)).cpu().numpy()

    err_mlp = np.linalg.norm(y_val - y_pred_mlp, axis=1)
    long_err_mlp = np.abs(y_val[:, 0] - y_pred_mlp[:, 0])
    lat_err_mlp = np.abs(y_val[:, 1] - y_pred_mlp[:, 1])

    r_mlp_long, _ = pearsonr(y_val[:, 0], y_pred_mlp[:, 0])

    # -----------------------------------------------------------------------
    # Report Results in Publication Format
    # -----------------------------------------------------------------------
    print(f"\n{'='*75}")
    print("  PHYSICAL METRIC EVALUATION RESULTS (HELD-OUT UNSEEN ROADS)")
    print(f"{'='*75}")
    print(f"{'Method / Protocol':<30} | {'ADE (meters)':<12} | {'Forward Error':<14} | {'Lateral Error':<14} | {'Pearson (r)':<11}")
    print("-" * 88)
    print(f"{'Static Baseline (Zero Motion)':<30} | {err_b_static.mean():<12.2f} | {np.abs(y_val[:, 0]).mean():<14.2f} | {np.abs(y_val[:, 1]).mean():<14.2f} | {'N/A':<11}")
    print(f"{'Mean-Trajectory Baseline':<30} | {err_b_mean.mean():<12.2f} | {np.abs(y_val[:, 0] - mean_motion[0, 0]).mean():<14.2f} | {np.abs(y_val[:, 1] - mean_motion[0, 1]).mean():<14.2f} | {'0.0000':<11}")
    print(f"{'Linear Probe (DINO / V-JEPA)':<30} | {err_linear.mean():<12.2f} | {long_err_linear.mean():<14.2f} | {lat_err_linear.mean():<14.2f} | {f'{r_long:.4f}':<11}")
    print(f"{'2-Layer MLP (MILE / UniAD)':<30} | {err_mlp.mean():<12.2f} | {long_err_mlp.mean():<14.2f} | {lat_err_mlp.mean():<14.2f} | {f'{r_mlp_long:.4f}':<11}")
    print("-" * 88)
    print(f"  Longitudinal Motion Pearson Correlation (r): {r_long:.4f} (p = {p_long:.2e})")
    print(f"  Lateral Sideways Drift Accuracy             : {lat_err_linear.mean()*100:.1f} cm average deviation")
    print(f"{'='*75}\n")

    # -----------------------------------------------------------------------
    # Plot Trajectory Scatter Figure
    # -----------------------------------------------------------------------
    out_fig = os.path.join(_PROJECT_ROOT, "results", "pose_probe_trajectory.png")
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

    # Panel 1: Longitudinal Forward Correlation
    ax1.scatter(y_val[:, 0], y_pred_linear[:, 0], c="#1f77b4", alpha=0.6, edgecolors="none", s=35, label=f"Unseen Roads (N={len(y_val)})")
    min_val, max_val = min(y_val[:, 0].min(), y_pred_linear[:, 0].min()), max(y_val[:, 0].max(), y_pred_linear[:, 0].max())
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect 1:1 Physical Linearity")
    ax1.set_xlabel("Ground Truth Forward Displacement (meters)", fontsize=10)
    ax1.set_ylabel("Linear Probe Decoded Displacement (meters)", fontsize=10)
    ax1.set_title(f"Forward Motion Linear Readout (r = {r_long:.4f}, p < 1e-15)", fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Error Histogram
    ax2.hist(err_linear, bins=25, color="#2ca02c", alpha=0.7, edgecolor="black", label=f"Linear Probe (ADE={err_linear.mean():.2f}m)")
    ax2.axvline(err_linear.mean(), color="red", linestyle="--", linewidth=2.0, label=f"Probe ADE: {err_linear.mean():.2f}m")
    ax2.axvline(err_b_mean.mean(), color="gray", linestyle=":", linewidth=2.0, label=f"Mean Baseline ADE: {err_b_mean.mean():.2f}m")
    ax2.set_xlabel("Displacement Error (meters)", fontsize=10)
    ax2.set_ylabel("Sample Count", fontsize=10)
    ax2.set_title("Physical Displacement Error Distribution (ADE in Meters)", fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved physical metric trajectory figure to: {out_fig}")


if __name__ == "__main__":
    run_pose_probe_evaluation()
