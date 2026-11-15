"""
eval_probe_pose.py — Metric Physical Ego-Pose Trajectory Probe (Finding P1-5)
=============================================================================
Decodes physical ego-vehicle displacement (in physical meters: [Δx_long, Δy_lat])
directly from latent world model representations.

Standardized Protocols Evaluated:
  1. Ground-Truth Feature Upper Bound (Probe on True z_future)
  2. LatentWorldModel Prediction (Probe on Predicted z_pred)
  3. Static Past Representation (Probe on z_past)
  4. Physical Baselines:
     - Zero Motion (Static Car)
     - Mean Trajectory (Dataset Centroid)
     - Constant-Velocity Inertia (Δ_future = Δ_past via Ego Odometry)

Evaluated strictly on held-out unseen log-disjoint test scenes via src/splits.py.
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from nuscenes.nuscenes import NuScenes

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.model import LatentPredictor
from src.dataset import NuScenesLatentDataset
from src.splits import get_mini_splits
from src.common import set_seed, get_device, validate_cache


class MLPProbe(nn.Module):
    """2-layer MLP probe mapping 768-D latent state to 2D metric displacement [Δx_long, Δy_lat]."""
    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def extract_ego_displacements_and_past(dataset: NuScenesLatentDataset):
    """
    Extracts past and future physical metric ego displacements in the vehicle body frame:
      Δ_past  = displacement during past clip in anchor body frame
      Δ_future = displacement during future clip in anchor body frame
    """
    nusc = dataset.nusc
    filename_to_sd = {sd["filename"]: sd for sd in nusc.sample_data}
    disp_past = []
    disp_future = []

    for pair in dataset.pairs_records:
        p_start_fn = os.path.relpath(pair["past_paths"][0], dataset.dataroot)
        p_end_fn   = os.path.relpath(pair["past_paths"][-1], dataset.dataroot)
        f_end_fn   = os.path.relpath(pair["future_paths"][-1], dataset.dataroot)

        p_start_pose = nusc.get("ego_pose", filename_to_sd[p_start_fn]["ego_pose_token"])
        p_end_pose   = nusc.get("ego_pose", filename_to_sd[p_end_fn]["ego_pose_token"])
        f_end_pose   = nusc.get("ego_pose", filename_to_sd[f_end_fn]["ego_pose_token"])

        q_end = Quaternion(p_end_pose["rotation"])

        # Past displacement rotated into anchor ego frame
        v_past_glob = np.array(p_end_pose["translation"]) - np.array(p_start_pose["translation"])
        v_past_ego = q_end.inverse.rotate(v_past_glob)

        # Future displacement rotated into anchor ego frame
        v_fut_glob = np.array(f_end_pose["translation"]) - np.array(p_end_pose["translation"])
        v_fut_ego = q_end.inverse.rotate(v_fut_glob)

        disp_past.append([v_past_ego[0], v_past_ego[1]])
        disp_future.append([v_fut_ego[0], v_fut_ego[1]])

    return np.array(disp_past, dtype=np.float32), np.array(disp_future, dtype=np.float32)


def run_pose_probe_evaluation():
    set_seed(7)
    device = get_device()

    print(f"\n{'='*78}")
    print("  LatentDrive — Downstream Physical Metric Pose Probe (Finding P1-5)")
    print(f"{'='*78}")
    print(f"  Device : {device}")

    # 1. Load latent cache & validate
    cache_path = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Latent cache missing at: {cache_path}")

    cache = torch.load(cache_path, map_location="cpu")
    validate_cache(cache)

    z_past = cache["z_past"]
    z_future = cache["z_future"]
    scene_names = cache["scene_names"]
    dt = cache.get("dt", 0.0843)
    clip_len = cache.get("clip_len", 8)
    lookahead_s = dt * clip_len

    # 2. Resolve log-disjoint splits
    nusc = NuScenes(version="v1.0-mini", dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"), verbose=False)
    split_info = get_mini_splits(nusc)

    train_scenes = set(split_info["train"])
    test_scenes  = set(split_info["test"])

    tr_mask   = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    test_mask = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    # 3. Load trained predictor
    ckpt_path = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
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
        print(f"  Loaded predictor checkpoint: epoch {ckpt.get('epoch', '?')}")
    else:
        predictor = LatentPredictor(embed_dim=768, hidden_dim=512, num_layers=3, num_heads=4).to(device)
    predictor.eval()

    with torch.no_grad():
        z_pred = predictor(z_past.to(device)).cpu()

    # 4. Extract ground truth metric displacements
    print("\n[1/3] Extracting metric ego-pose displacements from nuScenes...")
    dataset = NuScenesLatentDataset(
        dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"),
        version="v1.0-mini",
        clip_len=clip_len,
        step=cache.get("step", 2),
        use_sweeps=True,
        target_hz=None,
        verbose=False,
    )
    disp_past_all, disp_future_all = extract_ego_displacements_and_past(dataset)

    y_tr_fut   = disp_future_all[tr_mask.numpy()]
    y_test_fut = disp_future_all[test_mask.numpy()]
    y_test_pst = disp_past_all[test_mask.numpy()]

    z_tr_fut   = z_future[tr_mask].numpy()
    z_test_fut = z_future[test_mask].numpy()
    z_test_prd = z_pred[test_mask].numpy()
    z_test_pst = z_past[test_mask].numpy()

    tr_groups = np.array([list(train_scenes).index(s) for s in np.array(scene_names)[tr_mask.numpy()]])

    print(f"  Training Set : {len(y_tr_fut)} pairs across {len(train_scenes)} scenes")
    print(f"  Test Set     : {len(y_test_fut)} pairs across {len(test_scenes)} scenes (Lookahead = {lookahead_s:.2f}s)")

    # -----------------------------------------------------------------------
    # Physical Baselines on Test Set
    # -----------------------------------------------------------------------
    # 1. Zero Motion (Static car)
    fde_static = np.linalg.norm(y_test_fut, axis=1)

    # 2. Mean Motion
    mean_motion = y_tr_fut.mean(axis=0, keepdims=True)
    fde_mean = np.linalg.norm(y_test_fut - mean_motion, axis=1)

    # 3. Constant Velocity (Physical Inertia)
    fde_cv = np.linalg.norm(y_test_fut - y_test_pst, axis=1)
    r_cv, _ = pearsonr(y_test_fut[:, 0], y_test_pst[:, 0])

    # -----------------------------------------------------------------------
    # Probe Protocol 1: Train Ridge on True Latents -> Test on Pred Latents
    # -----------------------------------------------------------------------
    print("\n[2/3] Fitting Ridge Probe on True Training Latents (Finding P1-5)...")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(z_tr_fut)
    X_test_pred_scaled = scaler.transform(z_test_prd)
    X_test_true_scaled = scaler.transform(z_test_fut)
    X_test_past_scaled = scaler.transform(z_test_pst)

    # GroupKFold tuning across training scenes
    gkf = GroupKFold(n_splits=min(5, len(train_scenes)))
    best_alpha = 10.0
    best_score = -float("inf")
    for alpha in [1.0, 10.0, 100.0, 1000.0]:
        scores = []
        for tr_idx, val_idx in gkf.split(X_tr_scaled, y_tr_fut, tr_groups):
            probe = Ridge(alpha=alpha)
            probe.fit(X_tr_scaled[tr_idx], y_tr_fut[tr_idx])
            scores.append(probe.score(X_tr_scaled[val_idx], y_tr_fut[val_idx]))
        if np.mean(scores) > best_score:
            best_score = np.mean(scores)
            best_alpha = alpha

    ridge = Ridge(alpha=best_alpha)
    ridge.fit(X_tr_scaled, y_tr_fut)

    # Evaluate on Predicted Latents
    y_pred_from_pred = ridge.predict(X_test_pred_scaled)
    fde_pred_lat = np.linalg.norm(y_test_fut - y_pred_from_pred, axis=1)
    r_pred_long, p_pred = pearsonr(y_test_fut[:, 0], y_pred_from_pred[:, 0])

    # Evaluate on True Future Latents (Upper Bound Reference)
    y_pred_from_true = ridge.predict(X_test_true_scaled)
    fde_true_lat = np.linalg.norm(y_test_fut - y_pred_from_true, axis=1)
    r_true_long, _ = pearsonr(y_test_fut[:, 0], y_pred_from_true[:, 0])

    # Evaluate on Past Latents (Feature Baseline Reference)
    y_pred_from_past = ridge.predict(X_test_past_scaled)
    fde_past_lat = np.linalg.norm(y_test_fut - y_pred_from_past, axis=1)
    r_past_long, _ = pearsonr(y_test_fut[:, 0], y_pred_from_past[:, 0])

    # -----------------------------------------------------------------------
    # Probe Protocol 2: Lightweight 2-Layer MLP Probe
    # -----------------------------------------------------------------------
    print("[3/3] Training 2-Layer MLP Probe on True Latents (MILE / UniAD Protocol)...")
    mlp = MLPProbe(in_dim=768, hidden_dim=128, out_dim=2).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    ds_tr = TensorDataset(torch.from_numpy(X_tr_scaled).float(), torch.from_numpy(y_tr_fut).float())
    loader_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)

    mlp.train()
    for _ in range(40):
        for bx, by in loader_tr:
            bx, by = bx.to(device), by.to(device)
            loss = loss_fn(mlp(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()

    mlp.eval()
    with torch.no_grad():
        y_mlp_from_pred = mlp(torch.from_numpy(X_test_pred_scaled).float().to(device)).cpu().numpy()

    fde_mlp_pred = np.linalg.norm(y_test_fut - y_mlp_from_pred, axis=1)
    r_mlp_long, _ = pearsonr(y_test_fut[:, 0], y_mlp_from_pred[:, 0])

    # -----------------------------------------------------------------------
    # Publication Table Output
    # -----------------------------------------------------------------------
    print(f"\n{'='*78}")
    print("  PHYSICAL METRIC EVALUATION RESULTS (HELD-OUT UNSEEN TEST ROADS)")
    print(f"{'='*78}")
    print(f"{'Method / Representation':<34} | {'FDE (meters)':<12} | {'Fwd Err (m)':<12} | {'Lat Err (m)':<12} | {'Pearson (r)':<11}")
    print("-" * 88)
    print(f"{'Static Baseline (Zero Motion)':<34} | {fde_static.mean():<12.2f} | {np.abs(y_test_fut[:, 0]).mean():<12.2f} | {np.abs(y_test_fut[:, 1]).mean():<12.2f} | {'N/A':<11}")
    print(f"{'Mean-Trajectory Baseline':<34} | {fde_mean.mean():<12.2f} | {np.abs(y_test_fut[:, 0] - mean_motion[0, 0]).mean():<12.2f} | {np.abs(y_test_fut[:, 1] - mean_motion[0, 1]).mean():<12.2f} | {'0.0000':<11}")
    print(f"{'Constant-Velocity (Ego Inertia)':<34} | {fde_cv.mean():<12.2f} | {np.abs(y_test_fut[:, 0] - y_test_pst[:, 0]).mean():<12.2f} | {np.abs(y_test_fut[:, 1] - y_test_pst[:, 1]).mean():<12.2f} | {f'{r_cv:.4f}':<11}")
    print("-" * 88)
    print(f"{'True z_future (Feature Upper Bound)':<34} | {fde_true_lat.mean():<12.2f} | {np.abs(y_test_fut[:, 0] - y_pred_from_true[:, 0]).mean():<12.2f} | {np.abs(y_test_fut[:, 1] - y_pred_from_true[:, 1]).mean():<12.2f} | {f'{r_true_long:.4f}':<11}")
    print(f"{'Past z_past (Feature Baseline)':<34} | {fde_past_lat.mean():<12.2f} | {np.abs(y_test_fut[:, 0] - y_pred_from_past[:, 0]).mean():<12.2f} | {np.abs(y_test_fut[:, 1] - y_pred_from_past[:, 1]).mean():<12.2f} | {f'{r_past_long:.4f}':<11}")
    print(f"{'LatentPredictor Linear Probe (Ours)':<34} | {fde_pred_lat.mean():<12.2f} | {np.abs(y_test_fut[:, 0] - y_pred_from_pred[:, 0]).mean():<12.2f} | {np.abs(y_test_fut[:, 1] - y_pred_from_pred[:, 1]).mean():<12.2f} | {f'{r_pred_long:.4f}':<11}")
    print(f"{'LatentPredictor MLP Probe (Ours)':<34} | {fde_mlp_pred.mean():<12.2f} | {np.abs(y_test_fut[:, 0] - y_mlp_from_pred[:, 0]).mean():<12.2f} | {np.abs(y_test_fut[:, 1] - y_mlp_from_pred[:, 1]).mean():<12.2f} | {f'{r_mlp_long:.4f}':<11}")
    print("-" * 88)
    print(f"  Note: Constant-Velocity operates directly on ego-odometry ground-truth.")
    print(f"  Latent probes decode metric displacement strictly from vision features.")
    print(f"{'='*78}\n")

    # Save figure
    out_fig = os.path.join(_PROJECT_ROOT, "results", "pose_probe_trajectory.png")
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

    # Panel 1: Longitudinal Forward Correlation
    ax1.scatter(y_test_fut[:, 0], y_pred_from_pred[:, 0], c="#1f77b4", alpha=0.6, edgecolors="none", s=35, label=f"Test Set (N={len(y_test_fut)})")
    min_val, max_val = min(y_test_fut[:, 0].min(), y_pred_from_pred[:, 0].min()), max(y_test_fut[:, 0].max(), y_pred_from_pred[:, 0].max())
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect 1:1 Physical Linearity")
    ax1.set_xlabel("Ground Truth Forward Displacement (meters)", fontsize=10)
    ax1.set_ylabel("Probe Decoded Displacement (meters)", fontsize=10)
    ax1.set_title(f"Decoded Forward Motion (r = {r_pred_long:.4f})", fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: FDE Histogram
    ax2.hist(fde_pred_lat, bins=25, color="#2ca02c", alpha=0.7, edgecolor="black", label=f"Predictor Probe (FDE={fde_pred_lat.mean():.2f}m)")
    ax2.axvline(fde_pred_lat.mean(), color="red", linestyle="--", linewidth=2.0, label=f"Probe FDE: {fde_pred_lat.mean():.2f}m")
    ax2.axvline(fde_cv.mean(), color="blue", linestyle="-.", linewidth=2.0, label=f"Const-Vel FDE: {fde_cv.mean():.2f}m")
    ax2.axvline(fde_mean.mean(), color="gray", linestyle=":", linewidth=2.0, label=f"Mean FDE: {fde_mean.mean():.2f}m")
    ax2.set_xlabel("Final Displacement Error (meters)", fontsize=10)
    ax2.set_ylabel("Sample Count", fontsize=10)
    ax2.set_title("Physical Metric Displacement Error (FDE in Meters)", fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved physical metric trajectory figure to: {out_fig}")


if __name__ == "__main__":
    run_pose_probe_evaluation()
