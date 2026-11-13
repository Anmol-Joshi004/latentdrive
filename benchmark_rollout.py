"""
benchmark_rollout.py — Multi-Step Autoregressive Horizon Benchmark
===================================================================
Evaluates the LatentPredictor's imagination over extended temporal horizons:
  - Horizon 1 (t+1):  4 seconds ahead (direct 1-step prediction)
  - Horizon 2 (t+2):  8 seconds ahead (feeding prediction back)
  - Horizon 3 (t+3): 12 seconds ahead (3-step autoregressive rollout)
  - Horizon 4 (t+4): 16 seconds ahead (4-step autoregressive rollout)

Evaluated on UNSEEN validation scenes (Scenes 8 & 9) to measure true temporal drift.
Generates: results/rollout_horizon_curve.png

Usage:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python benchmark_rollout.py
"""

import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.dataset import NuScenesLatentDataset
from src.model import LatentWorldModel
from src.metrics import effective_rank

# ---------------------------------------------------------------------------
# Visual Styling
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 200,
    "lines.linewidth": 2.2,
    "lines.markersize": 7,
})


def extract_scene_sequential_latents(model, dataset, device):
    """
    Extracts non-overlapping sequential clips for each scene in the dataset:
    Returns a list of trajectories: [ [z_0, z_1, z_2, z_3, z_4], ... ]
    """
    model.eval()
    trajectories = []

    for scene_idx, frame_paths in enumerate(dataset.scene_frame_paths):
        # Sample non-overlapping 8-frame clips: frames 0..7, 8..15, 16..23, 24..31, 32..39
        clip_len = dataset.clip_len
        n_clips = len(frame_paths) // clip_len
        if n_clips < 2:
            continue

        scene_latents = []
        with torch.no_grad():
            for c in range(n_clips):
                clip_paths = frame_paths[c * clip_len : (c + 1) * clip_len]
                clip_tensor = dataset._load_clip(clip_paths).unsqueeze(0).to(device)  # [1, 8, 3, 224, 224]
                z = model.encoder(clip_tensor)  # [1, 768]
                scene_latents.append(z.squeeze(0).cpu())

        trajectories.append(torch.stack(scene_latents, dim=0))  # [T_clips, 768]

    return trajectories


def evaluate_rollouts(model, trajectories, max_horizon: int = 4, device: str = "cpu"):
    """
    Runs autoregressive multi-step rollouts and computes cosine alignment vs ground truth.
    """
    model.eval()
    horizon_cosines = {h: [] for h in range(1, max_horizon + 1)}
    horizon_nle = {h: [] for h in range(1, max_horizon + 1)}
    horizon_ranks = {h: [] for h in range(1, max_horizon + 1)}

    with torch.no_grad():
        for traj in trajectories:
            T = len(traj)
            # From each starting clip t, roll out up to max_horizon
            for t_start in range(T - 1):
                z_curr = traj[t_start].unsqueeze(0).to(device)  # [1, 768]

                for step in range(1, max_horizon + 1):
                    t_target = t_start + step
                    if t_target >= T:
                        break

                    # Autoregressive forward pass: P(z_pred)
                    z_pred = model.predictor(z_curr)
                    z_true = traj[t_target].unsqueeze(0).to(device)

                    cos = F.cosine_similarity(z_pred, z_true, dim=1).item()
                    error_norm = torch.norm(z_pred - z_true, dim=1)
                    target_norm = torch.norm(z_true, dim=1) + 1e-8
                    nle = (error_norm / target_norm).item()

                    horizon_cosines[step].append(cos)
                    horizon_nle[step].append(nle)
                    horizon_ranks[step].append(z_pred.cpu())

                    # Autoregressive recurrence: next step takes current prediction
                    z_curr = z_pred

    mean_cosines = [float(np.mean(horizon_cosines[h])) for h in range(1, max_horizon + 1)]
    mean_nles = [float(np.mean(horizon_nle[h])) for h in range(1, max_horizon + 1)]
    mean_ranks = []
    for h in range(1, max_horizon + 1):
        if len(horizon_ranks[h]) > 1:
            stacked = torch.cat(horizon_ranks[h], dim=0)
            mean_ranks.append(effective_rank(stacked))
        else:
            mean_ranks.append(10.0)

    return mean_cosines, mean_nles, mean_ranks


def plot_horizon_curve(mean_cosines, mean_nles, output_path: str):
    horizons = np.array([1, 2, 3, 4])
    seconds = horizons * 4  # Each clip is 4 seconds (8 frames @ 2 Hz)

    fig, ax1 = plt.subplots(figsize=(8.5, 5.5))

    color_cos = "#1f77b4"
    ax1.plot(seconds, mean_cosines, "-o", color=color_cos, linewidth=2.5, markersize=8, label="Cosine Alignment")
    for sec, cos in zip(seconds, mean_cosines):
        ax1.annotate(f"{cos:.3f}", (sec, cos + 0.015), ha="center", fontweight="bold", color=color_cos)

    ax1.set_xlabel("Prediction Horizon into Future (Seconds)", fontweight="bold")
    ax1.set_ylabel("Cosine Similarity vs Ground Truth", color=color_cos, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=color_cos)
    ax1.set_ylim(0.40, 1.0)
    ax1.set_xticks(seconds)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Twin axis for normalized error
    ax2 = ax1.twinx()
    color_nle = "#d62728"
    ax2.plot(seconds, mean_nles, "--s", color=color_nle, linewidth=2.0, markersize=7, label="Normalized L2 Error")
    for sec, nle in zip(seconds, mean_nles):
        ax2.annotate(f"{nle:.3f}", (sec, nle + 0.02), ha="center", color=color_nle)

    ax2.set_ylabel("Normalized L2 Error", color=color_nle, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color_nle)
    ax2.set_ylim(0.4, 1.2)

    plt.title("Multi-Step Latent Rollout Degradation on Unseen Driving Roads", fontweight="bold", pad=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved rollout horizon curve figure to: {output_path}")


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ckpt_path = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    out_fig = os.path.join(_PROJECT_ROOT, "results", "rollout_horizon_curve.png")

    print(f"\n{'='*65}")
    print("  LatentDrive — Multi-Step Autoregressive Rollout Benchmark")
    print(f"{'='*65}")
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {ckpt_path}")

    # Load model
    model = LatentWorldModel().to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.predictor.load_state_dict(ckpt["predictor"])
    print(f"  Loaded predictor from epoch {ckpt['epoch']}")

    # Load matching frozen encoder weights from cache
    pretrained_cache = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    sweeps_cache     = os.path.join(_PROJECT_ROOT, "data", "latents_sweeps_cache.pt")
    base_cache       = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")
    if os.path.exists(pretrained_cache):
        cache_to_use = pretrained_cache
    elif os.path.exists(sweeps_cache):
        cache_to_use = sweeps_cache
    else:
        cache_to_use = base_cache
    if os.path.exists(cache_to_use):
        cache_data = torch.load(cache_to_use, map_location="cpu")
        if "encoder" in cache_data:
            model.encoder.load_state_dict(cache_data["encoder"])
            print(f"  Loaded matching frozen encoder weights from {os.path.basename(cache_to_use)}.")

    # Load unseen validation scenes (Scenes 8 and 9)
    print("\n[1/3] Loading held-out validation scenes (Scenes 8 & 9)...")
    val_dataset = NuScenesLatentDataset(
        dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"),
        version="v1.0-mini",
        scene_indices=[8, 9],
        verbose=False,
    )

    # Extract sequential trajectory clips
    print("[2/3] Extracting sequential temporal trajectories...")
    trajectories = extract_scene_sequential_latents(model, val_dataset, device)
    print(f"  Extracted {len(trajectories)} validation driving sequences (avg length {len(trajectories[0])} clips)")

    # Autoregressive multi-step rollouts
    print("\n[3/3] Evaluating autoregressive rollouts across 4 horizons (4s, 8s, 12s, 16s)...")
    cosines, nles, ranks = evaluate_rollouts(model, trajectories, max_horizon=4, device=device)

    print("\n" + "─"*65)
    print(f"{'Horizon':<10} | {'Time Ahead':<12} | {'Cosine Sim':<12} | {'Norm L2 Error':<14} | {'Status'}")
    print("─"*65)
    for h, (cos, nle) in enumerate(zip(cosines, nles), start=1):
        sec = h * 4
        status = "✅ Strong" if cos >= 0.70 else "⚠️ Degraded"
        print(f"t+{h:<8} | {sec:>2} seconds     | {cos:>8.4f}     | {nle:>10.4f}     | {status}")
    print("─"*65)

    plot_horizon_curve(cosines, nles, out_fig)
    print(f"\n{'='*65}")
    print("  Rollout benchmark finished successfully!")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
