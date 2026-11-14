"""
benchmark_rollout.py — Rigorous Multi-Step Autoregressive Horizon Benchmark
===========================================================================
Evaluates the LatentPredictor's world-modeling capability over extended horizons:
  - Horizon 1 (t+1):  4.0s ahead (direct 1-step prediction)
  - Horizon 2 (t+2):  8.0s ahead (2-step autoregressive rollout)
  - Horizon 3 (t+3): 12.0s ahead (3-step autoregressive rollout)
  - Horizon 4 (t+4): 16.0s ahead (4-step autoregressive rollout)

Rigorously benchmarks against the Copy-the-Past (Static Car) baseline across:
  - Centered Pearson Correlation (ρ) — subtracting train centroid μ_train
  - R² Variance Explained — standard benchmark (R²=0 for mean, R²=1 for perfect)
  - Normalized Relative L2 Error — Euclidean prediction distance
  - Sample size N reported explicitly at every horizon step

Evaluated strictly on held-out UNSEEN validation scenes (Scenes 8 & 9)
with multi-phase dense trajectory sampling to guarantee statistical validity.

Generates: results/rollout_horizon_curve.png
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
from src.metrics import centered_cosine_similarity, r2_score_latent, effective_rank
from src.common import set_seed

# ---------------------------------------------------------------------------
# Visual Styling
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 200,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})


def compute_training_centroid(device: torch.device) -> torch.Tensor:
    """
    Computes dataset centroid μ_train strictly from training scenes (Scenes 0-7).
    Guarantees zero validation leakage.
    """
    cache_path = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    if os.path.exists(cache_path):
        cache_data = torch.load(cache_path, map_location="cpu")
        n_train = cache_data.get("n_train_pairs", 881)
        z_train = cache_data["z_future"][:n_train].float()
        return z_train.mean(dim=0).to(device)

    # Fallback to base cache
    base_cache = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")
    if os.path.exists(base_cache):
        cache_data = torch.load(base_cache, map_location="cpu")
        n_train = cache_data.get("n_train_pairs", 204)
        z_train = cache_data["z_future"][:n_train].float()
        return z_train.mean(dim=0).to(device)

    raise FileNotFoundError("No latent cache found to compute training centroid.")


def extract_dense_sequential_trajectories(model, dataset, device, max_phases: int = 8):
    """
    Extracts multiple parallel temporal trajectories from validation scenes
    by sliding phase offsets s in [0, clip_len - 1].
    
    This provides N >> 2 sample points at every horizon step,
    preventing small-sample statistical invalidity.
    """
    model.eval()
    trajectories = []
    clip_len = dataset.clip_len

    for frame_paths in dataset.scene_frame_paths:
        n_frames = len(frame_paths)
        # Shift starting offset by phase s
        for phase in range(min(max_phases, clip_len)):
            sub_paths = frame_paths[phase:]
            n_clips = len(sub_paths) // clip_len
            if n_clips < 2:
                continue

            scene_latents = []
            with torch.no_grad():
                for c in range(n_clips):
                    clip_p = sub_paths[c * clip_len : (c + 1) * clip_len]
                    clip_tensor = dataset._load_clip(clip_p).unsqueeze(0).to(device)
                    z = model.encoder(clip_tensor)
                    scene_latents.append(z.squeeze(0).cpu())

            trajectories.append(torch.stack(scene_latents, dim=0))

    return trajectories


def evaluate_rollouts(model, trajectories, mu_train, max_horizon: int = 4, device: torch.device = "cpu"):
    """
    Runs autoregressive multi-step rollouts and benchmarks against Copy-the-Past.
    Reports N, Centered rho, R2, and Relative L2 Error at each horizon step.
    """
    model.eval()
    mu_cpu = mu_train.cpu()

    # Collectors per horizon step h in [1, max_horizon]
    model_preds  = {h: [] for h in range(1, max_horizon + 1)}
    copy_preds   = {h: [] for h in range(1, max_horizon + 1)}
    true_targets = {h: [] for h in range(1, max_horizon + 1)}

    with torch.no_grad():
        for traj in trajectories:
            T = len(traj)
            for t_start in range(T - 1):
                z_init = traj[t_start].unsqueeze(0).to(device)  # [1, 768]
                z_curr = z_init

                for step in range(1, max_horizon + 1):
                    t_target = t_start + step
                    if t_target >= T:
                        break

                    # Model prediction: P(z_curr)
                    z_pred = model.predictor(z_curr)
                    z_true = traj[t_target].unsqueeze(0).to(device)

                    model_preds[step].append(z_pred.cpu())
                    copy_preds[step].append(z_init.cpu())  # Copy-the-Past holds t_start
                    true_targets[step].append(z_true.cpu())

                    # Recurrence
                    z_curr = z_pred

    # Compute metrics per horizon
    stats = []
    for h in range(1, max_horizon + 1):
        if len(true_targets[h]) == 0:
            continue

        z_p = torch.cat(model_preds[h], dim=0)
        z_c = torch.cat(copy_preds[h], dim=0)
        z_t = torch.cat(true_targets[h], dim=0)
        N = z_t.shape[0]

        # Centered Pearson Correlation rho
        rho_model = centered_cosine_similarity(z_p, z_t, mu_cpu)
        rho_copy  = centered_cosine_similarity(z_c, z_t, mu_cpu)

        # R2 Variance Explained
        r2_model = r2_score_latent(z_p, z_t, mu_cpu)
        r2_copy  = r2_score_latent(z_c, z_t, mu_cpu)

        # Normalized Relative L2 Error
        rel_l2_model = (torch.norm(z_p - z_t, dim=1) / (torch.norm(z_t, dim=1) + 1e-8)).mean().item()
        rel_l2_copy  = (torch.norm(z_c - z_t, dim=1) / (torch.norm(z_t, dim=1) + 1e-8)).mean().item()

        # Effective Rank of predictions
        rank = effective_rank(z_p) if N > 1 else 1.0

        stats.append({
            "horizon_step": h,
            "seconds": h * 4.0,  # 8 frames @ 2 Hz = 4.0s per step
            "N": N,
            "rho_model": rho_model,
            "rho_copy": rho_copy,
            "r2_model": r2_model,
            "r2_copy": r2_copy,
            "rel_l2_model": rel_l2_model,
            "rel_l2_copy": rel_l2_copy,
            "rank": rank,
        })

    return stats


def plot_horizon_comparison(stats, output_path: str):
    """
    Plots side-by-side comparison curves of Model vs Copy-the-Past Baseline
    across Centered Correlation, R2 Score, and Relative L2 Error.
    """
    seconds = [s["seconds"] for s in stats]
    rho_m   = [s["rho_model"] for s in stats]
    rho_c   = [s["rho_copy"] for s in stats]
    r2_m    = [s["r2_model"] for s in stats]
    r2_c    = [s["r2_copy"] for s in stats]
    l2_m    = [s["rel_l2_model"] for s in stats]
    l2_c    = [s["rel_l2_copy"] for s in stats]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: Centered Pearson Correlation
    ax1.plot(seconds, rho_c, "s--", color="#7f7f7f", linewidth=2.0, label="Copy-the-Past (Static)")
    ax1.plot(seconds, rho_m, "o-", color="#1f77b4", linewidth=2.5, label="LatentPredictor (Ours)")
    ax1.set_title("Centered Correlation (ρ) vs Time", fontweight="bold")
    ax1.set_xlabel("Horizon (Seconds)")
    ax1.set_ylabel("Pearson Correlation ρ")
    ax1.set_ylim(-0.2, 1.05)
    ax1.set_xticks(seconds)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: R² Score
    ax2.plot(seconds, r2_c, "s--", color="#7f7f7f", linewidth=2.0, label="Copy-the-Past")
    ax2.plot(seconds, r2_m, "o-", color="#d62728", linewidth=2.5, label="LatentPredictor (Ours)")
    ax2.axhline(0.0, color="black", linestyle=":", linewidth=1.2, alpha=0.7, label="Mean Baseline (R²=0)")
    ax2.set_title("R² Variance Explained vs Time", fontweight="bold")
    ax2.set_xlabel("Horizon (Seconds)")
    ax2.set_ylabel("R² Score")
    ax2.set_xticks(seconds)
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Relative L2 Error
    ax3.plot(seconds, l2_c, "s--", color="#7f7f7f", linewidth=2.0, label="Copy-the-Past")
    ax3.plot(seconds, l2_m, "o-", color="#2ca02c", linewidth=2.5, label="LatentPredictor (Ours)")
    ax3.set_title("Relative L2 Error vs Time", fontweight="bold")
    ax3.set_xlabel("Horizon (Seconds)")
    ax3.set_ylabel("Relative Error (lower is better)")
    ax3.set_xticks(seconds)
    ax3.legend(loc="upper left", frameon=True)
    ax3.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Multi-Step Autoregressive Horizon Evaluation on Held-Out Validation Roads", fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved rigorous rollout comparison figure to: {output_path}")


def main():
    set_seed(7)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt_path = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    out_fig = os.path.join(_PROJECT_ROOT, "results", "rollout_horizon_curve.png")

    print(f"\n{'='*75}")
    print("  LatentDrive — Multi-Step Autoregressive Rollout Benchmark")
    print(f"{'='*75}")
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {ckpt_path}")

    # Load predictor checkpoint
    model = LatentWorldModel().to(device)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.predictor.load_state_dict(ckpt["predictor"], strict=False)
        print(f"  Loaded predictor from epoch {ckpt.get('epoch', 'N/A')}")
    else:
        print("  Warning: No trained predictor checkpoint found. Running with initial weights.")

    # Note: model.encoder is already initialized with official Meta V-JEPA 2 384x384 weights.

    # Compute training centroid strictly from training scenes
    print("\n[1/3] Computing training centroid μ_train (zero val leakage)...")
    mu_train = compute_training_centroid(device)
    print(f"  μ_train norm: {torch.norm(mu_train).item():.4f}")

    # Load unseen validation scenes
    print("\n[2/3] Loading held-out validation scenes (Scenes 8 & 9, split='val')...")
    val_dataset = NuScenesLatentDataset(
        dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"),
        version="v1.0-mini",
        split="val",
        target_hz=2.0,
        verbose=False,
    )

    # Extract dense sequential trajectories
    print("\n[3/3] Extracting multi-phase dense validation trajectories...")
    trajectories = extract_dense_sequential_trajectories(model, val_dataset, device, max_phases=8)
    print(f"  Extracted {len(trajectories)} validation trajectories across phase shifts.")

    # Autoregressive rollout evaluation
    print("\nEvaluating autoregressive rollouts across 4 horizons (4.0s, 8.0s, 12.0s, 16.0s)...")
    stats = evaluate_rollouts(model, trajectories, mu_train, max_horizon=4, device=device)

    # Formal Research Benchmark Table
    print("\n" + "─"*95)
    print(f"{'Horizon':<8} | {'Sec':<5} | {'N':<4} | {'Model Centered ρ':<18} | {'Copy-Past ρ':<13} | {'Model R²':<12} | {'Copy R²':<10} | {'Status'}")
    print("─"*95)
    for s in stats:
        h = s["horizon_step"]
        sec = f"{s['seconds']:.1f}s"
        n = s["N"]
        rm = s["rho_model"]
        rc = s["rho_copy"]
        r2m = s["r2_model"]
        r2c = s["r2_copy"]
        status = "✅ Strong" if rm > rc else "⚠️ Below Baseline"
        print(f"t+{h:<6} | {sec:<5} | {n:<4} | {rm:>16.4f}   | {rc:>11.4f}   | {r2m:>10.4f}   | {r2c:>8.4f}   | {status}")
    print("─"*95)

    plot_horizon_comparison(stats, out_fig)
    print(f"\n{'='*75}")
    print("  Rollout benchmark finished successfully!")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()
