"""
benchmark_rollout.py — Rigorous Multi-Step Autoregressive Horizon Benchmark
===========================================================================
Evaluates the LatentPredictor's world-modeling capability over extended horizons:
  - Horizon 1 (t+1): Direct 1-step residual prediction
  - Horizon 2 (t+2): 2-step autoregressive rollout
  - Horizon 3 (t+3): 3-step autoregressive rollout
  - Horizon 4 (t+4): 4-step autoregressive rollout

Rigorously benchmarks against:
  1. Copy-the-Past (Static Car Baseline)
  2. Predict-the-Mean (Stationary Centroid Baseline)

Metrics Reported:
  - Centered Pearson Correlation (ρ) — subtracting train centroid μ_train
  - R² Variance Explained — standard benchmark (R²=0 for mean, R²=1 for perfect)
  - Normalized Relative L2 Error — Euclidean prediction distance
  - Number of independent test scenes and trajectory evaluation points

Evaluated strictly on held-out UNSEEN test scenes via src/splits.py.
Generates: results/rollout_horizon_curve.png
"""

import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from nuscenes.nuscenes import NuScenes

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.dataset import NuScenesLatentDataset
from src.model import LatentPredictor, VJEPAEncoder
from src.metrics import centered_cosine_similarity, r2_score_latent, effective_rank
from src.splits import get_mini_splits
from src.common import set_seed, get_device, validate_cache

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


def compute_training_centroid(device: torch.device) -> tuple[torch.Tensor, float, int]:
    cache_path = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Latent cache missing at: {cache_path}")

    cache = torch.load(cache_path, map_location="cpu")
    validate_cache(cache)

    scene_names = cache["scene_names"]
    nusc = NuScenes(version="v1.0-mini", dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"), verbose=False)
    split_info = get_mini_splits(nusc)
    train_scenes = set(split_info["train"])

    tr_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    z_tr = cache["z_future"][tr_mask].float()
    mu_train = z_tr.mean(dim=0).to(device)
    dt = cache.get("dt", 0.0843)
    clip_len = cache.get("clip_len", 8)

    return mu_train, dt, clip_len


def extract_sequential_trajectories(encoder, dataset, device, max_phases: int = 4):
    """
    Extracts sequential temporal trajectories from held-out test scenes.
    """
    encoder.eval()
    trajectories = []
    clip_len = dataset.clip_len

    for frame_paths in dataset.scene_frame_paths:
        n_frames = len(frame_paths)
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
                    z = encoder(clip_tensor)
                    scene_latents.append(z.squeeze(0).cpu())

            trajectories.append(torch.stack(scene_latents, dim=0))

    return trajectories


def evaluate_rollouts(predictor, trajectories, mu_train, seconds_per_step: float, max_horizon: int = 4, device: torch.device = "cpu"):
    predictor.eval()
    mu_cpu = mu_train.cpu()

    model_preds  = {h: [] for h in range(1, max_horizon + 1)}
    copy_preds   = {h: [] for h in range(1, max_horizon + 1)}
    true_targets = {h: [] for h in range(1, max_horizon + 1)}

    with torch.no_grad():
        for traj in trajectories:
            T = len(traj)
            for t_start in range(T - 1):
                z_init = traj[t_start].unsqueeze(0).to(device)
                z_curr = z_init

                for step in range(1, max_horizon + 1):
                    t_target = t_start + step
                    if t_target >= T:
                        break

                    z_pred = predictor(z_curr)
                    z_true = traj[t_target].unsqueeze(0).to(device)

                    model_preds[step].append(z_pred.cpu())
                    copy_preds[step].append(z_init.cpu())
                    true_targets[step].append(z_true.cpu())

                    z_curr = z_pred

    stats = []
    for h in range(1, max_horizon + 1):
        if len(true_targets[h]) == 0:
            continue

        z_p = torch.cat(model_preds[h], dim=0)
        z_c = torch.cat(copy_preds[h], dim=0)
        z_t = torch.cat(true_targets[h], dim=0)
        N = z_t.shape[0]

        rho_model = centered_cosine_similarity(z_p, z_t, mu_cpu)
        rho_copy  = centered_cosine_similarity(z_c, z_t, mu_cpu)

        r2_model = r2_score_latent(z_p, z_t, mu_cpu)
        r2_copy  = r2_score_latent(z_c, z_t, mu_cpu)

        rel_l2_model = (torch.norm(z_p - z_t, dim=1) / (torch.norm(z_t, dim=1) + 1e-8)).mean().item()
        rel_l2_copy  = (torch.norm(z_c - z_t, dim=1) / (torch.norm(z_t, dim=1) + 1e-8)).mean().item()
        rank = effective_rank(z_p) if N > 1 else 1.0

        stats.append({
            "horizon_step": h,
            "seconds": round(h * seconds_per_step, 2),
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
    ax1.axhline(0.0, color="gray", linestyle=":", label="Mean Baseline (ρ=0)")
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

    plt.suptitle("Multi-Step Autoregressive Rollout on Held-Out Test Scenes", fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved rollout comparison figure to: {output_path}")


def main():
    set_seed(7)
    device = get_device()
    ckpt_path = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    out_fig = os.path.join(_PROJECT_ROOT, "results", "rollout_horizon_curve.png")

    print(f"\n{'='*78}")
    print("  LatentDrive — Multi-Step Autoregressive Rollout Benchmark (Finding P1-6)")
    print(f"{'='*78}")
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {ckpt_path}")

    # 1. Compute training centroid
    mu_train, dt, clip_len = compute_training_centroid(device)
    seconds_per_step = clip_len * dt
    print(f"  Sampling dt : {dt:.4f}s | Step length: {seconds_per_step:.2f}s per horizon step")

    # 2. Load predictor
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

    # 3. Load encoder & held-out test scenes
    encoder = VJEPAEncoder().to(device)
    encoder.eval()

    nusc = NuScenes(version="v1.0-mini", dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"), verbose=False)
    split_info = get_mini_splits(nusc)
    test_scenes = split_info["test"]

    print(f"\n[Test Scenes]")
    print(f"  Held-out test scenes ({len(test_scenes)}) : {test_scenes}")

    test_dataset = NuScenesLatentDataset(
        dataroot=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"),
        version="v1.0-mini",
        clip_len=clip_len,
        step=2,
        scene_indices=[i for i, s in enumerate(nusc.scene) if s["name"] in set(test_scenes)],
        use_sweeps=True,
        target_hz=None,
        verbose=False,
    )

    print("\n[Trajectory Extraction]")
    trajectories = extract_sequential_trajectories(encoder, test_dataset, device, max_phases=4)
    print(f"  Extracted {len(trajectories)} trajectories across {len(test_scenes)} independent scenes.")

    stats = evaluate_rollouts(predictor, trajectories, mu_train, seconds_per_step=seconds_per_step, max_horizon=4, device=device)

    print(f"\n{'Horizon':<10} | {'Time (s)':<10} | {'Points':<8} | {'Model ρ':<9} | {'Copy ρ':<9} | {'Model R²':<10} | {'Copy R²':<9} | {'Rel L2':<8}")
    print("-" * 88)
    for s in stats:
        print(f"{s['horizon_step']:<10} | {s['seconds']:<10.2f} | {s['N']:<8} | {s['rho_model']:<9.4f} | {s['rho_copy']:<9.4f} | {s['r2_model']:<10.4f} | {s['r2_copy']:<9.4f} | {s['rel_l2_model']:<8.4f}")
    print("-" * 88)

    plot_horizon_comparison(stats, out_fig)
    print(f"{'='*78}\n")


if __name__ == "__main__":
    main()
