"""
visualize_results.py — Publication-Quality Figures for LatentDrive
===================================================================
Generates visual figures for scientific evaluation and publication:

  1. results/training_curves.png
     - 4-panel plot showing Generalization dynamics:
       (a) Train Prediction Loss vs Unseen Validation Loss
       (b) Validation Centered Correlation (ρ) & R² Explained Variance
       (c) Directional Cosine Alignment: Train vs Held-Out Unseen Roads
       (d) Unseen Validation Effective Rank & Relative L2 Error

  2. results/latent_distribution.png
     - Empirical distribution of latent representations and residual displacements Δz.
     - Per-dimension standard deviation across all 768 dimensions.

  3. results/latent_pca_trajectory.png
     - 2D PCA trajectory map tracking autonomous driving latent state progression over time.

Usage:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python visualize_results.py
"""

import os
import sys
import csv
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.model import LatentPredictor
from src.common import validate_cache, get_device

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 200,
    "lines.linewidth": 2.0,
    "lines.markersize": 5,
})


def plot_training_curves(csv_path: str, output_path: str):
    if not os.path.exists(csv_path):
        print(f"[-] Training log not found at {csv_path}. Skipping.")
        return

    data = {
        "epoch": [], "train_loss": [], "val_loss": [], "train_cos": [],
        "val_cos": [], "val_rank": [], "val_nle": [], "loss_pred": [],
        "val_centered_rho": [], "val_r2": [],
    }
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in data:
                if k in row and row[k] != "":
                    data[k].append(float(row[k]))

    epochs = np.array(data["epoch"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Train Prediction Loss vs Validation Loss (Fair 1:1 MSE comparison)
    ax1 = axes[0, 0]
    train_loss = data["loss_pred"] if len(data["loss_pred"]) == len(epochs) else data["train_loss"]
    ax1.plot(epochs, train_loss, label="Train MSE Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, data["val_loss"], label="Val MSE Loss (Unseen Log)", color="#d62728", linestyle="--", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE Loss")
    ax1.set_title("(a) Objective Convergence & Generalization", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Validation Centered Correlation & R²
    ax2 = axes[0, 1]
    if len(data["val_centered_rho"]) == len(epochs):
        ax2.plot(epochs, data["val_centered_rho"], label="Val Centered Correlation (ρ)", color="#2ca02c", linewidth=2)
    if len(data["val_r2"]) == len(epochs):
        ax2.plot(epochs, data["val_r2"], label="Val R² Score", color="#9467bd", linestyle="--", linewidth=2)
    ax2.axhline(0.0, color="gray", linestyle=":", label="Mean Baseline (R²=0)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Metric Value")
    ax2.set_title("(b) Dynamic Motion Generalization Metrics", fontweight="bold")
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Cosine Alignment
    ax3 = axes[1, 0]
    ax3.plot(epochs, data["train_cos"], label="Train Cosine", color="#1f77b4", alpha=0.7)
    val_cos_arr = np.array(data["val_cos"])
    ax3.plot(epochs, val_cos_arr, label="Val Cosine (Unseen Log)", color="#ff7f0e", marker="o", markersize=3)
    best_idx = np.argmax(val_cos_arr)
    ax3.scatter([epochs[best_idx]], [val_cos_arr[best_idx]], color="#d62728", s=100, zorder=5, label=f"Peak: {val_cos_arr[best_idx]:.4f}")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Cosine Similarity")
    ax3.set_title("(c) Directional Latent Future Alignment", fontweight="bold")
    ax3.set_ylim(-0.05, 1.05)
    ax3.legend(loc="lower right")
    ax3.grid(True, linestyle=":", alpha=0.6)

    # Panel 4: Representation Rank & Relative Error
    ax4 = axes[1, 1]
    color_rank = "#17becf"
    color_nle = "#e377c2"

    ax4.plot(epochs, data["val_rank"], color=color_rank, label="Effective Rank (Spread)")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Effective Rank", color=color_rank)
    ax4.tick_params(axis="y", labelcolor=color_rank)
    ax4.grid(True, linestyle=":", alpha=0.6)

    ax4_twin = ax4.twinx()
    ax4_twin.plot(epochs, data["val_nle"], color=color_nle, linestyle="--", label="Normalized L2 Error")
    ax4_twin.set_ylabel("Norm L2 Error", color=color_nle)
    ax4_twin.tick_params(axis="y", labelcolor=color_nle)
    ax4.set_title("(d) Unseen Scene Representation Health", fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved training curves figure to: {output_path}")


def plot_latent_distribution(z_pred: np.ndarray, z_past: np.ndarray, output_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    delta_z = z_pred - z_past
    flat_delta = delta_z.flatten()

    ax1 = axes[0]
    ax1.hist(
        flat_delta[:50000],
        bins=60,
        density=True,
        alpha=0.65,
        color="#1f77b4",
        edgecolor="white",
        label=r"Predicted Residual $\Delta z = z_{pred} - z_{past}$",
    )
    ax1.set_xlabel("Residual Activation Value")
    ax1.set_ylabel("Probability Density")
    ax1.set_title("(a) Empirical Distribution of Residual Latent Displacements", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = axes[1]
    stds = np.std(z_pred, axis=0)
    dims = np.arange(len(stds))

    ax2.plot(dims, stds, color="#2ca02c", alpha=0.7, label=r"Dimension $\sigma_j$")
    ax2.set_xlabel("Latent Feature Dimension Index (0 to 767)")
    ax2.set_ylabel(r"Standard Deviation $\sigma$")
    ax2.set_title("(b) Per-Dimension Variance Across Latent Space", fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved latent distribution figure to: {output_path}")


def plot_latent_trajectories(z_pred: np.ndarray, z_future: np.ndarray, output_path: str, n_steps: int = 25):
    pca = PCA(n_components=2)
    combined = np.vstack([z_pred, z_future])
    pca.fit(combined)

    z_pred_2d = pca.transform(z_pred[:n_steps])
    z_future_2d = pca.transform(z_future[:n_steps])

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.plot(
        z_future_2d[:, 0],
        z_future_2d[:, 1],
        "-o",
        color="#2ca02c",
        linewidth=2.2,
        markersize=6,
        label=r"Ground Truth Future Trajectory ($z_{future}$)",
    )

    ax.plot(
        z_pred_2d[:, 0],
        z_pred_2d[:, 1],
        "--s",
        color="#d62728",
        linewidth=2.0,
        markersize=6,
        label=r"Predicted Latent Trajectory ($z_{pred}$)",
    )

    for t in range(n_steps):
        ax.plot(
            [z_future_2d[t, 0], z_pred_2d[t, 0]],
            [z_future_2d[t, 1], z_pred_2d[t, 1]],
            ":",
            color="gray",
            alpha=0.5,
        )

    ax.scatter([z_future_2d[0, 0]], [z_future_2d[0, 1]], s=140, facecolors="none", edgecolors="#2ca02c", linewidths=2.5, zorder=6)
    ax.scatter([z_pred_2d[0, 0]], [z_pred_2d[0, 1]], s=140, facecolors="none", edgecolors="#d62728", linewidths=2.5, zorder=6)

    var_explained = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"Principal Component 1 ({var_explained[0]:.1f}% variance)")
    ax.set_ylabel(f"Principal Component 2 ({var_explained[1]:.1f}% variance)")
    ax.set_title("2D PCA Projection: Autonomous Driving Scene Latent Trajectory", fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved PCA trajectory figure to: {output_path}")


def main():
    results_dir = os.path.join(_PROJECT_ROOT, "results")
    csv_path = os.path.join(results_dir, "training_log.csv")
    curves_out = os.path.join(results_dir, "training_curves.png")
    dist_out = os.path.join(results_dir, "latent_distribution.png")
    traj_out = os.path.join(results_dir, "latent_pca_trajectory.png")
    ckpt_path = os.path.join(results_dir, "checkpoints", "best_model.pt")
    cache_path = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")

    print(f"\n{'='*60}")
    print("  LatentDrive — Publication Visualizations Generator")
    print(f"{'='*60}\n")

    print("[1/3] Generating train/validation curves...")
    plot_training_curves(csv_path, curves_out)

    print("\n[2/3] Loading predictor checkpoint & computing latent trajectories...")
    device = get_device()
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

    if os.path.exists(cache_path):
        cache = torch.load(cache_path, map_location="cpu")
        validate_cache(cache)
        z_past = cache["z_past"].to(device)
        z_future = cache["z_future"].to(device)

        with torch.no_grad():
            z_pred = predictor(z_past).cpu().numpy()

        z_past_np = z_past.cpu().numpy()
        z_future_np = z_future.cpu().numpy()

        print("[3/3] Generating latent distribution & PCA trajectory figures...")
        plot_latent_distribution(z_pred, z_past_np, dist_out)
        plot_latent_trajectories(z_pred, z_future_np, traj_out)

    print(f"\n{'='*60}")
    print("  Visualizations complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
