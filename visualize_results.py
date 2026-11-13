"""
visualize_results.py — Publication-Quality Figures for LatentDrive
===================================================================
Generates visual figures for BTP report and defense presentations:

  1. results/training_curves.png
     - 4-panel plot of training dynamics: Total/Pred loss, Var/Cov regularizers,
       Cosine alignment trajectory, and Effective rank / Normalized L2 error.

  2. results/latent_distribution.png
     - Empirical distribution of latent activations vs standard normal N(0, 1)
     - Per-dimension variance plot across all 768 dimensions (proves anti-collapse).

  3. results/latent_pca_trajectory.png
     - 2D PCA trajectory map tracking scene latent state progression over time:
       Ground truth temporal manifold vs predicted trajectory.

Usage:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python visualize_results.py
"""

import os
import sys
import csv
import warnings
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.model import LatentWorldModel

# ---------------------------------------------------------------------------
# Visual Styling (Publication Quality)
# ---------------------------------------------------------------------------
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
    """Plot comprehensive 4-panel training progression curves from CSV log."""
    if not os.path.exists(csv_path):
        print(f"[-] Training log not found at {csv_path}. Skipping training curves.")
        return

    data = {
        "epoch": [], "loss_total": [], "loss_pred": [], "loss_var": [],
        "loss_cov": [], "cosine_sim": [], "effective_rank": [], "norm_l2_error": []
    }
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in data:
                data[k].append(float(row[k]))

    if len(data["epoch"]) == 0:
        print("[-] Training log is empty. Skipping training curves.")
        return

    epochs = np.array(data["epoch"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Prediction & Total Loss
    ax1 = axes[0, 0]
    ax1.plot(epochs, data["loss_total"], label="Total Loss", color="#1f77b4", alpha=0.9)
    ax1.plot(epochs, data["loss_pred"], label="SmoothL1 Pred Loss", color="#ff7f0e", linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss Value")
    ax1.set_title("(a) Objective Optimization Dynamics", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Anti-Collapse Regularizers (SigReg)
    ax2 = axes[0, 1]
    ax2.plot(epochs, data["loss_var"], label=r"Variance Penalty ($\alpha=25$)", color="#2ca02c")
    ax2.plot(epochs, data["loss_cov"], label=r"Covariance Penalty ($\beta=1$)", color="#d62728", linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Penalty Value")
    ax2.set_title("(b) SigReg Anti-Collapse Components", fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Cosine Similarity Alignment
    ax3 = axes[1, 0]
    cos_arr = np.array(data["cosine_sim"])
    ax3.plot(epochs, cos_arr, color="#9467bd", marker="o", markersize=3, label="Cosine Alignment")
    best_idx = np.argmax(cos_arr)
    best_epoch = epochs[best_idx]
    best_cos = cos_arr[best_idx]
    ax3.scatter([best_epoch], [best_cos], color="#d62728", s=100, zorder=5, label=f"Peak: {best_cos:.4f} (Ep {int(best_epoch)})")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Cosine Similarity")
    ax3.set_title("(c) Directional Latent Future Alignment", fontweight="bold")
    ax3.set_ylim(-0.05, 1.05)
    ax3.legend(loc="lower right")
    ax3.grid(True, linestyle=":", alpha=0.6)

    # Panel 4: Representation Health (Rank & NLE)
    ax4 = axes[1, 1]
    color_rank = "#17becf"
    color_nle = "#e377c2"

    ax4.plot(epochs, data["effective_rank"], color=color_rank, label="Effective Rank (dim spread)")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Effective Rank", color=color_rank)
    ax4.tick_params(axis="y", labelcolor=color_rank)
    ax4.grid(True, linestyle=":", alpha=0.6)

    ax4_twin = ax4.twinx()
    ax4_twin.plot(epochs, data["norm_l2_error"], color=color_nle, linestyle="--", label="Normalized L2 Error")
    ax4_twin.set_ylabel("Norm L2 Error", color=color_nle)
    ax4_twin.tick_params(axis="y", labelcolor=color_nle)
    ax4.set_title("(d) Latent Rank & Relative Error", fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved training curves figure to: {output_path}")


def plot_latent_distribution(z_pred: np.ndarray, output_path: str):
    """Plot distribution of latent dimensions vs standard normal N(0,1)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Subplot A: Activation histogram vs standard normal
    ax1 = axes[0]
    flat_z = z_pred.flatten()
    if len(flat_z) > 50000:
        sample_vals = np.random.choice(flat_z, 50000, replace=False)
    else:
        sample_vals = flat_z

    ax1.hist(
        sample_vals,
        bins=60,
        density=True,
        alpha=0.65,
        color="#1f77b4",
        edgecolor="white",
        label=r"Latent Activations $z_{pred}$",
    )

    x = np.linspace(-4, 4, 200)
    # Gaussian PDF: (1 / sqrt(2*pi)) * exp(-0.5 * x^2)
    pdf = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)
    ax1.plot(x, pdf, "r--", linewidth=2.5, label=r"Target $\mathcal{N}(0, 1)$ Density")
    ax1.set_xlabel("Latent Activation Value")
    ax1.set_ylabel("Probability Density")
    ax1.set_title("(a) Empirical Latent Distribution vs Standard Normal", fontweight="bold")
    ax1.set_xlim(-4, 4)
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Subplot B: Per-dimension standard deviation across all 768 dimensions
    ax2 = axes[1]
    stds = np.std(z_pred, axis=0)
    dims = np.arange(len(stds))

    ax2.plot(dims, stds, color="#2ca02c", alpha=0.7, label=r"Dimension $\sigma_j$")
    ax2.axhline(1.0, color="red", linestyle="--", linewidth=2, label=r"SigReg Minimum Target ($\sigma \geq 1$)")
    ax2.set_xlabel("Latent Feature Dimension Index (0 to 767)")
    ax2.set_ylabel(r"Standard Deviation $\sigma$")
    ax2.set_title("(b) Per-Dimension Variance Across Driving Latent Space", fontweight="bold")
    ax2.set_ylim(0, max(2.5, float(np.max(stds)) * 1.2))
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved latent distribution figure to: {output_path}")


def plot_latent_trajectories(z_pred: np.ndarray, z_future: np.ndarray, output_path: str, n_steps: int = 25):
    """Plot 2D PCA continuous temporal manifold comparing predicted and ground-truth sequence."""
    pca = PCA(n_components=2)
    combined = np.vstack([z_pred, z_future])
    pca.fit(combined)

    z_pred_2d = pca.transform(z_pred[:n_steps])
    z_future_2d = pca.transform(z_future[:n_steps])

    fig, ax = plt.subplots(figsize=(9, 7))

    # Ground truth trajectory
    ax.plot(
        z_future_2d[:, 0],
        z_future_2d[:, 1],
        "-o",
        color="#2ca02c",
        linewidth=2.2,
        markersize=6,
        label=r"Ground Truth Future Trajectory ($z_{future}$)",
    )

    # Predicted trajectory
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
        if t % 5 == 0 or t == n_steps - 1:
            ax.text(
                z_future_2d[t, 0],
                z_future_2d[t, 1],
                f" $t_{{{t}}}$",
                fontsize=9,
                color="#1b5e20",
                fontweight="bold",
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
    parser = argparse.ArgumentParser(description="Generate LatentDrive publication figures")
    parser.add_argument("--curves_only", action="store_true", help="Only render training curves from CSV")
    args = parser.parse_args()

    results_dir = os.path.join(_PROJECT_ROOT, "results")
    csv_path = os.path.join(results_dir, "training_log.csv")
    curves_out = os.path.join(results_dir, "training_curves.png")
    dist_out = os.path.join(results_dir, "latent_distribution.png")
    traj_out = os.path.join(results_dir, "latent_pca_trajectory.png")
    ckpt_path = os.path.join(results_dir, "checkpoints", "best_model.pt")
    cache_path = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")

    print(f"\n{'='*60}")
    print("  LatentDrive — Publication Visualizations Generator")
    print(f"{'='*60}\n")

    # 1. Training Curves
    print("[1/3] Generating training curves...")
    plot_training_curves(csv_path, curves_out)

    if args.curves_only:
        print("\nFinished (--curves_only specified).")
        return

    # 2. Extract Latents
    print("\n[2/3] Loading checkpoint & computing latent trajectories...")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LatentWorldModel().to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.predictor.load_state_dict(ckpt["predictor"])
    model.eval()

    if os.path.exists(cache_path):
        cache = torch.load(cache_path, map_location="cpu")
        z_past = cache["z_past"].to(device)
        z_future = cache["z_future"].to(device)
        with torch.no_grad():
            z_pred = model.predictor(z_past)
        z_pred_np = z_pred.cpu().numpy()
        z_future_np = z_future.cpu().numpy()
    else:
        print("[-] Cache not found; skipping distribution and trajectory generation.")
        return

    # 3. Latent distribution and PCA trajectories
    print("\n[3/3] Generating latent distribution & PCA trajectory figures...")
    plot_latent_distribution(z_pred_np, dist_out)
    plot_latent_trajectories(z_pred_np, z_future_np, traj_out)

    print(f"\n{'='*60}")
    print("  All figures generated successfully in results/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
