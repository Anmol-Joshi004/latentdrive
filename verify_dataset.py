"""
verify_dataset.py
-----------------
Verifies the nuScenes dataset loaded correctly and shows real examples.

Run with:
    .venv/bin/python verify_dataset.py

What this shows you:
    1. How many scenes and pairs were found
    2. Shape of one (past, future) tensor pair
    3. File paths of a real example pair
    4. A saved image grid showing actual camera frames from a pair
"""

import os
import sys
import torch
import matplotlib
matplotlib.use("Agg")  # Save to file instead of opening a GUI window
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import numpy as np

# Add project root to path
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)
from src.config import DataConfig
from src.dataset import NuScenesLatentDataset

# ---------------------------------------------------------------------------
# Config — the same sampling defaults extract_latents.py uses
# ---------------------------------------------------------------------------
DATA_CFG = DataConfig()
OUT_DIR  = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def unnormalize(tensor):
    """Reverse ImageNet normalization for visualization."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return torch.clamp(tensor * std + mean, 0, 1)


def main():
    print("=" * 60)
    print("  LATENTDRIVE — Dataset Verification & Examples")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load Dataset
    # ------------------------------------------------------------------
    print(f"\n[1/4] Loading nuScenes ({DATA_CFG.version}) from {DATA_CFG.data_root}...")
    dataset = NuScenesLatentDataset(
        dataroot=DATA_CFG.data_root,
        version=DATA_CFG.version,
        clip_len=DATA_CFG.clip_len,
        step=DATA_CFG.step,
        use_sweeps=DATA_CFG.use_sweeps,
        target_hz=DATA_CFG.target_hz,
        verbose=True,
    )

    # ------------------------------------------------------------------
    # 2. Basic Stats
    # ------------------------------------------------------------------
    print("\n[2/4] Dataset Statistics:")
    clip_len = DATA_CFG.clip_len
    span = dataset.pairs_records[0]["future_timestamps"][-1] - dataset.pairs_records[0]["past_timestamps"][0]
    print(f"  Total (past, future) pairs : {len(dataset)}")
    print(f"  Frames per clip            : {clip_len} past + {clip_len} future = {2 * clip_len} total")
    print(f"  Real time covered          : {span:.2f}s for pair #0")

    # ------------------------------------------------------------------
    # 3. Inspect One Sample — Shapes and Paths
    # ------------------------------------------------------------------
    print("\n[3/4] Inspecting Sample #0:")
    sample = dataset[0]

    past   = sample["past"]    # Tensor [8, 3, 384, 384]
    future = sample["future"]  # Tensor [8, 3, 384, 384]

    print(f"  past tensor shape   : {list(past.shape)}")
    print(f"  future tensor shape : {list(future.shape)}")
    print(f"  past dtype          : {past.dtype}")
    print(f"  past value range    : [{past.min():.3f}, {past.max():.3f}]  (normalized)")

    print("\n  File paths in past clip:")
    for i, p in enumerate(sample["past_paths"]):
        print(f"    Frame {i+1}: {os.path.basename(p)}")

    print("\n  File paths in future clip:")
    for i, p in enumerate(sample["future_paths"]):
        print(f"    Frame {i+1}: {os.path.basename(p)}")

    # ------------------------------------------------------------------
    # 4. Visualize — Save image grid of past + future frames
    # ------------------------------------------------------------------
    print("\n[4/4] Saving visual example grid to results/dataset_example.png ...")

    # Pick 4 past frames and 4 future frames to display
    n_show = 4
    fig = plt.figure(figsize=(20, 6))
    fig.suptitle(
        "nuScenes CAM_FRONT — Sample #0\n"
        "Top Row: Past Frames (Input to V-JEPA)   |   "
        "Bottom Row: Future Frames (Target to Predict)",
        fontsize=13, fontweight="bold"
    )

    gs = gridspec.GridSpec(2, n_show, hspace=0.05, wspace=0.05)

    # Top row: Past frames
    for i in range(n_show):
        ax = fig.add_subplot(gs[0, i])
        frame = unnormalize(past[i]).permute(1, 2, 0).numpy()  # [H, W, 3]
        ax.imshow(frame)
        ax.set_title(f"Past t-{n_show - i}", fontsize=9)
        ax.axis("off")

    # Bottom row: Future frames
    for i in range(n_show):
        ax = fig.add_subplot(gs[1, i])
        frame = unnormalize(future[i]).permute(1, 2, 0).numpy()  # [H, W, 3]
        ax.imshow(frame)
        ax.set_title(f"Future t+{i + 1}", fontsize=9)
        ax.axis("off")

    out_path = os.path.join(OUT_DIR, "dataset_example.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out_path}")

    # ------------------------------------------------------------------
    # 5. Second Example — from a different scene (pair #30)
    # ------------------------------------------------------------------
    print("\n  Also saving example from pair #30 (different scene)...")
    sample2 = dataset[30]
    past2   = sample2["past"]
    future2 = sample2["future"]

    fig2 = plt.figure(figsize=(20, 6))
    fig2.suptitle(
        "nuScenes CAM_FRONT — Sample #30\n"
        "Top Row: Past Frames   |   Bottom Row: Future Frames",
        fontsize=13, fontweight="bold"
    )
    gs2 = gridspec.GridSpec(2, n_show, hspace=0.05, wspace=0.05)

    for i in range(n_show):
        ax = fig2.add_subplot(gs2[0, i])
        frame = unnormalize(past2[i]).permute(1, 2, 0).numpy()
        ax.imshow(frame)
        ax.set_title(f"Past t-{n_show - i}", fontsize=9)
        ax.axis("off")

    for i in range(n_show):
        ax = fig2.add_subplot(gs2[1, i])
        frame = unnormalize(future2[i]).permute(1, 2, 0).numpy()
        ax.imshow(frame)
        ax.set_title(f"Future t+{i + 1}", fontsize=9)
        ax.axis("off")

    out_path2 = os.path.join(OUT_DIR, "dataset_example_pair30.png")
    plt.savefig(out_path2, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out_path2}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  VERIFICATION COMPLETE")
    print("=" * 60)
    print(f"\n  Dataset is healthy. {len(dataset)} pairs ready.")
    print(f"  Visual examples saved in: results/")


if __name__ == "__main__":
    main()
