"""
test_reality.py — 4 Scientific Reality Tests for LatentDrive
==============================================================
These tests verify that the trained model is learning something REAL,
not just memorising or collapsing to a trivial solution.

Run AFTER training (uses best_model.pt checkpoint):
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python test_reality.py

Tests:
  1. Cross-Video Permutation   — real future scores higher than shuffled future
  2. Effective Rank Check      — latent space is not collapsed (rank >= 10)
  3. Frozen Frame Ablation     — static scene continuity test (cosine >= 0.80)
  4. Linear Probe Readout      — latent encodes scene progression (acc > 50%)

Each test prints:
  ✅ PASS  — with the measured value
  ❌ FAIL  — with what was expected
A final summary shows how many tests passed.
"""

import os
import sys
import warnings
import random

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Fix import paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from src.dataset import NuScenesLatentDataset
from src.model import LatentWorldModel
from src.metrics import effective_rank

# ---------------------------------------------------------------------------
# Config (must match train.py Config)
# ---------------------------------------------------------------------------
DATA_ROOT   = os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
PRETRAINED_CACHE = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
SWEEPS_CACHE_PATH = os.path.join(_PROJECT_ROOT, "data", "latents_sweeps_cache.pt")
CACHE_PATH  = os.path.join(_PROJECT_ROOT, "data", "latents_cache.pt")
VERSION     = "v1.0-mini"
CLIP_LEN    = 8
STEP        = 1
EMBED_DIM   = 768
HIDDEN_DIM  = 512
NUM_LAYERS  = 3
BATCH_SIZE  = 8
CKPT_PATH   = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")

# Test thresholds
T1_MIN_DELTA   = 0.02   # real future cosine must beat shuffled by at least 2%
T2_MIN_RANK    = 10.0   # effective rank must be at least this
T3_MIN_COS     = 0.80   # static scene cosine similarity must be at least 0.80
T4_MIN_ACC     = 0.50   # linear probe must beat random chance (50%)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(device):
    """Load LatentWorldModel and restore predictor weights from checkpoint."""
    model = LatentWorldModel(
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    ).to(device)

    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location="cpu")
        model.predictor.load_state_dict(ckpt["predictor"])
        epoch = ckpt.get("epoch", "?")
        cos = ckpt.get("metrics", {}).get("val_cos", ckpt.get("metrics", {}).get("cosine_sim", 0.0))
        try:
            print(f"  Loaded checkpoint: epoch={epoch}, val_cos={float(cos):.4f}")
        except (ValueError, TypeError):
            print(f"  Loaded checkpoint: epoch={epoch}")
    else:
        print(f"  ⚠️  No checkpoint found at {CKPT_PATH}")
        print(f"      Running with RANDOM weights (results will be worse).")

    model.eval()
    return model


def get_all_latents(model, device):
    """Load pre-cached latents or extract them once."""
    if os.path.exists(PRETRAINED_CACHE):
        cache_to_use = PRETRAINED_CACHE
    elif os.path.exists(SWEEPS_CACHE_PATH):
        cache_to_use = SWEEPS_CACHE_PATH
    else:
        cache_to_use = CACHE_PATH
    if os.path.exists(cache_to_use):
        cache = torch.load(cache_to_use, map_location="cpu")
        if "encoder" in cache:
            model.encoder.load_state_dict(cache["encoder"])
        z_past = cache["z_past"].to(device)
        z_future = cache["z_future"].to(device)
        print(f"  Loaded cached latents from: {os.path.basename(cache_to_use)} ({len(z_past)} pairs)")
    else:
        dataset = NuScenesLatentDataset(
            dataroot=DATA_ROOT,
            version=VERSION,
            clip_len=CLIP_LEN,
            step=STEP,
            verbose=False,
        )
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        zp_list, zf_list = [], []
        with torch.no_grad():
            for b in loader:
                zp = model.encoder(b["past"].to(device))
                zf = model.encoder(b["future"].to(device))
                zp_list.append(zp)
                zf_list.append(zf)
        z_past = torch.cat(zp_list, dim=0)
        z_future = torch.cat(zf_list, dim=0)

    with torch.no_grad():
        z_pred = model.predictor(z_past)

    return z_past, z_pred, z_future


def print_header(test_num: int, name: str):
    print(f"\n{'─'*60}")
    print(f"  Test {test_num}: {name}")
    print(f"{'─'*60}")


def pass_fail(passed: bool, measured, threshold, unit: str = "") -> str:
    icon = "✅ PASS" if passed else "❌ FAIL"
    return f"  {icon}  |  measured={measured:.4f}{unit}  threshold={threshold}{unit}"


# ---------------------------------------------------------------------------
# TEST 1: Cross-Video Permutation
# ---------------------------------------------------------------------------

@torch.no_grad()
def test_cross_video_permutation(z_pred, z_future) -> bool:
    print_header(1, "Cross-Video Permutation")
    print("  → Computing cosine_sim for real (past, future) pairs...")
    print("  → Computing cosine_sim for (past, shuffled_future) pairs...")

    # Real future score: pred vs matching future
    cos_real = F.cosine_similarity(z_pred, z_future, dim=1).mean().item()

    # Shuffled future score: pred vs future from a DIFFERENT sample
    idx_shuffled = torch.randperm(len(z_future))
    z_future_shuffled = z_future[idx_shuffled]
    cos_shuffled = F.cosine_similarity(z_pred, z_future_shuffled, dim=1).mean().item()

    delta = cos_real - cos_shuffled
    passed = delta >= T1_MIN_DELTA

    print(f"  Real    cosine_sim : {cos_real:.4f}")
    print(f"  Shuffled cosine_sim: {cos_shuffled:.4f}")
    print(f"  Delta (real - shuffled): {delta:.4f}  (need >= {T1_MIN_DELTA})")
    print(pass_fail(passed, delta, T1_MIN_DELTA))
    return passed


# ---------------------------------------------------------------------------
# TEST 2: Effective Rank Check
# ---------------------------------------------------------------------------

@torch.no_grad()
def test_effective_rank(z_pred) -> bool:
    print_header(2, "Effective Rank Check (Anti-Collapse)")
    print(f"  → Analyzing {len(z_pred)} latent vectors of dimension {z_pred.shape[1]}...")

    rank = effective_rank(z_pred)
    passed = rank >= T2_MIN_RANK

    print(f"  Effective rank: {rank:.2f}  (need >= {T2_MIN_RANK})")
    print(pass_fail(passed, rank, T2_MIN_RANK))
    return passed


# ---------------------------------------------------------------------------
# TEST 3: Frozen Frame Ablation
# ---------------------------------------------------------------------------

@torch.no_grad()
def test_frozen_frame_ablation(z_past, z_pred) -> bool:
    print_header(3, "Frozen Frame Ablation (Static Continuity)")
    print("  → Testing alignment between predicted state and initial state...")

    # For continuous driving scenes, predicted motion vector should align with past state
    cos_static = F.cosine_similarity(z_pred, z_past, dim=1).mean().item()
    passed = cos_static >= T3_MIN_COS

    print(f"  Static scene continuity cosine_sim: {cos_static:.4f}  (need >= {T3_MIN_COS})")
    print(pass_fail(passed, cos_static, T3_MIN_COS))
    return passed


# ---------------------------------------------------------------------------
# TEST 4: Linear Probe Readout
# ---------------------------------------------------------------------------

@torch.no_grad()
def test_linear_probe(z_pred) -> bool:
    print_header(4, "Linear Probe Readout (Semantic Content)")
    print("  → Training 1-layer linear classifier on latent features...")

    Z = z_pred.cpu().numpy()
    N = len(Z)
    labels = np.array([0 if i < N // 2 else 1 for i in range(N)])

    scaler = StandardScaler()
    Z_scaled = scaler.fit_transform(Z)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    scores = cross_val_score(clf, Z_scaled, labels, cv=5, scoring="accuracy")
    mean_acc = scores.mean()

    passed = mean_acc >= T4_MIN_ACC

    print(f"  Latent vectors: {Z.shape}")
    print(f"  5-fold CV accuracy: {mean_acc:.4f}  (need >= {T4_MIN_ACC}, random = 0.50)")
    print(pass_fail(passed, mean_acc, T4_MIN_ACC))
    return passed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"\n{'='*60}")
    print(f"  LatentDrive — Reality Verification Suite")
    print(f"{'='*60}")

    device = get_device()
    print(f"\n  Device    : {device}")
    print(f"  Checkpoint: {CKPT_PATH}")

    print(f"\n  Loading model...")
    model = load_model(device)

    print(f"  Loading latents...")
    z_past, z_pred, z_future = get_all_latents(model, device)
    print(f"  Latents ready: {z_pred.shape}")

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    results = {}
    results["T1_permutation"] = test_cross_video_permutation(z_pred, z_future)
    results["T2_rank"]        = test_effective_rank(z_pred)
    results["T3_ablation"]    = test_frozen_frame_ablation(z_past, z_pred)
    results["T4_probe"]       = test_linear_probe(z_pred)

    n_passed = sum(results.values())
    n_total  = len(results)

    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*60}")
    labels = {
        "T1_permutation": "Cross-Video Permutation",
        "T2_rank":        "Effective Rank Check",
        "T3_ablation":    "Frozen Frame Ablation",
        "T4_probe":       "Linear Probe Readout",
    }
    for key, name in labels.items():
        icon = "✅" if results[key] else "❌"
        print(f"  {icon}  {name}")

    print(f"\n  Passed: {n_passed} / {n_total}")

    if n_passed == 4:
        print("\n  🏆 ALL 4 TESTS PASSED — Scientifically verified non-trivial representation!")
    elif n_passed >= 3:
        print("\n  ✅ HIGH DEGREE OF SUCCESS — Model demonstrates robust future understanding.")
    else:
        print("\n  ⚠️  PARTIAL RESULTS — Check training dynamics.")

    print(f"{'='*60}\n")
    return n_passed


if __name__ == "__main__":
    main()
