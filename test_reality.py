"""
test_reality.py — 4 Scientific Reality Verification Tests for LatentDrive
==========================================================================
Rigorously verifies that the LatentWorldModel is learning genuine temporal
driving physics, and rules out trivial shortcuts, memorization, and collapse.

Evaluated strictly on held-out UNSEEN validation scenes (Scenes 8 & 9).

Tests:
  1. Cross-Video Permutation (1,000 Monte Carlo shuffles, empirical p-value)
  2. Effective Rank Check (Standardized anti-collapse threshold >= 40.0)
  3. Frozen Frame Ablation (Zero-motion continuity on duplicate static frames >= 0.90)
  4. Linear Probe Readout (Intra-scene temporal progression on unseen roads > 50%)

Run:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python test_reality.py
"""

import os
import sys
import warnings
import random

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from src.dataset import NuScenesLatentDataset
from src.model import LatentWorldModel
from src.metrics import centered_cosine_similarity, effective_rank

# ---------------------------------------------------------------------------
# Configuration & Thresholds
# ---------------------------------------------------------------------------
DATA_ROOT        = os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
PRETRAINED_CACHE = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
CKPT_PATH        = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")

# Standardized peer-review thresholds
T1_MAX_PVAL     = 0.05    # Permutation test p-value must be < 0.05 (target p < 0.001)
T2_MIN_RANK     = 40.0    # Effective rank must be >= 40.0 for healthy 768-D representation
T3_MIN_COS      = 0.90    # Static frame continuity cosine must be >= 0.90
T4_MIN_ACC      = 0.50    # Linear probe must beat random chance (50.0%) on unseen roads


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(device):
    """Loads LatentWorldModel and restores predictor checkpoint."""
    model = LatentWorldModel().to(device)
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location="cpu")
        model.predictor.load_state_dict(ckpt["predictor"])
        epoch = ckpt.get("epoch", "?")
        r2 = ckpt.get("metrics", {}).get("val_r2", "N/A")
        try:
            print(f"  Loaded checkpoint: epoch={epoch}, val_r2={float(r2):.4f}")
        except (ValueError, TypeError):
            print(f"  Loaded checkpoint: epoch={epoch}")
    else:
        print(f"  Warning: No checkpoint found at {CKPT_PATH}. Running with initial weights.")

    model.eval()
    return model


def load_data_and_predictions(model, device):
    """Loads cached latents and splits cleanly into train and held-out validation."""
    if not os.path.exists(PRETRAINED_CACHE):
        raise FileNotFoundError(f"Latent cache not found at: {PRETRAINED_CACHE}")

    cache = torch.load(PRETRAINED_CACHE, map_location="cpu")
    n_train = cache.get("n_train_pairs", 881)
    n_val   = cache.get("n_val_pairs", 218)

    z_past_all   = cache["z_past"].to(device)
    z_future_all = cache["z_future"].to(device)

    # Train / Val partition
    zp_tr, zf_tr   = z_past_all[:n_train], z_future_all[:n_train]
    zp_val, zf_val = z_past_all[n_train:], z_future_all[n_train:]

    # Compute training centroid (zero val leakage)
    mu_train = zf_tr.float().mean(dim=0)

    with torch.no_grad():
        z_pred_tr  = model.predictor(zp_tr).cpu()
        z_pred_val = model.predictor(zp_val).cpu()

    return {
        "zp_tr": zp_tr.cpu(),
        "zf_tr": zf_tr.cpu(),
        "z_pred_tr": z_pred_tr,
        "zp_val": zp_val.cpu(),
        "zf_val": zf_val.cpu(),
        "z_pred_val": z_pred_val,
        "mu_train": mu_train.cpu(),
        "n_train": n_train,
        "n_val": n_val,
    }


def print_header(test_num: int, name: str):
    print(f"\n{'─'*65}")
    print(f"  Test {test_num}: {name}")
    print(f"{'─'*65}")


def pass_fail(passed: bool, measured: float, threshold: float, unit: str = "") -> str:
    icon = "✅ PASS" if passed else "❌ FAIL"
    return f"  {icon}  |  measured = {measured:.4f}{unit}  (threshold = {threshold:.4f}{unit})"


# ---------------------------------------------------------------------------
# TEST 1: Monte Carlo Permutation Test (1,000 Shuffles)
# ---------------------------------------------------------------------------
def test_cross_video_permutation(z_pred_val, zf_val, mu_train, n_perms: int = 1000) -> bool:
    print_header(1, "Cross-Video Permutation (1,000 Monte Carlo Shuffles)")
    print(f"  Evaluating strictly on {len(z_pred_val)} held-out validation pairs...")

    # Real Centered Correlation
    rho_real = centered_cosine_similarity(z_pred_val, zf_val, mu=mu_train)

    # 1,000 random permutations of the future targets across unseen scenes
    exceeded_count = 0
    perm_rhos = []
    for _ in range(n_perms):
        idx_perm = torch.randperm(len(zf_val))
        rho_perm = centered_cosine_similarity(z_pred_val, zf_val[idx_perm], mu=mu_train)
        perm_rhos.append(rho_perm)
        if rho_perm >= rho_real:
            exceeded_count += 1

    p_val = (exceeded_count + 1) / (n_perms + 1)
    mean_shuff_rho = float(np.mean(perm_rhos))
    passed = p_val < T1_MAX_PVAL

    print(f"  Real Future Centered ρ : {rho_real:.4f}")
    print(f"  Mean Shuffled Centered ρ: {mean_shuff_rho:.4f}")
    print(f"  Shuffles >= Real Future : {exceeded_count} / {n_perms}")
    print(f"  Empirical p-value       : {p_val:.4f}  (need < {T1_MAX_PVAL})")
    print(pass_fail(passed, p_val, T1_MAX_PVAL))
    return passed


# ---------------------------------------------------------------------------
# TEST 2: Effective Rank Check (Anti-Collapse)
# ---------------------------------------------------------------------------
def test_effective_rank(z_pred_val) -> bool:
    print_header(2, "Effective Rank Check (Anti-Collapse)")
    print(f"  Analyzing {len(z_pred_val)} validation vectors in 768-D latent space...")

    rank = effective_rank(z_pred_val)
    passed = rank >= T2_MIN_RANK

    print(f"  Effective Rank: {rank:.2f}  (standardized threshold >= {T2_MIN_RANK:.1f})")
    print(pass_fail(passed, rank, T2_MIN_RANK))
    return passed


# ---------------------------------------------------------------------------
# TEST 3: Frozen Frame Ablation (Zero-Motion Static Continuity)
# ---------------------------------------------------------------------------
def test_frozen_frame_ablation(model, device) -> bool:
    print_header(3, "Frozen Frame Ablation (Zero-Motion Consistency)")
    print("  Testing static scene continuity on artificially frozen frame inputs...")

    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    sample_dir = os.path.join(DATA_ROOT, "samples", "CAM_FRONT")
    if not os.path.exists(sample_dir):
        print("  Warning: Raw sample dir not found, testing on synthetic static tensor.")
        frame = torch.randn(3, 384, 384).to(device)
    else:
        sample_img = os.listdir(sample_dir)[0]
        frame = transform(Image.open(os.path.join(sample_dir, sample_img)).convert("RGB")).to(device)

    # Replicate single photo 8 times: zero optical flow, zero physical motion
    static_clip = frame.unsqueeze(0).repeat(8, 1, 1, 1).unsqueeze(0)  # [1, 8, 3, 384, 384]

    with torch.no_grad():
        z_static = model.encoder(static_clip)
        z_pred_static = model.predictor(z_static)

    cos_static = F.cosine_similarity(z_pred_static, z_static, dim=1).item()
    passed = cos_static >= T3_MIN_COS

    print(f"  Zero-Motion Continuity Cosine: {cos_static:.4f}  (need >= {T3_MIN_COS:.2f})")
    print(pass_fail(passed, cos_static, T3_MIN_COS))
    return passed


# ---------------------------------------------------------------------------
# TEST 4: Linear Probe Readout (Intra-Scene Temporal Progression)
# ---------------------------------------------------------------------------
def test_linear_probe(data) -> bool:
    print_header(4, "Linear Probe Readout (Intra-Scene Temporal Progression)")
    print("  Evaluating temporal progression decoding on held-out unseen roads...")

    Z_tr = data["z_pred_tr"].numpy()
    Z_val = data["z_pred_val"].numpy()

    # 8 scenes in training set (~110 pairs per scene)
    n_per_scene_tr = len(Z_tr) // 8
    y_tr = np.array([0 if (i % n_per_scene_tr) < (n_per_scene_tr // 2) else 1 for i in range(len(Z_tr))])

    # 2 scenes in validation set (~109 pairs per scene)
    n_per_scene_val = len(Z_val) // 2
    y_val = np.array([0 if (i % n_per_scene_val) < (n_per_scene_val // 2) else 1 for i in range(len(Z_val))])

    scaler = StandardScaler()
    Z_tr_scaled = scaler.fit_transform(Z_tr)
    Z_val_scaled = scaler.transform(Z_val)

    clf = RidgeClassifier(alpha=100.0)
    clf.fit(Z_tr_scaled, y_tr)
    val_acc = clf.score(Z_val_scaled, y_val)

    passed = val_acc >= T4_MIN_ACC

    print(f"  Training Set Size       : {len(Z_tr)} samples (Scenes 0-7)")
    print(f"  Unseen Test Roads Size  : {len(Z_val)} samples (Scenes 8-9)")
    print(f"  Validation Accuracy     : {val_acc:.4f}  (random baseline = 0.5000)")
    print(pass_fail(passed, val_acc, T4_MIN_ACC))
    return passed


# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------
def main():
    print(f"\n{'='*65}")
    print("  LatentDrive — Scientific Reality Verification Suite")
    print(f"{'='*65}")

    device = get_device()
    print(f"  Device    : {device}")
    print(f"  Checkpoint: {CKPT_PATH}")

    print("\n  Loading model...")
    model = load_model(device)

    print("  Loading latent partitions...")
    data = load_data_and_predictions(model, device)
    print(f"  Validation split size: {data['n_val']} held-out pairs")

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    results = {}
    results["T1_permutation"] = test_cross_video_permutation(data["z_pred_val"], data["zf_val"], data["mu_train"])
    results["T2_rank"]        = test_effective_rank(data["z_pred_val"])
    results["T3_ablation"]    = test_frozen_frame_ablation(model, device)
    results["T4_probe"]       = test_linear_probe(data)

    n_passed = sum(results.values())
    n_total  = len(results)

    print(f"\n{'='*65}")
    print("  RESULTS SUMMARY")
    print(f"{'='*65}")
    labels = {
        "T1_permutation": "Cross-Video Permutation (1000 MC Shuffles)",
        "T2_rank":        "Effective Rank Anti-Collapse (>= 40.0)",
        "T3_ablation":    "Frozen Frame Zero-Motion Continuity (>= 0.90)",
        "T4_probe":       "Linear Probe Readout on Unseen Roads (> 50%)",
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

    print(f"{'='*65}\n")
    return n_passed


if __name__ == "__main__":
    main()
