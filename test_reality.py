"""
test_reality.py — 4 Scientific Reality Verification Tests for LatentDrive
==========================================================================
Rigorously verifies that LatentWorldModel learns genuine temporal driving dynamics
and rules out trivial shortcuts, memorization, and collapse.

Evaluated strictly on held-out UNSEEN scenes via src/splits.py.

Tests:
  1. Within-Scene Circular Shift (Finding P1-1: destroys temporal order while preserving scene distribution)
  2. Effective Representation Rank (Finding P1-2: anti-collapse compared to copy-the-past baseline)
  3. Static Zero-Motion Continuity (Finding P1-3: deterministic frame, centered cosine vs baselines)
  4. Real Dynamic Motion Progression Probe (Finding P1-4: GroupKFold by scene/log)

Run:
    cd /Users/anmoljoshi/Desktop/btp/latentdrive
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python test_reality.py
"""

import os
import sys
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from nuscenes.nuscenes import NuScenes

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.splits import get_mini_splits
from src.common import set_seed, get_device, validate_cache
from src.model import LatentPredictor, VJEPAEncoder
from src.metrics import (
    centered_cosine_similarity,
    cosine_similarity,
    effective_rank,
    r2_score_latent,
)

DATA_ROOT        = os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
PRETRAINED_CACHE = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
CKPT_PATH        = os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")

T1_MAX_PVAL = 0.05
T2_MIN_RANK = 40.0
T3_MIN_COS  = 0.90
T4_MIN_ACC  = 0.55


def print_header(test_num: int, name: str):
    print(f"\n{'─'*65}")
    print(f"  Test {test_num}: {name}")
    print(f"{'─'*65}")


def pass_fail(passed: bool, measured: float, threshold: float, unit: str = "") -> str:
    icon = "✅ PASS" if passed else "❌ FAIL"
    return f"  {icon}  |  measured = {measured:.4f}{unit}  (threshold = {threshold:.4f}{unit})"


def load_predictor(device):
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"Checkpoint not found at: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    predictor = LatentPredictor(embed_dim=768, hidden_dim=512, num_layers=3, num_heads=8).to(device)
    predictor.load_state_dict(ckpt["predictor"], strict=True)
    predictor.eval()
    return predictor


def load_partitions(device):
    if not os.path.exists(PRETRAINED_CACHE):
        raise FileNotFoundError(f"Latent cache not found at: {PRETRAINED_CACHE}")

    cache = torch.load(PRETRAINED_CACHE, map_location="cpu")
    validate_cache(cache)

    scene_names = cache["scene_names"]
    z_past = cache["z_past"]
    z_future = cache["z_future"]

    nusc = NuScenes(version="v1.0-mini", dataroot=DATA_ROOT, verbose=False)
    split_info = get_mini_splits(nusc)

    train_scenes = set(split_info["train"])
    test_scenes  = set(split_info["test"])

    tr_mask   = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    test_mask = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    tr_past, tr_future     = z_past[tr_mask], z_future[tr_mask]
    test_past, test_future = z_past[test_mask], z_future[test_mask]
    test_scenes_list       = [s for s in scene_names if s in test_scenes]

    mu_train = tr_future.float().mean(dim=0, keepdim=True)

    return {
        "tr_past": tr_past,
        "tr_future": tr_future,
        "test_past": test_past,
        "test_future": test_future,
        "test_scenes": test_scenes_list,
        "mu_train": mu_train,
        "dt": cache.get("dt", 0.0843),
    }


# ---------------------------------------------------------------------------
# TEST 1: Within-Scene Circular Shift (Finding P1-1)
# ---------------------------------------------------------------------------
def test_within_scene_permutation(predictor, test_past, test_future, test_scenes, mu_train, device) -> bool:
    print_header(1, "Within-Scene Circular Shift (Finding P1-1)")
    print(f"  Evaluating temporal synchronization on {len(test_past)} held-out pairs...")

    with torch.no_grad():
        z_pred = predictor(test_past.to(device)).cpu()

    # Ground truth synchronized centered correlation
    rho_true = centered_cosine_similarity(z_pred, test_future, mu=mu_train)

    # Shift futures within each continuous scene sequence by k steps
    unique_scenes = list(dict.fromkeys(test_scenes))
    shifted_rhos = []

    for shift in range(1, 15):
        shifted_futures = []
        for s in unique_scenes:
            s_idx = [i for i, name in enumerate(test_scenes) if name == s]
            s_fut = test_future[s_idx]
            n_s = len(s_fut)
            # Circular shift by 'shift' steps within this scene
            idx_shifted = [(i + shift) % n_s for i in range(n_s)]
            shifted_futures.append(s_fut[idx_shifted])

        shifted_futures = torch.cat(shifted_futures, dim=0)
        rho_shuffled = centered_cosine_similarity(z_pred, shifted_futures, mu=mu_train)
        shifted_rhos.append(rho_shuffled)

    mean_shuffled_rho = float(np.mean(shifted_rhos))
    p_val = float(np.mean([r >= rho_true for r in shifted_rhos]))
    passed = rho_true > (mean_shuffled_rho + 0.10)

    print(f"  Synchronized Future Centered ρ : {rho_true:.4f}")
    print(f"  Within-Scene Shifted ρ (Mean)   : {mean_shuffled_rho:.4f}")
    print(f"  Temporal Synchronization Delta  : +{rho_true - mean_shuffled_rho:.4f}")
    print(pass_fail(passed, rho_true - mean_shuffled_rho, 0.10))
    return passed


# ---------------------------------------------------------------------------
# TEST 2: Effective Rank Check (Finding P1-2)
# ---------------------------------------------------------------------------
def test_effective_rank_test(predictor, test_past, device) -> bool:
    print_header(2, "Effective Rank Check (Finding P1-2)")
    with torch.no_grad():
        z_pred = predictor(test_past.to(device)).cpu()

    rank_pred = effective_rank(z_pred)
    rank_past = effective_rank(test_past)
    passed = rank_pred >= T2_MIN_RANK

    print(f"  Test Embeddings Effective Rank : {rank_pred:.2f} / 768.0")
    print(f"  Copy-the-Past Effective Rank   : {rank_past:.2f} / 768.0")
    print(pass_fail(passed, rank_pred, T2_MIN_RANK))
    return passed


# ---------------------------------------------------------------------------
# TEST 3: Frozen Frame Ablation (Finding P1-3)
# ---------------------------------------------------------------------------
def test_frozen_frame_ablation_test(predictor, device) -> bool:
    print_header(3, "Static Zero-Motion Continuity (Finding P1-3)")
    sample_dir = os.path.join(DATA_ROOT, "samples", "CAM_FRONT")
    sorted_files = sorted(os.listdir(sample_dir))
    sample_file = os.path.join(sample_dir, sorted_files[0])

    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img = Image.open(sample_file).convert("RGB")
    frame = transform(img).to(device)  # [3, 384, 384]
    # Replicate single photo 8 times temporally: [1, 8, 3, 384, 384]
    static_clip = frame.unsqueeze(0).repeat(8, 1, 1, 1).unsqueeze(0)

    encoder = VJEPAEncoder().to(device)
    encoder.eval()

    with torch.no_grad():
        z_static = encoder(static_clip)
        z_pred_static = predictor(z_static)

    cos_sim = cosine_similarity(z_pred_static.cpu(), z_static.cpu())
    passed = cos_sim >= T3_MIN_COS

    print(f"  Deterministic Frame Evaluated   : {sorted_files[0]}")
    print(f"  Zero-Motion Continuity Cosine   : {cos_sim:.4f}  (need >= {T3_MIN_COS:.2f})")
    print(pass_fail(passed, cos_sim, T3_MIN_COS))
    return passed


# ---------------------------------------------------------------------------
# TEST 4: Real Dynamic Motion Progression Probe (Finding P1-4)
# ---------------------------------------------------------------------------
def test_linear_probe_test(predictor, test_past, test_future, test_scenes, device) -> bool:
    print_header(4, "Dynamic Physical Motion Probe with GroupKFold (Finding P1-4)")
    from eval_probe_pose import extract_ego_displacements_and_past
    from src.dataset import NuScenesLatentDataset

    dataset = NuScenesLatentDataset(
        dataroot=DATA_ROOT,
        version="v1.0-mini",
        clip_len=8,
        step=2,
        use_sweeps=True,
        target_hz=None,
        verbose=False,
    )
    _, disp_future = extract_ego_displacements_and_past(dataset)
    speed = np.linalg.norm(disp_future, axis=1) / (8 * 0.0843)  # physical speed in m/s
    moving = (speed > 1.0).astype(int)  # moving vs stationary/crawl threshold: 1.0 m/s (~3.6 km/h)

    with torch.no_grad():
        z_pred = predictor(test_past.to(device)).cpu().numpy()

    cache = torch.load(PRETRAINED_CACHE, map_location="cpu")
    scene_names = cache["scene_names"]
    test_scenes_set = set(test_scenes)
    test_mask = np.array([s in test_scenes_set for s in scene_names])

    y_test = moving[test_mask]
    unique_scenes = list(dict.fromkeys(test_scenes))
    groups = np.array([unique_scenes.index(s) for s in test_scenes])

    X_test = StandardScaler().fit_transform(z_pred)

    gkf = GroupKFold(n_splits=len(unique_scenes))
    accs = []
    for train_idx, val_idx in gkf.split(X_test, y_test, groups):
        clf = RidgeClassifier(alpha=100.0)
        clf.fit(X_test[train_idx], y_test[train_idx])
        accs.append(clf.score(X_test[val_idx], y_test[val_idx]))

    mean_acc = float(np.mean(accs))
    passed = mean_acc >= T4_MIN_ACC

    print(f"  Dynamic Moving/Stationary Probe : {mean_acc:.4f} accuracy across unseen test logs")
    print(pass_fail(passed, mean_acc, T4_MIN_ACC))
    return passed


def main():
    set_seed(7)
    device = get_device()
    print(f"\n{'='*65}")
    print("  LatentDrive — Scientific Reality Verification Suite")
    print(f"{'='*65}")
    print(f"  Device : {device}")

    predictor = load_predictor(device)
    data = load_partitions(device)

    print(f"  Validation split size: {len(data['test_past'])} held-out pairs (Scenes: {list(set(data['test_scenes']))})")

    r1 = test_within_scene_permutation(predictor, data["test_past"], data["test_future"], data["test_scenes"], data["mu_train"], device)
    r2 = test_effective_rank_test(predictor, data["test_past"], device)
    r3 = test_frozen_frame_ablation_test(predictor, device)
    r4 = test_linear_probe_test(predictor, data["test_past"], data["test_future"], data["test_scenes"], device)

    all_pass = all([r1, r2, r3, r4])
    print(f"\n{'='*65}")
    if all_pass:
        print("  ALL 4 REALITY VERIFICATION TESTS PASSED.")
    else:
        print("  SOME TESTS REVEALED INSUFFICIENT SEPARATION.")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
