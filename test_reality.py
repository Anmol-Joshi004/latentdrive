"""
test_reality.py — Reality checks for the LatentPredictor
========================================================
Asks whether the predictor learned temporal dynamics beyond copy-the-past.
Every check also scores copy-the-past (z_pred = z_past) on the same pairs.

Evidence tests (must beat copy-the-past by a margin):
  1. Within-scene circular shift — predictions must align with their own
     future much better than with time-shifted futures (permutation p-value),
     and better than copy-the-past does.
  4. Moving vs. stationary probe — a linear classifier fit on TRAINING-scene
     predictions must classify held-out pairs better than the same probe on
     z_past and better than always guessing the majority class.

Sanity checks (an untrained, zero-initialised predictor also passes these, so
they are not evidence of learning):
  2. Effective rank — predictions have not collapsed.
  3. No drift — a frozen frame repeated 8× stays (almost) where it is.

Evaluates inner-val by default; `--split test` must be explicit.
"""

import argparse
import math
import os
import sys
import warnings

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.common import get_device, set_seed
from src.evaluation import add_eval_args, load_eval_context, predict, split_summary, warn_if_test
from src.metrics import centered_cosine_similarity, cosine_similarity, effective_rank
from src.model import to_vector

T1_MIN_DELTA = 0.10        # synchronized ρ minus mean shifted ρ
T1_MAX_PVAL = 0.05         # permutation p-value over shifts
T1_MIN_MARGIN = 0.01       # synchronized ρ over copy-the-past's synchronized ρ
T2_MIN_RANK = 40.0
T3_MIN_COS = 0.90
T4_MIN_ACC = 0.55
T4_MIN_MARGIN = 0.02       # accuracy over max(z_past probe, majority class)
MOVING_SPEED_MPS = 1.0


def print_header(test_num: int, name: str):
    print(f"\n{'─'*72}\n  Test {test_num}: {name}\n{'─'*72}")


def verdict(passed: bool | None) -> str:
    return "SKIPPED" if passed is None else ("PASS" if passed else "FAIL")


# ---------------------------------------------------------------------------
# TEST 1: Within-scene circular shift
# ---------------------------------------------------------------------------
def test_within_scene_shift(ctx, split, z_pred, device) -> bool:
    print_header(1, "Within-scene circular shift (evidence)")
    mu = ctx.mu_train
    target = to_vector(split.z_future)
    preds = {"LatentPredictor": to_vector(z_pred), "Copy-the-past": to_vector(split.z_past)}

    rows_by_scene = {}
    for i, s in enumerate(split.scenes):
        rows_by_scene.setdefault(s, []).append(i)
    # Shifts smaller than one full pair window compare against nearly identical futures
    min_shift = math.ceil(2 * ctx.cache["clip_len"] / ctx.cache["step"])
    max_shift = min(len(r) for r in rows_by_scene.values())
    shifts = list(range(min_shift, max_shift))
    if not shifts:
        print(f"  Scenes are too short for shifts ≥ {min_shift} pairs; cannot run this test.")
        return False

    results = {}
    for name, pred in preds.items():
        rho_sync = centered_cosine_similarity(pred, target, mu=mu)
        shifted = []
        for k in shifts:
            perm = torch.empty(len(target), dtype=torch.long)
            for rows in rows_by_scene.values():
                n = len(rows)
                for j, r in enumerate(rows):
                    perm[r] = rows[(j + k) % n]
            shifted.append(centered_cosine_similarity(pred, target[perm], mu=mu))
        p_val = (1 + sum(r >= rho_sync for r in shifted)) / (1 + len(shifts))
        results[name] = (rho_sync, float(np.mean(shifted)), p_val)
        print(f"  {name:<16} synchronized ρ {rho_sync:.4f} | mean shifted ρ {np.mean(shifted):.4f} | "
              f"Δ {rho_sync - np.mean(shifted):+.4f} | p = {p_val:.3f} ({len(shifts)} shifts)")

    m_sync, m_shift, m_p = results["LatentPredictor"]
    c_sync = results["Copy-the-past"][0]
    passed = (m_sync - m_shift) >= T1_MIN_DELTA and m_p <= T1_MAX_PVAL and m_sync >= c_sync + T1_MIN_MARGIN
    print(f"  Needs Δ ≥ {T1_MIN_DELTA}, p ≤ {T1_MAX_PVAL}, and synchronized ρ ≥ copy-the-past + {T1_MIN_MARGIN} "
          f"→ {verdict(passed)}")
    return passed


# ---------------------------------------------------------------------------
# TEST 2: Effective rank (sanity)
# ---------------------------------------------------------------------------
def test_effective_rank(split, z_pred) -> bool:
    print_header(2, "Effective rank (sanity check, not evidence)")
    rank_pred = effective_rank(to_vector(z_pred))
    rank_copy = effective_rank(to_vector(split.z_past))
    passed = rank_pred >= T2_MIN_RANK
    print(f"  LatentPredictor rank {rank_pred:.2f} / 768 | copy-the-past rank {rank_copy:.2f} / 768")
    print(f"  Needs ≥ {T2_MIN_RANK} → {verdict(passed)} (copy-the-past {verdict(rank_copy >= T2_MIN_RANK)})")
    return passed


# ---------------------------------------------------------------------------
# TEST 3: No drift on a frozen frame (sanity)
# ---------------------------------------------------------------------------
def test_frozen_frame(ctx, split, device) -> bool | None:
    print_header(3, "No drift on a frozen frame (sanity check, not evidence)")
    try:
        from PIL import Image
        from torchvision import transforms
        from src.model import VJEPAEncoder

        encoder = VJEPAEncoder().to(device).eval()
    except (ImportError, FileNotFoundError) as exc:
        print(f"  Skipped: encoder unavailable ({exc})")
        return None

    rel_path = ctx.cache["pairs"][int(split.rows[0])]["past_paths"][-1]
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    frame = transform(Image.open(os.path.join(ctx.data_root, rel_path)).convert("RGB")).to(device)
    static_clip = frame.unsqueeze(0).repeat(ctx.cache["clip_len"], 1, 1, 1).unsqueeze(0)

    cfg = ctx.cfg
    with torch.no_grad():
        z_static = encoder(static_clip, pooling=cfg.pooling, grid=cfg.grid)
        x = z_static.unsqueeze(1).repeat_interleave(cfg.context_len, dim=1) if cfg.context_len > 1 else z_static
        z_pred = ctx.model(x, torch.zeros(1, 2, device=device))
    cos = cosine_similarity(to_vector(z_pred).cpu(), to_vector(z_static).cpu())
    passed = cos >= T3_MIN_COS
    print(f"  Frame {rel_path}")
    print(f"  Cosine(prediction, frozen input) {cos:.4f} (copy-the-past: 1.0000 by definition)")
    print(f"  Needs ≥ {T3_MIN_COS} → {verdict(passed)}")
    return passed


# ---------------------------------------------------------------------------
# TEST 4: Moving vs. stationary probe
# ---------------------------------------------------------------------------
def test_motion_probe(ctx, split, z_pred, device) -> bool:
    print_header(4, "Moving vs. stationary probe fit on training scenes (evidence)")
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler

    def labels(s):
        speed = s.ego_future.norm(dim=1) / s.future_duration.clamp_min(1e-6)
        return (speed > MOVING_SPEED_MPS).long().numpy()

    y_tr, y = labels(ctx.train), labels(split)
    if len(np.unique(y_tr)) < 2:
        print("  Training scenes contain only one class; cannot fit the probe.")
        return False
    majority = max(np.mean(y), 1 - np.mean(y))
    print(f"  Moving (> {MOVING_SPEED_MPS} m/s): train {y_tr.mean():.1%} of {len(y_tr)} | "
          f"eval {y.mean():.1%} of {len(y)} → majority-class accuracy {majority:.4f}")

    def probe_acc(train_feats, eval_feats):
        scaler = StandardScaler().fit(train_feats)
        clf = RidgeClassifier(alpha=100.0).fit(scaler.transform(train_feats), y_tr)
        return clf.score(scaler.transform(eval_feats), y)

    tr_pred = predict(ctx.model, ctx.train, device)
    acc_model = probe_acc(tr_pred.flatten(1).numpy(), z_pred.flatten(1).numpy())
    acc_copy = probe_acc(ctx.train.z_past.flatten(1).numpy(), split.z_past.flatten(1).numpy())
    bar = max(acc_copy, majority) + T4_MIN_MARGIN
    passed = acc_model >= T4_MIN_ACC and acc_model >= bar
    print(f"  Probe on predictions {acc_model:.4f} | probe on z_past {acc_copy:.4f}")
    print(f"  Needs ≥ {T4_MIN_ACC} and ≥ max(z_past, majority) + {T4_MIN_MARGIN} = {bar:.4f} → {verdict(passed)}")
    return passed


def main():
    args = add_eval_args(argparse.ArgumentParser(description="LatentDrive reality checks")).parse_args()
    set_seed(7)
    device = get_device()

    ctx = load_eval_context(args.ckpt_path, args.cache_path, args.data_root, device)
    warn_if_test(args.split, "test_reality.py")
    # Test 1 needs consecutive pairs; the others use non-overlapping pairs unless --all_pairs
    seq_split = ctx.split(args.split, non_overlapping=False)
    split = ctx.split(args.split, non_overlapping=not args.all_pairs)
    if len(split) == 0:
        sys.exit(f"No {args.split} pairs available for this configuration.")

    print(f"\n{'='*72}\n  LatentDrive — Reality Checks\n{'='*72}")
    print(f"  Predictor : {ctx.cfg}")
    print(f"  {split_summary(ctx, args.split, split)}")

    r1 = test_within_scene_shift(ctx, seq_split, predict(ctx.model, seq_split, device), device)
    z_pred = predict(ctx.model, split, device)
    r2 = test_effective_rank(split, z_pred)
    r3 = test_frozen_frame(ctx, split, device)
    r4 = test_motion_probe(ctx, split, z_pred, device)

    print(f"\n{'='*72}")
    print(f"  Evidence tests : shift {verdict(r1)} | motion probe {verdict(r4)}")
    print(f"  Sanity checks  : rank {verdict(r2)} | no drift {verdict(r3)}")
    if r1 and r4:
        print("  The predictor shows temporal dynamics beyond copy-the-past.")
    else:
        print("  No evidence yet that the predictor learned dynamics beyond copy-the-past.")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
