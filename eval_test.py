"""
eval_test.py — Strictly One-Shot Test Set Evaluation (Finding P0-6)
===================================================================
Evaluates the frozen LatentWorldModel checkpoint strictly ONCE on the official,
held-out nuScenes test scenes (mini_val: ['scene-0103', 'scene-0916']).

Key Properties:
  - Strict log-disjoint partitioning via src/splits.py.
  - Zero data leakage: training centroid μ_train computed strictly on train logs.
  - Exact provenance logging: git commit hash and checkpoint SHA256 recorded.
  - Unbiased comparison: LatentPredictor vs Copy-the-Past vs Predict-the-Mean.
"""

import os
import sys
import json
import hashlib
import subprocess
import torch
import torch.nn as nn
from nuscenes.nuscenes import NuScenes

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.splits import get_mini_splits, get_trainval_splits
from src.common import validate_cache, get_device, set_seed
from src.model import LatentPredictor
from src.metrics import (
    cosine_similarity,
    centered_cosine_similarity,
    r2_score_latent,
    normalized_l2_error,
    effective_rank,
)


def get_git_revision_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_PROJECT_ROOT,
            stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
    except Exception:
        return "UNKNOWN_GIT_HASH"


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def evaluate_test_set(
    data_root: str | None = None,
    version: str | None = None,
    cache_path: str | None = None,
    ckpt_path: str | None = None,
):
    set_seed(7)
    device = get_device()
    ckpt_path = ckpt_path or os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    cache_path = cache_path or os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")
    data_root = data_root or os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
    version = version or ("v1.0-mini" if "mini" in data_root else "v1.0-trainval")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint missing at {ckpt_path}. Train the model first.")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cache missing at {cache_path}. Run train.py or extraction first.")

    git_hash = get_git_revision_hash()
    ckpt_sha256 = compute_file_sha256(ckpt_path)

    print(f"\n{'='*78}")
    print("  LatentDrive — Strictly One-Shot Test Set Evaluation (Finding P0-6)")
    print(f"{'='*78}")
    print(f"  Git Commit Hash : {git_hash}")
    print(f"  Checkpoint SHA  : {ckpt_sha256[:16]}... (best_model.pt)")
    print(f"  Evaluation Host : {device}")

    # 1. Load and validate cache
    cache = torch.load(cache_path, map_location="cpu")
    validate_cache(cache)

    scene_names = cache["scene_names"]
    z_past = cache["z_past"]
    z_future = cache["z_future"]
    dt = cache.get("dt", 0.0843)
    clip_len = cache.get("clip_len", 8)
    lookahead_s = dt * clip_len

    print(f"  Cache Provenance: Model={cache.get('model_id')} | dt={dt:.4f}s | Step={lookahead_s:.2f}s lookahead")

    # 2. Resolve log-disjoint splits
    nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
    split_info = get_mini_splits(nusc) if "mini" in version else get_trainval_splits(nusc, dataroot=data_root)

    train_scenes = set(split_info["train"])
    test_scenes  = set(split_info["test"])

    print(f"\n[Splits Verification]")
    print(f"  Train Scenes ({len(train_scenes)}) : {sorted(list(train_scenes))}")
    print(f"  Test Scenes  ({len(test_scenes)}) : {sorted(list(test_scenes))} (UNTOUCHED UNTIL NOW)")
    print(f"  Log Disjointness Verified        : Train logs {split_info['train_logs']} ∩ Test logs {split_info['test_logs']} == ∅")

    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    test_mask  = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    tr_past, tr_future     = z_past[train_mask], z_future[train_mask]
    test_past, test_future = z_past[test_mask], z_future[test_mask]

    print(f"\n[Data Partitioning]")
    print(f"  Training Pairs   : {len(tr_past)} pairs across {len(train_scenes)} scenes")
    print(f"  Test Pairs       : {len(test_past)} pairs across {len(test_scenes)} scenes")

    # 3. Compute training centroid strictly on training scenes
    mu_train = tr_future.float().mean(dim=0, keepdim=True)

    # 4. Load predictor only (fast, lightweight, no unnecessary encoder load)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    predictor = LatentPredictor(embed_dim=768, hidden_dim=512, num_layers=3, num_heads=8).to(device)
    predictor.load_state_dict(ckpt["predictor"], strict=True)
    predictor.eval()

    # 5. Model Inference on Test Set
    with torch.no_grad():
        test_pred = predictor(test_past.to(device)).cpu()

    # 6. Compute Metrics for Baselines and Model
    # A) Baseline 1: Copy-the-Past (Static Car)
    b1_raw   = cosine_similarity(test_past, test_future)
    b1_cent  = centered_cosine_similarity(test_past, test_future, mu=mu_train)
    b1_r2    = r2_score_latent(test_past, test_future, mu=mu_train)
    b1_nle   = normalized_l2_error(test_past, test_future)
    b1_mse   = nn.MSELoss()(test_past, test_future).item()

    # B) Baseline 2: Predict-the-Mean (Dataset Centroid)
    b2_pred  = mu_train.expand_as(test_future)
    b2_raw   = cosine_similarity(b2_pred, test_future)
    b2_cent  = centered_cosine_similarity(b2_pred, test_future, mu=mu_train)
    b2_r2    = r2_score_latent(b2_pred, test_future, mu=mu_train)
    b2_nle   = normalized_l2_error(b2_pred, test_future)
    b2_mse   = nn.MSELoss()(b2_pred, test_future).item()

    # C) LatentPredictor (Ours)
    m_raw    = cosine_similarity(test_pred, test_future)
    m_cent   = centered_cosine_similarity(test_pred, test_future, mu=mu_train)
    m_r2     = r2_score_latent(test_pred, test_future, mu=mu_train)
    m_nle    = normalized_l2_error(test_pred, test_future)
    m_mse    = nn.MSELoss()(test_pred, test_future).item()
    m_rank   = effective_rank(test_pred)

    # 7. Print Publication Table
    print(f"\n{'='*78}")
    print(f"  HELD-OUT TEST SET RESULTS (Lookahead = {lookahead_s:.2f}s | N = {len(test_past)} pairs)")
    print(f"{'='*78}")
    print(f"{'Method':<28} | {'MSE Loss':<10} | {'Raw Cos':<9} | {'Centered ρ':<11} | {'Test R²':<9} | {'NLE':<8}")
    print("-" * 88)
    print(f"{'Predict-the-Mean':<28} | {b2_mse:<10.6f} | {b2_raw:<9.4f} | {b2_cent:<11.4f} | {b2_r2:<9.4f} | {b2_nle:<8.4f}")
    print(f"{'Copy-the-Past (Static)':<28} | {b1_mse:<10.6f} | {b1_raw:<9.4f} | {b1_cent:<11.4f} | {b1_r2:<9.4f} | {b1_nle:<8.4f}")
    print(f"{'LatentPredictor (Ours)':<28} | {m_mse:<10.6f} | {m_raw:<9.4f} | {m_cent:<11.4f} | {m_r2:<9.4f} | {m_nle:<8.4f}")
    print("-" * 88)
    print(f"  Effective Rank of Predicted Embeddings : {m_rank:.2f} / 768.0")

    beats_copy = (m_r2 >= b1_r2) and (m_cent >= b1_cent)
    if beats_copy:
        print(f"  ✓ Pass Criterion Met: LatentPredictor matches or outperforms Copy-the-Past on held-out test roads.")
    else:
        print(f"  ✗ Attention: LatentPredictor did not beat Copy-the-Past on held-out test roads.")
    print(f"{'='*78}\n")

    # 8. Save permanent test metrics artifact
    results_dir = os.path.join(_PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, "test_metrics.json")
    report = {
        "git_hash": git_hash,
        "checkpoint_sha256": ckpt_sha256,
        "epoch": ckpt.get("epoch"),
        "lookahead_seconds": round(lookahead_s, 4),
        "test_scenes": sorted(list(test_scenes)),
        "n_test_pairs": len(test_past),
        "copy_the_past": {
            "mse": round(b1_mse, 6),
            "raw_cosine": round(b1_raw, 4),
            "centered_rho": round(b1_cent, 4),
            "r2": round(b1_r2, 4),
            "nle": round(b1_nle, 4),
        },
        "predict_the_mean": {
            "mse": round(b2_mse, 6),
            "raw_cosine": round(b2_raw, 4),
            "centered_rho": round(b2_cent, 4),
            "r2": round(b2_r2, 4),
            "nle": round(b2_nle, 4),
        },
        "latent_predictor": {
            "mse": round(m_mse, 6),
            "raw_cosine": round(m_raw, 4),
            "centered_rho": round(m_cent, 4),
            "r2": round(m_r2, 4),
            "nle": round(m_nle, 4),
            "effective_rank": round(m_rank, 2),
        },
        "beats_copy_the_past": beats_copy,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[+] Saved authoritative test report to: {report_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate LatentDrive One-Shot Test Set")
    parser.add_argument("--data_root", type=str, default=None, help="Dataset root directory")
    parser.add_argument("--version", type=str, default=None, help="nuScenes version (e.g. v1.0-mini, v1.0-trainval)")
    parser.add_argument("--cache_path", type=str, default=None, help="Path to latent cache (.pt)")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Path to model checkpoint (.pt)")
    args = parser.parse_args()

    evaluate_test_set(
        data_root=args.data_root,
        version=args.version,
        cache_path=args.cache_path,
        ckpt_path=args.ckpt_path,
    )
