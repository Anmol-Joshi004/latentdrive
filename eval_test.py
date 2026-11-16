"""
eval_test.py — Held-Out Test Set Evaluation
===========================================
The only script that evaluates the official held-out test scenes by default.

Key properties:
  - Log-disjoint partitioning via src/splits.py; the training centroid μ_train
    comes from training scenes only.
  - Each predictor is rebuilt from the config stored in its checkpoint.
  - Non-overlapping test pairs by default (neighbouring pairs from the sliding
    window share most of their frames); --all_pairs uses every pair.
  - One or more checkpoints (e.g. one per seed): reports each seed and the
    mean ± std across seeds.
  - 95% confidence intervals from a scene-level bootstrap, for every method
    and for the model-minus-copy-the-past difference.
  - Provenance: git commit, checkpoint SHA256s and the cache path are saved
    to results/test_metrics.json.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.common import get_device, get_git_revision_hash, set_seed
from src.evaluation import add_eval_args, ensure_results_dir, load_eval_context, predict
from src.metrics import (
    centered_cosine_similarity,
    cosine_similarity,
    effective_rank,
    normalized_l2_error,
    r2_score_latent,
    scene_bootstrap_ci,
)
from src.model import to_vector


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def point_metrics(pred: torch.Tensor, target: torch.Tensor, mu: torch.Tensor) -> dict:
    return {
        "mse": F.mse_loss(pred, target).item(),
        "raw_cosine": cosine_similarity(pred, target),
        "centered_rho": centered_cosine_similarity(pred, target, mu=mu),
        "r2_vs_train_mean": r2_score_latent(pred, target, mu=mu),
        "nle": normalized_l2_error(pred, target),
    }


def fmt_ci(ci: dict) -> str:
    return f"{ci['value']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}]"


def main():
    parser = add_eval_args(argparse.ArgumentParser(description="Evaluate LatentDrive on the held-out test set"),
                           default_split="test", multi_ckpt=True)
    parser.add_argument("--n_boot", type=int, default=1000, help="Scene-bootstrap resamples")
    args = parser.parse_args()

    set_seed(7)
    device = get_device()
    ctx = load_eval_context(args.ckpt_path, args.cache_path, args.data_root, device)
    split = ctx.split(args.split, non_overlapping=not args.all_pairs)
    if len(split) == 0:
        sys.exit(f"No {args.split} pairs available for this configuration.")

    mu = ctx.mu_train
    target = to_vector(split.z_future)
    copy_pred = to_vector(split.z_past)
    mean_pred = mu.expand_as(target)
    model_preds = [to_vector(predict(m.model, split, device)) for m in ctx.models]
    scenes = sorted(set(split.scenes))

    print(f"\n{'='*92}")
    print(f"  LatentDrive — Held-Out Evaluation on '{args.split}'")
    print(f"{'='*92}")
    print(f"  Git commit    : {get_git_revision_hash()}")
    print(f"  Checkpoints   : {[m.path for m in ctx.models]}")
    print(f"  Predictor     : {ctx.cfg}")
    print(f"  Cache         : {ctx.cache_path} (dt={ctx.dt:.4f}s, lookahead={ctx.lookahead_s:.2f}s)")
    print(f"  Pairs         : {len(split)} {'(all, overlapping)' if args.all_pairs else '(non-overlapping)'} "
          f"across {len(scenes)} scenes {scenes}")
    print(f"  Log disjoint  : train logs {ctx.split_info['train_logs']} ∩ test logs {ctx.split_info['test_logs']} = ∅")

    # Point estimates
    rows = {"Predict-the-mean": point_metrics(mean_pred, target, mu),
            "Copy-the-past": point_metrics(copy_pred, target, mu)}
    seed_rows = []
    for m, pred in zip(ctx.models, model_preds):
        r = point_metrics(pred, target, mu)
        r["effective_rank"] = effective_rank(pred)
        seed_rows.append(r)
        rows[f"LatentPredictor ({os.path.basename(os.path.dirname(m.path)) or m.path})"] = r

    header = f"{'Method':<34} | {'MSE':<9} | {'Raw cos':<8} | {'Centered ρ':<10} | {'R² (vs train mean)':<18} | {'NLE':<7}"
    print(f"\n{header}\n{'-' * len(header)}")
    for name, r in rows.items():
        print(f"{name:<34} | {r['mse']:<9.6f} | {r['raw_cosine']:<8.4f} | {r['centered_rho']:<10.4f} | "
              f"{r['r2_vs_train_mean']:<18.4f} | {r['nle']:<7.4f}")
    if len(seed_rows) > 1:
        agg = {k: (np.mean([r[k] for r in seed_rows]), np.std([r[k] for r in seed_rows])) for k in seed_rows[0]}
        print(f"{'LatentPredictor mean ± std':<34} | {agg['mse'][0]:.6f}±{agg['mse'][1]:.1e} | "
              f"centered ρ {agg['centered_rho'][0]:.4f}±{agg['centered_rho'][1]:.4f} | "
              f"R² {agg['r2_vs_train_mean'][0]:.4f}±{agg['r2_vs_train_mean'][1]:.4f}")
    print(f"  Effective rank of predictions: {np.mean([r['effective_rank'] for r in seed_rows]):.2f} / 768 "
          f"(copy-the-past: {effective_rank(copy_pred):.2f})")

    # Scene-level bootstrap confidence intervals
    def r2(pred, rws):
        return r2_score_latent(pred[rws], target[rws], mu=mu)

    def rho(pred, rws):
        return centered_cosine_similarity(pred[rws], target[rws], mu=mu)

    ci = {}
    for name, fn in (("r2_vs_train_mean", r2), ("centered_rho", rho)):
        ci[name] = {
            "copy_the_past": scene_bootstrap_ci(lambda rws: fn(copy_pred, rws), split.scenes, args.n_boot),
            "latent_predictor": scene_bootstrap_ci(
                lambda rws: float(np.mean([fn(p, rws) for p in model_preds])), split.scenes, args.n_boot),
            "model_minus_copy": scene_bootstrap_ci(
                lambda rws: float(np.mean([fn(p, rws) - fn(copy_pred, rws) for p in model_preds])),
                split.scenes, args.n_boot),
        }

    print(f"\n  95% scene-bootstrap intervals ({args.n_boot} resamples, {len(scenes)} scenes; "
          f"model = mean over {len(model_preds)} checkpoint(s))")
    for name, d in ci.items():
        print(f"    {name:<18} copy {fmt_ci(d['copy_the_past'])} | model {fmt_ci(d['latent_predictor'])} | "
              f"model − copy {fmt_ci(d['model_minus_copy'])}")
    if len(scenes) < 5:
        print(f"  [!] Only {len(scenes)} scenes: a scene bootstrap this small is unreliable and can look "
              "deceptively narrow. Use the trainval split for trustworthy intervals.")

    diff = ci["r2_vs_train_mean"]["model_minus_copy"]
    if diff["low"] > 0:
        verdict = "LatentPredictor beats copy-the-past (R² difference interval above 0)."
    elif diff["high"] < 0:
        verdict = "LatentPredictor is worse than copy-the-past (R² difference interval below 0)."
    else:
        verdict = "LatentPredictor and copy-the-past are not distinguishable (R² difference interval includes 0)."
    print(f"\n  Verdict: {verdict}\n{'='*92}\n")

    report = {
        "git_hash": get_git_revision_hash(),
        "split": args.split,
        "non_overlapping": not args.all_pairs,
        "cache_path": ctx.cache_path,
        "dt_seconds": ctx.dt,
        "lookahead_seconds": round(ctx.lookahead_s, 4),
        "predictor_config": ctx.cfg.to_dict(),
        "checkpoints": [
            {"path": m.path, "sha256": compute_file_sha256(m.path), "epoch": m.ckpt.get("epoch"),
             "seed": m.ckpt.get("seed")}
            for m in ctx.models
        ],
        "scenes": scenes,
        "n_pairs": len(split),
        "point_metrics": rows,
        "bootstrap_ci_95": ci,
        "verdict": verdict,
    }
    report_path = os.path.join(ensure_results_dir(), "test_metrics.json" if args.split == "test"
                               else f"{args.split}_metrics.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[+] Saved report to: {report_path}")


if __name__ == "__main__":
    main()
