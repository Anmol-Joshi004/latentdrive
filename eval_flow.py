"""
eval_flow.py — One-Shot Held-Out Test Evaluation of the Flow Matching Path Head
===============================================================================
Evaluates `results/checkpoints_flow/best_flow.pt` once on the held-out test scenes.

Following WA-JEPA (Appendix C), stochastic sampling is repeated over a fixed set of
seeds; every metric is computed per seed and reported as mean ± std across seeds.
Scene-level bootstrap CIs are computed on the per-sample, seed-averaged errors.

Optionally renders a BEV grid of candidate paths vs. ground truth (--plot).
"""

import os
import sys
import json
import hashlib
import argparse
import subprocess
import warnings

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")

from src.flow import load_flow_head, candidate_metrics, select_medoid
from src.common import set_seed, get_device
from src.splits import resolve_cache_splits, select_non_overlapping_indices
from src.metrics import (
    compute_ade,
    compute_fde,
    constant_velocity_trajectory,
    mean_trajectory_baseline,
    scene_bootstrap_ci,
)
from train_flow import sample_candidates, METRIC_KEYS


def get_git_revision_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
    except Exception:
        return "UNKNOWN_GIT_HASH"


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def plot_candidates(paths: torch.Tensor, gt: torch.Tensor, scenes: list[str], out_path: str, n: int = 8):
    """BEV grid (forward = up, left = left) of candidate paths, medoid, and ground truth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lateral = gt[:, -1, 1].abs()
    n_turn = n // 2
    turn_idx = torch.argsort(lateral, descending=True)[:n_turn].tolist()
    rest = [i for i in np.linspace(0, len(gt) - 1, n).astype(int).tolist() if i not in turn_idx]
    idx = (turn_idx + rest)[:n]

    cols = min(4, n)
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.6 * rows), squeeze=False)
    medoid = select_medoid(paths)
    for ax, i in zip(axes.flat, idx):
        for s in range(paths.shape[1]):
            p = paths[i, s]
            ax.plot(-p[:, 1], p[:, 0], "-o", color="tab:blue", alpha=0.45, lw=1.2, ms=2.5,
                    label="candidates" if s == 0 else None)
        ax.plot(-medoid[i, :, 1], medoid[i, :, 0], "--", color="tab:red", lw=1.8, label="medoid")
        ax.plot(-gt[i, :, 1], gt[i, :, 0], "-s", color="black", lw=2.0, ms=3.5, label="ground truth")
        ax.plot(0, 0, "^", color="tab:green", ms=9)
        ax.set_title(f"{scenes[i]} #{i}", fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(idx):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Flow-matching candidate paths (1.5 s, ego frame, m)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_flow_test(args):
    set_seed(7)
    device = torch.device(args.device) if args.device else get_device()
    if not os.path.exists(args.ckpt_path):
        raise FileNotFoundError(f"Checkpoint missing at {args.ckpt_path}. Run train_flow.py first.")

    model, ckpt = load_flow_head(args.ckpt_path, device=device)
    cfg = model.cfg
    S = args.num_candidates or cfg.num_candidates
    steps = args.num_steps or cfg.num_sampling_steps

    cache = torch.load(args.token_cache_path, map_location="cpu")
    scene_names = cache["scene_names"]
    waypoints = cache["waypoints"].float()
    dt = cache.get("dt", 0.5)
    horizon_s = cache.get("horizon_s", 1.5)
    version = args.version or cache.get("version", "v1.0-mini")

    split_info = resolve_cache_splits(args.token_cache_path, version, data_root=args.data_root)
    train_scenes, test_scenes = set(split_info["train"]), set(split_info["test"])
    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    test_mask = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)
    if args.non_overlapping:
        test_mask &= select_non_overlapping_indices(scene_names, cache.get("timestamps"), min_spacing_s=horizon_s)

    te_tokens, te_wps = cache["tokens_past"][test_mask], waypoints[test_mask]
    te_scenes = [s for s, m in zip(scene_names, test_mask.tolist()) if m]
    tr_wps = waypoints[train_mask]

    print(f"\n{'='*78}")
    print("  LatentDrive — Flow Matching Path Head: One-Shot Test Evaluation")
    print(f"{'='*78}")
    print(f"  Checkpoint : {args.ckpt_path} (epoch {ckpt.get('epoch')})")
    print(f"  Test set   : {len(te_tokens)} pairs across {len(set(te_scenes))} scenes "
          f"(non-overlapping={args.non_overlapping})")
    print(f"  Sampling   : {steps} Euler steps x {S} candidates x {len(args.seeds)} seeds")

    # Per-seed sampling
    per_seed = {k: [] for k in METRIC_KEYS}
    per_sample_sum = {k: torch.zeros(len(te_tokens)) for k in ("ade_medoid", "fde_medoid", "min_ade", "min_fde")}
    first_paths = None
    for seed in args.seeds:
        paths = sample_candidates(model, te_tokens, S, steps, seed, args.batch_size, device)
        if first_paths is None:
            first_paths = paths
        m = candidate_metrics(paths, te_wps)
        for k in METRIC_KEYS:
            per_seed[k].append(m[k].mean().item())
        for k in per_sample_sum:
            per_sample_sum[k] += m[k]
    per_sample_mean = {k: v / len(args.seeds) for k, v in per_sample_sum.items()}
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in per_seed.items()}

    # Baselines
    zero = torch.zeros_like(te_wps)
    mean_wps = mean_trajectory_baseline(tr_wps, len(te_wps))
    cv_wps = constant_velocity_trajectory(cache["ego_speed"][test_mask], cache["ego_yaw_rate"][test_mask],
                                          dt=dt, num_steps=te_wps.shape[1])
    baselines = {
        "static_car": {"ade": compute_ade(zero, te_wps), "fde": compute_fde(zero, te_wps)},
        "mean_trajectory": {"ade": compute_ade(mean_wps, te_wps), "fde": compute_fde(mean_wps, te_wps)},
        "constant_velocity_leaky": {"ade": compute_ade(cv_wps, te_wps), "fde": compute_fde(cv_wps, te_wps)},
    }

    cis = {
        k: scene_bootstrap_ci(lambda idx, v=v: v[idx].mean().item(), te_scenes, n_boot=args.n_boot)
        for k, v in per_sample_mean.items()
    }

    print(f"\n--- TRAJECTORY (K={te_wps.shape[1]} waypoints, {horizon_s}s horizon) ---")
    print(f"{'Method':<36} | {'ADE (m)':<16} | {'FDE (m)':<16}")
    print("-" * 74)
    print(f"{'Static car':<36} | {baselines['static_car']['ade']:<16.3f} | {baselines['static_car']['fde']:<16.3f}")
    print(f"{'Mean trajectory':<36} | {baselines['mean_trajectory']['ade']:<16.3f} | {baselines['mean_trajectory']['fde']:<16.3f}")
    print(f"{'Const. velocity (future-derived v,ω)':<36} | {baselines['constant_velocity_leaky']['ade']:<16.3f} | "
          f"{baselines['constant_velocity_leaky']['fde']:<16.3f}")
    fmt = lambda k: f"{summary[k]['mean']:.3f} ± {summary[k]['std']:.3f}"
    print(f"{'Flow top-1 (medoid of ' + str(S) + ')':<36} | {fmt('ade_medoid'):<16} | {fmt('fde_medoid'):<16}")
    print(f"{'Flow single sample':<36} | {fmt('ade_sample'):<16} | {fmt('fde_sample'):<16}")
    print(f"{'Flow best-of-' + str(S) + ' (oracle)':<36} | {fmt('min_ade'):<16} | {fmt('min_fde'):<16}")
    print("-" * 74)
    print(f"  Endpoint diversity (mean pairwise, m): {fmt('endpoint_diversity')}")
    print(f"\n--- 95% SCENE-BOOTSTRAP CIs (seed-averaged, B={args.n_boot}) ---")
    for k, ci in cis.items():
        print(f"  {k:<11}: {ci['value']:.3f} m  [{ci['low']:.3f}, {ci['high']:.3f}]")

    if args.plot:
        plot_candidates(first_paths, te_wps, te_scenes, args.plot, n=args.plot_n)
        print(f"\n[+] Saved candidate-path plot to: {args.plot}")

    report = {
        "model_type": "flow_path",
        "git_hash": get_git_revision_hash(),
        "checkpoint_sha256": compute_file_sha256(args.ckpt_path),
        "epoch": ckpt.get("epoch"),
        "horizon_seconds": horizon_s,
        "conditioning": ckpt.get("conditioning", "tokens_past"),
        "test_scenes": sorted(test_scenes),
        "n_test_pairs": len(te_tokens),
        "non_overlapping": args.non_overlapping,
        "num_candidates": S,
        "num_sampling_steps": steps,
        "seeds": list(args.seeds),
        "flow_metrics_meters": summary,
        "baselines_meters": baselines,
        "confidence_intervals_95": {**cis, "n_boot": args.n_boot},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report_path)), exist_ok=True)
    with open(args.report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[+] Saved test report to: {args.report_path}\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="One-shot test evaluation of the flow matching path head")
    p.add_argument("--token_cache_path", type=str, default=os.path.join(_PROJECT_ROOT, "data", "tokens_144_cache_mini.pt"))
    p.add_argument("--ckpt_path", type=str, default=os.path.join(_PROJECT_ROOT, "results", "checkpoints_flow", "best_flow.pt"))
    p.add_argument("--data_root", type=str, default=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"))
    p.add_argument("--version", type=str, default=None, help="nuScenes version (default: read from cache)")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--num_candidates", type=int, default=None)
    p.add_argument("--num_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--non_overlapping", action="store_true")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--plot", type=str, default=None, help="Path to save a BEV candidate-path figure (.png)")
    p.add_argument("--plot_n", type=int, default=8)
    p.add_argument("--report_path", type=str, default=os.path.join(_PROJECT_ROOT, "results", "test_metrics_flow_path.json"))
    evaluate_flow_test(p.parse_args())
