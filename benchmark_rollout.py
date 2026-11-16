"""
benchmark_rollout.py — Multi-Step Autoregressive Rollout Benchmark
==================================================================
Feeds the predictor its own outputs for up to 4 steps (one step = one clip,
clip_len × dt seconds) and compares against copy-the-past at every horizon.

  - Scene frames come from dataset_from_cache, so sampling matches the cache.
  - With --context_len K models, the rollout keeps a sliding window of the K
    most recent clips (observed first, then predicted).
  - Evaluates inner-val scenes by default; `--split test` must be explicit.

Metrics per horizon: centered correlation ρ and R² (both relative to the
training-set centroid) and relative L2 error.
Generates: results/rollout_horizon_curve_<split>.png
"""

import argparse
import os
import sys
import warnings

import torch

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

from src.common import get_device, set_seed
from src.dataset import dataset_from_cache
from src.evaluation import add_eval_args, ensure_results_dir, load_eval_context, warn_if_test
from src.metrics import centered_cosine_similarity, effective_rank, r2_score_latent
from src.model import VJEPAEncoder, to_vector


@torch.no_grad()
def extract_trajectories(encoder, dataset, scene_names: set, cfg, device, max_phases: int = 4):
    """Back-to-back clip latents for each scene, at up to `max_phases` frame offsets."""
    encoder.eval()
    clip_len = dataset.clip_len
    trajectories = []
    for rec in dataset.scene_frame_records:
        if rec["scene_name"] not in scene_names:
            continue
        paths = [f["path"] for f in rec["frames"]]
        for phase in range(min(max_phases, clip_len)):
            sub = paths[phase:]
            n_clips = len(sub) // clip_len
            if n_clips < cfg.context_len + 1:
                continue
            latents = [
                encoder(dataset._load_clip(sub[c * clip_len:(c + 1) * clip_len]).unsqueeze(0).to(device),
                        pooling=cfg.pooling, grid=cfg.grid).squeeze(0).cpu()
                for c in range(n_clips)
            ]
            trajectories.append(torch.stack(latents))
    return trajectories


@torch.no_grad()
def evaluate_rollouts(model, trajectories, mu_train, cfg, seconds_per_step, max_horizon, device):
    model.eval()
    K = cfg.context_len
    model_preds = {h: [] for h in range(1, max_horizon + 1)}
    copy_preds = {h: [] for h in range(1, max_horizon + 1)}
    targets = {h: [] for h in range(1, max_horizon + 1)}

    for traj in trajectories:
        T = len(traj)
        for t in range(K - 1, T - 1):
            window = [traj[t - K + 1 + j] for j in range(K)]
            z_init = traj[t]
            for step in range(1, max_horizon + 1):
                if t + step >= T:
                    break
                x = torch.stack(window).unsqueeze(0) if K > 1 else window[-1].unsqueeze(0)
                z_pred = model(x.to(device)).squeeze(0).cpu()
                model_preds[step].append(to_vector(z_pred.unsqueeze(0)))
                copy_preds[step].append(to_vector(z_init.unsqueeze(0)))
                targets[step].append(to_vector(traj[t + step].unsqueeze(0)))
                window = window[1:] + [z_pred]

    mu = mu_train.cpu()
    stats = []
    for h in range(1, max_horizon + 1):
        if not targets[h]:
            continue
        z_p, z_c, z_t = torch.cat(model_preds[h]), torch.cat(copy_preds[h]), torch.cat(targets[h])
        stats.append({
            "horizon_step": h,
            "seconds": round(h * seconds_per_step, 2),
            "N": len(z_t),
            "rho_model": centered_cosine_similarity(z_p, z_t, mu),
            "rho_copy": centered_cosine_similarity(z_c, z_t, mu),
            "r2_model": r2_score_latent(z_p, z_t, mu),
            "r2_copy": r2_score_latent(z_c, z_t, mu),
            "rel_l2_model": (torch.norm(z_p - z_t, dim=1) / (torch.norm(z_t, dim=1) + 1e-8)).mean().item(),
            "rel_l2_copy": (torch.norm(z_c - z_t, dim=1) / (torch.norm(z_t, dim=1) + 1e-8)).mean().item(),
            "rank": effective_rank(z_p) if len(z_t) > 1 else 1.0,
        })
    return stats


def plot_horizon_comparison(stats, output_path: str, split: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seconds = [s["seconds"] for s in stats]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=200)
    panels = [
        ("rho", "Centered correlation ρ vs horizon", "Centered ρ (vs train centroid)"),
        ("r2", "R² vs horizon", "R² (vs train centroid)"),
        ("rel_l2", "Relative L2 error vs horizon", "Relative L2 error (lower is better)"),
    ]
    for ax, (key, title, ylabel) in zip(axes, panels):
        ax.plot(seconds, [s[f"{key}_copy"] for s in stats], "s--", color="#7f7f7f", label="Copy-the-past")
        ax.plot(seconds, [s[f"{key}_model"] for s in stats], "o-", color="#1f77b4", label="LatentPredictor")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Horizon (seconds)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(seconds)
        ax.legend(frameon=True)
        ax.grid(True, linestyle=":", alpha=0.6)
    plt.suptitle(f"Autoregressive rollout on {split} scenes", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved rollout figure to: {output_path}")


def main():
    parser = add_eval_args(argparse.ArgumentParser(description="LatentDrive multi-step rollout benchmark"))
    parser.add_argument("--max_horizon", type=int, default=4)
    parser.add_argument("--max_phases", type=int, default=4)
    args = parser.parse_args()
    set_seed(7)
    device = get_device()

    ctx = load_eval_context(args.ckpt_path, args.cache_path, args.data_root, device)
    warn_if_test(args.split, "benchmark_rollout.py")
    cfg = ctx.cfg
    if cfg.use_ego_motion:
        sys.exit("Rollouts need future ego motion, which a vision-only rollout doesn't have; "
                 "evaluate a model trained without --use_ego_motion.")

    seconds_per_step = ctx.lookahead_s
    scenes = set(ctx.split_info[args.split])
    print(f"\n{'='*78}")
    print("  LatentDrive — Multi-Step Autoregressive Rollout Benchmark")
    print(f"{'='*78}")
    print(f"  Predictor : {cfg}")
    print(f"  dt        : {ctx.dt:.4f}s | step length {seconds_per_step:.2f}s")
    print(f"  Scenes    : {args.split} {sorted(scenes)}")

    dataset = dataset_from_cache(ctx.cache, data_root=ctx.data_root)
    encoder = VJEPAEncoder().to(device)
    trajectories = extract_trajectories(encoder, dataset, scenes, cfg, device, max_phases=args.max_phases)
    print(f"  Extracted {len(trajectories)} trajectories")

    stats = evaluate_rollouts(ctx.model, trajectories, ctx.mu_train, cfg, seconds_per_step,
                              args.max_horizon, device)

    print(f"\n{'Horizon':<8} | {'Time (s)':<8} | {'Points':<7} | {'Model ρ':<8} | {'Copy ρ':<8} | "
          f"{'Model R²':<9} | {'Copy R²':<8} | {'Model L2':<8} | {'Copy L2':<8}")
    print("-" * 92)
    for s in stats:
        print(f"{s['horizon_step']:<8} | {s['seconds']:<8.2f} | {s['N']:<7} | {s['rho_model']:<8.4f} | "
              f"{s['rho_copy']:<8.4f} | {s['r2_model']:<9.4f} | {s['r2_copy']:<8.4f} | "
              f"{s['rel_l2_model']:<8.4f} | {s['rel_l2_copy']:<8.4f}")
    print("-" * 92)
    print("  Rollout pairs are back-to-back clips, sampled differently from the cached pairs, so these")
    print("  one-step numbers are not directly comparable with eval_test.py.")

    if stats:
        plot_horizon_comparison(stats, os.path.join(ensure_results_dir(), f"rollout_horizon_curve_{args.split}.png"),
                                args.split)
    print(f"{'='*78}\n")


if __name__ == "__main__":
    main()
