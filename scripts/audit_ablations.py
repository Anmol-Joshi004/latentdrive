"""
scripts/audit_ablations.py — Comprehensive Audit Ablation Suite
==============================================================
Implements the full battery of external audit ablations specified in Section 10
of the External Audit Report:

1. Paired Bootstrap Significance Testing:
   - Δ = ADE(Model) - ADE(Constant Velocity) per sample
   - Exact 95% bootstrap confidence interval on Δ
   - Two-sided empirical p-value testing the null hypothesis H0: Δ = 0

2. No-Vision (Blind) Baseline:
   - Sets visual past tokens to zero (te_zero_past = torch.zeros_like(te_past))
   - Evaluates ADE to quantify the true marginal gain of visual latents beyond kinematics

3. Anchors-Only Best-of-6 Baseline:
   - Computes oracle minADE over 6 physical kinematic anchors alone with zero neural network
   - Direct mathematical check on whether multimodal head beats pure anchor geometry

4. Counterfactual Action Ablations (Multi-Seed):
   - Multi-seed action shuffle (seeds: [42, 100, 2026, 7, 999])
   - Evaluates:
     (a) Predictor-only shuffle (CV prior unshuffled) -> tests residual sensitivity
     (b) Full-system shuffle (both predictor actions and CV prior shuffled) -> tests true system dependence
     (c) Zero action conditioning ([v=0, yaw=0]) -> tests response to missing kinematics

5. Future Dynamics Grounding (Velocity Probe):
   - Linear probe evaluated against true future velocities at t+1.5s (fut_speed, fut_yaw_rate)
   - Compared against the velocity persistence baseline (corr(v_past, v_future))

6. Non-Overlapping Slot Token Metrics:
   - Evaluates token MSE, cosine similarity, and R^2 strictly on tokens 108-143 (unobserved clip)
   - Separates newly synthesized future tokens from overlapping past clip frames

7. Cryptographic Provenance:
   - Logs git revision hash, checkpoint SHA-256, and cache SHA-256
"""

import os
import sys
import json
import time
import hashlib
import argparse
import numpy as np
import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.common import set_seed, get_device
from src.model import load_token_world_model
from src.metrics import (
    compute_ade,
    compute_fde,
    constant_velocity_trajectory,
    compute_kinematic_anchors,
    mean_trajectory_baseline,
    token_r2_score,
    token_mse_error,
)
from sklearn.linear_model import Ridge


def get_git_revision_hash() -> str:
    env_hash = os.environ.get("GIT_HASH")
    if env_hash:
        return env_hash.strip()
    commit_file = os.path.join(_PROJECT_ROOT, ".git_commit")
    if os.path.exists(commit_file):
        with open(commit_file) as f:
            return f.read().strip()
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
        ).decode("ascii").strip()
    except Exception:
        return "unknown"


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_ci(a: torch.Tensor, b: torch.Tensor, groups: list[str], n_boot: int = 1000, seed: int = 42):
    """
    Cluster bootstrap on scene groups for paired difference delta = a - b.
    Returns:
        delta_mean: sample mean difference
        low, high: 95% confidence bounds
        p_value: empirical two-sided p-value for H0: delta = 0
    """
    rng = np.random.default_rng(seed)
    scenes = sorted(list(set(groups)))
    rows_by_scene = {s: [] for s in scenes}
    for i, g in enumerate(groups):
        rows_by_scene[g].append(i)

    diff = (a - b).numpy()
    delta_mean = float(diff.mean())

    boot_deltas = []
    for _ in range(n_boot):
        sample_scenes = rng.choice(scenes, size=len(scenes), replace=True)
        sample_idx = []
        for s in sample_scenes:
            sample_idx.extend(rows_by_scene[s])
        boot_deltas.append(float(diff[sample_idx].mean()))

    boot_deltas = np.array(boot_deltas)
    low, high = np.percentile(boot_deltas, [2.5, 97.5])

    # Two-sided empirical p-value for H0: delta = 0
    p_gt = np.mean(boot_deltas <= 0.0)
    p_lt = np.mean(boot_deltas >= 0.0)
    p_value = float(2.0 * min(p_gt, p_lt))
    p_value = min(p_value, 1.0)

    return {
        "delta_mean": float(delta_mean),
        "ci_95": [float(low), float(high)],
        "p_value": float(p_value),
        "statistically_significant": bool(low > 0 or high < 0),
    }


def run_audit_suite(
    ckpt_path: str,
    cache_path: str,
    device_str: str | None = None,
    n_boot: int = 1000,
    output_path: str | None = None,
):
    device = torch.device(device_str) if device_str else get_device()
    git_hash = get_git_revision_hash()
    ckpt_sha256 = compute_file_sha256(ckpt_path)
    cache_sha256 = compute_file_sha256(cache_path)

    print("\n" + "=" * 80)
    print("  LATENTDRIVE — COMPREHENSIVE AUDIT ABLATION SUITE (Section 10 Suite)")
    print("=" * 80)
    print(f"  Git Commit Hash : {git_hash}")
    print(f"  Checkpoint Path : {ckpt_path}")
    print(f"  Checkpoint SHA  : {ckpt_sha256}")
    print(f"  Cache Path      : {cache_path}")
    print(f"  Cache SHA       : {cache_sha256}")
    print(f"  Evaluation Host : {device}")

    # 1. Load Cache
    cache = torch.load(cache_path, map_location="cpu")
    tokens_past   = cache["tokens_past"].float()
    tokens_future = cache["tokens_future"].float()
    waypoints     = cache["waypoints"]
    scene_names   = cache["scene_names"]
    dt            = float(cache.get("dt", 0.5))

    # Strict log-disjoint test partition
    n_unique_scenes = len(set(scene_names))
    splits_cached = os.path.join(os.path.dirname(cache_path), f"splits_trainval_{n_unique_scenes}.json")
    if not os.path.exists(splits_cached):
        splits_255 = os.path.join(os.path.dirname(cache_path), "splits_trainval_255.json")
        if n_unique_scenes == 255 and os.path.exists(splits_255):
            splits_cached = splits_255

    if os.path.exists(splits_cached):
        with open(splits_cached) as f:
            split_info = json.load(f)
        train_scenes = set(split_info["train"])
        test_scenes  = set(split_info["test"])
    else:
        # Canonical mini log-disjoint partition (Finding P0-1: test = mini_val, train = mini_train)
        from nuscenes.utils import splits as nusc_splits
        test_scenes = set(nusc_splits.mini_val)
        train_scenes = set(s for s in scene_names if s not in test_scenes)

    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    test_mask  = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    te_past = tokens_past[test_mask]
    te_future = tokens_future[test_mask]
    te_wps = waypoints[test_mask]
    te_groups = [scene_names[i] for i, m in enumerate(test_mask) if m]

    # Speeds and yaw rates
    if "past_speed" in cache and "past_yaw_rate" in cache:
        te_speeds = cache["past_speed"][test_mask].float()
        te_yaw_rates = cache["past_yaw_rate"][test_mask].float()
    else:
        te_speeds = cache["ego_speed"][test_mask].float()
        te_yaw_rates = cache["ego_yaw_rate"][test_mask].float()

    if "fut_speed" in cache and "fut_yaw_rate" in cache:
        te_fut_speeds = cache["fut_speed"][test_mask].float()
        te_fut_yaw_rates = cache["fut_yaw_rate"][test_mask].float()
    else:
        te_fut_speeds = te_speeds.clone()
        te_fut_yaw_rates = te_yaw_rates.clone()

    dt_test = float(cache["dt_past"][test_mask].mean()) if "dt_past" in cache else dt

    print(f"\n[Dataset Partition]")
    print(f"  Test Samples  : {len(te_past)} pairs across scenes: {sorted(list(set(te_groups)))}")

    # 2. Load Checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_v2, pred_cfg, dec_cfg, _ = load_token_world_model(ckpt_path, device=device, load_encoder=False)
    model_v2.eval()

    action_stats = ckpt.get("action_stats", getattr(pred_cfg, "action_stats", None))
    if getattr(pred_cfg, "standardize_actions", True) and action_stats is not None:
        te_spd_in = (te_speeds - action_stats["spd_mean"]) / action_stats["spd_std"]
        te_yaw_in = (te_yaw_rates - action_stats["yaw_mean"]) / action_stats["yaw_std"]
    else:
        te_spd_in, te_yaw_in = te_speeds, te_yaw_rates

    test_actions = torch.stack([te_spd_in, te_yaw_in], dim=-1).to(device)

    # Batched inference helper
    def batched_forward(past_t, acts, spd_phys, yaw_phys, bsz=64):
        p_tok, p_wps_all, p_vel, m_log = [], [], [], []
        with torch.no_grad():
            for i in range(0, len(past_t), bsz):
                bp = past_t[i:i+bsz].to(device)
                ba = acts[i:i+bsz].to(device) if acts is not None else None
                b_cv = constant_velocity_trajectory(
                    spd_phys[i:i+bsz].to(device),
                    yaw_phys[i:i+bsz].to(device),
                    dt=dt_test,
                    num_steps=3,
                )
                res = model_v2.forward_from_tokens(bp, actions=ba, return_all_modes=True, cv_prior=b_cv)
                p_tok.append(res[0].cpu())
                p_wps_all.append(res[1].cpu())
                p_vel.append(res[2].cpu())
                m_log.append(res[3].cpu())
        all_tok = torch.cat(p_tok, dim=0)
        all_w_all = torch.cat(p_wps_all, dim=0)
        all_v = torch.cat(p_vel, dim=0)
        all_l = torch.cat(m_log, dim=0)
        best_m = torch.argmax(all_l, dim=-1)
        b_idx = torch.arange(len(past_t))
        best_w = all_w_all[b_idx, best_m]
        return all_tok, best_w, all_w_all, all_v, all_l

    # =========================================================================
    # ABLATION 1: Model vs Baselines (Paired Bootstrap Hypothesis Testing)
    # =========================================================================
    print("\n--- [Ablation 1] Primary Performance & Paired Significance vs CV ---")
    pred_tokens, pred_wps, pred_wps_all, pred_vel, mode_logits = batched_forward(
        te_past, test_actions, te_speeds, te_yaw_rates
    )
    b_idx = torch.arange(len(te_past))
    l1_dists = torch.norm(pred_wps_all - te_wps.unsqueeze(1), dim=-1).mean(dim=-1)
    oracle_mode = torch.argmin(l1_dists, dim=1)
    oracle_wps = pred_wps_all[b_idx, oracle_mode]

    cv_wps = constant_velocity_trajectory(te_speeds, te_yaw_rates, dt=dt_test, num_steps=3)
    mu_wps_train = waypoints[train_mask].mean(dim=0, keepdim=True)
    mean_wps = mean_trajectory_baseline(mu_wps_train, len(te_wps))

    err_model_top1 = torch.norm(pred_wps - te_wps, dim=-1).mean(dim=-1)
    err_model_oracle = torch.norm(oracle_wps - te_wps, dim=-1).mean(dim=-1)
    err_cv = torch.norm(cv_wps - te_wps, dim=-1).mean(dim=-1)
    err_mean = torch.norm(mean_wps - te_wps, dim=-1).mean(dim=-1)

    top1_ade = float(err_model_top1.mean())
    oracle_ade = float(err_model_oracle.mean())
    cv_ade = float(err_cv.mean())
    mean_ade = float(err_mean.mean())

    paired_vs_cv = paired_bootstrap_ci(err_model_top1, err_cv, te_groups, n_boot=n_boot, seed=42)

    print(f"  Model Top-1 ADE   : {top1_ade:.3f} m")
    print(f"  Model Best-of-6   : {oracle_ade:.3f} m")
    print(f"  Constant Velocity : {cv_ade:.3f} m")
    print(f"  Mean Trajectory   : {mean_ade:.3f} m")
    print(f"  Paired Δ vs CV    : {paired_vs_cv['delta_mean']:+.4f} m (95% CI: [{paired_vs_cv['ci_95'][0]:+.4f}, {paired_vs_cv['ci_95'][1]:+.4f}], p={paired_vs_cv['p_value']:.4f})")
    if paired_vs_cv['ci_95'][0] <= 0 <= paired_vs_cv['ci_95'][1]:
        print("  -> Scientific Finding: Model and Constant Velocity are STATISTICALLY TIED within 95% confidence bounds.")
    elif paired_vs_cv['delta_mean'] < 0:
        print("  -> Scientific Finding: Model statistically outperforms Constant Velocity.")
    else:
        print("  -> Scientific Finding: Model has higher error than Constant Velocity.")

    # =========================================================================
    # ABLATION 2: No-Vision (Blind) Baseline
    # =========================================================================
    print("\n--- [Ablation 2] No-Vision (Zero Visual Latents) Baseline ---")
    te_zero_past = torch.zeros_like(te_past)
    _, blind_wps, blind_wps_all, _, _ = batched_forward(
        te_zero_past, test_actions, te_speeds, te_yaw_rates
    )
    blind_err = torch.norm(blind_wps - te_wps, dim=-1).mean(dim=-1)
    blind_ade = float(blind_err.mean())
    paired_blind_vs_vision = paired_bootstrap_ci(err_model_top1, blind_err, te_groups, n_boot=n_boot, seed=42)

    print(f"  No-Vision (Blind) ADE: {blind_ade:.3f} m")
    print(f"  Full Vision ADE      : {top1_ade:.3f} m")
    print(f"  Visual Contribution  : {blind_ade - top1_ade:+.4f} m (p={paired_blind_vs_vision['p_value']:.4f})")

    # =========================================================================
    # ABLATION 3: Anchors-Only Best-of-6 (Zero Neural Network)
    # =========================================================================
    print("\n--- [Ablation 3] Kinematic Anchors-Only Best-of-6 Baseline ---")
    kin_anchors = compute_kinematic_anchors(te_speeds, te_yaw_rates, dt=dt_test, num_steps=3)
    anchor_dists = torch.norm(kin_anchors - te_wps.unsqueeze(1), dim=-1).mean(dim=-1)
    min_anchor_err = torch.min(anchor_dists, dim=1).values
    anchor_oracle_ade = float(min_anchor_err.mean())

    print(f"  Pure Anchors Best-of-6 ADE : {anchor_oracle_ade:.3f} m (Zero Neural Net)")
    print(f"  Model Best-of-6 ADE        : {oracle_ade:.3f} m")
    print(f"  Neural Multimodal Gain     : {anchor_oracle_ade - oracle_ade:+.4f} m")

    # =========================================================================
    # ABLATION 4: Multi-Seed Action Shuffling & Zero Actions
    # =========================================================================
    print("\n--- [Ablation 4] Multi-Seed Counterfactual Action Interventions ---")
    shuffle_seeds = [42, 100, 2026, 7, 999]
    pred_only_ades = []
    full_shuffle_ades = []

    for s in shuffle_seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(len(te_speeds))
        shuf_spd = te_speeds[perm]
        shuf_yaw = te_yaw_rates[perm]

        if action_stats is not None and getattr(pred_cfg, "standardize_actions", True):
            shuf_spd_in = (shuf_spd - action_stats["spd_mean"]) / action_stats["spd_std"]
            shuf_yaw_in = (shuf_yaw - action_stats["yaw_mean"]) / action_stats["yaw_std"]
        else:
            shuf_spd_in, shuf_yaw_in = shuf_spd, shuf_yaw

        shuf_actions = torch.stack([shuf_spd_in, shuf_yaw_in], dim=-1).to(device)

        # (a) Predictor-only shuffle (CV prior unshuffled)
        _, p_shuf_wps, _, _, _ = batched_forward(te_past, shuf_actions, te_speeds, te_yaw_rates)
        pred_only_ades.append(float(compute_ade(p_shuf_wps, te_wps)))

        # (b) Full-system shuffle (CV prior also shuffled)
        _, f_shuf_wps, _, _, _ = batched_forward(te_past, shuf_actions, shuf_spd, shuf_yaw)
        full_shuffle_ades.append(float(compute_ade(f_shuf_wps, te_wps)))

    # (c) Zero actions conditioning
    zero_acts = torch.zeros_like(test_actions)
    _, zero_act_wps, _, _, _ = batched_forward(te_past, zero_acts, te_speeds, te_yaw_rates)
    zero_act_ade = float(compute_ade(zero_act_wps, te_wps))

    pred_only_mean = float(np.mean(pred_only_ades))
    pred_only_std = float(np.std(pred_only_ades))
    full_shuf_mean = float(np.mean(full_shuffle_ades))
    full_shuf_std = float(np.std(full_shuffle_ades))

    print(f"  Unshuffled Model ADE      : {top1_ade:.3f} m")
    print(f"  Predictor-Only Shuffle    : {pred_only_mean:.3f} ± {pred_only_std:.3f} m (Δ={pred_only_mean - top1_ade:+.3f} m)")
    print(f"  Full-System Shuffle       : {full_shuf_mean:.3f} ± {full_shuf_std:.3f} m (Δ={full_shuf_mean - top1_ade:+.3f} m)")
    print(f"  Zero Action Conditioning  : {zero_act_ade:.3f} m (Δ={zero_act_ade - top1_ade:+.3f} m)")

    # =========================================================================
    # ABLATION 5: Future Velocity Probe vs Persistence Baseline
    # =========================================================================
    print("\n--- [Ablation 5] Future Velocity Probe Evaluation (t+1.5s) ---")
    # Linear probe evaluation against TRUE future speed and yaw rate
    X_tr = tokens_future[train_mask].mean(dim=1).numpy()
    X_te = pred_tokens.mean(dim=1).numpy()

    if "fut_speed" in cache and "fut_yaw_rate" in cache:
        y_spd_tr = cache["fut_speed"][train_mask].numpy()
        y_yaw_tr = cache["fut_yaw_rate"][train_mask].numpy()
        y_spd_te = te_fut_speeds.numpy()
        y_yaw_te = te_fut_yaw_rates.numpy()
    else:
        y_spd_tr = cache["ego_speed"][train_mask].numpy()
        y_yaw_tr = cache["ego_yaw_rate"][train_mask].numpy()
        y_spd_te = te_speeds.numpy()
        y_yaw_te = te_yaw_rates.numpy()

    probe_spd = Ridge(alpha=1.0).fit(X_tr, y_spd_tr)
    probe_yaw = Ridge(alpha=1.0).fit(X_tr, y_yaw_tr)
    pred_fut_spd = probe_spd.predict(X_te)
    pred_fut_yaw = probe_yaw.predict(X_te)

    corr_spd = float(np.corrcoef(pred_fut_spd, y_spd_te)[0, 1])
    corr_yaw = float(np.corrcoef(pred_fut_yaw, y_yaw_te)[0, 1])

    # Velocity persistence baseline
    persist_corr_spd = float(np.corrcoef(te_speeds.numpy(), y_spd_te)[0, 1])
    persist_corr_yaw = float(np.corrcoef(te_yaw_rates.numpy(), y_yaw_te)[0, 1])

    print(f"  Future Speed Probe Correlation    : {corr_spd:.4f} (vs Persistence: {persist_corr_spd:.4f})")
    print(f"  Future Yaw Rate Probe Correlation : {corr_yaw:.4f} (vs Persistence: {persist_corr_yaw:.4f})")

    # =========================================================================
    # ABLATION 6: Non-Overlapping Slot Token Metrics
    # =========================================================================
    print("\n--- [Ablation 6] Token Metrics: Full 144 vs Non-Overlapping Slot (108-143) ---")
    mu_train = tokens_future[train_mask].float().mean(dim=0, keepdim=True)
    all_tok_r2 = float(token_r2_score(pred_tokens, te_future, mu=mu_train))
    all_tok_mse = float(token_mse_error(pred_tokens, te_future))
    all_tok_cos = float(F.cosine_similarity(pred_tokens, te_future, dim=-1).mean())

    # Slot 108-143 corresponds to the final temporal tubelet
    slot_pred = pred_tokens[:, 108:]
    slot_gt = te_future[:, 108:]
    mu_slot = mu_train[:, 108:]

    slot_tok_r2 = float(token_r2_score(slot_pred, slot_gt, mu=mu_slot))
    slot_tok_mse = float(token_mse_error(slot_pred, slot_gt))
    slot_tok_cos = float(F.cosine_similarity(slot_pred, slot_gt, dim=-1).mean())

    # Copy-the-past baseline on non-overlapping slot
    copy_slot_r2 = float(token_r2_score(te_past[:, 108:], slot_gt, mu=mu_slot))
    copy_slot_mse = float(token_mse_error(te_past[:, 108:], slot_gt))

    print(f"  Full 144 Tokens    : Cos={all_tok_cos:.4f}, MSE={all_tok_mse:.6f}, R2={all_tok_r2:+.4f}")
    print(f"  Non-Overlapping Slot: Cos={slot_tok_cos:.4f}, MSE={slot_tok_mse:.6f}, R2={slot_tok_r2:+.4f} (vs Copy: R2={copy_slot_r2:+.4f})")

    # =========================================================================
    # Packaging Results
    # =========================================================================
    results = {
        "provenance": {
            "git_commit": git_hash,
            "checkpoint_path": ckpt_path,
            "checkpoint_sha256": ckpt_sha256,
            "cache_path": cache_path,
            "cache_sha256": cache_sha256,
            "n_test_samples": len(te_past),
            "test_scenes": sorted(list(set(te_groups))),
        },
        "primary_trajectory": {
            "model_top1_ade": top1_ade,
            "model_oracle_ade": oracle_ade,
            "constant_velocity_ade": cv_ade,
            "mean_trajectory_ade": mean_ade,
            "paired_bootstrap_vs_cv": paired_vs_cv,
        },
        "ablation_no_vision": {
            "blind_ade": blind_ade,
            "vision_ade": top1_ade,
            "visual_marginal_gain_m": blind_ade - top1_ade,
            "paired_test": paired_blind_vs_vision,
        },
        "ablation_anchors_only": {
            "pure_anchors_oracle_ade": anchor_oracle_ade,
            "model_oracle_ade": oracle_ade,
            "neural_gain_over_anchors_m": anchor_oracle_ade - oracle_ade,
        },
        "ablation_action_shuffle": {
            "unshuffled_ade": top1_ade,
            "predictor_only_shuffle_mean": pred_only_mean,
            "predictor_only_shuffle_std": pred_only_std,
            "full_system_shuffle_mean": full_shuf_mean,
            "full_system_shuffle_std": full_shuf_std,
            "zero_action_ade": zero_act_ade,
        },
        "ablation_velocity_probe": {
            "future_speed_probe_corr": corr_spd,
            "future_yaw_probe_corr": corr_yaw,
            "speed_persistence_corr": persist_corr_spd,
            "yaw_persistence_corr": persist_corr_yaw,
        },
        "ablation_token_metrics": {
            "all_tokens": {
                "cosine": all_tok_cos,
                "mse": all_tok_mse,
                "r2": all_tok_r2,
            },
            "non_overlapping_slot": {
                "cosine": slot_tok_cos,
                "mse": slot_tok_mse,
                "r2": slot_tok_r2,
                "copy_past_r2": copy_slot_r2,
                "copy_past_mse": copy_slot_mse,
            },
        },
    }

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[Artifact Output] Full results saved to: {output_path}")

    print("\n" + "=" * 80)
    print("  AUDIT ABLATION SUITE COMPLETE — SCIENTIFIC SUMMARY")
    print("=" * 80)
    print(f"  1. Constant Velocity: {cv_ade:.3f} m  |  Model Top-1: {top1_ade:.3f} m (Δ={top1_ade - cv_ade:+.4f} m, p={paired_vs_cv['p_value']:.4f})")
    print(f"  2. Visual Latent Contribution: {blind_ade - top1_ade:+.4f} m improvement over blind conditioning")
    print(f"  3. Multimodal Head Gain: {anchor_oracle_ade - oracle_ade:+.4f} m improvement over pure anchor geometry")
    print(f"  4. Full Counterfactual Degradation: {full_shuf_mean - top1_ade:+.4f} m under full action shuffle")
    print(f"  5. Velocity Probing: Speed corr={corr_spd:.4f} (vs persist {persist_corr_spd:.4f}), Yaw corr={corr_yaw:.4f} (vs persist {persist_corr_yaw:.4f})")
    print(f"  6. Non-Overlapping Token R2: {slot_tok_r2:+.4f} (vs Copy-the-Past {copy_slot_r2:+.4f})")
    print("=" * 80 + "\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Full External Audit Ablation Battery")
    parser.add_argument("--checkpoint", "--ckpt", dest="checkpoint", type=str, required=True, help="Path to LatentWorldModel checkpoint")
    parser.add_argument("--cache_path", "--cache", dest="cache_path", type=str, required=True, help="Path to token cache file (.pt)")
    parser.add_argument("--device", type=str, default=None, help="Device to run inference on (cuda or cpu)")
    parser.add_argument("--n_boot", type=int, default=1000, help="Number of bootstrap resamples (default: 1000)")
    parser.add_argument("--output", type=str, default="results/audit_ablations.json", help="Path to save output JSON")
    args = parser.parse_args()

    run_audit_suite(
        ckpt_path=args.checkpoint,
        cache_path=args.cache_path,
        device_str=args.device,
        n_boot=args.n_boot,
        output_path=args.output,
    )
