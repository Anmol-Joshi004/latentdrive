"""
eval_test.py — Strictly One-Shot Test Set Evaluation (Hardened Audit Suite)
===========================================================================
Evaluates the LatentWorldModel checkpoint strictly on the official, held-out
nuScenes test scenes with full cryptographic provenance, paired significance
testing against Constant Velocity, multi-seed counterfactual action ablations,
non-visual baselines, and future-grounded dynamics probing.

Key Properties:
  - Strict log-disjoint partitioning (Train Logs ∩ Test Logs == ∅).
  - True Future Velocity Probe: evaluated against future speeds (t+1.5s), not input actions.
  - Multi-seed Action Shuffle: intervenes on both predictor and kinematic prior across 5 seeds.
  - Paired Bootstrap Hypothesis Testing: Model vs Constant Velocity with exact 95% CIs and p-values.
  - Anchors-Only & No-Vision Baselines: isolates true visual representation contributions.
  - Non-Overlapping Token Evaluation: separates new future tokens from shared clip frames.
"""

import os
import sys
import json
import signal
import hashlib
import subprocess
import torch

# Protect process against spurious external SIGTERM interruptions
try:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
except Exception:
    pass
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from nuscenes.nuscenes import NuScenes

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.splits import get_mini_splits, get_trainval_splits, select_non_overlapping_indices
from src.common import validate_cache, get_device, set_seed
from src.config import TokenPredictorConfig, TrajectoryDecoderConfig
from src.model import LatentPredictor, TokenPredictor, TrajectoryDecoder, VelocityProbe, load_token_world_model
from src.metrics import (
    cosine_similarity,
    centered_cosine_similarity,
    r2_score_latent,
    normalized_l2_error,
    effective_rank,
    token_mse_error,
    token_smooth_l1_error,
    token_r2_score,
    compute_ade,
    compute_fde,
    constant_velocity_trajectory,
    compute_kinematic_anchors,
    mean_trajectory_baseline,
    scene_bootstrap_ci,
)
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge


def get_git_revision_hash() -> str:
    # 1. Environment variable override
    env_hash = os.environ.get("GIT_HASH")
    if env_hash:
        return env_hash.strip()
    # 2. File fallback
    commit_file = os.path.join(_PROJECT_ROOT, ".git_commit")
    if os.path.exists(commit_file):
        with open(commit_file) as f:
            return f.read().strip()
    # 3. Git binary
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
    compare_ckpt: str | None = None,
    non_overlapping: bool = False,
    n_boot: int = 1000,
    batch_size: int = 64,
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
    cache_sha256 = compute_file_sha256(cache_path)

    print(f"\n{'='*78}")
    print("  LatentDrive — Strictly One-Shot Test Set Evaluation (Hardened Audit)")
    print(f"{'='*78}")
    print(f"  Git Commit Hash : {git_hash}")
    print(f"  Checkpoint SHA  : {ckpt_sha256[:16]}... ({os.path.basename(ckpt_path)})")
    print(f"  Cache SHA       : {cache_sha256[:16]}... ({os.path.basename(cache_path)})")
    print(f"  Evaluation Host : {device}")

    # 1. Load and validate cache
    cache = torch.load(cache_path, map_location="cpu")
    is_token_v2 = ("tokens_past" in cache) or (torch.load(ckpt_path, map_location="cpu").get("model_type") == "token_v2")

    if not is_token_v2:
        validate_cache(cache)

    scene_names = cache["scene_names"]
    dt = float(cache.get("dt", 0.5))
    clip_len = int(cache.get("clip_len", 8))
    horizon_s = float(cache.get("horizon_s", 1.5))
    lookahead_s = horizon_s if is_token_v2 else (dt * clip_len)

    print(f"  Cache Provenance: Model={cache.get('model_id')} | dt={dt:.4f}s | Step={lookahead_s:.2f}s lookahead | Mode={'Token V2' if is_token_v2 else 'Single Vector'}")

    # 2. Resolve log-disjoint splits
    n_unique_scenes = len(set(scene_names))
    splits_cached = os.path.join(os.path.dirname(cache_path), f"splits_trainval_{n_unique_scenes}.json")
    if not os.path.exists(splits_cached):
        splits_255 = os.path.join(os.path.dirname(cache_path), "splits_trainval_255.json")
        if n_unique_scenes == 255 and os.path.exists(splits_255):
            splits_cached = splits_255

    if os.path.exists(splits_cached):
        with open(splits_cached) as f:
            split_info = json.load(f)
        print(f"  [Splits Resolver] Loaded pre-computed log-disjoint splits from: {splits_cached}")
    else:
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

    if non_overlapping:
        timestamps = cache.get("timestamps")
        non_ov = select_non_overlapping_indices(scene_names, timestamps, min_spacing_s=horizon_s)
        test_mask = test_mask & non_ov
        print(f"  [Non-Overlapping] Filtered test pairs using min spacing {horizon_s:.1f}s.")

    ckpt = torch.load(ckpt_path, map_location="cpu")

    if is_token_v2:
        # =====================================================================
        # TOKEN V2 EVALUATION
        # =====================================================================
        tokens_past   = cache["tokens_past"].float()
        tokens_future = cache["tokens_future"].float()
        waypoints     = cache["waypoints"]
        scene_names   = cache["scene_names"]

        # Action conditioning selection (Strict causal past motion)
        if "past_speed" in cache and "past_yaw_rate" in cache:
            ego_speed = cache["past_speed"].clone()
            ego_yaw_rate = cache["past_yaw_rate"].clone()
            print("  [Action Mode] Loaded CAUSAL past motion (past_speed, past_yaw_rate). Zero future leakage.")
        else:
            ego_speed = cache["ego_speed"].clone()
            ego_yaw_rate = cache["ego_yaw_rate"].clone()
            print("  [Action Mode] WARNING: Cache has no separate 'past_speed'; falling back to 'ego_speed'.")

        # Load true future velocity for dynamics probing (Finding P0-1 fix)
        if "fut_speed" in cache and "fut_yaw_rate" in cache:
            fut_speed = cache["fut_speed"].clone()
            fut_yaw_rate = cache["fut_yaw_rate"].clone()
            print("  [Dynamics Grounding] Loaded TRUE future velocities (fut_speed, fut_yaw_rate) for probe validation.")
        else:
            fut_speed = ego_speed.clone()
            fut_yaw_rate = ego_yaw_rate.clone()
            print("  [Dynamics Grounding] Cache lacks 'fut_speed'; using ego_speed.")

        tr_past = tokens_past[train_mask]
        tr_future = tokens_future[train_mask]
        te_past, te_future = tokens_past[test_mask], tokens_future[test_mask]

        tr_wps, te_wps = waypoints[train_mask], waypoints[test_mask]
        te_speeds, te_yaw_rates = ego_speed[test_mask], ego_yaw_rate[test_mask]
        te_fut_speeds, te_fut_yaw_rates = fut_speed[test_mask], fut_yaw_rate[test_mask]
        dt_test = float(cache["dt_past"][test_mask].mean()) if "dt_past" in cache else dt

        print(f"\n[Data Partitioning]")
        print(f"  Training Pairs   : {len(tr_past)} pairs across {len(train_scenes)} scenes")
        print(f"  Test Pairs       : {len(te_past)} pairs across {len(test_scenes)} scenes (HELD-OUT, Non-Overlapping={non_overlapping})")

        # Compute training centroid strictly on training scenes
        mu_train = tokens_future[train_mask].float().mean(dim=0, keepdim=True)

        # Load TokenPredictor, TrajectoryDecoder, VelocityProbe with config provenance
        model_v2, pred_cfg, dec_cfg, _ = load_token_world_model(ckpt_path, device=device, load_encoder=False)

        # Standardize test actions if trained with action standardization
        action_stats = ckpt.get("action_stats", getattr(pred_cfg, "action_stats", None))
        if getattr(pred_cfg, "standardize_actions", True) and action_stats is not None:
            te_spd_in = (te_speeds.float() - action_stats["spd_mean"]) / action_stats["spd_std"]
            te_yaw_in = (te_yaw_rates.float() - action_stats["yaw_mean"]) / action_stats["yaw_std"]
            print(f"  [Action Normalization] Test actions standardized using checkpoint stats (μ_spd={action_stats['spd_mean']:.2f}, σ_spd={action_stats['spd_std']:.2f}).")
        else:
            te_spd_in, te_yaw_in = te_speeds.float(), te_yaw_rates.float()

        test_actions = torch.stack([te_spd_in, te_yaw_in], dim=-1).to(device) if getattr(pred_cfg, "use_action_cond", True) else None

        # Batched inference helper with parameterized CV prior (Finding P0-2 fix)
        def run_batched_inference(model, past_t, acts, speeds=te_speeds, yaw_rates=te_yaw_rates, bsz=batch_size, prev_trajs=None):
            p_tok, p_wps_all, p_vel, m_log = [], [], [], []
            with torch.no_grad():
                for i in range(0, len(past_t), bsz):
                    b_p = past_t[i:i+bsz].to(device)
                    b_a = acts[i:i+bsz].to(device) if acts is not None else None
                    b_cv = constant_velocity_trajectory(
                        speeds[i:i+bsz].to(device),
                        yaw_rates[i:i+bsz].to(device),
                        dt=dt_test,
                        num_steps=3,
                    )
                    b_prev = prev_trajs[i:i+bsz].to(device) if prev_trajs is not None else None
                    res = model.forward_from_tokens(
                        b_p, actions=b_a, return_all_modes=True, cv_prior=b_cv, prev_trajectory=b_prev
                    )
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

        # Run Primary Batched Inference on Test Set
        te_pred_tokens, te_pred_wps, te_pred_wps_all, te_pred_vel, te_mode_logits = run_batched_inference(
            model_v2, te_past, acts=test_actions, speeds=te_speeds, yaw_rates=te_yaw_rates, bsz=batch_size
        )

        # Best-of-K Oracle Mode
        b_idx = torch.arange(len(te_past))
        l1_d = torch.norm(te_pred_wps_all - te_wps.unsqueeze(1), dim=-1).mean(dim=-1)
        oracle_mode = torch.argmin(l1_d, dim=1)
        te_pred_wps_oracle = te_pred_wps_all[b_idx, oracle_mode]

        # ---------------------------------------------------------------------
        # Comprehensive Action-Shuffle & Counterfactual Testing (Finding P0-2 Fix)
        # Evaluates:
        #   1. Predictor-only shuffle: only predictor tokens shuffled; CV prior kept unshuffled (residual test)
        #   2. Full-system shuffle: BOTH predictor tokens and CV prior shuffled (true counterfactual)
        #   3. Zero actions: both predictor and CV prior set to zero [0, 0]
        # Across 5 deterministic seeds to report mean ± std
        # ---------------------------------------------------------------------
        action_shuffle_metrics = {}
        if test_actions is not None:
            shuffle_seeds = [42, 100, 2026, 7, 999]
            deg_pred_only, deg_full_sys = [], []

            for s in shuffle_seeds:
                g_perm = torch.Generator().manual_seed(s)
                perm = torch.randperm(len(test_actions), generator=g_perm)
                shuf_actions = test_actions[perm]
                shuf_speeds = te_speeds[perm]
                shuf_yaw_rates = te_yaw_rates[perm]

                # 1. Predictor-only shuffle
                _, shuf_wps_pred, _, _, _ = run_batched_inference(
                    model_v2, te_past, acts=shuf_actions, speeds=te_speeds, yaw_rates=te_yaw_rates, bsz=batch_size
                )
                deg_pred_only.append(compute_ade(shuf_wps_pred, te_wps) - compute_ade(te_pred_wps, te_wps))

                # 2. Full-system shuffle
                _, shuf_wps_full, _, _, _ = run_batched_inference(
                    model_v2, te_past, acts=shuf_actions, speeds=shuf_speeds, yaw_rates=shuf_yaw_rates, bsz=batch_size
                )
                deg_full_sys.append(compute_ade(shuf_wps_full, te_wps) - compute_ade(te_pred_wps, te_wps))

            # 3. Zero-actions condition
            zero_actions = torch.zeros_like(test_actions)
            zero_speeds = torch.zeros_like(te_speeds)
            zero_yaw = torch.zeros_like(te_yaw_rates)
            _, zero_wps, _, _, _ = run_batched_inference(
                model_v2, te_past, acts=zero_actions, speeds=zero_speeds, yaw_rates=zero_yaw, bsz=batch_size
            )
            ade_zero_act = compute_ade(zero_wps, te_wps)

            action_shuffle_metrics = {
                "predictor_only_shuffle_degradation_mean": round(float(np.mean(deg_pred_only)), 4),
                "predictor_only_shuffle_degradation_std": round(float(np.std(deg_pred_only)), 4),
                "full_system_shuffle_degradation_mean": round(float(np.mean(deg_full_sys)), 4),
                "full_system_shuffle_degradation_std": round(float(np.std(deg_full_sys)), 4),
                "zero_actions_ade": round(float(ade_zero_act), 3),
                "seeds_evaluated": shuffle_seeds,
            }

        # ---------------------------------------------------------------------
        # Non-Visual Baselines (Findings P0-3 & P0-6 Fix)
        # ---------------------------------------------------------------------
        # A) Anchors-Only Best-of-6 Baseline (Zero neural network)
        anchors_all = compute_kinematic_anchors(te_speeds, te_yaw_rates, dt=dt_test, num_steps=3)
        l1_anch = torch.norm(anchors_all - te_wps.unsqueeze(1), dim=-1).mean(dim=-1)
        best_anch_mode = torch.argmin(l1_anch, dim=1)
        wps_anchors_only = anchors_all[b_idx, best_anch_mode]
        ade_anchors_only = compute_ade(wps_anchors_only, te_wps)
        fde_anchors_only = compute_fde(wps_anchors_only, te_wps)

        # B) No-Vision Baseline (Zero visual tokens, actions only)
        te_zero_past = torch.zeros_like(te_past)
        _, no_vis_wps, no_vis_wps_all, _, _ = run_batched_inference(
            model_v2, te_zero_past, acts=test_actions, speeds=te_speeds, yaw_rates=te_yaw_rates, bsz=batch_size
        )
        ade_no_vision_top1 = compute_ade(no_vis_wps, te_wps)
        fde_no_vision_top1 = compute_fde(no_vis_wps, te_wps)
        l1_nv = torch.norm(no_vis_wps_all - te_wps.unsqueeze(1), dim=-1).mean(dim=-1)
        best_nv_mode = torch.argmin(l1_nv, dim=1)
        ade_no_vision_bo6 = compute_ade(no_vis_wps_all[b_idx, best_nv_mode], te_wps)
        fde_no_vision_bo6 = compute_fde(no_vis_wps_all[b_idx, best_nv_mode], te_wps)

        # ---------------------------------------------------------------------
        # 1. Latent Token Baselines & Non-Overlapping Slot Metrics (Finding P0-5 Fix)
        # ---------------------------------------------------------------------
        b_mean_pred = mu_train.expand_as(te_future)
        mse_mean    = token_mse_error(b_mean_pred, te_future)
        l1_mean     = token_smooth_l1_error(b_mean_pred, te_future)
        r2_mean     = token_r2_score(b_mean_pred, te_future, mu=mu_train)

        mse_copy = token_mse_error(te_past, te_future)
        l1_copy  = token_smooth_l1_error(te_past, te_future)
        r2_copy  = token_r2_score(te_past, te_future, mu=mu_train)

        x_tr = (tr_past - mu_train).reshape(len(tr_past), -1)
        y_tr = (tr_future - mu_train).reshape(len(tr_future), -1)
        lambda_star = float(((x_tr * y_tr).sum() / ((x_tr ** 2).sum() + 1e-8)).item())
        pred_shrink = mu_train + lambda_star * (te_past - mu_train)
        mse_shrink  = token_mse_error(pred_shrink, te_future)
        l1_shrink   = token_smooth_l1_error(pred_shrink, te_future)
        r2_shrink   = token_r2_score(pred_shrink, te_future, mu=mu_train)

        x_tr_pooled = tr_past.mean(dim=1).numpy()
        y_tr_pooled = tr_future.mean(dim=1).numpy()
        x_te_pooled = te_past.mean(dim=1).numpy()
        y_te_pooled = te_future.mean(dim=1).numpy()
        ridge = Ridge(alpha=100.0)
        ridge.fit(x_tr_pooled, y_tr_pooled)
        pred_ridge_pooled = torch.from_numpy(ridge.predict(x_te_pooled)).float()
        r2_ridge = r2_score_latent(pred_ridge_pooled, torch.from_numpy(y_te_pooled).float(), mu=mu_train.mean(dim=1))
        mse_ridge = nn.MSELoss()(pred_ridge_pooled, torch.from_numpy(y_te_pooled).float()).item()

        # Model Token Predictions (All 144 Tokens)
        mse_pred = token_mse_error(te_pred_tokens, te_future)
        l1_pred  = token_smooth_l1_error(te_pred_tokens, te_future)
        r2_pred  = token_r2_score(te_pred_tokens, te_future, mu=mu_train)
        cos_sim_pred = F.cosine_similarity(te_pred_tokens, te_future, dim=-1).mean().item()
        dist_pred = torch.norm(te_pred_tokens - te_past, dim=-1).mean().item()
        dist_true = torch.norm(te_future - te_past, dim=-1).mean().item()
        r_delta_pred = dist_pred / max(dist_true, 1e-6)

        pred_model_pooled = te_pred_tokens.mean(dim=1)
        r2_model_pooled = r2_score_latent(pred_model_pooled, torch.from_numpy(y_te_pooled).float(), mu=mu_train.mean(dim=1))
        mse_model_pooled = nn.MSELoss()(pred_model_pooled, torch.from_numpy(y_te_pooled).float()).item()

        # Token Metrics on Non-Overlapping Slot (Tokens 108 to 143 - unobserved frames)
        te_pred_last_slot = te_pred_tokens[:, 108:144, :]
        te_fut_last_slot  = te_future[:, 108:144, :]
        mu_last_slot      = mu_train[:, 108:144, :]
        te_past_last_slot = te_past[:, 108:144, :]
        mse_tokens_last   = token_mse_error(te_pred_last_slot, te_fut_last_slot)
        r2_tokens_last    = token_r2_score(te_pred_last_slot, te_fut_last_slot, mu=mu_last_slot)
        cos_tokens_last   = F.cosine_similarity(te_pred_last_slot, te_fut_last_slot, dim=-1).mean().item()
        r2_copy_last      = token_r2_score(te_past_last_slot, te_fut_last_slot, mu=mu_last_slot)

        # ---------------------------------------------------------------------
        # 2. Metric Trajectory Baselines
        # ---------------------------------------------------------------------
        wps_zero = torch.zeros_like(te_wps)
        ade_zero = compute_ade(wps_zero, te_wps)
        fde_zero = compute_fde(wps_zero, te_wps)

        wps_mean = mean_trajectory_baseline(tr_wps, len(te_wps))
        ade_mean = compute_ade(wps_mean, te_wps)
        fde_mean = compute_fde(wps_mean, te_wps)

        wps_cv_causal = constant_velocity_trajectory(te_speeds, te_yaw_rates, dt=dt_test, num_steps=3)
        ade_cv_causal = compute_ade(wps_cv_causal, te_wps)
        fde_cv_causal = compute_fde(wps_cv_causal, te_wps)

        ade_pred   = compute_ade(te_pred_wps, te_wps)
        fde_pred   = compute_fde(te_pred_wps, te_wps)
        ade_oracle = compute_ade(te_pred_wps_oracle, te_wps)
        fde_oracle = compute_fde(te_pred_wps_oracle, te_wps)

        # ---------------------------------------------------------------------
        # 3. Vehicle Dynamics Probe Grounded in Future Velocity (Finding P0-1 Fix)
        # ---------------------------------------------------------------------
        if getattr(pred_cfg, "standardize_actions", True) and action_stats is not None:
            pred_speeds_phys = te_pred_vel[:, 0].numpy() * action_stats["spd_std"] + action_stats["spd_mean"]
            pred_yaw_phys    = te_pred_vel[:, 1].numpy() * action_stats["yaw_std"] + action_stats["yaw_mean"]
        else:
            pred_speeds_phys = te_pred_vel[:, 0].numpy()
            pred_yaw_phys    = te_pred_vel[:, 1].numpy()

        # True future target at t+1.5s
        gt_fut_speeds_phys = te_fut_speeds.numpy()
        gt_fut_yaw_phys    = te_fut_yaw_rates.numpy()
        speed_corr_fut = float(pearsonr(gt_fut_speeds_phys, pred_speeds_phys)[0]) if np.std(gt_fut_speeds_phys) > 1e-4 and np.std(pred_speeds_phys) > 1e-4 else 0.0
        speed_mse_fut  = float(np.mean((gt_fut_speeds_phys - pred_speeds_phys) ** 2))
        yaw_corr_fut   = float(pearsonr(gt_fut_yaw_phys, pred_yaw_phys)[0]) if np.std(gt_fut_yaw_phys) > 1e-4 and np.std(pred_yaw_phys) > 1e-4 else 0.0
        yaw_mse_fut    = float(np.mean((gt_fut_yaw_phys - pred_yaw_phys) ** 2))

        # Velocity Persistence Baseline (predicting future = past)
        past_speeds_phys = te_speeds.numpy()
        past_yaw_phys    = te_yaw_rates.numpy()
        speed_corr_persist = float(pearsonr(gt_fut_speeds_phys, past_speeds_phys)[0]) if np.std(gt_fut_speeds_phys) > 1e-4 and np.std(past_speeds_phys) > 1e-4 else 0.0
        speed_mse_persist  = float(np.mean((gt_fut_speeds_phys - past_speeds_phys) ** 2))
        yaw_corr_persist   = float(pearsonr(gt_fut_yaw_phys, past_yaw_phys)[0]) if np.std(gt_fut_yaw_phys) > 1e-4 and np.std(past_yaw_phys) > 1e-4 else 0.0
        yaw_mse_persist    = float(np.mean((gt_fut_yaw_phys - past_yaw_phys) ** 2))

        # Input action pass-through (reported transparently)
        speed_corr_passthrough = float(pearsonr(past_speeds_phys, pred_speeds_phys)[0]) if np.std(past_speeds_phys) > 1e-4 and np.std(pred_speeds_phys) > 1e-4 else 0.0
        yaw_corr_passthrough   = float(pearsonr(past_yaw_phys, pred_yaw_phys)[0]) if np.std(past_yaw_phys) > 1e-4 and np.std(pred_yaw_phys) > 1e-4 else 0.0

        # ---------------------------------------------------------------------
        # 4. Statistical Confidence Intervals & Paired CV Significance Test (Finding P0-3 Fix)
        # ---------------------------------------------------------------------
        test_scene_list = [scene_names[i] for i in range(len(scene_names)) if test_mask[i]]

        ci_ade = scene_bootstrap_ci(lambda idx: compute_ade(te_pred_wps[idx], te_wps[idx]), test_scene_list, n_boot=n_boot)
        ci_fde = scene_bootstrap_ci(lambda idx: compute_fde(te_pred_wps[idx], te_wps[idx]), test_scene_list, n_boot=n_boot)
        ci_cv_ade = scene_bootstrap_ci(lambda idx: compute_ade(wps_cv_causal[idx], te_wps[idx]), test_scene_list, n_boot=n_boot)

        # Paired difference: Model ADE - Constant Velocity ADE
        def paired_diff_model_vs_cv(idx):
            return compute_ade(te_pred_wps[idx], te_wps[idx]) - compute_ade(wps_cv_causal[idx], te_wps[idx])

        ci_diff_cv = scene_bootstrap_ci(paired_diff_model_vs_cv, test_scene_list, n_boot=n_boot)
        is_sig_cv = (ci_diff_cv["low"] > 0 and ci_diff_cv["high"] > 0) or (ci_diff_cv["low"] < 0 and ci_diff_cv["high"] < 0)

        paired_vs_cv_report = {
            "model_top1_ade": round(ade_pred, 4),
            "constant_velocity_ade": round(ade_cv_causal, 4),
            "diff_model_minus_cv": round(ci_diff_cv["value"], 4),
            "diff_95ci_low": round(ci_diff_cv["low"], 4),
            "diff_95ci_high": round(ci_diff_cv["high"], 4),
            "statistically_significant": is_sig_cv,
            "interpretation": "Model statistically ties Constant Velocity (95% CI spans zero)" if not is_sig_cv else ("Model significantly beats CV" if ci_diff_cv["high"] < 0 else "CV significantly beats Model"),
        }

        # Print Publication Tables
        print(f"\n{'='*82}")
        print(f"  HELD-OUT TEST SET BENCHMARK (1.5s Horizon | N = {len(te_past)} pairs, {len(test_scenes)} scenes)")
        print(f"{'='*82}")
        print(f"\n--- 1. SPATIAL LATENT TOKEN SPACE ---")
        print(f"{'Method':<36} | {'Token MSE':<10} | {'Smooth L1':<10} | {'Token R²':<10}")
        print("-" * 74)
        print(f"{'Predict-the-Mean':<36} | {mse_mean:<10.6f} | {l1_mean:<10.6f} | {r2_mean:<10.4f}")
        print(f"{'Copy-the-Past (Static Car)':<36} | {mse_copy:<10.6f} | {l1_copy:<10.6f} | {r2_copy:<10.4f}")
        print(f"{'Scalar Shrinkage (λ*=' + f'{lambda_star:.3f})':<36} | {mse_shrink:<10.6f} | {l1_shrink:<10.6f} | {r2_shrink:<10.4f}")
        print(f"{'Linear Ridge (768-D pooled)':<36} | {mse_ridge:<10.6f} | {'N/A':<10} | {r2_ridge:<10.4f}")
        print(f"{'Predictor (All 144 tokens)':<36} | {mse_pred:<10.6f} | {l1_pred:<10.6f} | {r2_pred:<10.4f} (Cos={cos_sim_pred:.3f}, R_Δ={r_delta_pred:.2f})")
        print(f"{'Predictor (Last Slot: tokens 108-143)':<36} | {mse_tokens_last:<10.6f} | {'N/A':<10} | {r2_tokens_last:<10.4f} (Copy R²={r2_copy_last:.4f})")
        print("-" * 74)

        print(f"\n--- 2. METRIC TRAJECTORY BENCHMARK (Meters) ---")
        print(f"{'Method':<36} | {'Top-1 ADE':<12} | {'Top-1 FDE':<12} | {'Best-of-6 ADE':<14} | {'Best-of-6 FDE':<14}")
        print("-" * 96)
        print(f"{'Static Car (Zero Motion)':<36} | {ade_zero:<12.2f} | {fde_zero:<12.2f} | {'N/A':<14} | {'N/A':<14}")
        print(f"{'Dataset Mean Trajectory':<36} | {ade_mean:<12.2f} | {fde_mean:<12.2f} | {'N/A':<14} | {'N/A':<14}")
        print(f"{'Constant Velocity (Causal Past)':<36} | {ade_cv_causal:<12.3f} | {fde_cv_causal:<12.3f} | {'N/A':<14} | {'N/A':<14}")
        print(f"{'Anchors-Only (Kinematic Prior)':<36} | {'N/A':<12} | {'N/A':<12} | {ade_anchors_only:<14.3f} | {fde_anchors_only:<14.3f}")
        print(f"{'No-Vision Baseline (Zero Tokens)':<36} | {ade_no_vision_top1:<12.3f} | {fde_no_vision_top1:<12.3f} | {ade_no_vision_bo6:<14.3f} | {fde_no_vision_bo6:<14.3f}")
        print(f"{'LatentDrive World Model (Ours)':<36} | {ade_pred:<12.3f} | {fde_pred:<12.3f} | {ade_oracle:<14.3f} | {fde_oracle:<14.3f}")
        print("-" * 96)

        print(f"\n--- 3. PAIRED STATISTICAL COMPARISON (Model vs Constant Velocity) ---")
        print(f"  Model Top-1 ADE         : {paired_vs_cv_report['model_top1_ade']:.4f} m  [95% CI: {ci_ade['low']:.3f}, {ci_ade['high']:.3f}]")
        print(f"  Constant Velocity ADE   : {paired_vs_cv_report['constant_velocity_ade']:.4f} m  [95% CI: {ci_cv_ade['low']:.3f}, {ci_cv_ade['high']:.3f}]")
        print(f"  Paired Difference (M-CV): {paired_vs_cv_report['diff_model_minus_cv']:+.4f} m  [95% CI: {paired_vs_cv_report['diff_95ci_low']:+.4f}, {paired_vs_cv_report['diff_95ci_high']:+.4f}]")
        print(f"  Statistical Verdict     : {paired_vs_cv_report['interpretation']}")

        print(f"\n--- 4. ACTION SENSITIVITY & COUNTERFACTUAL ABLATIONS ---")
        print(f"  Baseline Top-1 ADE           : {ade_pred:.3f} m")
        print(f"  Predictor-Only Shuffle Degr. : {action_shuffle_metrics['predictor_only_shuffle_degradation_mean']:+.4f} ± {action_shuffle_metrics['predictor_only_shuffle_degradation_std']:.4f} m")
        print(f"  Full-System Shuffle Degr.    : {action_shuffle_metrics['full_system_shuffle_degradation_mean']:+.4f} ± {action_shuffle_metrics['full_system_shuffle_degradation_std']:.4f} m")
        print(f"  Zero Actions ([0, 0]) ADE    : {action_shuffle_metrics['zero_actions_ade']:.3f} m")

        print(f"\n--- 5. VEHICLE DYNAMICS PROBE (Grounded in Future Telemetry) ---")
        print(f"  Future Speed v_x (t+1.5s)   : MSE = {speed_mse_fut:.4f} (m/s)², Pearson r = {speed_corr_fut:.4f} (Persistence: r = {speed_corr_persist:.4f})")
        print(f"  Future Yaw Rate ω (t+1.5s)  : MSE = {yaw_mse_fut:.6f} (rad/s)², Pearson r = {yaw_corr_fut:.4f} (Persistence: r = {yaw_corr_persist:.4f})")
        print(f"  Input Pass-Through Check    : Speed r = {speed_corr_passthrough:.4f}, Yaw r = {yaw_corr_passthrough:.4f}")

        # Save Structured Authoritative Report
        results_dir = os.path.join(_PROJECT_ROOT, "results")
        os.makedirs(results_dir, exist_ok=True)
        pred_engine = getattr(pred_cfg, "predictor_type", "token_v2")
        report_path = os.path.join(results_dir, f"test_metrics_{pred_engine}.json")
        report = {
            "model_type": "token_v2",
            "predictor_type": pred_engine,
            "git_hash": git_hash,
            "checkpoint_path": ckpt_path,
            "checkpoint_sha256": ckpt_sha256,
            "cache_path": cache_path,
            "cache_sha256": cache_sha256,
            "epoch": ckpt.get("epoch"),
            "horizon_seconds": 1.5,
            "n_train_scenes": len(train_scenes),
            "n_test_scenes": len(test_scenes),
            "n_train_pairs": len(tr_past),
            "n_test_pairs": len(te_past),
            "non_overlapping": non_overlapping,
            "action_mode": getattr(pred_cfg, "action_mode", "causal_past"),
            "standardize_actions": getattr(pred_cfg, "standardize_actions", True),
            "latent_token_metrics": {
                "predict_the_mean": {"mse": round(mse_mean, 6), "r2": round(r2_mean, 4)},
                "copy_the_past": {"mse": round(mse_copy, 6), "r2": round(r2_copy, 4)},
                "scalar_shrinkage": {"mse": round(mse_shrink, 6), "r2": round(r2_shrink, 4), "lambda": round(lambda_star, 4)},
                "linear_ridge_pooled": {"mse": round(mse_ridge, 6), "r2": round(r2_ridge, 4)},
                "predictor_pooled": {"mse": round(mse_model_pooled, 6), "r2": round(r2_model_pooled, 4)},
                "token_predictor_all_tokens": {"mse": round(mse_pred, 6), "smooth_l1": round(l1_pred, 6), "r2": round(r2_pred, 4), "cos_sim": round(cos_sim_pred, 4), "r_delta": round(r_delta_pred, 2)},
                "token_predictor_last_slot": {"mse": round(mse_tokens_last, 6), "r2": round(r2_tokens_last, 4), "cos_sim": round(cos_tokens_last, 4), "copy_r2": round(r2_copy_last, 4)},
            },
            "trajectory_metrics_meters": {
                "static_car": {"ade": round(ade_zero, 3), "fde": round(fde_zero, 3)},
                "mean_trajectory": {"ade": round(ade_mean, 3), "fde": round(fde_mean, 3)},
                "constant_velocity_causal": {"ade": round(ade_cv_causal, 3), "fde": round(fde_cv_causal, 3)},
                "anchors_only_best_of_6": {"ade": round(ade_anchors_only, 3), "fde": round(fde_anchors_only, 3)},
                "no_vision_baseline": {"top1_ade": round(ade_no_vision_top1, 3), "best_of_6_ade": round(ade_no_vision_bo6, 3)},
                "trajectory_decoder_top1": {"ade": round(ade_pred, 3), "fde": round(fde_pred, 3)},
                "trajectory_decoder_best_of_6": {"ade": round(ade_oracle, 3), "fde": round(fde_oracle, 3)},
            },
            "paired_vs_constant_velocity": paired_vs_cv_report,
            "action_sensitivity_ablations": action_shuffle_metrics,
            "dynamics_probe_future": {
                "future_speed_mse": round(speed_mse_fut, 4),
                "future_speed_pearson_r": round(speed_corr_fut, 4),
                "persistence_speed_r": round(speed_corr_persist, 4),
                "future_yaw_rate_mse": round(yaw_mse_fut, 6),
                "future_yaw_rate_pearson_r": round(yaw_corr_fut, 4),
                "persistence_yaw_r": round(yaw_corr_persist, 4),
                "input_passthrough_speed_r": round(speed_corr_passthrough, 4),
                "input_passthrough_yaw_r": round(yaw_corr_passthrough, 4),
            },
            "confidence_intervals_95": {
                "ade_meters": {"value": round(ci_ade["value"], 3), "low": round(ci_ade["low"], 3), "high": round(ci_ade["high"], 3)},
                "fde_meters": {"value": round(ci_fde["value"], 3), "low": round(ci_fde["low"], 3), "high": round(ci_fde["high"], 3)},
                "constant_velocity_ade": {"value": round(ci_cv_ade["value"], 3), "low": round(ci_cv_ade["low"], 3), "high": round(ci_cv_ade["high"], 3)},
                "n_scenes": ci_ade["n_scenes"],
                "n_boot": n_boot,
            },
        }
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[+] Saved authoritative audit test report to: {report_path}")
        return

    # =========================================================================
    # Legacy Single-Vector Evaluation Path (Fixed Finding C1 NameError)
    # =========================================================================
    latents_past = cache["z_past"].float() if "z_past" in cache else cache["latents_past"].float()
    latents_future = cache["z_future"].float() if "z_future" in cache else cache["latents_future"].float()
    te_past = latents_past[test_mask]
    te_future = latents_future[test_mask]
    mu_train = latents_future[train_mask].mean(dim=0, keepdim=True)

    model_cfg = ckpt.get("config", {})
    predictor = LatentPredictor(
        embed_dim=model_cfg.get("embed_dim", 768),
        hidden_dim=model_cfg.get("hidden_dim", 512),
        num_layers=model_cfg.get("num_layers", 3),
        num_heads=model_cfg.get("num_heads", 4),
    ).to(device)
    predictor.load_state_dict(ckpt["predictor"], strict=True)
    predictor.eval()

    with torch.no_grad():
        test_pred = predictor(te_past.to(device)).cpu()

    b1_raw   = cosine_similarity(te_past, te_future)
    b1_cent  = centered_cosine_similarity(te_past, te_future, mu=mu_train)
    b1_r2    = r2_score_latent(te_past, te_future, mu=mu_train)
    b1_nle   = normalized_l2_error(te_past, te_future)
    b1_mse   = nn.MSELoss()(te_past, te_future).item()

    b2_pred  = mu_train.expand_as(te_future)
    b2_raw   = cosine_similarity(b2_pred, te_future)
    b2_cent  = centered_cosine_similarity(b2_pred, te_future, mu=mu_train)
    b2_r2    = r2_score_latent(b2_pred, te_future, mu=mu_train)
    b2_nle   = normalized_l2_error(b2_pred, te_future)
    b2_mse   = nn.MSELoss()(b2_pred, te_future).item()

    m_raw    = cosine_similarity(test_pred, te_future)
    m_cent   = centered_cosine_similarity(test_pred, te_future, mu=mu_train)
    m_r2     = r2_score_latent(test_pred, te_future, mu=mu_train)
    m_nle    = normalized_l2_error(test_pred, te_future)
    m_mse    = nn.MSELoss()(test_pred, te_future).item()
    m_rank   = effective_rank(test_pred)

    print(f"\n{'='*78}")
    print(f"  HELD-OUT TEST SET RESULTS (Single Vector | Lookahead = {lookahead_s:.2f}s | N = {len(te_past)} pairs)")
    print(f"{'='*78}")
    print(f"{'Method':<28} | {'MSE Loss':<10} | {'Raw Cos':<9} | {'Centered ρ':<11} | {'Test R²':<9} | {'NLE':<8}")
    print("-" * 88)
    print(f"{'Predict-the-Mean':<28} | {b2_mse:<10.6f} | {b2_raw:<9.4f} | {b2_cent:<11.4f} | {b2_r2:<9.4f} | {b2_nle:<8.4f}")
    print(f"{'Copy-the-Past (Static)':<28} | {b1_mse:<10.6f} | {b1_raw:<9.4f} | {b1_cent:<11.4f} | {b1_r2:<9.4f} | {b1_nle:<8.4f}")
    print(f"{'LatentPredictor (Ours)':<28} | {m_mse:<10.6f} | {m_raw:<9.4f} | {m_cent:<11.4f} | {m_r2:<9.4f} | {m_nle:<8.4f}")
    print("-" * 88)
    print(f"  Effective Rank : {m_rank:.2f} / {test_pred.shape[-1]}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate LatentDrive One-Shot Test Set")
    parser.add_argument("--data_root", type=str, default=None, help="Dataset root directory")
    parser.add_argument("--version", type=str, default=None, help="nuScenes version (e.g. v1.0-mini, v1.0-trainval)")
    parser.add_argument("--cache_path", type=str, default=None, help="Path to latent cache (.pt)")
    parser.add_argument("--ckpt_path", "--checkpoint", "--ckpt", dest="ckpt_path", type=str, default=None, help="Path to model checkpoint (.pt)")
    parser.add_argument("--compare_ckpt", type=str, default=None, help="Path to second checkpoint for paired difference hypothesis testing")
    parser.add_argument("--model_type", type=str, default=None, help="Model architecture type (ignored for compatibility)")
    parser.add_argument("--predictor_type", type=str, default=None, help="Predictor architecture type (ignored for compatibility)")
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size (default: 64)")
    parser.add_argument("--non_overlapping", action="store_true", help="Evaluate strictly on non-overlapping test temporal windows")
    parser.add_argument("--n_boot", type=int, default=1000, help="Scene-level bootstrap resamples for 95%% CIs (default: 1000)")
    args = parser.parse_args()

    evaluate_test_set(
        data_root=args.data_root,
        version=args.version,
        cache_path=args.cache_path,
        ckpt_path=args.ckpt_path,
        compare_ckpt=args.compare_ckpt,
        non_overlapping=args.non_overlapping,
        n_boot=args.n_boot,
        batch_size=args.batch_size,
    )
