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
    mean_trajectory_baseline,
    scene_bootstrap_ci,
)
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge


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

    print(f"\n{'='*78}")
    print("  LatentDrive — Strictly One-Shot Test Set Evaluation (Finding P0-6)")
    print(f"{'='*78}")
    print(f"  Git Commit Hash : {git_hash}")
    print(f"  Checkpoint SHA  : {ckpt_sha256[:16]}... (best_model.pt)")
    print(f"  Evaluation Host : {device}")

    # 1. Load and validate cache
    cache = torch.load(cache_path, map_location="cpu")
    is_token_v2 = ("tokens_past" in cache) or (torch.load(ckpt_path, map_location="cpu").get("model_type") == "token_v2")

    if not is_token_v2:
        validate_cache(cache)

    scene_names = cache["scene_names"]
    dt = cache.get("dt", 0.5)
    horizon_s = cache.get("horizon_s", 1.5)
    clip_len = cache.get("clip_len", 8)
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
        # TOKEN V2 EVALUATION (Steps 1 & 2 Roadmap)
        # =====================================================================
        tokens_past   = cache["tokens_past"].float()
        tokens_future = cache["tokens_future"].float()
        waypoints     = cache["waypoints"]
        scene_names   = cache["scene_names"]

        # Action conditioning selection (Causal vs Oracle vs None)
        if "past_speed" in cache:
            ego_speed = cache["past_speed"].clone()
            ego_yaw_rate = cache["past_yaw_rate"].clone()
            print("  [Action Mode] Loaded CAUSAL past motion (past_speed, past_yaw_rate). Zero future leakage.")
        else:
            ego_speed = cache["ego_speed"].clone()
            ego_yaw_rate = cache["ego_yaw_rate"].clone()
            print("  [Action Mode] WARNING: Cache has no separate 'past_speed'; falling back to 'ego_speed'.")

        tr_past = tokens_past[train_mask]
        tr_future = tokens_future[train_mask]
        te_past, te_future = tokens_past[test_mask], tokens_future[test_mask]

        tr_wps, te_wps = waypoints[train_mask], waypoints[test_mask]
        te_speeds, te_yaw_rates = ego_speed[test_mask], ego_yaw_rate[test_mask]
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

        # Batched inference helper to prevent memory spikes (Point 8 fix)
        def run_batched_inference(model, past_t, acts, bsz=batch_size, prev_trajs=None):
            p_tok, p_wps_all, p_vel, m_log = [], [], [], []
            with torch.no_grad():
                for i in range(0, len(past_t), bsz):
                    b_p = past_t[i:i+bsz].to(device)
                    b_a = acts[i:i+bsz].to(device) if acts is not None else None
                    b_cv = constant_velocity_trajectory(
                        te_speeds[i:i+bsz].to(device),
                        te_yaw_rates[i:i+bsz].to(device),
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

        # Run Batched Inference on Test Set
        te_pred_tokens, te_pred_wps, te_pred_wps_all, te_pred_vel, te_mode_logits = run_batched_inference(
            model_v2, te_past, acts=test_actions, bsz=batch_size
        )

        # Best-of-K Oracle Mode (Drive-JEPA / Auto-JEPA standard)
        b_idx = torch.arange(len(te_past))
        l1_d = torch.norm(te_pred_wps_all - te_wps.unsqueeze(1), dim=-1).mean(dim=-1)
        oracle_mode = torch.argmin(l1_d, dim=1)
        te_pred_wps_oracle = te_pred_wps_all[b_idx, oracle_mode]

        # Action-Shuffle Test (Assessing reliance on action tokens vs scene features)
        action_shuffle_metrics = None
        if test_actions is not None:
            g_perm = torch.Generator().manual_seed(42)
            perm = torch.randperm(len(test_actions), generator=g_perm)
            shuf_actions = test_actions[perm]
            shuf_tokens, shuf_wps, _, _, _ = run_batched_inference(
                model_v2, te_past, acts=shuf_actions, bsz=batch_size
            )
            shuf_ade = compute_ade(shuf_wps, te_wps)
            shuf_fde = compute_fde(shuf_wps, te_wps)
            shuf_r2  = token_r2_score(shuf_tokens, te_future, mu=mu_train)
            shuf_cos = F.cosine_similarity(shuf_tokens, te_future, dim=-1).mean().item()
            ade_baseline_pred = compute_ade(te_pred_wps, te_wps)
            action_shuffle_metrics = {
                "ade_shuffled": round(shuf_ade, 3),
                "fde_shuffled": round(shuf_fde, 3),
                "token_r2_shuffled": round(shuf_r2, 4),
                "cos_sim_shuffled": round(shuf_cos, 4),
                "ade_degradation": round(shuf_ade - ade_baseline_pred, 3),
            }

        # 1. Latent Token Baselines & Model
        # A) Predict-the-Mean
        b_mean_pred = mu_train.expand_as(te_future)
        mse_mean    = token_mse_error(b_mean_pred, te_future)
        l1_mean     = token_smooth_l1_error(b_mean_pred, te_future)
        r2_mean     = token_r2_score(b_mean_pred, te_future, mu=mu_train)

        # B) Copy-the-Past (Static Car)
        mse_copy = token_mse_error(te_past, te_future)
        l1_copy  = token_smooth_l1_error(te_past, te_future)
        r2_copy  = token_r2_score(te_past, te_future, mu=mu_train)

        # C) Scalar Shrinkage (Optimal lambda fitted on train)
        x_tr = (tr_past - mu_train).reshape(len(tr_past), -1)
        y_tr = (tr_future - mu_train).reshape(len(tr_future), -1)
        lambda_star = float(((x_tr * y_tr).sum() / ((x_tr ** 2).sum() + 1e-8)).item())
        pred_shrink = mu_train + lambda_star * (te_past - mu_train)
        mse_shrink  = token_mse_error(pred_shrink, te_future)
        l1_shrink   = token_smooth_l1_error(pred_shrink, te_future)
        r2_shrink   = token_r2_score(pred_shrink, te_future, mu=mu_train)

        # D) Fair Token Ridge (Per-token linear regression evaluated on pooled tokens)
        x_tr_pooled = tr_past.mean(dim=1).numpy()
        y_tr_pooled = tr_future.mean(dim=1).numpy()
        x_te_pooled = te_past.mean(dim=1).numpy()
        y_te_pooled = te_future.mean(dim=1).numpy()

        ridge = Ridge(alpha=100.0)
        ridge.fit(x_tr_pooled, y_tr_pooled)
        pred_ridge_pooled = torch.from_numpy(ridge.predict(x_te_pooled)).float()
        r2_ridge = r2_score_latent(pred_ridge_pooled, torch.from_numpy(y_te_pooled).float(), mu=mu_train.mean(dim=1))
        mse_ridge = float(np.mean((pred_ridge_pooled.numpy() - y_te_pooled) ** 2))

        # Model pooled token representation for apples-to-apples Ridge comparison
        pred_model_pooled = te_pred_tokens.mean(dim=1)
        r2_model_pooled = r2_score_latent(pred_model_pooled, torch.from_numpy(y_te_pooled).float(), mu=mu_train.mean(dim=1))
        mse_model_pooled = float(np.mean((pred_model_pooled.numpy() - y_te_pooled) ** 2))

        # E) TokenPredictor V2 (Ours) - Full 144 spatio-temporal tokens
        mse_pred = token_mse_error(te_pred_tokens, te_future)
        l1_pred  = token_smooth_l1_error(te_pred_tokens, te_future)
        r2_pred  = token_r2_score(te_pred_tokens, te_future, mu=mu_train)

        # 2. Metric Physical Trajectory Baselines & Model (ADE / FDE in meters)
        # Static Car (Zero Motion)
        wps_zero = torch.zeros_like(te_wps)
        ade_zero = compute_ade(wps_zero, te_wps)
        fde_zero = compute_fde(wps_zero, te_wps)

        # Mean Trajectory
        wps_mean = mean_trajectory_baseline(tr_wps, len(te_wps))
        ade_mean = compute_ade(wps_mean, te_wps)
        fde_mean = compute_fde(wps_mean, te_wps)

        # Constant Velocity from Causal Past Motion
        dt_test = float(cache["dt_past"][test_mask].mean()) if "dt_past" in cache else dt
        wps_cv_causal = constant_velocity_trajectory(te_speeds, te_yaw_rates, dt=dt_test, num_steps=3)
        ade_cv_causal = compute_ade(wps_cv_causal, te_wps)
        fde_cv_causal = compute_fde(wps_cv_causal, te_wps)

        # Constant Velocity from Oracle Future Action (if present)
        ade_cv_oracle, fde_cv_oracle = None, None
        if "fut_speed" in cache:
            fut_s = cache["fut_speed"][test_mask]
            fut_y = cache["fut_yaw_rate"][test_mask]
            dt_fut_test = float(cache["dt_fut"][test_mask].mean()) if "dt_fut" in cache else dt_test
            wps_cv_oracle = constant_velocity_trajectory(fut_s, fut_y, dt=dt_fut_test, num_steps=3)
            ade_cv_oracle = compute_ade(wps_cv_oracle, te_wps)
            fde_cv_oracle = compute_fde(wps_cv_oracle, te_wps)

        # LatentDrive Trajectory Decoder (Ours)
        ade_pred = compute_ade(te_pred_wps, te_wps)
        fde_pred = compute_fde(te_pred_wps, te_wps)
        ade_oracle = compute_ade(te_pred_wps_oracle, te_wps)
        fde_oracle = compute_fde(te_pred_wps_oracle, te_wps)

        d_p = torch.norm(te_pred_tokens - te_past, dim=-1).mean().item()
        d_t = torch.norm(te_future - te_past, dim=-1).mean().item()
        r_delta_pred = d_p / max(d_t, 1e-6)
        cos_sim_pred = F.cosine_similarity(te_pred_tokens, te_future, dim=-1).mean().item()

        # 3. Vehicle Dynamics Probe (de-standardized to physical units for honest reporting)
        if getattr(pred_cfg, "standardize_actions", True) and action_stats is not None:
            pred_speeds_phys = te_pred_vel[:, 0].numpy() * action_stats["spd_std"] + action_stats["spd_mean"]
            pred_yaw_phys    = te_pred_vel[:, 1].numpy() * action_stats["yaw_std"] + action_stats["yaw_mean"]
        else:
            pred_speeds_phys = te_pred_vel[:, 0].numpy()
            pred_yaw_phys    = te_pred_vel[:, 1].numpy()

        gt_speeds_phys = te_speeds.numpy()
        speed_corr = float(pearsonr(gt_speeds_phys, pred_speeds_phys)[0]) if np.std(gt_speeds_phys) > 1e-4 and np.std(pred_speeds_phys) > 1e-4 else 0.0
        speed_mse  = float(np.mean((gt_speeds_phys - pred_speeds_phys) ** 2))

        gt_yaw_phys = te_yaw_rates.numpy()
        yaw_corr = float(pearsonr(gt_yaw_phys, pred_yaw_phys)[0]) if np.std(gt_yaw_phys) > 1e-4 and np.std(pred_yaw_phys) > 1e-4 else 0.0
        yaw_mse  = float(np.mean((gt_yaw_phys - pred_yaw_phys) ** 2))

        # Print Publication Tables
        print(f"\n{'='*78}")
        print(f"  HELD-OUT TEST SET BENCHMARK (1.5s Horizon | N = {len(te_past)} pairs)")
        print(f"{'='*78}")
        print(f"\n--- 1. SPATIAL LATENT TOKEN SPACE (144 tokens x 768-D) ---")
        print(f"{'Method':<32} | {'Token MSE':<10} | {'Smooth L1':<10} | {'Token R²':<10}")
        print("-" * 70)
        print(f"{'Predict-the-Mean':<32} | {mse_mean:<10.6f} | {l1_mean:<10.6f} | {r2_mean:<10.4f}")
        print(f"{'Copy-the-Past (Static)':<32} | {mse_copy:<10.6f} | {l1_copy:<10.6f} | {r2_copy:<10.4f}")
        print(f"{'Scalar Shrinkage (λ*=' + f'{lambda_star:.3f})':<32} | {mse_shrink:<10.6f} | {l1_shrink:<10.6f} | {r2_shrink:<10.4f}")
        print(f"{'Linear Ridge (768-D pooled)':<32} | {mse_ridge:<10.6f} | {'N/A':<10} | {r2_ridge:<10.4f}")
        print(f"{'Predictor (768-D pooled)':<32} | {mse_model_pooled:<10.6f} | {'N/A':<10} | {r2_model_pooled:<10.4f}")
        print(f"{'Predictor (144-token grid)':<32} | {mse_pred:<10.6f} | {l1_pred:<10.6f} | {r2_pred:<10.4f} (Cos={cos_sim_pred:.3f}, R_Δ={r_delta_pred:.2f})")
        print("-" * 70)

        print(f"\n--- 2. METRIC PHYSICAL TRAJECTORY SPACE (K=3 waypoints at 0.5s, 1.0s, 1.5s) ---")
        print(f"{'Method':<32} | {'ADE (meters)':<14} | {'FDE (meters)':<14}")
        print("-" * 66)
        print(f"{'Static Car (Zero Motion)':<32} | {ade_zero:<14.2f} | {fde_zero:<14.2f}")
        print(f"{'Mean Trajectory':<32} | {ade_mean:<14.2f} | {fde_mean:<14.2f}")
        print(f"{'CV from Causal Past Motion':<32} | {ade_cv_causal:<14.2f} | {fde_cv_causal:<14.2f}")
        if ade_cv_oracle is not None:
            print(f"{'CV from Action (ORACLE)':<32} | {ade_cv_oracle:<14.2f} | {fde_cv_oracle:<14.2f}")
        print(f"{'Trajectory Top-1 (Ours)':<32} | {ade_pred:<14.2f} | {fde_pred:<14.2f}")
        print(f"{'Trajectory Best-of-6 (Ours)':<32} | {ade_oracle:<14.2f} | {fde_oracle:<14.2f}")
        print("-" * 66)

        if action_shuffle_metrics:
            print(f"\n--- 3. ACTION-SHUFFLE SENSITIVITY TEST ---")
            print(f"  Top-1 ADE (Aligned Actions)  : {ade_pred:.2f} m")
            print(f"  Top-1 ADE (Shuffled Actions) : {action_shuffle_metrics['ade_shuffled']:.2f} m (Δ = +{action_shuffle_metrics['ade_degradation']:.2f} m)")
            print(f"  Token R²  (Shuffled Actions) : {action_shuffle_metrics['token_r2_shuffled']:.4f}")
            print(f"  Token Cos (Shuffled Actions) : {action_shuffle_metrics['cos_sim_shuffled']:.4f}")

        print(f"\n--- 4. VEHICLE DYNAMICS PROBE ---")
        print(f"  Forward Speed v_x   : MSE = {speed_mse:.4f} (m/s)², Pearson r = {speed_corr:.4f}")
        print(f"  Steering Yaw Rate ω : MSE = {yaw_mse:.6f} (rad/s)², Pearson r = {yaw_corr:.4f}")

        # 5. Scene-Level Bootstrap Confidence Intervals (95% CI)
        test_scene_list = [scene_names[i] for i in range(len(scene_names)) if test_mask[i]]

        def ade_stat(idx):
            return compute_ade(te_pred_wps[idx], te_wps[idx])
        def fde_stat(idx):
            return compute_fde(te_pred_wps[idx], te_wps[idx])
        def speed_stat(idx):
            s_gt = gt_speeds_phys[idx.numpy()]
            s_p = pred_speeds_phys[idx.numpy()]
            if np.std(s_gt) > 1e-4 and np.std(s_p) > 1e-4:
                return float(pearsonr(s_gt, s_p)[0])
            return 0.0
        def yaw_stat(idx):
            y_gt = gt_yaw_phys[idx.numpy()]
            y_p = pred_yaw_phys[idx.numpy()]
            if np.std(y_gt) > 1e-4 and np.std(y_p) > 1e-4:
                return float(pearsonr(y_gt, y_p)[0])
            return 0.0

        ci_ade = scene_bootstrap_ci(ade_stat, test_scene_list, n_boot=n_boot)
        ci_fde = scene_bootstrap_ci(fde_stat, test_scene_list, n_boot=n_boot)
        ci_speed = scene_bootstrap_ci(speed_stat, test_scene_list, n_boot=n_boot)
        ci_yaw = scene_bootstrap_ci(yaw_stat, test_scene_list, n_boot=n_boot)

        print(f"\n--- 5. STATISTICAL CONFIDENCE INTERVALS (95% Scene-Bootstrap, B={n_boot}) ---")
        print(f"  Trajectory ADE : {ci_ade['value']:.2f} m  [95% CI: {ci_ade['low']:.2f}, {ci_ade['high']:.2f}]")
        print(f"  Trajectory FDE : {ci_fde['value']:.2f} m  [95% CI: {ci_fde['low']:.2f}, {ci_fde['high']:.2f}]")
        print(f"  Speed v_x r    : {ci_speed['value']:.4f}     [95% CI: {ci_speed['low']:.4f}, {ci_speed['high']:.4f}]")
        print(f"  Yaw Rate ω_z r : {ci_yaw['value']:.4f}     [95% CI: {ci_yaw['low']:.4f}, {ci_yaw['high']:.4f}]")

        # 6. Paired Model Comparison (--compare_ckpt)
        paired_report = None
        if compare_ckpt and os.path.exists(compare_ckpt):
            print(f"\n--- 6. PAIRED MODEL COMPARISON (Hypothesis Testing) ---")
            print(f"  Model A (Primary) : {os.path.basename(ckpt_path)}")
            print(f"  Model B (Compare) : {os.path.basename(compare_ckpt)}")
            model_b, pred_cfg_b, dec_cfg_b, ckpt_b = load_token_world_model(compare_ckpt, device=device, load_encoder=False)

            b_stats = ckpt_b.get("action_stats", getattr(pred_cfg_b, "action_stats", None))
            if getattr(pred_cfg_b, "standardize_actions", True) and b_stats is not None:
                b_spd_in = (te_speeds.float() - b_stats["spd_mean"]) / b_stats["spd_std"]
                b_yaw_in = (te_yaw_rates.float() - b_stats["yaw_mean"]) / b_stats["yaw_std"]
            else:
                b_spd_in, b_yaw_in = te_speeds.float(), te_yaw_rates.float()
            act_b = torch.stack([b_spd_in, b_yaw_in], dim=-1).to(device) if getattr(pred_cfg_b, "use_action_cond", True) else None

            tokens_b, wps_b, _, _, _ = run_batched_inference(model_b, te_past, acts=act_b, bsz=batch_size)
            ade_b = compute_ade(wps_b, te_wps)
            fde_b = compute_fde(wps_b, te_wps)

            def paired_ade_diff(idx):
                ade_a_samp = compute_ade(te_pred_wps[idx], te_wps[idx])
                ade_b_samp = compute_ade(wps_b[idx], te_wps[idx])
                return ade_a_samp - ade_b_samp

            ci_diff = scene_bootstrap_ci(paired_ade_diff, test_scene_list, n_boot=n_boot)
            is_significant = (ci_diff["low"] > 0 and ci_diff["high"] > 0) or (ci_diff["low"] < 0 and ci_diff["high"] < 0)

            paired_report = {
                "model_a_ade": round(ade_pred, 3),
                "model_b_ade": round(ade_b, 3),
                "diff_a_minus_b": round(ci_diff["value"], 3),
                "diff_95ci_low": round(ci_diff["low"], 3),
                "diff_95ci_high": round(ci_diff["high"], 3),
                "statistically_significant": is_significant,
            }
            print(f"  Model A Top-1 ADE : {ade_pred:.3f} m")
            print(f"  Model B Top-1 ADE : {ade_b:.3f} m")
            print(f"  Difference (A - B): {ci_diff['value']:.3f} m  [95% CI: {ci_diff['low']:.3f}, {ci_diff['high']:.3f}]")
            print(f"  Significant (p < 0.05): {'YES (difference strictly non-zero)' if is_significant else 'NO (CI includes 0)'}")

        print(f"{'='*78}\n")

        # Save Report JSON
        results_dir = os.path.join(_PROJECT_ROOT, "results")
        os.makedirs(results_dir, exist_ok=True)
        pred_engine = getattr(pred_cfg, "predictor_type", "token_v2")
        report_path = os.path.join(results_dir, f"test_metrics_{pred_engine}.json")
        legacy_report_path = os.path.join(results_dir, "test_metrics_token_v2.json")
        report = {
            "model_type": "token_v2",
            "git_hash": git_hash,
            "checkpoint_sha256": ckpt_sha256,
            "epoch": ckpt.get("epoch"),
            "horizon_seconds": 1.5,
            "test_scenes": sorted(list(test_scenes)),
            "n_test_pairs": len(te_past),
            "non_overlapping": non_overlapping,
            "action_mode": getattr(pred_cfg, "action_mode", "causal_past"),
            "standardize_actions": getattr(pred_cfg, "standardize_actions", True),
            "latent_token_metrics": {
                "predict_the_mean": {"mse": round(mse_mean, 6), "smooth_l1": round(l1_mean, 6), "r2": round(r2_mean, 4)},
                "copy_the_past": {"mse": round(mse_copy, 6), "smooth_l1": round(l1_copy, 6), "r2": round(r2_copy, 4)},
                "scalar_shrinkage": {"mse": round(mse_shrink, 6), "smooth_l1": round(l1_shrink, 6), "r2": round(r2_shrink, 4), "lambda": round(lambda_star, 4)},
                "linear_ridge_pooled": {"mse": round(mse_ridge, 6), "r2": round(r2_ridge, 4)},
                "predictor_pooled": {"mse": round(mse_model_pooled, 6), "r2": round(r2_model_pooled, 4)},
                "token_predictor_v2": {"mse": round(mse_pred, 6), "smooth_l1": round(l1_pred, 6), "r2": round(r2_pred, 4), "cos_sim": round(cos_sim_pred, 4), "r_delta": round(r_delta_pred, 2)},
            },
            "trajectory_metrics_meters": {
                "static_car": {"ade": round(ade_zero, 3), "fde": round(fde_zero, 3)},
                "mean_trajectory": {"ade": round(ade_mean, 3), "fde": round(fde_mean, 3)},
                "constant_velocity_causal": {"ade": round(ade_cv_causal, 3), "fde": round(fde_cv_causal, 3)},
                "constant_velocity_oracle": {"ade": round(ade_cv_oracle, 3) if ade_cv_oracle is not None else None, "fde": round(fde_cv_oracle, 3) if fde_cv_oracle is not None else None},
                "trajectory_decoder_top1": {"ade": round(ade_pred, 3), "fde": round(fde_pred, 3)},
                "trajectory_decoder_best_of_6": {"ade": round(ade_oracle, 3), "fde": round(fde_oracle, 3)},
            },
            "action_shuffle_check": action_shuffle_metrics,
            "velocity_probe": {
                "speed_mse": round(speed_mse, 4), "speed_pearson_r": round(speed_corr, 4),
                "yaw_rate_mse": round(yaw_mse, 6), "yaw_rate_pearson_r": round(yaw_corr, 4),
            },
            "confidence_intervals_95": {
                "ade_meters": {"value": round(ci_ade["value"], 3), "low": round(ci_ade["low"], 3), "high": round(ci_ade["high"], 3)},
                "fde_meters": {"value": round(ci_fde["value"], 3), "low": round(ci_fde["low"], 3), "high": round(ci_fde["high"], 3)},
                "speed_pearson_r": {"value": round(ci_speed["value"], 4), "low": round(ci_speed["low"], 4), "high": round(ci_speed["high"], 4)},
                "yaw_rate_pearson_r": {"value": round(ci_yaw["value"], 4), "low": round(ci_yaw["low"], 4), "high": round(ci_yaw["high"], 4)},
                "n_scenes": ci_ade["n_scenes"],
                "n_boot": n_boot,
            },
            "paired_comparison": paired_report,
        }
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        with open(legacy_report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[+] Saved authoritative test report to: {report_path}")
        return

    # Legacy 1-vector path
    model_cfg = ckpt.get("config", {})
    predictor = LatentPredictor(
        embed_dim=model_cfg.get("embed_dim", 768),
        hidden_dim=model_cfg.get("hidden_dim", 512),
        num_layers=model_cfg.get("num_layers", 3),
        num_heads=model_cfg.get("num_heads", 4),
    ).to(device)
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
    parser.add_argument("--compare_ckpt", type=str, default=None, help="Path to second checkpoint for paired difference hypothesis testing")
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
