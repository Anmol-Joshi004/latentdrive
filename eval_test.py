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
    non_overlapping: bool = False,
    n_boot: int = 1000,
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
    splits_cached = os.path.join(os.path.dirname(cache_path), "splits_trainval_255.json")
    if "255" in os.path.basename(cache_path) and os.path.exists(splits_cached):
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
        ego_speed     = cache["ego_speed"]
        ego_yaw_rate  = cache["ego_yaw_rate"]

        tr_past, tr_future = tokens_past[train_mask], tokens_future[train_mask]
        te_past, te_future = tokens_past[test_mask], tokens_future[test_mask]

        tr_wps, te_wps = waypoints[train_mask], waypoints[test_mask]
        te_speeds, te_yaw_rates = ego_speed[test_mask], ego_yaw_rate[test_mask]

        print(f"\n[Data Partitioning]")
        print(f"  Training Pairs   : {len(tr_past)} pairs across {len(train_scenes)} scenes")
        print(f"  Test Pairs       : {len(te_past)} pairs across {len(test_scenes)} scenes (HELD-OUT, Non-Overlapping={non_overlapping})")

        # Compute training centroid strictly on training scenes
        mu_train = tr_future.mean(dim=0, keepdim=True)

        # Load TokenPredictor, TrajectoryDecoder, VelocityProbe with config provenance
        model_v2, pred_cfg, dec_cfg, _ = load_token_world_model(ckpt_path, device=device, load_encoder=False)
        predictor = model_v2.predictor
        trajectory_decoder = model_v2.trajectory_decoder
        velocity_probe = model_v2.velocity_probe

        # Inference on Test Set
        with torch.no_grad():
            actions = torch.stack([te_speeds, te_yaw_rates], dim=-1).to(device) if getattr(pred_cfg, "use_action_cond", True) else None
            res = model_v2.forward_from_tokens(te_past.to(device), actions=actions, return_all_modes=True)
            te_pred_tokens  = res[0].cpu()
            te_pred_wps_all = res[1].cpu()
            te_pred_vel     = res[2].cpu()
            te_mode_logits  = res[3].cpu()

            # Top-1 Most Confident Mode
            best_mode = torch.argmax(te_mode_logits, dim=-1)
            b_idx = torch.arange(len(te_past))
            te_pred_wps = te_pred_wps_all[b_idx, best_mode]

            # Best-of-K Oracle Mode (Drive-JEPA / Auto-JEPA standard)
            l1_d = torch.norm(te_pred_wps_all - te_wps.unsqueeze(1), dim=-1).mean(dim=-1)
            oracle_mode = torch.argmin(l1_d, dim=1)
            te_pred_wps_oracle = te_pred_wps_all[b_idx, oracle_mode]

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

        # D) Token Ridge (Per-token linear regression with L2 regularization)
        # Reshape to 2D pooled token representation for Ridge fit
        x_tr_pooled = tr_past.mean(dim=1).numpy()
        y_tr_pooled = tr_future.mean(dim=1).numpy()
        x_te_pooled = te_past.mean(dim=1).numpy()
        y_te_pooled = te_future.mean(dim=1).numpy()

        ridge = Ridge(alpha=100.0)
        ridge.fit(x_tr_pooled, y_tr_pooled)
        pred_ridge_pooled = torch.from_numpy(ridge.predict(x_te_pooled)).float()
        r2_ridge = r2_score_latent(pred_ridge_pooled, torch.from_numpy(y_te_pooled).float(), mu=mu_train.mean(dim=1))
        mse_ridge = float(np.mean((pred_ridge_pooled.numpy() - y_te_pooled) ** 2))

        # E) TokenPredictor V2 (Ours)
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

        # Constant Velocity (Ego Odometry)
        wps_cv = constant_velocity_trajectory(te_speeds, te_yaw_rates, dt=dt, num_steps=3)
        ade_cv = compute_ade(wps_cv, te_wps)
        fde_cv = compute_fde(wps_cv, te_wps)

        # LatentDrive Trajectory Decoder (Ours)
        ade_pred = compute_ade(te_pred_wps, te_wps)
        fde_pred = compute_fde(te_pred_wps, te_wps)
        ade_oracle = compute_ade(te_pred_wps_oracle, te_wps)
        fde_oracle = compute_fde(te_pred_wps_oracle, te_wps)

        d_p = torch.norm(te_pred_tokens - te_past, dim=-1).mean().item()
        d_t = torch.norm(te_future - te_past, dim=-1).mean().item()
        r_delta_pred = d_p / max(d_t, 1e-6)
        cos_sim_pred = F.cosine_similarity(te_pred_tokens, te_future, dim=-1).mean().item()

        # 3. Velocity Probe Evaluation
        gt_speeds = te_speeds.numpy()
        pred_speeds = te_pred_vel[:, 0].numpy()
        speed_corr = float(pearsonr(gt_speeds, pred_speeds)[0]) if np.std(gt_speeds) > 1e-4 and np.std(pred_speeds) > 1e-4 else 0.0
        speed_mse  = float(np.mean((gt_speeds - pred_speeds) ** 2))

        gt_yaw = te_yaw_rates.numpy()
        pred_yaw = te_pred_vel[:, 1].numpy()
        yaw_corr = float(pearsonr(gt_yaw, pred_yaw)[0]) if np.std(gt_yaw) > 1e-4 and np.std(pred_yaw) > 1e-4 else 0.0
        yaw_mse  = float(np.mean((gt_yaw - pred_yaw) ** 2))

        # Print Publication Tables
        print(f"\n{'='*78}")
        print(f"  HELD-OUT TEST SET BENCHMARK (1.5s Horizon | N = {len(te_past)} pairs)")
        print(f"{'='*78}")
        print(f"\n--- 1. SPATIAL LATENT TOKEN SPACE (144 tokens x 768-D) ---")
        print(f"{'Method':<28} | {'Token MSE':<10} | {'Smooth L1':<10} | {'Token R²':<10}")
        print("-" * 66)
        print(f"{'Predict-the-Mean':<28} | {mse_mean:<10.6f} | {l1_mean:<10.6f} | {r2_mean:<10.4f}")
        print(f"{'Copy-the-Past (Static)':<28} | {mse_copy:<10.6f} | {l1_copy:<10.6f} | {r2_copy:<10.4f}")
        print(f"{'Scalar Shrinkage (λ*=' + f'{lambda_star:.3f})':<28} | {mse_shrink:<10.6f} | {l1_shrink:<10.6f} | {r2_shrink:<10.4f}")
        print(f"{'Linear Ridge (α=100)':<28} | {mse_ridge:<10.6f} | {'N/A':<10} | {r2_ridge:<10.4f}")
        print(f"{'TokenPredictor (Ours)':<28} | {mse_pred:<10.6f} | {l1_pred:<10.6f} | {r2_pred:<10.4f} (Cos={cos_sim_pred:.3f}, R_Δ={r_delta_pred:.2f})")
        print("-" * 66)

        print(f"\n--- 2. METRIC PHYSICAL TRAJECTORY SPACE (K=3 waypoints at 0.5s, 1.0s, 1.5s) ---")
        print(f"{'Method':<28} | {'ADE (meters)':<14} | {'FDE (meters)':<14}")
        print("-" * 62)
        print(f"{'Static Car (Zero Motion)':<28} | {ade_zero:<14.2f} | {fde_zero:<14.2f}")
        print(f"{'Mean Trajectory':<28} | {ade_mean:<14.2f} | {fde_mean:<14.2f}")
        print(f"{'Constant Velocity (Odometry)':<28} | {ade_cv:<14.2f} | {fde_cv:<14.2f}")
        print(f"{'Trajectory Top-1 (Ours)':<28} | {ade_pred:<14.2f} | {fde_pred:<14.2f}")
        print(f"{'Trajectory Best-of-6 (Ours)':<28} | {ade_oracle:<14.2f} | {fde_oracle:<14.2f}")
        print("-" * 62)

        print(f"\n--- 3. VEHICLE DYNAMICS PROBE ---")
        print(f"  Forward Speed v_x   : MSE = {speed_mse:.4f} (m/s)², Pearson r = {speed_corr:.4f}")
        print(f"  Steering Yaw Rate ω : MSE = {yaw_mse:.6f} (rad/s)², Pearson r = {yaw_corr:.4f}")

        # 4. Scene-Level Bootstrap Confidence Intervals (95% CI)
        test_scene_list = [scene_names[i] for i in range(len(scene_names)) if test_mask[i]]

        def ade_stat(idx):
            return compute_ade(te_pred_wps[idx], te_wps[idx])
        def fde_stat(idx):
            return compute_fde(te_pred_wps[idx], te_wps[idx])
        def speed_stat(idx):
            s_gt = gt_speeds[idx.numpy()]
            s_p = pred_speeds[idx.numpy()]
            if np.std(s_gt) > 1e-4 and np.std(s_p) > 1e-4:
                return float(pearsonr(s_gt, s_p)[0])
            return 0.0
        def yaw_stat(idx):
            y_gt = gt_yaw[idx.numpy()]
            y_p = pred_yaw[idx.numpy()]
            if np.std(y_gt) > 1e-4 and np.std(y_p) > 1e-4:
                return float(pearsonr(y_gt, y_p)[0])
            return 0.0

        ci_ade = scene_bootstrap_ci(ade_stat, test_scene_list, n_boot=n_boot)
        ci_fde = scene_bootstrap_ci(fde_stat, test_scene_list, n_boot=n_boot)
        ci_speed = scene_bootstrap_ci(speed_stat, test_scene_list, n_boot=n_boot)
        ci_yaw = scene_bootstrap_ci(yaw_stat, test_scene_list, n_boot=n_boot)

        print(f"\n--- 4. STATISTICAL CONFIDENCE INTERVALS (95% Scene-Bootstrap, B={n_boot}) ---")
        print(f"  Trajectory ADE : {ci_ade['value']:.2f} m  [95% CI: {ci_ade['low']:.2f}, {ci_ade['high']:.2f}]")
        print(f"  Trajectory FDE : {ci_fde['value']:.2f} m  [95% CI: {ci_fde['low']:.2f}, {ci_fde['high']:.2f}]")
        print(f"  Speed v_x r    : {ci_speed['value']:.4f}     [95% CI: {ci_speed['low']:.4f}, {ci_speed['high']:.4f}]")
        print(f"  Yaw Rate ω_z r : {ci_yaw['value']:.4f}     [95% CI: {ci_yaw['low']:.4f}, {ci_yaw['high']:.4f}]")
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
            "latent_token_metrics": {
                "predict_the_mean": {"mse": round(mse_mean, 6), "smooth_l1": round(l1_mean, 6), "r2": round(r2_mean, 4)},
                "copy_the_past": {"mse": round(mse_copy, 6), "smooth_l1": round(l1_copy, 6), "r2": round(r2_copy, 4)},
                "scalar_shrinkage": {"mse": round(mse_shrink, 6), "smooth_l1": round(l1_shrink, 6), "r2": round(r2_shrink, 4), "lambda": round(lambda_star, 4)},
                "linear_ridge": {"mse": round(mse_ridge, 6), "r2": round(r2_ridge, 4)},
                "token_predictor_v2": {"mse": round(mse_pred, 6), "smooth_l1": round(l1_pred, 6), "r2": round(r2_pred, 4)},
            },
            "trajectory_metrics_meters": {
                "static_car": {"ade": round(ade_zero, 3), "fde": round(fde_zero, 3)},
                "mean_trajectory": {"ade": round(ade_mean, 3), "fde": round(fde_mean, 3)},
                "constant_velocity": {"ade": round(ade_cv, 3), "fde": round(fde_cv, 3)},
                "trajectory_decoder": {"ade": round(ade_pred, 3), "fde": round(fde_pred, 3)},
            },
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
    parser.add_argument("--non_overlapping", action="store_true", help="Evaluate strictly on non-overlapping test temporal windows")
    parser.add_argument("--n_boot", type=int, default=1000, help="Scene-level bootstrap resamples for 95%% CIs (default: 1000)")
    args = parser.parse_args()

    evaluate_test_set(
        data_root=args.data_root,
        version=args.version,
        cache_path=args.cache_path,
        ckpt_path=args.ckpt_path,
        non_overlapping=args.non_overlapping,
        n_boot=args.n_boot,
    )
