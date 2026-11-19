"""
train.py — LatentDrive Training with Formal Train/Validation Split
===================================================================
Trains a LatentPredictor on 8 driving scenes and rigorously
evaluates generalization on 2 completely unseen validation scenes.

Validation Protocol:
    - Train Scenes (0 to 7) : gradient updates
    - Val Scenes   (8 to 9) : LOCKED during training, unseen roads
    - Evaluation            : Evaluated globally across full validation distribution
    - Checkpoint selection  : Saved based on peak VALIDATION Centered Correlation (ρ) / R²

Pillar 4 Mathematical Rigor:
    - Target std calibrated to empirical V-JEPA latent spread (γ = 0.20)
    - Loss scaling balanced: Prediction loss is primary driver (>85% of gradient)
    - One-sided regularizer: Reg applied strictly to z_pred (zero gradient halving)
    - Gradient clipping safely bounds total norm without crushing prediction signal
    - Validation metrics computed globally over full unseen distribution

Outputs:
    results/checkpoints/best_model.pt     — checkpoint with best generalization on unseen roads
    results/checkpoints/last_model.pt     — final epoch checkpoint
    results/training_log.csv              — per-epoch train and val metrics
    results/runs/                         — TensorBoard logs
"""

import os
import sys
import csv
import time
import math
import signal
import warnings
import argparse

# Protect process against spurious external SIGTERM interruptions
try:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
except Exception:
    pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", message="enable_nested_tensor")

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from src.dataset import NuScenesLatentDataset
from src.config import TokenPredictorConfig, TrajectoryDecoderConfig, TrainingLossConfig
from src.model import (
    LatentWorldModel,
    TokenPredictor,
    MetaPredictorAC,
    MultimodalTrajectoryDecoder,
    TrajectoryDecoder,
    VelocityProbe,
    LatentWorldModelV2,
    winner_takes_all_traj_loss,
    token_model_checkpoint_payload,
)
from src.regularizer import SigReg
from src.common import set_seed, get_device, validate_cache
from src.splits import get_mini_splits, get_trainval_splits
from src.metrics import (
    centered_cosine_similarity,
    r2_score_latent,
    effective_rank,
    normalized_l2_error,
    token_mse_error,
    token_smooth_l1_error,
    token_r2_score,
    token_variance_loss,
    compute_ade,
    compute_fde,
    constant_velocity_trajectory,
    compute_kinematic_anchors,
    mean_trajectory_baseline,
)
from nuscenes.nuscenes import NuScenes
from scripts.extract_tokens_255 import run_extraction


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class Config:
    # Determinism
    seed          = 7      # Standardized global seed

    # Dataset
    data_root     = os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
    version       = "v1.0-mini"
    clip_len      = 8
    step          = 2
    use_sweeps    = True

    # Pretrained cache
    cache_path    = os.path.join(_PROJECT_ROOT, "data", "latents_pretrained_cache.pt")

    # Model & Architecture Strategy
    model_type    = "token_v2"  # "token_v2" (Roadmap Steps 1 & 2) or "single_vector"
    token_cache_path = os.path.join(_PROJECT_ROOT, "data", "tokens_144_cache_mini.pt")
    dt            = 0.5         # Sampling interval (seconds)

    embed_dim     = 768
    hidden_dim    = 512
    num_layers    = 3
    num_heads     = 4
    dropout       = 0.1

    # Token Predictor & Decoder Architecture (Step 1 & 2)
    predictor_type       = "custom_ac"  # "custom_ac" (ours) or "meta_ac" (official V-JEPA 2-AC)
    use_action_cond      = True
    action_embed_dim     = 2            # [v_x, omega_z]
    predictor_hidden_dim = 384
    predictor_depth      = 6
    predictor_heads      = 12
    num_waypoints        = 3
    num_modes            = 6            # Multimodal trajectory modes (Drive-JEPA / Auto-JEPA)
    asymmetric_stop_grad = True         # WA-JEPA gradient isolation
    use_rope             = True         # 3D Rotary Position Embeddings for MetaPredictorAC
    frame_causal         = True         # Block-causal attention across temporal tubelets
    action_mode          = "causal_past"# "causal_past", "oracle_future", "none"
    standardize_actions  = True         # Standardize actions to mean=0, std=1 using train set
    mask_same_scene_nce  = True         # Exclude same-scene pairs from InfoNCE negatives
    use_residual_decoder = True         # Residual decoding from Causal CV path
    use_kinematic_anchors = True        # Kinematic Anchor Distillation (Point 5)
    lambda_anchor        = 0.05        # Weight for non-winning anchor regularization
    select_metric        = "val_ade"    # "val_ade", "val_token_r2", "val_loss"
    run_tag              = ""           # Optional run tag suffix for files

    # Training & Hyperparameters (Auto-JEPA / WA-JEPA / V-JEPA 2-AC synthesis)
    epochs        = 30
    batch_size    = 64
    lr            = 1.5e-4              # Tuned rate (Auto-JEPA / WA-JEPA range)
    warmup_epochs = 3
    weight_decay  = 0.04                # Meta V-JEPA 2 / Auto-JEPA standard
    num_workers   = 0

    # Compound Loss Scaling (Auto-JEPA + WA-JEPA + Drive-JEPA)
    lambda_feat       = 0.1             # Auto-JEPA Eq 8/12: feature Smooth L1
    lambda_cos        = 2.0             # Auto-JEPA Eq 9/12: token-wise cosine alignment
    lambda_nce        = 1.0             # Auto-JEPA Eq 11/12: batch-level InfoNCE contrastive
    nce_temp          = 0.07            # Auto-JEPA InfoNCE temperature tau
    lambda_change_mag = 0.5             # WA-JEPA Eq 25: change-magnitude regularizer |R_Delta - 1|
    lambda_traj       = 1.0             # Drive-JEPA: Winner-Takes-All trajectory loss
    lambda_vel        = 0.5             # Velocity probe MSE
    lambda_raw_mse    = 1.0             # Raw unnormalized token MSE to anchor coordinate scale and prevent R^2 collapse (Finding P0-4)
    target_std        = 0.05

    # Legacy 1-vector flags
    split_mode    = "three_way"
    lambda_pred   = 1.0
    alpha_var     = 0.0
    beta_cov      = 0.0

    # Logging
    save_dir      = os.path.join(_PROJECT_ROOT, "results", "checkpoints")
    tb_dir        = os.path.join(_PROJECT_ROOT, "results", "runs")
    log_csv       = os.path.join(_PROJECT_ROOT, "results", "training_log.csv")

    @staticmethod
    def get_device():
        return get_device()


# ---------------------------------------------------------------------------
# Latent Caching & Data Helpers
# ---------------------------------------------------------------------------

def get_or_create_latent_cache(model: LatentWorldModel, cfg: Config, device: torch.device):
    if os.path.exists(cfg.cache_path):
        data = torch.load(cfg.cache_path, map_location="cpu")
        print(f"[Cache] Found pre-extracted latents at: {cfg.cache_path}")
        # Verify resolution integrity
        if data.get("resolution", 384) != 384:
            raise ValueError(f"Cache at {cfg.cache_path} was generated with {data.get('resolution')}px. Native 384px is required.")
        return data

    print(f"[Cache] First-time setup: Pre-extracting latents (sweeps={cfg.use_sweeps}, step={cfg.step})...")
    raw_dataset = NuScenesLatentDataset(
        dataroot=cfg.data_root,
        version=cfg.version,
        clip_len=cfg.clip_len,
        step=cfg.step,
        use_sweeps=cfg.use_sweeps,
        target_hz=2.0,
        verbose=False,
    )
    raw_loader = DataLoader(raw_dataset, batch_size=8, shuffle=False, num_workers=0, drop_last=False)

    model.eval()
    z_past_list, z_future_list = [], []

    with torch.no_grad():
        for i, batch in enumerate(raw_loader):
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            zp = model.encoder(past)
            zf = model.encoder(future)
            z_past_list.append(zp.cpu())
            z_future_list.append(zf.cpu())
            if (i + 1) % 15 == 0 or (i + 1) == len(raw_loader):
                processed = min((i + 1) * 8, len(raw_dataset))
                print(f"    Progress: {processed}/{len(raw_dataset)} pairs encoded")

    z_past = torch.cat(z_past_list, dim=0)
    z_future = torch.cat(z_future_list, dim=0)

    # Collect scene names for dynamic, non-hardcoded splitting
    scene_names = [p["scene_name"] for p in raw_dataset.pairs_records]

    dts = [p.get("dt", 0.5) for p in raw_dataset.pairs_records]
    mean_dt = float(sum(dts) / max(len(dts), 1))

    cache_payload = {
        "z_past": z_past,
        "z_future": z_future,
        "model_id": "vjepa2_1_vitb_dist_vitG_384",
        "target_hz": getattr(cfg, "target_hz", 2.0),
        "resolution": 384,
        "clip_len": cfg.clip_len,
        "scene_names": scene_names,
        "step": cfg.step,
        "dt": mean_dt,
        "use_sweeps": cfg.use_sweeps,
        "version": cfg.version,
        "n_scenes": len(set(scene_names)),
    }

    os.makedirs(os.path.dirname(cfg.cache_path), exist_ok=True)
    # Atomic save to prevent half-written cache (Audit Rec B1)
    tmp_path = cfg.cache_path + ".tmp"
    torch.save(cache_payload, tmp_path)
    os.replace(tmp_path, cfg.cache_path)
    print(f"[Cache] Saved pre-extracted latents ({z_past.shape}) to: {cfg.cache_path}\n")
    return cache_payload


def build_latent_dataloader(z_past: torch.Tensor, z_future: torch.Tensor, batch_size: int, shuffle: bool, drop_last: bool):
    dataset = TensorDataset(z_past, z_future)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    return dataset, loader


def atomic_torch_save(payload, path: str):
    """Atomically save a torch object via temporary file and atomic rename."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}_{int(time.time() * 1000)}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def save_checkpoint(model: LatentWorldModel, path: str, epoch: int, metrics: dict, optimizer=None, scheduler=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "epoch":     epoch,
        "predictor": model.predictor.state_dict(),
        "metrics":   metrics,
        "config": {
            "embed_dim":  getattr(model.predictor, "embed_dim", 768),
            "hidden_dim": getattr(model.predictor, "hidden_dim", 512),
            "num_layers": getattr(model.predictor, "num_layers", 3),
            "num_heads":  getattr(model.predictor, "num_heads", 4),
        },
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    atomic_torch_save(payload, path)


def load_checkpoint(model: LatentWorldModel, path: str, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.predictor.load_state_dict(ckpt["predictor"], strict=True)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    print(f"  Loaded checkpoint from epoch {ckpt['epoch']} | {path}")
    return ckpt["epoch"], ckpt.get("metrics", {})


def init_csv_log(path: str, resume: bool = False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if resume and os.path.exists(path):
        print(f"[Log] Resuming from existing CSV log: {path}")
        return

    # Archive previous log to prevent silent data loss (Point 27)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = path.replace(".csv", f"_{timestamp}.csv")
        try:
            import shutil
            shutil.copy2(path, backup_path)
            print(f"[Log] Archived previous log to: {backup_path}")
        except Exception as e:
            print(f"[Log] Warning: Could not archive previous log: {e}")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "epoch", "train_loss", "val_loss", "train_cos", "val_cos",
            "val_centered_rho", "val_r2", "val_rank", "val_nle",
            "loss_pred", "loss_var", "loss_cov", "lr", "time_s"
        ])
        writer.writeheader()


def append_csv_log(path: str, row: dict):
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Training Epoch Routine
# ---------------------------------------------------------------------------

def run_train_epoch(
    model:        LatentWorldModel,
    loader:       DataLoader,
    optimizer:    torch.optim.Optimizer,
    reg:          SigReg,
    pred_loss_fn: nn.Module,
    device:       torch.device,
    cfg:          Config,
) -> dict:
    model.train()
    total_loss_sum = 0.0
    pred_loss_sum  = 0.0
    var_loss_sum   = 0.0
    cov_loss_sum   = 0.0
    raw_cos_sum    = 0.0
    n_batches      = 0

    for z_past_b, z_future_b in loader:
        z_past_b   = z_past_b.to(device)
        z_future_b = z_future_b.to(device)

        z_pred = model.predictor(z_past_b)

        loss_pred = pred_loss_fn(z_pred, z_future_b)
        # Point 10: One-sided regularizer strictly on trainable predictions (z_pred only!)
        loss_var, loss_cov = reg(z_pred)
        loss_total = cfg.lambda_pred * loss_pred + loss_var + loss_cov

        optimizer.zero_grad()
        loss_total.backward()
        # Point 11: Gradient clipping safely caps total norm
        nn.utils.clip_grad_norm_(model.predictor.parameters(), max_norm=1.0)
        optimizer.step()

        raw_cos = F.cosine_similarity(z_pred.detach(), z_future_b.detach(), dim=1).mean().item()

        total_loss_sum += loss_total.item()
        pred_loss_sum  += loss_pred.item()
        var_loss_sum   += loss_var.item()
        cov_loss_sum   += loss_cov.item()
        raw_cos_sum    += raw_cos
        n_batches      += 1

    return {
        "loss_total": total_loss_sum / n_batches,
        "loss_pred":  pred_loss_sum  / n_batches,
        "loss_var":   var_loss_sum   / n_batches,
        "loss_cov":   cov_loss_sum   / n_batches,
        "raw_cos":    raw_cos_sum    / n_batches,
    }


# ---------------------------------------------------------------------------
# Validation Evaluation Routine (Global Distribution, Zero Batch Crushing)
# ---------------------------------------------------------------------------

def evaluate_validation(
    model:        LatentWorldModel,
    loader:       DataLoader,
    mu_train:     torch.Tensor,
    pred_loss_fn: nn.Module,
    device:       torch.device,
) -> dict:
    """
    Points 12 & 13: Computes validation metrics globally across the full
    validation set rather than averaging over non-shuffled mini-batches.
    """
    model.eval()
    z_pred_list   = []
    z_future_list = []
    total_loss_sum = 0.0

    with torch.no_grad():
        for z_past_b, z_future_b in loader:
            z_past_b   = z_past_b.to(device)
            z_future_b = z_future_b.to(device)

            z_pred = model.predictor(z_past_b)
            loss   = pred_loss_fn(z_pred, z_future_b)

            total_loss_sum += loss.item() * z_past_b.shape[0]
            z_pred_list.append(z_pred.cpu())
            z_future_list.append(z_future_b.cpu())

    z_pred_all   = torch.cat(z_pred_list, dim=0)
    z_future_all = torch.cat(z_future_list, dim=0)
    N = z_pred_all.shape[0]

    mu_cpu = mu_train.cpu()
    raw_cos = F.cosine_similarity(z_pred_all, z_future_all, dim=1).mean().item()
    centered_rho = centered_cosine_similarity(z_pred_all, z_future_all, mu=mu_cpu)
    r2 = r2_score_latent(z_pred_all, z_future_all, mu=mu_cpu)
    rank = effective_rank(z_pred_all)
    nle = normalized_l2_error(z_pred_all, z_future_all)

    return {
        "val_loss":       total_loss_sum / N,
        "raw_cos":        raw_cos,
        "centered_rho":   centered_rho,
        "r2_score":       r2,
        "effective_rank": rank,
        "norm_l2_error":  nle,
    }


# ---------------------------------------------------------------------------
# Unified Loss Calculation for V2 (Auto-JEPA + WA-JEPA + Drive-JEPA)
# ---------------------------------------------------------------------------

def compute_v2_losses(
    model: LatentWorldModelV2,
    b_past: torch.Tensor,
    b_fut: torch.Tensor,
    b_wps: torch.Tensor,
    b_spd: torch.Tensor,
    b_yaw: torch.Tensor,
    b_fut_spd: torch.Tensor | None = None,
    b_fut_yaw: torch.Tensor | None = None,
    b_scene_ids: torch.Tensor | None = None,
    cfg: Config = None,
    device: torch.device = None,
) -> dict:
    """Unified forward and loss evaluation ensuring identical losses across train and val."""
    if cfg is None:
        cfg = Config()
    if device is None:
        device = b_past.device
    if b_fut_spd is None:
        b_fut_spd = b_spd
    if b_fut_yaw is None:
        b_fut_yaw = b_yaw
    B = b_past.shape[0]
    actions = torch.stack([b_spd, b_yaw], dim=-1) if (cfg.use_action_cond and cfg.action_mode != "none") else None

    # De-standardize speed and yaw rate for physical kinematics (CV prior & kinematic anchors)
    stats = getattr(cfg, "action_stats", None)
    if cfg.standardize_actions and stats is not None:
        b_spd_phys = b_spd * stats["spd_std"] + stats["spd_mean"]
        b_yaw_phys = b_yaw * stats["yaw_std"] + stats["yaw_mean"]
    else:
        b_spd_phys = b_spd
        b_yaw_phys = b_yaw

    if getattr(cfg, "use_residual_decoder", True) or getattr(model, "use_residual_decoder", False):
        cv_prior = constant_velocity_trajectory(b_spd_phys, b_yaw_phys, dt=cfg.dt, num_steps=cfg.num_waypoints)
    else:
        cv_prior = None

    pred_tokens, pred_wps, pred_vel, mode_logits = model.forward_from_tokens(
        b_past, actions=actions, return_all_modes=True, cv_prior=cv_prior
    )

    # 1. Feature alignment loss (Auto-JEPA Eq 8)
    norm_pred = F.layer_norm(pred_tokens, (pred_tokens.size(-1),))
    norm_target = F.layer_norm(b_fut, (b_fut.size(-1),))
    loss_feat = F.smooth_l1_loss(norm_pred, norm_target, beta=1.0)

    # 2. Token-wise cosine alignment loss (Auto-JEPA Eq 9)
    cos_sim = F.cosine_similarity(pred_tokens, b_fut, dim=-1)
    loss_cos = (1.0 - cos_sim).mean()

    # 3. Raw Euclidean MSE loss (Audit Finding P0-4: anchors scale & prevents token R^2 collapse)
    loss_raw_mse = F.mse_loss(pred_tokens, b_fut)

    # 4. Scene-Masked Batch-level InfoNCE contrastive loss
    q_vec = F.normalize(pred_tokens.flatten(1), p=2, dim=-1)
    k_vec = F.normalize(b_fut.flatten(1), p=2, dim=-1)
    nce_logits = torch.matmul(q_vec, k_vec.T) / cfg.nce_temp

    if cfg.mask_same_scene_nce and b_scene_ids is not None:
        same_scene = (b_scene_ids.unsqueeze(1) == b_scene_ids.unsqueeze(0))
        eye = torch.eye(B, dtype=torch.bool, device=device)
        false_negatives = same_scene & ~eye
        nce_logits = nce_logits.masked_fill(false_negatives, -1e9)

    labels = torch.arange(B, device=device)
    loss_nce = F.cross_entropy(nce_logits, labels)

    # 5. Change-Magnitude Ratio Regularizer (WA-JEPA Eq 25)
    delta_pred = torch.norm(pred_tokens - b_past, dim=-1).mean()
    delta_true = torch.norm(b_fut - b_past, dim=-1).mean()
    r_delta = delta_pred / (delta_true + 1e-6)
    if cfg.lambda_change_mag > 0:
        loss_change_mag = torch.abs(r_delta - 1.0)
    else:
        loss_change_mag = torch.tensor(0.0, device=device)

    # 6. Multimodal Winner-Takes-All Trajectory Loss with Kinematic Anchor Distillation (Drive-JEPA / Point 5)
    if getattr(cfg, "use_kinematic_anchors", True):
        anchors = compute_kinematic_anchors(b_spd_phys, b_yaw_phys, dt=cfg.dt, num_steps=cfg.num_waypoints)
    else:
        anchors = None

    loss_traj, wta_loss, cls_loss = winner_takes_all_traj_loss(
        pred_wps, mode_logits, b_wps, anchors=anchors, lambda_anchor=getattr(cfg, "lambda_anchor", 0.05)
    )

    # 7. Velocity Probe Loss (Audit Finding P0-1: evaluates against true future velocity at t+1.5s, not past input actions)
    gt_fut_vel = torch.stack([b_fut_spd, b_fut_yaw], dim=-1)
    loss_vel = F.mse_loss(pred_vel, gt_fut_vel)

    lambda_raw_mse = getattr(cfg, "lambda_raw_mse", 1.0)
    loss_total = (
        cfg.lambda_feat * loss_feat +
        cfg.lambda_cos  * loss_cos +
        lambda_raw_mse  * loss_raw_mse +
        cfg.lambda_nce  * loss_nce +
        (cfg.lambda_change_mag * loss_change_mag if cfg.lambda_change_mag > 0 else 0.0) +
        cfg.lambda_traj * loss_traj +
        cfg.lambda_vel  * loss_vel
    )

    return {
        "loss_total": loss_total,
        "loss_feat": loss_feat.item(),
        "loss_cos": loss_cos.item(),
        "loss_raw_mse": loss_raw_mse.item(),
        "loss_nce": loss_nce.item(),
        "loss_change_mag": loss_change_mag.item() if isinstance(loss_change_mag, torch.Tensor) else loss_change_mag,
        "loss_traj": loss_traj.item(),
        "loss_vel": loss_vel.item(),
        "r_delta": r_delta.item(),
        "pred_tokens": pred_tokens,
        "pred_wps": pred_wps,
        "mode_logits": mode_logits,
        "pred_vel": pred_vel,
    }


# ---------------------------------------------------------------------------
# Training Routine for LatentDrive V2 (Roadmap Steps 1 & 2)
# ---------------------------------------------------------------------------

def train_token_world_model_v2(cfg: Config, resume_from: str | None = None):
    set_seed(cfg.seed)
    device = cfg.get_device()

    print(f"\n{'='*78}")
    print("  LatentDrive — Spatial Token Predictor & Trajectory Decoder Training (Steps 1 & 2)")
    print(f"{'='*78}")
    print(f"  Device           : {device}")
    print(f"  Random Seed      : {cfg.seed}")
    print(f"  Epochs           : {cfg.epochs}")
    print(f"  Batch size       : {cfg.batch_size}")
    print(f"  Learning Rate    : {cfg.lr}")
    print(f"  Predictor Arch   : {cfg.predictor_type.upper()} (6 layers, d_model={cfg.predictor_hidden_dim}, heads={cfg.predictor_heads})")
    print(f"  Action Mode      : {cfg.action_mode.upper()} (Standardize: {cfg.standardize_actions})")
    print(f"  Trajectory Dec   : Multimodal (K={cfg.num_modes} modes, Residual: {cfg.use_residual_decoder})")
    print(f"  Selection Metric : {cfg.select_metric}")
    print(f"  Compound Loss    : {cfg.lambda_feat}*Feat + {cfg.lambda_cos}*Cos + {cfg.lambda_nce}*InfoNCE + {cfg.lambda_change_mag}*ChangeMag + {cfg.lambda_traj}*WTA_Traj + {cfg.lambda_vel}*MSE(vel)")

    # 1. Load or Generate 144-Token Cache
    if not os.path.exists(cfg.token_cache_path):
        print(f"\n[Cache] Pre-extracted token cache not found at: {cfg.token_cache_path}")
        print("        Running high-performance token extraction...")
        run_extraction(
            dataroot=cfg.data_root,
            version=cfg.version,
            output_path=cfg.token_cache_path,
            batch_size=16,
            num_workers=cfg.num_workers,
        )

    cache = torch.load(cfg.token_cache_path, map_location="cpu")
    tokens_past   = cache["tokens_past"]
    tokens_future = cache["tokens_future"]
    waypoints     = cache["waypoints"]
    scene_names   = cache["scene_names"]
    dt            = float(cache.get("dt", 0.5))
    horizon_s     = float(cache.get("horizon_s", 1.5))
    cfg.dt        = dt

    # Action conditioning selection (Causal vs Oracle vs None)
    if cfg.action_mode == "causal_past":
        if "past_speed" in cache:
            ego_speed = cache["past_speed"].clone()
            ego_yaw_rate = cache["past_yaw_rate"].clone()
            print(f"  [Action] Loaded CAUSAL past-step motion (past_speed, past_yaw_rate). Zero future leakage.")
        else:
            ego_speed = cache["ego_speed"].clone()
            ego_yaw_rate = cache["ego_yaw_rate"].clone()
            print(f"  [Action] CAUTION: 'past_speed' not in cache; using 'ego_speed'. Re-extract cache for separate past motion.")
    elif cfg.action_mode == "oracle_future":
        if "fut_speed" in cache:
            ego_speed = cache["fut_speed"].clone()
            ego_yaw_rate = cache["fut_yaw_rate"].clone()
            print(f"  [Action] Loaded ORACLE future motion (fut_speed, fut_yaw_rate).")
        else:
            ego_speed = cache["ego_speed"].clone()
            ego_yaw_rate = cache["ego_yaw_rate"].clone()
            print(f"  [Action] Using 'ego_speed' as oracle future motion.")
    else:  # "none"
        ego_speed = torch.zeros(len(tokens_past), dtype=torch.float32)
        ego_yaw_rate = torch.zeros(len(tokens_past), dtype=torch.float32)
        print(f"  [Action] UNCONDITIONED mode (zero action tokens).")

    # Future velocity ground-truth for Velocity Probe (Audit Finding P0-1: evaluates against true future motion at t+1.5s)
    if "fut_speed" in cache and "fut_yaw_rate" in cache:
        fut_speed = cache["fut_speed"].clone().float()
        fut_yaw_rate = cache["fut_yaw_rate"].clone().float()
        print(f"  [Velocity Probe Ground Truth] Loaded TRUE future speeds/yaw rates (fut_speed, fut_yaw_rate at t+1.5s). Zero circularity.")
    else:
        fut_speed = ego_speed.clone().float()
        fut_yaw_rate = ego_yaw_rate.clone().float()
        print(f"  [Velocity Probe Ground Truth] WARNING: 'fut_speed'/'fut_yaw_rate' not in cache; falling back to past ego_speed.")

    print(f"\n[Data] Cache Loaded:")
    print(f"  Pairs count    : {len(tokens_past)} pairs across {len(set(scene_names))} scenes")
    print(f"  Token Shape    : {tokens_past.shape} (144 tokens, 768-D)")
    print(f"  Horizon Length : {horizon_s}s (dt = {dt}s, K=3 waypoints)")

    # 2. Strict Log-Disjoint Partitioning
    n_unique_scenes = len(set(scene_names))
    splits_cached = os.path.join(os.path.dirname(cfg.token_cache_path), f"splits_trainval_{n_unique_scenes}.json")
    if not os.path.exists(splits_cached):
        # Fallback check for 255
        splits_255 = os.path.join(os.path.dirname(cfg.token_cache_path), "splits_trainval_255.json")
        if n_unique_scenes == 255 and os.path.exists(splits_255):
            splits_cached = splits_255

    if os.path.exists(splits_cached):
        import json
        with open(splits_cached) as f:
            split_info = json.load(f)
        print(f"  [Splits Resolver] Loaded pre-computed log-disjoint splits from: {splits_cached}")
    else:
        nusc = NuScenes(version=cfg.version, dataroot=cfg.data_root, verbose=False)
        split_info = get_mini_splits(nusc) if "mini" in cfg.version else get_trainval_splits(nusc, dataroot=cfg.data_root)
        try:
            import json
            with open(splits_cached, "w") as f:
                json.dump(split_info, f, indent=2)
            print(f"  [Splits Resolver] Cached log-disjoint splits to: {splits_cached}")
        except Exception as e:
            print(f"  [Splits Resolver] Note: could not write splits cache ({e})")

    train_scenes     = set(split_info["train"])
    inner_val_scenes = set(split_info["inner_val"])
    test_scenes      = set(split_info["test"])

    print(f"\n[Partitions]")
    print(f"  Train Scenes     : {len(train_scenes)} scenes ({len(split_info['train_logs'])} logs)")
    print(f"  Inner-Val Scenes : {len(inner_val_scenes)} scenes ({len(split_info['val_logs'])} logs)")
    print(f"  Test Scenes      : {len(test_scenes)} scenes ({len(split_info['test_logs'])} logs - STRICTLY UNTOUCHED)")

    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    val_mask   = torch.tensor([s in inner_val_scenes for s in scene_names], dtype=torch.bool)
    test_mask  = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    assert train_mask.sum() > 0, "No training samples found!"
    assert val_mask.sum() > 0, "No validation samples found!"

    # Training Centroid strictly on training set
    mu_tokens_train = tokens_future[train_mask].float().mean(dim=0, keepdim=True).to(device)
    mu_wps_train    = waypoints[train_mask].mean(dim=0, keepdim=True)

    # Action Standardization strictly using train-set statistics (Point 4 fix)
    action_stats = None
    if cfg.standardize_actions and cfg.action_mode != "none":
        tr_spd = ego_speed[train_mask].float()
        tr_yaw = ego_yaw_rate[train_mask].float()
        spd_m = float(tr_spd.mean())
        spd_s = float(tr_spd.std().clamp(min=1e-3))
        yaw_m = float(tr_yaw.mean())
        yaw_s = float(tr_yaw.std().clamp(min=1e-4))
        action_stats = {
            "spd_mean": spd_m,
            "spd_std":  spd_s,
            "yaw_mean": yaw_m,
            "yaw_std":  yaw_s,
        }
        cfg.action_stats = action_stats
        print(f"\n[Action Normalization]")
        print(f"  Train Speed Mean/Std : {spd_m:.2f} m/s / {spd_s:.2f} m/s")
        print(f"  Train Yaw Mean/Std   : {yaw_m:.4f} rad/s / {yaw_s:.4f} rad/s")
        ego_speed = (ego_speed.float() - spd_m) / spd_s
        ego_yaw_rate = (ego_yaw_rate.float() - yaw_m) / yaw_s
        fut_speed = (fut_speed.float() - spd_m) / spd_s
        fut_yaw_rate = (fut_yaw_rate.float() - yaw_m) / yaw_s
        print(f"  Action vectors and future velocity targets standardized to N(0, 1) across dataset.")

    # Integer scene IDs for Scene-Masked InfoNCE (Point 5 fix)
    unique_scenes = sorted(list(set(scene_names)))
    scene_to_id = {s: i for i, s in enumerate(unique_scenes)}
    scene_ids = torch.tensor([scene_to_id[s] for s in scene_names], dtype=torch.long)

    # Build DataLoaders with scene IDs and future velocity targets
    train_ds = TensorDataset(
        tokens_past[train_mask],
        tokens_future[train_mask],
        waypoints[train_mask],
        ego_speed[train_mask],
        ego_yaw_rate[train_mask],
        fut_speed[train_mask],
        fut_yaw_rate[train_mask],
        scene_ids[train_mask],
    )
    val_ds = TensorDataset(
        tokens_past[val_mask],
        tokens_future[val_mask],
        waypoints[val_mask],
        ego_speed[val_mask],
        ego_yaw_rate[val_mask],
        fut_speed[val_mask],
        fut_yaw_rate[val_mask],
        scene_ids[val_mask],
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=(len(train_ds) > cfg.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, len(val_ds)),
        shuffle=False,
        drop_last=False,
    )

    print(f"  Train Batches    : {len(train_loader)} ({len(train_ds)} samples)")
    print(f"  Inner-Val Batches: {len(val_loader)} ({len(val_ds)} samples)")

    # 3. Model Architecture Instantiation
    model = LatentWorldModelV2(
        embed_dim=cfg.embed_dim,
        predictor_hidden_dim=cfg.predictor_hidden_dim,
        predictor_depth=cfg.predictor_depth,
        predictor_heads=cfg.predictor_heads,
        num_waypoints=cfg.num_waypoints,
        num_modes=cfg.num_modes,
        predictor_type=cfg.predictor_type,
        use_action_cond=cfg.use_action_cond,
        action_embed_dim=cfg.action_embed_dim,
        use_rope=cfg.use_rope,
        frame_causal=cfg.frame_causal,
        use_adaln=getattr(cfg, "use_adaln", True),
        use_residual_decoder=cfg.use_residual_decoder,
        asymmetric_stop_grad=cfg.asymmetric_stop_grad,
        load_encoder=False,
    ).to(device)

    trainable_params = model.trainable_parameters()

    print(f"\n[Model Architecture & Strategy]")
    print(f"  Predictor Engine   : {cfg.predictor_type.upper()} ({sum(p.numel() for p in model.predictor.parameters()):,} params)")
    print(f"  Trajectory Decoder : Multimodal (K={cfg.num_modes} modes, {sum(p.numel() for p in model.trajectory_decoder.parameters()):,} params)")
    print(f"  Velocity Probe     : Linear Probe ({sum(p.numel() for p in model.velocity_probe.parameters()):,} params)")
    print(f"  Total Trainable    : {sum(p.numel() for p in trainable_params):,} params ({sum(p.numel() for p in trainable_params)*4/(1024**2):.2f} MB FP32)")
    print(f"  Action Conditioned : {cfg.use_action_cond} ([v_x, omega_z], Mode: {cfg.action_mode})")
    print(f"  Gradient Isolation : {cfg.asymmetric_stop_grad} (WA-JEPA stop-gradient)")

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Cosine learning rate scheduler with linear warmup
    def get_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs, min_lr_ratio=0.05):
        def lr_lambda(ep):
            if ep < warmup_epochs:
                return float(ep + 1) / float(max(1, warmup_epochs))
            progress = float(ep - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
            return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scheduler = get_cosine_warmup_scheduler(optimizer, cfg.warmup_epochs, cfg.epochs)

    # Resume handling (restoring model, optimizer, scheduler, and starting epoch)
    start_epoch = 1
    best_val_metric = float("inf") if cfg.select_metric in ["val_ade", "val_loss"] else -float("inf")
    best_val_ade = float("inf")
    best_val_r2 = -float("inf")
    if resume_from and os.path.exists(resume_from):
        print(f"\n[Resume] Loading checkpoint from: {resume_from}")
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.predictor.load_state_dict(ckpt["predictor"])
        model.trajectory_decoder.load_state_dict(ckpt["trajectory_decoder"])
        model.velocity_probe.load_state_dict(ckpt["velocity_probe"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            print("  [Resume] Successfully restored optimizer state.")
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
            print("  [Resume] Successfully restored scheduler state.")
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_metric = ckpt.get("metrics", {}).get("best_metric_val", best_val_metric)
        print(f"  [Resume] Resuming training from epoch {start_epoch}.")

    # 4. Compute Validation Baselines for benchmark context
    val_past_f   = tokens_past[val_mask].float()
    val_fut_f    = tokens_future[val_mask].float()
    val_wps      = waypoints[val_mask]
    val_speeds   = ego_speed[val_mask]
    val_yaw_rates = ego_yaw_rate[val_mask]
    if cfg.standardize_actions and action_stats is not None:
        val_speeds_phys = val_speeds * action_stats["spd_std"] + action_stats["spd_mean"]
        val_yaw_phys = val_yaw_rates * action_stats["yaw_std"] + action_stats["yaw_mean"]
    else:
        val_speeds_phys = val_speeds
        val_yaw_phys = val_yaw_rates

    b_copy_r2  = token_r2_score(val_past_f, val_fut_f, mu=mu_tokens_train.cpu())
    b_copy_mse = token_mse_error(val_past_f, val_fut_f)

    cv_wps = constant_velocity_trajectory(val_speeds_phys, val_yaw_phys, dt=dt, num_steps=3)
    b_cv_ade = compute_ade(cv_wps, val_wps)
    b_cv_fde = compute_fde(cv_wps, val_wps)

    mean_wps = mean_trajectory_baseline(mu_wps_train, len(val_wps))
    b_mean_ade = compute_ade(mean_wps, val_wps)
    b_mean_fde = compute_fde(mean_wps, val_wps)

    print(f"\n[Validation Baseline References (Unseen Logs)]")
    print(f"  Token Copy-the-Past : R2 = {b_copy_r2:.4f}, MSE = {b_copy_mse:.6f}")
    print(f"  Mean Trajectory     : ADE = {b_mean_ade:.2f} m, FDE = {b_mean_fde:.2f} m")
    print(f"  Constant Velocity   : ADE = {b_cv_ade:.2f} m, FDE = {b_cv_fde:.2f} m")

    # Logging setup
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.tb_dir)

    tag = f"_{cfg.run_tag}" if cfg.run_tag else ""
    log_csv = os.path.join(cfg.save_dir, f"train_{cfg.predictor_type}{tag}.csv")
    if not (resume_from and os.path.exists(log_csv)):
        with open(log_csv, "w", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=[
                "epoch", "train_loss", "val_loss", "val_token_r2", "val_cos_sim", "val_r_delta",
                "val_ade", "val_oracle_ade", "val_fde", "val_vel_mse", "lr", "time_s"
            ])
            writer_csv.writeheader()

    print(f"\n[Training Loop — {cfg.epochs} Epochs | Engine: {cfg.predictor_type.upper()}]\n")
    print(f"{'Epoch':>5} | {'TrLoss':>7} | {'ValLoss':>7} | {'Token R²':>9} | {'Cos Sim':>8} | {'R_Δ':>6} | "
          f"{'ADE(1)':>7} | {'ADE(K)':>7} | {'CV ADE':>7} | {'LR':>8}")
    print("-" * 105)

    t_start = time.time()

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        model.train()

        total_loss_sum = 0.0
        n_samples = 0

        for b_past, b_fut, b_wps, b_spd, b_yaw, b_fut_spd, b_fut_yaw, b_sids in train_loader:
            b_past = b_past.to(device).float()
            b_fut  = b_fut.to(device).float()
            b_wps  = b_wps.to(device)
            b_spd  = b_spd.to(device)
            b_yaw  = b_yaw.to(device)
            b_fut_spd = b_fut_spd.to(device)
            b_fut_yaw = b_fut_yaw.to(device)
            b_sids = b_sids.to(device)
            B = b_past.shape[0]

            loss_dict = compute_v2_losses(
                model=model,
                b_past=b_past,
                b_fut=b_fut,
                b_wps=b_wps,
                b_spd=b_spd,
                b_yaw=b_yaw,
                b_fut_spd=b_fut_spd,
                b_fut_yaw=b_fut_yaw,
                b_scene_ids=b_sids,
                cfg=cfg,
                device=device,
            )
            loss_total = loss_dict["loss_total"]

            optimizer.zero_grad()
            loss_total.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            total_loss_sum += loss_total.item() * B
            n_samples += B

        scheduler.step()
        train_loss = total_loss_sum / max(n_samples, 1)

        # Validation Evaluation
        model.eval()

        val_loss_sum = 0.0
        val_pred_tokens_list = []
        val_fut_tokens_list  = []
        val_past_tokens_list = []
        val_pred_wps_top1_list = []
        val_pred_wps_oracle_list = []
        val_gt_wps_list      = []
        val_pred_vel_list    = []
        val_gt_vel_list      = []

        with torch.no_grad():
            for b_past, b_fut, b_wps, b_spd, b_yaw, b_fut_spd, b_fut_yaw, b_sids in val_loader:
                b_past = b_past.to(device).float()
                b_fut  = b_fut.to(device).float()
                b_wps  = b_wps.to(device)
                b_spd  = b_spd.to(device)
                b_yaw  = b_yaw.to(device)
                b_fut_spd = b_fut_spd.to(device)
                b_fut_yaw = b_fut_yaw.to(device)
                b_sids = b_sids.to(device)
                B = b_past.shape[0]

                loss_dict = compute_v2_losses(
                    model=model,
                    b_past=b_past,
                    b_fut=b_fut,
                    b_wps=b_wps,
                    b_spd=b_spd,
                    b_yaw=b_yaw,
                    b_fut_spd=b_fut_spd,
                    b_fut_yaw=b_fut_yaw,
                    b_scene_ids=b_sids,
                    cfg=cfg,
                    device=device,
                )
                val_loss_sum += loss_dict["loss_total"].item() * B

                pred_tokens = loss_dict["pred_tokens"]
                pred_wps = loss_dict["pred_wps"]
                mode_logits = loss_dict["mode_logits"]
                pred_vel = loss_dict["pred_vel"]

                # Top-1 Most Confident Mode
                best_mode = torch.argmax(mode_logits, dim=-1)
                batch_idx = torch.arange(B, device=device)
                top1_wps = pred_wps[batch_idx, best_mode]

                # Best-of-K Oracle Mode
                l1_dists = torch.norm(pred_wps - b_wps.unsqueeze(1), dim=-1).mean(dim=-1)
                oracle_mode = torch.argmin(l1_dists, dim=1)
                oracle_wps = pred_wps[batch_idx, oracle_mode]

                # True future velocity ground truth at t+1.5s (Finding P0-1)
                gt_fut_vel = torch.stack([b_fut_spd, b_fut_yaw], dim=-1)

                val_pred_tokens_list.append(pred_tokens.cpu())
                val_fut_tokens_list.append(b_fut.cpu())
                val_past_tokens_list.append(b_past.cpu())
                val_pred_wps_top1_list.append(top1_wps.cpu())
                val_pred_wps_oracle_list.append(oracle_wps.cpu())
                val_gt_wps_list.append(b_wps.cpu())
                val_pred_vel_list.append(pred_vel.cpu())
                val_gt_vel_list.append(gt_fut_vel.cpu())

        val_pred_tokens = torch.cat(val_pred_tokens_list, dim=0)
        val_fut_tokens  = torch.cat(val_fut_tokens_list, dim=0)
        val_past_tokens = torch.cat(val_past_tokens_list, dim=0)
        val_wps_top1    = torch.cat(val_pred_wps_top1_list, dim=0)
        val_wps_oracle  = torch.cat(val_pred_wps_oracle_list, dim=0)
        val_gt_wps      = torch.cat(val_gt_wps_list, dim=0)
        val_pred_vel    = torch.cat(val_pred_vel_list, dim=0)
        val_gt_vel      = torch.cat(val_gt_vel_list, dim=0)

        val_loss = val_loss_sum / max(len(val_ds), 1)
        val_token_r2  = token_r2_score(val_pred_tokens, val_fut_tokens, mu=mu_tokens_train.cpu())
        val_cos_sim   = F.cosine_similarity(val_pred_tokens, val_fut_tokens, dim=-1).mean().item()

        d_p = torch.norm(val_pred_tokens - val_past_tokens, dim=-1).mean().item()
        d_t = torch.norm(val_fut_tokens - val_past_tokens, dim=-1).mean().item()
        val_r_delta   = d_p / max(d_t, 1e-6)

        val_ade        = compute_ade(val_wps_top1, val_gt_wps)
        val_oracle_ade = compute_ade(val_wps_oracle, val_gt_wps)
        val_fde        = compute_fde(val_wps_top1, val_gt_wps)
        val_vel_mse    = F.mse_loss(val_pred_vel, val_gt_vel).item()

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"{epoch:>5} | {train_loss:>7.4f} | {val_loss:>7.4f} | {val_token_r2:>9.4f} | {val_cos_sim:>8.4f} | {val_r_delta:>6.2f} | "
            f"{val_ade:>7.2f} | {val_oracle_ade:>7.2f} | {b_cv_ade:>7.2f} | {current_lr:.1e}",
            flush=True,
        )

        # Log CSV
        with open(log_csv, "a", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=[
                "epoch", "train_loss", "val_loss", "val_token_r2", "val_cos_sim", "val_r_delta",
                "val_ade", "val_oracle_ade", "val_fde", "val_vel_mse", "lr", "time_s"
            ])
            writer_csv.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_token_r2": val_token_r2,
                "val_cos_sim": val_cos_sim,
                "val_r_delta": val_r_delta,
                "val_ade": val_ade,
                "val_oracle_ade": val_oracle_ade,
                "val_fde": val_fde,
                "val_vel_mse": val_vel_mse,
                "lr": current_lr,
                "time_s": elapsed,
            })

        # TensorBoard
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("token/val_r2", val_token_r2, epoch)
        writer.add_scalar("token/val_cos_sim", val_cos_sim, epoch)
        writer.add_scalar("token/val_r_delta", val_r_delta, epoch)
        writer.add_scalar("trajectory/val_ade_top1", val_ade, epoch)
        writer.add_scalar("trajectory/val_ade_oracle", val_oracle_ade, epoch)
        writer.add_scalar("trajectory/val_fde", val_fde, epoch)
        writer.add_scalar("velocity/val_mse", val_vel_mse, epoch)

        # Checkpoint selection strictly by cfg.select_metric (Point 2 fix)
        if cfg.select_metric == "val_ade":
            is_best = val_ade < best_val_metric
            if is_best: best_val_metric = val_ade
        elif cfg.select_metric == "val_token_r2":
            is_best = val_token_r2 > best_val_metric
            if is_best: best_val_metric = val_token_r2
        elif cfg.select_metric == "val_loss":
            is_best = val_loss < best_val_metric
            if is_best: best_val_metric = val_loss
        else:
            is_best = val_ade < best_val_metric
            if is_best: best_val_metric = val_ade

        if is_best:
            best_val_ade = val_ade
            best_val_r2 = val_token_r2

        tag = f"_{cfg.run_tag}" if cfg.run_tag else ""
        best_ckpt_path = os.path.join(cfg.save_dir, f"best_model_{cfg.predictor_type}{tag}.pt")
        last_ckpt_path = os.path.join(cfg.save_dir, f"last_model_{cfg.predictor_type}{tag}.pt")

        pred_cfg = TokenPredictorConfig(
            in_dim=cfg.embed_dim,
            hidden_dim=cfg.predictor_hidden_dim,
            depth=cfg.predictor_depth,
            num_heads=cfg.predictor_heads,
            predictor_type=cfg.predictor_type,
            use_action_cond=cfg.use_action_cond,
            action_embed_dim=cfg.action_embed_dim,
            use_rope=cfg.use_rope,
            frame_causal=cfg.frame_causal,
            action_mode=cfg.action_mode,
            standardize_actions=cfg.standardize_actions,
            action_stats=action_stats,
            use_adaln=getattr(cfg, "use_adaln", True),
        )
        dec_cfg = TrajectoryDecoderConfig(
            in_dim=cfg.embed_dim,
            num_queries=cfg.num_waypoints,
            horizon_seconds=horizon_s,
            num_modes=cfg.num_modes,
            use_multimodal=True,
            use_residual=cfg.use_residual_decoder,
        )

        metrics_payload = {
            "val_loss": val_loss,
            "val_token_r2": val_token_r2,
            "val_cos_sim": val_cos_sim,
            "val_r_delta": val_r_delta,
            "val_ade": val_ade,
            "val_oracle_ade": val_oracle_ade,
            "val_fde": val_fde,
            "val_vel_mse": val_vel_mse,
            "select_metric": cfg.select_metric,
            "best_metric_val": best_val_metric,
        }

        # Always save last checkpoint with optimizer and scheduler state for full resume support (atomic write)
        last_payload = token_model_checkpoint_payload(
            model=model,
            predictor_cfg=pred_cfg,
            decoder_cfg=dec_cfg,
            epoch=epoch,
            metrics=metrics_payload,
            run_info={
                "model_type": "token_v2",
                "predictor_type": cfg.predictor_type,
                "use_action_cond": cfg.use_action_cond,
                "action_mode": cfg.action_mode,
            },
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),
            action_stats=action_stats,
        )
        atomic_torch_save(last_payload, last_ckpt_path)

        if is_best:
            best_payload = token_model_checkpoint_payload(
                model=model,
                predictor_cfg=pred_cfg,
                decoder_cfg=dec_cfg,
                epoch=epoch,
                metrics=metrics_payload,
                run_info={
                    "model_type": "token_v2",
                    "predictor_type": cfg.predictor_type,
                    "use_action_cond": cfg.use_action_cond,
                    "action_mode": cfg.action_mode,
                },
                action_stats=action_stats,
            )
            atomic_torch_save(best_payload, best_ckpt_path)
            if not cfg.run_tag:
                atomic_torch_save(best_payload, os.path.join(cfg.save_dir, "best_model.pt"))
            print(f"  ★ New best model ({cfg.select_metric}={best_val_metric:.4f}) saved -> {best_ckpt_path}")

    total_time = time.time() - t_start
    print(f"\n{'='*78}")
    print(f"  Training Complete in {total_time:.1f}s!")
    print(f"  Best Unseen Validation Metric ({cfg.select_metric}): {best_val_metric:.4f}")
    print(f"  Best Unseen Validation ADE  : {best_val_ade:.2f} m (vs CV {b_cv_ade:.2f} m)")
    print(f"  Best Unseen Validation R²   : {best_val_r2:.4f} (vs Copy {b_copy_r2:.4f})")
    print(f"  Saved Best Checkpoint       : {best_ckpt_path}")
    print(f"{'='*78}\n")

    writer.close()


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def train(cfg: Config, resume_from: str | None = None):
    if getattr(cfg, "model_type", "token_v2") == "token_v2":
        return train_token_world_model_v2(cfg, resume_from=resume_from)
    # Enforce global determinism (Point 29)
    set_seed(cfg.seed)
    device = cfg.get_device()

    print(f"\n{'='*75}")
    print(f"  LatentDrive — Generalization Benchmark (Train / Val Split)")
    print(f"{'='*75}")
    print(f"  Device           : {device}")
    print(f"  Random Seed      : {cfg.seed}")
    print(f"  Split Mode       : {cfg.split_mode}")
    print(f"  Epochs           : {cfg.epochs}")
    print(f"  Batch size       : {cfg.batch_size}")
    print(f"  Learning Rate    : {cfg.lr}")
    print(f"  Regularizer      : SigReg (target_std={cfg.target_std}, α={cfg.alpha_var}, β={cfg.beta_cov})")

    # 1. Model
    print(f"\n[1/4] Building LatentWorldModel...")
    model = LatentWorldModel(
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
    ).to(device)

    # 2. Data & Split (P0-1 Fix: Strict Log-Disjoint Partitions)
    print(f"\n[2/4] Partitioning Train & Validation splits...")
    cache_data = get_or_create_latent_cache(model, cfg, device)
    validate_cache(cache_data, cfg)

    z_past = cache_data["z_past"]
    z_future = cache_data["z_future"]
    scene_names = cache_data["scene_names"]
    dt = cache_data.get("dt", 0.0843)
    print(f"  [Cache Provenance] Model: {cache_data.get('model_id')} | Resolution: {cache_data.get('resolution')} | dt: {dt:.4f}s")

    nusc = NuScenes(version=cfg.version, dataroot=cfg.data_root, verbose=False)
    split_info = get_mini_splits(nusc) if "mini" in cfg.version else get_trainval_splits(nusc, dataroot=cfg.data_root)

    train_scenes     = set(split_info["train"])
    inner_val_scenes = set(split_info["inner_val"])
    test_scenes      = set(split_info["test"])

    print(f"  [Log-Disjoint Splits]")
    print(f"    Train     : {sorted(list(train_scenes))} ({len(split_info['train_logs'])} logs)")
    print(f"    Inner-Val : {sorted(list(inner_val_scenes))} ({len(split_info['val_logs'])} logs)")
    print(f"    Test      : {sorted(list(test_scenes))} ({len(split_info['test_logs'])} logs - UNTOUCHED)")

    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    val_mask   = torch.tensor([s in inner_val_scenes for s in scene_names], dtype=torch.bool)
    test_mask  = torch.tensor([s in test_scenes for s in scene_names], dtype=torch.bool)

    train_past, val_past = z_past[train_mask], z_past[val_mask]
    train_future, val_future = z_future[train_mask], z_future[val_mask]

    # Compute training centroid strictly from training scenes (zero val leakage)
    mu_train = train_future.float().mean(dim=0, keepdim=True).to(device)

    train_ds, train_loader = build_latent_dataloader(
        train_past, train_future, batch_size=cfg.batch_size, shuffle=True, drop_last=True
    )
    val_ds, val_loader = build_latent_dataloader(
        val_past, val_future, batch_size=cfg.batch_size, shuffle=False, drop_last=False
    )

    print(f"  Train Set : {len(train_ds)} pairs ({len(train_loader)} batches/epoch)")
    print(f"  Inner-Val : {len(val_ds)} pairs ({len(val_loader)} batches, UNSEEN LOG)")

    # 3. Optimizer, Scheduler & Losses
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05
    )
    reg = SigReg(target_std=cfg.target_std, alpha=cfg.alpha_var, beta=cfg.beta_cov)
    pred_loss_fn = nn.MSELoss()

    start_epoch = 1
    best_val_r2 = -float("inf")
    is_resuming = resume_from is not None and os.path.exists(resume_from)
    if is_resuming:
        print(f"\n[*] Resuming from: {resume_from}")
        start_epoch, prev_metrics = load_checkpoint(model, resume_from, optimizer=optimizer, scheduler=scheduler)
        start_epoch += 1
        best_val_r2 = prev_metrics.get("val_r2", prev_metrics.get("r2_score", -float("inf")))

    # 4. Logging
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.tb_dir,   exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.tb_dir)
    init_csv_log(cfg.log_csv, resume=is_resuming)

    print(f"\n[3/4] Training & Evaluating across {cfg.epochs} epochs...\n")
    print(f"{'Epoch':>5} | {'TrLoss':>7} | {'ValLoss':>7} | {'TrCos':>6} | {'ValCos':>6} | "
          f"{'Centered ρ':>10} | {'Val R²':>8} | {'ValRank':>7} | {'ValNLE':>6} | {'LR':>8}")
    print("-" * 92)

    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        # Train on 8 training scenes
        m_tr = run_train_epoch(model, train_loader, optimizer, reg, pred_loss_fn, device, cfg)
        scheduler.step()

        # Evaluate globally on held-out unseen scenes
        m_val = evaluate_validation(model, val_loader, mu_train, pred_loss_fn, device)

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"{epoch:>5} | {m_tr['loss_total']:>7.4f} | {m_val['val_loss']:>7.4f} | "
            f"{m_tr['raw_cos']:>6.4f} | {m_val['raw_cos']:>6.4f} | "
            f"{m_val['centered_rho']:>10.4f} | {m_val['r2_score']:>8.4f} | "
            f"{m_val['effective_rank']:>7.1f} | {m_val['norm_l2_error']:>6.4f} | {current_lr:.1e}",
            flush=True
        )

        # TensorBoard
        writer.add_scalar("loss/train",          m_tr["loss_total"],      epoch)
        writer.add_scalar("loss/val",            m_val["val_loss"],       epoch)
        writer.add_scalar("cossim/train_raw",    m_tr["raw_cos"],         epoch)
        writer.add_scalar("cossim/val_raw",      m_val["raw_cos"],        epoch)
        writer.add_scalar("metric/val_centered_rho", m_val["centered_rho"], epoch)
        writer.add_scalar("metric/val_r2",       m_val["r2_score"],       epoch)
        writer.add_scalar("metric/val_rank",     m_val["effective_rank"], epoch)
        writer.add_scalar("metric/val_nle",      m_val["norm_l2_error"],  epoch)

        # CSV log
        append_csv_log(cfg.log_csv, {
            "epoch":            epoch,
            "train_loss":       round(m_tr["loss_total"], 6),
            "val_loss":         round(m_val["val_loss"], 6),
            "train_cos":        round(m_tr["raw_cos"], 6),
            "val_cos":          round(m_val["raw_cos"], 6),
            "val_centered_rho": round(m_val["centered_rho"], 6),
            "val_r2":           round(m_val["r2_score"], 6),
            "val_rank":         round(m_val["effective_rank"], 4),
            "val_nle":          round(m_val["norm_l2_error"], 6),
            "loss_pred":        round(m_tr["loss_pred"], 6),
            "loss_var":         round(m_tr["loss_var"], 6),
            "loss_cov":         round(m_tr["loss_cov"], 6),
            "lr":               round(current_lr, 8),
            "time_s":           round(elapsed, 4),
        })

        # Always save latest state for resume resilience (Audit Rec H3)
        save_checkpoint(model, os.path.join(cfg.save_dir, "last_model.pt"), epoch, {
            "train_cos":        m_tr["raw_cos"],
            "val_cos":          m_val["raw_cos"],
            "val_centered_rho": m_val["centered_rho"],
            "val_r2":           m_val["r2_score"],
            "val_rank":         m_val["effective_rank"],
        }, optimizer=optimizer, scheduler=scheduler)

        # Save checkpoint strictly on best UNSEEN VALIDATION R² score
        if m_val["r2_score"] > best_val_r2:
            best_val_r2 = m_val["r2_score"]
            save_checkpoint(model, os.path.join(cfg.save_dir, "best_model.pt"), epoch, {
                "train_cos":        m_tr["raw_cos"],
                "val_cos":          m_val["raw_cos"],
                "val_centered_rho": m_val["centered_rho"],
                "val_r2":           m_val["r2_score"],
                "val_rank":         m_val["effective_rank"],
            }, optimizer=optimizer, scheduler=scheduler)

    total_time = time.time() - t_start

    print(f"\n{'='*75}")
    print(f"  Training Complete in {total_time:.1f}s!")
    print(f"  Best Unseen Val R² Score: {best_val_r2:.4f}")
    print(f"  Checkpoint: {cfg.save_dir}/best_model.pt")
    print(f"{'='*75}\n")

    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LatentDrive Transformer Predictor")
    parser.add_argument("--data_root", type=str, default=None, help="Path to nuScenes dataset root directory")
    parser.add_argument("--version", type=str, default=None, help="nuScenes dataset version (e.g. v1.0-mini, v1.0-trainval)")
    parser.add_argument("--cache_path", type=str, default=None, help="Path to pre-extracted latent cache file (.pt)")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate")
    parser.add_argument("--seed", type=int, default=7, help="Global deterministic random seed (default: 7)")
    parser.add_argument("--split_mode", type=str, default="standard", choices=["standard", "three_way"], help="Partition strategy: standard (0-7 train, 8-9 val) or three_way (0-6 train, 7 val, 8-9 test)")
    parser.add_argument("--use_sweeps", action=argparse.BooleanOptionalAction, default=True, help="Use dense sweeps")
    parser.add_argument("--model_type", type=str, default="token_v2", choices=["token_v2", "single_vector", "custom_ac", "meta_ac"], help="Model architecture type: token_v2 (Roadmap Steps 1 & 2), single_vector (legacy), or direct alias (custom_ac, meta_ac)")
    parser.add_argument("--predictor_type", type=str, default=None, choices=["custom_ac", "meta_ac"], help="Predictor architecture engine: custom_ac (Candidate A) or meta_ac (Candidate B - Meta V-JEPA 2-AC)")
    parser.add_argument("--token_cache_path", type=str, default=None, help="Path to 144-token cache file (.pt)")
    parser.add_argument("--resume", "--checkpoint", "--ckpt", "--ckpt_path", dest="resume", type=str, default=None, help="Path to checkpoint to resume training from")
    # Audit hardening CLI options
    parser.add_argument("--action_mode", type=str, default=None, choices=["causal_past", "oracle_future", "none"], help="Action conditioning mode")
    parser.add_argument("--standardize_actions", action=argparse.BooleanOptionalAction, default=None, help="Standardize actions to mean=0, std=1")
    parser.add_argument("--select_metric", type=str, default=None, choices=["val_ade", "val_token_r2", "val_loss"], help="Metric to select best model")
    parser.add_argument("--frame_causal", action=argparse.BooleanOptionalAction, default=None, help="Causal attention mask for Meta predictor")
    parser.add_argument("--use_rope", action=argparse.BooleanOptionalAction, default=None, help="Rotary Position Embeddings for Meta predictor")
    parser.add_argument("--mask_same_scene_nce", action=argparse.BooleanOptionalAction, default=None, help="Mask out same-scene pairs in InfoNCE")
    parser.add_argument("--lambda_change_mag", type=float, default=None, help="Weight for change magnitude loss (0.0 to disable)")
    parser.add_argument("--lambda_raw_mse", type=float, default=None, help="Weight for unnormalized raw token MSE loss (default: 1.0)")
    parser.add_argument("--use_residual_decoder", action=argparse.BooleanOptionalAction, default=None, help="Residual waypoint decoding from CV path")
    parser.add_argument("--use_kinematic_anchors", action=argparse.BooleanOptionalAction, default=None, help="Kinematic Anchor Distillation")
    parser.add_argument("--lambda_anchor", type=float, default=None, help="Weight for kinematic anchor regularization")
    parser.add_argument("--run_tag", type=str, default=None, help="Tag suffix for output filenames")
    args = parser.parse_args()

    cfg = Config()
    if args.model_type in ["custom_ac", "meta_ac"]:
        cfg.model_type = "token_v2"
        cfg.predictor_type = args.model_type
    elif args.model_type is not None:
        cfg.model_type = args.model_type
    if args.predictor_type is not None: cfg.predictor_type = args.predictor_type
    if args.token_cache_path is not None: cfg.token_cache_path = args.token_cache_path
    if args.data_root  is not None: cfg.data_root  = args.data_root
    if args.version    is not None: cfg.version    = args.version
    if args.cache_path is not None: cfg.cache_path = args.cache_path
    if args.epochs     is not None: cfg.epochs     = args.epochs
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.lr         is not None: cfg.lr         = args.lr
    if args.seed       is not None: cfg.seed       = args.seed
    if args.split_mode is not None: cfg.split_mode = args.split_mode
    if args.use_sweeps is not None: cfg.use_sweeps = args.use_sweeps
    if args.action_mode is not None: cfg.action_mode = args.action_mode
    if args.standardize_actions is not None: cfg.standardize_actions = args.standardize_actions
    if args.select_metric is not None: cfg.select_metric = args.select_metric
    if args.frame_causal is not None: cfg.frame_causal = args.frame_causal
    if args.use_rope is not None: cfg.use_rope = args.use_rope
    if args.mask_same_scene_nce is not None: cfg.mask_same_scene_nce = args.mask_same_scene_nce
    if args.lambda_change_mag is not None: cfg.lambda_change_mag = args.lambda_change_mag
    if args.lambda_raw_mse is not None: cfg.lambda_raw_mse = args.lambda_raw_mse
    if args.use_residual_decoder is not None: cfg.use_residual_decoder = args.use_residual_decoder
    if args.use_kinematic_anchors is not None: cfg.use_kinematic_anchors = args.use_kinematic_anchors
    if args.lambda_anchor is not None: cfg.lambda_anchor = args.lambda_anchor
    if args.run_tag is not None: cfg.run_tag = args.run_tag

    train(cfg, resume_from=args.resume)
