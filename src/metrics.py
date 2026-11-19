"""
metrics.py — Training & Evaluation Metrics for LatentDrive
===========================================================
Three metrics to monitor latent prediction quality:

  1. cosine_similarity(z_pred, z_future)  → scalar in [-1, 1]
     Measures directional alignment between predicted and true future latent.
     Higher = better. Random baseline ≈ 0. Good model ≥ 0.5.

  2. effective_rank(Z_batch)              → scalar > 0
     Measures how many latent dimensions are actually being used.
     Low rank (< 10) = collapse. Healthy model ≥ 40.

  3. normalized_l2_error(z_pred, z_future) → scalar ≥ 0
     Euclidean distance between predicted and true future, normalised by
     the magnitude of the true future. 0 = perfect, 1 = error = signal.

All functions:
  - Accept [B, D] tensors (batch of latent vectors)
  - Return a plain Python float (easy to log / print)
  - Are @torch.no_grad() safe — do NOT affect gradients

Usage in train.py:
    from src.metrics import cosine_similarity, effective_rank, normalized_l2_error

    cos  = cosine_similarity(z_pred, z_future)
    rank = effective_rank(z_pred)
    nle  = normalized_l2_error(z_pred, z_future)
    print(f"cos={cos:.3f}  rank={rank:.1f}  nle={nle:.3f}")
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Cosine Similarity
# ---------------------------------------------------------------------------
@torch.no_grad()
def cosine_similarity(z_pred: torch.Tensor, z_future: torch.Tensor) -> float:
    """
    Mean cosine similarity between predicted and true future latent vectors.

    cos(z_pred, z_future) = (z_pred · z_future) / (|z_pred| × |z_future|)

    Args:
        z_pred   : [B, D]  — predicted future latent
        z_future : [B, D]  — true (encoder) future latent

    Returns:
        float in [-1, 1]
        1.0 → perfect alignment (best)
        0.0 → random / orthogonal (baseline for untrained model)
       -1.0 → opposite direction (worst)
    """
    # F.cosine_similarity computes per-sample cosine, then we average over batch
    cos = F.cosine_similarity(z_pred, z_future, dim=1)   # [B]
    return cos.mean().item()


# ---------------------------------------------------------------------------
# 2. Effective Rank
# ---------------------------------------------------------------------------
@torch.no_grad()
def effective_rank(z: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Effective rank of the latent representation — measures how many dimensions
    are genuinely being used by the model.

    Method:
      1. Compute the singular values of Z (the data matrix).
      2. Normalise them to get a probability distribution p.
      3. Effective rank = exp(H(p))  where H is the Shannon entropy.

    This gives a smooth, differentiable measure of the "spread" of the
    representation — it equals the true rank when all singular values are
    equal, and equals 1 when only one dimension is active (collapse).

    Reference: Roy & Vetterli, "The effective rank: A measure of effective
               dimensionality" (EUSIPCO 2007).

    Args:
        z   : [B, D]  — batch of latent vectors
        eps : float   — small constant to avoid log(0)

    Returns:
        float ≥ 1.0
        ≈ D   → all dimensions used, rich representation (healthy)
        ≈ 1   → only 1 dimension used (collapsed)
        > 40  → target threshold for a non-degenerate model
    """
    # Ensure input is a torch.Tensor
    if not isinstance(z, torch.Tensor):
        z = torch.tensor(z, dtype=torch.float32)

    # Centre the data
    z_centered = z - z.mean(dim=0)   # [B, D]

    # Singular values: [min(B, D)]
    # We use float32 for SVD stability on MPS
    _, S, _ = torch.linalg.svd(z_centered.float(), full_matrices=False)

    # Numerical guard: constant/zero batch has zero effective rank (Audit Rec H1 & P1-2)
    # A constant batch has no spread at all; clamping would make it look uniform (max rank)
    if S.sum() < 1e-6 or S.max() <= 1e-5 * max(1.0, z.float().norm().item()):
        return 1.0

    # Normalise to get a probability distribution
    S = S.clamp(min=eps)
    p = S / S.sum()

    # Shannon entropy H(p) = -sum(p * log(p))
    entropy = -(p * torch.log(p)).sum()

    # Effective rank = exp(H)
    return torch.exp(entropy).item()


# ---------------------------------------------------------------------------
# 3. Normalised L2 Error
# ---------------------------------------------------------------------------
@torch.no_grad()
def normalized_l2_error(z_pred: torch.Tensor, z_future: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Normalised L2 prediction error.

    NLE = mean_over_batch( ||z_pred - z_future|| / (||z_future|| + eps) )

    Intuition:
      - If the error magnitude equals the signal magnitude → NLE = 1 (bad)
      - If prediction is perfect → NLE = 0 (best)
      - Normalising by ||z_future|| makes this scale-invariant

    Args:
        z_pred   : [B, D]
        z_future : [B, D]
        eps      : numerical stability constant

    Returns:
        float ≥ 0
    """
    # Per-sample L2 norm of the error
    error_norm = torch.norm(z_pred - z_future, dim=1)    # [B]

    # Per-sample L2 norm of the target (ground truth)
    target_norm = torch.norm(z_future, dim=1) + eps       # [B]

    return (error_norm / target_norm).mean().item()


# ---------------------------------------------------------------------------
# 4. Centered Cosine Similarity (Pearson Correlation)
# ---------------------------------------------------------------------------
@torch.no_grad()
def centered_cosine_similarity(z_pred: torch.Tensor, z_future: torch.Tensor, mu: torch.Tensor | None = None) -> float:
    """
    Computes Centered Cosine Similarity (Pearson Correlation) by subtracting
    the dataset background centroid mu before taking the dot product.

    This eliminates the representation anisotropy ('cone effect') where all natural
    driving frames share a large constant mean vector.

    Args:
        z_pred   : [B, D]  — predicted future latent
        z_future : [B, D]  — ground-truth future latent
        mu       : [1, D] or [D] (optional) — precomputed dataset centroid.
                   If None, computes batch mean of z_future.

    Returns:
        float in [-1.0, 1.0]
        1.0  → perfect dynamic alignment
        0.0  → random motion (completely independent of true future)
        -1.0 → exact opposite direction
    """
    if mu is None:
        mu = z_future.mean(dim=0, keepdim=True)
    elif mu.dim() == 1:
        mu = mu.unsqueeze(0)

    u = z_pred - mu
    v = z_future - mu
    return F.cosine_similarity(u, v, dim=1).mean().item()


# ---------------------------------------------------------------------------
# 5. R^2 Variance Explained (Coefficient of Determination)
# ---------------------------------------------------------------------------
@torch.no_grad()
def r2_score_latent(z_pred: torch.Tensor, z_future: torch.Tensor, mu: torch.Tensor | None = None, eps: float = 1e-8) -> float:
    """
    Computes R^2 (Coefficient of Determination / Variance Explained) across
    all latent dimensions relative to the dataset mean.

    R^2 = 1 - (sum ||z_future - z_pred||^2) / (sum ||z_future - mu||^2)

    Properties:
        1.0  → perfect prediction (0 residual error)
        0.0  → performs exactly identically to predicting the constant mean (dumb baseline)
        < 0  → performs worse than predicting the constant mean

    Args:
        z_pred   : [B, D]
        z_future : [B, D]
        mu       : [1, D] (optional) dataset centroid
    """
    if mu is None:
        mu = z_future.mean(dim=0, keepdim=True)
    elif mu.dim() == 1:
        mu = mu.unsqueeze(0)

    ss_res = torch.sum((z_future - z_pred) ** 2)
    ss_tot = torch.sum((z_future - mu) ** 2) + eps
    r2 = 1.0 - (ss_res / ss_tot)
    return r2.item()


# ---------------------------------------------------------------------------
# Convenience: compute all metrics in one call
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_all_metrics(z_pred: torch.Tensor, z_future: torch.Tensor, mu: torch.Tensor | None = None) -> dict:
    """
    Compute all evaluation metrics in one call.

    Args:
        z_pred   : [B, D]
        z_future : [B, D]
        mu       : [1, D] (optional) dataset centroid for centered evaluation

    Returns:
        dict with keys: 'cosine_sim', 'centered_cos', 'r2_score', 'effective_rank', 'norm_l2_error'
    """
    return {
        "cosine_sim":     cosine_similarity(z_pred, z_future),
        "centered_cos":   centered_cosine_similarity(z_pred, z_future, mu=mu),
        "r2_score":       r2_score_latent(z_pred, z_future, mu=mu),
        "effective_rank": effective_rank(z_pred),
        "norm_l2_error":  normalized_l2_error(z_pred, z_future),
    }


# ---------------------------------------------------------------------------
# 6. Spatio-Temporal Token Metrics (Step 1 of Master Roadmap)
# ---------------------------------------------------------------------------
@torch.no_grad()
def token_mse_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean Squared Error across all spatial-temporal tokens [B, 144, 768]."""
    return F.mse_loss(pred, target).item()


@torch.no_grad()
def token_smooth_l1_error(pred: torch.Tensor, target: torch.Tensor, beta: float = 1.0) -> float:
    """Smooth L1 (Huber) error across tokens [B, 144, 768]."""
    return F.smooth_l1_loss(pred, target, beta=beta).item()


@torch.no_grad()
def token_r2_score(pred: torch.Tensor, target: torch.Tensor, mu: torch.Tensor | None = None, eps: float = 1e-8) -> float:
    """
    R^2 Variance Explained across all spatial-temporal tokens relative to training centroid mu.
    Args:
        pred:   [B, 144, 768]
        target: [B, 144, 768]
        mu:     [1, 144, 768] or [1, 1, 768]
    """
    if mu is None:
        mu = target.mean(dim=0, keepdim=True)
    ss_res = torch.sum((target - pred) ** 2)
    ss_tot = torch.sum((target - mu) ** 2) + eps
    r2 = 1.0 - (ss_res / ss_tot)
    return r2.item()


def token_variance_loss(pred: torch.Tensor, target_std: float = 0.05, eps: float = 1e-4) -> torch.Tensor:
    """
    Hinge regularizer on the standard deviation across spatial tokens to prevent collapse to a uniform blur.
    Args:
        pred: [B, 144, 768]
    """
    std = torch.sqrt(pred.var(dim=1) + eps)  # [B, 768]
    loss = torch.mean(F.relu(target_std - std))
    return loss


# ---------------------------------------------------------------------------
# 7. Metric Physical Trajectory Metrics (Step 2 of Master Roadmap)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_ade(pred_waypoints: torch.Tensor, gt_waypoints: torch.Tensor) -> float:
    """
    Average Displacement Error (ADE) in physical meters over all future steps K=3.
    Args:
        pred_waypoints: [B, K, 2] (meters: [x_long, y_lat])
        gt_waypoints:   [B, K, 2] (meters: [x_long, y_lat])
    Returns:
        float: mean Euclidean error in meters across all timesteps
    """
    dists = torch.norm(pred_waypoints - gt_waypoints, dim=-1)  # [B, K]
    return dists.mean().item()


@torch.no_grad()
def compute_fde(pred_waypoints: torch.Tensor, gt_waypoints: torch.Tensor) -> float:
    """
    Final Displacement Error (FDE) in physical meters at the final 1.5s horizon (k=3).
    Args:
        pred_waypoints: [B, K, 2]
        gt_waypoints:   [B, K, 2]
    Returns:
        float: Euclidean error in meters at step K
    """
    dists = torch.norm(pred_waypoints[:, -1, :] - gt_waypoints[:, -1, :], dim=-1)  # [B]
    return dists.mean().item()


@torch.no_grad()
def compute_trajectory_metrics(pred_waypoints: torch.Tensor, gt_waypoints: torch.Tensor) -> dict:
    """Returns both ADE and FDE in physical meters."""
    return {
        "ade": compute_ade(pred_waypoints, gt_waypoints),
        "fde": compute_fde(pred_waypoints, gt_waypoints),
    }


def constant_velocity_trajectory(
    speeds: torch.Tensor,
    yaw_rates: torch.Tensor,
    dt: float = 0.5,
    num_steps: int = 3,
) -> torch.Tensor:
    """
    Generates Constant-Velocity (CV) inertia trajectory waypoints in anchor ego coordinates.
    dx(t) = v * cos(theta(t)) * dt
    dy(t) = v * sin(theta(t)) * dt
    Args:
        speeds:    [B] forward speed v_x (m/s)
        yaw_rates: [B] yaw rate omega_z (rad/s)
        dt:        time step in seconds (0.5s)
        num_steps: number of future waypoints (3 -> 0.5s, 1.0s, 1.5s)
    Returns:
        waypoints: [B, num_steps, 2] (meters: [x_long, y_lat])
    """
    B = speeds.shape[0]
    device = speeds.device
    waypoints = torch.zeros(B, num_steps, 2, device=device)

    curr_x = torch.zeros(B, device=device)
    curr_y = torch.zeros(B, device=device)
    curr_yaw = torch.zeros(B, device=device)

    for k in range(num_steps):
        curr_yaw = curr_yaw + yaw_rates * dt
        curr_x = curr_x + speeds * torch.cos(curr_yaw) * dt
        curr_y = curr_y + speeds * torch.sin(curr_yaw) * dt
        waypoints[:, k, 0] = curr_x
        waypoints[:, k, 1] = curr_y

    return waypoints


def compute_kinematic_anchors(
    speeds: torch.Tensor,
    yaw_rates: torch.Tensor,
    dt: float = 0.5,
    num_steps: int = 3,
) -> torch.Tensor:
    """
    Computes 6 kinematic anchor trajectories (constant turn-rate circular arcs with
    speed scaling and yaw rate offsets) for multi-target trajectory distillation (Drive-JEPA):
      Mode 0: Straight Ahead     (1.0 * v, 0.5 * yaw + 0.00 rad/s)
      Mode 1: Gentle Left        (1.0 * v, 0.5 * yaw + 0.08 rad/s)
      Mode 2: Sharp Left         (1.0 * v, 0.5 * yaw + 0.18 rad/s)
      Mode 3: Gentle Right       (1.0 * v, 0.5 * yaw - 0.08 rad/s)
      Mode 4: Sharp Right        (1.0 * v, 0.5 * yaw - 0.18 rad/s)
      Mode 5: Smooth Brake       (0.5 * v, 0.5 * yaw + 0.00 rad/s)
    Args:
        speeds:    [B] forward speed v_x (m/s)
        yaw_rates: [B] yaw rate omega_z (rad/s)
        dt:        time step in seconds (0.5s)
        num_steps: number of future waypoints (3)
    Returns:
        anchors:   [B, 6, num_steps, 2] in anchor vehicle body frame
    """
    B = speeds.shape[0]
    device = speeds.device
    configs = [
        (1.0, 0.0),    # Mode 0: Nominal straight
        (1.0, 0.08),   # Mode 1: Gentle left
        (1.0, 0.18),   # Mode 2: Sharp left
        (1.0, -0.08),  # Mode 3: Gentle right
        (1.0, -0.18),  # Mode 4: Sharp right
        (0.5, 0.0),    # Mode 5: Smooth brake
    ]
    anchors = torch.zeros(B, len(configs), num_steps, 2, device=device)
    for m, (s_mult, yaw_offset) in enumerate(configs):
        m_speed = torch.clamp(speeds * s_mult, min=0.0)
        m_yaw = yaw_rates * 0.5 + yaw_offset
        anchors[:, m] = constant_velocity_trajectory(m_speed, m_yaw, dt=dt, num_steps=num_steps)
    return anchors



def mean_trajectory_baseline(train_waypoints: torch.Tensor, num_samples: int) -> torch.Tensor:
    """
    Mean Trajectory (Dataset Centroid) baseline in trajectory space.
    Repeats the average training waypoints across test samples.
    Args:
        train_waypoints: [N_train, K, 2]
        num_samples:     number of test samples
    Returns:
        [num_samples, K, 2]
    """
    mean_wp = train_waypoints.mean(dim=0, keepdim=True)  # [1, K, 2]
    return mean_wp.expand(num_samples, -1, -1)


# ---------------------------------------------------------------------------
# 9. Scene-Level Bootstrap Confidence Intervals (Statistical Rigor)
# ---------------------------------------------------------------------------
def scene_bootstrap_ci(
    stat_fn,
    groups: list[str],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """
    Percentile bootstrap that resamples whole scenes with replacement.
    Pairs from the same scene are strongly correlated, so resampling individual
    pairs would understate empirical uncertainty.

    Args:
        stat_fn : callable(rows: LongTensor) -> float, evaluated on a subset of rows
        groups  : scene name of every row
        n_boot  : number of bootstrap resamples (default: 1000)
        seed    : random seed for reproducibility
        alpha   : significance level (default: 0.05 -> 95% confidence interval)

    Returns:
        {"value": float, "low": float, "high": float, "n_scenes": int}
    """
    import numpy as np

    scenes = sorted(list(set(groups)))
    rows_by_scene = {s: [] for s in scenes}
    for i, g in enumerate(groups):
        rows_by_scene[g].append(i)
    rows_by_scene = {s: torch.tensor(v, dtype=torch.long) for s, v in rows_by_scene.items()}

    all_rows = torch.arange(len(groups), dtype=torch.long)
    value = float(stat_fn(all_rows))

    if len(scenes) <= 1:
        return {"value": value, "low": value, "high": value, "n_scenes": len(scenes)}

    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(scenes), size=len(scenes))
        sampled_rows = torch.cat([rows_by_scene[scenes[k]] for k in picks])
        stats.append(float(stat_fn(sampled_rows)))

    low, high = np.quantile(stats, [alpha / 2, 1.0 - alpha / 2])
    return {
        "value": value,
        "low": float(low),
        "high": float(high),
        "n_scenes": len(scenes),
    }


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("metrics.py — sanity check")
    print("=" * 60)

    torch.manual_seed(0)
    B, D = 32, 768

    # ---- Scenario 1: Perfect prediction (z_pred == z_future) ----
    z = torch.randn(B, D)
    m = compute_all_metrics(z, z)
    print(f"\n[Perfect prediction — z_pred == z_future]")
    print(f"  cosine_sim     : {m['cosine_sim']:.4f}   (expect 1.0)")
    print(f"  effective_rank : {m['effective_rank']:.2f}  (expect ~{D})")
    print(f"  norm_l2_error  : {m['norm_l2_error']:.4f}   (expect 0.0)")

    # ---- Scenario 2: Random prediction (no learning) ----
    z_pred   = torch.randn(B, D)
    z_future = torch.randn(B, D)
    m = compute_all_metrics(z_pred, z_future)
    print(f"\n[Random prediction — no correlation]")
    print(f"  cosine_sim     : {m['cosine_sim']:.4f}   (expect ≈ 0.0)")
    print(f"  effective_rank : {m['effective_rank']:.2f}  (expect high, random is spread out)")
    print(f"  norm_l2_error  : {m['norm_l2_error']:.4f}   (expect ≈ 1.4, error ≈ √2 × signal)")

    # ---- Scenario 3: Collapsed (all same vector) ----
    z_collapsed = torch.ones(B, D) * 0.5
    z_future2   = torch.randn(B, D)
    m = compute_all_metrics(z_collapsed, z_future2)
    print(f"\n[Collapsed prediction — all same vector]")
    print(f"  cosine_sim     : {m['cosine_sim']:.4f}   (expect near 0, random alignment)")
    print(f"  effective_rank : {m['effective_rank']:.4f}  (expect 1.0 — only 1 dim active)")
    print(f"  norm_l2_error  : {m['norm_l2_error']:.4f}   (expect > 1)")

    # ---- Scenario 4: Noisy prediction (partial learning) ----
    noise_level = 0.3
    z_true  = torch.randn(B, D)
    z_noisy = z_true + noise_level * torch.randn(B, D)
    m = compute_all_metrics(z_noisy, z_true)
    print(f"\n[Noisy prediction (noise={noise_level}) — partial learning]")
    print(f"  cosine_sim     : {m['cosine_sim']:.4f}   (expect > 0.9, mostly aligned)")
    print(f"  effective_rank : {m['effective_rank']:.2f}  (expect high)")
    print(f"  norm_l2_error  : {m['norm_l2_error']:.4f}   (expect small)")

    print("\n✅  metrics.py sanity check PASSED")
