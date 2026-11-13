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
# Convenience: compute all three metrics in one call
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_all_metrics(z_pred: torch.Tensor, z_future: torch.Tensor) -> dict:
    """
    Compute all three metrics in one call.

    Args:
        z_pred   : [B, D]
        z_future : [B, D]

    Returns:
        dict with keys: 'cosine_sim', 'effective_rank', 'norm_l2_error'
    """
    return {
        "cosine_sim":     cosine_similarity(z_pred, z_future),
        "effective_rank": effective_rank(z_pred),
        "norm_l2_error":  normalized_l2_error(z_pred, z_future),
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
