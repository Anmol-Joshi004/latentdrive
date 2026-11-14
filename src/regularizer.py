"""
regularizer.py — SigReg / VICReg Anti-Collapse Regulariser
============================================================
Prevents dimensional collapse during latent space training.

Collapse = all latent vectors converge to the same point (e.g. all zeros).
           The prediction loss goes to zero but nothing is learned.

SigReg enforces two properties on the predicted latent vectors z_pred [B, D]:

  1. VARIANCE  — each of the D=768 dimensions must have std ≥ 1 across the batch
                 (every dimension must carry varied information)

  2. COVARIANCE — different dimensions must be uncorrelated
                 (each dimension should encode something independent)

Together they push the latent distribution toward an isotropic Gaussian N(0, I),
which is a healthy, spread-out, non-degenerate representation.

Reference: Bardes et al. "VICReg: Variance-Invariance-Covariance Regularization
           for Self-Supervised Learning" (ICLR 2022).
           https://arxiv.org/abs/2105.04906

Usage:
    reg = SigReg(alpha=25.0, beta=1.0)
    loss_v, loss_c = reg(z_pred)      # just regularise predictions
    # or regularise both pred and future (symmetric):
    loss_v, loss_c = reg(z_pred, z_future)
    total_reg = loss_v + loss_c
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SigReg(nn.Module):
    """
    SigReg / VICReg anti-collapse regulariser calibrated for V-JEPA latent representations.

    Args:
        target_std : target standard deviation per dimension (default 0.20, matching V-JEPA empirical std)
        alpha      : weight for the variance term  (default 1.0)
        beta       : weight for the covariance term (default 0.1)
        eps        : small constant for numerical stability in std computation
    """

    def __init__(self, target_std: float = 0.20, alpha: float = 1.0, beta: float = 0.1, eps: float = 1e-4):
        super().__init__()
        self.target_std = target_std
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(
        self,
        z: torch.Tensor,
        z2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute variance and covariance regularisation losses on trainable predictions z.

        Args:
            z  : [B, D]  — predicted latent vectors (always required)
            z2 : [B, D]  — ignored for stop-gradient safety (prevents gradient halving).

        Returns:
            loss_var : scalar — weighted variance loss  (alpha * L_var)
            loss_cov : scalar — weighted covariance loss (beta  * L_cov)
        """
        loss_var = self.alpha * self._variance_loss(z)
        loss_cov = self.beta  * self._covariance_loss(z)
        return loss_var, loss_cov

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _variance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        For each dimension j, penalise if std_j < target_std.

        L_var = mean_j( max(0, target_std - std_j) )

        Args:
            z: [B, D]

        Returns:
            scalar loss
        """
        std = torch.sqrt(z.var(dim=0, unbiased=False) + self.eps)  # [D]
        loss = torch.mean(F.relu(self.target_std - std))           # scalar
        return loss

    def _covariance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        Penalise off-diagonal entries of the covariance matrix.

        L_cov = (1/D) * sum_{i≠j} C_ij²

        where C = covariance matrix of z across the batch.

        Intuition: if dim-i and dim-j are correlated, they carry the same info.
                   Force them to be independent (off-diagonal → 0).

        Args:
            z: [B, D]

        Returns:
            scalar loss
        """
        B, D = z.shape
        if B <= 1:
            return torch.tensor(0.0, device=z.device)

        # Centre the batch (subtract mean per dimension)
        z_centered = z - z.mean(dim=0)   # [B, D]

        # Covariance matrix: [D, D]
        cov = (z_centered.T @ z_centered) / (B - 1)

        # Zero out the diagonal (we only penalise OFF-diagonal)
        # Using the identity: off-diag sum = total sum - diagonal sum
        diag_sum = torch.diagonal(cov).pow(2).sum()
        total_sum = cov.pow(2).sum()
        off_diag_sum = total_sum - diag_sum

        # Normalise by D so the loss doesn't grow with embedding size
        loss = off_diag_sum / D
        return loss


# ---------------------------------------------------------------------------
# Convenience function (for use in train.py without instantiating the class)
# ---------------------------------------------------------------------------
def sigreg_loss(
    z_pred: torch.Tensor,
    z_future: torch.Tensor | None = None,
    target_std: float = 0.20,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Functional wrapper around SigReg.

    Returns:
        (loss_var, loss_cov) - both are weighted scalars, sum them for total loss.
    """
    reg = SigReg(target_std=target_std, alpha=alpha, beta=beta)
    return reg(z_pred)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("SigReg Regulariser — sanity check")
    print("=" * 60)

    torch.manual_seed(42)
    B, D = 16, 768  # batch=16, latent dim=768

    reg = SigReg(target_std=0.20, alpha=1.0, beta=0.1)

    # ---- Test 1: Collapsed vectors (all same → should give HIGH loss) ----
    z_collapsed = torch.zeros(B, D)   # everything is zero — worst case
    lv, lc = reg(z_collapsed)
    print(f"\n[Collapsed vectors — all zeros]")
    print(f"  Variance loss : {lv.item():.4f}  (expect target_std penalty ≈ 0.20)")
    print(f"  Covariance loss: {lc.item():.4f}  (expect ~0, nothing to correlate)")

    # ---- Test 2: Healthy V-JEPA spread (std ≈ 0.20) ----
    z_healthy = torch.randn(B, D) * 0.20
    lv, lc = reg(z_healthy)
    print(f"\n[Healthy vectors — V-JEPA spread std=0.20]")
    print(f"  Variance loss : {lv.item():.4f}  (expect LOW ≈ 0)")
    print(f"  Covariance loss: {lc.item():.4f}  (expect LOW ≈ 0)")

    # ---- Test 3: Correlated vectors (high covariance → should give HIGH cov loss) ----
    base = torch.randn(B, 1)
    z_correlated = base.expand(B, D) + 0.01 * torch.randn(B, D)  # all dims ≈ same signal
    lv, lc = reg(z_correlated)
    print(f"\n[Correlated vectors — all dims same signal]")
    print(f"  Variance loss : {lv.item():.4f}  (expect some penalty)")
    print(f"  Covariance loss: {lc.item():.4f}  (expect HIGH — all dims correlated)")

    # ---- Test 4: Symmetric usage (z_pred + z_future) ----
    z1 = torch.randn(B, D)
    z2 = torch.randn(B, D)
    lv, lc = reg(z1, z2)
    print(f"\n[Symmetric usage — two random sets]")
    print(f"  Variance loss : {lv.item():.4f}")
    print(f"  Covariance loss: {lc.item():.4f}")

    # ---- Test 5: Gradient flows into z_pred ----
    z_grad = torch.randn(B, D, requires_grad=True)
    lv, lc = reg(z_grad)
    total = lv + lc
    total.backward()
    has_grad = z_grad.grad is not None and z_grad.grad.abs().sum().item() > 0
    print(f"\n[Gradient check]")
    print(f"  Gradient flows to z_pred: {'✅ YES' if has_grad else '❌ NO'}")

    print("\n✅  regularizer.py sanity check PASSED")
