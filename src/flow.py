"""
flow.py — WA-JEPA-style conditional flow matching over the future ego path
==========================================================================
Path-only variant of the WA-JEPA action stream (arXiv:2608.20974, Eq. 11-16),
conditioned strictly on the cached past V-JEPA tokens.

  Condition : tokens_past              [B, 144, 768]
  Target    : Y = Norm(waypoints)      [B, 3, 2]   (0.5 s, 1.0 s, 1.5 s)
  Noising   : Y_t = (1 - t) * eps + t * Y,   eps ~ N(0, I),  t in [0, 1]
  Head      : Y_hat = F(Y_t, t, scene)       (clean-path / x-prediction)
  Loss      : || Y_hat - Y ||^2
  Inference : Y_0 = eps; Euler on v = (Y_hat - Y_t) / (1 - t) for a few steps,
              repeated with independent noise to produce K candidate paths.

The head is a small MMDiT: scene tokens and path tokens keep separate weights
but attend jointly, and both streams are modulated (adaLN-zero) by the flow
time embedding plus a pooled scene summary.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import FlowPathConfig
from src.model import get_3d_sincos_pos_embed


# ---------------------------------------------------------------------------
# Waypoint normalization (Norm / Norm^-1 in WA-JEPA Eq. 11 and 16)
# ---------------------------------------------------------------------------
class WaypointNormalizer(nn.Module):
    """Per-step, per-coordinate standardization fitted on training waypoints."""

    def __init__(self, num_waypoints: int = 3, waypoint_dim: int = 2, min_std: float = 1e-2):
        super().__init__()
        self.min_std = min_std
        self.register_buffer("mean", torch.zeros(num_waypoints, waypoint_dim))
        self.register_buffer("std", torch.ones(num_waypoints, waypoint_dim))

    @torch.no_grad()
    def fit(self, waypoints: torch.Tensor) -> "WaypointNormalizer":
        waypoints = waypoints.float()
        self.mean.copy_(waypoints.mean(dim=0))
        self.std.copy_(waypoints.std(dim=0).clamp_min(self.min_std))
        return self

    def normalize(self, waypoints: torch.Tensor) -> torch.Tensor:
        return (waypoints - self.mean) / self.std

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std + self.mean


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of continuous flow time t in [0, 1] (scaled to [0, 1000] like DiT)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _Stream(nn.Module):
    """Per-modality weights of one MMDiT block (norms, QKV, output projection, MLP, adaLN)."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float, pre_only: bool = False):
        super().__init__()
        self.pre_only = pre_only
        head_dim = hidden_dim // num_heads
        n_mod = 2 if pre_only else 6
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, n_mod * hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)
        if not pre_only:
            self.proj = nn.Linear(hidden_dim, hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio)),
                nn.GELU(approximate="tanh"),
                nn.Dropout(dropout),
                nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim),
            )


class JointBlock(nn.Module):
    """MMDiT block: joint self-attention over [scene ; path] with stream-specific weights."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0,
                 context_pre_only: bool = False):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.dropout = dropout
        self.ctx = _Stream(hidden_dim, num_heads, mlp_ratio, dropout, pre_only=context_pre_only)
        self.path = _Stream(hidden_dim, num_heads, mlp_ratio, dropout)

    def _qkv(self, stream: _Stream, h: torch.Tensor):
        B, N, D = h.shape
        q, k, v = stream.qkv(h).view(B, N, 3, self.num_heads, D // self.num_heads).unbind(2)
        q, k = stream.q_norm(q), stream.k_norm(k)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def forward(self, ctx: torch.Tensor, path: torch.Tensor, cond: torch.Tensor):
        n_ctx = ctx.shape[1]
        mod_c = self.ctx.adaLN(cond).chunk(2 if self.ctx.pre_only else 6, dim=-1)
        mod_p = self.path.adaLN(cond).chunk(6, dim=-1)

        qc, kc, vc = self._qkv(self.ctx, modulate(self.ctx.norm1(ctx), mod_c[0], mod_c[1]))
        qp, kp, vp = self._qkv(self.path, modulate(self.path.norm1(path), mod_p[0], mod_p[1]))

        out = F.scaled_dot_product_attention(
            torch.cat([qc, qp], dim=2),
            torch.cat([kc, kp], dim=2),
            torch.cat([vc, vp], dim=2),
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).flatten(2)
        out_c, out_p = out[:, :n_ctx], out[:, n_ctx:]

        path = path + mod_p[2].unsqueeze(1) * self.path.proj(out_p)
        path = path + mod_p[5].unsqueeze(1) * self.path.mlp(modulate(self.path.norm2(path), mod_p[3], mod_p[4]))

        if self.ctx.pre_only:
            return ctx, path
        ctx = ctx + mod_c[2].unsqueeze(1) * self.ctx.proj(out_c)
        ctx = ctx + mod_c[5].unsqueeze(1) * self.ctx.mlp(modulate(self.ctx.norm2(ctx), mod_c[3], mod_c[4]))
        return ctx, path


# ---------------------------------------------------------------------------
# Flow head
# ---------------------------------------------------------------------------
class TrajectoryFlowHead(nn.Module):
    """Predicts the clean normalized path Y from (Y_t, t, tokens_past)."""

    def __init__(self, cfg: FlowPathConfig | None = None):
        super().__init__()
        cfg = cfg or FlowPathConfig()
        self.cfg = cfg
        D = cfg.hidden_dim
        assert D % 8 == 0, "hidden_dim must be divisible by 8 for the 3D sin-cos embedding"

        self.normalizer = WaypointNormalizer(cfg.num_waypoints, cfg.waypoint_dim)

        self.scene_norm = nn.LayerNorm(cfg.in_dim, eps=1e-6)
        self.scene_proj = nn.Linear(cfg.in_dim, D)
        pe = get_3d_sincos_pos_embed(D, grid_size=cfg.grid_size, grid_depth=cfg.grid_depth)
        self.register_buffer("scene_pos_embed", torch.from_numpy(pe).float().unsqueeze(0), persistent=False)
        self.scene_pool_mlp = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))

        self.path_proj = nn.Linear(cfg.waypoint_dim, D)
        self.path_pos_embed = nn.Parameter(torch.zeros(1, cfg.num_waypoints, D))

        self.time_mlp = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))

        self.blocks = nn.ModuleList([
            JointBlock(D, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, context_pre_only=(i == cfg.depth - 1))
            for i in range(cfg.depth)
        ])

        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_proj = nn.Linear(D, cfg.waypoint_dim)

        self._init_weights()

    def _init_weights(self):
        def _basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(_basic)
        nn.init.trunc_normal_(self.path_pos_embed, std=0.02)
        for m in (self.time_mlp, self.scene_pool_mlp):
            nn.init.normal_(m[0].weight, std=0.02)
            nn.init.normal_(m[2].weight, std=0.02)
        # adaLN-zero: every block starts as identity and the head predicts the mean path (Y_hat = 0)
        for blk in self.blocks:
            for stream in (blk.ctx, blk.path):
                nn.init.zeros_(stream.adaLN[-1].weight)
                nn.init.zeros_(stream.adaLN[-1].bias)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    # -- scene context --------------------------------------------------------
    def encode_scene(self, tokens_past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens_past [B, 144, in_dim] -> (scene tokens [B, 144, D], pooled summary [B, D])."""
        h = self.scene_proj(self.scene_norm(tokens_past.float())) + self.scene_pos_embed
        return h, self.scene_pool_mlp(h.mean(dim=1))

    # -- denoiser -------------------------------------------------------------
    def denoise(self, y_t: torch.Tensor, t: torch.Tensor, scene: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        """y_t [B, K, 2] normalized noisy path, t [B] -> predicted clean normalized path [B, K, 2]."""
        cond = self.time_mlp(timestep_embedding(t, self.cfg.hidden_dim)) + pooled
        path = self.path_proj(y_t) + self.path_pos_embed
        ctx = scene
        for blk in self.blocks:
            ctx, path = blk(ctx, path, cond)
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        return self.final_proj(modulate(self.final_norm(path), shift, scale))

    def forward(self, y_t: torch.Tensor, t: torch.Tensor, tokens_past: torch.Tensor) -> torch.Tensor:
        scene, pooled = self.encode_scene(tokens_past)
        return self.denoise(y_t, t, scene, pooled)

    # -- training -------------------------------------------------------------
    def sample_t(self, n: int, device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
        if self.cfg.t_sampling == "uniform":
            return torch.rand(n, device=device, generator=generator)
        if self.cfg.t_sampling == "logit_normal":
            z = torch.randn(n, device=device, generator=generator)
            return torch.sigmoid(self.cfg.logit_mean + self.cfg.logit_std * z)
        raise ValueError(f"Unknown t_sampling '{self.cfg.t_sampling}'")

    def flow_matching_loss(
        self,
        tokens_past: torch.Tensor,
        waypoints: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """WA-JEPA Eq. 11 + 14: MSE between predicted and true clean normalized path."""
        B = waypoints.shape[0]
        device = waypoints.device
        y = self.normalizer.normalize(waypoints.float())
        eps = torch.randn(y.shape, device=device, generator=generator)
        t = self.sample_t(B, device, generator)
        t_b = t.view(B, 1, 1)
        y_t = (1.0 - t_b) * eps + t_b * y
        y_hat = self(y_t, t, tokens_past)
        per_step = ((y_hat - y) ** 2).mean(dim=(0, 2))
        loss = per_step.mean()
        stats = {"loss": loss.detach()}
        for k in range(per_step.shape[0]):
            stats[f"loss_wp{k}"] = per_step[k].detach()
        return loss, stats

    # -- inference ------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        tokens_past: torch.Tensor,
        num_samples: int | None = None,
        num_steps: int | None = None,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Generates candidate paths in meters.
        Returns: [B, S, num_waypoints, 2]
        """
        S = num_samples or self.cfg.num_candidates
        steps = num_steps or self.cfg.num_sampling_steps
        B = tokens_past.shape[0]
        device = tokens_past.device

        scene, pooled = self.encode_scene(tokens_past)
        scene = scene.repeat_interleave(S, dim=0)
        pooled = pooled.repeat_interleave(S, dim=0)

        shape = (B * S, self.cfg.num_waypoints, self.cfg.waypoint_dim)
        y = noise.reshape(shape).to(device) if noise is not None else torch.randn(shape, device=device, generator=generator)

        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
        for i in range(steps):
            t, t_next = ts[i], ts[i + 1]
            y_hat = self.denoise(y, t.expand(B * S), scene, pooled)
            y = y + (t_next - t) * (y_hat - y) / (1.0 - t)

        return self.normalizer.denormalize(y).view(B, S, self.cfg.num_waypoints, self.cfg.waypoint_dim)


# ---------------------------------------------------------------------------
# Candidate selection & metrics helpers
# ---------------------------------------------------------------------------
def select_medoid(paths: torch.Tensor) -> torch.Tensor:
    """paths [B, S, K, 2] -> [B, K, 2], the candidate with the smallest mean ADE to the others."""
    B, S = paths.shape[:2]
    if S == 1:
        return paths[:, 0]
    d = torch.norm(paths.unsqueeze(2) - paths.unsqueeze(1), dim=-1).mean(dim=-1)  # [B, S, S]
    idx = d.sum(dim=-1).argmin(dim=-1)
    return paths[torch.arange(B, device=paths.device), idx]


def candidate_metrics(paths: torch.Tensor, gt: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Per-sample trajectory errors for a set of candidates.
      paths [B, S, K, 2], gt [B, K, 2]  ->  dict of [B] tensors (meters)
    """
    err = torch.norm(paths - gt.unsqueeze(1), dim=-1)  # [B, S, K]
    ade_s, fde_s = err.mean(dim=-1), err[..., -1]
    medoid = select_medoid(paths)
    err_med = torch.norm(medoid - gt, dim=-1)
    S = paths.shape[1]
    if S > 1:
        ends = paths[:, :, -1]
        pair = torch.norm(ends.unsqueeze(2) - ends.unsqueeze(1), dim=-1)
        diversity = pair.sum(dim=(1, 2)) / (S * (S - 1))
    else:
        diversity = torch.zeros(paths.shape[0], device=paths.device)
    return {
        "ade_medoid": err_med.mean(dim=-1),
        "fde_medoid": err_med[:, -1],
        "min_ade": ade_s.min(dim=1).values,
        "min_fde": fde_s.min(dim=1).values,
        "ade_sample": ade_s.mean(dim=1),
        "fde_sample": fde_s.mean(dim=1),
        "endpoint_diversity": diversity,
    }


# ---------------------------------------------------------------------------
# Checkpoint serialization
# ---------------------------------------------------------------------------
def flow_checkpoint_payload(model: TrajectoryFlowHead, epoch: int, metrics: dict, run_info: dict | None = None) -> dict:
    payload = {
        "model_type": "flow_path",
        "epoch": epoch,
        "flow_head": model.state_dict(),
        "flow_config": model.cfg.to_dict(),
        "metrics": metrics,
    }
    if run_info:
        payload.update(run_info)
    return payload


def load_flow_head(ckpt_path: str, device: torch.device | str = "cpu") -> tuple[TrajectoryFlowHead, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("model_type") != "flow_path":
        raise ValueError(f"{ckpt_path} is not a flow_path checkpoint (model_type={ckpt.get('model_type')})")
    model = TrajectoryFlowHead(FlowPathConfig.from_dict(ckpt["flow_config"]))
    model.load_state_dict(ckpt["flow_head"])
    model.to(device).eval()
    return model, ckpt
