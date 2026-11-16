"""
model.py — LatentDrive core architecture
=========================================
Pieces:

  1. VJEPAEncoder          — frozen V-JEPA 2.1 ViT-Base backbone
                             takes a video clip → latent vector (mean pooling)
                             or a grid of spatial latent tokens (grid pooling)
  2. LatentPredictor       — small trainable Transformer
                             takes past latent(s) → predicts the next clip's latent(s)
  3. StandardizedPredictor — optional wrapper that runs the predictor on
                             per-dimension standardized latents
  4. LatentWorldModel      — encoder + predictor, convenient for end-to-end inference

Checkpoint helpers (`predictor_checkpoint_payload`, `load_predictor`) store and
rebuild the predictor from its PredictorConfig, so every script evaluates the
exact architecture that was trained.

Input / Output shapes (B = batch, S = context clips, P = grid², D = 768)
-----------------------------------------------------------------------
  clip tensor          : [B, T, C, H, W] = [B, 8, 3, 384, 384]
  ViT tokens           : [B, N, D], N = (8/2)×(384/16)×(384/16) = 2304
  mean pooling         : [B, D]
  grid pooling         : [B, P, D]
  predictor input      : [B, D] / [B, S, D] (mean)   or   [B, P, D] / [B, S, P, D] (grid)
  predictor output     : [B, D] (mean)               or   [B, P, D] (grid)
"""

import os
import sys
import warnings
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import PROJECT_ROOT, PredictorConfig


# ---------------------------------------------------------------------------
# V-JEPA 2 source discovery
# ---------------------------------------------------------------------------
def _import_vjepa_vit():
    """
    Imports Meta's VisionTransformer from the official vjepa2 repository.

    Location: $VJEPA2_ROOT, falling back to a `vjepa2_official/` checkout next
    to this repository.
    """
    root = os.environ.get("VJEPA2_ROOT") or os.path.join(os.path.dirname(PROJECT_ROOT), "vjepa2_official")
    root = os.path.abspath(root)
    if not os.path.isdir(os.path.join(root, "src", "models")):
        raise ImportError(
            f"[VJEPAEncoder] V-JEPA 2 source not found at: {root}\n"
            "Clone https://github.com/facebookresearch/vjepa2 and point VJEPA2_ROOT at it, e.g.\n"
            "  export VJEPA2_ROOT=/path/to/vjepa2"
        )
    if root not in sys.path:
        sys.path.insert(0, root)
    # This project and vjepa2 both ship a top-level `src` package. Python merges
    # them only while both are namespace packages, so this repo's src/ must
    # never get an __init__.py.
    try:
        from src.models.vision_transformer import VisionTransformer
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"[VJEPAEncoder] Could not import src.models.vision_transformer from {root}. "
            "Check that neither this repository's src/ nor vjepa2's src/ contains an __init__.py."
        ) from exc
    return VisionTransformer


def pool_tokens(tokens: torch.Tensor, pooling: str, grid: int, t: int, h: int, w: int) -> torch.Tensor:
    """
    Pools ViT tokens [B, N, D] into one vector per clip ("mean" → [B, D]) or a
    grid × grid map of spatial tokens averaged over time ("grid" → [B, grid², D]).
    """
    if pooling == "mean":
        return tokens.mean(dim=1)
    if pooling != "grid":
        raise ValueError(f"Unknown pooling '{pooling}'")
    B, N, D = tokens.shape
    if N != t * h * w:
        raise ValueError(f"Expected {t}×{h}×{w}={t * h * w} tokens, got {N}")
    # V-JEPA's 3D patch embedding flattens tokens in (time, height, width) order.
    x = tokens.reshape(B, t, h, w, D).mean(dim=1)      # [B, h, w, D]
    x = x.permute(0, 3, 1, 2)                          # [B, D, h, w]
    x = F.adaptive_avg_pool2d(x, grid)                 # [B, D, grid, grid]
    return x.flatten(2).transpose(1, 2)                # [B, grid², D]


def to_vector(z: torch.Tensor) -> torch.Tensor:
    """Collapses grid tokens [B, P, D] to one vector per clip; passes [B, D] through."""
    return z.mean(dim=1) if z.dim() == 3 else z


# ---------------------------------------------------------------------------
# 1. VJEPAEncoder
# ---------------------------------------------------------------------------
class VJEPAEncoder(nn.Module):
    """
    Wraps Meta's official V-JEPA 2 VisionTransformer (ViT-Base).

    Architecture: ViT-Base (embed_dim=768, depth=12, heads=12)
    Weights: Strictly Meta's official pretrained checkpoint.
             Random / untrained weights are permanently disabled.

    Forward:
      input  → [B, T, C, H, W]  (our dataset format)
      output → [B, embed_dim] (mean pooling) or [B, grid², embed_dim] (grid pooling)
    """

    EMBED_DIM = 768  # ViT-Base hidden size
    NUM_FRAMES = 8   # clip length used in dataset.py
    PATCH_SIZE = 16
    IMG_SIZE = (384, 384)
    TUBELET_SIZE = 2  # temporal patch size (2 frames merged into 1 token)

    def __init__(self, ckpt_path: str | None = None):
        super().__init__()
        VisionTransformer = _import_vjepa_vit()

        self.backbone = VisionTransformer(
            img_size=self.IMG_SIZE,
            patch_size=self.PATCH_SIZE,
            num_frames=self.NUM_FRAMES,
            tubelet_size=self.TUBELET_SIZE,
            in_chans=3,
            embed_dim=self.EMBED_DIM,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )

        target_ckpt = ckpt_path or os.path.join(PROJECT_ROOT, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt")
        if not os.path.exists(target_ckpt):
            raise FileNotFoundError(
                f"[VJEPAEncoder] CRITICAL: Official Meta V-JEPA 2 checkpoint not found at: {target_ckpt}\n"
                f"Random weights are disallowed. Please ensure vjepa2_1_vitb_dist_vitG_384.pt is present."
            )

        self.load_pretrained_weights(target_ckpt)

        # Freeze ALL encoder parameters — the representation backbone is strictly frozen
        self._freeze()

    @property
    def token_grid(self) -> tuple[int, int, int]:
        return (
            self.NUM_FRAMES // self.TUBELET_SIZE,
            self.IMG_SIZE[0] // self.PATCH_SIZE,
            self.IMG_SIZE[1] // self.PATCH_SIZE,
        )

    def _freeze(self):
        """Lock all backbone weights (no gradients) and keep backbone in eval mode."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        """Override train() to ALWAYS keep the backbone in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, clip: torch.Tensor, pooling: str = "mean", grid: int = 1) -> torch.Tensor:
        """
        Args:
            clip: [B, T, C, H, W]  — batch of video clips (T=8 frames)

        Returns:
            [B, embed_dim] for mean pooling, [B, grid², embed_dim] for grid pooling
        """
        x = clip.permute(0, 2, 1, 3, 4)   # ViT expects channel-first video: [B, C, T, H, W]
        tokens = self.backbone(x)          # [B, 2304, 768]
        return pool_tokens(tokens, pooling, grid, *self.token_grid)

    def load_pretrained_weights(self, ckpt_path: str):
        """
        Load the pretrained V-JEPA 2.1 ViT-Base checkpoint
        (vjepa2_1_vitb_dist_vitG_384.pt, distilled from ViT-Giant) from disk.

        Args:
            ckpt_path: path to a .pt file containing a state_dict or
                       a dict with key 'encoder', 'model' or 'state_dict'.
        """
        print(f"[VJEPAEncoder] Loading pretrained weights from: {ckpt_path}")
        # Meta's training checkpoints hold non-tensor objects; only load trusted files here.
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        if isinstance(raw, dict):
            if "encoder" in raw:
                state = raw["encoder"]
            elif "model" in raw:
                state = raw["model"]
            elif "state_dict" in raw:
                state = raw["state_dict"]
            else:
                state = raw
        else:
            state = raw

        # Strip prefixes (from DistributedDataParallel / outer wrappers)
        cleaned_state = {}
        for k, v in state.items():
            k_clean = k
            if k_clean.startswith("module.backbone."):
                k_clean = k_clean[len("module.backbone."):]
            elif k_clean.startswith("module."):
                k_clean = k_clean[len("module."):]
            elif k_clean.startswith("backbone."):
                k_clean = k_clean[len("backbone."):]
            cleaned_state[k_clean] = v

        # Map V-JEPA 2.1 Deep Self-Supervision final norm to ViT global norm
        if "norms_block.3.weight" in cleaned_state and "norm.weight" not in cleaned_state:
            cleaned_state["norm.weight"] = cleaned_state["norms_block.3.weight"]
            cleaned_state["norm.bias"]   = cleaned_state["norms_block.3.bias"]

        ALLOWED_UNEXPECTED = {
            "img_mod_embed", "video_mod_embed",
            "patch_embed_img.proj.weight", "patch_embed_img.proj.bias",
            "norms_block.0.weight", "norms_block.0.bias",
            "norms_block.1.weight", "norms_block.1.bias",
            "norms_block.2.weight", "norms_block.2.bias",
            "norms_block.3.weight", "norms_block.3.bias",
        }
        missing, unexpected = self.backbone.load_state_dict(cleaned_state, strict=False)
        unexpected_diff = set(unexpected) - ALLOWED_UNEXPECTED
        assert not unexpected_diff, f"Unexpected keys in backbone checkpoint: {unexpected_diff}"
        assert set(missing) <= {"pos_embed"}, f"Missing trainable backbone weights: {missing}"
        print(f"  Loaded OK | 100% video backbone parameters matched | missing: {missing} (sin/cos buffer)")


# ---------------------------------------------------------------------------
# 2. LatentPredictor
# ---------------------------------------------------------------------------
class LatentPredictor(nn.Module):
    """
    Pre-LN Transformer that predicts the next clip's latent as a residual
    update of the most recent clip: z_pred = z_last + Δ(context).

    Inputs (by pooling mode):
      mean : [B, D] (one clip) or [B, S, D] (S context clips)        → [B, D]
      grid : [B, P, D] (one clip) or [B, S, P, D] (S context clips)  → [B, P, D]
    With use_ego_motion, `ego` [B, 2] (past ego displacement in meters) is added
    as an extra token.

    The output projection is zero-initialised, so an untrained predictor is
    exactly the copy-the-past baseline.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_seq_len: int = 16,
        pooling: str = "mean",
        grid: int = 1,
        use_ego_motion: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.pooling = pooling
        self.tokens_per_clip = grid * grid if pooling == "grid" else 1
        self.use_ego_motion = use_ego_motion

        self.input_proj = nn.Linear(embed_dim, hidden_dim)

        # Learnable temporal embedding, one per context clip
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        if pooling == "grid":
            self.spatial_embed = nn.Parameter(torch.zeros(1, 1, self.tokens_per_clip, hidden_dim))
            nn.init.trunc_normal_(self.spatial_embed, std=0.02)

        if use_ego_motion:
            self.ego_proj = nn.Linear(2, hidden_dim)
            self.ego_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            nn.init.trunc_normal_(self.ego_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Predicts the residual Δz; zero init → starts exactly as copy-the-past
        self.output_proj = nn.Linear(hidden_dim, embed_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    @classmethod
    def from_config(cls, cfg: PredictorConfig) -> "LatentPredictor":
        return cls(
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            max_seq_len=cfg.max_seq_len,
            pooling=cfg.pooling,
            grid=cfg.grid,
            use_ego_motion=cfg.use_ego_motion,
        )

    def _as_clip_tokens(self, z: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Normalises any accepted input to [B, S, P, D]; flag says whether output is a vector."""
        if self.pooling == "mean":
            if z.dim() == 2:
                return z[:, None, None, :], True
            if z.dim() == 3:
                return z[:, :, None, :], True
            raise ValueError(f"mean pooling expects [B, D] or [B, S, D], got {tuple(z.shape)}")
        if z.dim() == 3:
            z = z[:, None]
        if z.dim() != 4 or z.shape[2] != self.tokens_per_clip:
            raise ValueError(
                f"grid pooling expects [B, {self.tokens_per_clip}, D] or [B, S, {self.tokens_per_clip}, D], "
                f"got {tuple(z.shape)}"
            )
        return z, False

    def forward(self, z_past: torch.Tensor, ego: torch.Tensor | None = None) -> torch.Tensor:
        x, vector_out = self._as_clip_tokens(z_past)
        B, S, P, _ = x.shape
        if S > self.max_seq_len:
            raise ValueError(f"Context length {S} exceeds max_seq_len {self.max_seq_len}")
        anchor = x[:, -1]                                          # [B, P, D]

        h = self.input_proj(x) + self.pos_embed[:, :S].unsqueeze(2)
        if self.pooling == "grid":
            h = h + self.spatial_embed
        h = h.reshape(B, S * P, self.hidden_dim)

        if self.use_ego_motion:
            if ego is None:
                raise ValueError("This predictor was built with use_ego_motion=True and needs `ego` [B, 2]")
            ego_tok = self.ego_proj(ego.to(h.dtype)).unsqueeze(1) + self.ego_embed
            h = torch.cat([ego_tok, h], dim=1)

        h = self.transformer(h)
        delta = self.output_proj(h[:, -P:])                        # tokens of the most recent clip
        z_pred = anchor + delta
        return z_pred[:, 0] if vector_out else z_pred


# ---------------------------------------------------------------------------
# 3. StandardizedPredictor
# ---------------------------------------------------------------------------
class StandardizedPredictor(nn.Module):
    """
    Runs a LatentPredictor on per-dimension standardized latents and maps its
    output back, so callers always see latents in the encoder's original scale.
    """

    def __init__(self, predictor: LatentPredictor, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.predictor = predictor
        self.register_buffer("mean", mean.detach().reshape(-1).float().clone())
        self.register_buffer("std", std.detach().reshape(-1).float().clamp_min(1e-6).clone())

    def standardize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean) / self.std

    def destandardize(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std + self.mean

    def forward(self, z_past: torch.Tensor, ego: torch.Tensor | None = None) -> torch.Tensor:
        return self.destandardize(self.predictor(self.standardize(z_past), ego))


def unwrap_predictor(module: nn.Module) -> LatentPredictor:
    return module.predictor if isinstance(module, StandardizedPredictor) else module


def build_predictor(
    cfg: PredictorConfig,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
) -> nn.Module:
    predictor = LatentPredictor.from_config(cfg)
    if not cfg.standardize:
        return predictor
    if mean is None or std is None:
        raise ValueError("standardize=True needs per-dimension mean and std from the training latents")
    return StandardizedPredictor(predictor, mean, std)


def predictor_checkpoint_payload(module: nn.Module, cfg: PredictorConfig) -> dict:
    """Weights plus everything needed to rebuild the same predictor later."""
    standardization = None
    if isinstance(module, StandardizedPredictor):
        standardization = {"mean": module.mean.detach().cpu(), "std": module.std.detach().cpu()}
    return {
        "predictor": unwrap_predictor(module).state_dict(),
        "predictor_config": cfg.to_dict(),
        "standardization": standardization,
    }


def load_predictor(ckpt_path: str, device: torch.device | str = "cpu") -> tuple[nn.Module, PredictorConfig, dict]:
    """
    Rebuilds the trained predictor from its checkpoint.

    Returns (predictor in eval mode on `device`, its PredictorConfig, the raw checkpoint dict).
    Checkpoints written before configs were stored are rebuilt with the
    PredictorConfig defaults (4 heads), which is what the old train.py used.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint missing at {ckpt_path}. Train the model first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    if "predictor_config" in ckpt:
        cfg = PredictorConfig.from_dict(ckpt["predictor_config"])
    else:
        warnings.warn(
            f"{ckpt_path} has no predictor_config; assuming the legacy defaults "
            "(mean pooling, 4 heads, 3 layers, 512 hidden).",
            stacklevel=2,
        )
        cfg = PredictorConfig()

    stats = ckpt.get("standardization")
    model = build_predictor(
        cfg,
        mean=stats["mean"] if stats else None,
        std=stats["std"] if stats else None,
    )
    unwrap_predictor(model).load_state_dict(ckpt["predictor"], strict=True)
    model.to(device).eval()
    return model, cfg, ckpt


# ---------------------------------------------------------------------------
# 4. LatentWorldModel
# ---------------------------------------------------------------------------
class LatentWorldModel(nn.Module):
    """
    Combines VJEPAEncoder (frozen) + predictor (trainable) for end-to-end inference.

    Training runs on cached latents (see train.py), so it only needs the predictor.
    """

    def __init__(self, predictor_cfg: PredictorConfig | None = None, encoder_ckpt: str | None = None,
                 predictor: nn.Module | None = None):
        super().__init__()
        self.cfg = predictor_cfg or PredictorConfig()
        self.encoder = VJEPAEncoder(ckpt_path=encoder_ckpt)
        self.predictor = predictor if predictor is not None else LatentPredictor.from_config(self.cfg)

    def encode(self, clip: torch.Tensor) -> torch.Tensor:
        return self.encoder(clip, pooling=self.cfg.pooling, grid=self.cfg.grid)

    def forward(self, past_clip: torch.Tensor, future_clip: torch.Tensor, ego: torch.Tensor | None = None):
        """
        Returns (z_past, z_pred, z_future) for a single past clip.
        """
        with torch.no_grad():
            z_past = self.encode(past_clip)
            z_future = self.encode(future_clip)
        z_pred = self.predictor(z_past, ego)
        return z_past, z_pred, z_future

    def trainable_parameters(self):
        return self.predictor.parameters()

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.predictor.parameters() if p.requires_grad)

    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Quick sanity check (from the repo root: python -m src.model; needs no weights)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    for cfg in (
        PredictorConfig(),
        PredictorConfig(context_len=4),
        PredictorConfig(pooling="grid", grid=3, context_len=2, use_ego_motion=True),
    ):
        pred = LatentPredictor.from_config(cfg).eval()
        P = cfg.tokens_per_clip
        shape = (2, cfg.context_len, cfg.embed_dim) if cfg.pooling == "mean" else (2, cfg.context_len, P, cfg.embed_dim)
        z = torch.randn(*shape)
        out = pred(z, torch.randn(2, 2))
        last = z[:, -1]
        print(f"{cfg.pooling:>4} | context={cfg.context_len} | out={tuple(out.shape)} | "
              f"equals copy-the-past at init: {torch.allclose(out, last)}")
