"""
model.py — LatentDrive core architecture
=========================================
Three pieces:

  1. VJEPAEncoder        — frozen V-JEPA 2 ViT-Base backbone
                           takes a video clip → outputs a latent vector
  2. LatentPredictor     — small trainable 3-layer Transformer
                           takes past latent → predicts future latent
  3. LatentWorldModel    — combines both; the object used in train.py
                           forward() returns (z_past, z_pred, z_future)

Teacher-student setup
---------------------
  past clip  → Encoder (frozen) → z_past  → Predictor (trained) → z_pred
  future clip → Encoder (frozen) → z_future   (stop_gradient, ground truth)
  Loss = compare z_pred vs z_future

Input / Output shapes (all using B = batch size, D = latent dim)
-----------------------------------------------------------------
  clip tensor   : [B, T, C, H, W]  = [B, 8, 3, 384, 384]
  after reshape : [B, C, T, H, W]  = [B, 3, 8, 384, 384]  (ViT wants channel-first)
  ViT tokens    : [B, N, D]        where N = (8/2)×(384/16)×(384/16) = 2304, D = 768
  after mean-pool: [B, D]          = [B, 768]
  predictor out : [B, D]           = [B, 768]
"""

import sys
import os
import math
from functools import partial
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Make local project root and local V-JEPA 2 source importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_VJEPA2_CANDIDATES = [
    os.environ.get("VJEPA2_ROOT", ""),
    os.path.join(os.path.dirname(__file__), "..", "..", "vjepa2_official"),
    os.path.join(os.path.dirname(__file__), "..", "vjepa2_official"),
    "/raid/asrivastava/vjepa2_official",
    "/raid/asrivastava/vjepa2",
]
for _candidate in _VJEPA2_CANDIDATES:
    if not _candidate:
        continue
    _candidate_abs = os.path.abspath(_candidate)
    if os.path.isdir(_candidate_abs) and _candidate_abs not in sys.path:
        sys.path.insert(0, _candidate_abs)
        break

from src.config import TokenPredictorConfig, TrajectoryDecoderConfig, PredictorConfig  # noqa: E402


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
      output → [B, embed_dim]   (mean-pooled over all patch tokens)
    """

    EMBED_DIM = 768  # ViT-Base hidden size
    NUM_FRAMES = 8   # clip length used in dataset.py
    PATCH_SIZE = 16
    IMG_SIZE = (384, 384)
    TUBELET_SIZE = 2  # temporal patch size (2 frames merged into 1 token)

    def __init__(self, ckpt_path: str | None = None):
        super().__init__()

        try:
            from src.models.vision_transformer import VisionTransformer
        except ModuleNotFoundError as exc:
            if exc.name not in {"src.models", "src.models.vision_transformer"}:
                raise
            raise ModuleNotFoundError(
                "V-JEPA 2 source is required to load the image encoder. "
                "Set VJEPA2_ROOT to the official source checkout; cached-token inference does not need it."
            ) from exc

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

        # Enforce official Meta pretrained checkpoint
        default_ckpt = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "checkpoints",
            "vjepa2_1_vitb_dist_vitG_384.pt",
        )
        target_ckpt = ckpt_path or default_ckpt

        if not os.path.exists(target_ckpt):
            raise FileNotFoundError(
                f"[VJEPAEncoder] CRITICAL: Official Meta V-JEPA 2 checkpoint not found at: {target_ckpt}\n"
                f"Random weights are disallowed. Please ensure vjepa2_1_vitb_dist_vitG_384.pt is present."
            )

        self.load_pretrained_weights(target_ckpt)

        # Freeze ALL encoder parameters — the representation backbone is strictly frozen
        self._freeze()

    def _freeze(self):
        """Lock all backbone weights (no gradients) and keep backbone in eval mode."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        """Override train() to ALWAYS keep the backbone in eval mode.

        Why: calling model.train() on the outer LatentWorldModel would normally
        switch ALL submodules (including the frozen backbone) to training mode,
        which activates any internal dropout layers and changes feature values.
        We always want the backbone to produce deterministic, consistent features.
        """
        super().train(mode)        # sets predictor etc. to train/eval
        self.backbone.eval()       # backbone always stays in eval regardless
        return self

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: [B, T, C, H, W]  — batch of video clips (T=8 frames)

        Returns:
            z: [B, embed_dim]       — one latent vector per clip
        """
        B, T, C, H, W = clip.shape

        # ViT expects channel-first video: [B, C, T, H, W]
        x = clip.permute(0, 2, 1, 3, 4)   # [B, C, T, H, W]

        # Backbone forward — returns [B, N_tokens, embed_dim] (24*24*4 = 2304 spatiotemporal tokens)
        tokens = self.backbone(x)          # [B, 2304, 768]

        # Mean-pool over all spatial-temporal tokens → one vector per clip
        z = tokens.mean(dim=1)             # [B, 768]
        return z

    def forward_tokens(
        self,
        clip: torch.Tensor,
        pool_spatial: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts both the spatial token grid (144 tokens) and the global pooled vector (1 vector).

        Args:
            clip: [B, T=8, C=3, H=384, W=384]
            pool_spatial: if True, average-pools 24x24 spatial patches to 6x6 (144 tokens total)

        Returns:
            tokens: [B, 144, 768] (or [B, 2304, 768] if not pooled)
            z_pooled: [B, 768] (global clip vector)
        """
        B, T, C, H, W = clip.shape
        x = clip.permute(0, 2, 1, 3, 4)
        raw_tokens = self.backbone(x)   # [B, 2304, 768]
        z_pooled = raw_tokens.mean(dim=1)  # [B, 768]

        if pool_spatial:
            # Reshape: [B, T'=4, H_cells=6, H_patch=4, W_cells=6, W_patch=4, 768]
            grid = raw_tokens.view(B, 4, 6, 4, 6, 4, 768)
            # Spatially pool 4x4 patches -> [B, 4, 6, 6, 768] -> [B, 144, 768]
            tokens = grid.mean(dim=(3, 5)).view(B, 144, 768)
        else:
            tokens = raw_tokens

        return tokens, z_pooled

    def load_pretrained_weights(self, ckpt_path: str):
        """
        Load a pretrained V-JEPA 2 checkpoint from disk.

        How to get weights:
          Download from HuggingFace: facebook/vjepa2-vitl-fpc64-256
          (ViT-Large is the official release; ViT-Base weights are compatible
           in structure — only embed_dim/depth differ, so use the vit_base
           factory which produces the right shapes.)

        Usage:
            encoder.load_pretrained_weights("path/to/checkpoint.pt")

        Args:
            ckpt_path: path to a .pt file containing a state_dict or
                       a dict with key 'encoder' or 'model'.
        """
        print(f"[VJEPAEncoder] Loading pretrained weights from: {ckpt_path}")
        raw = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)

        # Handle various checkpoint formats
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

        state = cleaned_state

        # Strict load verification (Finding P0-4)
        ALLOWED_UNEXPECTED = {
            "img_mod_embed", "video_mod_embed",
            "patch_embed_img.proj.weight", "patch_embed_img.proj.bias",
            "norms_block.0.weight", "norms_block.0.bias",
            "norms_block.1.weight", "norms_block.1.bias",
            "norms_block.2.weight", "norms_block.2.bias",
            "norms_block.3.weight", "norms_block.3.bias",
        }
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        unexpected_diff = set(unexpected) - ALLOWED_UNEXPECTED
        assert not unexpected_diff, f"Unexpected keys in backbone checkpoint: {unexpected_diff}"
        assert set(missing) <= {"pos_embed"}, f"Missing trainable backbone weights: {missing}"
        print(f"  Loaded OK | 100% video backbone parameters matched | missing: {missing} (sin/cos buffer)")


# ---------------------------------------------------------------------------
# 2. LatentPredictor
# ---------------------------------------------------------------------------
class LatentPredictor(nn.Module):
    """
    A lightweight 3-layer Transformer that predicts the future latent vector
    given the past latent vector or a sequence of past latent vectors.

    Supports both:
      - Single-step input:      z_past of shape [B, embed_dim]
      - Temporal sequence input: z_past of shape [B, seq_len, embed_dim]

    Architecture:
      Linear(embed_dim → hidden_dim)
      + Learnable Temporal Positional Encoding (up to max_seq_len tokens)
      + 3 × TransformerEncoderLayer(d_model=hidden_dim, nhead=4, ffn=hidden_dim*4, dropout=0.1)
      + Linear(hidden_dim → embed_dim)   [residual projection back]
      + LayerNorm(embed_dim)

    Input:  z_past  [B, embed_dim] or [B, S, embed_dim]
    Output: z_pred  [B, embed_dim]
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_seq_len: int = 16,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.max_seq_len = max_seq_len

        # Project input latents to hidden_dim
        self.input_proj = nn.Linear(embed_dim, hidden_dim)

        # Learnable temporal positional embedding for sequence inputs
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Standardized 3-layer Transformer Encoder (Pre-LN)
        # Consistent dropout across all hardware backends (MPS, CUDA, CPU)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,   # input is [B, seq_len, hidden_dim]
            norm_first=True,    # pre-norm for stable optimization
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Project back to embed_dim (predicts residual motion delta_z)
        self.output_proj = nn.Linear(hidden_dim, embed_dim)
        # Zero-initialize final layer so model starts exactly as Copy-the-Past (Finding P0-5)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, z_past: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_past: [B, embed_dim] or [B, S, embed_dim]

        Returns:
            z_pred: [B, embed_dim] (predicted next latent state via residual integration)
        """
        if z_past.dim() == 2:
            # Single-step input: [B, embed_dim] → [B, 1, embed_dim]
            x = z_past.unsqueeze(1)
            z_anchor = z_past
        elif z_past.dim() == 3:
            # Temporal sequence input: [B, S, embed_dim]
            x = z_past
            z_anchor = z_past[:, -1, :]
        else:
            raise ValueError(f"Expected 2D [B, D] or 3D [B, S, D] tensor, got shape {z_past.shape}")

        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        # Linear projection to hidden_dim
        x = self.input_proj(x)  # [B, S, hidden_dim]

        # Add temporal positional embedding
        x = x + self.pos_embed[:, :seq_len, :]

        # Transformer self-attention across temporal sequence
        x = self.transformer(x)  # [B, S, hidden_dim]

        # Read out the final temporal token representation
        x_last = x[:, -1, :]     # [B, hidden_dim]

        # Compute residual motion displacement delta_z
        delta_z = self.output_proj(x_last)  # [B, embed_dim]

        # Residual connection: z_pred = z_anchor + delta_z
        # Eliminates output LayerNorm distortion (Finding P2-2)
        z_pred = z_anchor + delta_z
        return z_pred


# ---------------------------------------------------------------------------
# 3. LatentWorldModel  (top-level model used in train.py)
# ---------------------------------------------------------------------------
class LatentWorldModel(nn.Module):
    """
    Combines VJEPAEncoder (frozen) + LatentPredictor (trainable).

    Usage in train.py:
        model = LatentWorldModel()
        z_past, z_pred, z_future = model(past_clip, future_clip)
        loss = prediction_loss(z_pred, z_future) + sigreg_loss(z_pred)

    Only the LatentPredictor parameters will be optimised:
        optimizer = AdamW(model.predictor.parameters(), ...)

    Args:
        embed_dim   : latent dimension (768 for ViT-Base)
        hidden_dim  : predictor hidden size (default 512)
        num_layers  : predictor Transformer layers (default 3)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 4,
        encoder_ckpt: str | None = None,
    ):
        super().__init__()
        self.encoder = VJEPAEncoder(ckpt_path=encoder_ckpt)
        self.predictor = LatentPredictor(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
        )

    def forward(
        self,
        past_clip: torch.Tensor,
        future_clip: torch.Tensor,
    ):
        """
        Args:
            past_clip   : [B, T, C, H, W]  — 8 past frames
            future_clip : [B, T, C, H, W]  — 8 future frames (ground truth)

        Returns:
            z_past   : [B, embed_dim]  — encoded past (from frozen encoder)
            z_pred   : [B, embed_dim]  — predicted future (from predictor)
            z_future : [B, embed_dim]  — encoded future (stop-gradient teacher)
        """
        # Encode past and future clips using frozen encoder (no gradients recorded)
        with torch.no_grad():
            z_past = self.encoder(past_clip)         # [B, 768]
            z_future = self.encoder(future_clip)     # [B, 768]

        # Predict future latent from past latent (trainable path)
        z_pred = self.predictor(z_past)              # [B, 768]

        return z_past, z_pred, z_future

    def load_pretrained_encoder(self, ckpt_path: str):
        """Convenience wrapper — delegates to VJEPAEncoder.load_pretrained_weights."""
        self.encoder.load_pretrained_weights(ckpt_path)

    def trainable_parameters(self):
        """Returns only the predictor parameters — pass these to the optimizer."""
        return self.predictor.parameters()

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.predictor.parameters() if p.requires_grad)

    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 4. 3D Sin-Cos Positional Embedding (V-JEPA Predictor standard)
# ---------------------------------------------------------------------------
def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    """Computes 1D sin-cos positional embedding for an array of coordinate positions."""
    assert embed_dim % 2 == 0, f"embed_dim must be divisible by 2, got {embed_dim}"
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0 ** omega)

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)


def get_3d_sincos_pos_embed(
    embed_dim: int,
    grid_size: int = 6,
    grid_depth: int = 4,
) -> np.ndarray:
    """
    Computes 3D sin-cos positional embedding for spatio-temporal token grids.
    Matches Meta's VisionTransformerPredictor formulation:
      - Temporal depth: grid_depth (e.g. 4 tubelets for 8 frames with tubelet_size=2)
      - Spatial grid  : grid_size x grid_size (e.g. 6 x 6 after spatial pooling)
    Returns:
      pos_embed: [grid_depth * grid_size * grid_size, embed_dim] -> [144, embed_dim]
    """
    grid_d = np.arange(grid_depth, dtype=float)
    grid_h = np.arange(grid_size, dtype=float)
    grid_w = np.arange(grid_size, dtype=float)
    grid_h, grid_d, grid_w = np.meshgrid(grid_h, grid_d, grid_w)

    h_embed_dim = embed_dim // 4
    w_embed_dim = embed_dim // 4
    d_embed_dim = embed_dim // 2

    emb_h = get_1d_sincos_pos_embed_from_grid(h_embed_dim, grid_h)
    emb_w = get_1d_sincos_pos_embed_from_grid(w_embed_dim, grid_w)
    emb_d = get_1d_sincos_pos_embed_from_grid(d_embed_dim, grid_d)

    pos_embed = np.concatenate([emb_d, emb_h, emb_w], axis=1)[:, :embed_dim]
    return pos_embed


# ---------------------------------------------------------------------------
# 5. TokenPredictor (Candidate A: Custom Lightweight AC Predictor)
# ---------------------------------------------------------------------------
class TokenPredictor(nn.Module):
    """
    Spatio-Temporal Token Grid Predictor with Action Conditioning.
    Preserves 144 spatial tokens (4 temporal tubelets x 6 x 6 spatial grid)
    to enable attention across objects, lane boundaries, and dynamic obstacles.

    Architecture:
      - Linear projection: embed_dim (768) -> predictor_embed_dim (384)
      - Fixed 3D sin-cos spatio-temporal positional encoding [1, 144, 384]
      - Action conditioning: vehicle [v_x, omega_z] encoded into an action prefix token
      - 6 x TransformerEncoderLayer (Pre-LN, 12 heads, d_ff=1536, GELU)
      - LayerNorm(384)
      - Output linear projection: 384 -> 768, ZERO-INITIALIZED
      - Residual connection: X_pred = X_past + delta_X

    Guarantee: At epoch 0 step 0, delta_X = 0, so the model mathematically matches
    the Copy-the-Past identity baseline with zero degradation.
    """

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 384,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        grid_size: int = 6,
        grid_depth: int = 4,
        dropout: float = 0.0,
        use_action_cond: bool = True,
        action_embed_dim: int = 2,
        use_adaln: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.num_heads = num_heads
        self.num_tokens = grid_depth * grid_size * grid_size
        self.use_action_cond = use_action_cond
        self.use_adaln = use_adaln

        self.in_proj = nn.Linear(in_dim, hidden_dim)

        pe = get_3d_sincos_pos_embed(hidden_dim, grid_size=grid_size, grid_depth=grid_depth)
        self.register_buffer("pos_embed", torch.from_numpy(pe).float().unsqueeze(0))

        if use_action_cond:
            self.action_encoder = nn.Sequential(
                nn.Linear(action_embed_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, hidden_dim),
            )
            self.action_pos_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))

            if use_adaln:
                self.adaln_mod = nn.ModuleList([
                    nn.Linear(hidden_dim, 2 * hidden_dim) for _ in range(depth)
                ])
                for mod in self.adaln_mod:
                    nn.init.zeros_(mod.weight)
                    nn.init.zeros_(mod.bias)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=int(hidden_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, in_dim)

        # PyTorch nn.TransformerEncoder deep-copies encoder_layer, causing all layers
        # to share identical initial weights. Re-initialize each layer independently:
        for layer_id, layer in enumerate(self.transformer.layers):
            if hasattr(layer.self_attn, "in_proj_weight") and layer.self_attn.in_proj_weight is not None:
                nn.init.trunc_normal_(layer.self_attn.in_proj_weight, std=0.02)
            if hasattr(layer.self_attn, "out_proj") and layer.self_attn.out_proj.weight is not None:
                nn.init.trunc_normal_(layer.self_attn.out_proj.weight, std=0.02)
            nn.init.trunc_normal_(layer.linear1.weight, std=0.02)
            nn.init.trunc_normal_(layer.linear2.weight, std=0.02)
            if layer.linear1.bias is not None:
                nn.init.zeros_(layer.linear1.bias)
            if layer.linear2.bias is not None:
                nn.init.zeros_(layer.linear2.bias)
            if hasattr(layer.self_attn, "in_proj_bias") and layer.self_attn.in_proj_bias is not None:
                nn.init.zeros_(layer.self_attn.in_proj_bias)
            if hasattr(layer.self_attn, "out_proj") and layer.self_attn.out_proj.bias is not None:
                nn.init.zeros_(layer.self_attn.out_proj.bias)

            # Meta V-JEPA 2 depth-dependent residual block rescaling: 1 / sqrt(2 * layer_id)
            scale = 1.0 / math.sqrt(2.0 * (layer_id + 1))
            layer.self_attn.out_proj.weight.data.mul_(scale)
            layer.linear2.weight.data.mul_(scale)

        # Zero-initialize final projection to start as perfect identity
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, actions: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: [B, 144, 768] past token grid
            actions: [B, 2] optional vehicle actions [v_x, omega_z]
        Returns:
            pred: [B, 144, 768] predicted future token grid
        """
        h = self.in_proj(x) + self.pos_embed

        if self.use_action_cond and actions is not None:
            if actions.dim() == 3:
                actions = actions.mean(dim=1)
            act_emb = self.action_encoder(actions)
            act_tok = act_emb.unsqueeze(1) + self.action_pos_embed  # [B, 1, hidden_dim]
            h = torch.cat([act_tok, h], dim=1)  # [B, 145, hidden_dim]

            for l, layer in enumerate(self.transformer.layers):
                if getattr(self, "use_adaln", False):
                    gamma, beta = self.adaln_mod[l](act_emb).unsqueeze(1).chunk(2, dim=-1)
                    h = h * (1.0 + gamma) + beta
                h = layer(h)

            h_vis = h[:, 1:, :]
        else:
            for layer in self.transformer.layers:
                h = layer(h)
            h_vis = h

        h_vis = self.norm(h_vis)
        delta = self.out_proj(h_vis)
        return x + delta


# ---------------------------------------------------------------------------
# 5b. MetaPredictorAC (Candidate B: Official Meta V-JEPA 2-AC Engine)
# ---------------------------------------------------------------------------
class MetaPredictorAC(nn.Module):
    """
    Official Meta V-JEPA 2-AC Predictor adapted for Autonomous Driving (Candidate B).
    Standard architecture: d=384, depth=6, heads=12 (12.2M predictor params; total 14.6M
    params including multimodal trajectory decoder and velocity probe).
    Preserves:
      - Block-causal attention masking across temporal tubelets
      - Interleaved action and state tokens per temporal frame [B, T, 2 + H*W, D]
      - Layer depth weight rescaling
      - LayerNorm feature normalization
    """

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 384,
        depth: int = 6,
        num_heads: int = 12,
        grid_size: int = 6,
        grid_depth: int = 4,
        action_embed_dim: int = 2,
        use_residual: bool = True,
        use_rope: bool = True,
        frame_causal: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.grid_depth = grid_depth
        self.grid_size = grid_size
        self.use_residual = use_residual
        self.use_rope = use_rope
        self.frame_causal = frame_causal

        # Ensure vjepa2_official is accessible on sys.path
        import sys
        vjepa_path = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "vjepa2_official"))
        if vjepa_path not in sys.path:
            sys.path.insert(0, vjepa_path)

        from src.models.ac_predictor import VisionTransformerPredictorAC

        self.predictor = VisionTransformerPredictorAC(
            img_size=(grid_size * 16, grid_size * 16),
            patch_size=16,
            num_frames=grid_depth * 2,
            tubelet_size=2,
            embed_dim=in_dim,
            predictor_embed_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            action_embed_dim=2,  # Driving physical motion [v_x, omega_z]
            use_rope=use_rope,
            is_frame_causal=frame_causal,
        )

        # Zero-initialize predictor projection so Candidate B starts as an identity / copy-the-past baseline
        nn.init.zeros_(self.predictor.predictor_proj.weight)
        if self.predictor.predictor_proj.bias is not None:
            nn.init.zeros_(self.predictor.predictor_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        actions: torch.Tensor | None = None,
        states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, 144, 768] past token grid
            actions: [B, 2] forward speed v_x and yaw rate omega_z
            states:  [B, 2] or None (defaults to actions)
        Returns:
            pred: [B, 144, 768]
        """
        B = x.shape[0]
        device = x.device
        if actions is None:
            actions = torch.zeros(B, self.grid_depth, 2, device=device)
        elif actions.dim() == 2:
            actions = actions.unsqueeze(1).repeat(1, self.grid_depth, 1)

        if states is None:
            states = actions
        elif states.dim() == 2:
            states = states.unsqueeze(1).repeat(1, self.grid_depth, 1)

        pred = self.predictor(x, actions, states)
        if self.use_residual:
            return x + pred
        return pred


# ---------------------------------------------------------------------------
# 6. MultimodalTrajectoryDecoder (Drive-JEPA / Auto-JEPA Standard)
# ---------------------------------------------------------------------------
class MultimodalTrajectoryDecoder(nn.Module):
    """
    Decodes physical ego-vehicle waypoints (x, y) in meters with multimodal mode diversity (K=6)
    inspired by Drive-JEPA and Auto-JEPA.

    Architecture:
      - K=6 mode query embeddings [K, num_waypoints, embed_dim]
        representing distinct driving modes (e.g., straight-fast, straight-slow,
        gentle-left, gentle-right, sharp-left, sharp-right).
      - Cross-Attention over predicted 144 spatio-temporal tokens.
      - Trajectory MLP: decodes [B, K, num_waypoints, 2] waypoints in meters.
      - Mode Scorer MLP: predicts categorical confidence logits [B, K] over the modes.
    """

    def __init__(
        self,
        in_dim: int = 768,
        num_waypoints: int = 3,
        num_modes: int = 6,
        num_heads: int = 8,
        mlp_hidden: int = 256,
        use_residual: bool = True,
    ):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.num_modes = num_modes
        self.in_dim = in_dim
        self.use_residual = use_residual

        self.mode_query_embed = nn.Parameter(
            torch.randn(num_modes, num_waypoints, in_dim) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=in_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.traj_mlp = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 2),
        )
        # When using residual decoding, zero-initialize the final projection
        # so output begins as exactly the Constant Velocity physical prior
        if self.use_residual:
            nn.init.zeros_(self.traj_mlp[-1].weight)
            nn.init.zeros_(self.traj_mlp[-1].bias)

        self.mode_scorer = nn.Sequential(
            nn.Linear(in_dim * num_waypoints, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        return_all_modes: bool = False,
        cv_prior: torch.Tensor | None = None,
        prev_trajectory: torch.Tensor | None = None,
        momentum_weight: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        Args:
            tokens: [B, 144, in_dim]
            return_all_modes: if True, returns (all_trajs [B, K, 3, 2], mode_logits [B, K])
                              if False, returns best/most-likely trajectory [B, 3, 2]
            cv_prior: [B, 3, 2] optional Constant Velocity prior waypoints
            prev_trajectory: [B, 3, 2] optional previous timestep trajectory for momentum smoothing
            momentum_weight: penalty factor for sudden mode switching across frames
        """
        B = tokens.shape[0]
        queries = self.mode_query_embed.unsqueeze(0).expand(B, -1, -1, -1)  # [B, K, M, D]
        queries_flat = queries.reshape(B * self.num_modes, self.num_waypoints, self.in_dim)
        tokens_expanded = tokens.unsqueeze(1).expand(-1, self.num_modes, -1, -1).reshape(
            B * self.num_modes, tokens.shape[1], self.in_dim
        )

        attn_out, _ = self.cross_attn(query=queries_flat, key=tokens_expanded, value=tokens_expanded)
        h = self.norm(queries_flat + attn_out)

        wps = self.traj_mlp(h).view(B, self.num_modes, self.num_waypoints, 2)
        if self.use_residual and cv_prior is not None:
            wps = cv_prior.unsqueeze(1) + wps

        h_per_mode = h.view(B, self.num_modes, self.num_waypoints * self.in_dim)
        mode_logits = self.mode_scorer(h_per_mode).squeeze(-1)

        # Drive-JEPA Momentum-Aware Temporal Smoothing
        if prev_trajectory is not None:
            mode_shift = torch.norm(wps - prev_trajectory.unsqueeze(1), dim=-1).mean(dim=-1)  # [B, K]
            mode_logits = mode_logits - momentum_weight * mode_shift

        if return_all_modes:
            return wps, mode_logits

        best_mode_idx = torch.argmax(mode_logits, dim=-1)
        batch_idx = torch.arange(B, device=tokens.device)
        return wps[batch_idx, best_mode_idx]


# Maintain alias for backward compatibility
TrajectoryDecoder = MultimodalTrajectoryDecoder


def winner_takes_all_traj_loss(
    pred_wps: torch.Tensor,
    pred_logits: torch.Tensor,
    gt_wps: torch.Tensor,
    anchors: torch.Tensor | None = None,
    lambda_anchor: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Drive-JEPA / Auto-JEPA Winner-Takes-All Trajectory Loss with Kinematic Anchor Distillation.
    Primary coordinate loss trains the closest candidate mode to match ground truth human trajectory,
    while unselected modes are lightly regularized toward physical kinematic anchors to prevent mode collapse.
    """
    B, K, M, _ = pred_wps.shape
    gt_expanded = gt_wps.unsqueeze(1)  # [B, 1, M, 2]
    l1_dists = torch.norm(pred_wps - gt_expanded, dim=-1).mean(dim=-1)  # [B, K]
    best_mode_idx = torch.argmin(l1_dists, dim=1)  # [B]
    batch_idx = torch.arange(B, device=pred_wps.device)

    wta_loss = l1_dists[batch_idx, best_mode_idx].mean()
    cls_loss = F.cross_entropy(pred_logits, best_mode_idx)
    total_traj_loss = wta_loss + 0.5 * cls_loss

    if anchors is not None:
        anchor_dists = torch.norm(pred_wps - anchors, dim=-1).mean(dim=-1)  # [B, K]
        mask_non_win = torch.ones((B, K), device=pred_wps.device, dtype=torch.bool)
        mask_non_win[batch_idx, best_mode_idx] = False
        anchor_loss = anchor_dists[mask_non_win].mean()
        total_traj_loss = total_traj_loss + lambda_anchor * anchor_loss

    return total_traj_loss, wta_loss, cls_loss


# ---------------------------------------------------------------------------
# 7. VelocityProbe (Step 2 of Master Roadmap)
# ---------------------------------------------------------------------------
class VelocityProbe(nn.Module):
    """
    Decodes vehicle forward speed v_x (m/s) and steering yaw rate omega_z (rad/s)
    from global pooled representations.
    """

    def __init__(self, in_dim: int = 768, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim, eps=1e-6),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [B, 768] global pooled representation
        Returns:
            vel: [B, 2] -> [v_x (m/s), omega_z (rad/s)]
        """
        return self.net(z)


# ---------------------------------------------------------------------------
# 8. LatentWorldModelV2 (Combined Model for Steps 1 & 2)
# ---------------------------------------------------------------------------
class LatentWorldModelV2(nn.Module):
    """
    LatentDrive World Model V2:
      1. Frozen VJEPAEncoder (outputs 144 tokens [B, 144, 768] and global [B, 768])
      2. Trainable TokenPredictor or MetaPredictorAC (predicts future tokens [B, 144, 768])
      3. Trainable MultimodalTrajectoryDecoder (decodes K=6 modes or best waypoint path)
      4. Trainable VelocityProbe (decodes [B, 2] velocity from predicted global vector)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        predictor_hidden_dim: int = 384,
        predictor_depth: int = 6,
        predictor_heads: int = 12,
        num_waypoints: int = 3,
        num_modes: int = 6,
        predictor_type: str = "custom_ac",
        use_action_cond: bool = True,
        action_embed_dim: int = 2,
        use_rope: bool = True,
        frame_causal: bool = True,
        use_adaln: bool = True,
        use_residual_decoder: bool = False,
        asymmetric_stop_grad: bool = True,
        encoder_ckpt: str | None = None,
        load_encoder: bool = True,
    ):
        super().__init__()
        self.predictor_type = predictor_type
        self.use_action_cond = use_action_cond
        self.asymmetric_stop_grad = asymmetric_stop_grad
        self.use_residual_decoder = use_residual_decoder

        self.encoder = VJEPAEncoder(ckpt_path=encoder_ckpt) if load_encoder else None

        if predictor_type == "meta_ac":
            self.predictor = MetaPredictorAC(
                in_dim=embed_dim,
                hidden_dim=predictor_hidden_dim,
                depth=predictor_depth,
                num_heads=predictor_heads,
                action_embed_dim=action_embed_dim,
                use_rope=use_rope,
                frame_causal=frame_causal,
            )
        else:
            self.predictor = TokenPredictor(
                in_dim=embed_dim,
                hidden_dim=predictor_hidden_dim,
                depth=predictor_depth,
                num_heads=predictor_heads,
                use_action_cond=use_action_cond,
                action_embed_dim=action_embed_dim,
                use_adaln=use_adaln,
            )

        self.trajectory_decoder = MultimodalTrajectoryDecoder(
            in_dim=embed_dim,
            num_waypoints=num_waypoints,
            num_modes=num_modes,
            use_residual=use_residual_decoder,
        )
        self.velocity_probe = VelocityProbe(
            in_dim=embed_dim,
        )

    def forward_from_tokens(
        self,
        tokens_past: torch.Tensor,
        actions: torch.Tensor | None = None,
        return_all_modes: bool = False,
        cv_prior: torch.Tensor | None = None,
        prev_trajectory: torch.Tensor | None = None,
        momentum_weight: float = 0.5,
    ):
        """
        Fast forward path directly operating on pre-extracted cached tokens.
        Args:
            tokens_past: [B, 144, 768]
            actions: [B, 2] or None
            return_all_modes: if True, returns mode_logits as 4th element
            cv_prior: [B, 3, 2] optional Constant Velocity prior waypoints
            prev_trajectory: [B, 3, 2] optional previous timestep trajectory
            momentum_weight: penalty factor for sudden mode switching across frames
        Returns:
            tokens_pred:    [B, 144, 768]
            waypoints_pred: [B, 3, 2] (or [B, K, 3, 2] if return_all_modes)
            velocity_pred:  [B, 2]
            (optional) mode_logits: [B, K]
        """
        tokens_pred = self.predictor(tokens_past, actions=actions)
        dec_tokens = tokens_pred.detach() if self.asymmetric_stop_grad else tokens_pred

        if return_all_modes:
            waypoints_pred, mode_logits = self.trajectory_decoder(
                dec_tokens,
                return_all_modes=True,
                cv_prior=cv_prior,
                prev_trajectory=prev_trajectory,
                momentum_weight=momentum_weight,
            )
            z_pred_pooled = dec_tokens.mean(dim=1)
            velocity_pred = self.velocity_probe(z_pred_pooled)
            return tokens_pred, waypoints_pred, velocity_pred, mode_logits
        else:
            waypoints_pred = self.trajectory_decoder(
                dec_tokens,
                return_all_modes=False,
                cv_prior=cv_prior,
                prev_trajectory=prev_trajectory,
                momentum_weight=momentum_weight,
            )
            z_pred_pooled = dec_tokens.mean(dim=1)
            velocity_pred = self.velocity_probe(z_pred_pooled)
            return tokens_pred, waypoints_pred, velocity_pred

    def forward(
        self,
        past_clip: torch.Tensor,
        future_clip: torch.Tensor,
        actions: torch.Tensor | None = None,
    ):
        """
        End-to-end forward from video clips.
        Args:
            past_clip:   [B, 8, 3, 384, 384]
            future_clip: [B, 8, 3, 384, 384]
            actions:     [B, 2] optional vehicle actions
        """
        with torch.no_grad():
            tokens_past, z_past = self.encoder.forward_tokens(past_clip, pool_spatial=True)
            tokens_future, z_future = self.encoder.forward_tokens(future_clip, pool_spatial=True)

        res = self.forward_from_tokens(tokens_past, actions=actions)
        return (tokens_past, res[0], tokens_future, res[1], res[2])

    def trainable_parameters(self):
        """Returns all trainable parameters (predictor + decoders)."""
        params = list(self.predictor.parameters()) + \
                 list(self.trajectory_decoder.parameters()) + \
                 list(self.velocity_probe.parameters())
        return [p for p in params if p.requires_grad]

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())


# ---------------------------------------------------------------------------
# Checkpoint Serialization & Provenance
# ---------------------------------------------------------------------------
def token_model_checkpoint_payload(
    model: LatentWorldModelV2,
    predictor_cfg: TokenPredictorConfig,
    decoder_cfg: TrajectoryDecoderConfig,
    epoch: int,
    metrics: dict,
    run_info: dict | None = None,
    optimizer_state: dict | None = None,
    scheduler_state: dict | None = None,
    action_stats: dict | None = None,
) -> dict:
    """Weights plus everything needed to rebuild the exact model later."""
    payload = {
        "epoch": epoch,
        "predictor": model.predictor.state_dict(),
        "trajectory_decoder": model.trajectory_decoder.state_dict(),
        "velocity_probe": model.velocity_probe.state_dict(),
        "token_predictor_config": predictor_cfg.to_dict(),
        "trajectory_decoder_config": decoder_cfg.to_dict(),
        "metrics": metrics,
    }
    if optimizer_state is not None:
        payload["optimizer_state"] = optimizer_state
    if scheduler_state is not None:
        payload["scheduler_state"] = scheduler_state
    if action_stats is not None:
        payload["action_stats"] = action_stats
    if run_info:
        payload.update(run_info)
    return payload


def load_token_world_model(
    ckpt_path: str,
    device: torch.device | str = "cpu",
    load_encoder: bool = False,
) -> tuple[LatentWorldModelV2, TokenPredictorConfig, TrajectoryDecoderConfig, dict]:
    """
    Rebuilds the trained LatentWorldModelV2 from its checkpoint with full config provenance.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if "token_predictor_config" in ckpt:
        pred_cfg = TokenPredictorConfig.from_dict(ckpt["token_predictor_config"])
    else:
        pred_cfg = TokenPredictorConfig()

    if "trajectory_decoder_config" in ckpt:
        dec_cfg = TrajectoryDecoderConfig.from_dict(ckpt["trajectory_decoder_config"])
    else:
        dec_cfg = TrajectoryDecoderConfig()

    model = LatentWorldModelV2(
        embed_dim=pred_cfg.in_dim,
        predictor_hidden_dim=pred_cfg.hidden_dim,
        predictor_depth=pred_cfg.depth,
        predictor_heads=pred_cfg.num_heads,
        num_waypoints=dec_cfg.num_queries,
        num_modes=getattr(dec_cfg, "num_modes", 6),
        predictor_type=getattr(pred_cfg, "predictor_type", "custom_ac"),
        use_action_cond=getattr(pred_cfg, "use_action_cond", True),
        action_embed_dim=getattr(pred_cfg, "action_embed_dim", 2),
        use_rope=getattr(pred_cfg, "use_rope", True),
        frame_causal=getattr(pred_cfg, "frame_causal", True),
        use_adaln=getattr(pred_cfg, "use_adaln", True),
        use_residual_decoder=getattr(dec_cfg, "use_residual", False),
        load_encoder=load_encoder,
    )
    if "predictor" in ckpt:
        model.predictor.load_state_dict(ckpt["predictor"])
    if "trajectory_decoder" in ckpt:
        model.trajectory_decoder.load_state_dict(ckpt["trajectory_decoder"])
    if "velocity_probe" in ckpt:
        model.velocity_probe.load_state_dict(ckpt["velocity_probe"])

    model.to(device)
    model.eval()
    return model, pred_cfg, dec_cfg, ckpt


# ---------------------------------------------------------------------------
# Quick sanity check (run this file directly)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("LatentWorldModel — sanity check")
    print("=" * 60)

    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    model = LatentWorldModel().to(device)
    model.eval()

    print(f"\nTotal parameters   : {model.num_total_params():,}")
    print(f"Trainable (predictor): {model.num_trainable_params():,}")

    # Dummy batch: 2 clips, 8 frames, 3 channels, 384×384
    B, T, C, H, W = 2, 8, 3, 384, 384
    past   = torch.randn(B, T, C, H, W, device=device)
    future = torch.randn(B, T, C, H, W, device=device)

    print(f"\nInput shape: past={list(past.shape)}, future={list(future.shape)}")

    with torch.no_grad():
        z_past, z_pred, z_future = model(past, future)

    print(f"\nOutput shapes:")
    print(f"  z_past   : {list(z_past.shape)}")
    print(f"  z_pred   : {list(z_pred.shape)}")
    print(f"  z_future : {list(z_future.shape)}")

    # Check cosine similarity between pred and future (random weights → ~0)
    cos = torch.nn.functional.cosine_similarity(z_pred, z_future).mean().item()
    print(f"\nCosine similarity: {cos:.4f}")

    print("\n--- Testing LatentWorldModelV2 (Candidate A: custom_ac) ---")
    model_v2_custom = LatentWorldModelV2(
        embed_dim=768,
        predictor_hidden_dim=384,
        predictor_depth=6,
        predictor_heads=12,
        predictor_type="custom_ac",
        use_action_cond=True,
        load_encoder=False,
    ).to(device)
    model_v2_custom.eval()

    dummy_tokens = torch.randn(2, 144, 768, device=device)
    dummy_actions = torch.randn(2, 2, device=device)
    with torch.no_grad():
        out_tokens, out_wps, out_vel, out_logits = model_v2_custom.forward_from_tokens(
            dummy_tokens, actions=dummy_actions, return_all_modes=True
        )
    print(f"  Custom AC Token out: {list(out_tokens.shape)}, Waypoints: {list(out_wps.shape)}, Vel: {list(out_vel.shape)}, Modes: {list(out_logits.shape)}")

    print("\n--- Testing LatentWorldModelV2 (Candidate B: meta_ac) ---")
    model_v2_meta = LatentWorldModelV2(
        embed_dim=768,
        predictor_hidden_dim=384,
        predictor_depth=6,
        predictor_heads=12,
        predictor_type="meta_ac",
        use_action_cond=True,
        load_encoder=False,
    ).to(device)
    model_v2_meta.eval()

    with torch.no_grad():
        out_tokens_m, out_wps_m, out_vel_m, out_logits_m = model_v2_meta.forward_from_tokens(
            dummy_tokens, actions=dummy_actions, return_all_modes=True
        )
    print(f"  Meta AC Token out: {list(out_tokens_m.shape)}, Waypoints: {list(out_wps_m.shape)}, Vel: {list(out_vel_m.shape)}, Modes: {list(out_logits_m.shape)}")

    print("\n✅  All model.py sanity checks PASSED")
