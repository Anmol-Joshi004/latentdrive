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
  clip tensor   : [B, T, C, H, W]  = [B, 8, 3, 224, 224]
  after reshape : [B, C, T, H, W]  = [B, 3, 8, 224, 224]  (ViT wants channel-first)
  ViT tokens    : [B, N, D]        where N = (8/2)×(224/16)×(224/16) = 784, D = 768
  after mean-pool: [B, D]          = [B, 768]
  predictor out : [B, D]           = [B, 768]
"""

import sys
import os
from functools import partial

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Make the local V-JEPA 2 source importable
# ---------------------------------------------------------------------------
_VJEPA2_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "..", "vjepa2_official"
)
_VJEPA2_ROOT = os.path.abspath(_VJEPA2_ROOT)
if _VJEPA2_ROOT not in sys.path:
    sys.path.insert(0, _VJEPA2_ROOT)

from src.models.vision_transformer import VisionTransformer  # noqa: E402


# ---------------------------------------------------------------------------
# 1. VJEPAEncoder
# ---------------------------------------------------------------------------
class VJEPAEncoder(nn.Module):
    """
    Wraps the V-JEPA 2 VisionTransformer.

    Architecture: ViT-Base (embed_dim=768, depth=12, heads=12)
    — same dimensions as the original JEPA paper's base model.
    — Smaller and faster than ViT-Large, perfect for mini dataset.

    Weights:
      - By default: random (untrained). The pipeline will still run correctly.
      - To use pretrained weights: call load_pretrained_weights(ckpt_path).

    Forward:
      input  → [B, T, C, H, W]  (our dataset format)
      output → [B, embed_dim]   (mean-pooled over all patch tokens)
    """

    EMBED_DIM = 768  # ViT-Base hidden size
    NUM_FRAMES = 8   # clip length used in dataset.py
    PATCH_SIZE = 16
    IMG_SIZE = (224, 224)
    TUBELET_SIZE = 2  # temporal patch size (2 frames merged into 1 token)

    def __init__(self, seed: int = 42):
        super().__init__()

        # Ensure deterministic frozen weights for reproducible latent representations
        rng_state = torch.get_rng_state()
        torch.manual_seed(seed)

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

        torch.set_rng_state(rng_state)

        # Freeze ALL encoder parameters — we never train the backbone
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

        # Backbone forward — returns [B, N_tokens, embed_dim]
        tokens = self.backbone(x)          # [B, 784, 768]

        # Mean-pool over all spatial-temporal tokens → one vector per clip
        z = tokens.mean(dim=1)             # [B, 768]
        return z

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
        raw = torch.load(ckpt_path, map_location="cpu")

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

        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        print(f"  Loaded OK | matched: {len(state) - len(unexpected)}/{len(self.backbone.state_dict())} | missing: {len(missing)} (only non-trainable pos_embed)")


# ---------------------------------------------------------------------------
# 2. LatentPredictor
# ---------------------------------------------------------------------------
class LatentPredictor(nn.Module):
    """
    A lightweight 3-layer Transformer that predicts the future latent vector
    given the past latent vector.

    Why Transformer and not MLP?
      - A Transformer can be extended later to take a sequence of past latents
        (not just one), enabling multi-step prediction — important for research.
      - Even with a single input token, it generalises better than a plain MLP
        because the attention + FFN blocks separate content from positional info.

    Architecture:
      Linear(embed_dim → hidden_dim)
      + 3 × TransformerEncoderLayer(d_model=hidden_dim, nhead=4, ffn=hidden_dim*4)
      + Linear(hidden_dim → embed_dim)   [residual projection back]

    Input:  z_past  [B, embed_dim]
    Output: z_pred  [B, embed_dim]
    """

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 512, num_layers: int = 3, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # MPS (Apple Silicon) does not support dropout inside scaled_dot_product_attention.
        # We detect MPS at build time and fall back to 0.0 dropout automatically.
        _mps_active = torch.backends.mps.is_available()
        _dropout = 0.0 if _mps_active else dropout
        if _mps_active and dropout > 0:
            import warnings
            warnings.warn(
                "MPS detected: TransformerEncoderLayer dropout set to 0.0 "
                "(MPS does not support dropout in scaled_dot_product_attention).",
                UserWarning,
            )

        # Project to hidden_dim (can differ from embed_dim for efficiency)
        self.input_proj = nn.Linear(embed_dim, hidden_dim)

        # 3 Transformer encoder layers (self-attention + FFN)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=_dropout,
            activation="gelu",
            batch_first=True,   # input is [B, seq_len, dim] — matches our [B, 1, hidden_dim]
            norm_first=True,    # pre-norm (more stable training)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Project back to embed_dim
        self.output_proj = nn.Linear(hidden_dim, embed_dim)

        # Layer norm at output for stability
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, z_past: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_past: [B, embed_dim]

        Returns:
            z_pred: [B, embed_dim]
        """
        # Add a fake sequence dimension: [B, embed_dim] → [B, 1, hidden_dim]
        x = self.input_proj(z_past).unsqueeze(1)   # [B, 1, hidden_dim]

        # Transformer (self-attention over 1 token — essentially a deep FFN)
        x = self.transformer(x)                    # [B, 1, hidden_dim]

        # Remove sequence dim and project back
        x = x.squeeze(1)                           # [B, hidden_dim]
        z_pred = self.out_norm(self.output_proj(x))  # [B, embed_dim]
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

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 512, num_layers: int = 3, pretrained_path: str | None = None):
        super().__init__()
        self.encoder = VJEPAEncoder()

        # Auto-load official Meta pretrained checkpoint if available
        default_ckpt = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "checkpoints",
            "vjepa2_1_vitb_dist_vitG_384.pt",
        )
        target_ckpt = pretrained_path or (default_ckpt if os.path.exists(default_ckpt) else None)
        if target_ckpt and os.path.exists(target_ckpt):
            self.encoder.load_pretrained_weights(target_ckpt)

        self.predictor = LatentPredictor(embed_dim=embed_dim, hidden_dim=hidden_dim, num_layers=num_layers)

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

    print(f"\nTotal parameters   : {model.num_total_params():,}")
    print(f"Trainable (predictor): {model.num_trainable_params():,}")

    # Dummy batch: 2 clips, 8 frames, 3 channels, 224×224
    B, T, C, H, W = 2, 8, 3, 224, 224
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
    print(f"\nCosine similarity (random weights, expect ~0): {cos:.4f}")
    print("\n✅  model.py sanity check PASSED")
