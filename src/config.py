"""
config.py — Single source of truth for data and predictor settings
==================================================================
Every script builds its dataset and predictor from these two dataclasses.
Both are stored inside latent caches and checkpoints, so evaluation always
rebuilds exactly what was extracted and trained.
"""

import os
from dataclasses import asdict, dataclass, fields

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POOLING_MODES = ("mean", "grid")


def _from_dict(cls, data: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class DataConfig:
    """How (past, future) clip pairs are sampled from nuScenes CAM_FRONT."""

    version: str = "v1.0-mini"
    data_root: str = os.path.join(PROJECT_ROOT, "data", "nuscenes_mini")
    clip_len: int = 8
    step: int = 2
    use_sweeps: bool = True
    target_hz: float | None = None  # None = native sweep rate (~12 Hz, dt ≈ 0.083 s)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DataConfig":
        return _from_dict(cls, data)

    def sampling_signature(self) -> dict:
        """Settings that change which frames end up in each pair (data_root excluded)."""
        return {
            "version": self.version,
            "clip_len": self.clip_len,
            "step": self.step,
            "use_sweeps": self.use_sweeps,
            "target_hz": self.target_hz,
        }


@dataclass
class PredictorConfig:
    """Architecture and input options for the LatentPredictor."""

    embed_dim: int = 768
    hidden_dim: int = 512
    num_layers: int = 3
    num_heads: int = 4
    dropout: float = 0.1
    max_seq_len: int = 16       # maximum number of context clips
    pooling: str = "mean"       # "mean": one vector per clip; "grid": grid × grid spatial tokens per clip
    grid: int = 1
    context_len: int = 1        # number of consecutive past clips fed to the predictor
    use_ego_motion: bool = False
    standardize: bool = False

    def __post_init__(self):
        if self.pooling not in POOLING_MODES:
            raise ValueError(f"pooling must be one of {POOLING_MODES}, got '{self.pooling}'")
        if self.pooling == "mean":
            self.grid = 1
        elif self.grid < 1:
            raise ValueError("grid must be >= 1 when pooling='grid'")
        if self.context_len < 1:
            raise ValueError("context_len must be >= 1")
        if self.context_len > self.max_seq_len:
            raise ValueError(f"context_len {self.context_len} exceeds max_seq_len {self.max_seq_len}")

    @property
    def tokens_per_clip(self) -> int:
        return self.grid * self.grid if self.pooling == "grid" else 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PredictorConfig":
        return _from_dict(cls, data)
