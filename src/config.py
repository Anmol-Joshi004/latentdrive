"""
config.py — Centralized Configuration for LatentDrive (Data & Models)
====================================================================
Defines single sources of truth for data sampling, 144-token predictor,
and trajectory decoder architectures. Serialized directly into checkpoints
and offline caches for exact provenance tracking and reproducibility.
"""

import os
from dataclasses import asdict, dataclass, fields

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _from_dict(cls, data: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class DataConfig:
    """How video clips and pairs are sampled from nuScenes CAM_FRONT."""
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
        """Settings that determine the exact frames in each sample pair."""
        return {
            "version": self.version,
            "clip_len": self.clip_len,
            "step": self.step,
            "use_sweeps": self.use_sweeps,
            "target_hz": self.target_hz,
        }


@dataclass
class TokenPredictorConfig:
    """Architecture configuration for the 144-token Spatio-Temporal ViT Predictor."""
    in_dim: int = 768
    hidden_dim: int = 384
    depth: int = 6
    num_heads: int = 12
    mlp_ratio: float = 4.0
    grid_size: int = 6
    grid_depth: int = 4
    dropout: float = 0.0
    # Action Conditioning & Predictor Engine Selection
    predictor_type: str = "custom_ac"  # "custom_ac" (ours) or "meta_ac" (official V-JEPA 2-AC)
    use_action_cond: bool = True
    action_embed_dim: int = 2          # [v_x (speed), omega_z (yaw rate)]

    @property
    def num_tokens(self) -> int:
        return self.grid_depth * self.grid_size * self.grid_size  # 4 * 6 * 6 = 144

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TokenPredictorConfig":
        return _from_dict(cls, data)


@dataclass
class TrajectoryDecoderConfig:
    """Configuration for the Cross-Attention Physical Trajectory Decoder."""
    in_dim: int = 768
    num_queries: int = 3
    horizon_seconds: float = 1.5
    # Multimodal proposals (Drive-JEPA / Auto-JEPA standard)
    num_modes: int = 6
    use_multimodal: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrajectoryDecoderConfig":
        return _from_dict(cls, data)


@dataclass
class FlowPathConfig:
    """WA-JEPA-style conditional flow matching head over the future ego path (x-prediction)."""
    in_dim: int = 768
    hidden_dim: int = 256
    depth: int = 4
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    grid_size: int = 6
    grid_depth: int = 4
    num_waypoints: int = 3
    waypoint_dim: int = 2
    horizon_seconds: float = 1.5
    # Flow time distribution during training: "logit_normal" (SD3 / MMDiT) or "uniform"
    t_sampling: str = "logit_normal"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    # Inference defaults (WA-JEPA uses 4 sampling steps)
    num_sampling_steps: int = 4
    num_candidates: int = 6

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FlowPathConfig":
        return _from_dict(cls, data)


@dataclass
class TrainingLossConfig:
    """Consolidated loss and optimization hyperparameters synthesized from Auto-JEPA, WA-JEPA, and V-JEPA 2-AC."""
    lr: float = 1.5e-4
    warmup_epochs: int = 3
    weight_decay: float = 0.04
    # Auto-JEPA compound intent loss
    lambda_feat: float = 0.1
    lambda_cos: float = 2.0
    lambda_nce: float = 1.0
    nce_temp: float = 0.07
    # WA-JEPA change-magnitude ratio regularizer & gradient isolation
    lambda_change_mag: float = 0.5
    asymmetric_stop_grad: bool = True
    # Downstream decoder probes
    lambda_traj: float = 1.0
    lambda_vel: float = 0.5
    normalize_reps: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingLossConfig":
        return _from_dict(cls, data)


@dataclass
class PredictorConfig:
    """Legacy single-vector Predictor configuration (maintained for v1 backward compatibility)."""
    embed_dim: int = 768
    hidden_dim: int = 512
    num_layers: int = 3
    num_heads: int = 4
    dropout: float = 0.1
    max_seq_len: int = 16
    pooling: str = "mean"
    grid: int = 1
    context_len: int = 1
    use_ego_motion: bool = False
    standardize: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PredictorConfig":
        return _from_dict(cls, data)
