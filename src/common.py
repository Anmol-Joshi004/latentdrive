"""
common.py — Common utilities for LatentDrive
============================================
- Reproducible random seed initialization (set_seed)
- Hardware device detection and profiling helpers
- Model parameter accounting
- Latent cache provenance validation and default artifact paths
"""

import os
import random
import subprocess

import numpy as np
import torch
import torch.nn as nn

from src.config import PROJECT_ROOT, DataConfig

MODEL_ID = "vjepa2_1_vitb_dist_vitG_384"
CACHE_FORMAT_VERSION = 2

REQUIRED_CACHE_KEYS = (
    "format_version", "model_id", "resolution",
    "version", "data_root", "clip_len", "step", "use_sweeps", "target_hz",
    "pooling", "grid", "dt",
    "z_past", "z_future", "scene_names", "pairs",
    "ego_past", "ego_future", "past_duration", "future_duration",
)


def set_seed(seed: int = 7):
    """
    Seeds Python's `random`, NumPy, and PyTorch (CPU, CUDA, MPS).

    Python's string hashing (and therefore `set` iteration order) can only be
    fixed by exporting PYTHONHASHSEED before the interpreter starts, so code
    in this repo iterates over `sorted(...)` wherever order matters.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def get_device() -> torch.device:
    """
    Selects best available hardware device: CUDA -> MPS -> CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def count_parameters(model: nn.Module) -> dict:
    """
    Returns trainable and frozen parameter counts.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "trainable": trainable,
        "frozen": frozen,
        "total": trainable + frozen,
    }


def get_git_revision_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
    except Exception:
        return "UNKNOWN_GIT_HASH"


# ---------------------------------------------------------------------------
# Default artifact locations
# ---------------------------------------------------------------------------

def default_cache_path(data_cfg: DataConfig, pooling: str = "mean", grid: int = 1) -> str:
    """Cache filename that encodes every setting affecting its contents."""
    hz = "full" if data_cfg.target_hz is None else f"{data_cfg.target_hz:g}"
    sweeps = "" if data_cfg.use_sweeps else "_keyframes"
    pool = "mean" if pooling == "mean" else f"grid{grid}"
    name = f"latents_{data_cfg.version}_hz{hz}_c{data_cfg.clip_len}_s{data_cfg.step}{sweeps}_{pool}.pt"
    return os.path.join(PROJECT_ROOT, "data", name)


def default_run_dir(seed: int) -> str:
    return os.path.join(PROJECT_ROOT, "results", "runs", f"seed_{seed}")


def default_checkpoint() -> str:
    """Seed-7 run checkpoint if present, else the legacy single-run location."""
    run_ckpt = os.path.join(default_run_dir(7), "best_model.pt")
    legacy_ckpt = os.path.join(PROJECT_ROOT, "results", "checkpoints", "best_model.pt")
    return run_ckpt if os.path.exists(run_ckpt) or not os.path.exists(legacy_ckpt) else legacy_ckpt


# ---------------------------------------------------------------------------
# Cache validation
# ---------------------------------------------------------------------------

def validate_cache(
    cache: dict,
    expected: DataConfig | None = None,
    pooling: str | None = None,
    grid: int | None = None,
) -> None:
    """
    Fails fast if a latent cache is from an older format, a different encoder,
    or was sampled with settings other than the ones the caller expects.
    """
    if cache.get("format_version") != CACHE_FORMAT_VERSION:
        raise ValueError(
            f"[Cache Validation Error] Cache format {cache.get('format_version')!r} is not supported "
            f"(expected {CACHE_FORMAT_VERSION}). Re-extract it with: python extract_latents.py"
        )
    missing = [k for k in REQUIRED_CACHE_KEYS if k not in cache]
    if missing:
        raise KeyError(f"[Cache Validation Error] Missing required provenance keys: {missing}")
    if cache["resolution"] != 384:
        raise ValueError(f"[Cache Validation Error] Resolution mismatch: expected 384, got {cache['resolution']}")
    if cache["model_id"] != MODEL_ID:
        raise ValueError(f"[Cache Validation Error] Model ID mismatch: expected '{MODEL_ID}', got '{cache['model_id']}'")

    n = len(cache["scene_names"])
    for key in ("z_past", "z_future", "pairs", "ego_past", "ego_future", "past_duration", "future_duration"):
        if len(cache[key]) != n:
            raise ValueError(f"[Cache Validation Error] '{key}' has {len(cache[key])} rows, expected {n}")

    if expected is not None:
        for key, want in expected.sampling_signature().items():
            if cache[key] != want:
                raise ValueError(
                    f"[Cache Validation Error] '{key}' mismatch: cache={cache[key]!r}, expected={want!r}. "
                    f"Use a matching --cache_path or re-extract with: python extract_latents.py"
                )
    if pooling is not None and cache["pooling"] != pooling:
        raise ValueError(f"[Cache Validation Error] pooling mismatch: cache={cache['pooling']!r}, expected={pooling!r}")
    if grid is not None and pooling == "grid" and cache["grid"] != grid:
        raise ValueError(f"[Cache Validation Error] grid mismatch: cache={cache['grid']}, expected={grid}")


def cache_data_config(cache: dict, data_root: str | None = None) -> DataConfig:
    """DataConfig describing how a cache was sampled (optionally relocated to another data_root)."""
    return DataConfig(
        version=cache["version"],
        data_root=data_root or cache["data_root"],
        clip_len=cache["clip_len"],
        step=cache["step"],
        use_sweeps=cache["use_sweeps"],
        target_hz=cache["target_hz"],
    )
