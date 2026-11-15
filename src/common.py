"""
common.py — Common utilities for LatentDrive
============================================
- Reproducible random seed initialization (set_seed)
- Hardware device detection and profiling helpers
- Model parameter accounting
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 7):
    """
    Enforces strict mathematical determinism across Python built-in random,
    NumPy, PyTorch CPU, CUDA, and Apple Silicon MPS backends.

    Args:
        seed: Deterministic integer seed (default: 7).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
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
    total = trainable + frozen
    return {
        "trainable": trainable,
        "frozen": frozen,
        "total": total,
    }


REQUIRED_CACHE_KEYS = ("z_past", "z_future", "model_id", "clip_len", "step", "resolution", "dt", "scene_names")


def validate_cache(cache: dict, cfg=None) -> None:
    """
    Validates cache provenance and consistency against configuration.
    Fails fast if cache was generated with wrong model, resolution, or missing metadata.
    """
    for k in REQUIRED_CACHE_KEYS:
        if k not in cache:
            raise KeyError(f"[Cache Validation Error] Missing required provenance key '{k}'.")
    if cache.get("resolution") != 384:
        raise ValueError(f"[Cache Validation Error] Resolution mismatch: expected 384, got {cache.get('resolution')}")
    if cache.get("model_id") != "vjepa2_1_vitb_dist_vitG_384":
        raise ValueError(f"[Cache Validation Error] Model ID mismatch: expected 'vjepa2_1_vitb_dist_vitG_384', got '{cache.get('model_id')}'")
    if cfg is not None:
        if hasattr(cfg, "clip_len") and cache.get("clip_len") != cfg.clip_len:
            raise ValueError(f"[Cache Validation Error] clip_len mismatch: cache={cache.get('clip_len')}, cfg={cfg.clip_len}")

