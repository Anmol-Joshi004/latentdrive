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
