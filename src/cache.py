"""
cache.py — Latent cache extraction, loading, and split preparation
==================================================================
A latent cache stores frozen V-JEPA latents for every (past, future) pair
together with everything needed to reproduce and interpret them:

  provenance : format_version, model_id, resolution, dataset version, data_root,
               clip_len, step, use_sweeps, target_hz, pooling, grid
  timing     : dt (median frame spacing in seconds)
  latents    : z_past, z_future  ([N, D] for mean pooling, [N, P, D] for grid pooling)
  per pair   : scene_names, pairs (start index, relative frame paths, timestamps)
  ego motion : ego_past, ego_future [N, 2] (meters), past_duration, future_duration [N] (s)

Build one with `python extract_latents.py`; every other script loads and
validates it instead of re-sampling the dataset on its own.
"""

import os
import statistics
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from src.common import CACHE_FORMAT_VERSION, MODEL_ID, validate_cache
from src.config import DataConfig, PredictorConfig


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def build_cache(
    data_cfg: DataConfig,
    pooling: str = "mean",
    grid: int = 1,
    encoder_ckpt: str | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 8,
) -> dict:
    """Encodes every pair of the configured dataset with the frozen V-JEPA encoder."""
    from src.dataset import NuScenesLatentDataset, compute_ego_displacements
    from src.model import VJEPAEncoder

    dataset = NuScenesLatentDataset(
        dataroot=data_cfg.data_root,
        version=data_cfg.version,
        clip_len=data_cfg.clip_len,
        step=data_cfg.step,
        use_sweeps=data_cfg.use_sweeps,
        target_hz=data_cfg.target_hz,
        verbose=True,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No (past, future) pairs found under {data_cfg.data_root}")

    encoder = VJEPAEncoder(ckpt_path=encoder_ckpt).to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

    z_past, z_future = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            z_past.append(encoder(batch["past"].to(device), pooling=pooling, grid=grid).cpu())
            z_future.append(encoder(batch["future"].to(device), pooling=pooling, grid=grid).cpu())
            if (i + 1) % 15 == 0 or (i + 1) == len(loader):
                print(f"    Progress: {min((i + 1) * batch_size, len(dataset))}/{len(dataset)} pairs encoded")

    root = data_cfg.data_root
    pairs = [
        {
            "scene_name": p["scene_name"],
            "start": p["start"],
            "past_paths": [os.path.relpath(x, root) for x in p["past_paths"]],
            "future_paths": [os.path.relpath(x, root) for x in p["future_paths"]],
            "past_timestamps": list(p["past_timestamps"]),
            "future_timestamps": list(p["future_timestamps"]),
        }
        for p in dataset.pairs_records
    ]

    return {
        "format_version": CACHE_FORMAT_VERSION,
        "model_id": MODEL_ID,
        "resolution": 384,
        **data_cfg.sampling_signature(),
        "data_root": root,
        "pooling": pooling,
        "grid": grid if pooling == "grid" else 1,
        "dt": float(statistics.median(p["dt"] for p in dataset.pairs_records)),
        "z_past": torch.cat(z_past, dim=0),
        "z_future": torch.cat(z_future, dim=0),
        "scene_names": [p["scene_name"] for p in pairs],
        "pairs": pairs,
        **compute_ego_displacements(dataset),
    }


def save_cache(cache: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(cache, path)
    print(f"[Cache] Saved {len(cache['scene_names'])} pairs to: {path}")


def load_cache(
    path: str,
    expected: DataConfig | None = None,
    pooling: str | None = None,
    grid: int | None = None,
) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Latent cache missing at {path}. Build it with: python extract_latents.py")
    cache = torch.load(path, map_location="cpu", weights_only=True)
    validate_cache(cache, expected=expected, pooling=pooling, grid=grid)
    return cache


def get_or_build_cache(
    path: str,
    data_cfg: DataConfig,
    pooling: str,
    grid: int,
    encoder_ckpt: str | None,
    device: torch.device | str,
) -> dict:
    """Loads the cache at `path` (must match the requested settings) or extracts it once."""
    if os.path.exists(path):
        print(f"[Cache] Loading latents from: {path}")
        return load_cache(path, expected=data_cfg, pooling=pooling, grid=grid)
    print(f"[Cache] No cache at {path}; extracting latents now...")
    cache = build_cache(data_cfg, pooling=pooling, grid=grid, encoder_ckpt=encoder_ckpt, device=device)
    save_cache(cache, path)
    return cache


# ---------------------------------------------------------------------------
# Pair selection
# ---------------------------------------------------------------------------
def context_indices(pairs: list[dict], clip_len: int, context_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    For each pair, finds the pairs whose past clips are the `context_len - 1`
    immediately preceding, non-overlapping clips of the same scene.

    Returns:
        keep : [M] cache rows that have enough history
        ctx  : [M, context_len] cache rows, oldest first; ctx[:, -1] == keep
    """
    lookup = {(p["scene_name"], p["start"]): i for i, p in enumerate(pairs)}
    keep, ctx = [], []
    for i, p in enumerate(pairs):
        rows = [lookup.get((p["scene_name"], p["start"] - k * clip_len)) for k in range(context_len - 1, -1, -1)]
        if all(r is not None for r in rows):
            keep.append(i)
            ctx.append(rows)
    return torch.tensor(keep, dtype=torch.long), torch.tensor(ctx, dtype=torch.long).reshape(-1, context_len)


def select_non_overlapping(pairs: list[dict], rows: torch.Tensor, clip_len: int) -> torch.Tensor:
    """
    Boolean mask over `rows` keeping, per scene, pairs whose 2 × clip_len frame
    windows don't overlap (greedy from the start of each scene).
    """
    window = 2 * clip_len
    order = sorted(range(len(rows)), key=lambda j: (pairs[int(rows[j])]["scene_name"], pairs[int(rows[j])]["start"]))
    keep = torch.zeros(len(rows), dtype=torch.bool)
    last_start = {}
    for j in order:
        p = pairs[int(rows[j])]
        prev = last_start.get(p["scene_name"])
        if prev is None or p["start"] >= prev + window:
            keep[j] = True
            last_start[p["scene_name"]] = p["start"]
    return keep


@dataclass
class SplitData:
    """Predictor inputs and targets for one split, aligned row by row."""

    rows: torch.Tensor             # [M] cache rows of the anchor pairs
    x: torch.Tensor                # predictor input (anchor clip, or context sequence)
    z_past: torch.Tensor           # anchor clip latents (= copy-the-past prediction)
    z_future: torch.Tensor         # target latents
    ego_past: torch.Tensor         # [M, 2]
    ego_future: torch.Tensor       # [M, 2]
    past_duration: torch.Tensor    # [M]
    future_duration: torch.Tensor  # [M]
    scenes: list[str]

    def __len__(self) -> int:
        return len(self.rows)


def prepare_split(
    cache: dict,
    mask: torch.Tensor,
    cfg: PredictorConfig,
    non_overlapping: bool = False,
) -> SplitData:
    """
    Selects the cache rows in `mask` that have `cfg.context_len` clips of
    history, optionally thinned to non-overlapping pairs, and assembles the
    predictor input for them.
    """
    if cache["pooling"] != cfg.pooling or (cfg.pooling == "grid" and cache["grid"] != cfg.grid):
        raise ValueError(
            f"Cache pooling ({cache['pooling']}, grid={cache['grid']}) does not match the predictor "
            f"({cfg.pooling}, grid={cfg.grid}). Use a cache extracted with the same pooling."
        )
    pairs = cache["pairs"]
    keep, ctx = context_indices(pairs, cache["clip_len"], cfg.context_len)
    in_split = mask[keep]
    keep, ctx = keep[in_split], ctx[in_split]
    if non_overlapping:
        sel = select_non_overlapping(pairs, keep, cache["clip_len"])
        keep, ctx = keep[sel], ctx[sel]

    z_past = cache["z_past"].float()
    x = z_past[ctx] if cfg.context_len > 1 else z_past[keep]
    return SplitData(
        rows=keep,
        x=x,
        z_past=z_past[keep],
        z_future=cache["z_future"][keep].float(),
        ego_past=cache["ego_past"][keep],
        ego_future=cache["ego_future"][keep],
        past_duration=cache["past_duration"][keep],
        future_duration=cache["future_duration"][keep],
        scenes=[cache["scene_names"][int(i)] for i in keep],
    )


def latent_stats(split: SplitData) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension mean and std over all training latents (tokens pooled together)."""
    D = split.z_past.shape[-1]
    z = torch.cat([split.z_past.reshape(-1, D), split.z_future.reshape(-1, D)], dim=0)
    return z.mean(dim=0), z.std(dim=0)
