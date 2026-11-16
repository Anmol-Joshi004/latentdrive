"""
extract_latents.py — Build a latent cache with full provenance
==============================================================
Encodes every (past, future) clip pair of a nuScenes split with the frozen
V-JEPA 2.1 encoder and saves latents, pair records, timing and ego motion.

Usage:
    python extract_latents.py                                   # mini, native sweep rate, mean pooling
    python extract_latents.py --pooling grid --grid 3           # spatial-token cache for --pooling grid
    python extract_latents.py --version v1.0-trainval --data_root /raid/nuscenes

The default output path encodes every setting (see src/common.default_cache_path),
so caches built with different settings never overwrite each other.
"""

import argparse
import os
import sys
import warnings

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")

from src.cache import build_cache, save_cache
from src.common import default_cache_path, get_device, set_seed
from src.config import DataConfig


def parse_target_hz(value: str) -> float | None:
    return None if value.lower() in ("none", "full", "native") else float(value)


def main():
    defaults = DataConfig()
    parser = argparse.ArgumentParser(description="Extract frozen V-JEPA latents into a cache")
    parser.add_argument("--data_root", type=str, default=defaults.data_root)
    parser.add_argument("--version", type=str, default=defaults.version)
    parser.add_argument("--clip_len", type=int, default=defaults.clip_len)
    parser.add_argument("--step", type=int, default=defaults.step, help="Sliding-window step between pairs (frames)")
    parser.add_argument("--use_sweeps", action=argparse.BooleanOptionalAction, default=defaults.use_sweeps)
    parser.add_argument("--target_hz", type=parse_target_hz, default=defaults.target_hz,
                        help="Subsample sweeps to this rate; 'none' keeps the native ~12 Hz rate")
    parser.add_argument("--pooling", choices=["mean", "grid"], default="mean")
    parser.add_argument("--grid", type=int, default=3, help="Grid size for --pooling grid")
    parser.add_argument("--encoder_ckpt", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--cache_path", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    set_seed(7)
    data_cfg = DataConfig(
        version=args.version,
        data_root=os.path.abspath(args.data_root),
        clip_len=args.clip_len,
        step=args.step,
        use_sweeps=args.use_sweeps,
        target_hz=args.target_hz,
    )
    grid = args.grid if args.pooling == "grid" else 1
    cache_path = args.cache_path or default_cache_path(data_cfg, args.pooling, grid)
    if os.path.exists(cache_path) and not args.overwrite:
        sys.exit(f"[Cache] {cache_path} already exists. Pass --overwrite to rebuild it.")

    print(f"[Cache] Extracting {data_cfg} | pooling={args.pooling} grid={grid}")
    cache = build_cache(data_cfg, pooling=args.pooling, grid=grid, encoder_ckpt=args.encoder_ckpt,
                        device=get_device(), batch_size=args.batch_size)
    print(f"[Cache] dt = {cache['dt']:.4f}s | {cache['clip_len']}-frame clip spans "
          f"{cache['dt'] * cache['clip_len']:.2f}s | z shape {tuple(cache['z_past'].shape)}")
    save_cache(cache, cache_path)


if __name__ == "__main__":
    main()
