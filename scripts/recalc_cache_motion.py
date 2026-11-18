#!/usr/bin/env python3
"""
Quick utility to recalculate motion fields (dt, past_speed, past_yaw_rate, etc.)
in an existing token cache using exact nuScenes metadata without re-encoding V-JEPA tokens.
"""
import os
import sys
import torch
from nuscenes.nuscenes import NuScenes

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from scripts.extract_tokens_255 import extract_scene_clips_and_trajectories, CLIP_LEN

def update_cache_motion(
    cache_path: str,
    dataroot: str,
    version: str = "v1.0-trainval",
):
    print(f"Loading existing cache from: {cache_path}")
    cache = torch.load(cache_path, map_location="cpu")
    print(f"  Loaded tokens_past: {cache['tokens_past'].shape}")

    print("Loading nuScenes tables...")
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

    print("Extracting trajectory metadata...")
    scene_records, clips_to_encode, pair_defs, transform = extract_scene_clips_and_trajectories(
        nusc=nusc,
        dataroot=dataroot,
        horizon_steps=3,
        clip_len=CLIP_LEN,
    )

    num_pairs = len(pair_defs)
    assert num_pairs == cache["tokens_past"].shape[0], f"Pair count mismatch: {num_pairs} vs {cache['tokens_past'].shape[0]}"

    past_speed = torch.zeros((num_pairs,), dtype=torch.float32)
    past_yaw_rate = torch.zeros((num_pairs,), dtype=torch.float32)
    fut_speed = torch.zeros((num_pairs,), dtype=torch.float32)
    fut_yaw_rate = torch.zeros((num_pairs,), dtype=torch.float32)
    dt_past = torch.zeros((num_pairs,), dtype=torch.float32)
    dt_fut = torch.zeros((num_pairs,), dtype=torch.float32)

    for idx, p in enumerate(pair_defs):
        past_speed[idx] = float(p["past_speed"])
        past_yaw_rate[idx] = float(p["past_yaw_rate"])
        fut_speed[idx] = float(p["fut_speed"])
        fut_yaw_rate[idx] = float(p["fut_yaw_rate"])
        dt_past[idx] = float(p["dt_past"])
        dt_fut[idx] = float(p["dt_fut"])

    mean_dt = float(dt_past.mean())
    print(f"Recalculated motion statistics:")
    print(f"  dt_past mean   : {mean_dt:.4f} s (min={float(dt_past.min()):.4f}, max={float(dt_past.max()):.4f})")
    print(f"  dt_fut mean    : {float(dt_fut.mean()):.4f} s")
    print(f"  past_speed     : mean={float(past_speed.mean()):.2f} m/s, std={float(past_speed.std()):.2f}, max={float(past_speed.max()):.2f} m/s")
    print(f"  past_yaw_rate  : mean={float(past_yaw_rate.mean()):.4f} rad/s, std={float(past_yaw_rate.std()):.4f}")
    print(f"  fut_speed      : mean={float(fut_speed.mean()):.2f} m/s, std={float(fut_speed.std()):.2f}")
    print(f"  fut_yaw_rate   : mean={float(fut_yaw_rate.mean()):.4f} rad/s, std={float(fut_yaw_rate.std()):.4f}")

    cache["past_speed"] = past_speed
    cache["past_yaw_rate"] = past_yaw_rate
    cache["fut_speed"] = fut_speed
    cache["fut_yaw_rate"] = fut_yaw_rate
    cache["ego_speed"] = past_speed
    cache["ego_yaw_rate"] = past_yaw_rate
    cache["dt_past"] = dt_past
    cache["dt_fut"] = dt_fut
    cache["dt"] = mean_dt
    cache["stats"] = {
        "past_speed_mean": float(past_speed.mean()),
        "past_speed_std": float(past_speed.std().clamp(min=1e-3)),
        "past_yaw_mean": float(past_yaw_rate.mean()),
        "past_yaw_std": float(past_yaw_rate.std().clamp(min=1e-4)),
        "fut_speed_mean": float(fut_speed.mean()),
        "fut_speed_std": float(fut_speed.std().clamp(min=1e-3)),
        "fut_yaw_mean": float(fut_yaw_rate.mean()),
        "fut_yaw_std": float(fut_yaw_rate.std().clamp(min=1e-4)),
    }

    tmp_path = cache_path + ".tmp"
    print(f"Saving updated cache to: {cache_path}")
    torch.save(cache, tmp_path)
    os.replace(tmp_path, cache_path)
    print("Done! Cache successfully updated.")

if __name__ == "__main__":
    cache_file = sys.argv[1] if len(sys.argv) > 1 else "data/tokens_144_cache_510scenes_causal.pt"
    droot = sys.argv[2] if len(sys.argv) > 2 else "/raid/asrivastava/nuscenes"
    update_cache_motion(cache_file, droot)
