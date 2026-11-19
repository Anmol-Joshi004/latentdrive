"""
extract_tokens_255.py — High-Performance Token & Trajectory Extractor
=====================================================================
Extracts 144 spatio-temporal tokens (4 temporal tubelets x 6 x 6 spatial grid)
and metric ego-vehicle trajectories at a 1.5s horizon across nuScenes driving scenes.

Master Roadmap Alignment:
  - Step 1: Preserve 144 spatial tokens (4x6x6 grid) from Meta V-JEPA 2 ViT-Base backbone.
  - Step 2: Extract future waypoints [x_long, y_lat] (K=3 at 0.5s, 1.0s, 1.5s),
            vehicle forward speed v_x (m/s), and steering yaw rate omega_z (rad/s).

Cache Structure:
  - tokens_past:   [N, 144, 768] (fp16)
  - tokens_future: [N, 144, 768] (fp16)
  - z_past:        [N, 768]      (fp16)
  - z_future:      [N, 768]      (fp16)
  - waypoints:     [N, 3, 2]     (float32, in anchor vehicle body frame)
  - ego_speed:     [N]           (float32, m/s)
  - ego_yaw_rate:  [N]           (float32, rad/s)
  - scene_names:   [N]           (str)
  - timestamps:    [N]           (float64)
  - provenance:    git hash, model_id, horizon_s=1.5, dt=0.5, resolution=384
"""

import os
import sys
import time
import argparse
import subprocess
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np
from pyquaternion import Quaternion

import torch
import torch.multiprocessing as mp
try:
    mp.set_sharing_strategy('file_system')
except Exception:
    pass
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from nuscenes.nuscenes import NuScenes
from src.model import VJEPAEncoder
from src.common import set_seed, get_device

IMG_SIZE = 384
CLIP_LEN = 8
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_git_revision_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_PROJECT_ROOT,
            stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
    except Exception:
        return "UNKNOWN_GIT_HASH"


class NuScenesClipBatchDataset(Dataset):
    """Loads 8-frame clips for fast batched ViT-Base encoding."""
    def __init__(self, clip_list: list, transform):
        self.clip_list = clip_list
        self.transform = transform

    def __len__(self):
        return len(self.clip_list)

    def __getitem__(self, idx):
        paths = self.clip_list[idx]["paths"]
        frames = []
        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
            frames.append(self.transform(img))
        # [8, 3, 384, 384]
        return torch.stack(frames, dim=0), idx


def extract_scene_clips_and_trajectories(
    nusc: NuScenes,
    dataroot: str,
    horizon_steps: int = 3,  # 3 keyframes * 0.5s = 1.5s horizon
    clip_len: int = 8,
):
    """
    Identifies all valid clips and 1.5s horizon trajectory pairs for available scenes.
    """
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    all_scenes = nusc.scene
    valid_scenes = []

    print(f"[Scanner] Scanning {len(all_scenes)} total scenes in nuScenes metadata...")

    # Filter scenes to those whose CAM_FRONT keyframes exist on disk
    scene_records = []
    for scene in all_scenes:
        token = scene["first_sample_token"]
        keyframes = []
        is_complete = True
        while token:
            sample = nusc.get("sample", token)
            sd = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            full_path = os.path.join(dataroot, sd["filename"])
            if not os.path.exists(full_path):
                is_complete = False
                break
            pose = nusc.get("ego_pose", sd["ego_pose_token"])
            keyframes.append({
                "path": full_path,
                "timestamp": sample["timestamp"] / 1e6,
                "translation": np.array(pose["translation"], dtype=np.float64),
                "rotation": Quaternion(pose["rotation"]),
            })
            token = sample["next"]

        # Only retain complete scenes with enough frames for past + future horizon
        # Needs at least clip_len + horizon_steps frames (8 + 3 = 11 frames)
        if is_complete and len(keyframes) >= (clip_len + horizon_steps):
            scene_records.append({
                "name": scene["name"],
                "keyframes": keyframes,
            })

    print(f"[Scanner] Found {len(scene_records)} complete scenes with available CAM_FRONT images.")

    # Build unique clips to encode
    # clip_key: (scene_name, start_idx)
    clips_to_encode = []
    clip_map = {}  # (scene_name, start_idx) -> index in clips_to_encode

    for rec in scene_records:
        sname = rec["name"]
        kfs = rec["keyframes"]
        num_kfs = len(kfs)
        # Any clip [s : s + clip_len]
        for s in range(num_kfs - clip_len + 1):
            clip_idx = len(clips_to_encode)
            clip_map[(sname, s)] = clip_idx
            clips_to_encode.append({
                "scene_name": sname,
                "start_idx": s,
                "paths": [kfs[s + f]["path"] for f in range(clip_len)],
            })

    print(f"[Scanner] Generated {len(clips_to_encode)} unique 8-frame clips across all scenes.")

    # Build 1.5s horizon pairs (k=3 step shift)
    pair_definitions = []
    for rec in scene_records:
        sname = rec["name"]
        kfs = rec["keyframes"]
        num_kfs = len(kfs)

        # For anchor frame i:
        # past clip starts at s_past = i - clip_len + 1, ends at anchor i
        # future clip starts at s_future = s_past + horizon_steps, ends at i + horizon_steps
        for s_past in range(num_kfs - clip_len - horizon_steps + 1):
            s_future = s_past + horizon_steps
            anchor_idx = s_past + clip_len - 1  # Anchor frame index
            anchor_kf = kfs[anchor_idx]
            q_anchor_inv = anchor_kf["rotation"].inverse
            t_anchor = anchor_kf["timestamp"]

            # Compute future waypoints at k = 1, 2, 3 (0.5s, 1.0s, 1.5s)
            waypoints = []
            for k in range(1, horizon_steps + 1):
                fut_kf = kfs[anchor_idx + k]
                glob_diff = fut_kf["translation"] - anchor_kf["translation"]
                ego_diff = q_anchor_inv.rotate(glob_diff)
                waypoints.append([ego_diff[0], ego_diff[1]])  # [x_long, y_lat]

            # Causal past motion: transition from anchor_idx - 1 to anchor_idx
            prev_kf = kfs[anchor_idx - 1]
            dt_past = max(anchor_kf["timestamp"] - prev_kf["timestamp"], 1e-3)
            past_glob_diff = anchor_kf["translation"] - prev_kf["translation"]
            past_ego_diff = q_anchor_inv.rotate(past_glob_diff)
            past_v_x = past_ego_diff[0] / dt_past  # forward velocity (m/s)

            q_past_rel = prev_kf["rotation"].inverse * anchor_kf["rotation"]
            past_yaw_rel = q_past_rel.yaw_pitch_roll[0]
            past_yaw_rate = past_yaw_rel / dt_past  # yaw rate (rad/s)

            # Future motion: transition from anchor_idx to anchor_idx + 1 (for Oracle CV benchmark)
            fut_kf_1 = kfs[anchor_idx + 1]
            dt_fut = max(fut_kf_1["timestamp"] - anchor_kf["timestamp"], 1e-3)
            fut_v_x = waypoints[0][0] / dt_fut
            q_fut_rel = q_anchor_inv * fut_kf_1["rotation"]
            fut_yaw_rel = q_fut_rel.yaw_pitch_roll[0]
            fut_yaw_rate = fut_yaw_rel / dt_fut

            pair_definitions.append({
                "scene_name": sname,
                "clip_idx_past": clip_map[(sname, s_past)],
                "clip_idx_future": clip_map[(sname, s_future)],
                "waypoints": waypoints,
                "past_speed": past_v_x,
                "past_yaw_rate": past_yaw_rate,
                "fut_speed": fut_v_x,
                "fut_yaw_rate": fut_yaw_rate,
                "ego_speed": past_v_x,        # Causal default for backward compatibility
                "ego_yaw_rate": past_yaw_rate, # Causal default for backward compatibility
                "timestamp": t_anchor,
                "dt_past": dt_past,
                "dt_fut": dt_fut,
            })

    print(f"[Scanner] Constructed {len(pair_definitions)} horizon-1.5s pairs (k=3 steps).")
    return scene_records, clips_to_encode, pair_definitions, transform


def run_extraction(
    dataroot: str,
    version: str,
    output_path: str,
    batch_size: int = 16,
    num_workers: int = 4,
    device_str: str | None = None,
):
    set_seed(7)
    device = torch.device(device_str) if device_str else get_device()
    git_hash = get_git_revision_hash()

    print(f"\n{'='*78}")
    print("  LatentDrive — 144-Token & Physical Trajectory Extractor (Roadmap Step 1 & 2)")
    print(f"{'='*78}")
    print(f"  Target Version  : {version}")
    print(f"  Dataroot        : {dataroot}")
    print(f"  Output Path     : {output_path}")
    print(f"  Execution Device: {device}")
    print(f"  Git Commit Hash : {git_hash}")

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

    scene_records, clips_to_encode, pair_defs, transform = extract_scene_clips_and_trajectories(
        nusc=nusc,
        dataroot=dataroot,
        horizon_steps=3,  # 1.5s horizon
        clip_len=CLIP_LEN,
    )

    clip_dataset = NuScenesClipBatchDataset(clips_to_encode, transform=transform)
    clip_loader = DataLoader(
        clip_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    # Initialize frozen V-JEPA encoder
    print("\n[Encoder] Initializing official frozen V-JEPA 2 ViT-Base backbone...")
    encoder = VJEPAEncoder().to(device)
    encoder.eval()

    num_clips = len(clips_to_encode)
    all_tokens = torch.zeros((num_clips, 144, 768), dtype=torch.float16)
    all_z_pooled = torch.zeros((num_clips, 768), dtype=torch.float16)

    print(f"[Encoder] Extracting tokens for {num_clips} clips (batch_size={batch_size})...")
    t0 = time.time()

    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    autocast_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    with torch.no_grad():
        for i, (clips_tensor, indices) in enumerate(clip_loader):
            clips_tensor = clips_tensor.to(device)
            # Autocast for fast fp16 inference on Tensor Cores
            if device.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    toks, z_pool = encoder.forward_tokens(clips_tensor, pool_spatial=True)
            else:
                toks, z_pool = encoder.forward_tokens(clips_tensor, pool_spatial=True)

            all_tokens[indices] = toks.cpu().to(torch.float16)
            all_z_pooled[indices] = z_pool.cpu().to(torch.float16)
            del clips_tensor, toks, z_pool

            if (i + 1) % 20 == 0 or (i + 1) == len(clip_loader):
                elapsed = time.time() - t0
                done = min((i + 1) * batch_size, num_clips)
                rate = done / max(elapsed, 1e-4)
                eta = (num_clips - done) / max(rate, 1e-4)
                print(f"  Encoded {done}/{num_clips} clips ({done/num_clips*100:.1f}%) | {rate:.1f} clips/s | ETA: {eta:.0f}s")

    encode_time = time.time() - t0
    print(f"[Encoder] Completed encoding in {encode_time:.1f}s ({num_clips / max(encode_time, 1e-4):.1f} clips/s).")
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Assemble pairs
    print("\n[Pairs] Assembling 1.5s horizon dataset pairs...")
    num_pairs = len(pair_defs)
    tokens_past = torch.zeros((num_pairs, 144, 768), dtype=torch.float16)
    tokens_future = torch.zeros((num_pairs, 144, 768), dtype=torch.float16)
    z_past = torch.zeros((num_pairs, 768), dtype=torch.float16)
    z_future = torch.zeros((num_pairs, 768), dtype=torch.float16)
    waypoints = torch.zeros((num_pairs, 3, 2), dtype=torch.float32)
    past_speed = torch.zeros((num_pairs,), dtype=torch.float32)
    past_yaw_rate = torch.zeros((num_pairs,), dtype=torch.float32)
    fut_speed = torch.zeros((num_pairs,), dtype=torch.float32)
    fut_yaw_rate = torch.zeros((num_pairs,), dtype=torch.float32)
    dt_past = torch.zeros((num_pairs,), dtype=torch.float32)
    dt_fut = torch.zeros((num_pairs,), dtype=torch.float32)
    scene_names = []
    timestamps = []

    for idx, p in enumerate(pair_defs):
        c_past = p["clip_idx_past"]
        c_fut = p["clip_idx_future"]
        tokens_past[idx] = all_tokens[c_past]
        tokens_future[idx] = all_tokens[c_fut]
        z_past[idx] = all_z_pooled[c_past]
        z_future[idx] = all_z_pooled[c_fut]
        waypoints[idx] = torch.tensor(p["waypoints"], dtype=torch.float32)
        past_speed[idx] = float(p["past_speed"])
        past_yaw_rate[idx] = float(p["past_yaw_rate"])
        fut_speed[idx] = float(p["fut_speed"])
        fut_yaw_rate[idx] = float(p["fut_yaw_rate"])
        dt_past[idx] = float(p["dt_past"])
        dt_fut[idx] = float(p["dt_fut"])
        scene_names.append(p["scene_name"])
        timestamps.append(p["timestamp"])

    unique_scenes = sorted(list(set(scene_names)))

    cache_payload = {
        "tokens_past":   tokens_past,
        "tokens_future": tokens_future,
        "z_past":        z_past,
        "z_future":      z_future,
        "waypoints":     waypoints,
        "past_speed":    past_speed,
        "past_yaw_rate": past_yaw_rate,
        "fut_speed":     fut_speed,
        "fut_yaw_rate":  fut_yaw_rate,
        "ego_speed":     past_speed,          # Causal default for backward compatibility
        "ego_yaw_rate":  past_yaw_rate,       # Causal default for backward compatibility
        "dt_past":       dt_past,
        "dt_fut":        dt_fut,
        "scene_names":   scene_names,
        "timestamps":    timestamps,
        "horizon_s":     1.5,
        "dt":            float(dt_past.mean()),
        "clip_len":      CLIP_LEN,
        "grid_tokens":   144,
        "grid_shape":    (4, 6, 6),
        "model_id":      "vjepa2_1_vitb_dist_vitG_384",
        "resolution":    IMG_SIZE,
        "version":       version,
        "git_hash":      git_hash,
        "n_scenes":      len(unique_scenes),
        "n_pairs":       num_pairs,
        "created_at":    time.strftime("%Y-%m-%d %H:%M:%S"),
        "stats": {
            "past_speed_mean": float(past_speed.mean()),
            "past_speed_std":  float(past_speed.std().clamp(min=1e-3)),
            "past_yaw_mean":   float(past_yaw_rate.mean()),
            "past_yaw_std":    float(past_yaw_rate.std().clamp(min=1e-4)),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = output_path + ".tmp"
    print(f"\n[Save] Writing cache to {output_path} ({num_pairs} pairs, {len(unique_scenes)} scenes)...")
    torch.save(cache_payload, tmp_path)
    os.replace(tmp_path, output_path)

    cache_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[Save] Successfully saved token cache ({cache_mb:.1f} MB)!")
    print(f"       Tokens Past   : {tokens_past.shape} (fp16)")
    print(f"       Tokens Future : {tokens_future.shape} (fp16)")
    print(f"       Waypoints     : {waypoints.shape} (float32, 1.5s horizon)")
    print(f"       Causal Speed  : {past_speed.shape} (mean={past_speed.mean():.2f} m/s, std={past_speed.std():.2f})")
    print(f"       Causal Yaw    : {past_yaw_rate.shape} (mean={past_yaw_rate.mean():.4f} rad/s, std={past_yaw_rate.std():.4f})")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract 144 spatio-temporal tokens and 1.5s waypoints.")
    parser.add_argument("--dataroot", type=str, default=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"))
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--output", type=str, default=os.path.join(_PROJECT_ROOT, "data", "tokens_144_cache_mini.pt"))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    run_extraction(
        dataroot=args.dataroot,
        version=args.version,
        output_path=args.output,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_str=args.device,
    )
