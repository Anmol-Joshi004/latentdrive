"""
dataset.py
----------
nuScenes (mini or trainval) Dataset Loader for Latent Future Prediction.

Job:
    Takes raw nuScenes CAM_FRONT .jpg frames and returns
    clean (past_frames, future_frames) tensor pairs for V-JEPA training.
    Also computes per-pair ego displacements and rebuilds the exact dataset a
    latent cache was extracted from (dataset_from_cache).

Output per sample:
    past:   Tensor [T, 3, 384, 384]  — T past frames
    future: Tensor [T, 3, 384, 384]  — T future frames (the answer key)
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from nuscenes.nuscenes import NuScenes
from nuscenes.utils import splits


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMG_SIZE    = 384          # V-JEPA 2 native resolution (384x384)
CLIP_LEN    = 8            # Number of frames per clip (past or future)
WINDOW_STEP = 1            # Sliding window step size (1 = maximum pairs)

# ImageNet normalization — must match V-JEPA pretraining
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Dataset Class
# ---------------------------------------------------------------------------
class NuScenesLatentDataset(Dataset):
    """
    Loads nuScenes CAM_FRONT frames and returns sliding-window
    (past, future) clip pairs ready for V-JEPA latent prediction.

    Args:
        dataroot (str): Path to the nuscenes dataset folder.
        version  (str): nuScenes split version. e.g. 'v1.0-mini' or 'v1.0-trainval'
        clip_len (int): Number of frames in each clip (past or future). Default 8.
        step     (int): Sliding window step size between pairs.
        scene_indices (list | None): Explicit list of scene indices to load.
        use_sweeps (bool): If True, accesses intermediate sensor sweeps.
        target_hz (float | None): Physical sampling frequency in Hz (e.g. 2.0 Hz -> dt = 0.5s).
                                 If sweeps are used, subsamples to match target_hz.
                                 If None, uses raw sensor recording frequency.
        split (str | None): Official NuScenes split ("train" or "val"). Guarantees zero scene leakage.
        non_overlapping (bool): If True, pairs do not overlap (step = 2 * clip_len).
        verbose  (bool): Print loading info.
    """

    def __init__(
        self,
        dataroot: str,
        version:  str  = "v1.0-mini",
        clip_len: int  = CLIP_LEN,
        step:     int  = WINDOW_STEP,
        scene_indices: list | None = None,
        use_sweeps: bool = False,
        target_hz: float | None = 2.0,
        split:     str | None = None,
        non_overlapping: bool = False,
        verbose:  bool = True,
    ):
        self.dataroot = dataroot
        self.clip_len = clip_len
        self.step     = step if not non_overlapping else (2 * clip_len)
        self.scene_indices = scene_indices
        self.use_sweeps = use_sweeps
        self.target_hz = target_hz
        self.split = split
        self.non_overlapping = non_overlapping

        # Step 1: Open nuScenes database (reads all JSON metadata)
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)

        # Step 2: Determine target scenes (respecting official splits)
        self.scenes = self._resolve_scenes(split, scene_indices)

        # Step 3: Collect all CAM_FRONT frame paths and timestamps per scene, in time order
        self.scene_frame_records = self._collect_frame_records()
        # Backwards compatibility: list of path lists
        self.scene_frame_paths = [[f["path"] for f in rec["frames"]] for rec in self.scene_frame_records]

        # Step 4: Slide window over each scene → list of pair records
        self.pairs_records = self._build_pairs()
        # Backwards compatibility: list of (past_paths, future_paths) tuples
        self.pairs = [(p["past_paths"], p["future_paths"]) for p in self.pairs_records]

        # Step 5: Image preprocessing pipeline (native 384x384 for V-JEPA 2)
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),          # Resize to 384x384
            transforms.ToTensor(),                             # PIL → Tensor [3, H, W], range [0, 1]
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD) # ImageNet normalization
        ])

        if verbose:
            nominal_dt = (1.0 / self.target_hz) if self.target_hz else 0.083
            print(f"\n[Dataset] Scenes loaded       : {len(self.scenes)} (split={self.split})")
            print(f"[Dataset] Target Frequency    : {self.target_hz} Hz (nominal dt = {nominal_dt:.2f}s)")
            print(f"[Dataset] Total pairs found   : {len(self.pairs)}")
            print(f"[Dataset] Past clip length    : {self.clip_len} frames ({self.clip_len * nominal_dt:.2f}s)")
            print(f"[Dataset] Future clip length  : {self.clip_len} frames ({self.clip_len * nominal_dt:.2f}s)")
            print(f"[Dataset] Window step         : {self.step} frames")

    # -----------------------------------------------------------------------
    # Internal: Resolve scenes respecting official NuScenes splits
    # -----------------------------------------------------------------------
    def _resolve_scenes(self, split: str | None, scene_indices: list | None) -> list:
        all_scenes = self.nusc.scene
        if scene_indices is not None:
            return [all_scenes[i] for i in scene_indices]

        # Filter scenes to those whose image files exist on disk (supports partial blob downloads like 255 scenes)
        available_scenes = []
        for s in all_scenes:
            first_sample = self.nusc.get("sample", s["first_sample_token"])
            sd_token = first_sample["data"].get("CAM_FRONT")
            if not sd_token:
                continue
            first_sd = self.nusc.get("sample_data", sd_token)
            if os.path.exists(os.path.join(self.dataroot, first_sd["filename"])):
                available_scenes.append(s)

        if split is None:
            return available_scenes

        is_mini = "mini" in self.nusc.version
        if is_mini:
            allowed = set(splits.mini_train if split == "train" else splits.mini_val)
        else:
            allowed = set(splits.train if split == "train" else splits.val)

        selected = [s for s in available_scenes if s["name"] in allowed]
        return selected

    # -----------------------------------------------------------------------
    # Internal: Collect CAM_FRONT frame records per scene
    # -----------------------------------------------------------------------
    def _collect_frame_records(self) -> list:
        """
        Collects file paths, timestamps, and keyframe markers for CAM_FRONT.
        Applies temporal downsampling to target_hz if sweeps are used.
        """
        records = []
        target_dt = (1.0 / self.target_hz) if self.target_hz is not None else None

        for scene in self.scenes:
            frames_this_scene = []

            if self.use_sweeps:
                # Traverse fine-grained CAM_FRONT sample_data chain strictly within scene boundary (Finding P3)
                first_sample = self.nusc.get("sample", scene["first_sample_token"])
                last_sample = self.nusc.get("sample", scene["last_sample_token"])
                sd_token = first_sample["data"]["CAM_FRONT"]
                sd = self.nusc.get("sample_data", sd_token)

                last_timestamp = None
                while sd:
                    if sd["timestamp"] > last_sample["timestamp"]:
                        break
                    img_path = os.path.join(self.dataroot, sd["filename"])
                    t_sec = sd["timestamp"] / 1e6
                    if os.path.exists(img_path):
                        if target_dt is None or last_timestamp is None or (t_sec - last_timestamp) >= (target_dt - 0.05):
                            frames_this_scene.append({
                                "path": img_path,
                                "timestamp": t_sec,
                                "is_key_frame": sd["is_key_frame"],
                                "sd_token": sd["token"],
                            })
                            last_timestamp = t_sec
                    sd = self.nusc.get("sample_data", sd["next"]) if sd["next"] else None
            else:
                # Standard keyframe traversal (exact 2 Hz)
                sample_token = scene["first_sample_token"]
                while sample_token:
                    sample = self.nusc.get("sample", sample_token)
                    cam_data = self.nusc.get("sample_data", sample["data"]["CAM_FRONT"])
                    img_path = os.path.join(self.dataroot, cam_data["filename"])
                    t_sec = cam_data["timestamp"] / 1e6
                    if os.path.exists(img_path):
                        frames_this_scene.append({
                            "path": img_path,
                            "timestamp": t_sec,
                            "is_key_frame": True,
                            "sd_token": cam_data["token"],
                        })
                    sample_token = sample["next"]

            records.append({
                "scene_name": scene["name"],
                "frames": frames_this_scene,
            })

        return records

    # -----------------------------------------------------------------------
    # Internal: Build sliding window (past, future) pairs
    # -----------------------------------------------------------------------
    def _build_pairs(self) -> list:
        """
        Slides a window of size (2 * clip_len) over each scene's frame list.
        First half = past frames, second half = future frames.
        """
        pairs = []
        window = 2 * self.clip_len

        for rec in self.scene_frame_records:
            frames = rec["frames"]
            scene_name = rec["scene_name"]
            n = len(frames)
            if n < window:
                continue

            for start in range(0, n - window + 1, self.step):
                past_frames = frames[start : start + self.clip_len]
                future_frames = frames[start + self.clip_len : start + window]

                past_paths = [f["path"] for f in past_frames]
                future_paths = [f["path"] for f in future_frames]
                past_t = [f["timestamp"] for f in past_frames]
                future_t = [f["timestamp"] for f in future_frames]

                dt = (past_t[-1] - past_t[0]) / (len(past_t) - 1) if len(past_t) > 1 else 0.5

                pairs.append({
                    "past_paths": past_paths,
                    "future_paths": future_paths,
                    "past_timestamps": past_t,
                    "future_timestamps": future_t,
                    "past_tokens": [f["sd_token"] for f in past_frames],
                    "future_tokens": [f["sd_token"] for f in future_frames],
                    "scene_name": scene_name,
                    "start": start,
                    "dt": dt,
                })

        return pairs

    # -----------------------------------------------------------------------
    # Internal: Load a list of image paths into a stacked tensor
    # -----------------------------------------------------------------------
    def _load_clip(self, paths: list) -> torch.Tensor:
        frames = []
        for path in paths:
            img = Image.open(path).convert("RGB")
            img = self.transform(img)
            frames.append(img)
        return torch.stack(frames, dim=0)

    # -----------------------------------------------------------------------
    # PyTorch Dataset interface
    # -----------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pairs_records)

    def __getitem__(self, idx: int) -> dict:
        pair_meta = self.pairs_records[idx]

        past   = self._load_clip(pair_meta["past_paths"])    # [T, 3, 384, 384]
        future = self._load_clip(pair_meta["future_paths"])  # [T, 3, 384, 384]

        return {
            "past":              past,
            "future":            future,
            "past_paths":        pair_meta["past_paths"],
            "future_paths":      pair_meta["future_paths"],
            "past_timestamps":   pair_meta["past_timestamps"],
            "future_timestamps": pair_meta["future_timestamps"],
            "scene_name":        pair_meta["scene_name"],
            "dt":                pair_meta["dt"],
        }


# ---------------------------------------------------------------------------
# Ego motion
# ---------------------------------------------------------------------------
def compute_ego_displacements(dataset: NuScenesLatentDataset) -> dict:
    """
    Planar ego displacement [Δx_long, Δy_lat] in meters for every pair, expressed
    in the ego frame at the last past frame (the prediction anchor):

      ego_past        : first past frame → last past frame
      ego_future      : last past frame  → last future frame
      past_duration   : seconds spanned by ego_past
      future_duration : seconds spanned by ego_future

    The two spans differ (7 vs 8 frame intervals for 8-frame clips), so a
    constant-velocity forecast must scale ego_past by future/past duration.
    """
    from pyquaternion import Quaternion
    import numpy as np

    nusc = dataset.nusc

    def pose(sd_token):
        return nusc.get("ego_pose", nusc.get("sample_data", sd_token)["ego_pose_token"])

    ego_past, ego_future, past_dur, future_dur = [], [], [], []
    for pair in dataset.pairs_records:
        p_start = pose(pair["past_tokens"][0])
        p_end = pose(pair["past_tokens"][-1])
        f_end = pose(pair["future_tokens"][-1])
        q_inv = Quaternion(p_end["rotation"]).inverse

        v_past = q_inv.rotate(np.array(p_end["translation"]) - np.array(p_start["translation"]))
        v_fut = q_inv.rotate(np.array(f_end["translation"]) - np.array(p_end["translation"]))
        ego_past.append([v_past[0], v_past[1]])
        ego_future.append([v_fut[0], v_fut[1]])
        past_dur.append(pair["past_timestamps"][-1] - pair["past_timestamps"][0])
        future_dur.append(pair["future_timestamps"][-1] - pair["past_timestamps"][-1])

    return {
        "ego_past": torch.tensor(ego_past, dtype=torch.float32),
        "ego_future": torch.tensor(ego_future, dtype=torch.float32),
        "past_duration": torch.tensor(past_dur, dtype=torch.float32),
        "future_duration": torch.tensor(future_dur, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# Rebuild the exact dataset a latent cache was extracted from
# ---------------------------------------------------------------------------
def dataset_from_cache(cache: dict, data_root: str | None = None, verbose: bool = False) -> NuScenesLatentDataset:
    """
    Rebuilds NuScenesLatentDataset with the cache's own sampling settings and
    checks that it yields the same pairs, in the same order, as the cache.

    Args:
        data_root: overrides cache["data_root"] when the data lives elsewhere
                   (e.g. a cache extracted on another machine).
    """
    root = data_root or cache["data_root"]
    dataset = NuScenesLatentDataset(
        dataroot=root,
        version=cache["version"],
        clip_len=cache["clip_len"],
        step=cache["step"],
        use_sweeps=cache["use_sweeps"],
        target_hz=cache["target_hz"],
        verbose=verbose,
    )
    cached = cache["pairs"]
    if len(dataset.pairs_records) != len(cached):
        raise ValueError(
            f"Dataset at {root} yields {len(dataset.pairs_records)} pairs but the cache has {len(cached)}. "
            "The data on disk differs from what was extracted; re-run extract_latents.py."
        )
    for i, (rec, ref) in enumerate(zip(dataset.pairs_records, cached)):
        past = [os.path.relpath(p, root) for p in rec["past_paths"]]
        future = [os.path.relpath(p, root) for p in rec["future_paths"]]
        if past != ref["past_paths"] or future != ref["future_paths"] or rec["scene_name"] != ref["scene_name"]:
            raise ValueError(f"Pair {i} on disk does not match the cache; re-run extract_latents.py.")
    return dataset
