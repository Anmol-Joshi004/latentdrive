"""
dataset.py
----------
NuScenes Mini Dataset Loader for Latent Future Prediction.

Job:
    Takes raw nuScenes CAM_FRONT .jpg frames and returns
    clean (past_frames, future_frames) tensor pairs for V-JEPA training.

Output per sample:
    past:   Tensor [T, 3, 224, 224]  — T past frames
    future: Tensor [T, 3, 224, 224]  — T future frames (the answer key)
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from nuscenes.nuscenes import NuScenes


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMG_SIZE    = 224          # V-JEPA encoder expects 224x224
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
        dataroot (str): Path to the nuscenes_mini folder.
        version  (str): nuScenes split version. e.g. 'v1.0-mini'
        clip_len (int): Number of frames in each clip (past or future).
        step     (int): Sliding window step size between pairs.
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
        verbose:  bool = True,
    ):
        self.dataroot = dataroot
        self.clip_len = clip_len
        self.step     = step
        self.scene_indices = scene_indices
        self.use_sweeps = use_sweeps

        # Step 1: Open nuScenes database (reads all JSON metadata)
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)

        # Step 2: Collect all CAM_FRONT frame paths per scene, in time order
        self.scene_frame_paths = self._collect_frame_paths()

        # Step 3: Slide window over each scene → list of (past_paths, future_paths)
        self.pairs = self._build_pairs()

        # Step 4: Image preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),          # Resize to 224x224
            transforms.ToTensor(),                             # PIL → Tensor [3, H, W], range [0, 1]
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD) # ImageNet normalization
        ])

        if verbose:
            print(f"\n[Dataset] Scenes loaded   : {len(self.nusc.scene)}")
            print(f"[Dataset] Total pairs found: {len(self.pairs)}")
            print(f"[Dataset] Past clip length : {self.clip_len} frames")
            print(f"[Dataset] Future clip length: {self.clip_len} frames")

    # -----------------------------------------------------------------------
    # Internal: Collect CAM_FRONT frame file paths per scene
    # -----------------------------------------------------------------------
    def _collect_frame_paths(self) -> list:
        """
        For each scene, walks the linked list of samples and
        collects file paths of CAM_FRONT keyframes in time order.

        Returns:
            List of lists: [ [path1, path2, ...], [path1, ...], ... ]
            One inner list per scene.
        """
        scene_frame_paths = []
        scenes = self.nusc.scene
        if self.scene_indices is not None:
            scenes = [scenes[i] for i in self.scene_indices]

        for scene in scenes:
            paths_this_scene = []

            if self.use_sweeps:
                # Traverse fine-grained CAM_FRONT sample_data chain (includes all intermediate sweeps)
                first_sample = self.nusc.get("sample", scene["first_sample_token"])
                sd_token = first_sample["data"]["CAM_FRONT"]
                sd = self.nusc.get("sample_data", sd_token)

                while sd:
                    img_path = os.path.join(self.dataroot, sd["filename"])
                    if os.path.exists(img_path):
                        paths_this_scene.append(img_path)
                    sd = self.nusc.get("sample_data", sd["next"]) if sd["next"] else None
            else:
                # Standard keyframe traversal (samples chain @ 2 Hz)
                sample_token = scene["first_sample_token"]
                while sample_token:
                    sample = self.nusc.get("sample", sample_token)
                    cam_front_token = sample["data"]["CAM_FRONT"]
                    cam_data = self.nusc.get("sample_data", cam_front_token)

                    img_path = os.path.join(self.dataroot, cam_data["filename"])
                    if os.path.exists(img_path):
                        paths_this_scene.append(img_path)
                    sample_token = sample["next"]

            scene_frame_paths.append(paths_this_scene)

        return scene_frame_paths

    # -----------------------------------------------------------------------
    # Internal: Build sliding window (past, future) pairs
    # -----------------------------------------------------------------------
    def _build_pairs(self) -> list:
        """
        Slides a window of size (2 * clip_len) over each scene's frame list.
        First half = past frames, second half = future frames.

        Returns:
            List of tuples: [(past_paths_list, future_paths_list), ...]
        """
        pairs = []
        window = 2 * self.clip_len  # e.g. 8 past + 8 future = 16 total

        for frame_paths in self.scene_frame_paths:
            n = len(frame_paths)
            if n < window:
                # Scene too short for even one pair — skip it
                continue

            # Slide window across the scene
            for start in range(0, n - window + 1, self.step):
                past_paths   = frame_paths[start          : start + self.clip_len]
                future_paths = frame_paths[start + self.clip_len : start + window]
                pairs.append((past_paths, future_paths))

        return pairs

    # -----------------------------------------------------------------------
    # Internal: Load a list of image paths into a stacked tensor
    # -----------------------------------------------------------------------
    def _load_clip(self, paths: list) -> torch.Tensor:
        """
        Loads a list of .jpg paths, applies preprocessing,
        and stacks them into a single tensor.

        Args:
            paths: List of file paths (length = clip_len)

        Returns:
            Tensor of shape [clip_len, 3, 224, 224]
        """
        frames = []
        for path in paths:
            img = Image.open(path).convert("RGB")  # Load as RGB PIL image
            img = self.transform(img)               # Resize + ToTensor + Normalize
            frames.append(img)

        return torch.stack(frames, dim=0)  # [T, 3, 224, 224]

    # -----------------------------------------------------------------------
    # PyTorch Dataset interface
    # -----------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        past_paths, future_paths = self.pairs[idx]

        past   = self._load_clip(past_paths)    # [T, 3, 224, 224]
        future = self._load_clip(future_paths)  # [T, 3, 224, 224]

        return {
            "past":         past,           # Input  → encoder will compress this
            "future":       future,         # Target → model must predict this
            "past_paths":   past_paths,     # For debugging / visualization
            "future_paths": future_paths,   # For debugging / visualization
        }
