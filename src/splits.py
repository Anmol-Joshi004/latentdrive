"""
splits.py — Authoritative, Log-Disjoint Data Partitioning for LatentDrive
========================================================================
P0-1 Fix: Guarantees that scenes are partitioned by their physical logfile.
A logfile represents a single continuous driving session. Scenes from the same
logfile share identical weather, lighting, camera mounting, and road surface,
and MUST NEVER be split across train, inner-val, or test sets.

Partitions:
  - train     : Driving logs used for gradient updates.
  - inner_val : Disjoint driving log(s) used for epoch selection & hyperparameter tuning.
  - test      : The official nuScenes held-out validation scenes (untouched until final eval).
"""

from nuscenes.nuscenes import NuScenes
from nuscenes.utils import splits as nusc_splits
import torch


def get_mini_splits(nusc: NuScenes) -> dict[str, list[str]]:
    """
    Computes strict log-disjoint partitions for nuScenes v1.0-mini:
      - test      : Official nuScenes mini_val scenes ('scene-0103', 'scene-0916')
      - train     : 7 scenes from distinct logs
      - inner_val : 1 scene ('scene-0796') from distinct log n015-2018-10-02-10-50-40+0800

    Logs verification:
      Log 1 (n015-2018-07-24-11-22-45+0800) -> scene-0061 [train]
      Log 2 (n008-2018-08-01-15-16-36-0400) -> scene-0103 [test - official mini_val]
      Log 3 (n008-2018-08-28-16-43-51-0400) -> scene-0553 [train]
      Log 4 (n008-2018-08-27-11-48-51-0400) -> scene-0655 [train]
      Log 5 (n008-2018-08-30-15-16-55-0400) -> scene-0757 [train]
      Log 6 (n015-2018-10-02-10-50-40+0800) -> scene-0796 [inner_val]
      Log 7 (n015-2018-10-08-15-36-50+0800) -> scene-0916 [test - official mini_val]
      Log 8 (n015-2018-11-21-19-38-26+0800) -> scene-1077, scene-1094, scene-1100 [train]
    """
    # 1. Official nuScenes mini_val scenes (Test Set)
    test_scenes = list(nusc_splits.mini_val)  # ['scene-0103', 'scene-0916']

    # 2. Candidate training scenes (Official mini_train)
    # ['scene-0061', 'scene-0553', 'scene-0655', 'scene-0757', 'scene-0796', 'scene-1077', 'scene-1094', 'scene-1100']
    official_train = list(nusc_splits.mini_train)

    # 3. Inner-validation selection: pick scene-0796 which is isolated in its own log
    inner_val_scenes = ["scene-0796"]
    train_scenes = [s for s in official_train if s not in inner_val_scenes]

    # Verify scene disjointness
    set_train = set(train_scenes)
    set_val = set(inner_val_scenes)
    set_test = set(test_scenes)

    assert set_train.isdisjoint(set_val), f"Train and Inner-Val overlap: {set_train & set_val}"
    assert set_train.isdisjoint(set_test), f"Train and Test overlap: {set_train & set_test}"
    assert set_val.isdisjoint(set_test), f"Inner-Val and Test overlap: {set_val & set_test}"

    # Verify log-level disjointness (zero cross-split session contamination)
    scene_to_log = {}
    for s in nusc.scene:
        log = nusc.get("log", s["log_token"])
        scene_to_log[s["name"]] = log["logfile"]

    train_logs = {scene_to_log[s] for s in train_scenes}
    val_logs = {scene_to_log[s] for s in inner_val_scenes}
    test_logs = {scene_to_log[s] for s in test_scenes}

    assert train_logs.isdisjoint(val_logs), f"Train and Val share logs: {train_logs & val_logs}"
    assert train_logs.isdisjoint(test_logs), f"Train and Test share logs: {train_logs & test_logs}"
    assert val_logs.isdisjoint(test_logs), f"Val and Test share logs: {val_logs & test_logs}"

    return {
        "train": train_scenes,
        "inner_val": inner_val_scenes,
        "test": test_scenes,
        "train_logs": sorted(list(train_logs)),
        "val_logs": sorted(list(val_logs)),
        "test_logs": sorted(list(test_logs)),
    }


def get_trainval_splits(nusc: NuScenes, dataroot: str | None = None) -> dict[str, list[str]]:
    """
    Computes strict log-disjoint partitions for full nuScenes (v1.0-trainval):
      - test: all scenes in official splits.val that exist on disk
      - train & inner_val: official splits.train scenes that exist on disk, carved by logfile

    Supports both full dataset (850 scenes) and partial blob downloads (e.g. 255 scenes
    from blobs 01, 02, 03) by dynamically filtering to scenes available on disk.
    """
    import os

    def scene_exists_on_disk(s_rec: dict) -> bool:
        if dataroot is None:
            return True
        try:
            first_sample = nusc.get("sample", s_rec["first_sample_token"])
            sd_token = first_sample["data"].get("CAM_FRONT")
            if not sd_token:
                return False
            first_sd = nusc.get("sample_data", sd_token)
            return os.path.exists(os.path.join(dataroot, first_sd["filename"]))
        except Exception:
            return False

    all_scenes_on_disk = [s for s in nusc.scene if scene_exists_on_disk(s)]
    print(f"  [Splits Resolver] Detected {len(all_scenes_on_disk)} / {len(nusc.scene)} scenes available on disk.")

    # Ensure candidate train scenes never share a log with test scenes
    scene_to_log = {}
    for s in all_scenes_on_disk:
        log = nusc.get("log", s["log_token"])
        scene_to_log[s["name"]] = log["logfile"]

    test_scenes = [s["name"] for s in all_scenes_on_disk if s["name"] in set(nusc_splits.val)]
    test_log_names = {scene_to_log[s] for s in test_scenes}

    candidate_train = [
        s["name"] for s in all_scenes_on_disk 
        if s["name"] in set(nusc_splits.train) and scene_to_log[s["name"]] not in test_log_names
    ]

    # Group candidate training scenes by logfile
    log_to_scenes = {}
    for s_name in candidate_train:
        log_name = scene_to_log[s_name]
        log_to_scenes.setdefault(log_name, []).append(s_name)

    logs = sorted(list(log_to_scenes.keys()))
    # Shuffled with fixed seed for unbiased, representative validation split (Audit Rec B5)
    import random
    rng = random.Random(42)
    shuffled_logs = list(logs)
    rng.shuffle(shuffled_logs)

    # 85% train logs, 15% inner-validation logs
    n_val_logs = max(1, int(len(shuffled_logs) * 0.15))
    val_logs = set(shuffled_logs[:n_val_logs])
    tr_logs = set(shuffled_logs[n_val_logs:])

    train_scenes = sorted([s for log in tr_logs for s in log_to_scenes[log]])
    inner_val_scenes = sorted([s for log in val_logs for s in log_to_scenes[log]])

    train_log_names = {scene_to_log[s] for s in train_scenes}
    val_log_names = {scene_to_log[s] for s in inner_val_scenes}
    test_log_names = {scene_to_log[s] for s in test_scenes}

    assert train_log_names.isdisjoint(val_log_names), f"Train and Val share logs: {train_log_names & val_log_names}"
    assert train_log_names.isdisjoint(test_log_names), f"Train and Test share logs: {train_log_names & test_log_names}"
    assert val_log_names.isdisjoint(test_log_names), f"Val and Test share logs: {val_log_names & test_log_names}"

    return {
        "train": train_scenes,
        "inner_val": inner_val_scenes,
        "test": test_scenes,
        "train_logs": sorted(list(train_log_names)),
        "val_logs": sorted(list(val_log_names)),
        "test_logs": sorted(list(test_log_names)),
    }


SPLIT_NAMES = ("train", "inner_val", "test")


def get_splits(nusc: NuScenes, version: str, data_root: str | None = None) -> dict[str, list[str]]:
    """Log-disjoint partitions for whichever nuScenes version is provided."""
    if "mini" in version:
        return get_mini_splits(nusc)
    return get_trainval_splits(nusc, dataroot=data_root)


def resolve_cache_splits(cache_path: str, version: str, data_root: str | None = None) -> dict[str, list[str]]:
    """Log-disjoint splits for a token cache, preferring the pre-computed 255-scene JSON when present."""
    import os
    import json

    splits_cached = os.path.join(os.path.dirname(os.path.abspath(cache_path)), "splits_trainval_255.json")
    if "255" in os.path.basename(cache_path) and os.path.exists(splits_cached):
        with open(splits_cached) as f:
            print(f"  [Splits Resolver] Loaded pre-computed log-disjoint splits from: {splits_cached}")
            return json.load(f)
    nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
    return get_splits(nusc, version, data_root=data_root)


def split_masks(scene_names: list[str], split_info: dict) -> dict[str, torch.Tensor]:
    """Returns boolean masks over cache samples for each split name."""
    import torch
    masks = {}
    for name in SPLIT_NAMES:
        members = set(split_info[name])
        masks[name] = torch.tensor([s in members for s in scene_names], dtype=torch.bool)
    return masks


def select_non_overlapping_indices(
    scene_names: list[str],
    timestamps: list[float] | None = None,
    min_spacing_s: float = 1.5,
) -> torch.Tensor:
    """
    Selects indices of pairs that do not overlap in time within the same scene.
    Prevents temporal autocorrelation from sliding-window sampling during evaluation.

    Args:
        scene_names: list of scene names for each sample
        timestamps: list of timestamps (seconds) for each sample (if None, assumes step=1)
        min_spacing_s: minimum time between consecutive selected samples (default: 1.5s)

    Returns:
        torch.Tensor of boolean mask indicating selected non-overlapping pairs.
    """
    import torch
    n = len(scene_names)
    keep = torch.zeros(n, dtype=torch.bool)
    last_time = {}

    for i in range(n):
        s = scene_names[i]
        t = timestamps[i] if timestamps is not None else float(i)
        if s not in last_time or (t - last_time[s]) >= (min_spacing_s - 1e-4):
            keep[i] = True
            last_time[s] = t

    return keep

