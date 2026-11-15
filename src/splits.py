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


def get_trainval_splits(nusc: NuScenes) -> dict[str, list[str]]:
    """
    Computes strict log-disjoint partitions for full nuScenes (v1.0-trainval):
      - test: all scenes in official splits.val
      - train & inner_val: official splits.train carved by logfile
    """
    test_scenes = [s["name"] for s in nusc.scene if s["name"] in set(nusc_splits.val)]
    candidate_train = [s["name"] for s in nusc.scene if s["name"] in set(nusc_splits.train)]

    # Group candidate training scenes by logfile
    log_to_scenes = {}
    for s_name in candidate_train:
        s_rec = next(s for s in nusc.scene if s["name"] == s_name)
        log_name = nusc.get("log", s_rec["log_token"])["logfile"]
        log_to_scenes.setdefault(log_name, []).append(s_name)

    logs = sorted(list(log_to_scenes.keys()))
    # 85% train logs, 15% inner-validation logs
    n_val_logs = max(1, int(len(logs) * 0.15))
    val_logs = set(logs[:n_val_logs])
    tr_logs = set(logs[n_val_logs:])

    train_scenes = [s for log in tr_logs for s in log_to_scenes[log]]
    inner_val_scenes = [s for log in val_logs for s in log_to_scenes[log]]

    assert set(train_scenes).isdisjoint(set(inner_val_scenes))
    assert set(train_scenes).isdisjoint(set(test_scenes))
    assert set(inner_val_scenes).isdisjoint(set(test_scenes))

    return {
        "train": train_scenes,
        "inner_val": inner_val_scenes,
        "test": test_scenes,
    }
