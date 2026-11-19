"""
demo_engine.py — Inference + geometry backend for the LatentDrive demos
=======================================================================
  LatentPlanner  : checkpoint → (tokens, causal kinematics) → K candidate plans.
                   Mirrors eval_test.py exactly: standardized causal actions,
                   constant-velocity prior for the residual decoder, and
                   top-1 mode = argmax of the mode scorer.
  DemoDataset    : nuScenes token cache + metadata (images, ego poses, CAM_FRONT
                   calibration) for the replay dashboard in app.py.
  predict_pair() : one dashboard frame: all modes, ground truth, hindsight
                   check, controller preview, and camera-image projection.

Used by app.py (nuScenes replay) and carla_demo.py (closed loop).
"""

import os
import time

import numpy as np
import torch
from pyquaternion import Quaternion

from src.common import get_device
from src.control import TrajectoryTracker, plan_from_waypoints, simulate_tracking, tracking_error
from src.metrics import constant_velocity_trajectory


def device_sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
class LatentPlanner:
    """
    Without a checkpoint the planner falls back to the constant-velocity prior
    (one mode) so the dashboard still runs; `trained` reports which one is live.
    """

    def __init__(self, ckpt_path: str | None = None, device: torch.device | None = None,
                 load_encoder: bool = False, dt: float = 0.5, num_waypoints: int = 3):
        self.device = device or get_device()
        self.dt = dt
        self.num_waypoints = num_waypoints
        self.model = None
        self.action_stats = None
        self.use_actions = False
        self.info = {"trained": False, "label": "Constant-velocity prior (no checkpoint)"}

        if ckpt_path:
            from src.model import load_token_world_model

            model, pred_cfg, dec_cfg, ckpt = load_token_world_model(
                ckpt_path, device=self.device, load_encoder=load_encoder
            )
            self.model = model
            self.num_waypoints = dec_cfg.num_queries
            self.use_actions = pred_cfg.use_action_cond and pred_cfg.action_mode != "none"
            stats = ckpt.get("action_stats", pred_cfg.action_stats)
            self.action_stats = stats if pred_cfg.standardize_actions else None
            self.info = {
                "trained": True,
                "label": f"{pred_cfg.predictor_type} · epoch {ckpt.get('epoch', '?')}",
                "checkpoint": os.path.basename(ckpt_path),
                "predictor_type": pred_cfg.predictor_type,
                "num_modes": model.trajectory_decoder.num_modes,
                "residual_decoder": model.use_residual_decoder,
                "action_mode": pred_cfg.action_mode,
                "val_metrics": {k: v for k, v in ckpt.get("metrics", {}).items()
                                if isinstance(v, (int, float))},
            }

    @property
    def has_encoder(self) -> bool:
        return self.model is not None and self.model.encoder is not None

    @torch.no_grad()
    def encode(self, clip: torch.Tensor) -> torch.Tensor:
        """[8, 3, 384, 384] ImageNet-normalized clip → [144, 768] tokens."""
        if not self.has_encoder:
            raise RuntimeError("Planner was created without the V-JEPA encoder (load_encoder=False).")
        tokens, _ = self.model.encoder.forward_tokens(clip.unsqueeze(0).to(self.device), pool_spatial=True)
        return tokens[0]

    @torch.no_grad()
    def plan(self, tokens: torch.Tensor | None, speed: float, yaw_rate: float) -> dict:
        """
        Args:
            tokens:   [144, 768] past-clip tokens (ignored by the CV fallback)
            speed:    causal forward speed v_x over the last keyframe interval (m/s)
            yaw_rate: causal yaw rate ω_z over the same interval (rad/s)
        Returns:
            modes [K, M, 2], probs [K], best, cv_prior [M, 2], velocity_probe, latency_ms
        """
        spd = torch.tensor([float(speed)], device=self.device)
        yaw = torch.tensor([float(yaw_rate)], device=self.device)
        cv_prior = constant_velocity_trajectory(spd, yaw, dt=self.dt, num_steps=self.num_waypoints)

        if self.model is None:
            cv = cv_prior[0].cpu().numpy()
            return {"modes": cv[None], "probs": np.ones(1), "best": 0, "cv_prior": cv,
                    "velocity_probe": None, "latency_ms": 0.0}

        if self.action_stats is not None:
            spd_in = (spd - self.action_stats["spd_mean"]) / self.action_stats["spd_std"]
            yaw_in = (yaw - self.action_stats["yaw_mean"]) / self.action_stats["yaw_std"]
        else:
            spd_in, yaw_in = spd, yaw
        actions = torch.stack([spd_in, yaw_in], dim=-1) if self.use_actions else None

        x = tokens.float().unsqueeze(0).to(self.device)
        device_sync(self.device)
        t0 = time.perf_counter()
        _, wps, vel, logits = self.model.forward_from_tokens(
            x, actions=actions, return_all_modes=True, cv_prior=cv_prior
        )
        device_sync(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        vel = vel[0].cpu().numpy()
        if self.action_stats is not None:
            vel = np.array([vel[0] * self.action_stats["spd_std"] + self.action_stats["spd_mean"],
                            vel[1] * self.action_stats["yaw_std"] + self.action_stats["yaw_mean"]])
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        return {
            "modes": wps[0].cpu().numpy(),
            "probs": probs,
            "best": int(np.argmax(probs)),
            "cv_prior": cv_prior[0].cpu().numpy(),
            "velocity_probe": {"speed": float(vel[0]), "yaw_rate": float(vel[1])},
            "latency_ms": latency_ms,
        }


# ---------------------------------------------------------------------------
# Camera projection
# ---------------------------------------------------------------------------
def densify_path(xy: np.ndarray, step_m: float = 0.25) -> np.ndarray:
    pts = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * k / n)
    return np.asarray(pts)


def project_ground_path(xy_ego: np.ndarray, calib: dict, near_m: float = 0.5) -> list[list[float]]:
    """
    Projects a ground-plane path (ego frame, z = 0) into the CAM_FRONT image.
    Points closer than `near_m` in front of the camera are dropped.
    Returns [[u, v], ...] in pixels.
    """
    path = densify_path(np.asarray(xy_ego, dtype=np.float64))
    pts = np.column_stack([path, np.zeros(len(path))])
    pts_cam = (pts - calib["t"]) @ calib["R"]          # R maps camera → ego, so R^T maps back
    keep = pts_cam[:, 2] > near_m
    pts_cam = pts_cam[keep]
    if len(pts_cam) < 2:
        return []
    uvw = pts_cam @ calib["K"].T
    uv = uvw[:, :2] / uvw[:, 2:3]
    return [[round(float(u), 1), round(float(v), 1)] for u, v in uv]


# ---------------------------------------------------------------------------
# nuScenes replay dataset
# ---------------------------------------------------------------------------
class DemoDataset:
    """Joins the token cache with nuScenes metadata (images, poses, calibration)."""

    def __init__(self, cache_path: str, data_root: str, version: str = "v1.0-mini"):
        from nuscenes.nuscenes import NuScenes
        from src.splits import get_splits

        self.data_root = data_root
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.tokens_past = cache["tokens_past"]
        self.waypoints = cache["waypoints"].numpy()
        self.speed = (cache["past_speed"] if "past_speed" in cache else cache["ego_speed"]).numpy()
        self.yaw_rate = (cache["past_yaw_rate"] if "past_yaw_rate" in cache else cache["ego_yaw_rate"]).numpy()
        self.scene_names = list(cache["scene_names"])
        self.timestamps = np.asarray(cache["timestamps"], dtype=np.float64)
        self.dt = float(cache.get("dt", 0.5))
        self.clip_len = int(cache.get("clip_len", 8))

        self.nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
        split_info = get_splits(self.nusc, version, data_root)
        self.scene_split = {}
        for split in ("train", "inner_val", "test"):
            for s in split_info[split]:
                self.scene_split[s] = split

        self.keyframes = {}
        self.scene_meta = {}
        for scene in self.nusc.scene:
            log = self.nusc.get("log", scene["log_token"])
            self.scene_meta[scene["name"]] = {
                "name": scene["name"],
                "description": scene["description"],
                "location": log["location"],
                "split": self.scene_split.get(scene["name"], "unused"),
            }
            self.keyframes[scene["name"]] = self._scene_keyframes(scene)

        # Pair index → (scene, anchor keyframe index); anchors matched by sample timestamp
        self.pair_anchor = {}
        self.scene_pairs = {}
        for i, (s, ts) in enumerate(zip(self.scene_names, self.timestamps)):
            kf_ts = np.array([k["timestamp"] for k in self.keyframes[s]])
            j = int(np.argmin(np.abs(kf_ts - ts)))
            if abs(kf_ts[j] - ts) > 1e-3:
                continue
            self.pair_anchor[i] = (s, j)
            self.scene_pairs.setdefault(s, []).append(i)
        for s in self.scene_pairs:
            self.scene_pairs[s].sort(key=lambda i: self.timestamps[i])
        self.anchor_pair = {v: k for k, v in self.pair_anchor.items()}

    def _scene_keyframes(self, scene: dict) -> list[dict]:
        frames = []
        token = scene["first_sample_token"]
        while token:
            sample = self.nusc.get("sample", token)
            sd = self.nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            pose = self.nusc.get("ego_pose", sd["ego_pose_token"])
            cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            frames.append({
                "timestamp": sample["timestamp"] / 1e6,
                "filename": sd["filename"],
                "image_size": [sd["width"], sd["height"]],
                "t": np.array(pose["translation"], dtype=np.float64),
                "q": Quaternion(pose["rotation"]),
                "calib": {
                    "t": np.array(cs["translation"], dtype=np.float64),
                    "R": Quaternion(cs["rotation"]).rotation_matrix,
                    "K": np.array(cs["camera_intrinsic"], dtype=np.float64),
                },
            })
            token = sample["next"]
        return frames

    def scenes(self) -> list[dict]:
        out = []
        for name, meta in self.scene_meta.items():
            if name in self.scene_pairs:
                out.append({**meta, "num_pairs": len(self.scene_pairs[name])})
        return out

    def frame_to_anchor(self, scene: str, kf_idx: int, points: np.ndarray, src_kf: int) -> np.ndarray:
        """Re-expresses [N, 2] ground points from keyframe `src_kf`'s ego frame in `kf_idx`'s."""
        kfs = self.keyframes[scene]
        src, dst = kfs[src_kf], kfs[kf_idx]
        out = []
        for x, y in np.asarray(points).reshape(-1, 2):
            g = src["q"].rotate(np.array([x, y, 0.0])) + src["t"]
            out.append(dst["q"].inverse.rotate(g - dst["t"])[:2])
        return np.asarray(out)

    def past_positions(self, scene: str, kf_idx: int) -> np.ndarray:
        kfs = self.keyframes[scene]
        idx = list(range(max(0, kf_idx - self.clip_len + 1), kf_idx))
        if not idx:
            return np.zeros((0, 2))
        anchor = kfs[kf_idx]
        return np.asarray([anchor["q"].inverse.rotate(kfs[k]["t"] - anchor["t"])[:2] for k in idx])


# ---------------------------------------------------------------------------
# Dashboard frame
# ---------------------------------------------------------------------------
def _r(a, nd: int = 3):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def predict_pair(ds: DemoDataset, planner: LatentPlanner, pair_idx: int,
                 tracker: TrajectoryTracker | None = None) -> dict:
    scene, kf = ds.pair_anchor[pair_idx]
    frame = ds.keyframes[scene][kf]
    speed, yaw_rate = float(ds.speed[pair_idx]), float(ds.yaw_rate[pair_idx])
    gt = ds.waypoints[pair_idx]

    out = planner.plan(ds.tokens_past[pair_idx], speed, yaw_rate)
    modes, best = out["modes"], out["best"]
    sel = modes[best]
    origin = np.zeros((1, 2))

    # Plans and the controller that would execute the selected one
    plan_sel = plan_from_waypoints(sel, dt=ds.dt, v0=speed)
    plan_gt = plan_from_waypoints(gt, dt=ds.dt, v0=speed)
    t0 = time.perf_counter()
    tracker = tracker or TrajectoryTracker()
    preview = simulate_tracking(plan_sel, v0=speed, tracker=tracker)
    tracker.reset()
    first_cmd = tracker.control(plan_sel.xy, plan_sel, 0.0, speed, 0.05)
    control_ms = (time.perf_counter() - t0) * 1000.0
    track_err = tracking_error(preview, plan_sel)

    # Hindsight: the plan made 1.5 s ago, re-expressed in the current frame.
    # Its final waypoint should land on the current ego origin.
    hindsight = None
    back = kf - ds.waypoints.shape[1]
    prev_pair = ds.anchor_pair.get((scene, back))
    if prev_pair is not None:
        prev = planner.plan(ds.tokens_past[prev_pair], float(ds.speed[prev_pair]), float(ds.yaw_rate[prev_pair]))
        prev_path = np.vstack([origin, prev["modes"][prev["best"]]])
        prev_cur = ds.frame_to_anchor(scene, kf, prev_path, back)
        hindsight = {
            "path": _r(prev_cur),
            "endpoint_error_m": round(float(np.linalg.norm(prev_cur[-1])), 3),
            "made_at_frame": back,
        }

    d = np.linalg.norm(modes - gt[None], axis=-1)       # [K, M]
    cv_d = np.linalg.norm(out["cv_prior"] - gt, axis=-1)
    calib = frame["calib"]

    return {
        "pair_idx": pair_idx,
        "scene": scene,
        "split": ds.scene_meta[scene]["split"],
        "frame_index": kf,
        "num_frames": len(ds.keyframes[scene]),
        "timestamp": round(frame["timestamp"] - ds.keyframes[scene][0]["timestamp"], 2),
        "image_url": "/image/" + frame["filename"],
        "image_size": frame["image_size"],
        "planner": planner.info,
        "dt": ds.dt,
        "modes": _r(modes),
        "probs": _r(out["probs"], 4),
        "selected": best,
        "cv_prior": _r(out["cv_prior"]),
        "gt": _r(gt),
        "past": _r(ds.past_positions(scene, kf)),
        "hindsight": hindsight,
        "inputs": {"speed": round(speed, 3), "yaw_rate": round(yaw_rate, 4)},
        "velocity_probe": out["velocity_probe"],
        "profiles": {
            "t": _r(plan_sel.t, 2),
            "pred_speed": _r(plan_sel.speed),
            "gt_speed": _r(plan_gt.speed),
            "exec_speed": _r(np.interp(plan_sel.t, preview["t"], preview["speed"])),
            "pred_heading_deg": _r(np.degrees(plan_sel.heading), 2),
            "gt_heading_deg": _r(np.degrees(plan_gt.heading), 2),
        },
        "metrics": {
            "ade": round(float(d[best].mean()), 3),
            "fde": round(float(d[best, -1]), 3),
            "min_ade": round(float(d.mean(axis=1).min()), 3),
            "min_fde": round(float(d[:, -1].min()), 3),
            "cv_ade": round(float(cv_d.mean()), 3),
            "cv_fde": round(float(cv_d[-1]), 3),
        },
        "control": {
            "first": first_cmd.to_dict(),
            "executed": _r(preview["xy"][::2]),
            "t": _r(preview["t"][1:], 2),
            "steer": _r(preview["steer"]),
            "throttle": _r(preview["throttle"]),
            "brake": _r(preview["brake"]),
            "tracking_error_m": _r(track_err),
        },
        "camera": {
            "modes": [project_ground_path(np.vstack([origin, m]), calib) for m in modes],
            "gt": project_ground_path(np.vstack([origin, gt]), calib),
            "cv": project_ground_path(np.vstack([origin, out["cv_prior"]]), calib),
            "executed": project_ground_path(preview["xy"], calib),
        },
        "latency": {
            "planner_ms": round(out["latency_ms"], 2),
            "control_ms": round(control_ms, 2),
        },
    }
