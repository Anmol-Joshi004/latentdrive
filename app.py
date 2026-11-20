"""V2 offline replay and live MetaDrive closed-loop trajectory demonstration."""

import os
import sys
import json
import bisect
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path & Model Setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.splits import get_splits, nusc_splits
from src.dataset import NuScenesLatentDataset
from src.model import VJEPAEncoder, load_token_world_model
from src.metadrive_sim import (
    MetaDriveSimulationError,
    MetaDriveSimulator,
    validate_scene_payload,
)
from src.metrics import constant_velocity_trajectory
from src.common import get_device

_ARTIFACT_ROOT = os.path.join(os.path.expanduser("~"), "latentdrive-artifacts")
_DEFAULT_CACHE = os.path.join(_ARTIFACT_ROOT, "data", "tokens_144_cache_680scenes_causal.pt")
if not os.path.isfile(_DEFAULT_CACHE):
    _DEFAULT_CACHE = os.path.join(_PROJECT_ROOT, "data", "tokens_144_cache_680scenes_causal.pt")

_DEFAULT_CHECKPOINT = os.path.join(
    _ARTIFACT_ROOT, "checkpoints", "best_model_custom_ac_v3_residual_anchor.pt"
)
if not os.path.isfile(_DEFAULT_CHECKPOINT):
    _DEFAULT_CHECKPOINT = os.path.join(
        _PROJECT_ROOT, "results", "checkpoints", "best_model_custom_ac_v3_residual_anchor.pt"
    )

_DEFAULT_ENCODER_CHECKPOINT = os.path.join(
    _ARTIFACT_ROOT, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt"
)
if not os.path.isfile(_DEFAULT_ENCODER_CHECKPOINT):
    _DEFAULT_ENCODER_CHECKPOINT = os.path.join(
        _PROJECT_ROOT, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt"
    )

DATA_ROOT = os.environ.get(
    "LATENTDRIVE_DATA_ROOT", os.path.join(_PROJECT_ROOT, "data", "nuscenes")
)
CACHE_PATH = os.environ.get("LATENTDRIVE_TOKEN_CACHE", _DEFAULT_CACHE)
CKPT_PATH = os.environ.get("LATENTDRIVE_CHECKPOINT", _DEFAULT_CHECKPOINT)
ENCODER_CHECKPOINT_PATH = os.environ.get(
    "LATENTDRIVE_ENCODER_CHECKPOINT", _DEFAULT_ENCODER_CHECKPOINT
)
VERSION = os.environ.get("LATENTDRIVE_NUSCENES_VERSION", "v1.0-trainval")

# Global loaded assets
DEVICE = get_device()
MODEL = None
DATASET = None
CACHE_DATA = None
PREDICTOR_CONFIG = None
CHECKPOINT = None
ACTION_STATS = None
SPLIT_INFO = None
SCENE_FRAME_CACHE_ROWS = {}
CACHE_SCENE_ROWS = {}
CACHE_SCENE_NAMES = []
DATA_MODE = "cache_only"
TRAIN_MEAN_WAYPOINTS = None
CLIP_LEN = 8
CKPT_INFO = {}
METADRIVE_SIMULATOR = None
METADRIVE_SIMULATOR_LOCK = threading.Lock()
LIVE_ENCODER = None
LIVE_ENCODER_LOCK = threading.Lock()
MODEL_INFERENCE_LOCK = threading.Lock()


def device_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def _get_live_encoder():
    global LIVE_ENCODER
    with LIVE_ENCODER_LOCK:
        if LIVE_ENCODER is None:
            if not os.path.isfile(ENCODER_CHECKPOINT_PATH):
                raise FileNotFoundError(
                    "The V-JEPA encoder checkpoint is missing. Set "
                    "LATENTDRIVE_ENCODER_CHECKPOINT to vjepa2_1_vitb_dist_vitG_384.pt."
                )
            LIVE_ENCODER = VJEPAEncoder(ckpt_path=ENCODER_CHECKPOINT_PATH).to(DEVICE)
            LIVE_ENCODER.eval()
        return LIVE_ENCODER


def _predict_metadrive_trajectory(
    camera_frames: list[np.ndarray],
    speed_mps: float,
    yaw_rate_rad_s: float,
) -> dict:
    if MODEL is None or PREDICTOR_CONFIG is None:
        raise RuntimeError("The trajectory predictor has not been initialized.")
    if len(camera_frames) != 8:
        raise ValueError(f"V-JEPA expects eight recent camera frames, got {len(camera_frames)}.")

    frames = np.stack(camera_frames, axis=0)
    if frames.shape != (8, 384, 384, 3) or frames.dtype != np.uint8:
        raise ValueError(f"Expected eight 384x384 RGB frames, got {frames.shape} {frames.dtype}.")

    with MODEL_INFERENCE_LOCK:
        encoder = _get_live_encoder()
        device_sync()
        inference_started = time.perf_counter()
        clip = torch.from_numpy(frames).to(DEVICE, dtype=torch.float32)
        clip = clip.permute(0, 3, 1, 2).div_(255.0)
        mean = clip.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = clip.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        clip = ((clip - mean) / std).unsqueeze(0)

        speed = torch.tensor([speed_mps], dtype=torch.float32, device=DEVICE)
        yaw_rate = torch.tensor([yaw_rate_rad_s], dtype=torch.float32, device=DEVICE)
        actions = None
        if getattr(PREDICTOR_CONFIG, "use_action_cond", True):
            actions = torch.stack((speed, yaw_rate), dim=-1)
            if getattr(PREDICTOR_CONFIG, "standardize_actions", True):
                if not ACTION_STATS:
                    raise RuntimeError("The action-conditioned checkpoint has no action normalization stats.")
                actions[:, 0] = (
                    actions[:, 0] - float(ACTION_STATS["spd_mean"])
                ) / float(ACTION_STATS["spd_std"])
                actions[:, 1] = (
                    actions[:, 1] - float(ACTION_STATS["yaw_mean"])
                ) / float(ACTION_STATS["yaw_std"])

        with torch.inference_mode():
            tokens_past, _ = encoder.forward_tokens(clip, pool_spatial=True)
            cv_prior = constant_velocity_trajectory(
                speed,
                yaw_rate,
                dt=MetaDriveSimulator.TRAJECTORY_WAYPOINT_INTERVAL_SECONDS,
                num_steps=3,
            )
            _, candidate_paths, _, mode_logits = MODEL.forward_from_tokens(
                tokens_past.float(),
                actions=actions,
                return_all_modes=True,
                cv_prior=cv_prior,
            )
        device_sync()
        probabilities = F.softmax(mode_logits[0], dim=-1)
        selected_mode = int(mode_logits[0].argmax().item())
        return {
            "predicted_path": candidate_paths[0, selected_mode].detach().cpu().tolist(),
            "selected_mode": selected_mode,
            "num_modes": int(candidate_paths.shape[1]),
            "selected_mode_probability": float(probabilities[selected_mode].item()),
            "inference_latency_ms": (time.perf_counter() - inference_started) * 1000.0,
        }


def init_engine():
    global MODEL, DATASET, CACHE_DATA, PREDICTOR_CONFIG, CHECKPOINT, ACTION_STATS
    global SPLIT_INFO, SCENE_FRAME_CACHE_ROWS, CACHE_SCENE_ROWS, CACHE_SCENE_NAMES
    global DATA_MODE, TRAIN_MEAN_WAYPOINTS, CLIP_LEN, CKPT_INFO
    print("[Engine] Initializing LatentDrive V2 trajectory demo...")

    for label, path in (
        ("V2 token cache", CACHE_PATH),
        ("V2 model checkpoint", CKPT_PATH),
    ):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} not found at {path}")

    CACHE_DATA = torch.load(CACHE_PATH, map_location="cpu", weights_only=False, mmap=True)
    required_keys = (
        "tokens_past", "waypoints", "past_speed", "past_yaw_rate",
        "scene_names", "timestamps", "dt_past",
    )
    missing_keys = [key for key in required_keys if key not in CACHE_DATA]
    if missing_keys:
        raise KeyError(f"V2 token cache is missing required causal demo fields: {missing_keys}")
    n_samples = len(CACHE_DATA["scene_names"])
    if any(len(CACHE_DATA[key]) != n_samples for key in required_keys):
        raise ValueError("V2 token cache fields have inconsistent sample counts.")
    if CACHE_DATA["tokens_past"].ndim != 3 or tuple(CACHE_DATA["tokens_past"].shape[1:]) != (144, 768):
        raise ValueError(
            f"Expected tokens_past shape [N, 144, 768], got {tuple(CACHE_DATA['tokens_past'].shape)}"
        )
    if CACHE_DATA["waypoints"].ndim != 3 or tuple(CACHE_DATA["waypoints"].shape[1:]) != (3, 2):
        raise ValueError(
            f"Expected waypoints shape [N, 3, 2], got {tuple(CACHE_DATA['waypoints'].shape)}"
        )
    CLIP_LEN = int(CACHE_DATA.get("clip_len", CLIP_LEN))
    cache_version = CACHE_DATA.get("version", VERSION)
    dataset_version = os.environ.get("LATENTDRIVE_NUSCENES_VERSION") or cache_version

    rows_by_scene = {}
    for row_idx, scene_name in enumerate(CACHE_DATA["scene_names"]):
        rows_by_scene.setdefault(scene_name, []).append(row_idx)
    CACHE_SCENE_NAMES = sorted(rows_by_scene)
    CACHE_SCENE_ROWS = {
        scene_idx: sorted(
            rows_by_scene[scene_name],
            key=lambda row_idx: float(CACHE_DATA["timestamps"][row_idx]),
        )
        for scene_idx, scene_name in enumerate(CACHE_SCENE_NAMES)
    }

    MODEL, PREDICTOR_CONFIG, _, CHECKPOINT = load_token_world_model(
        CKPT_PATH, device=DEVICE, load_encoder=False
    )
    if getattr(PREDICTOR_CONFIG, "action_mode", "causal_past") == "oracle_future":
        raise ValueError("The demo refuses a checkpoint configured with future-derived oracle actions.")
    action_stats = CHECKPOINT.get(
        "action_stats", getattr(PREDICTOR_CONFIG, "action_stats", None)
    )
    if (
        getattr(PREDICTOR_CONFIG, "use_action_cond", True)
        and getattr(PREDICTOR_CONFIG, "standardize_actions", True)
        and not action_stats
    ):
        raise KeyError("Checkpoint standardizes actions but has no saved training action_stats.")
    if getattr(PREDICTOR_CONFIG, "use_action_cond", True) and getattr(
        PREDICTOR_CONFIG, "standardize_actions", True
    ):
        required_stats = ("spd_mean", "spd_std", "yaw_mean", "yaw_std")
        missing_stats = [key for key in required_stats if key not in action_stats]
        if missing_stats:
            raise KeyError(f"Checkpoint action_stats is missing required values: {missing_stats}")
        if float(action_stats["spd_std"]) <= 0 or float(action_stats["yaw_std"]) <= 0:
            raise ValueError("Checkpoint action standard deviations must be positive.")
    ACTION_STATS = action_stats
    CKPT_INFO = {
        "epoch": CHECKPOINT.get("epoch", "?"),
        "model_type": getattr(PREDICTOR_CONFIG, "predictor_type", "custom_ac"),
    }

    metadata_root = os.path.join(DATA_ROOT, dataset_version)
    if os.path.isfile(os.path.join(metadata_root, "scene.json")):
        DATASET = NuScenesLatentDataset(
            dataroot=DATA_ROOT,
            version=dataset_version,
            clip_len=CLIP_LEN,
            step=1,
            verbose=False,
        )
        SPLIT_INFO = get_splits(DATASET.nusc, dataset_version, data_root=DATA_ROOT)

        scene_timestamps = {}
        for row_idx, (scene_name, timestamp) in enumerate(
            zip(CACHE_DATA["scene_names"], CACHE_DATA["timestamps"])
        ):
            scene_timestamps.setdefault(scene_name, []).append((float(timestamp), row_idx))
        for entries in scene_timestamps.values():
            entries.sort()

        SCENE_FRAME_CACHE_ROWS = {}
        for dataset_idx, record in enumerate(DATASET.scene_frame_records):
            entries = scene_timestamps.get(record["scene_name"], [])
            if not entries:
                continue
            times = [entry[0] for entry in entries]
            frame_to_row = {}
            for frame_idx, frame in enumerate(record["frames"]):
                if frame_idx < CLIP_LEN - 1:
                    continue
                timestamp = float(frame["timestamp"])
                pos = bisect.bisect_left(times, timestamp)
                candidates = entries[max(0, pos - 1):min(len(entries), pos + 1)]
                if not candidates:
                    continue
                matched_time, row_idx = min(candidates, key=lambda item: abs(item[0] - timestamp))
                if abs(matched_time - timestamp) <= 0.15:
                    frame_to_row[frame_idx] = row_idx
            if frame_to_row:
                SCENE_FRAME_CACHE_ROWS[dataset_idx] = frame_to_row

        if SCENE_FRAME_CACHE_ROWS:
            DATA_MODE = "camera_replay"
            train_scenes = set(SPLIT_INFO["train"])
            train_rows = torch.tensor(
                [scene_name in train_scenes for scene_name in CACHE_DATA["scene_names"]],
                dtype=torch.bool,
            )
            if train_rows.any():
                TRAIN_MEAN_WAYPOINTS = CACHE_DATA["waypoints"][train_rows].float().mean(dim=0)
        else:
            DATASET = None
            SPLIT_INFO = None
            print("  No cache-aligned camera frames; using cache-only replay.")
    else:
        DATASET = None
        SPLIT_INFO = None
        SCENE_FRAME_CACHE_ROWS = {}
        print("  nuScenes metadata not found; using cache-only replay.")

    MODEL.eval()
    print(f"  Device           : {DEVICE}")
    print(f"  Replay mode      : {DATA_MODE}")
    print(f"  Dataset version  : {dataset_version}")
    print(f"  Cache samples    : {n_samples}")
    print(f"  Cache scenes     : {len(CACHE_SCENE_NAMES)}")
    print(f"  Checkpoint       : {CKPT_PATH} (epoch {CKPT_INFO['epoch']})")


# ---------------------------------------------------------------------------
# Web Application Handler
# ---------------------------------------------------------------------------

class LatentCockpitHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/favicon.ico" or "apple-touch" in path:
            self.send_response(204)
            self.end_headers()
            return
        elif path == "/" or path == "/index.html":
            self._serve_html()
        elif path == "/api/status":
            self._serve_json({
                "status": "ONLINE",
                "device": str(DEVICE),
                "model": f"V2 token predictor ({CKPT_INFO.get('model_type', 'unknown')})",
                "checkpoint_epoch": CKPT_INFO.get("epoch", "?"),
                "conditioning": getattr(PREDICTOR_CONFIG, "action_mode", "unknown"),
                "data_mode": DATA_MODE,
                "has_train_mean": TRAIN_MEAN_WAYPOINTS is not None,
                "prediction_horizon_seconds": float(CACHE_DATA.get("horizon_s", 1.5)),
                "cache_samples": len(CACHE_DATA["scene_names"]),
            })
        elif path == "/api/metadrive/status":
            self._serve_json(
                METADRIVE_SIMULATOR.status()
                if METADRIVE_SIMULATOR is not None
                else MetaDriveSimulator.initial_status()
            )
        elif path == "/api/metadrive/frame.jpg":
            self._serve_metadrive_frame()
        elif path == "/api/metadrive/camera.jpg":
            self._serve_metadrive_camera_frame()
        elif path == "/api/scenes":
            self._serve_scenes()
        elif path.startswith("/api/scene/"):
            try:
                scene_idx = int(path.split("/")[-1])
            except ValueError:
                self.send_error(400, "Invalid scene index")
                return
            self._serve_scene_detail(scene_idx)
        elif path.startswith("/image/"):
            # Point 21: Prohibit directory traversal attacks
            rel_path = urllib.parse.unquote(path[len("/image/"):])
            full_path = os.path.abspath(os.path.join(DATA_ROOT, rel_path))
            data_root_abs = os.path.abspath(DATA_ROOT)
            if not full_path.startswith(data_root_abs + os.sep) and full_path != data_root_abs:
                self.send_error(403, "Access Denied: Path Traversal Prohibited")
                return
            if not os.path.exists(full_path):
                self.send_error(404, "Image Not Found")
                return
            self._serve_image(full_path)
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/api/metadrive/stop":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self.send_error(400, "Invalid Content-Length")
                return
            if content_length > 4096:
                self.send_error(413, "Payload Too Large")
                return
            if content_length:
                self.rfile.read(content_length)
            req = {}
        elif path in {"/api/simulate", "/api/metadrive/start"}:
            try:
                content_length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self.send_error(400, "Invalid Content-Length")
                return
            if content_length <= 0:
                self.send_error(400, "Request body is empty")
                return
            if content_length > 4096:
                self.send_error(413, "Payload Too Large")
                return
            try:
                req = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.send_error(400, "Request body must be valid JSON")
                return
            if not isinstance(req, dict):
                self.send_error(400, "Request body must be a JSON object")
                return
        else:
            self.send_error(404, "Not Found")
            return

        if path == "/api/simulate":
            self._handle_simulate(req)
        elif path == "/api/metadrive/start":
            self._handle_metadrive_start(req)
        else:
            self._handle_metadrive_stop()

    # -----------------------------------------------------------------------
    # Endpoints logic
    # -----------------------------------------------------------------------

    def _serve_scenes(self):
        if DATA_MODE == "cache_only":
            version = str(CACHE_DATA.get("version", VERSION))
            test_scenes = set(nusc_splits.mini_val if "mini" in version else nusc_splits.val)
            self._serve_json([
                {
                    "id": scene_idx,
                    "name": scene_name,
                    "title": scene_name,
                    "description": (
                        "Official nuScenes held-out validation scene."
                        if scene_name in test_scenes
                        else "Cached scene; split cannot be verified without nuScenes metadata."
                    ),
                    "split": (
                        "Held-Out Test"
                        if scene_name in test_scenes
                        else "Split unknown"
                    ),
                    "samples": len(CACHE_SCENE_ROWS[scene_idx]),
                }
                for scene_idx, scene_name in enumerate(CACHE_SCENE_NAMES)
            ])
            return

        scenes_info = []
        split_names = {
            "test": "Held-Out Test",
            "inner_val": "Inner-Val",
            "train": "Train",
        }
        scene_split = {
            name: split
            for split in ("train", "inner_val", "test")
            for name in SPLIT_INFO[split]
        }

        for i, s in enumerate(DATASET.scenes):
            valid_anchor_frames = SCENE_FRAME_CACHE_ROWS.get(i)
            if not valid_anchor_frames:
                continue
            log = DATASET.nusc.get("log", s["log_token"])
            location = log.get("location", "Unknown Location")
            clean_loc = location.replace("-", " ").title()
            split = scene_split.get(s["name"])
            if split is None:
                continue

            scenes_info.append({
                "id": i,
                "name": s["name"],
                "title": f"{s['name']}: {clean_loc}",
                "description": s["description"],
                "location": clean_loc,
                "split": split_names[split],
                "samples": len(valid_anchor_frames),
            })
        self._serve_json(scenes_info)

    def _serve_scene_detail(self, scene_idx: int):
        if DATA_MODE == "cache_only":
            if scene_idx not in CACHE_SCENE_ROWS:
                self.send_error(400, "Invalid scene index")
                return
            row_indices = CACHE_SCENE_ROWS[scene_idx]
            self._serve_json({
                "scene_idx": scene_idx,
                "frames": [],
                "timestamps": [float(CACHE_DATA["timestamps"][row]) for row in row_indices],
                "valid_anchor_frames": row_indices,
                "past_motion": [
                    {
                        "speed_mps": float(CACHE_DATA["past_speed"][row]),
                        "yaw_rate_rad_s": float(CACHE_DATA["past_yaw_rate"][row]),
                    }
                    for row in row_indices
                ],
            })
            return

        if scene_idx not in SCENE_FRAME_CACHE_ROWS:
            self.send_error(400, "Invalid scene index")
            return

        record = DATASET.scene_frame_records[scene_idx]
        frame_paths = [frame["path"] for frame in record["frames"]]
        rel_paths = [os.path.relpath(p, DATA_ROOT) for p in frame_paths]
        self._serve_json({
            "scene_idx": scene_idx,
            "total_frames": len(frame_paths),
            "frames": rel_paths,
            "timestamps": [float(frame["timestamp"]) for frame in record["frames"]],
            "valid_anchor_frames": sorted(SCENE_FRAME_CACHE_ROWS[scene_idx]),
        })

    def _handle_simulate(self, req: dict):
        scene_idx = req.get("scene_idx")
        start_frame = req.get("start_frame")
        scene_rows = CACHE_SCENE_ROWS if DATA_MODE == "cache_only" else SCENE_FRAME_CACHE_ROWS
        if type(scene_idx) is not int or scene_idx not in scene_rows:
            self.send_error(400, "Invalid scene index")
            return
        if type(start_frame) is not int:
            self.send_error(400, "start_frame must be an integer anchor frame")
            return
        if DATA_MODE == "cache_only":
            if start_frame not in CACHE_SCENE_ROWS[scene_idx]:
                self.send_error(400, "Selected row does not belong to this cached scene")
                return
            row_idx = start_frame
            timestamp = float(CACHE_DATA["timestamps"][row_idx])
        else:
            row_idx = SCENE_FRAME_CACHE_ROWS[scene_idx].get(start_frame)
            if row_idx is None:
                self.send_error(400, "Selected frame has no aligned causal token-cache prediction")
                return
            timestamp = float(DATASET.scene_frame_records[scene_idx]["frames"][start_frame]["timestamp"])

        speed = torch.tensor(
            [float(CACHE_DATA["past_speed"][row_idx])], dtype=torch.float32, device=DEVICE
        )
        yaw_rate = torch.tensor(
            [float(CACHE_DATA["past_yaw_rate"][row_idx])], dtype=torch.float32, device=DEVICE
        )
        dt = float(CACHE_DATA["dt_past"][row_idx])
        cv_path = constant_velocity_trajectory(speed, yaw_rate, dt=dt, num_steps=3)
        actions = None
        if getattr(PREDICTOR_CONFIG, "use_action_cond", True):
            actions = torch.stack((speed, yaw_rate), dim=-1)
            if getattr(PREDICTOR_CONFIG, "standardize_actions", True):
                actions[:, 0] = (actions[:, 0] - float(ACTION_STATS["spd_mean"])) / float(ACTION_STATS["spd_std"])
                actions[:, 1] = (actions[:, 1] - float(ACTION_STATS["yaw_mean"])) / float(ACTION_STATS["yaw_std"])

        tokens_past = CACHE_DATA["tokens_past"][row_idx:row_idx + 1].to(DEVICE).float()
        device_sync()
        t_infer_start = time.perf_counter()
        with MODEL_INFERENCE_LOCK, torch.no_grad():
            _, candidate_paths, _, mode_logits = MODEL.forward_from_tokens(
                tokens_past,
                actions=actions,
                return_all_modes=True,
                cv_prior=cv_path,
            )
        device_sync()
        inference_ms = (time.perf_counter() - t_infer_start) * 1000.0

        selected_mode = int(mode_logits[0].argmax().item())
        selected_path = candidate_paths[0, selected_mode].detach().cpu()
        candidate_paths = candidate_paths[0].detach().cpu()
        gt_path = CACHE_DATA["waypoints"][row_idx].float()
        cv_path = cv_path[0].detach().cpu()
        mean_path = TRAIN_MEAN_WAYPOINTS

        def path_metrics(path):
            errors = torch.linalg.vector_norm(path - gt_path, dim=-1)
            return {
                "ade_m": float(errors.mean().item()),
                "fde_m": float(errors[-1].item()),
            }

        probabilities = F.softmax(mode_logits[0], dim=-1).detach().cpu()
        prediction_horizon = float(CACHE_DATA.get("horizon_s", 1.5))
        waypoint_times = [prediction_horizon * (i + 1) / 3 for i in range(3)]
        metrics = {
            "top1": path_metrics(selected_path),
            "constant_velocity": path_metrics(cv_path),
        }
        if mean_path is not None:
            metrics["mean_trajectory"] = path_metrics(mean_path)

        self._serve_json({
            "scene_idx": scene_idx,
            "start_frame": start_frame,
            "timestamp": timestamp,
            "waypoint_times_seconds": waypoint_times,
            "inference_latency_ms": round(inference_ms, 2),
            "selected_mode": selected_mode,
            "selected_mode_probability": float(probabilities[selected_mode].item()),
            "predicted_path": selected_path.tolist(),
            "candidate_paths": candidate_paths.tolist(),
            "ground_truth_path": gt_path.tolist(),
            "constant_velocity_path": cv_path.tolist(),
            "mean_path": mean_path.tolist() if mean_path is not None else None,
            "metrics": metrics,
            "num_modes": int(candidate_paths.shape[0]),
        })

    def _handle_metadrive_start(self, req: dict):
        global METADRIVE_SIMULATOR
        try:
            validate_scene_payload(req)
            with METADRIVE_SIMULATOR_LOCK:
                if METADRIVE_SIMULATOR is None:
                    METADRIVE_SIMULATOR = MetaDriveSimulator(_predict_metadrive_trajectory)
                status = METADRIVE_SIMULATOR.start(req)
            self._serve_json({"status": "starting", "simulation": status})
        except (MetaDriveSimulationError, ValueError) as exc:
            self._serve_json({"status": "error", "error": str(exc)}, status_code=400)

    def _handle_metadrive_stop(self):
        if METADRIVE_SIMULATOR is None:
            self._serve_json({"status": "stopped"})
            return
        try:
            with METADRIVE_SIMULATOR_LOCK:
                status = METADRIVE_SIMULATOR.stop()
            self._serve_json({"status": "stopped", "simulation": status})
        except MetaDriveSimulationError as exc:
            self._serve_json({"status": "error", "error": str(exc)}, status_code=500)

    # -----------------------------------------------------------------------
    # Low-level helpers
    # -----------------------------------------------------------------------

    def _serve_metadrive_frame(self):
        if METADRIVE_SIMULATOR is None:
            self.send_error(503, "MetaDrive simulation has not been started")
            return
        frame = METADRIVE_SIMULATOR.latest_frame()
        if frame is None:
            self.send_error(503, "MetaDrive scene frame is not ready")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(frame)))
        self.end_headers()
        self.wfile.write(frame)

    def _serve_metadrive_camera_frame(self):
        if METADRIVE_SIMULATOR is None:
            self.send_error(503, "MetaDrive simulation has not been started")
            return
        frame = METADRIVE_SIMULATOR.latest_camera_frame()
        if frame is None:
            self.send_error(503, "MetaDrive camera frame is not ready")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(frame)))
        self.end_headers()
        self.wfile.write(frame)

    def _serve_json(self, data, status_code: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_image(self, full_path: str):
        if not os.path.exists(full_path):
            self.send_error(404, "Image not found")
            return
        try:
            with open(full_path, "rb") as f:
                img_data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "public, max-age=3600")
            self.send_header("Content-Length", str(len(img_data)))
            self.end_headers()
            self.wfile.write(img_data)
        except Exception as e:
            self.send_error(500, str(e))

    def _serve_html(self):
        html = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)


# ---------------------------------------------------------------------------
# High-Tech Mission Control HTML/JS Interface
# ---------------------------------------------------------------------------

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LATENTDRIVE // V2 Trajectory Replay</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    body { font-family: 'Plus Jakarta Sans', sans-serif; background-color: #07090E; }
    .mono { font-family: 'JetBrains Mono', monospace; }
    .glow-cyan { box-shadow: 0 0 25px rgba(6, 182, 212, 0.25); }
    .glow-emerald { box-shadow: 0 0 25px rgba(16, 185, 129, 0.25); }
    .grid-bg { background-size: 24px 24px; background-image: linear-gradient(to right, rgba(255, 255, 255, 0.03) 1px, transparent 1px), linear-gradient(to bottom, rgba(255, 255, 255, 0.03) 1px, transparent 1px); }
  </style>
</head>
<body class="text-slate-100 min-h-screen flex flex-col antialiased selection:bg-cyan-500 selection:text-black">

  <!-- TOP STATUS BAR -->
  <header class="border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md sticky top-0 z-50 px-6 py-3.5 flex items-center justify-between">
    <div class="flex items-center gap-4">
      <div class="flex items-center gap-2.5">
        <div class="h-3 w-3 rounded-full bg-cyan-400 animate-pulse"></div>
        <span class="font-bold text-lg tracking-wider text-white mono">LATENT<span class="text-cyan-400">DRIVE</span></span>
      </div>
      <span class="text-xs px-2.5 py-1 rounded-full bg-cyan-950/80 text-cyan-300 border border-cyan-800/60 font-semibold tracking-wide uppercase">
        V2 Action-Conditioned Predictor + Live MetaDrive Closed Loop
      </span>
      <span id="top-mode" class="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-400 mono">Cached-token replay</span>
    </div>

    <!-- Runtime status -->
    <div class="flex items-center gap-4 text-xs mono">
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Checkpoint:</span>
        <span class="text-cyan-400 font-bold" id="top-checkpoint">--</span>
      </div>
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Cache:</span>
        <span class="text-purple-400 font-bold" id="top-cache">--</span>
      </div>
      <div class="bg-emerald-950/60 border border-emerald-800/60 text-emerald-300 px-3 py-1.5 rounded-lg flex items-center gap-1.5">
        <span class="h-2 w-2 rounded-full bg-emerald-400"></span>
        <span id="top-device">--</span>
      </div>
    </div>
  </header>

  <!-- MAIN COCKPIT VIEW -->
  <main class="flex-1 p-6 grid grid-cols-12 gap-6 max-w-[1750px] w-full mx-auto">

    <!-- LEFT COLUMN: Scene Selector & Camera Viewport (5 Cols) -->
    <section class="col-span-12 lg:col-span-5 flex flex-col gap-5">

      <!-- Scene Controller -->
      <div id="scene-controller" class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div class="flex items-center justify-between mb-3">
          <h2 class="text-sm font-semibold tracking-wide text-slate-300 uppercase mono flex items-center gap-2">
            <svg class="w-4 h-4 text-cyan-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7"/></svg>
            Driving Scene Selector
          </h2>
          <span id="scene-badge" class="text-[11px] px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800 font-semibold uppercase">
            Cached samples
          </span>
        </div>
        <select id="scene-select" class="w-full bg-slate-950 border border-slate-800 text-slate-200 text-sm rounded-xl px-3.5 py-2.5 focus:outline-none focus:border-cyan-500 font-medium">
          <!-- Populated by JS -->
        </select>
        <p id="scene-desc" class="text-xs text-slate-400 mt-2.5 leading-relaxed"></p>
      </div>

      <div id="metadrive-panel" class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div class="flex items-center justify-between gap-3">
          <div class="flex items-center gap-2">
            <span class="h-2 w-2 rounded-full bg-cyan-400"></span>
            <h2 class="text-xs font-bold uppercase tracking-wider text-slate-300 mono">Live closed-loop MetaDrive</h2>
          </div>
          <span id="metadrive-status" class="text-[11px] px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 border border-slate-700 font-semibold uppercase">IDLE</span>
        </div>
        <p class="mt-2 text-[11px] text-slate-500">Randomized multi-block roads can include intersections, traffic, roadwork, and a pedestrian crossing. V-JEPA replans from the generated front-camera feed while the vehicle follows each new forecast.</p>
        <div class="mt-3 flex flex-wrap items-end gap-3">
          <label class="text-[10px] uppercase tracking-wider text-slate-500 mono">
            Scene seed
            <input id="metadrive-seed" type="number" min="0" max="1000000" value="0" class="mt-1 block w-28 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200">
          </label>
          <label class="text-[10px] uppercase tracking-wider text-slate-500 mono">
            Max scene time
            <select id="metadrive-duration" class="mt-1 block rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200">
              <option value="60">60 seconds</option>
              <option value="120" selected>120 seconds</option>
              <option value="300">300 seconds</option>
              <option value="600">600 seconds</option>
            </select>
          </label>
          <label class="flex items-center gap-2 pb-2 text-[10px] uppercase tracking-wider text-slate-500 mono">
            <input id="metadrive-pedestrians" type="checkbox" checked class="accent-cyan-400">
            Pedestrian crossings
          </label>
          <div class="flex gap-2">
            <button id="btn-metadrive-random-seed" class="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-bold">RANDOM SCENE</button>
            <button id="btn-metadrive-start" class="px-3 py-2 rounded-lg bg-cyan-400 hover:bg-cyan-300 text-slate-950 text-xs font-bold disabled:opacity-40 disabled:cursor-not-allowed">START LIVE DRIVE</button>
            <button id="btn-metadrive-stop" class="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-bold" disabled>STOP</button>
          </div>
        </div>
        <div class="mt-3 flex flex-wrap items-center justify-between gap-2">
          <p id="metadrive-telemetry" class="text-[11px] text-slate-500 mono">Ready // start a generated scene to begin live prediction</p>
          <p id="metadrive-prediction" class="text-[11px] text-cyan-300 mono">No simulator prediction yet</p>
        </div>
        <div class="mt-4 grid grid-cols-1 gap-3 xl:grid-cols-2">
          <div class="relative aspect-[16/9] w-full bg-slate-950 rounded-xl overflow-hidden border border-slate-800/80">
            <img id="metadrive-frame" src="" alt="MetaDrive generated top-down scene" class="hidden w-full h-full object-contain">
            <div id="metadrive-placeholder" class="absolute inset-0 flex items-center justify-center text-xs text-slate-500 mono">
              Start a generated scene to begin closed-loop prediction and control.
            </div>
            <div class="absolute top-3 left-3 bg-slate-950/80 px-2.5 py-1 rounded text-[11px] mono text-cyan-300 border border-slate-700">GENERATED SCENE // TOP-DOWN</div>
          </div>
          <div class="relative aspect-[16/9] w-full bg-slate-950 rounded-xl overflow-hidden border border-slate-800/80">
            <img id="metadrive-camera-frame" src="" alt="Live MetaDrive camera observation used by V-JEPA" class="hidden w-full h-full object-contain">
            <div id="metadrive-camera-placeholder" class="absolute inset-0 flex items-center justify-center text-xs text-slate-500 mono">
              Live front-camera input to V-JEPA will appear here.
            </div>
            <div class="absolute top-3 left-3 bg-slate-950/80 px-2.5 py-1 rounded text-[11px] mono text-emerald-300 border border-slate-700">V-JEPA INPUT // FRONT CAMERA</div>
          </div>
        </div>
        <p id="metadrive-error" class="hidden mt-3 rounded-lg border border-rose-800 bg-rose-950/60 px-3 py-2 text-xs text-rose-300"></p>
        <p class="mt-3 text-[10px] text-slate-600">A new 1.5-second trajectory is predicted every 1.0 simulated second from live simulator images and measured ego motion. The waypoint tracker applies steering/throttle; this model is not a collision-avoidance policy.</p>
      </div>

      <!-- Recorded front-camera replay -->
      <div id="recorded-camera-panel" class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl flex-1 flex flex-col">
        <div class="flex items-center justify-between mb-3">
          <div class="flex items-center gap-2">
            <span class="h-2 w-2 rounded-full bg-cyan-400"></span>
            <span id="media-panel-title" class="text-xs font-bold uppercase tracking-wider text-slate-300 mono">RECORDED CAM_FRONT</span>
          </div>
          <span class="text-xs text-slate-400 mono" id="frame-counter">Anchor: 0 / 0</span>
        </div>

        <!-- Video Frame Viewport -->
        <div id="camera-feed" class="relative aspect-[16/9] w-full bg-black rounded-xl overflow-hidden border border-slate-800/80 flex items-center justify-center group">
          <img id="camera-frame" src="" alt="Recorded nuScenes camera frame" class="w-full h-full object-cover transition-opacity duration-150">
          <div class="absolute bottom-3 left-3 bg-slate-950/80 backdrop-blur-md px-3 py-1.5 rounded-lg border border-slate-800/80 text-[11px] mono text-slate-300">
            ANCHOR: <span id="frame-timestamp" class="text-cyan-400">--</span>
          </div>
          <div class="absolute top-3 right-3 bg-slate-950/80 backdrop-blur-md px-2.5 py-1 rounded text-[11px] mono text-slate-400 border border-slate-800">
            nuScenes // cached-token replay
          </div>
        </div>

        <div id="cache-only-panel" class="hidden bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl flex-1">
          <div class="flex items-center gap-2 mb-4">
            <span class="h-2 w-2 rounded-full bg-cyan-400"></span>
            <h3 class="text-xs font-bold uppercase tracking-wider text-slate-300 mono">Cached sample // no image dataset loaded</h3>
          </div>
          <div class="grid grid-cols-2 gap-3">
            <div class="bg-slate-950 border border-slate-800/80 p-3 rounded-xl">
              <span class="text-[10px] uppercase tracking-wider text-slate-500 mono">Scene</span>
              <div class="text-sm text-slate-200 mono mt-1" id="cache-scene-name">--</div>
            </div>
            <div class="bg-slate-950 border border-slate-800/80 p-3 rounded-xl">
              <span class="text-[10px] uppercase tracking-wider text-slate-500 mono">Cache row / time</span>
              <div class="text-sm text-cyan-300 mono mt-1"><span id="cache-row">--</span> // <span id="cache-time">--</span></div>
            </div>
            <div class="bg-slate-950 border border-slate-800/80 p-3 rounded-xl">
              <span class="text-[10px] uppercase tracking-wider text-slate-500 mono">Past input</span>
              <div class="text-sm text-slate-200 mono mt-1">144 tokens × 768 features</div>
            </div>
            <div class="bg-slate-950 border border-slate-800/80 p-3 rounded-xl">
              <span class="text-[10px] uppercase tracking-wider text-slate-500 mono">Causal motion</span>
              <div class="text-sm text-slate-200 mono mt-1" id="cache-motion">--</div>
            </div>
          </div>
          <p class="mt-4 text-xs text-slate-500 leading-relaxed">The predictor uses cached past tokens and past speed/yaw only. Future waypoints are evaluation labels, not model inputs. No training or nuScenes image files are used in this mode.</p>
        </div>

        <!-- Scrubber Controls -->
        <div class="mt-4 flex flex-col gap-2.5">
          <div class="flex items-center gap-3">
            <button id="btn-play" class="p-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition">
              <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>
            </button>
            <input id="frame-slider" type="range" min="0" max="39" value="0" class="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-cyan-400">
          </div>
          <div class="flex justify-between text-[11px] text-slate-500 mono px-1">
            <span>8-FRAME CAUSAL CONTEXT</span>
            <span class="text-cyan-400 font-semibold">SELECT ANCHOR</span>
            <span>FUTURE LABEL NOT INPUT</span>
          </div>
        </div>
      </div>

    </section>

    <!-- RIGHT COLUMN: 2D Latent Manifold & Simulation Cockpit (7 Cols) -->
    <section class="col-span-12 lg:col-span-7 flex flex-col gap-5">

      <!-- Prediction control -->
      <div class="bg-gradient-to-r from-slate-900 to-slate-950 border border-slate-800 rounded-2xl p-5 shadow-xl flex items-center justify-between">
        <div class="flex items-center gap-4">
          <div class="flex flex-col">
            <span class="text-xs uppercase text-slate-400 font-semibold mono">Prediction horizon</span>
            <span class="text-sm font-bold text-white mt-0.5" id="horizon-label">1.5 seconds // 3 waypoints</span>
          </div>
          <span class="text-[11px] text-slate-500 mono">Top-1 mode selected by model logits, not ground truth</span>
        </div>

        <button id="btn-simulate" class="bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-black font-bold text-sm px-6 py-3 rounded-xl shadow-lg glow-cyan transition transform active:scale-95 flex items-center gap-2">
          <svg class="w-4 h-4 animate-spin hidden" id="sim-spinner" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"></path></svg>
          <span id="sim-text">PREDICT EGO TRAJECTORY</span>
        </button>
      </div>

      <!-- Ego-frame trajectory comparison -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl flex-1 flex flex-col">
        <div class="flex items-start justify-between mb-4 gap-4">
          <div>
            <h3 class="text-sm font-bold tracking-wider text-slate-200 uppercase mono">Ego-frame trajectory // meters</h3>
            <p class="text-xs text-slate-400 mt-0.5">Past-only forecast compared with recorded future; forward is +X, left is +Y</p>
          </div>
          <div class="flex flex-wrap justify-end gap-x-3 gap-y-1 text-[10px] mono">
            <span class="text-rose-400">Top-1</span>
            <span class="text-sky-400">Other modes</span>
            <span id="recorded-future-legend" class="text-emerald-400">Recorded future</span>
            <span class="text-amber-300">Constant velocity</span>
            <span id="mean-legend" class="text-slate-400">Train mean</span>
          </div>
        </div>

        <div class="relative w-full h-[380px] bg-slate-950 rounded-xl border border-slate-800/80 overflow-hidden grid-bg flex items-center justify-center">
          <canvas id="trajectory-canvas" width="800" height="420" class="w-full h-full"></canvas>
          <div id="canvas-overlay" class="absolute inset-0 bg-slate-950/60 backdrop-blur-sm flex flex-col items-center justify-center text-slate-400 text-xs mono gap-2">
            <svg class="w-8 h-8 text-cyan-400/80" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M13 10V3L4 14h7v7l9-11h-7z"/></svg>
            <span id="canvas-overlay-text">Select an anchor and predict to compare paths</span>
          </div>
        </div>

        <p id="replay-error" class="hidden mt-3 rounded-lg border border-rose-800 bg-rose-950/60 px-3 py-2 text-xs text-rose-300"></p>

        <div class="grid grid-cols-2 xl:grid-cols-4 gap-3 mt-4">
          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">Top-1 ADE</span>
            <div class="text-xl font-bold text-rose-400 mono mt-1" id="metric-top1-ade">-- m</div>
            <span class="text-[10px] text-slate-500">mean over 3 future waypoints</span>
          </div>
          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">Top-1 FDE</span>
            <div class="text-xl font-bold text-rose-400 mono mt-1" id="metric-top1-fde">-- m</div>
            <span class="text-[10px] text-slate-500">error at 1.5 seconds</span>
          </div>
          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">CV baseline ADE</span>
            <div class="text-xl font-bold text-amber-300 mono mt-1" id="metric-cv-ade">-- m</div>
            <span class="text-[10px] text-slate-500" id="metric-cv-fde">FDE -- m</span>
          </div>
          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">Inference latency</span>
            <div class="text-xl font-bold text-purple-400 mono mt-1" id="metric-latency">-- ms</div>
            <span class="text-[10px] text-slate-500">cached-token model forward only</span>
          </div>
        </div>
        <p id="mode-label" class="mt-3 text-[11px] text-slate-500 mono">No prediction yet. Metrics are for this selected sample, not aggregate test-set results.</p>
        <p class="mt-1 text-[10px] text-slate-600">Recorded future and split labels are evaluation targets only. The live MetaDrive loop below runs independently and predicts from its own generated-scene camera observations.</p>

      </div>

    </section>

  </main>

  <script>
    let currentScenes = [];
    let currentSceneIdx = null;
    let currentFrames = [];
    let currentTimestamps = [];
    let currentPastMotion = [];
    let validAnchorFrames = [];
    let currentFrameIdx = null;
    let anchorPosition = 0;
    let cacheOnly = false;
    let isPlaying = false;
    let playTimer = null;
    let metaDrivePollTimer = null;
    let lastMetaDriveFrame = -1;
    let lastMetaDriveCameraFrame = -1;
    let metaDriveActive = false;

    async function fetchJson(url, options) {
      const response = await fetch(url, options);
      const body = await response.text();
      if (!response.ok) {
        let message = body || `HTTP ${response.status}`;
        try {
          const errorBody = JSON.parse(body);
          message = errorBody.error || errorBody.message || message;
        } catch {
          // Keep the response body as the error text when it is not JSON.
        }
        throw new Error(message);
      }
      try {
        return JSON.parse(body);
      } catch {
        throw new Error(`Invalid JSON response from ${url}`);
      }
    }

    function showError(message) {
      const error = document.getElementById('replay-error');
      error.textContent = message;
      error.classList.remove('hidden');
    }

    async function init() {
      try {
        const status = await fetchJson('/api/status');
        document.getElementById('top-checkpoint').textContent = `epoch ${status.checkpoint_epoch}`;
        document.getElementById('top-cache').textContent = `${status.cache_samples.toLocaleString()} samples`;
        document.getElementById('top-device').textContent = `${status.device} // ${status.conditioning}`;
        cacheOnly = status.data_mode === 'cache_only';
        document.getElementById('top-mode').textContent =
          cacheOnly ? 'Cache-only // no images' : 'nuScenes camera replay';
        document.getElementById('camera-feed').classList.toggle('hidden', cacheOnly);
        document.getElementById('cache-only-panel').classList.toggle('hidden', !cacheOnly);
        document.getElementById('media-panel-title').textContent =
          cacheOnly ? 'CACHED PREDICTION ANCHORS' : 'RECORDED CAM_FRONT';
        document.getElementById('mean-legend').classList.toggle(
          'hidden', cacheOnly || !status.has_train_mean
        );
        document.getElementById('horizon-label').textContent =
          `${status.prediction_horizon_seconds.toFixed(1)} seconds // 3 waypoints`;

        currentScenes = await fetchJson('/api/scenes');
        if (!currentScenes.length) throw new Error('No scenes were found in the token cache.');

        const select = document.getElementById('scene-select');
        select.replaceChildren();
        currentScenes.forEach(scene => {
          const option = document.createElement('option');
          option.value = scene.id;
          option.textContent = `[${scene.split}] ${scene.title}`;
          select.appendChild(option);
        });
        const defaultScene = currentScenes.find(scene => scene.split === 'Held-Out Test') || currentScenes[0];
        currentSceneIdx = defaultScene.id;
        select.value = String(currentSceneIdx);
        select.addEventListener('change', event => {
          loadScene(Number(event.target.value)).catch(error => showError(`Scene load failed: ${error.message}`));
        });
        document.getElementById('btn-simulate').addEventListener('click', runSimulation);
        document.getElementById('btn-metadrive-start').addEventListener('click', startMetaDrive);
        document.getElementById('btn-metadrive-stop').addEventListener('click', stopMetaDrive);
        document.getElementById('btn-metadrive-random-seed').addEventListener('click', () => {
          document.getElementById('metadrive-seed').value = String(Math.floor(Math.random() * 1000001));
        });
        document.getElementById('btn-play').addEventListener('click', togglePlay);
        document.getElementById('frame-slider').addEventListener('input', event => {
          showFrame(Number(event.target.value));
        });
        await loadScene(currentSceneIdx);
        await refreshMetaDriveStatus();
      } catch (error) {
        showError(`Unable to initialize replay: ${error.message}`);
      }
    }

    function showMetaDriveError(message) {
      const error = document.getElementById('metadrive-error');
      error.textContent = message;
      error.classList.remove('hidden');
    }

    function updateMetaDriveStatus(status) {
      const badge = document.getElementById('metadrive-status');
      metaDriveActive = Boolean(status.active);
      badge.textContent = String(status.state || 'idle').toUpperCase();
      badge.className = status.state === 'running'
        ? 'text-[11px] px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-800 font-semibold uppercase'
        : status.state === 'error'
          ? 'text-[11px] px-2 py-0.5 rounded-full bg-rose-950 text-rose-300 border border-rose-800 font-semibold uppercase'
          : 'text-[11px] px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 border border-slate-700 font-semibold uppercase';
      document.getElementById('metadrive-telemetry').textContent =
        `T+${Number(status.elapsed_seconds || 0).toFixed(1)} / ${Number(status.duration_seconds || 0).toFixed(0)} sim s` +
        ` // ${Number(status.speed_mps || 0).toFixed(2)} m/s // ${Number(status.yaw_rate_rad_s || 0).toFixed(3)} rad/s` +
        ` // ${Number(status.prediction_count || 0)} replans // ${Number(status.inference_latency_ms || 0).toFixed(0)} ms`;
      const predictionLabel = document.getElementById('metadrive-prediction');
      predictionLabel.textContent = status.selected_mode === null || status.selected_mode === undefined
        ? 'Waiting for first live prediction'
        : `REPLAN ${status.prediction_count} // mode ${status.selected_mode + 1}/${status.num_modes || 6}` +
          ` // ${(100 * Number(status.selected_mode_probability || 0)).toFixed(1)}%`;
      document.getElementById('btn-metadrive-start').disabled = Boolean(status.active);
      document.getElementById('btn-metadrive-stop').disabled = !status.active;
      document.getElementById('btn-metadrive-random-seed').disabled = Boolean(status.active);
      document.getElementById('metadrive-seed').disabled = Boolean(status.active);
      document.getElementById('metadrive-duration').disabled = Boolean(status.active);
      document.getElementById('metadrive-pedestrians').disabled = Boolean(status.active);
      document.getElementById('scene-select').disabled = Boolean(status.active);
      document.getElementById('frame-slider').disabled =
        Boolean(status.active) || validAnchorFrames.length === 0;
      document.getElementById('btn-simulate').disabled =
        Boolean(status.active) || validAnchorFrames.length === 0;
      if (status.error) showMetaDriveError(status.error);
    }

    async function refreshMetaDriveStatus() {
      const status = await fetchJson('/api/metadrive/status');
      updateMetaDriveStatus(status);
      if (status.active) {
        metaDrivePollTimer = setInterval(pollMetaDriveStatus, 200);
      }
    }

    async function startMetaDrive() {
      const button = document.getElementById('btn-metadrive-start');
      button.disabled = true;
      document.getElementById('metadrive-error').classList.add('hidden');
      try {
        const result = await fetchJson('/api/metadrive/start', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            seed: Number(document.getElementById('metadrive-seed').value),
            duration_seconds: Number(document.getElementById('metadrive-duration').value),
            pedestrians_enabled: document.getElementById('metadrive-pedestrians').checked
          })
        });
        updateMetaDriveStatus(result.simulation);
        if (metaDrivePollTimer !== null) clearInterval(metaDrivePollTimer);
        metaDrivePollTimer = setInterval(pollMetaDriveStatus, 200);
        await pollMetaDriveStatus();
      } catch (error) {
        showMetaDriveError(error.message);
        button.disabled = false;
      }
    }

    async function stopMetaDrive() {
      document.getElementById('btn-metadrive-stop').disabled = true;
      try {
        const result = await fetchJson('/api/metadrive/stop', {method: 'POST'});
        updateMetaDriveStatus(result.simulation || {state: 'stopped', active: false});
        if (result.simulation && result.simulation.active && metaDrivePollTimer === null) {
          metaDrivePollTimer = setInterval(pollMetaDriveStatus, 200);
        }
      } catch (error) {
        showMetaDriveError(error.message);
        document.getElementById('btn-metadrive-stop').disabled = false;
      }
    }

    async function pollMetaDriveStatus() {
      try {
        const status = await fetchJson('/api/metadrive/status');
        updateMetaDriveStatus(status);
        if (status.frame >= 0 && status.frame !== lastMetaDriveFrame) {
          lastMetaDriveFrame = status.frame;
          const image = document.getElementById('metadrive-frame');
          image.src = `/api/metadrive/frame.jpg?frame=${status.frame}`;
          image.classList.remove('hidden');
          document.getElementById('metadrive-placeholder').classList.add('hidden');
        }
        if (status.camera_frame >= 0 && status.camera_frame !== lastMetaDriveCameraFrame) {
          lastMetaDriveCameraFrame = status.camera_frame;
          const image = document.getElementById('metadrive-camera-frame');
          image.src = `/api/metadrive/camera.jpg?frame=${status.camera_frame}`;
          image.classList.remove('hidden');
          document.getElementById('metadrive-camera-placeholder').classList.add('hidden');
        }
        if (!status.active && metaDrivePollTimer !== null) {
          clearInterval(metaDrivePollTimer);
          metaDrivePollTimer = null;
        }
      } catch (error) {
        showMetaDriveError(error.message);
      }
    }

    async function loadScene(sceneId) {
      stopPlayback();
      resetMetaDrivePanel();
      const scene = currentScenes.find(item => item.id === sceneId);
      if (!scene) throw new Error(`Unknown scene ${sceneId}`);
      const detail = await fetchJson(`/api/scene/${sceneId}`);
      currentSceneIdx = sceneId;
      currentFrames = detail.frames;
      currentTimestamps = detail.timestamps;
      currentPastMotion = detail.past_motion || [];
      validAnchorFrames = detail.valid_anchor_frames;
      currentFrameIdx = null;

      document.getElementById('scene-desc').textContent =
        `${scene.description} — ${validAnchorFrames.length} cached prediction anchors.`;
      const badge = document.getElementById('scene-badge');
      badge.textContent = scene.split;
      badge.className = scene.split === 'Held-Out Test'
        ? 'text-[11px] px-2 py-0.5 rounded-full bg-rose-950 text-rose-400 border border-rose-800 font-semibold uppercase'
        : 'text-[11px] px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800 font-semibold uppercase';
      const slider = document.getElementById('frame-slider');
      slider.min = 0;
      slider.max = Math.max(0, validAnchorFrames.length - 1);
      slider.value = 0;
      slider.disabled = validAnchorFrames.length === 0;
      document.getElementById('btn-simulate').disabled = validAnchorFrames.length === 0;
      if (!validAnchorFrames.length) throw new Error('Selected scene has no cached anchors.');
      showFrame(0);
    }

    function formatTimestamp(seconds) {
      return new Date(seconds * 1000).toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
    }

    function showFrame(position) {
      if (position < 0 || position >= validAnchorFrames.length) return;
      resetMetaDrivePanel();
      anchorPosition = position;
      currentFrameIdx = validAnchorFrames[position];
      document.getElementById('frame-slider').value = position;
      document.getElementById('frame-counter').textContent =
        `${cacheOnly ? 'Sample' : 'Anchor'}: ${position + 1} / ${validAnchorFrames.length}`;
      const timestamp = cacheOnly ? currentTimestamps[position] : currentTimestamps[currentFrameIdx];
      document.getElementById('frame-timestamp').textContent = formatTimestamp(timestamp);
      if (cacheOnly) {
        const motion = currentPastMotion[position];
        document.getElementById('cache-scene-name').textContent =
          currentScenes.find(scene => scene.id === currentSceneIdx).name;
        document.getElementById('cache-row').textContent = currentFrameIdx;
        document.getElementById('cache-time').textContent = formatTimestamp(timestamp);
        document.getElementById('cache-motion').textContent =
          `${motion.speed_mps.toFixed(2)} m/s // ${motion.yaw_rate_rad_s.toFixed(3)} rad/s`;
      } else {
        document.getElementById('camera-frame').src =
          `/image/${encodeURIComponent(currentFrames[currentFrameIdx])}`;
      }
      document.getElementById('canvas-overlay').classList.remove('hidden');
      document.getElementById('replay-error').classList.add('hidden');
    }

    function togglePlay() {
      if (isPlaying) {
        stopPlayback();
        return;
      }
      if (!validAnchorFrames.length) return;
      isPlaying = true;
      document.getElementById('btn-play').innerHTML =
        '<svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/></svg>';
      playTimer = setInterval(() => {
        showFrame((anchorPosition + 1) % validAnchorFrames.length);
      }, 500);
    }

    function stopPlayback() {
      isPlaying = false;
      if (playTimer !== null) clearInterval(playTimer);
      playTimer = null;
      document.getElementById('btn-play').innerHTML =
        '<svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
    }

    function resetMetaDrivePanel() {
      if (metaDriveActive) return;
      document.getElementById('metadrive-placeholder').textContent =
        'Start a generated scene to begin closed-loop prediction and control.';
      document.getElementById('metadrive-placeholder').classList.remove('hidden');
      document.getElementById('metadrive-frame').classList.add('hidden');
      document.getElementById('metadrive-frame').src = '';
      document.getElementById('metadrive-camera-placeholder').classList.remove('hidden');
      document.getElementById('metadrive-camera-frame').classList.add('hidden');
      document.getElementById('metadrive-camera-frame').src = '';
      document.getElementById('metadrive-prediction').textContent = 'No simulator prediction yet';
      lastMetaDriveFrame = -1;
      lastMetaDriveCameraFrame = -1;
    }

    async function runSimulation() {
      if (currentFrameIdx === null) return;
      const button = document.getElementById('btn-simulate');
      const spinner = document.getElementById('sim-spinner');
      const text = document.getElementById('sim-text');
      button.disabled = true;
      spinner.classList.remove('hidden');
      text.textContent = 'RUNNING CACHED-TOKEN PREDICTION...';
      document.getElementById('replay-error').classList.add('hidden');
      try {
        const data = await fetchJson('/api/simulate', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({scene_idx: currentSceneIdx, start_frame: currentFrameIdx})
        });
        document.getElementById('canvas-overlay').classList.add('hidden');
        document.getElementById('metric-top1-ade').textContent = `${data.metrics.top1.ade_m.toFixed(2)} m`;
        document.getElementById('metric-top1-fde').textContent = `${data.metrics.top1.fde_m.toFixed(2)} m`;
        document.getElementById('metric-cv-ade').textContent =
          `${data.metrics.constant_velocity.ade_m.toFixed(2)} m`;
        document.getElementById('metric-cv-fde').textContent =
          `FDE ${data.metrics.constant_velocity.fde_m.toFixed(2)} m`;
        document.getElementById('metric-latency').textContent = `${data.inference_latency_ms.toFixed(1)} ms`;
        const meanMetric = data.metrics.mean_trajectory
          ? ` // train-mean ADE ${data.metrics.mean_trajectory.ade_m.toFixed(2)} m`
          : '';
        document.getElementById('mode-label').textContent =
          `Top-1 mode ${data.selected_mode + 1}/${data.num_modes} // probability ${(100 * data.selected_mode_probability).toFixed(1)}%` +
          `${meanMetric} // waypoints at ${data.waypoint_times_seconds.map(value => value.toFixed(1) + 's').join(', ')}`;
        drawTrajectory(data);
      } catch (error) {
        showError(`Prediction failed: ${error.message}`);
      } finally {
        button.disabled = validAnchorFrames.length === 0;
        spinner.classList.add('hidden');
        text.textContent = 'PREDICT EGO TRAJECTORY';
      }
    }

    function drawTrajectory(data) {
      const canvas = document.getElementById('trajectory-canvas');
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const origin = [0, 0];
      const paths = [
        ...data.candidate_paths,
        ...(data.ground_truth_path ? [data.ground_truth_path] : []),
        ...(data.constant_velocity_path ? [data.constant_velocity_path] : []),
        data.predicted_path,
        ...(data.mean_path ? [data.mean_path] : [])
      ];
      const points = [origin, ...paths.flat()];
      const minX = Math.min(...points.map(point => point[0]));
      const maxX = Math.max(...points.map(point => point[0]));
      const minY = Math.min(...points.map(point => point[1]));
      const maxY = Math.max(...points.map(point => point[1]));
      const spanX = Math.max(maxX - minX, 1);
      const spanY = Math.max(maxY - minY, 1);
      const pad = 48;
      const scale = Math.min((canvas.width - 2 * pad) / spanX, (canvas.height - 2 * pad) / spanY);
      const centerX = (minX + maxX) / 2;
      const centerY = (minY + maxY) / 2;
      const toScreen = point => [
        canvas.width / 2 + (point[0] - centerX) * scale,
        canvas.height / 2 - (point[1] - centerY) * scale
      ];

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px JetBrains Mono';
      ctx.fillText('forward +X (m)', 14, 20);
      ctx.fillText('left +Y', canvas.width - 64, 20);

      function drawPath(path, color, width, dash, alpha) {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.globalAlpha = alpha;
        ctx.setLineDash(dash);
        [origin, ...path].forEach((point, index) => {
          const screen = toScreen(point);
          if (index === 0) ctx.moveTo(screen[0], screen[1]);
          else ctx.lineTo(screen[0], screen[1]);
        });
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
      }

      data.candidate_paths.forEach((path, index) => {
        if (index !== data.selected_mode) drawPath(path, '#38bdf8', 1.5, [], 0.35);
      });
      if (data.mean_path) drawPath(data.mean_path, '#94a3b8', 1.8, [4, 5], 0.8);
      if (data.constant_velocity_path) drawPath(data.constant_velocity_path, '#fbbf24', 2, [7, 4], 0.95);
      if (data.ground_truth_path) drawPath(data.ground_truth_path, '#10b981', 3, [], 1);
      drawPath(data.predicted_path, '#fb7185', 3.2, [], 1);

      const start = toScreen(origin);
      ctx.beginPath();
      ctx.arc(start[0], start[1], 5, 0, Math.PI * 2);
      ctx.fillStyle = '#fff';
      ctx.fill();
      data.waypoint_times_seconds.forEach((time, index) => {
        const screen = toScreen(data.predicted_path[index]);
        ctx.fillStyle = '#fecdd3';
        ctx.font = '10px JetBrains Mono';
        ctx.fillText(`${time.toFixed(1)}s`, screen[0] + 6, screen[1] - 6);
      });
    }

    init();
  </script>
</body>
</html>
"""


def main():
    import argparse
    parser = argparse.ArgumentParser(description="LatentDrive Mission Control Server")
    parser.add_argument("--port", type=int, default=8050, help="Web server port (default: 8050)")
    args = parser.parse_args()

    init_engine()

    # Security: Bind strictly to loopback interface 127.0.0.1
    server_address = ("127.0.0.1", args.port)
    httpd = ThreadingHTTPServer(server_address, LatentCockpitHandler)
    print("\n" + "="*65)
    print("  LATENTDRIVE V2 TRAJECTORY REPLAY IS LIVE")
    print("="*65)
    print(f"  Access URL : http://localhost:{args.port}")
    print("  Engine     : Cached-token V2 predictor + waypoint decoder")
    print(f"  Device     : {DEVICE}")
    print("="*65 + "\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Engine] Shutting down server gracefully...")
        httpd.server_close()


if __name__ == "__main__":
    main()
