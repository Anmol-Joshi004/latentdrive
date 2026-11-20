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
from pyquaternion import Quaternion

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

try:
    from nuscenes.utils.geometry_utils import view_points
except ImportError:
    view_points = None

_ARTIFACT_ROOT = os.path.join(os.path.expanduser("~"), "latentdrive-artifacts")
_DEFAULT_CACHE = os.path.join(_ARTIFACT_ROOT, "data", "tokens_144_cache_680scenes_causal.pt")
if not os.path.isfile(_DEFAULT_CACHE):
    _DEFAULT_CACHE = os.path.join(_PROJECT_ROOT, "data", "tokens_144_cache_mini_causal.pt")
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
    "LATENTDRIVE_DATA_ROOT", os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini")
)
if not os.path.exists(DATA_ROOT):
    DATA_ROOT = os.environ.get("LATENTDRIVE_DATA_ROOT", os.path.join(_PROJECT_ROOT, "data", "nuscenes"))

CACHE_PATH = os.environ.get("LATENTDRIVE_TOKEN_CACHE", _DEFAULT_CACHE)
CKPT_PATH = os.environ.get("LATENTDRIVE_CHECKPOINT", _DEFAULT_CHECKPOINT)
ENCODER_CHECKPOINT_PATH = os.environ.get(
    "LATENTDRIVE_ENCODER_CHECKPOINT", _DEFAULT_ENCODER_CHECKPOINT
)
VERSION = os.environ.get("LATENTDRIVE_NUSCENES_VERSION", "v1.0-mini")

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
NUSC_SD_MAP = {}

# Default camera calibration fallback (nuScenes CAM_FRONT convention)
DEFAULT_CALIB = {
    "camera_intrinsic": [
        [1266.4, 0.0, 800.0],
        [0.0, 1266.4, 450.0],
        [0.0, 0.0, 1.0],
    ],
    "translation": [1.70, 0.015, 1.51],
    "rotation": [0.5, -0.5, 0.5, -0.5],
}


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


# ---------------------------------------------------------------------------
# In-Camera 3D Projection & Feature Extraction Helpers
# ---------------------------------------------------------------------------

def project_trajectory_points(points_xy, calib, z_offset=-0.2):
    """
    Projects vehicle-frame waypoints [x, y] to 2D camera pixel coordinates [u, v].
    In nuScenes ego body frame:
      x: forward longitudinal distance (meters)
      y: lateral distance (positive is left, negative is right)
      z: vertical elevation (ground is approx -0.2m relative to ego origin)
    """
    if calib is None:
        calib = DEFAULT_CALIB
    K = np.array(calib["camera_intrinsic"])
    t_cs = np.array(calib["translation"])
    q_cs = Quaternion(calib["rotation"])
    pts_2d = []
    for pt in points_xy:
        if pt is None:
            pts_2d.append(None)
            continue
        x, y = float(pt[0]), float(pt[1])
        p_ego = np.array([x, y, z_offset])
        p_cam = q_cs.inverse.rotate(p_ego - t_cs)
        if p_cam[2] > 0.4:  # in front of camera optical plane
            p_img = K @ p_cam
            pts_2d.append([
                round(float(p_img[0] / p_img[2]), 1),
                round(float(p_img[1] / p_img[2]), 1),
            ])
        else:
            pts_2d.append(None)
    return pts_2d


def compute_carpet_polygon(wps, calib, half_width=0.85):
    """
    Computes a projected 3D drive corridor polygon (carpet) hugging the road asphalt.
    """
    if calib is None:
        calib = DEFAULT_CALIB
    K = np.array(calib["camera_intrinsic"])
    t_cs = np.array(calib["translation"])
    q_cs = Quaternion(calib["rotation"])

    valid_wps = [w for w in wps if w is not None]
    if len(valid_wps) == 0:
        return {"left": [], "right": [], "center": []}

    xs = [0.0] + [float(w[0]) for w in valid_wps]
    ys = [0.0] + [float(w[1]) for w in valid_wps]
    poly = np.polyfit(xs, ys, deg=2 if len(xs) >= 3 else 1)
    max_x = xs[-1]
    sample_xs = np.linspace(max(2.5, xs[1] * 0.4), max_x, 15)

    left_pts, right_pts, center_pts = [], [], []
    for x in sample_xs:
        y = float(np.polyval(poly, x))

        # Centerline
        p_c = q_cs.inverse.rotate(np.array([x, y, -0.2]) - t_cs)
        if p_c[2] > 0.4:
            p_img = K @ p_c
            center_pts.append([round(float(p_img[0] / p_img[2]), 1), round(float(p_img[1] / p_img[2]), 1)])

        # Left boundary
        p_l = q_cs.inverse.rotate(np.array([x, y + half_width, -0.2]) - t_cs)
        if p_l[2] > 0.4:
            p_img = K @ p_l
            left_pts.append([round(float(p_img[0] / p_img[2]), 1), round(float(p_img[1] / p_img[2]), 1)])

        # Right boundary
        p_r = q_cs.inverse.rotate(np.array([x, y - half_width, -0.2]) - t_cs)
        if p_r[2] > 0.4:
            p_img = K @ p_r
            right_pts.append([round(float(p_img[0] / p_img[2]), 1), round(float(p_img[1] / p_img[2]), 1)])

    return {"left": left_pts, "right": right_pts, "center": center_pts}


def extract_camera_boxes(sd_token, nusc, max_dist=50.0):
    """
    Extracts visible 3D object bounding boxes projected into 2D camera viewport.
    """
    if nusc is None or view_points is None or not sd_token:
        return []
    try:
        _, raw_boxes, cam_intrinsic = nusc.get_sample_data(sd_token)
    except Exception:
        return []

    boxes_out = []
    for b in raw_boxes:
        dist = float(b.center[2])
        if dist < 2.0 or dist > max_dist:
            continue
        corners = view_points(b.corners(), cam_intrinsic, normalize=True)[:2, :]
        u_min, u_max = float(corners[0].min()), float(corners[0].max())
        v_min, v_max = float(corners[1].min()), float(corners[1].max())
        if u_max < 0 or u_min > 1600 or v_max < 0 or v_min > 900:
            continue

        nl = b.name.lower()
        cat = "vehicle"
        lbl = "VEHICLE"
        if "pedestrian" in nl or "human" in nl:
            cat = "pedestrian"
            lbl = "PEDESTRIAN"
        elif "bicycle" in nl or "motorcycle" in nl:
            cat = "cyclist"
            lbl = "CYCLIST"
        elif "barrier" in nl or "cone" in nl:
            cat = "obstacle"
            lbl = "OBSTACLE"
        elif "bus" in nl:
            cat = "bus"
            lbl = "BUS"
        elif "truck" in nl:
            cat = "truck"
            lbl = "TRUCK"

        boxes_out.append({
            "name": lbl,
            "category": cat,
            "dist_m": round(dist, 1),
            "bbox": [round(u_min, 1), round(v_min, 1), round(u_max, 1), round(v_max, 1)],
        })
    return boxes_out


def extract_token_features(tokens_past_row):
    """
    Extracts 144-token spatio-temporal features and normalized 6x6 attention grid.
    """
    grid = tokens_past_row.view(4, 6, 6, 768)
    norms = torch.norm(grid, dim=-1)
    latest = norms[3]
    mi, ma = latest.min(), latest.max()
    norm_01 = ((latest - mi) / (ma - mi + 1e-6)).detach().cpu().tolist()
    all_144 = norms.view(144).detach().cpu().tolist()
    return {
        "latest_6x6": [[round(val, 3) for val in row] for row in norm_01],
        "all_144_norms": [round(v, 2) for v in all_144],
        "mean_norm": round(float(norms.mean().item()), 2),
        "min_norm": round(float(mi.item()), 2),
        "max_norm": round(float(ma.item()), 2),
    }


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
    global DATA_MODE, TRAIN_MEAN_WAYPOINTS, CLIP_LEN, CKPT_INFO, NUSC_SD_MAP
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
        NUSC_SD_MAP = {sd["filename"]: sd for sd in DATASET.nusc.sample_data}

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
        elif path.startswith("/api/scene/") and path.endswith("/simulate_all"):
            try:
                parts = path.split("/")
                scene_idx = int(parts[3])
            except (ValueError, IndexError):
                self.send_error(400, "Invalid scene index")
                return
            self._serve_scene_all_simulations(scene_idx)
        elif path.startswith("/api/scene/"):
            try:
                scene_idx = int(path.split("/")[-1])
            except ValueError:
                self.send_error(400, "Invalid scene index")
                return
            self._serve_scene_detail(scene_idx)
        elif path.startswith("/image/"):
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

    def _serve_scene_all_simulations(self, scene_idx: int):
        """
        Computes batched predictions and camera projections for ALL anchor frames
        in a scene in a single high-speed pass (~200ms). Enables 60fps continuous playback!
        """
        scene_rows = CACHE_SCENE_ROWS if DATA_MODE == "cache_only" else SCENE_FRAME_CACHE_ROWS
        if type(scene_idx) is not int or scene_idx not in scene_rows:
            self.send_error(400, "Invalid scene index")
            return

        if DATA_MODE == "cache_only":
            valid_anchors = CACHE_SCENE_ROWS[scene_idx]
            all_rows = valid_anchors
        else:
            valid_anchors = sorted(SCENE_FRAME_CACHE_ROWS[scene_idx])
            all_rows = [SCENE_FRAME_CACHE_ROWS[scene_idx][f_idx] for f_idx in valid_anchors]

        if not all_rows:
            self._serve_json({"scene_idx": scene_idx, "frames": []})
            return

        # Prepare batched inputs
        tokens_batch = CACHE_DATA["tokens_past"][all_rows].to(DEVICE).float()
        speeds_batch = CACHE_DATA["past_speed"][all_rows].to(DEVICE).float()
        yaws_batch = CACHE_DATA["past_yaw_rate"][all_rows].to(DEVICE).float()
        dts_batch = CACHE_DATA["dt_past"][all_rows].to(DEVICE).float()

        actions_batch = None
        if getattr(PREDICTOR_CONFIG, "use_action_cond", True):
            actions_batch = torch.stack((speeds_batch, yaws_batch), dim=-1)
            if getattr(PREDICTOR_CONFIG, "standardize_actions", True):
                actions_batch[:, 0] = (actions_batch[:, 0] - float(ACTION_STATS["spd_mean"])) / float(ACTION_STATS["spd_std"])
                actions_batch[:, 1] = (actions_batch[:, 1] - float(ACTION_STATS["yaw_mean"])) / float(ACTION_STATS["yaw_std"])

        device_sync()
        t_start = time.perf_counter()
        with MODEL_INFERENCE_LOCK, torch.no_grad():
            cv_prior_batch = constant_velocity_trajectory(
                speeds_batch, yaws_batch, dt=0.5, num_steps=3
            )
            _, candidate_paths_batch, _, mode_logits_batch = MODEL.forward_from_tokens(
                tokens_batch,
                actions=actions_batch,
                return_all_modes=True,
                cv_prior=cv_prior_batch,
            )
        device_sync()
        batch_ms = (time.perf_counter() - t_start) * 1000.0
        per_frame_ms = round(batch_ms / max(len(all_rows), 1), 2)
        probabilities_batch = F.softmax(mode_logits_batch, dim=-1)

        frames_data = []
        nusc = DATASET.nusc if DATASET is not None else None

        for k, row_idx in enumerate(all_rows):
            f_idx = valid_anchors[k]
            if DATA_MODE == "camera_replay":
                f_record = DATASET.scene_frame_records[scene_idx]["frames"][f_idx]
                rel_path = os.path.relpath(f_record["path"], DATA_ROOT)
                sd = NUSC_SD_MAP.get(rel_path)
                calib = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]) if (nusc and sd) else DEFAULT_CALIB
                img_url = f"/image/{rel_path}"
                timestamp = float(f_record["timestamp"])
                boxes = extract_camera_boxes(sd["token"], nusc) if (nusc and sd) else []
            else:
                rel_path = ""
                sd = None
                calib = DEFAULT_CALIB
                img_url = ""
                timestamp = float(CACHE_DATA["timestamps"][row_idx])
                boxes = []

            selected_mode = int(mode_logits_batch[k].argmax().item())
            selected_path = candidate_paths_batch[k, selected_mode].detach().cpu()
            cand_paths = candidate_paths_batch[k].detach().cpu().tolist()
            gt_path = CACHE_DATA["waypoints"][row_idx].float()
            cv_path = cv_prior_batch[k].detach().cpu()

            err_top1 = float(torch.linalg.vector_norm(selected_path - gt_path, dim=-1).mean().item())
            fde_top1 = float(torch.linalg.vector_norm(selected_path[-1] - gt_path[-1], dim=-1).item())
            err_cv = float(torch.linalg.vector_norm(cv_path - gt_path, dim=-1).mean().item())
            fde_cv = float(torch.linalg.vector_norm(cv_path[-1] - gt_path[-1], dim=-1).item())

            # 2D in-camera perspective projections
            selected_path_list = selected_path.tolist()
            gt_path_list = gt_path.tolist()
            cv_path_list = cv_path.tolist()

            proj_pred = project_trajectory_points(selected_path_list, calib)
            proj_gt = project_trajectory_points(gt_path_list, calib)
            proj_cv = project_trajectory_points(cv_path_list, calib)
            proj_cands = [project_trajectory_points(c, calib) for c in cand_paths]
            proj_carpet = compute_carpet_polygon(selected_path_list, calib)

            token_feats = extract_token_features(CACHE_DATA["tokens_past"][row_idx])
            speed_mps = float(speeds_batch[k].item())
            speed_kmh = round(speed_mps * 3.6, 1)
            yaw_rad_s = float(yaws_batch[k].item())
            yaw_deg_s = round(float(np.degrees(yaw_rad_s)), 2)

            frames_data.append({
                "start_frame": f_idx,
                "timestamp": timestamp,
                "image_url": img_url,
                "speed_mps": round(speed_mps, 2),
                "speed_kmh": speed_kmh,
                "yaw_rate_deg_s": yaw_deg_s,
                "inference_latency_ms": per_frame_ms,
                "selected_mode": selected_mode,
                "selected_mode_probability": round(float(probabilities_batch[k, selected_mode].item()), 3),
                "predicted_path": selected_path_list,
                "ground_truth_path": gt_path_list,
                "constant_velocity_path": cv_path_list,
                "candidate_paths": cand_paths,
                "projected_predicted_path": proj_pred,
                "projected_ground_truth_path": proj_gt,
                "projected_cv_path": proj_cv,
                "projected_candidate_paths": proj_cands,
                "projected_carpet": proj_carpet,
                "boxes": boxes,
                "token_features": token_feats,
                "metrics": {
                    "top1": {"ade_m": round(err_top1, 2), "fde_m": round(fde_top1, 2)},
                    "constant_velocity": {"ade_m": round(err_cv, 2), "fde_m": round(fde_cv, 2)},
                },
            })

        self._serve_json({
            "scene_idx": scene_idx,
            "scene_name": CACHE_DATA["scene_names"][all_rows[0]],
            "total_frames": len(frames_data),
            "batch_latency_ms": round(batch_ms, 1),
            "frames": frames_data,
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
            rel_path = ""
            calib = DEFAULT_CALIB
            img_url = ""
            boxes = []
        else:
            row_idx = SCENE_FRAME_CACHE_ROWS[scene_idx].get(start_frame)
            if row_idx is None:
                self.send_error(400, "Selected frame has no aligned causal token-cache prediction")
                return
            f_record = DATASET.scene_frame_records[scene_idx]["frames"][start_frame]
            timestamp = float(f_record["timestamp"])
            rel_path = os.path.relpath(f_record["path"], DATA_ROOT)
            sd = NUSC_SD_MAP.get(rel_path)
            calib = DATASET.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]) if (DATASET and sd) else DEFAULT_CALIB
            img_url = f"/image/{rel_path}"
            boxes = extract_camera_boxes(sd["token"], DATASET.nusc) if (DATASET and sd) else []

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
                "ade_m": round(float(errors.mean().item()), 2),
                "fde_m": round(float(errors[-1].item()), 2),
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

        # 2D in-camera perspective projections
        selected_path_list = selected_path.tolist()
        gt_path_list = gt_path.tolist()
        cv_path_list = cv_path.tolist()
        cand_paths_list = candidate_paths.tolist()

        proj_pred = project_trajectory_points(selected_path_list, calib)
        proj_gt = project_trajectory_points(gt_path_list, calib)
        proj_cv = project_trajectory_points(cv_path_list, calib)
        proj_cands = [project_trajectory_points(c, calib) for c in cand_paths_list]
        proj_carpet = compute_carpet_polygon(selected_path_list, calib)

        token_feats = extract_token_features(CACHE_DATA["tokens_past"][row_idx])
        spd_val = float(speed.item())
        yaw_val = float(yaw_rate.item())

        self._serve_json({
            "scene_idx": scene_idx,
            "start_frame": start_frame,
            "timestamp": timestamp,
            "image_url": img_url,
            "speed_mps": round(spd_val, 2),
            "speed_kmh": round(spd_val * 3.6, 1),
            "yaw_rate_deg_s": round(float(np.degrees(yaw_val)), 2),
            "waypoint_times_seconds": waypoint_times,
            "inference_latency_ms": round(inference_ms, 2),
            "selected_mode": selected_mode,
            "selected_mode_probability": round(float(probabilities[selected_mode].item()), 3),
            "predicted_path": selected_path_list,
            "candidate_paths": cand_paths_list,
            "ground_truth_path": gt_path_list,
            "constant_velocity_path": cv_path_list,
            "mean_path": mean_path.tolist() if mean_path is not None else None,
            "projected_predicted_path": proj_pred,
            "projected_ground_truth_path": proj_gt,
            "projected_cv_path": proj_cv,
            "projected_candidate_paths": proj_cands,
            "projected_carpet": proj_carpet,
            "boxes": boxes,
            "token_features": token_feats,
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


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LATENTDRIVE // Mission Control & AR In-Camera Replay</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    body { font-family: 'Plus Jakarta Sans', sans-serif; background-color: #05070B; }
    .mono { font-family: 'JetBrains Mono', monospace; }
    .glow-cyan { box-shadow: 0 0 25px rgba(6, 182, 212, 0.35); }
    .glow-emerald { box-shadow: 0 0 25px rgba(16, 185, 129, 0.35); }
    .glow-purple { box-shadow: 0 0 25px rgba(168, 85, 247, 0.35); }
    .grid-bg { background-size: 24px 24px; background-image: linear-gradient(to right, rgba(255, 255, 255, 0.03) 1px, transparent 1px), linear-gradient(to bottom, rgba(255, 255, 255, 0.03) 1px, transparent 1px); }
    /* Custom scrollbar */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #0B0F17; }
    ::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #334155; }
  </style>
</head>
<body class="text-slate-100 min-h-screen flex flex-col antialiased selection:bg-cyan-500 selection:text-black">

  <!-- TOP STATUS BAR -->
  <header class="border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md sticky top-0 z-50 px-6 py-3 flex items-center justify-between">
    <div class="flex items-center gap-4">
      <div class="flex items-center gap-2.5">
        <div class="h-3 w-3 rounded-full bg-cyan-400 animate-pulse"></div>
        <span class="font-bold text-lg tracking-wider text-white mono">LATENT<span class="text-cyan-400">DRIVE</span></span>
      </div>
      <span class="text-xs px-2.5 py-1 rounded-full bg-cyan-950/80 text-cyan-300 border border-cyan-800/60 font-semibold tracking-wide uppercase mono">
        MISSION CONTROL // IN-CAMERA AR REPLAY & WORLD MODEL
      </span>
      <span id="top-mode" class="text-xs px-2.5 py-0.5 rounded bg-slate-800/90 text-slate-300 mono">Camera AR Replay</span>
    </div>

    <!-- Runtime telemetry badges -->
    <div class="flex items-center gap-3 text-xs mono">
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Backbone:</span>
        <span class="text-cyan-400 font-bold">V-JEPA 2 ViT-B</span>
      </div>
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Tokens:</span>
        <span class="text-purple-400 font-bold">144 (4×6×6)</span>
      </div>
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Checkpoint:</span>
        <span class="text-cyan-300 font-bold" id="top-checkpoint">Epoch 10</span>
      </div>
      <div class="bg-emerald-950/60 border border-emerald-800/60 text-emerald-300 px-3 py-1.5 rounded-lg flex items-center gap-1.5">
        <span class="h-2 w-2 rounded-full bg-emerald-400 animate-ping"></span>
        <span id="top-device">Device: MPS</span>
      </div>
    </div>
  </header>

  <!-- MAIN MISSION CONTROL COCKPIT -->
  <main class="flex-1 p-6 flex flex-col gap-5 max-w-[1780px] w-full mx-auto">

    <!-- TOP CONTROL ROW: Scene Selector & Quick Scene Presets -->
    <section class="bg-slate-900/90 border border-slate-800/90 rounded-2xl p-4 shadow-xl flex flex-wrap items-center justify-between gap-4">
      <div class="flex items-center gap-4 flex-1 min-w-[320px]">
        <div class="flex items-center gap-2 text-cyan-400 mono font-semibold text-xs uppercase tracking-wider">
          <svg class="w-4 h-4 text-cyan-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7"/></svg>
          Select Driving Scene:
        </div>
        <select id="scene-select" class="flex-1 max-w-[500px] bg-slate-950 border border-slate-700 text-slate-100 text-sm rounded-xl px-3.5 py-2 font-medium focus:outline-none focus:border-cyan-400">
          <!-- Populated by JS -->
        </select>
        <span id="scene-badge" class="text-xs px-2.5 py-1 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800 font-semibold uppercase mono">
          HELD-OUT TEST
        </span>
      </div>

      <!-- Quick Preset Pills -->
      <div class="flex items-center gap-2 flex-wrap">
        <span class="text-xs text-slate-400 mono">Quick Scenes:</span>
        <button onclick="selectQuickScene('scene-1094')" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-cyan-950 hover:text-cyan-300 border border-slate-700 hover:border-cyan-600 text-xs mono transition">
          🌃 Night Singapore (Rain & Peds)
        </button>
        <button onclick="selectQuickScene('scene-0757')" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-cyan-950 hover:text-cyan-300 border border-slate-700 hover:border-cyan-600 text-xs mono transition">
          🚦 Busy Intersection
        </button>
        <button onclick="selectQuickScene('scene-0655')" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-cyan-950 hover:text-cyan-300 border border-slate-700 hover:border-cyan-600 text-xs mono transition">
          🏙️ Dense Urban
        </button>
        <button onclick="selectQuickScene('scene-0103')" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-cyan-950 hover:text-cyan-300 border border-slate-700 hover:border-cyan-600 text-xs mono transition">
          🚶 Pedestrian Crowd
        </button>
      </div>
    </section>

    <!-- HERO SECTION: Live In-Camera 3D AR Replay Viewport -->
    <section class="bg-slate-900/90 border border-slate-800/90 rounded-2xl p-5 shadow-2xl flex flex-col gap-4">
      
      <!-- Video Stage Header -->
      <div class="flex items-center justify-between">
        <div class="flex items-center gap-3">
          <div class="flex items-center gap-2">
            <span class="h-2.5 w-2.5 rounded-full bg-cyan-400 animate-pulse"></span>
            <h2 class="text-sm font-bold uppercase tracking-wider text-white mono">LIVE FRONT-CAMERA AR VIEWPORT (1600 × 900 // CAM_FRONT)</h2>
          </div>
          <span class="text-xs text-slate-400 mono px-2 py-0.5 rounded bg-slate-800/60" id="scene-desc-header">Loading...</span>
        </div>

        <!-- Frame telemetry badge -->
        <div class="flex items-center gap-3 text-xs mono">
          <span class="text-slate-400">TIMESTAMP: <span id="telemetry-timestamp" class="text-cyan-300 font-semibold">--</span></span>
          <span class="text-slate-400">FRAME: <span id="telemetry-frame-num" class="text-white font-bold">--</span></span>
          <span class="text-slate-400">CLIP BUFFER: <span id="telemetry-buffer" class="text-emerald-400 font-bold">READY</span></span>
        </div>
      </div>

      <!-- Central Screen: Video Frame + 3D Overlay Canvas -->
      <div id="video-viewport-container" class="relative w-full aspect-[16/9] max-h-[640px] bg-black rounded-xl overflow-hidden border border-slate-800 shadow-2xl flex items-center justify-center group select-none">
        
        <!-- Camera JPEG Image -->
        <img id="camera-frame" src="" alt="Front camera driving feed" class="w-full h-full object-cover">

        <!-- 3D AR Canvas Overlay directly projected on video -->
        <canvas id="ar-canvas" class="absolute inset-0 w-full h-full pointer-events-none"></canvas>

        <!-- Top-Left AR Watermark -->
        <div class="absolute top-4 left-4 bg-slate-950/85 backdrop-blur-md px-3.5 py-2 rounded-xl border border-slate-700/80 text-xs mono flex flex-col gap-1 pointer-events-none shadow-lg">
          <div class="flex items-center gap-2 text-cyan-400 font-bold">
            <span class="h-2 w-2 rounded-full bg-cyan-400 animate-ping"></span>
            <span>LATENTDRIVE AR HUD</span>
          </div>
          <div class="text-[11px] text-slate-400">3D PROJECTED EGO TRAJECTORY // V-JEPA 2</div>
        </div>

        <!-- Top-Right AR Telemetry Badges -->
        <div class="absolute top-4 right-4 flex flex-col items-end gap-2 pointer-events-none">
          <div class="bg-slate-950/85 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-700/80 text-xs mono text-cyan-300 shadow-lg flex items-center gap-2">
            <span class="text-slate-400">LATENCY:</span>
            <span id="hud-latency" class="font-bold text-white">-- ms</span>
            <span class="text-[10px] text-emerald-400 bg-emerald-950/80 px-1.5 py-0.5 rounded border border-emerald-800">REAL-TIME</span>
          </div>
          <div class="bg-slate-950/85 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-700/80 text-xs mono text-purple-300 shadow-lg flex items-center gap-2">
            <span class="text-slate-400">MODE:</span>
            <span id="hud-mode" class="font-bold text-white">--</span>
          </div>
        </div>

        <!-- Bottom-Left Watermark: Speed & Yaw Rate -->
        <div class="absolute bottom-4 left-4 bg-slate-950/85 backdrop-blur-md px-3.5 py-2 rounded-xl border border-slate-700/80 text-xs mono flex items-center gap-4 pointer-events-none shadow-lg">
          <div>
            <span class="text-slate-400 text-[10px] block uppercase">Current Speed</span>
            <span id="hud-speed" class="text-lg font-bold text-cyan-400">-- km/h</span>
          </div>
          <div class="h-8 w-px bg-slate-800"></div>
          <div>
            <span class="text-slate-400 text-[10px] block uppercase">Steering / Yaw</span>
            <span id="hud-yaw" class="text-lg font-bold text-white">-- °/s</span>
          </div>
        </div>

        <!-- Bottom-Right Watermark: Top-1 ADE vs CV ADE -->
        <div class="absolute bottom-4 right-4 bg-slate-950/85 backdrop-blur-md px-3.5 py-2 rounded-xl border border-slate-700/80 text-xs mono flex items-center gap-4 pointer-events-none shadow-lg">
          <div>
            <span class="text-slate-400 text-[10px] block uppercase">Top-1 Error</span>
            <span id="hud-ade" class="text-lg font-bold text-emerald-400">-- m</span>
          </div>
          <div class="h-8 w-px bg-slate-800"></div>
          <div>
            <span class="text-slate-400 text-[10px] block uppercase">CV Baseline</span>
            <span id="hud-cv-ade" class="text-lg font-bold text-amber-300">-- m</span>
          </div>
        </div>

        <!-- Loading Overlay -->
        <div id="video-loading" class="absolute inset-0 bg-slate-950/80 backdrop-blur-sm flex flex-col items-center justify-center gap-3 transition-opacity duration-200">
          <svg class="w-10 h-10 animate-spin text-cyan-400" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"></path></svg>
          <span class="text-sm mono text-slate-300 font-semibold" id="loading-msg">Loading Scene & In-Camera 3D Projection...</span>
        </div>
      </div>

      <!-- VIDEO TRANSPORT & PLAYBACK CONTROLS -->
      <div class="bg-slate-950/90 border border-slate-800 rounded-xl p-4 flex flex-col gap-3 shadow-inner">
        <div class="flex items-center gap-4">
          <!-- Play / Pause Button -->
          <button id="btn-play-clip" onclick="togglePlayClip()" class="px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold text-xs uppercase mono tracking-wider flex items-center gap-2 shadow-lg glow-cyan transition transform active:scale-95">
            <span id="btn-play-icon">▶</span>
            <span id="btn-play-text">PLAY FULL CLIP</span>
          </button>

          <!-- Step Buttons -->
          <button onclick="stepFrame(-1)" class="p-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 mono text-xs font-bold transition" title="Previous Frame">
            ⏮ PREV
          </button>
          <button onclick="stepFrame(1)" class="p-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 mono text-xs font-bold transition" title="Next Frame">
            ⏭ NEXT
          </button>

          <!-- Timeline Scrubber -->
          <div class="flex-1 flex flex-col gap-1">
            <div class="flex justify-between text-[11px] mono text-slate-400">
              <span>TIMELINE SCRUBBER</span>
              <span id="timeline-counter" class="text-cyan-400 font-semibold">Frame 0 / 0 • T + 0.0s</span>
            </div>
            <input id="frame-slider" type="range" min="0" max="0" value="0" oninput="onSliderChange(this.value)" class="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-cyan-400">
          </div>

          <!-- Speed multiplier -->
          <div class="flex items-center gap-1 bg-slate-900 border border-slate-800 rounded-lg p-1 text-xs mono">
            <button onclick="setPlaySpeed(0.5)" id="speed-05" class="px-2 py-1 rounded text-slate-400 hover:text-white">0.5x</button>
            <button onclick="setPlaySpeed(1.0)" id="speed-10" class="px-2 py-1 rounded bg-cyan-950 text-cyan-300 font-bold">1.0x</button>
            <button onclick="setPlaySpeed(2.0)" id="speed-20" class="px-2 py-1 rounded text-slate-400 hover:text-white">2.0x</button>
          </div>
        </div>

        <!-- Layer Toggles -->
        <div class="flex flex-wrap items-center justify-between border-t border-slate-800/80 pt-3 text-xs mono">
          <div class="flex items-center gap-4 flex-wrap">
            <span class="text-slate-500 uppercase font-semibold">Visual Layers:</span>
            
            <label class="flex items-center gap-2 cursor-pointer text-cyan-300 hover:text-white">
              <input type="checkbox" id="toggle-carpet" checked onchange="redrawCurrentFrame()" class="accent-cyan-400 rounded">
              <span>3D Drive Carpet</span>
            </label>

            <label class="flex items-center gap-2 cursor-pointer text-cyan-400 hover:text-white">
              <input type="checkbox" id="toggle-traj" checked onchange="redrawCurrentFrame()" class="accent-cyan-400 rounded">
              <span>Top-1 Trajectory</span>
            </label>

            <label class="flex items-center gap-2 cursor-pointer text-emerald-400 hover:text-white">
              <input type="checkbox" id="toggle-gt" checked onchange="redrawCurrentFrame()" class="accent-emerald-400 rounded">
              <span>Ground Truth (Recorded)</span>
            </label>

            <label class="flex items-center gap-2 cursor-pointer text-amber-300 hover:text-white">
              <input type="checkbox" id="toggle-cv" checked onchange="redrawCurrentFrame()" class="accent-amber-400 rounded">
              <span>Constant Velocity Baseline</span>
            </label>

            <label class="flex items-center gap-2 cursor-pointer text-purple-400 hover:text-white">
              <input type="checkbox" id="toggle-modes" checked onchange="redrawCurrentFrame()" class="accent-purple-400 rounded">
              <span>6 Candidate Modes</span>
            </label>

            <label class="flex items-center gap-2 cursor-pointer text-amber-400 hover:text-white">
              <input type="checkbox" id="toggle-boxes" checked onchange="redrawCurrentFrame()" class="accent-amber-400 rounded">
              <span>Bounding Boxes (Ped/Car)</span>
            </label>

            <label class="flex items-center gap-2 cursor-pointer text-sky-400 hover:text-white">
              <input type="checkbox" id="toggle-tokens" checked onchange="redrawCurrentFrame()" class="accent-sky-400 rounded">
              <span class="font-bold">144-Token Attention Grid</span>
            </label>
          </div>

          <div class="flex items-center gap-2">
            <button onclick="toggleLoop()" id="btn-loop" class="px-2.5 py-1 rounded bg-slate-800 text-cyan-300 border border-slate-700 text-xs mono">
              LOOP: ON
            </button>
          </div>
        </div>
      </div>

    </section>

    <!-- LIVE TELEMETRY & ERROR METRICS ROW -->
    <section class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-4">
      
      <!-- Card 1: Speed -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-4 shadow-xl flex flex-col justify-between">
        <div class="flex items-center justify-between">
          <span class="text-xs uppercase text-slate-400 mono font-semibold">Vehicle Speed</span>
          <span class="text-[10px] text-cyan-400 mono">EGO</span>
        </div>
        <div class="my-2">
          <div class="text-2xl font-bold text-white mono" id="card-speed">0.0 km/h</div>
          <div class="text-xs text-slate-400 mono" id="card-speed-mps">0.00 m/s</div>
        </div>
        <div class="w-full bg-slate-950 h-1.5 rounded-full overflow-hidden">
          <div id="bar-speed" class="bg-cyan-400 h-full w-0 transition-all duration-100"></div>
        </div>
      </div>

      <!-- Card 2: Steering / Yaw -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-4 shadow-xl flex flex-col justify-between">
        <div class="flex items-center justify-between">
          <span class="text-xs uppercase text-slate-400 mono font-semibold">Yaw / Steering</span>
          <span class="text-[10px] text-purple-400 mono" id="card-turn-status">STRAIGHT</span>
        </div>
        <div class="my-2">
          <div class="text-2xl font-bold text-white mono" id="card-yaw">0.00 °/s</div>
          <div class="text-xs text-slate-400 mono" id="card-yaw-rad">0.000 rad/s</div>
        </div>
        <div class="w-full bg-slate-950 h-1.5 rounded-full overflow-hidden flex justify-center">
          <div id="bar-yaw" class="bg-purple-400 h-full w-1 transition-all duration-100"></div>
        </div>
      </div>

      <!-- Card 3: Top-1 ADE -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-4 shadow-xl flex flex-col justify-between">
        <div class="flex items-center justify-between">
          <span class="text-xs uppercase text-slate-400 mono font-semibold">Top-1 ADE</span>
          <span id="badge-ade-improvement" class="text-[10px] px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800 mono font-semibold">
            --
          </span>
        </div>
        <div class="my-2">
          <div class="text-2xl font-bold text-emerald-400 mono" id="card-top1-ade">-- m</div>
          <div class="text-xs text-slate-400 mono">Mean 1.5s displacement</div>
        </div>
        <span class="text-[10px] text-slate-500 mono">Model prediction vs human gt</span>
      </div>

      <!-- Card 4: Top-1 FDE -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-4 shadow-xl flex flex-col justify-between">
        <div class="flex items-center justify-between">
          <span class="text-xs uppercase text-slate-400 mono font-semibold">Top-1 FDE</span>
          <span class="text-[10px] text-cyan-400 mono">@ 1.5s</span>
        </div>
        <div class="my-2">
          <div class="text-2xl font-bold text-cyan-300 mono" id="card-top1-fde">-- m</div>
          <div class="text-xs text-slate-400 mono">Horizon endpoint error</div>
        </div>
        <span class="text-[10px] text-slate-500 mono">Terminal waypoint accuracy</span>
      </div>

      <!-- Card 5: CV Baseline ADE -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-4 shadow-xl flex flex-col justify-between">
        <div class="flex items-center justify-between">
          <span class="text-xs uppercase text-slate-400 mono font-semibold">CV Baseline ADE</span>
          <span class="text-[10px] text-amber-400 mono">BENCHMARK</span>
        </div>
        <div class="my-2">
          <div class="text-2xl font-bold text-amber-300 mono" id="card-cv-ade">-- m</div>
          <div class="text-xs text-slate-400 mono" id="card-cv-fde">FDE -- m</div>
        </div>
        <span class="text-[10px] text-slate-500 mono">Inertial physics-only trajectory</span>
      </div>

      <!-- Card 6: Inference Latency -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-4 shadow-xl flex flex-col justify-between">
        <div class="flex items-center justify-between">
          <span class="text-xs uppercase text-slate-400 mono font-semibold">Model Latency</span>
          <span class="text-[10px] text-purple-400 mono" id="card-fps">-- FPS</span>
        </div>
        <div class="my-2">
          <div class="text-2xl font-bold text-purple-400 mono" id="card-latency">-- ms</div>
          <div class="text-xs text-slate-400 mono">V2 token world model</div>
        </div>
        <span class="text-[10px] text-slate-500 mono">Apple Silicon MPS throughput</span>
      </div>

    </section>

    <!-- SECONDARY SECTION: 144-Token Latent Deck & Bird's-Eye View Tabs -->
    <section class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl flex flex-col gap-4">
      
      <!-- Tab Header -->
      <div class="flex items-center justify-between border-b border-slate-800 pb-3">
        <div class="flex items-center gap-2">
          <button onclick="switchTab('tokens')" id="tab-btn-tokens" class="px-4 py-2 rounded-xl bg-cyan-950 text-cyan-300 border border-cyan-800 text-xs font-bold mono">
            🧠 144-TOKEN V-JEPA LATENT DECK
          </button>
          <button onclick="switchTab('bev')" id="tab-btn-bev" class="px-4 py-2 rounded-xl bg-slate-800 text-slate-400 hover:text-white text-xs font-bold mono">
            📐 2D BIRD'S-EYE RADAR (BEV)
          </button>
          <button onclick="switchTab('metadrive')" id="tab-btn-metadrive" class="px-4 py-2 rounded-xl bg-slate-800 text-slate-400 hover:text-white text-xs font-bold mono">
            🎮 METADRIVE CLOSED-LOOP SIM
          </button>
        </div>
        <span class="text-xs text-slate-500 mono">Interactive Inspection Panel</span>
      </div>

      <!-- TAB 1: 144-TOKEN V-JEPA LATENT DECK -->
      <div id="tab-content-tokens" class="flex flex-col lg:flex-row gap-6">
        
        <!-- Left: 6x6 Spatial Attention Grid View -->
        <div class="flex-1 flex flex-col gap-3">
          <div class="flex items-center justify-between">
            <span class="text-xs font-bold text-slate-300 mono uppercase">Spatial Token Grid (Tubelet 4 // Anchor Frame)</span>
            <div class="flex items-center gap-2 text-xs mono">
              <span class="text-slate-500">Color Energy:</span>
              <span class="text-[11px] px-2 py-0.5 rounded bg-purple-950 text-purple-300">Low (Sky)</span>
              <span class="text-[11px] px-2 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-800">High (Road/Actors)</span>
            </div>
          </div>

          <div id="token-grid-container" class="grid grid-cols-6 gap-2 bg-slate-950 p-4 rounded-xl border border-slate-800 aspect-square max-h-[360px] max-w-[360px] mx-auto">
            <!-- 36 interactive cells generated by JS -->
          </div>
          <p class="text-[11px] text-slate-500 mono text-center">Hover over any token to inspect its 768-D feature norm and spatial focus.</p>
        </div>

        <!-- Right: 144 Token Overview Stats & Temporal Tubelets -->
        <div class="flex-1 flex flex-col justify-between gap-4 bg-slate-950 p-5 rounded-xl border border-slate-800">
          <div>
            <h3 class="text-xs font-bold text-cyan-400 mono uppercase tracking-wider mb-2">V-JEPA 2 Spatio-Temporal Architecture</h3>
            <p class="text-xs text-slate-400 leading-relaxed mb-4">
              V-JEPA 2 processes the past 8 video frames into <span class="text-cyan-300 font-semibold">144 latent tokens</span> arranged as 4 temporal tubelets × 6 × 6 spatial grid. Each token embeds a 768-dimensional visual feature representation, encoding object positions, road boundaries, and motion dynamics without human labels.
            </p>

            <div class="grid grid-cols-2 gap-3 mb-4 text-xs mono">
              <div class="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span class="text-slate-500 text-[10px] block">TOTAL LATENT TOKENS</span>
                <span class="text-lg font-bold text-white">144 Tokens</span>
              </div>
              <div class="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span class="text-slate-500 text-[10px] block">FEATURE DIMENSION</span>
                <span class="text-lg font-bold text-purple-400">768-D per Token</span>
              </div>
              <div class="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span class="text-slate-500 text-[10px] block">TEMPORAL TUBELETS</span>
                <span class="text-lg font-bold text-cyan-400">4 (0.8s context)</span>
              </div>
              <div class="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span class="text-slate-500 text-[10px] block">MEAN TOKEN ENERGY</span>
                <span class="text-lg font-bold text-emerald-400" id="deck-mean-norm">28.2</span>
              </div>
            </div>

            <!-- Hovered Token Inspector -->
            <div id="hover-token-card" class="bg-slate-900 border border-cyan-800/60 p-3.5 rounded-xl text-xs mono">
              <div class="flex justify-between items-center text-cyan-400 font-bold mb-1">
                <span id="insp-token-id">TOKEN #21 (Row 3, Col 3)</span>
                <span id="insp-token-energy" class="text-white">NORM: 28.94</span>
              </div>
              <p id="insp-token-desc" class="text-slate-400 text-[11px]">Roadway center & lead vehicle tracking region.</p>
            </div>
          </div>

          <div class="text-[11px] text-slate-500 mono flex justify-between items-center border-t border-slate-800/80 pt-3">
            <span>Latent World Model Action-Conditioned Transformer</span>
            <span class="text-cyan-400">Residual Waypoint Anchor Decoder</span>
          </div>
        </div>

      </div>

      <!-- TAB 2: 2D BIRD'S-EYE RADAR (BEV) -->
      <div id="tab-content-bev" class="hidden flex-col gap-4">
        <div class="flex items-center justify-between">
          <div>
            <h3 class="text-sm font-bold text-white mono uppercase">Ego-Frame 2D Coordinate Projection</h3>
            <p class="text-xs text-slate-400 mt-0.5">Vehicle body frame coordinates in meters: Forward is +X, Left is +Y</p>
          </div>
          <div class="flex items-center gap-3 text-xs mono">
            <span class="text-cyan-400">● Top-1 Mode</span>
            <span class="text-emerald-400">● Ground Truth</span>
            <span class="text-amber-300">● CV Baseline</span>
            <span class="text-purple-400">● Other Modes</span>
          </div>
        </div>

        <div class="relative w-full h-[320px] bg-slate-950 rounded-xl border border-slate-800 grid-bg flex items-center justify-center">
          <canvas id="bev-canvas" width="800" height="320" class="w-full h-full"></canvas>
        </div>
      </div>

      <!-- TAB 3: METADRIVE CLOSED-LOOP SIMULATOR -->
      <div id="tab-content-metadrive" class="hidden flex-col gap-4">
        <div class="flex items-center justify-between gap-3">
          <div>
            <h3 class="text-sm font-bold text-white mono uppercase">Native MetaDrive 3D Simulator (Closed-Loop)</h3>
            <p class="text-xs text-slate-400">For onscreen 3D driving simulation with pedestrians and expert shadow-mode, run <code class="text-cyan-300">python run_metadrive_demo.py</code> in terminal.</p>
          </div>
          <span id="metadrive-status" class="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-slate-400 border border-slate-700 font-semibold uppercase mono">IDLE</span>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div class="relative aspect-[16/9] w-full bg-slate-950 rounded-xl overflow-hidden border border-slate-800">
            <img id="metadrive-frame" src="" alt="Top-down scene" class="hidden w-full h-full object-contain">
            <div id="metadrive-placeholder" class="absolute inset-0 flex items-center justify-center text-xs text-slate-500 mono">
              Start simulation from terminal or background service.
            </div>
          </div>
          <div class="relative aspect-[16/9] w-full bg-slate-950 rounded-xl overflow-hidden border border-slate-800">
            <img id="metadrive-camera-frame" src="" alt="Front-camera feed" class="hidden w-full h-full object-contain">
            <div id="metadrive-camera-placeholder" class="absolute inset-0 flex items-center justify-center text-xs text-slate-500 mono">
              Front-camera observations appear here.
            </div>
          </div>
        </div>
      </div>

    </section>

  </main>

  <!-- JAVASCRIPT LOGIC & ENGINE -->
  <script>
    // State management
    let currentScenes = [];
    let currentSceneIdx = 0;
    let sceneFramesData = [];
    let currentFrameIdx = 0;
    let isPlaying = false;
    let playTimer = null;
    let playSpeed = 1.0;
    let isLooping = true;
    let activeTab = 'tokens';

    // DOM Elements
    const sceneSelect = document.getElementById('scene-select');
    const cameraFrame = document.getElementById('camera-frame');
    cameraFrame.onload = () => redrawCurrentFrame();
    const arCanvas = document.getElementById('ar-canvas');
    const arCtx = arCanvas.getContext('2d');
    const frameSlider = document.getElementById('frame-slider');
    const videoLoading = document.getElementById('video-loading');
    const loadingMsg = document.getElementById('loading-msg');
    const btnPlayText = document.getElementById('btn-play-text');
    const btnPlayIcon = document.getElementById('btn-play-icon');

    // Layer checkboxes
    const toggleCarpet = document.getElementById('toggle-carpet');
    const toggleTraj = document.getElementById('toggle-traj');
    const toggleGt = document.getElementById('toggle-gt');
    const toggleCv = document.getElementById('toggle-cv');
    const toggleModes = document.getElementById('toggle-modes');
    const toggleBoxes = document.getElementById('toggle-boxes');
    const toggleTokens = document.getElementById('toggle-tokens');

    async function init() {
      try {
        const statusRes = await fetch('/api/status');
        const statusData = await statusRes.json();
        document.getElementById('top-device').textContent = statusData.device.toUpperCase();
        document.getElementById('top-checkpoint').textContent = 'Epoch ' + statusData.checkpoint_epoch;
        document.getElementById('top-mode').textContent = statusData.data_mode === 'camera_replay' ? 'In-Camera AR Replay' : 'Cache Replay';

        // Load scenes
        const scenesRes = await fetch('/api/scenes');
        currentScenes = await scenesRes.json();
        sceneSelect.innerHTML = '';
        currentScenes.forEach((s, idx) => {
          const opt = document.createElement('option');
          opt.value = s.id;
          opt.textContent = `[${s.split}] ${s.title} (${s.samples} anchors)`;
          sceneSelect.appendChild(opt);
        });

        sceneSelect.addEventListener('change', (e) => {
          loadScene(parseInt(e.target.value));
        });

        // Resize canvas on resize
        window.addEventListener('resize', handleResize);

        // Load default scene (scene-1094 Singapore night or first)
        let defaultIdx = currentScenes.findIndex(s => s.name && s.name.includes('1094'));
        if (defaultIdx === -1) defaultIdx = 0;
        sceneSelect.value = currentScenes[defaultIdx].id;
        await loadScene(currentScenes[defaultIdx].id);

      } catch (err) {
        console.error('Initialization error:', err);
        loadingMsg.textContent = 'Failed to connect to LatentDrive server: ' + err.message;
      }
    }

    async function loadScene(sceneIdx) {
      pauseClip();
      currentSceneIdx = sceneIdx;
      videoLoading.classList.remove('hidden');
      loadingMsg.textContent = 'Computing In-Camera 3D AR Replay for all anchor frames...';

      const sceneInfo = currentScenes.find(s => s.id === sceneIdx) || currentScenes[0];
      document.getElementById('scene-desc-header').textContent = sceneInfo.description || sceneInfo.title;
      document.getElementById('scene-badge').textContent = sceneInfo.split || 'HELD-OUT TEST';

      try {
        const res = await fetch(`/api/scene/${sceneIdx}/simulate_all`);
        const data = await res.json();
        sceneFramesData = data.frames || [];
        
        frameSlider.min = 0;
        frameSlider.max = Math.max(0, sceneFramesData.length - 1);
        frameSlider.value = 0;
        currentFrameIdx = 0;

        videoLoading.classList.add('hidden');
        renderFrame(0);
      } catch (err) {
        console.error('Scene loading error:', err);
        loadingMsg.textContent = 'Error computing scene: ' + err.message;
      }
    }

    function renderFrame(idx) {
      if (!sceneFramesData || sceneFramesData.length === 0) return;
      if (idx < 0) idx = 0;
      if (idx >= sceneFramesData.length) idx = sceneFramesData.length - 1;
      currentFrameIdx = idx;
      frameSlider.value = idx;

      const frame = sceneFramesData[idx];

      // Update Camera Image
      if (frame.image_url) {
        cameraFrame.src = frame.image_url;
      }

      // Update Telemetry Header & Scrubber
      document.getElementById('telemetry-timestamp').textContent = (frame.timestamp % 1000).toFixed(2) + 's';
      document.getElementById('telemetry-frame-num').textContent = `${idx + 1} / ${sceneFramesData.length}`;
      document.getElementById('timeline-counter').textContent = `Anchor ${idx + 1} / ${sceneFramesData.length} • T + ${(idx * 0.5).toFixed(1)}s`;

      // Update HUD Watermarks on Video
      document.getElementById('hud-speed').textContent = `${frame.speed_kmh} km/h`;
      document.getElementById('hud-yaw').textContent = `${frame.yaw_rate_deg_s > 0 ? '+' : ''}${frame.yaw_rate_deg_s} °/s`;
      document.getElementById('hud-latency').textContent = `${frame.inference_latency_ms} ms`;
      document.getElementById('hud-mode').textContent = `MODE ${frame.selected_mode} (${(frame.selected_mode_probability * 100).toFixed(1)}%)`;

      const top1Ade = frame.metrics.top1.ade_m;
      const cvAde = frame.metrics.constant_velocity.ade_m;
      document.getElementById('hud-ade').textContent = `${top1Ade.toFixed(2)} m`;
      document.getElementById('hud-cv-ade').textContent = `${cvAde.toFixed(2)} m`;

      // Update Live Telemetry Cards beneath video
      document.getElementById('card-speed').textContent = `${frame.speed_kmh} km/h`;
      document.getElementById('card-speed-mps').textContent = `${frame.speed_mps} m/s`;
      document.getElementById('bar-speed').style.width = `${Math.min(100, (frame.speed_kmh / 60) * 100)}%`;

      document.getElementById('card-yaw').textContent = `${frame.yaw_rate_deg_s > 0 ? '+' : ''}${frame.yaw_rate_deg_s} °/s`;
      document.getElementById('card-yaw-rad').textContent = `${(frame.yaw_rate_deg_s * Math.PI / 180).toFixed(3)} rad/s`;
      const turnStatus = Math.abs(frame.yaw_rate_deg_s) < 1.0 ? 'STRAIGHT' : (frame.yaw_rate_deg_s > 0 ? 'LEFT TURN' : 'RIGHT TURN');
      document.getElementById('card-turn-status').textContent = turnStatus;

      document.getElementById('card-top1-ade').textContent = `${top1Ade.toFixed(2)} m`;
      document.getElementById('card-top1-fde').textContent = `${frame.metrics.top1.fde_m.toFixed(2)} m`;
      document.getElementById('card-cv-ade').textContent = `${cvAde.toFixed(2)} m`;
      document.getElementById('card-cv-fde').textContent = `FDE ${frame.metrics.constant_velocity.fde_m.toFixed(2)} m`;

      // Calculate improvement vs CV
      if (cvAde > 0) {
        const imp = Math.round(((cvAde - top1Ade) / cvAde) * 100);
        const badge = document.getElementById('badge-ade-improvement');
        if (imp > 0) {
          badge.textContent = `-${imp}% vs CV`;
          badge.className = 'text-[10px] px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800 mono font-semibold';
        } else {
          badge.textContent = `+${Math.abs(imp)}% vs CV`;
          badge.className = 'text-[10px] px-1.5 py-0.5 rounded bg-amber-950 text-amber-400 border border-amber-800 mono font-semibold';
        }
      }

      document.getElementById('card-latency').textContent = `${frame.inference_latency_ms} ms`;
      const fps = Math.round(1000 / Math.max(1, frame.inference_latency_ms));
      document.getElementById('card-fps').textContent = `${fps} FPS`;

      // Update 144-Token Deck & BEV
      updateTokenDeck(frame.token_features);
      if (activeTab === 'bev') {
        drawBEV(frame);
      }

      // Draw 3D in-camera AR overlay
      drawAROverlay(frame);
    }

    function handleResize() {
      if (sceneFramesData.length > 0) {
        drawAROverlay(sceneFramesData[currentFrameIdx]);
      }
    }

    function drawAROverlay(frame) {
      const rect = cameraFrame.getBoundingClientRect();
      arCanvas.width = rect.width;
      arCanvas.height = rect.height;
      arCtx.clearRect(0, 0, arCanvas.width, arCanvas.height);

      if (!frame) return;

      const scaleX = rect.width / 1600.0;
      const scaleY = rect.height / 900.0;

      // 1. Draw 144-Token Attention Grid (if toggled)
      if (toggleTokens.checked && frame.token_features && frame.token_features.latest_6x6) {
        const grid = frame.token_features.latest_6x6;
        const cellW = rect.width / 6.0;
        const cellH = rect.height / 6.0;

        arCtx.save();
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            const energy = grid[r][c]; // 0.0 to 1.0
            const x = c * cellW;
            const y = r * cellH;

            if (energy > 0.4) {
              arCtx.fillStyle = `rgba(6, 182, 212, ${0.08 + energy * 0.28})`;
              arCtx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
            } else {
              arCtx.fillStyle = `rgba(168, 85, 247, ${energy * 0.12})`;
              arCtx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
            }

            arCtx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
            arCtx.lineWidth = 1;
            arCtx.strokeRect(x, y, cellW, cellH);

            // Subdued token number
            arCtx.fillStyle = energy > 0.5 ? '#67E8F9' : 'rgba(148, 163, 184, 0.4)';
            arCtx.font = '9px JetBrains Mono, monospace';
            arCtx.fillText(`#${r * 6 + c}`, x + 6, y + 14);
          }
        }
        arCtx.restore();
      }

      // 2. Draw 3D Drive Carpet Corridor (if toggled)
      if (toggleCarpet.checked && frame.projected_carpet) {
        const left = frame.projected_carpet.left || [];
        const right = frame.projected_carpet.right || [];
        if (left.length > 1 && right.length > 1) {
          arCtx.save();
          arCtx.beginPath();
          arCtx.moveTo(right[0][0] * scaleX, right[0][1] * scaleY);
          for (let i = 1; i < right.length; i++) {
            arCtx.lineTo(right[i][0] * scaleX, right[i][1] * scaleY);
          }
          for (let i = left.length - 1; i >= 0; i--) {
            arCtx.lineTo(left[i][0] * scaleX, left[i][1] * scaleY);
          }
          arCtx.closePath();

          const grad = arCtx.createLinearGradient(0, rect.height, 0, rect.height * 0.4);
          grad.addColorStop(0, 'rgba(6, 182, 212, 0.35)');
          grad.addColorStop(1, 'rgba(6, 182, 212, 0.04)');
          arCtx.fillStyle = grad;
          arCtx.fill();

          arCtx.strokeStyle = 'rgba(6, 182, 212, 0.7)';
          arCtx.lineWidth = 2;
          arCtx.stroke();
          arCtx.restore();
        }
      }

      // 3. Draw Alternative Candidate Modes (if toggled)
      if (toggleModes.checked && frame.projected_candidate_paths) {
        arCtx.save();
        arCtx.strokeStyle = 'rgba(168, 85, 247, 0.35)';
        arCtx.lineWidth = 1.5;
        frame.projected_candidate_paths.forEach((cpath, mIdx) => {
          if (mIdx === frame.selected_mode) return;
          const valid = cpath.filter(p => p !== null);
          if (valid.length > 0) {
            arCtx.beginPath();
            arCtx.moveTo(rect.width / 2, rect.height);
            for (let p of valid) {
              arCtx.lineTo(p[0] * scaleX, p[1] * scaleY);
            }
            arCtx.stroke();
          }
        });
        arCtx.restore();
      }

      // 4. Draw Constant Velocity Baseline (if toggled)
      if (toggleCv.checked && frame.projected_cv_path) {
        const valid = frame.projected_cv_path.filter(p => p !== null);
        if (valid.length > 0) {
          arCtx.save();
          arCtx.strokeStyle = '#F59E0B';
          arCtx.lineWidth = 2.5;
          arCtx.setLineDash([6, 6]);
          arCtx.beginPath();
          arCtx.moveTo(rect.width / 2, rect.height);
          for (let p of valid) {
            arCtx.lineTo(p[0] * scaleX, p[1] * scaleY);
          }
          arCtx.stroke();
          arCtx.restore();
        }
      }

      // 5. Draw Ground Truth Trajectory (if toggled)
      if (toggleGt.checked && frame.projected_ground_truth_path) {
        const valid = frame.projected_ground_truth_path.filter(p => p !== null);
        if (valid.length > 0) {
          arCtx.save();
          arCtx.strokeStyle = '#10B981';
          arCtx.lineWidth = 2.5;
          arCtx.setLineDash([4, 4]);
          arCtx.beginPath();
          arCtx.moveTo(rect.width / 2, rect.height);
          for (let p of valid) {
            arCtx.lineTo(p[0] * scaleX, p[1] * scaleY);
          }
          arCtx.stroke();
          arCtx.restore();
        }
      }

      // 6. Draw Top-1 Predicted Trajectory (Centerline + Discs)
      if (toggleTraj.checked && frame.projected_predicted_path) {
        const valid = frame.projected_predicted_path.filter(p => p !== null);
        if (valid.length > 0) {
          arCtx.save();
          arCtx.shadowColor = '#06B6D4';
          arCtx.shadowBlur = 14;
          arCtx.strokeStyle = '#06B6D4';
          arCtx.lineWidth = 4;
          arCtx.beginPath();
          arCtx.moveTo(rect.width / 2, rect.height);
          for (let p of valid) {
            arCtx.lineTo(p[0] * scaleX, p[1] * scaleY);
          }
          arCtx.stroke();

          // Waypoint target discs
          const labels = ['0.5s', '1.0s', '1.5s'];
          for (let i = 0; i < valid.length; i++) {
            const sx = valid[i][0] * scaleX;
            const sy = valid[i][1] * scaleY;

            arCtx.beginPath();
            arCtx.arc(sx, sy, 7, 0, Math.PI * 2);
            arCtx.fillStyle = '#06B6D4';
            arCtx.fill();
            arCtx.strokeStyle = '#FFFFFF';
            arCtx.lineWidth = 2;
            arCtx.stroke();

            // Tag badge
            arCtx.shadowBlur = 0;
            arCtx.fillStyle = 'rgba(10, 15, 29, 0.88)';
            arCtx.fillRect(sx + 10, sy - 12, 42, 18);
            arCtx.strokeStyle = '#06B6D4';
            arCtx.strokeRect(sx + 10, sy - 12, 42, 18);
            arCtx.fillStyle = '#E0F2FE';
            arCtx.font = 'bold 9px JetBrains Mono, monospace';
            arCtx.fillText(labels[i] || '', sx + 14, sy + 1);
          }
          arCtx.restore();
        }
      }

      // 7. Draw Detected Object Bounding Boxes (if toggled)
      if (toggleBoxes.checked && frame.boxes) {
        arCtx.save();
        for (let b of frame.boxes) {
          const u1 = b.bbox[0] * scaleX;
          const v1 = b.bbox[1] * scaleY;
          const u2 = b.bbox[2] * scaleX;
          const v2 = b.bbox[3] * scaleY;
          const w = u2 - u1;
          const h = v2 - v1;
          if (w < 8 || h < 8) continue;

          let color = '#06B6D4'; // vehicle cyan
          let bg = 'rgba(6, 182, 212, 0.14)';
          if (b.category === 'pedestrian') {
            color = '#F59E0B'; // yellow/amber
            bg = 'rgba(245, 158, 11, 0.18)';
          } else if (b.category === 'cyclist') {
            color = '#10B981'; // lime
            bg = 'rgba(16, 185, 129, 0.18)';
          } else if (b.category === 'obstacle') {
            color = '#EF4444'; // red
            bg = 'rgba(239, 68, 68, 0.18)';
          }

          // Corner brackets
          const clen = Math.min(10, Math.min(w, h) / 3);
          arCtx.strokeStyle = color;
          arCtx.lineWidth = 2;
          arCtx.beginPath();
          arCtx.moveTo(u1, v1 + clen); arCtx.lineTo(u1, v1); arCtx.lineTo(u1 + clen, v1);
          arCtx.moveTo(u2 - clen, v1); arCtx.lineTo(u2, v1); arCtx.lineTo(u2, v1 + clen);
          arCtx.moveTo(u2, v2 - clen); arCtx.lineTo(u2, v2); arCtx.lineTo(u2 - clen, v2);
          arCtx.moveTo(u1 + clen, v2); arCtx.lineTo(u1, v2); arCtx.lineTo(u1, v2 - clen);
          arCtx.stroke();

          // Soft tint fill
          arCtx.fillStyle = bg;
          arCtx.fillRect(u1, v1, w, h);

          // Object Label Tag
          const text = `${b.name} ${b.dist_m}m`;
          arCtx.font = 'bold 9px JetBrains Mono, monospace';
          const tw = arCtx.measureText(text).width;
          arCtx.fillStyle = 'rgba(10, 15, 29, 0.90)';
          arCtx.fillRect(u1, v1 - 16, tw + 8, 15);
          arCtx.strokeStyle = color;
          arCtx.lineWidth = 1;
          arCtx.strokeRect(u1, v1 - 16, tw + 8, 15);
          arCtx.fillStyle = color;
          arCtx.fillText(text, u1 + 4, v1 - 5);
        }
        arCtx.restore();
      }
    }

    function updateTokenDeck(tokenFeats) {
      if (!tokenFeats) return;
      document.getElementById('deck-mean-norm').textContent = tokenFeats.mean_norm.toFixed(2);

      const container = document.getElementById('token-grid-container');
      container.innerHTML = '';

      const grid = tokenFeats.latest_6x6 || [];
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          const energy = (grid[r] && grid[r][c] !== undefined) ? grid[r][c] : 0.5;
          const tokenIdx = r * 6 + c;
          const cell = document.createElement('div');
          cell.className = 'rounded border flex flex-col items-center justify-center p-1 text-[9px] mono cursor-pointer transition transform hover:scale-105';
          
          if (energy > 0.5) {
            cell.style.backgroundColor = `rgba(6, 182, 212, ${0.15 + energy * 0.45})`;
            cell.style.borderColor = '#06B6D4';
            cell.style.color = '#FFFFFF';
          } else {
            cell.style.backgroundColor = `rgba(168, 85, 247, ${0.05 + energy * 0.25})`;
            cell.style.borderColor = 'rgba(148, 163, 184, 0.2)';
            cell.style.color = '#94A3B8';
          }

          cell.innerHTML = `<span>#${tokenIdx}</span><span class="text-[8px] font-bold">${energy.toFixed(2)}</span>`;

          cell.onmouseenter = () => {
            document.getElementById('insp-token-id').textContent = `TOKEN #${tokenIdx} (Row ${r + 1}, Col ${c + 1})`;
            document.getElementById('insp-token-energy').textContent = `NORM ENERGY: ${energy.toFixed(2)}`;
            let focusDesc = 'Peripheral scene context.';
            if (r >= 2 && r <= 4 && c >= 1 && c <= 4) focusDesc = 'Active roadway corridor & dynamic vehicle path focus.';
            else if (r >= 4) focusDesc = 'Near-field bumper & immediate asphalt elevation.';
            else if (r <= 1) focusDesc = 'Horizon optical sky & distant infrastructure.';
            document.getElementById('insp-token-desc').textContent = focusDesc;
          };

          container.appendChild(cell);
        }
      }
    }

    function drawBEV(frame) {
      const canvas = document.getElementById('bev-canvas');
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Grid origin (Ego at center bottom)
      const originX = w / 2;
      const originY = h - 30;
      const scale = 14.0; // pixels per meter

      // Range rings
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
      ctx.lineWidth = 1;
      for (let dist = 5; dist <= 25; dist += 5) {
        ctx.beginPath();
        ctx.arc(originX, originY, dist * scale, Math.PI, 2 * Math.PI);
        ctx.stroke();
        ctx.fillStyle = 'rgba(148, 163, 184, 0.4)';
        ctx.font = '9px JetBrains Mono, monospace';
        ctx.fillText(`${dist}m`, originX + 5, originY - dist * scale + 3);
      }

      // Draw Ego Vehicle Box
      ctx.fillStyle = '#06B6D4';
      ctx.fillRect(originX - 10, originY - 14, 20, 28);
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(originX - 10, originY - 14, 20, 28);

      // Helper to map ego [x_fwd, y_lat] to canvas
      function mapEgo(x, y) {
        return [originX - y * scale, originY - x * scale];
      }

      // Draw Candidate Modes
      if (frame.candidate_paths) {
        ctx.strokeStyle = 'rgba(168, 85, 247, 0.4)';
        ctx.lineWidth = 1.5;
        frame.candidate_paths.forEach((cpath, mIdx) => {
          if (mIdx === frame.selected_mode) return;
          ctx.beginPath();
          ctx.moveTo(originX, originY);
          cpath.forEach(pt => {
            const [cx, cy] = mapEgo(pt[0], pt[1]);
            ctx.lineTo(cx, cy);
          });
          ctx.stroke();
        });
      }

      // Draw Constant Velocity Path
      if (frame.constant_velocity_path) {
        ctx.strokeStyle = '#F59E0B';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(originX, originY);
        frame.constant_velocity_path.forEach(pt => {
          const [cx, cy] = mapEgo(pt[0], pt[1]);
          ctx.lineTo(cx, cy);
        });
        ctx.stroke();
      }

      // Draw Ground Truth Path
      if (frame.ground_truth_path) {
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 2.5;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(originX, originY);
        frame.ground_truth_path.forEach(pt => {
          const [cx, cy] = mapEgo(pt[0], pt[1]);
          ctx.lineTo(cx, cy);
        });
        ctx.stroke();
      }

      // Draw Top-1 Path
      if (frame.predicted_path) {
        ctx.strokeStyle = '#06B6D4';
        ctx.lineWidth = 3.5;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(originX, originY);
        frame.predicted_path.forEach(pt => {
          const [cx, cy] = mapEgo(pt[0], pt[1]);
          ctx.lineTo(cx, cy);
        });
        ctx.stroke();

        frame.predicted_path.forEach((pt, i) => {
          const [cx, cy] = mapEgo(pt[0], pt[1]);
          ctx.beginPath();
          ctx.arc(cx, cy, 5, 0, Math.PI * 2);
          ctx.fillStyle = '#06B6D4';
          ctx.fill();
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        });
      }

      ctx.restore();
    }

    // Playback loop
    function togglePlayClip() {
      if (isPlaying) {
        pauseClip();
      } else {
        startPlayClip();
      }
    }

    function startPlayClip() {
      if (!sceneFramesData || sceneFramesData.length === 0) return;
      isPlaying = true;
      btnPlayText.textContent = 'PAUSE CLIP';
      btnPlayIcon.textContent = '❚❚';

      const intervalMs = Math.round(100 / playSpeed); // 10 fps base replay
      clearInterval(playTimer);
      playTimer = setInterval(() => {
        if (currentFrameIdx >= sceneFramesData.length - 1) {
          if (isLooping) {
            renderFrame(0);
          } else {
            pauseClip();
          }
        } else {
          renderFrame(currentFrameIdx + 1);
        }
      }, intervalMs);
    }

    function pauseClip() {
      isPlaying = false;
      clearInterval(playTimer);
      btnPlayText.textContent = 'PLAY FULL CLIP';
      btnPlayIcon.textContent = '▶';
    }

    function stepFrame(delta) {
      pauseClip();
      renderFrame(currentFrameIdx + delta);
    }

    function onSliderChange(val) {
      pauseClip();
      renderFrame(parseInt(val));
    }

    function setPlaySpeed(speed) {
      playSpeed = speed;
      document.querySelectorAll('#speed-05, #speed-10, #speed-20').forEach(el => {
        el.className = 'px-2 py-1 rounded text-slate-400 hover:text-white';
      });
      if (speed === 0.5) document.getElementById('speed-05').className = 'px-2 py-1 rounded bg-cyan-950 text-cyan-300 font-bold';
      if (speed === 1.0) document.getElementById('speed-10').className = 'px-2 py-1 rounded bg-cyan-950 text-cyan-300 font-bold';
      if (speed === 2.0) document.getElementById('speed-20').className = 'px-2 py-1 rounded bg-cyan-950 text-cyan-300 font-bold';
      if (isPlaying) {
        startPlayClip();
      }
    }

    function toggleLoop() {
      isLooping = !isLooping;
      const btn = document.getElementById('btn-loop');
      btn.textContent = `LOOP: ${isLooping ? 'ON' : 'OFF'}`;
      btn.className = `px-2.5 py-1 rounded ${isLooping ? 'bg-slate-800 text-cyan-300' : 'bg-slate-900 text-slate-500'} border border-slate-700 text-xs mono`;
    }

    function redrawCurrentFrame() {
      if (sceneFramesData.length > 0) {
        drawAROverlay(sceneFramesData[currentFrameIdx]);
      }
    }

    function selectQuickScene(sceneName) {
      const idx = currentScenes.findIndex(s => s.name && s.name.includes(sceneName));
      if (idx !== -1) {
        sceneSelect.value = currentScenes[idx].id;
        loadScene(currentScenes[idx].id);
      }
    }

    function switchTab(tabId) {
      activeTab = tabId;
      document.querySelectorAll('#tab-btn-tokens, #tab-btn-bev, #tab-btn-metadrive').forEach(b => {
        b.className = 'px-4 py-2 rounded-xl bg-slate-800 text-slate-400 hover:text-white text-xs font-bold mono';
      });
      document.querySelectorAll('#tab-content-tokens, #tab-content-bev, #tab-content-metadrive').forEach(c => {
        c.classList.add('hidden');
      });

      if (tabId === 'tokens') {
        document.getElementById('tab-btn-tokens').className = 'px-4 py-2 rounded-xl bg-cyan-950 text-cyan-300 border border-cyan-800 text-xs font-bold mono';
        document.getElementById('tab-content-tokens').classList.remove('hidden');
      } else if (tabId === 'bev') {
        document.getElementById('tab-btn-bev').className = 'px-4 py-2 rounded-xl bg-cyan-950 text-cyan-300 border border-cyan-800 text-xs font-bold mono';
        document.getElementById('tab-content-bev').classList.remove('hidden');
        if (sceneFramesData.length > 0) drawBEV(sceneFramesData[currentFrameIdx]);
      } else if (tabId === 'metadrive') {
        document.getElementById('tab-btn-metadrive').className = 'px-4 py-2 rounded-xl bg-cyan-950 text-cyan-300 border border-cyan-800 text-xs font-bold mono';
        document.getElementById('tab-content-metadrive').classList.remove('hidden');
      }
    }

    // Start on load
    window.addEventListener('DOMContentLoaded', init);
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
    print("  LATENTDRIVE V2 MISSION CONTROL & AR REPLAY IS LIVE")
    print("="*65)
    print(f"  Access URL : http://localhost:{args.port}")
    print("  Engine     : V-JEPA 2 ViT-B (144 tokens) + Action-Conditioned Model")
    print(f"  Device     : {DEVICE}")
    print("="*65 + "\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Engine] Shutting down server gracefully...")
        httpd.server_close()


if __name__ == "__main__":
    main()
