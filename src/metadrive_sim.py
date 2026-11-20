"""Closed-loop MetaDrive rollout driven by repeated visual trajectory predictions."""

from __future__ import annotations

import importlib
import io
import math
import threading
import time
from collections import deque
from typing import Any, Callable

import numpy as np
from PIL import Image


class MetaDriveSimulationError(RuntimeError):
    """A user-actionable MetaDrive startup, rollout, or shutdown error."""


PredictionFunction = Callable[[list[np.ndarray], float, float], dict[str, Any]]


def validate_scene_payload(payload: Any) -> tuple[int, float]:
    if not isinstance(payload, dict):
        raise ValueError("MetaDrive start request must be a JSON object.")

    seed = payload.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 1_000_000:
        raise ValueError("Scene seed must be an integer between 0 and 1,000,000.")

    duration = payload.get("duration_seconds", 120)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("Scene duration must be a number of seconds.")
    duration = float(duration)
    if not math.isfinite(duration) or not 10 <= duration <= 600:
        raise ValueError("Scene duration must be between 10 and 600 seconds.")
    pedestrians_enabled = payload.get("pedestrians_enabled", True)
    if not isinstance(pedestrians_enabled, bool):
        raise ValueError("Pedestrian crossings must be enabled or disabled with a boolean.")

    return seed, duration


def waypoint_tracking_action(
    position: Any,
    heading: float,
    speed_mps: float,
    route: list[np.ndarray],
    target_speed_mps: float,
) -> tuple[float, float]:
    """Return MetaDrive's normalized [steering, throttle/brake] action."""
    position = np.asarray(position, dtype=np.float64)
    if position.shape != (2,) or not np.isfinite(position).all():
        raise ValueError("Vehicle position must contain two finite coordinates.")
    if not math.isfinite(heading) or not math.isfinite(speed_mps) or not math.isfinite(target_speed_mps):
        raise ValueError("Vehicle heading and speeds must be finite.")
    if not route:
        raise ValueError("A predicted route is required to compute vehicle controls.")

    lookahead = max(2.0, min(6.0, max(speed_mps, 0.0) * 0.5 + 2.0))
    target = np.asarray(route[-1], dtype=np.float64)
    target_distance = float(np.linalg.norm(target - position))
    for waypoint in route:
        candidate = np.asarray(waypoint, dtype=np.float64)
        distance = float(np.linalg.norm(candidate - position))
        if distance >= lookahead:
            target = candidate
            target_distance = distance
            break

    if target_distance <= 1e-6:
        steering = 0.0
    else:
        target_heading = math.atan2(target[1] - position[1], target[0] - position[0])
        heading_error = (target_heading - heading + math.pi) % (2 * math.pi) - math.pi
        steering_angle = math.atan2(2.7 * 2.0 * math.sin(heading_error), target_distance)
        steering = float(np.clip(steering_angle / math.radians(60.0), -1.0, 1.0))

    throttle_brake = float(np.clip((target_speed_mps - speed_mps) * 0.2, -0.5, 0.5))
    return steering, throttle_brake


class MetaDriveSimulator:
    STEP_SECONDS = 0.1
    CAMERA_SAMPLE_INTERVAL_SECONDS = 0.5
    CAMERA_SAMPLE_INTERVAL_STEPS = round(CAMERA_SAMPLE_INTERVAL_SECONDS / STEP_SECONDS)
    PREDICTION_INTERVAL_SECONDS = 1.0
    PREDICTION_INTERVAL_STEPS = round(PREDICTION_INTERVAL_SECONDS / STEP_SECONDS)
    TRAJECTORY_WAYPOINT_INTERVAL_SECONDS = 0.5
    PREDICTION_HORIZON_SECONDS = 1.5

    def __init__(self, predict: PredictionFunction):
        self._predict = predict
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._state = "idle"
        self._frame = -1
        self._camera_frame = -1
        self._latest_jpeg: bytes | None = None
        self._latest_camera_jpeg: bytes | None = None
        self._speed_mps = 0.0
        self._yaw_rate_rad_s = 0.0
        self._elapsed_seconds = 0.0
        self._duration_seconds = 0.0
        self._prediction_count = 0
        self._inference_latency_ms = 0.0
        self._selected_mode: int | None = None
        self._num_modes = 0
        self._selected_mode_probability: float | None = None
        self._predicted_path: list[list[float]] | None = None
        self._finished_reason: str | None = None
        self._error: str | None = None

    @staticmethod
    def initial_status() -> dict:
        return {
            "state": "idle",
            "active": False,
            "frame": -1,
            "camera_frame": -1,
            "speed_mps": 0.0,
            "yaw_rate_rad_s": 0.0,
            "elapsed_seconds": 0.0,
            "duration_seconds": 0.0,
            "progress": 0.0,
            "prediction_count": 0,
            "inference_latency_ms": 0.0,
            "selected_mode": None,
            "num_modes": 0,
            "selected_mode_probability": None,
            "predicted_path": None,
            "finished_reason": None,
            "error": None,
        }

    def status(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "active": self._state in {"starting", "running", "stopping"},
                "frame": self._frame,
                "camera_frame": self._camera_frame,
                "speed_mps": self._speed_mps,
                "yaw_rate_rad_s": self._yaw_rate_rad_s,
                "elapsed_seconds": self._elapsed_seconds,
                "duration_seconds": self._duration_seconds,
                "progress": (
                    min(self._elapsed_seconds / self._duration_seconds, 1.0)
                    if self._duration_seconds > 0 else 0.0
                ),
                "prediction_count": self._prediction_count,
                "inference_latency_ms": self._inference_latency_ms,
                "selected_mode": self._selected_mode,
                "num_modes": self._num_modes,
                "selected_mode_probability": self._selected_mode_probability,
                "predicted_path": self._predicted_path,
                "finished_reason": self._finished_reason,
                "error": self._error,
            }

    def latest_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def latest_camera_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_camera_jpeg

    def start(self, payload: Any) -> dict:
        seed, duration = validate_scene_payload(payload)
        pedestrians_enabled = payload.get("pedestrians_enabled", True)
        with self._lock:
            if self._state in {"starting", "running", "stopping"}:
                raise MetaDriveSimulationError("A MetaDrive scene is already active.")
            if self._worker is not None and self._worker.is_alive():
                raise MetaDriveSimulationError("The previous MetaDrive scene is still stopping.")

            self._stop_event.clear()
            self._state = "starting"
            self._frame = -1
            self._camera_frame = -1
            self._latest_jpeg = None
            self._latest_camera_jpeg = None
            self._speed_mps = 0.0
            self._yaw_rate_rad_s = 0.0
            self._elapsed_seconds = 0.0
            self._duration_seconds = duration
            self._prediction_count = 0
            self._inference_latency_ms = 0.0
            self._selected_mode = None
            self._num_modes = 0
            self._selected_mode_probability = None
            self._predicted_path = None
            self._finished_reason = None
            self._error = None
            self._worker = threading.Thread(
                target=self._run,
                args=(seed, duration, pedestrians_enabled),
                name="metadrive-closed-loop",
                daemon=True,
            )
            self._worker.start()
            return self.status()

    def stop(self) -> dict:
        with self._lock:
            worker = self._worker
            if worker is None or not worker.is_alive():
                return self.status()
            self._state = "stopping"
            self._stop_event.set()
        return self.status()

    def _run(self, seed: int, duration_seconds: float, pedestrians_enabled: bool) -> None:
        env = None
        panda_task_module = None
        panda_signal = None
        error = None
        finished_reason = "duration_limit"
        try:
            try:
                metadrive = importlib.import_module("metadrive")
                rgb_camera = importlib.import_module("metadrive.component.sensors.rgb_camera").RGBCamera
                pedestrian_class = (
                    importlib.import_module(
                        "metadrive.component.traffic_participants.pedestrian"
                    ).Pedestrian
                    if pedestrians_enabled else None
                )
            except ModuleNotFoundError as exc:
                if exc.name == "metadrive":
                    raise MetaDriveSimulationError(
                        "MetaDrive is not installed. Run "
                        "`.\\.venv\\Scripts\\python.exe -m pip install -r requirements-metadrive.txt`."
                    ) from exc
                raise MetaDriveSimulationError(f"MetaDrive dependencies could not be imported: {exc}") from exc

            # Panda3D's task loop replaces SIGINT handlers, which is invalid in worker threads.
            panda_task_module = importlib.import_module("direct.task.Task")
            panda_signal = panda_task_module.signal
            panda_task_module.signal = None
            env = metadrive.MetaDriveEnv(
                config={
                    "map": 7,
                    "num_scenarios": 1,
                    "start_seed": seed,
                    "traffic_density": 0.08,
                    "traffic_mode": "trigger",
                    "accident_prob": 0.25,
                    "use_render": True,
                    "image_observation": True,
                    "image_on_cuda": False,
                    "norm_pixel": True,
                    "stack_size": 1,
                    "window_size": (960, 540),
                    "sensors": {"rgb_camera": (rgb_camera, 384, 384)},
                    "show_interface": False,
                    "show_fps": False,
                    "show_logo": False,
                    "show_mouse": False,
                    "decision_repeat": 5,
                    "physics_world_step_size": 0.02,
                    "horizon": math.ceil(duration_seconds / self.STEP_SECONDS),
                    "log_level": 50,
                    "vehicle_config": {
                        "image_source": "rgb_camera",
                        "show_lidar": False,
                        "show_navi_mark": False,
                        "show_line_to_navi_mark": False,
                        "show_side_detector": False,
                        "show_lane_line_detector": False,
                    },
                }
            )
            observation, _ = env.reset(seed=seed)
            vehicle = env.agent
            camera_frame = self._observation_rgb(observation)
            frame_history = deque(
                (camera_frame.copy() for _ in range(8)),
                maxlen=8,
            )
            crossing_rng = np.random.default_rng(seed)
            active_crossing = (
                self._spawn_pedestrian_crossing(
                    env,
                    vehicle,
                    pedestrian_class,
                    crossing_rng,
                )
                if pedestrians_enabled else None
            )
            next_crossing_step = 150
            previous_heading = float(vehicle.heading_theta)
            previous_sample_position = np.asarray(vehicle.position, dtype=np.float64).copy()
            previous_sample_heading = previous_heading
            speed_mps = float(vehicle.speed)
            yaw_rate_rad_s = 0.0
            conditioning_speed_mps = 0.0
            conditioning_yaw_rate_rad_s = 0.0
            route = None
            target_speed_mps = 0.0
            prediction_count = 0
            max_steps = math.ceil(duration_seconds / self.STEP_SECONDS)

            self._publish_frames(
                self._render_topdown_frame(env),
                self._encode_camera_frame(camera_frame),
                speed_mps=speed_mps,
                yaw_rate_rad_s=yaw_rate_rad_s,
            )
            with self._lock:
                self._state = "running"

            for step_index in range(max_steps):
                if self._stop_event.is_set():
                    finished_reason = "stopped_by_user"
                    break

                if pedestrians_enabled and active_crossing is None and step_index >= next_crossing_step:
                    active_crossing = self._spawn_pedestrian_crossing(
                        env,
                        vehicle,
                        pedestrian_class,
                        crossing_rng,
                    )
                    if active_crossing is not None:
                        active_crossing["spawn_step"] = step_index
                    next_crossing_step = step_index + (50 if active_crossing is None else 150)

                step_started = time.monotonic()
                if step_index > 0 and step_index % self.CAMERA_SAMPLE_INTERVAL_STEPS == 0:
                    position = np.asarray(vehicle.position, dtype=np.float64)
                    heading = float(vehicle.heading_theta)
                    displacement = position - previous_sample_position
                    forward = np.asarray([math.cos(heading), math.sin(heading)])
                    conditioning_speed_mps = float(
                        np.dot(displacement, forward) / self.CAMERA_SAMPLE_INTERVAL_SECONDS
                    )
                    heading_change = (
                        heading - previous_sample_heading + math.pi
                    ) % (2 * math.pi) - math.pi
                    conditioning_yaw_rate_rad_s = (
                        heading_change / self.CAMERA_SAMPLE_INTERVAL_SECONDS
                    )
                    previous_sample_position = position.copy()
                    previous_sample_heading = heading

                if step_index % self.PREDICTION_INTERVAL_STEPS == 0:
                    prediction = self._predict(
                        list(frame_history),
                        conditioning_speed_mps,
                        conditioning_yaw_rate_rad_s,
                    )
                    route, target_speed_mps = self._world_route(vehicle, prediction["predicted_path"])
                    prediction_count += 1
                    self._publish_prediction(prediction, prediction_count)
                    if self._stop_event.is_set():
                        finished_reason = "stopped_by_user"
                        break

                action = waypoint_tracking_action(
                    vehicle.position,
                    float(vehicle.heading_theta),
                    float(vehicle.speed),
                    route,
                    target_speed_mps,
                )
                observation, _, terminated, truncated, info = env.step(action)
                if active_crossing is not None:
                    pedestrian = active_crossing["pedestrian"]
                    lane = active_crossing["lane"]
                    _, lateral = lane.local_coordinates(pedestrian.position)
                    crossed = abs(lateral - active_crossing["target_lateral"]) <= 0.2
                    timed_out = step_index - active_crossing["spawn_step"] >= 100
                    if crossed or timed_out:
                        env.engine.clear_objects([pedestrian.id])
                        active_crossing = None
                        next_crossing_step = step_index + 100
                next_heading = float(vehicle.heading_theta)
                yaw_rate_rad_s = (
                    (next_heading - previous_heading + math.pi) % (2 * math.pi) - math.pi
                ) / self.STEP_SECONDS
                previous_heading = next_heading
                speed_mps = float(vehicle.speed)
                camera_frame = self._observation_rgb(observation)
                elapsed_seconds = min((step_index + 1) * self.STEP_SECONDS, duration_seconds)

                publish_frames = (
                    (step_index + 1) % self.CAMERA_SAMPLE_INTERVAL_STEPS == 0
                )
                if publish_frames:
                    frame_history.append(camera_frame.copy())

                topdown_jpeg = (
                    self._render_topdown_frame(env)
                    if publish_frames else None
                )
                self._publish_frames(
                    topdown_jpeg,
                    self._encode_camera_frame(camera_frame) if publish_frames else None,
                    speed_mps=speed_mps,
                    yaw_rate_rad_s=yaw_rate_rad_s,
                    elapsed_seconds=elapsed_seconds,
                )
                if terminated or truncated:
                    finished_reason = (
                        "destination_reached" if info.get("arrive_dest")
                        else "episode_terminated" if terminated
                        else "episode_truncated"
                    )
                    break
                time.sleep(max(0.0, self.STEP_SECONDS - (time.monotonic() - step_started)))
        except Exception as exc:
            error = str(exc)
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception as exc:
                    error = f"{error}; MetaDrive cleanup failed: {exc}" if error else f"MetaDrive cleanup failed: {exc}"

            try:
                if panda_task_module is not None:
                    panda_task_module.signal = panda_signal
            finally:
                with self._lock:
                    if error:
                        self._state = "error"
                        self._error = error
                        self._finished_reason = "error"
                    elif self._stop_event.is_set():
                        self._state = "stopped"
                        self._finished_reason = "stopped_by_user"
                    else:
                        self._state = "complete"
                        self._finished_reason = finished_reason

    @staticmethod
    def _spawn_pedestrian_crossing(
        env: Any,
        vehicle: Any,
        pedestrian_class: Any,
        rng: np.random.Generator,
    ) -> dict[str, Any] | None:
        lane = vehicle.lane
        if lane is None:
            return None

        longitudinal, _ = lane.local_coordinates(vehicle.position)
        crossing_longitudinal = min(float(longitudinal) + 18.0, lane.length - 2.0)
        if crossing_longitudinal - float(longitudinal) < 6.0:
            return None

        start_side = -1.0 if rng.integers(0, 2) == 0 else 1.0
        start_lateral = start_side * lane.width * 0.42
        target_lateral = -start_lateral
        start_position = np.asarray(
            lane.position(crossing_longitudinal, start_lateral),
            dtype=np.float64,
        )[:2]
        end_position = np.asarray(
            lane.position(crossing_longitudinal, target_lateral),
            dtype=np.float64,
        )[:2]
        direction = end_position - start_position
        heading = math.atan2(direction[1], direction[0])
        pedestrian = env.engine.spawn_object(
            pedestrian_class,
            position=start_position.tolist(),
            heading_theta=heading,
            random_seed=int(rng.integers(0, 2**31 - 1)),
        )
        if pedestrian is None:
            raise MetaDriveSimulationError("MetaDrive failed to spawn a pedestrian at the crossing.")
        pedestrian.set_velocity(direction.tolist(), value=1.0, in_local_frame=False)
        return {
            "pedestrian": pedestrian,
            "lane": lane,
            "target_lateral": target_lateral,
            "spawn_step": 0,
        }

    @staticmethod
    def _observation_rgb(observation: Any) -> np.ndarray:
        if not isinstance(observation, dict) or "image" not in observation:
            raise MetaDriveSimulationError("MetaDrive did not return the configured RGB camera observation.")
        image = np.asarray(observation["image"])
        if image.ndim == 4:
            image = image[..., -1]
        if image.ndim != 3 or image.shape[2] < 3:
            raise MetaDriveSimulationError(f"MetaDrive returned an invalid camera image shape: {image.shape}.")
        image = image[:, :, :3]
        if np.issubdtype(image.dtype, np.floating):
            image = np.rint(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
        elif image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(image)

    @staticmethod
    def _world_route(vehicle: Any, predicted_path: Any) -> tuple[list[np.ndarray], float]:
        path = np.asarray(predicted_path, dtype=np.float64)
        if path.shape != (3, 2) or not np.isfinite(path).all() or np.max(np.abs(path)) > 100:
            raise MetaDriveSimulationError("The live predictor returned an invalid three-waypoint trajectory.")

        position = np.asarray(vehicle.position, dtype=np.float64)
        heading = float(vehicle.heading_theta)
        forward = np.asarray([math.cos(heading), math.sin(heading)])
        left = np.asarray([-math.sin(heading), math.cos(heading)])
        route = [position + x * forward + y * left for x, y in path]
        distances = np.linalg.norm(np.diff(np.vstack((np.zeros((1, 2)), path)), axis=0), axis=1)
        target_speed_mps = float(
            np.clip(
                distances.sum() / MetaDriveSimulator.PREDICTION_HORIZON_SECONDS,
                0.5,
                8.0,
            )
        )
        return route, target_speed_mps

    def _publish_prediction(self, prediction: dict[str, Any], count: int) -> None:
        with self._lock:
            self._prediction_count = count
            self._inference_latency_ms = float(prediction["inference_latency_ms"])
            self._selected_mode = int(prediction["selected_mode"])
            self._num_modes = int(prediction["num_modes"])
            self._selected_mode_probability = float(prediction["selected_mode_probability"])
            self._predicted_path = np.asarray(prediction["predicted_path"], dtype=np.float64).tolist()

    def _publish_frames(
        self,
        topdown_jpeg: bytes | None,
        camera_jpeg: bytes | None,
        *,
        speed_mps: float,
        yaw_rate_rad_s: float,
        elapsed_seconds: float = 0.0,
    ) -> None:
        with self._lock:
            if topdown_jpeg is not None:
                self._frame += 1
                self._latest_jpeg = topdown_jpeg
            if camera_jpeg is not None:
                self._camera_frame += 1
                self._latest_camera_jpeg = camera_jpeg
            self._speed_mps = speed_mps
            self._yaw_rate_rad_s = yaw_rate_rad_s
            self._elapsed_seconds = elapsed_seconds

    @staticmethod
    def _render_topdown_frame(env: Any) -> bytes:
        frame = env.render(
            mode="topdown",
            window=False,
            screen_size=(800, 450),
            film_size=(4000, 4000),
            scaling=16,
            target_agent_heading_up=True,
            draw_target_vehicle_trajectory=True,
            semantic_map=False,
        )
        if frame is None:
            raise MetaDriveSimulationError("MetaDrive did not return a top-down scene frame.")
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise MetaDriveSimulationError(f"MetaDrive returned an invalid top-down frame shape: {frame.shape}.")
        return MetaDriveSimulator._encode_jpeg(frame[:, :, :3][:, :, ::-1])

    @staticmethod
    def _encode_camera_frame(frame: np.ndarray) -> bytes:
        return MetaDriveSimulator._encode_jpeg(frame)

    @staticmethod
    def _encode_jpeg(frame: np.ndarray) -> bytes:
        output = io.BytesIO()
        Image.fromarray(frame.astype(np.uint8, copy=False)).save(output, format="JPEG", quality=82)
        return output.getvalue()
