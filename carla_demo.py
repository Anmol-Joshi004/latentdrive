"""
carla_demo.py — Closed-loop LatentDrive in CARLA (receding-horizon planning)
============================================================================
  CARLA camera (CAM_FRONT-like) + ego state
    → V-JEPA 2 encoder (frozen) → 144 tokens
    → token predictor + multimodal decoder → K=6 plans (3 waypoints, 1.5 s)
    → top-1 plan frozen in world coordinates
    → Pure Pursuit + PID at 20 Hz → carla.VehicleControl

Matches the training pipeline:
  - 8-frame clips sampled at 2 Hz (one keyframe every 0.5 s), 384×384, ImageNet norm
  - causal actions [v_x, ω_z] from the last keyframe interval, rotated into the
    anchor frame exactly like scripts/extract_tokens_255.py
  - waypoints are absolute positions in the anchor ego frame (rear axle, y LEFT)

Re-plans every keyframe (receding horizon). Between re-plans, the frozen world
path is re-expressed in the CURRENT vehicle frame every tick, so the controller
corrects for whatever the car actually did.

CARLA is left-handed (y right, yaw clockwise). Internally everything is
converted to a right-handed frame (y left, yaw counter-clockwise) to match
nuScenes and src/control.py.

The world runs in synchronous mode, so encoder latency (seconds on CPU) pauses
the simulation instead of degrading control.

Requirements: a running CARLA server (0.9.13+), `pip install carla==<server version>`,
and optionally `opencv-python` for the HUD window / video recording.

    ./CarlaUE4.sh -RenderOffScreen &
    python carla_demo.py --checkpoint results/checkpoints/best_model.pt --town Town10HD_Opt --seconds 60

Note: the model is trained on real nuScenes imagery; CARLA renders are out of
distribution, so expect the planner to lean on the constant-velocity prior.
"""

import argparse
import collections
import json
import math
import os
import queue
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.control import (  # noqa: E402
    PID,
    PurePursuit,
    SpeedController,
    TrajectoryTracker,
    local_to_world,
    plan_from_waypoints,
    steer_to_carla,
    world_to_local,
)

IMG_SIZE = 384
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLIP_LEN = 8
KEYFRAME_DT = 0.5

# nuScenes CAM_FRONT: 1600×900, fx ≈ 1266 px → ~64.6° horizontal FOV, ~1.5 m high
CAM_FOV_DEG = 64.6
CAM_W, CAM_H = 800, 450


# ---------------------------------------------------------------------------
# Pure geometry (no carla import — unit-testable)
# ---------------------------------------------------------------------------
def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def carla_to_rh(x: float, y: float, yaw_deg: float) -> tuple[float, float, float]:
    """CARLA world pose (left-handed) → right-handed (y left, yaw CCW, rad)."""
    return x, -y, -math.radians(yaw_deg)


def rh_to_carla_xy(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    pts[:, 1] *= -1.0
    return pts


def past_kinematics(prev_pose: tuple, cur_pose: tuple, dt: float) -> tuple[float, float]:
    """
    Causal [v_x, ω_z] between two keyframes, as in extract_tokens_255.py:
    the displacement is rotated into the CURRENT (anchor) frame.
    """
    d = world_to_local(np.array([[prev_pose[0], prev_pose[1]]]), *cur_pose)[0]
    v_x = -d[0] / dt
    yaw_rate = wrap_angle(cur_pose[2] - prev_pose[2]) / dt
    return float(v_x), float(yaw_rate)


def camera_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def project_ego_points(points: np.ndarray, K: np.ndarray, cam_x: float, cam_z: float,
                       near_m: float = 0.5) -> np.ndarray:
    """
    Ground points in the ego frame (rear axle, x fwd, y left, z = 0) → pixels for a
    forward-facing, zero-pitch camera at (cam_x, 0, cam_z) in that frame.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    z = pts[:, 0] - cam_x
    x = -pts[:, 1]
    y = np.full(len(pts), cam_z)
    keep = z > near_m
    uv = (K @ np.stack([x[keep], y[keep], z[keep]]))
    return (uv[:2] / uv[2]).T


# ---------------------------------------------------------------------------
# Closed-loop driver
# ---------------------------------------------------------------------------
class ClosedLoopDriver:

    def __init__(self, args):
        try:
            import carla
        except ImportError:
            sys.exit("CARLA Python API not found. Install the wheel matching your server, "
                     "e.g. `pip install carla==0.9.15`, and start the server first.")
        import torch
        from torchvision import transforms
        from src.demo_engine import LatentPlanner

        self.carla = carla
        self.torch = torch
        self.args = args
        self.dt = 1.0 / args.hz
        self.ticks_per_keyframe = int(round(KEYFRAME_DT / self.dt))
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        print("[Planner] Loading V-JEPA 2 encoder + world model...")
        self.planner = LatentPlanner(args.checkpoint, load_encoder=True, dt=KEYFRAME_DT)
        print(f"  {self.planner.info['label']} on {self.planner.device}")

        self.client = carla.Client(args.host, args.port)
        self.client.set_timeout(30.0)
        self.world = self.client.get_world()
        if args.town and not self.world.get_map().name.endswith(args.town):
            self.world = self.client.load_world(args.town)
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.dt
        self.world.apply_settings(settings)
        self.tm = self.client.get_trafficmanager(args.tm_port)
        self.tm.set_synchronous_mode(True)

        self.actors = []
        self.collisions = []
        self.lane_invasions = 0
        self._spawn()

    # -- setup ---------------------------------------------------------------
    def _spawn(self):
        carla, world = self.carla, self.world
        bp_lib = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        vehicle_bp = bp_lib.find(self.args.vehicle)
        vehicle_bp.set_attribute("role_name", "hero")
        self.vehicle = None
        for k in range(len(spawn_points)):
            sp = spawn_points[(self.args.spawn + k) % len(spawn_points)]
            self.vehicle = world.try_spawn_actor(vehicle_bp, sp)
            if self.vehicle is not None:
                break
        if self.vehicle is None:
            raise RuntimeError("No free spawn point for the ego vehicle.")
        self.actors.append(self.vehicle)
        world.tick()

        # Rear-axle offset, wheelbase and max steer from the vehicle physics
        # (wheel positions are world coordinates in cm; order FL, FR, RL, RR)
        tf = self.vehicle.get_transform()
        fwd = tf.get_forward_vector()
        try:
            wheels = self.vehicle.get_physics_control().wheels
            local_x = [(w.position.x / 100 - tf.location.x) * fwd.x + (w.position.y / 100 - tf.location.y) * fwd.y
                       for w in wheels]
            front, rear = 0.5 * (local_x[0] + local_x[1]), 0.5 * (local_x[2] + local_x[3])
            self.rear_offset, wheelbase = rear, front - rear
            max_steer = math.radians(wheels[0].max_steer_angle)
            if not (1.5 < wheelbase < 5.0):
                raise ValueError(wheelbase)
        except Exception:
            self.rear_offset, wheelbase, max_steer = -1.4, 2.8, math.radians(35.0)
        print(f"[Vehicle] {self.args.vehicle}: wheelbase {wheelbase:.2f} m, rear axle {self.rear_offset:+.2f} m, "
              f"max steer {math.degrees(max_steer):.0f}°")

        self.tracker = TrajectoryTracker(
            lateral=PurePursuit(wheelbase=wheelbase, max_steer_rad=max_steer),
            longitudinal=SpeedController(PID(kp=0.35, ki=0.05, kd=0.02)),
        )

        # Camera pose relative to the rear axle, like nuScenes CAM_FRONT (≈1.7 m ahead, 1.5 m up)
        self.cam_x, self.cam_z = self.args.cam_x, self.args.cam_z
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_W))
        cam_bp.set_attribute("image_size_y", str(CAM_H))
        cam_bp.set_attribute("fov", str(CAM_FOV_DEG))
        mount = carla.Location(x=self.cam_x + self.rear_offset, z=self.cam_z)
        self.camera = world.spawn_actor(cam_bp, carla.Transform(mount), attach_to=self.vehicle)
        self.actors.append(self.camera)
        self.image_queue = queue.Queue()
        self.camera.listen(self.image_queue.put)
        self.K = camera_intrinsics(CAM_W, CAM_H, CAM_FOV_DEG)

        col = world.spawn_actor(bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=self.vehicle)
        col.listen(lambda e: self.collisions.append((e.timestamp, e.other_actor.type_id)))
        lane = world.spawn_actor(bp_lib.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=self.vehicle)
        lane.listen(lambda e: setattr(self, "lane_invasions", self.lane_invasions + 1))
        self.actors += [col, lane]

    # -- state ---------------------------------------------------------------
    def rear_axle_pose(self) -> tuple[float, float, float]:
        tf = self.vehicle.get_transform()
        x, y, yaw = carla_to_rh(tf.location.x, tf.location.y, tf.rotation.yaw)
        return x + self.rear_offset * math.cos(yaw), y + self.rear_offset * math.sin(yaw), yaw

    def forward_speed(self) -> float:
        v = self.vehicle.get_velocity()
        _, _, yaw = self.rear_axle_pose()
        return v.x * math.cos(yaw) + (-v.y) * math.sin(yaw)

    def _image_for_frame(self, frame: int):
        while True:
            img = self.image_queue.get(timeout=10.0)
            if img.frame >= frame:
                return img

    def _to_tensor(self, image):
        from PIL import Image
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        rgb = arr[:, :, 2::-1].copy()
        return self.transform(Image.fromarray(rgb)), rgb

    # -- visualisation -------------------------------------------------------
    def _draw_world(self, out: dict, pose: tuple):
        carla = self.carla
        z = self.vehicle.get_transform().location.z + 0.3
        life = KEYFRAME_DT + 0.05
        for k, mode in enumerate(out["modes"]):
            pts = rh_to_carla_xy(local_to_world(np.vstack([[0, 0], mode]), *pose))
            sel = k == out["best"]
            color = carla.Color(0, 220, 255) if sel else carla.Color(160, 120, 255)
            for a, b in zip(pts[:-1], pts[1:]):
                self.world.debug.draw_line(carla.Location(a[0], a[1], z), carla.Location(b[0], b[1], z),
                                           thickness=0.12 if sel else 0.04, color=color, life_time=life)

    def _hud(self, rgb: np.ndarray, paths: list | None, best: int, cmd, speed: float, info: str):
        """`paths`: each mode's path (plan origin included) in the CURRENT vehicle frame."""
        import cv2
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for k, path in enumerate(paths or []):
            dense = np.concatenate([np.linspace(a, b, 12) for a, b in zip(path[:-1], path[1:])])
            uv = project_ego_points(dense, self.K, self.cam_x, self.cam_z).astype(np.int32)
            sel = k == best
            color = (255, 220, 0) if sel else (255, 120, 160)
            if len(uv) > 1:
                cv2.polylines(img, [uv], False, color, 4 if sel else 1, cv2.LINE_AA)
        text = f"v {speed:4.1f} m/s  steer {cmd.steer:+.2f}  thr {cmd.throttle:.2f}  brk {cmd.brake:.2f}" if cmd else "warm-up"
        cv2.rectangle(img, (0, 0), (CAM_W, 44), (15, 15, 15), -1)
        cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(img, info, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1, cv2.LINE_AA)
        return img

    # -- main loop -----------------------------------------------------------
    def run(self):
        args = self.args
        cv2 = None
        if not args.no_hud or args.record:
            try:
                import cv2  # noqa: F811
            except ImportError:
                print("[HUD] opencv-python not installed; HUD and recording disabled.")
        writer = None
        if cv2 is not None and args.record:
            writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), args.hz, (CAM_W, CAM_H))

        spectator = self.world.get_spectator()
        clip = collections.deque(maxlen=CLIP_LEN)
        key_poses = collections.deque(maxlen=2)
        trace, plans = [], []
        plan = plan_world = out = cmd = None
        modes_world = []
        t_plan = 0.0
        info = "warm-up: Traffic Manager autopilot"
        self.vehicle.set_autopilot(True, args.tm_port)
        autopilot = True

        n_ticks = int(args.seconds * args.hz)
        for tick in range(n_ticks):
            frame = self.world.tick()
            t = tick * self.dt
            image = self._image_for_frame(frame)
            pose = self.rear_axle_pose()
            speed = self.forward_speed()
            trace.append((t, *pose))

            if tick % self.ticks_per_keyframe == 0:
                tensor, rgb = self._to_tensor(image)
                clip.append(tensor)
                key_poses.append(pose)

                if len(clip) == CLIP_LEN and len(key_poses) == 2:
                    if autopilot:
                        self.vehicle.set_autopilot(False, args.tm_port)
                        autopilot = False
                        self.tracker.reset()
                    v_x, yaw_rate = past_kinematics(key_poses[0], key_poses[1], KEYFRAME_DT)
                    t0 = time.perf_counter()
                    tokens = self.planner.encode(self.torch.stack(list(clip)))
                    enc_ms = (time.perf_counter() - t0) * 1000.0
                    out = self.planner.plan(tokens, v_x, yaw_rate)
                    plan = plan_from_waypoints(out["modes"][out["best"]], dt=KEYFRAME_DT, v0=speed)
                    plan_world = local_to_world(plan.xy, *pose)
                    modes_world = [local_to_world(np.vstack([[0, 0], m]), *pose) for m in out["modes"]]
                    t_plan = t
                    plans.append({
                        "t": round(t, 3), "pose": [round(p, 4) for p in pose],
                        "speed": round(v_x, 3), "yaw_rate": round(yaw_rate, 4),
                        "modes": np.round(out["modes"], 3).tolist(),
                        "probs": np.round(out["probs"], 4).tolist(), "best": out["best"],
                        "encode_ms": round(enc_ms, 1), "plan_ms": round(out["latency_ms"], 1),
                    })
                    info = (f"plan #{len(plans)}  mode m{out['best']} ({out['probs'][out['best']] * 100:.0f}%)  "
                            f"encode {enc_ms:.0f} ms  plan {out['latency_ms']:.0f} ms")
                    self._draw_world(out, pose)
            else:
                rgb = None

            if plan is not None:
                path_local = world_to_local(plan_world, *pose)
                cmd = self.tracker.control(path_local, plan, t - t_plan, speed, self.dt)
                self.vehicle.apply_control(self.carla.VehicleControl(
                    throttle=cmd.throttle, steer=steer_to_carla(cmd.steer), brake=cmd.brake))

            if args.spectator:
                tf = self.vehicle.get_transform()
                back = tf.transform(self.carla.Location(x=-8.0, z=4.0))
                spectator.set_transform(self.carla.Transform(back, self.carla.Rotation(pitch=-15.0, yaw=tf.rotation.yaw)))

            if cv2 is not None:
                if rgb is None:
                    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
                    rgb = arr[:, :, 2::-1].copy()
                paths = [world_to_local(m, *pose) for m in modes_world]
                hud = self._hud(rgb, paths, out["best"] if out else -1, cmd, speed, info)
                if writer is not None:
                    writer.write(hud)
                if not args.no_hud:
                    cv2.imshow("LatentDrive · CARLA", hud)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            if self.collisions and args.stop_on_collision:
                print(f"[Stop] Collision with {self.collisions[-1][1]} at t={t:.1f}s")
                break

        if writer is not None:
            writer.release()
        self._summarize(trace, plans)

    # -- evaluation ----------------------------------------------------------
    def _summarize(self, trace: list, plans: list):
        """Hindsight check: each plan vs where the car actually was 0.5 / 1.0 / 1.5 s later."""
        trace = np.asarray(trace)
        errs = []
        for p in plans:
            ts = p["t"] + KEYFRAME_DT * np.arange(1, 4)
            if ts[-1] > trace[-1, 0]:
                continue
            actual = np.stack([np.interp(ts, trace[:, 0], trace[:, 1]), np.interp(ts, trace[:, 0], trace[:, 2])], 1)
            actual_local = world_to_local(actual, *p["pose"])
            errs.append(np.linalg.norm(np.asarray(p["modes"][p["best"]]) - actual_local, axis=1))
        summary = {
            "duration_s": round(float(trace[-1, 0]), 1) if len(trace) else 0.0,
            "plans": len(plans),
            "collisions": len(self.collisions),
            "lane_invasions": self.lane_invasions,
            "distance_m": round(float(np.linalg.norm(np.diff(trace[:, 1:3], axis=0), axis=1).sum()), 1) if len(trace) > 1 else 0.0,
            "mean_encode_ms": round(float(np.mean([p["encode_ms"] for p in plans])), 1) if plans else None,
        }
        if errs:
            errs = np.asarray(errs)
            summary["plan_vs_actual_ade_m"] = round(float(errs.mean()), 3)
            summary["plan_vs_actual_fde_m"] = round(float(errs[:, -1].mean()), 3)
        print("\n[Summary] " + json.dumps(summary, indent=2))
        if self.args.log:
            with open(self.args.log, "w") as f:
                json.dump({"summary": summary, "plans": plans}, f)
            print(f"  Plan log written to {self.args.log}")

    def close(self):
        try:
            self.world.apply_settings(self.original_settings)
            self.tm.set_synchronous_mode(False)
        finally:
            for a in reversed(self.actors):
                try:
                    if hasattr(a, "stop"):
                        a.stop()
                    a.destroy()
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser(description="Closed-loop LatentDrive planner in CARLA")
    parser.add_argument("--checkpoint", required=True, help="LatentWorldModelV2 checkpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm_port", type=int, default=8000)
    parser.add_argument("--town", default=None, help="e.g. Town10HD_Opt (default: current map)")
    parser.add_argument("--vehicle", default="vehicle.tesla.model3")
    parser.add_argument("--spawn", type=int, default=0, help="Spawn point index")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--hz", type=float, default=20.0, help="Control rate; must be a multiple of the 2 Hz keyframe rate")
    parser.add_argument("--cam_x", type=float, default=1.7, help="Camera distance ahead of the rear axle (m)")
    parser.add_argument("--cam_z", type=float, default=1.5, help="Camera height (m); raise if the roof is visible")
    parser.add_argument("--spectator", action="store_true", help="Chase camera on the CARLA spectator")
    parser.add_argument("--no_hud", action="store_true", help="Disable the OpenCV HUD window")
    parser.add_argument("--record", default=None, help="Write the HUD to an .mp4")
    parser.add_argument("--log", default=os.path.join(_PROJECT_ROOT, "results", "carla_plans.json"))
    parser.add_argument("--stop_on_collision", action="store_true")
    args = parser.parse_args()
    if abs(args.hz * KEYFRAME_DT - round(args.hz * KEYFRAME_DT)) > 1e-6:
        parser.error("--hz must be a multiple of 2 so keyframes land on simulator ticks")

    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    driver = ClosedLoopDriver(args)
    try:
        driver.run()
    finally:
        driver.close()


if __name__ == "__main__":
    main()
