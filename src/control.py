"""
control.py — Trajectory tracking between the LatentDrive decoder and a vehicle
==============================================================================
The trajectory decoder outputs K=6 candidate plans, each with 3 waypoints at
0.5 s, 1.0 s, 1.5 s. Waypoints are ABSOLUTE positions in the anchor ego frame
(not per-step deltas), so no integration is needed: a plan is a polyline from
the ego origin through the waypoints, with a speed profile implied by the
waypoint spacing.

  decoded waypoints → Plan (path + speed profile)
                    → Pure Pursuit (steering) + PID (throttle / brake)

Frame convention (nuScenes ego frame, used everywhere in this module):
  x forward, y LEFT, yaw counter-clockwise positive, origin at the rear axle.
  Positive steering angle turns LEFT.

CARLA's vehicle frame is x forward, y RIGHT and its steer command is positive
to the RIGHT; use `ego_to_carla_local` / `steer_to_carla` at the boundary.

Nothing here depends on torch or carla, so it runs in the dashboard, the CARLA
bridge, and unit tests alike.
"""

import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Frame helpers
# ---------------------------------------------------------------------------
def local_to_world(points: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Maps [N, 2] points from a frame posed at (x, y, yaw) into the parent frame."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.empty_like(pts)
    out[:, 0] = x + c * pts[:, 0] - s * pts[:, 1]
    out[:, 1] = y + s * pts[:, 0] + c * pts[:, 1]
    return out


def world_to_local(points: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Inverse of `local_to_world`."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    dx = pts[:, 0] - x
    dy = pts[:, 1] - y
    out = np.empty_like(pts)
    out[:, 0] = c * dx + s * dy
    out[:, 1] = -s * dx + c * dy
    return out


def ego_to_carla_local(points: np.ndarray) -> np.ndarray:
    """nuScenes ego frame (y left) → CARLA vehicle frame (y right)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    pts[:, 1] *= -1.0
    return pts


def steer_to_carla(steer_norm: float) -> float:
    """Normalized steer (+ = left) → CARLA VehicleControl.steer (+ = right)."""
    return float(np.clip(-steer_norm, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Plan: decoded waypoints → path + speed / heading profiles
# ---------------------------------------------------------------------------
@dataclass
class Plan:
    t: np.ndarray        # [M+1] seconds since the plan was made, t[0] = 0
    xy: np.ndarray       # [M+1, 2] path in the plan's ego frame, xy[0] = origin
    speed: np.ndarray    # [M+1] m/s
    heading: np.ndarray  # [M+1] rad, relative to the ego heading at t = 0

    def speed_at(self, t: float) -> float:
        return float(np.interp(t, self.t, self.speed))

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.xy, axis=0), axis=1).sum())


def plan_from_waypoints(waypoints, dt: float = 0.5, v0: float | None = None) -> Plan:
    """
    Args:
        waypoints: [M, 2] absolute positions at t = dt, 2dt, ..., M·dt
        dt:        waypoint spacing in seconds
        v0:        current speed (m/s); defaults to the first segment's mean speed
    """
    wps = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
    xy = np.vstack([np.zeros((1, 2)), wps])
    seg = np.diff(xy, axis=0)
    seg_speed = np.linalg.norm(seg, axis=1) / dt

    speed = np.empty(len(xy))
    speed[0] = seg_speed[0] if v0 is None else float(v0)
    speed[1:-1] = 0.5 * (seg_speed[:-1] + seg_speed[1:])
    speed[-1] = seg_speed[-1]

    # Heading along the path; degenerate (stationary) segments keep the previous heading
    seg_heading = np.zeros(len(seg))
    prev = 0.0
    for i, (dx, dy) in enumerate(seg):
        if math.hypot(dx, dy) > 0.05:
            prev = math.atan2(dy, dx)
        seg_heading[i] = prev
    heading = np.concatenate([[0.0], seg_heading])

    t = np.arange(len(xy), dtype=np.float64) * dt
    return Plan(t=t, xy=xy, speed=speed, heading=heading)


# ---------------------------------------------------------------------------
# Lateral control: Pure Pursuit
# ---------------------------------------------------------------------------
def _closest_arc_length(path: np.ndarray, point: np.ndarray) -> float:
    seg = np.diff(path, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    best_d, best_s = float("inf"), 0.0
    for i in range(len(seg)):
        if seg_len[i] < 1e-9:
            continue
        u = float(np.clip(np.dot(point - path[i], seg[i]) / seg_len[i] ** 2, 0.0, 1.0))
        d = float(np.linalg.norm(path[i] + u * seg[i] - point))
        if d < best_d:
            best_d, best_s = d, cum[i] + u * seg_len[i]
    return best_s


def point_at_arc_length(path: np.ndarray, s: float) -> np.ndarray:
    """Point at arc length `s` along the polyline, extrapolating past the end."""
    seg = np.diff(path, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    if s >= cum[-1]:
        valid = np.nonzero(seg_len > 1e-6)[0]
        if len(valid) == 0:
            return path[-1].copy()
        i = valid[-1]
        return path[-1] + seg[i] / seg_len[i] * (s - cum[-1])
    i = int(np.searchsorted(cum, s, side="right") - 1)
    frac = (s - cum[i]) / max(seg_len[i], 1e-9)
    return path[i] + frac * seg[i]


@dataclass
class PurePursuit:
    wheelbase: float = 2.8          # m (nuScenes Renault Zoe ≈ 2.59, CARLA Model 3 ≈ 2.9)
    max_steer_rad: float = 0.61     # ≈ 35°
    lookahead_gain: float = 0.6     # s: lookahead = gain · speed + min
    min_lookahead: float = 2.5      # m
    max_lookahead: float = 12.0     # m

    def lookahead(self, speed: float) -> float:
        return float(np.clip(self.lookahead_gain * speed + self.min_lookahead,
                             self.min_lookahead, self.max_lookahead))

    def steer(self, path_local: np.ndarray, speed: float) -> tuple[float, np.ndarray]:
        """
        Args:
            path_local: [N, 2] path expressed in the CURRENT vehicle frame
            speed:      current speed (m/s)
        Returns:
            (steering angle in rad, + = left; lookahead target point [2])
        """
        path = np.asarray(path_local, dtype=np.float64).reshape(-1, 2)
        ld = self.lookahead(speed)
        s0 = _closest_arc_length(path, np.zeros(2))
        target = point_at_arc_length(path, s0 + ld)
        dist = float(np.hypot(target[0], target[1]))
        if dist < 1e-3:
            return 0.0, target
        alpha = math.atan2(target[1], target[0])
        delta = math.atan2(2.0 * self.wheelbase * math.sin(alpha), dist)
        return float(np.clip(delta, -self.max_steer_rad, self.max_steer_rad)), target


# ---------------------------------------------------------------------------
# Longitudinal control: PID on speed error → throttle / brake
# ---------------------------------------------------------------------------
@dataclass
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    integral_limit: float = 2.0
    _integral: float = 0.0
    _prev_error: float | None = None

    def reset(self):
        self._integral = 0.0
        self._prev_error = None

    def step(self, error: float, dt: float) -> float:
        self._integral = float(np.clip(self._integral + error * dt, -self.integral_limit, self.integral_limit))
        deriv = 0.0 if self._prev_error is None or dt <= 0 else (error - self._prev_error) / dt
        self._prev_error = error
        return self.kp * error + self.ki * self._integral + self.kd * deriv


@dataclass
class SpeedController:
    pid: PID
    max_throttle: float = 0.75
    max_brake: float = 1.0
    brake_gain: float = 0.5
    coast_band: float = 0.3      # m/s of overspeed tolerated before braking
    stop_speed: float = 0.3      # target below this (and nearly stopped) → hold brake

    def step(self, target: float, current: float, dt: float) -> tuple[float, float]:
        if target < self.stop_speed and current < 0.5:
            self.pid.reset()
            return 0.0, self.max_brake
        error = target - current
        u = self.pid.step(error, dt)
        if u >= 0.0:
            return float(min(u, self.max_throttle)), 0.0
        if error < -self.coast_band:
            return 0.0, float(min(-u * self.brake_gain, self.max_brake))
        return 0.0, 0.0


# ---------------------------------------------------------------------------
# Combined tracker
# ---------------------------------------------------------------------------
@dataclass
class ControlCommand:
    steer_rad: float       # + = left
    steer: float           # normalized to [-1, 1], + = left
    throttle: float        # [0, 1]
    brake: float           # [0, 1]
    target_speed: float    # m/s
    target_xy: tuple       # lookahead point in the current vehicle frame

    def to_dict(self) -> dict:
        return {
            "steer_rad": round(self.steer_rad, 4),
            "steer": round(self.steer, 4),
            "throttle": round(self.throttle, 4),
            "brake": round(self.brake, 4),
            "target_speed": round(self.target_speed, 3),
            "target_xy": [round(float(v), 3) for v in self.target_xy],
        }


class TrajectoryTracker:
    """Pure Pursuit steering + PID speed tracking of a receding-horizon `Plan`."""

    def __init__(
        self,
        lateral: PurePursuit | None = None,
        longitudinal: SpeedController | None = None,
        speed_preview_s: float = 0.5,
    ):
        self.lateral = lateral or PurePursuit()
        self.longitudinal = longitudinal or SpeedController(PID(kp=0.35, ki=0.05, kd=0.02))
        self.speed_preview_s = speed_preview_s

    def reset(self):
        self.longitudinal.pid.reset()

    def control(self, path_local: np.ndarray, plan: Plan, t_since_plan: float,
                speed: float, dt: float) -> ControlCommand:
        """
        Args:
            path_local:   plan.xy re-expressed in the current vehicle frame
            plan:         active plan (for its speed profile)
            t_since_plan: seconds elapsed since the plan was made
            speed:        current speed (m/s)
            dt:           control period (s)
        """
        target_speed = plan.speed_at(t_since_plan + self.speed_preview_s)
        if plan.length < 0.3:
            steer_rad, target = 0.0, np.zeros(2)
        else:
            steer_rad, target = self.lateral.steer(path_local, speed)
        throttle, brake = self.longitudinal.step(target_speed, speed, dt)
        steer_norm = float(np.clip(steer_rad / self.lateral.max_steer_rad, -1.0, 1.0))
        return ControlCommand(steer_rad, steer_norm, throttle, brake, target_speed, tuple(target))


# ---------------------------------------------------------------------------
# Kinematic bicycle (rear-axle reference) for previews and tests
# ---------------------------------------------------------------------------
@dataclass
class KinematicBicycle:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    wheelbase: float = 2.8
    max_accel: float = 3.0     # m/s² at full throttle
    max_decel: float = 8.0     # m/s² at full brake
    drag: float = 0.05         # 1/s

    def step(self, steer_rad: float, throttle: float, brake: float, dt: float):
        accel = throttle * self.max_accel - brake * self.max_decel - self.drag * self.v
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw += self.v / self.wheelbase * math.tan(steer_rad) * dt
        self.v = max(0.0, self.v + accel * dt)


def simulate_tracking(
    plan: Plan,
    v0: float,
    tracker: TrajectoryTracker | None = None,
    sim_dt: float = 0.05,
    duration: float | None = None,
) -> dict:
    """
    Open-loop preview: a kinematic bicycle starting at the plan origin with speed
    v0 tracks `plan` for `duration` seconds (default: the plan horizon).
    Returns the executed path and control traces in the plan frame.
    """
    tracker = tracker or TrajectoryTracker()
    tracker.reset()
    car = KinematicBicycle(v=float(v0), wheelbase=tracker.lateral.wheelbase)
    duration = float(plan.t[-1]) if duration is None else duration
    n_steps = int(round(duration / sim_dt))

    ts, xs, ys, yaws, vs = [0.0], [car.x], [car.y], [car.yaw], [car.v]
    steers, throttles, brakes = [], [], []
    for k in range(n_steps):
        path_local = world_to_local(plan.xy, car.x, car.y, car.yaw)
        cmd = tracker.control(path_local, plan, k * sim_dt, car.v, sim_dt)
        car.step(cmd.steer_rad, cmd.throttle, cmd.brake, sim_dt)
        steers.append(cmd.steer)
        throttles.append(cmd.throttle)
        brakes.append(cmd.brake)
        ts.append((k + 1) * sim_dt)
        xs.append(car.x)
        ys.append(car.y)
        yaws.append(car.yaw)
        vs.append(car.v)

    return {
        "t": np.array(ts),
        "xy": np.stack([xs, ys], axis=1),
        "yaw": np.array(yaws),
        "speed": np.array(vs),
        "steer": np.array(steers),
        "throttle": np.array(throttles),
        "brake": np.array(brakes),
    }


def tracking_error(executed: dict, plan: Plan) -> np.ndarray:
    """Distance between the executed path and each plan waypoint at its timestamp: [M]."""
    ex = np.interp(plan.t[1:], executed["t"], executed["xy"][:, 0])
    ey = np.interp(plan.t[1:], executed["t"], executed["xy"][:, 1])
    return np.hypot(ex - plan.xy[1:, 0], ey - plan.xy[1:, 1])
