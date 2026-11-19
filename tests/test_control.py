"""
test_control.py — Trajectory tracking bridge (decoded waypoints → steer / throttle / brake)
==========================================================================================
Covers frame conventions (nuScenes y-left vs CARLA y-right), Pure Pursuit sign and
geometry, PID stop/hold behaviour, and closed-loop tracking on a kinematic bicycle.
"""

import math
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.control import (  # noqa: E402
    PurePursuit,
    TrajectoryTracker,
    ego_to_carla_local,
    local_to_world,
    plan_from_waypoints,
    simulate_tracking,
    steer_to_carla,
    tracking_error,
    world_to_local,
)


def arc_waypoints(speed: float, yaw_rate: float, dt: float = 0.5, n: int = 3) -> np.ndarray:
    """Same integration as metrics.constant_velocity_trajectory."""
    x = y = yaw = 0.0
    out = []
    for _ in range(n):
        yaw += yaw_rate * dt
        x += speed * math.cos(yaw) * dt
        y += speed * math.sin(yaw) * dt
        out.append([x, y])
    return np.array(out)


def test_frame_round_trip():
    pts = np.array([[1.0, 2.0], [-3.0, 0.5]])
    w = local_to_world(pts, 10.0, -4.0, 0.7)
    assert np.allclose(world_to_local(w, 10.0, -4.0, 0.7), pts)


def test_carla_conventions_flip_lateral_axis():
    assert np.allclose(ego_to_carla_local([[5.0, 1.0]]), [[5.0, -1.0]])
    assert steer_to_carla(0.4) == -0.4
    assert steer_to_carla(-2.0) == 1.0


def test_plan_profiles_from_absolute_waypoints():
    plan = plan_from_waypoints([[5.0, 0.0], [10.0, 0.0], [15.0, 0.0]], dt=0.5, v0=10.0)
    assert np.allclose(plan.t, [0.0, 0.5, 1.0, 1.5])
    assert np.allclose(plan.speed, 10.0)
    assert np.allclose(plan.heading, 0.0)
    assert math.isclose(plan.length, 15.0)


def test_pure_pursuit_sign_and_straight_line():
    pp = PurePursuit()
    straight = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    steer, _ = pp.steer(straight, speed=8.0)
    assert abs(steer) < 1e-9

    left = np.vstack([[0.0, 0.0], arc_waypoints(8.0, 0.3)])
    right = left * np.array([1.0, -1.0])
    s_left, _ = pp.steer(left, speed=8.0)
    s_right, _ = pp.steer(right, speed=8.0)
    assert s_left > 0.0 and s_right < 0.0
    assert math.isclose(s_left, -s_right, rel_tol=1e-9)


def test_tracks_straight_and_curved_plans():
    for speed, yaw_rate in [(8.0, 0.0), (8.0, 0.25), (5.0, -0.35)]:
        plan = plan_from_waypoints(arc_waypoints(speed, yaw_rate), dt=0.5, v0=speed)
        run = simulate_tracking(plan, v0=speed)
        err = tracking_error(run, plan)
        assert err.max() < 0.6, f"v={speed}, ω={yaw_rate}: tracking error {err}"
        if yaw_rate != 0.0:
            assert np.sign(run["steer"].mean()) == np.sign(yaw_rate)


def test_brakes_for_stationary_plan_and_holds_when_stopped():
    stop_plan = plan_from_waypoints(np.zeros((3, 2)), dt=0.5)
    run = simulate_tracking(stop_plan, v0=6.0, duration=3.0)
    assert run["brake"][:5].min() > 0.0
    assert run["speed"][-1] < 0.5
    assert run["throttle"].max() == 0.0


def test_speeds_up_toward_faster_plan():
    plan = plan_from_waypoints(arc_waypoints(10.0, 0.0), dt=0.5, v0=6.0)
    cmd = TrajectoryTracker().control(plan.xy, plan, 0.0, speed=6.0, dt=0.05)
    assert cmd.throttle > 0.0 and cmd.brake == 0.0
    assert cmd.target_speed > 6.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
