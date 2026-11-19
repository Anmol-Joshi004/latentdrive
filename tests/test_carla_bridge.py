"""
test_carla_bridge.py — CARLA-independent pieces of carla_demo.py
================================================================
  1. Left-handed CARLA poses ↔ right-handed planner frame.
  2. Causal [v_x, ω_z] matches the extract_tokens_255.py convention.
  3. Camera projection agrees with the nuScenes calibrated-sensor projection.
  4. Receding-horizon loop (re-plan at 2 Hz, plan frozen in world coordinates,
     re-expressed every 20 Hz tick) holds a curved road.
"""

import math
import os
import sys

import numpy as np
from pyquaternion import Quaternion

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from carla_demo import (  # noqa: E402
    KEYFRAME_DT,
    camera_intrinsics,
    carla_to_rh,
    past_kinematics,
    project_ego_points,
    rh_to_carla_xy,
)
from src.control import KinematicBicycle, TrajectoryTracker, local_to_world, plan_from_waypoints, world_to_local  # noqa: E402
from src.demo_engine import project_ground_path  # noqa: E402


def test_carla_pose_conversion():
    # CARLA yaw +90° points along +y (to the right); in the RH frame that is -y, yaw -90°
    x, y, yaw = carla_to_rh(3.0, 4.0, 90.0)
    assert (x, y) == (3.0, -4.0)
    assert math.isclose(yaw, -math.pi / 2)
    assert np.allclose(rh_to_carla_xy([[3.0, -4.0]]), [[3.0, 4.0]])


def test_past_kinematics_matches_extraction_convention():
    yaw0, yaw_rate, v, dt = 0.4, 0.2, 8.0, KEYFRAME_DT
    prev = (10.0, 5.0, yaw0)
    # constant-curvature motion over dt
    yaw1 = yaw0 + yaw_rate * dt
    r = v / yaw_rate
    cur = (prev[0] + r * (math.sin(yaw1) - math.sin(yaw0)), prev[1] - r * (math.cos(yaw1) - math.cos(yaw0)), yaw1)

    v_x, w = past_kinematics(prev, cur, dt)

    # extract_tokens_255.py: q_anchor_inv.rotate(anchor - prev)[0] / dt
    q_anchor = Quaternion(axis=[0, 0, 1], angle=cur[2])
    diff = q_anchor.inverse.rotate(np.array([cur[0] - prev[0], cur[1] - prev[1], 0.0]))
    assert math.isclose(v_x, diff[0] / dt, rel_tol=1e-9)
    assert math.isclose(w, yaw_rate, rel_tol=1e-9)
    assert 7.9 < v_x < 8.0  # chord is slightly shorter than the arc


def test_projection_matches_nuscenes_calibration():
    K = camera_intrinsics(1600, 900, 64.6)
    assert abs(K[0, 0] - 1266) < 5
    cam_x, cam_z = 1.7, 1.5
    # nuScenes-style calibrated sensor: camera → ego rotation for a forward camera
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    calib = {"t": np.array([cam_x, 0.0, cam_z]), "R": R, "K": K}

    path = np.array([[0.0, 0.0], [6.0, 0.5], [12.0, 1.5], [18.0, 3.0]])
    ref = np.array(project_ground_path(path, calib))
    from src.demo_engine import densify_path
    dense = densify_path(path)
    ours = project_ego_points(dense, K, cam_x, cam_z)
    assert ours.shape == ref.shape
    assert np.allclose(ours, ref, atol=0.06)
    # left of the ego (y > 0) appears left of the image centre, ground below the horizon
    assert ours[-1, 0] < 800 and ours[-1, 1] > 450


def test_receding_horizon_follows_curved_road():
    radius, speed, hz = 40.0, 8.0, 20.0
    dt = 1.0 / hz

    def road_plan(pose):
        """Oracle 'decoder': 3 waypoints 0.5/1.0/1.5 s ahead on a left-curving circle."""
        x, y, _ = pose
        theta = math.atan2(y - radius, x) + math.pi / 2
        pts = []
        for k in range(1, 4):
            a = theta + speed * KEYFRAME_DT * k / radius
            pts.append([radius * math.sin(a), radius - radius * math.cos(a)])
        return world_to_local(np.array(pts), *pose)

    car = KinematicBicycle(v=6.0)
    tracker = TrajectoryTracker()
    per_key = int(round(KEYFRAME_DT * hz))
    deviations = []
    for tick in range(int(30 * hz)):
        pose = (car.x, car.y, car.yaw)
        if tick % per_key == 0:
            plan = plan_from_waypoints(road_plan(pose), dt=KEYFRAME_DT, v0=car.v)
            plan_world = local_to_world(plan.xy, *pose)
            t_plan = tick * dt
        cmd = tracker.control(world_to_local(plan_world, *pose), plan, tick * dt - t_plan, car.v, dt)
        car.step(cmd.steer_rad, cmd.throttle, cmd.brake, dt)
        if tick > 5 * hz:
            deviations.append(abs(math.hypot(car.x, car.y - radius) - radius))
    assert max(deviations) < 0.5, f"max lateral deviation {max(deviations):.2f} m"
    assert abs(car.v - speed) < 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
