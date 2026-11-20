"""LatentDrive Native Closed-Loop MetaDrive Demonstration with Active Traffic & Pedestrians.

Runs on macOS / Linux / Windows main thread with native 3D onscreen rendering.
Controls the vehicle using live V-JEPA 2 visual tokens + LatentDrive trajectory predictor.
Spawns moving traffic vehicles and crossing pedestrians right in front of the vehicle.
"""

import os
import sys
import time
import math
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.model import VJEPAEncoder, load_token_world_model
from src.metrics import constant_velocity_trajectory
from src.metadrive_sim import waypoint_tracking_action, MetaDriveSimulator


def spawn_pedestrian(env, vehicle, pedestrian_class, rng, distance_ahead=12.0):
    """Spawn a pedestrian crossing the road in front of the vehicle."""
    if pedestrian_class is None:
        return None
    lane = vehicle.lane
    if lane is None:
        return None

    longitudinal, _ = lane.local_coordinates(vehicle.position)
    crossing_longitudinal = min(float(longitudinal) + distance_ahead, lane.length - 2.0)
    if crossing_longitudinal - float(longitudinal) < 4.0:
        return None

    # Alternate crossing from left-to-right or right-to-left
    start_side = -1.0 if rng.integers(0, 2) == 0 else 1.0
    start_lateral = start_side * lane.width * 0.45
    target_lateral = -start_lateral
    start_pos = np.asarray(lane.position(crossing_longitudinal, start_lateral), dtype=np.float64)[:2]
    end_pos = np.asarray(lane.position(crossing_longitudinal, target_lateral), dtype=np.float64)[:2]
    direction = end_pos - start_pos
    heading = math.atan2(direction[1], direction[0])

    try:
        ped = env.engine.spawn_object(
            pedestrian_class,
            position=start_pos.tolist(),
            heading_theta=heading,
            random_seed=int(rng.integers(0, 2**31 - 1)),
        )
        if ped is not None:
            # Set walking speed across lane
            ped.set_velocity(direction.tolist(), value=1.2, in_local_frame=False)
            return {
                "pedestrian": ped,
                "lane": lane,
                "target_lateral": target_lateral,
                "spawn_step": 0,
            }
    except Exception as exc:
        print(f"[Pedestrian Warning] Could not spawn pedestrian: {exc}")
    return None


def run_demo(
    seed: int = 0,
    duration_seconds: float = 60.0,
    pedestrians_enabled: bool = True,
    traffic_density: float = 0.22,
    use_onscreen: bool = True,
):
    import metadrive
    from metadrive.component.sensors.rgb_camera import RGBCamera
    pedestrian_class = (
        metadrive.component.traffic_participants.pedestrian.Pedestrian
        if pedestrians_enabled else None
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[LatentDrive Demo] Running on device: {device}")

    # Checkpoint paths
    ckpt_path = os.environ.get(
        "LATENTDRIVE_CHECKPOINT",
        os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model_custom_ac_v3_residual_anchor.pt"),
    )
    encoder_path = os.environ.get(
        "LATENTDRIVE_ENCODER_CHECKPOINT",
        os.path.join(_PROJECT_ROOT, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt"),
    )

    print(f"[LatentDrive Demo] Loading model checkpoint: {ckpt_path}")
    model, predictor_config, _, checkpoint = load_token_world_model(
        ckpt_path, device=str(device)
    )
    action_stats = checkpoint.get("action_stats", {})

    print(f"[LatentDrive Demo] Loading V-JEPA 2 ViT-B encoder: {encoder_path}")
    encoder = VJEPAEncoder(ckpt_path=encoder_path).to(device).eval()

    print(f"[LatentDrive Demo] Initializing MetaDrive with traffic_density={traffic_density}...")
    env = metadrive.MetaDriveEnv(
        config={
            "map": 7,
            "num_scenarios": 1,
            "start_seed": seed,
            "traffic_density": traffic_density,
            "traffic_mode": "respawn",      # Continuously respawn moving cars
            "accident_prob": 0.15,
            "use_render": use_onscreen,
            "image_observation": True,
            "norm_pixel": True,
            "window_size": (960, 540),
            "sensors": {"rgb_camera": (RGBCamera, 384, 384)},
            "decision_repeat": 5,
            "physics_world_step_size": 0.02,
            "horizon": math.ceil(duration_seconds / 0.1),
            "log_level": 40,
            "out_of_road_done": False,       # Keep running so user can see vehicles & peds
            "crash_vehicle_done": False,     # Don't abort on minor bumper scrape
            "vehicle_config": {
                "image_source": "rgb_camera",
                "show_lidar": False,
                "show_navi_mark": False,
            },
        }
    )

    observation, _ = env.reset(seed=seed)
    vehicle = env.agent

    # Camera sensor
    sensor = env.engine.get_sensor("rgb_camera")
    camera_obs = sensor.perceive(to_float=False)
    if camera_obs.dtype != np.uint8:
        camera_obs = (np.clip(camera_obs, 0, 1) * 255).astype(np.uint8)
    if camera_obs.shape[-1] == 4:
        camera_obs = camera_obs[..., :3]

    frame_history = deque((camera_obs.copy() for _ in range(8)), maxlen=8)

    # Spawn first pedestrian right in front of vehicle (12m ahead)
    rng = np.random.default_rng(seed)
    active_crossing = (
        spawn_pedestrian(env, vehicle, pedestrian_class, rng, distance_ahead=12.0)
        if pedestrians_enabled else None
    )
    next_crossing_step = 80  # Step to spawn next pedestrian

    step_dt = 0.1
    max_steps = math.ceil(duration_seconds / step_dt)
    previous_sample_pos = np.asarray(vehicle.position, dtype=np.float64).copy()
    previous_sample_heading = float(vehicle.heading_theta)
    cond_speed = 0.0
    cond_yaw_rate = 0.0
    route = None
    target_speed_mps = 0.0
    prediction_count = 0

    print("\n" + "=" * 65)
    print("  LATENTDRIVE ACTIVE TRAFFIC & PEDESTRIAN SIMULATION RUNNING")
    print("=" * 65)
    print(f"  Duration    : {duration_seconds}s ({max_steps} steps)")
    print(f"  Traffic     : Active (density={traffic_density}, mode=respawn)")
    print(f"  Pedestrians : {'Active (crossing ahead)' if pedestrians_enabled else 'Disabled'}")
    print(f"  Controls    : Press [C] in 3D window to switch camera view!")
    print(f"                Press [B] for Top-down, [H] for Help, [P] to pause.")
    print("=" * 65 + "\n")

    for step_idx in range(max_steps):
        step_started = time.monotonic()

        # Manage pedestrian crossings
        if pedestrians_enabled:
            if active_crossing is None and step_idx >= next_crossing_step:
                active_crossing = spawn_pedestrian(
                    env, vehicle, pedestrian_class, rng, distance_ahead=14.0
                )
                if active_crossing is not None:
                    active_crossing["spawn_step"] = step_idx
                    print(f"\n🚶 [Pedestrian Spawned] Crossing road ahead at step {step_idx}!")
                next_crossing_step = step_idx + 80

            if active_crossing is not None:
                ped = active_crossing["pedestrian"]
                lane = active_crossing["lane"]
                _, lateral = lane.local_coordinates(ped.position)
                crossed = abs(lateral - active_crossing["target_lateral"]) <= 0.25
                timed_out = (step_idx - active_crossing["spawn_step"]) >= 100
                if crossed or timed_out:
                    try:
                        env.engine.clear_objects([ped.id])
                    except Exception:
                        pass
                    active_crossing = None
                    next_crossing_step = step_idx + 60

        # Update causal conditioning velocity every 0.5s (5 steps)
        if step_idx > 0 and step_idx % 5 == 0:
            pos = np.asarray(vehicle.position, dtype=np.float64)
            hdg = float(vehicle.heading_theta)
            disp = pos - previous_sample_pos
            fwd = np.asarray([math.cos(hdg), math.sin(hdg)])
            cond_speed = float(np.dot(disp, fwd) / 0.5)
            hdg_diff = (hdg - previous_sample_heading + math.pi) % (2 * math.pi) - math.pi
            cond_yaw_rate = float(hdg_diff / 0.5)
            previous_sample_pos = pos.copy()
            previous_sample_heading = hdg

        # Predict new trajectory every 1.0s (10 steps)
        if step_idx % 10 == 0:
            frames = np.stack(list(frame_history), axis=0)  # [8, 384, 384, 3]
            t0 = time.perf_counter()

            # Preprocess clip
            clip = torch.from_numpy(frames).to(device, dtype=torch.float32)
            clip = clip.permute(0, 3, 1, 2).div_(255.0)
            mean = clip.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = clip.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            clip = ((clip - mean) / std).unsqueeze(0)

            speed_t = torch.tensor([cond_speed], dtype=torch.float32, device=device)
            yaw_t = torch.tensor([cond_yaw_rate], dtype=torch.float32, device=device)
            actions = torch.stack((speed_t, yaw_t), dim=-1)
            if action_stats:
                actions[:, 0] = (actions[:, 0] - float(action_stats["spd_mean"])) / float(action_stats["spd_std"])
                actions[:, 1] = (actions[:, 1] - float(action_stats["yaw_mean"])) / float(action_stats["yaw_std"])

            with torch.inference_mode():
                tokens, _ = encoder.forward_tokens(clip, pool_spatial=True)
                cv_prior = constant_velocity_trajectory(speed_t, yaw_t, dt=0.5, num_steps=3)
                _, candidate_paths, _, mode_logits = model.forward_from_tokens(
                    tokens.float(),
                    actions=actions,
                    return_all_modes=True,
                    cv_prior=cv_prior,
                )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            selected_mode = int(mode_logits[0].argmax().item())
            prob = float(F.softmax(mode_logits[0], dim=-1)[selected_mode].item())
            pred_waypoints = candidate_paths[0, selected_mode].detach().cpu().numpy()

            route, target_speed_mps = MetaDriveSimulator._world_route(vehicle, pred_waypoints)
            prediction_count += 1
            print(
                f"[Step {step_idx:4d} | {step_idx*0.1:4.1f}s] "
                f"Mode {selected_mode} ({prob*100:4.1f}%) | "
                f"Speed: {float(vehicle.speed):4.1f} m/s | "
                f"Target: {target_speed_mps:4.1f} m/s | "
                f"Inference: {latency_ms:5.1f}ms"
            )

        # Compute Pure Pursuit control action
        steering, throttle_brake = waypoint_tracking_action(
            vehicle.position,
            float(vehicle.heading_theta),
            float(vehicle.speed),
            route,
            target_speed_mps,
        )

        observation, _, terminated, truncated, info = env.step([steering, throttle_brake])

        # Update visual frame
        if (step_idx + 1) % 5 == 0:
            cam_frame = sensor.perceive(to_float=False)
            if cam_frame is not None:
                if cam_frame.dtype != np.uint8:
                    cam_frame = (np.clip(cam_frame, 0, 1) * 255).astype(np.uint8)
                if cam_frame.shape[-1] == 4:
                    cam_frame = cam_frame[..., :3]
                frame_history.append(cam_frame)

        if terminated or truncated:
            print(f"\n[LatentDrive Demo] Destination reached at step {step_idx}!")
            break

        elapsed = time.monotonic() - step_started
        if elapsed < step_dt:
            time.sleep(step_dt - elapsed)

    env.close()
    print("[LatentDrive Demo] Simulation finished successfully.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LatentDrive Closed-Loop MetaDrive Demo with Traffic & Pedestrians")
    parser.add_argument("--seed", type=int, default=2, help="Random traffic seed")
    parser.add_argument("--duration", type=float, default=45.0, help="Duration in seconds")
    parser.add_argument("--traffic", type=float, default=0.25, help="Traffic density (0.1 to 0.4)")
    parser.add_argument("--no-pedestrians", action="store_true", help="Disable pedestrians")
    parser.add_argument("--headless", action="store_true", help="Run without native 3D window")
    args = parser.parse_args()

    run_demo(
        seed=args.seed,
        duration_seconds=args.duration,
        pedestrians_enabled=not args.no_pedestrians,
        traffic_density=args.traffic,
        use_onscreen=not args.headless,
    )
