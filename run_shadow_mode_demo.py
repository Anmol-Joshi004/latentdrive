"""LatentDrive Shadow Mode Expert Benchmark.

The MetaDrive Expert Driver (PPO policy) safely navigates traffic, avoids collisions,
and follows the road, while LatentDrive runs live in 'Shadow Mode' predicting the
maneuvers from camera images. Compares AI predictions against Expert ground truth.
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
from src.metadrive_sim import MetaDriveSimulator


def spawn_pedestrian(env, vehicle, pedestrian_class, rng, distance_ahead=14.0):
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
            ped.set_velocity(direction.tolist(), value=1.2, in_local_frame=False)
            return {
                "pedestrian": ped,
                "lane": lane,
                "target_lateral": target_lateral,
                "spawn_step": 0,
            }
    except Exception as exc:
        pass
    return None


def run_shadow_mode(
    seed: int = 1,
    duration_seconds: float = 45.0,
    pedestrians_enabled: bool = True,
    traffic_density: float = 0.18,
    use_onscreen: bool = True,
):
    import metadrive
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.policy.expert_policy import ExpertPolicy
    pedestrian_class = (
        metadrive.component.traffic_participants.pedestrian.Pedestrian
        if pedestrians_enabled else None
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Shadow Mode] Running on device: {device}")

    # Checkpoint paths
    ckpt_path = os.environ.get(
        "LATENTDRIVE_CHECKPOINT",
        os.path.join(_PROJECT_ROOT, "results", "checkpoints", "best_model_custom_ac_v3_residual_anchor.pt"),
    )
    encoder_path = os.environ.get(
        "LATENTDRIVE_ENCODER_CHECKPOINT",
        os.path.join(_PROJECT_ROOT, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt"),
    )

    print(f"[Shadow Mode] Loading LatentDrive model: {ckpt_path}")
    model, predictor_config, _, checkpoint = load_token_world_model(
        ckpt_path, device=str(device)
    )
    action_stats = checkpoint.get("action_stats", {})

    print(f"[Shadow Mode] Loading V-JEPA 2 ViT-B encoder: {encoder_path}")
    encoder = VJEPAEncoder(ckpt_path=encoder_path).to(device).eval()

    print(f"[Shadow Mode] Initializing MetaDrive with Expert Driver (traffic={traffic_density})...")
    env = metadrive.MetaDriveEnv(
        config={
            "map": 7,
            "num_scenarios": 1,
            "start_seed": seed,
            "traffic_density": traffic_density,
            "traffic_mode": "respawn",
            "agent_policy": ExpertPolicy,      # Built-in PPO Expert Driver steers the vehicle!
            "use_render": use_onscreen,
            "image_observation": True,
            "norm_pixel": True,
            "window_size": (960, 540),
            "sensors": {"rgb_camera": (RGBCamera, 384, 384)},
            "decision_repeat": 5,
            "physics_world_step_size": 0.02,
            "horizon": math.ceil(duration_seconds / 0.1),
            "log_level": 40,
            "out_of_road_done": False,
            "crash_vehicle_done": False,
            "vehicle_config": {
                "image_source": "rgb_camera",
                "show_lidar": False,
                "show_navi_mark": False,
            },
        }
    )

    observation, _ = env.reset(seed=seed)
    vehicle = env.agent

    # Initial frame
    sensor = env.engine.get_sensor("rgb_camera")
    camera_obs = sensor.perceive(to_float=False)
    if camera_obs.dtype != np.uint8:
        camera_obs = (np.clip(camera_obs, 0, 1) * 255).astype(np.uint8)
    if camera_obs.shape[-1] == 4:
        camera_obs = camera_obs[..., :3]

    frame_history = deque((camera_obs.copy() for _ in range(8)), maxlen=8)

    # Spawn crossing pedestrian
    rng = np.random.default_rng(seed)
    active_crossing = (
        spawn_pedestrian(env, vehicle, pedestrian_class, rng, distance_ahead=15.0)
        if pedestrians_enabled else None
    )
    next_crossing_step = 90

    step_dt = 0.1
    max_steps = math.ceil(duration_seconds / step_dt)
    previous_sample_pos = np.asarray(vehicle.position, dtype=np.float64).copy()
    previous_sample_heading = float(vehicle.heading_theta)
    cond_speed = 0.0
    cond_yaw_rate = 0.0

    # Ring buffer of vehicle history for evaluating future ADE
    # stores (step_index, global_position, heading, local_predicted_waypoints)
    pending_evaluations = []
    recorded_positions = {}

    total_predictions = 0
    total_ade = 0.0
    modes_distribution = {}

    print("\n" + "=" * 75)
    print("  LATENTDRIVE SHADOW MODE BENCHMARK (EXPERT vs. AI PREDICTIONS)")
    print("=" * 75)
    print("  Driver     : MetaDrive PPO Expert Driver (Never crashes, navigates road)")
    print("  Passenger  : LatentDrive AI Model (Predicts 1.5s future from camera live)")
    print("  Controls   : Press [C] in 3D window to switch camera view (Chase/Cockpit)!")
    print("               Press [B] for Top-down, [P] to pause, [H] for help.")
    print("=" * 75 + "\n")

    for step_idx in range(max_steps):
        step_started = time.monotonic()
        curr_pos = np.asarray(vehicle.position, dtype=np.float64).copy()
        curr_hdg = float(vehicle.heading_theta)
        recorded_positions[step_idx] = (curr_pos, curr_hdg)

        # Manage pedestrian crossings
        if pedestrians_enabled:
            if active_crossing is None and step_idx >= next_crossing_step:
                active_crossing = spawn_pedestrian(
                    env, vehicle, pedestrian_class, rng, distance_ahead=15.0
                )
                if active_crossing is not None:
                    active_crossing["spawn_step"] = step_idx
                    print(f"\n🚶 [Pedestrian Crossing] Spawning at step {step_idx} ahead of vehicle!")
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

        # Update velocity conditioning every 0.5s (5 steps)
        if step_idx > 0 and step_idx % 5 == 0:
            disp = curr_pos - previous_sample_pos
            fwd = np.asarray([math.cos(curr_hdg), math.sin(curr_hdg)])
            cond_speed = float(np.dot(disp, fwd) / 0.5)
            hdg_diff = (curr_hdg - previous_sample_heading + math.pi) % (2 * math.pi) - math.pi
            cond_yaw_rate = float(hdg_diff / 0.5)
            previous_sample_pos = curr_pos.copy()
            previous_sample_heading = curr_hdg

        # LatentDrive AI predicts every 1.0s (10 steps)
        if step_idx % 10 == 0:
            frames = np.stack(list(frame_history), axis=0)
            t0 = time.perf_counter()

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

            inference_ms = (time.perf_counter() - t0) * 1000.0
            selected_mode = int(mode_logits[0].argmax().item())
            prob = float(F.softmax(mode_logits[0], dim=-1)[selected_mode].item())
            pred_waypoints = candidate_paths[0, selected_mode].detach().cpu().numpy()

            modes_distribution[selected_mode] = modes_distribution.get(selected_mode, 0) + 1
            # Save for ground truth evaluation when expert reaches future steps
            pending_evaluations.append({
                "anchor_step": step_idx,
                "anchor_pos": curr_pos,
                "anchor_hdg": curr_hdg,
                "pred_waypoints": pred_waypoints,
                "mode": selected_mode,
                "prob": prob,
                "latency_ms": inference_ms,
            })

        # Check completed evaluations (15 steps = 1.5 seconds later)
        remaining_evals = []
        for item in pending_evaluations:
            t1_step = item["anchor_step"] + 5   # +0.5s
            t2_step = item["anchor_step"] + 10  # +1.0s
            t3_step = item["anchor_step"] + 15  # +1.5s
            if t3_step in recorded_positions:
                # Compute true expert displacement in vehicle's local frame at anchor step
                anchor_pos = item["anchor_pos"]
                anchor_hdg = item["anchor_hdg"]
                cos_h, sin_h = math.cos(anchor_hdg), math.sin(anchor_hdg)
                # Global to local rotation matrix
                rot_inv = np.asarray([[cos_h, sin_h], [-sin_h, cos_h]])

                gt_wps = []
                for f_step in (t1_step, t2_step, t3_step):
                    f_pos, _ = recorded_positions[f_step]
                    local_pos = rot_inv @ (f_pos - anchor_pos)
                    gt_wps.append(local_pos)
                gt_wps = np.asarray(gt_wps)

                # Compute Average Displacement Error (ADE)
                displacements = np.linalg.norm(item["pred_waypoints"] - gt_wps, axis=-1)
                ade_m = float(np.mean(displacements))
                fde_m = float(displacements[-1])

                total_ade += ade_m
                total_predictions += 1

                # Visual alignment indicator
                status_badge = "EXCELLENT ✓" if ade_m < 0.35 else "GOOD MATCH" if ade_m < 0.65 else "DRIFTING"
                mode_names = ["Straight", "Gentle-L", "Sharp-L", "Gentle-R", "Sharp-R", "Brake"]
                mode_label = mode_names[item["mode"]] if item["mode"] < len(mode_names) else f"M{item['mode']}"

                print(
                    f"🎯 [Match @ {item['anchor_step']*0.1:4.1f}s] "
                    f"AI Mode: {mode_label:8s} ({item['prob']*100:4.1f}%) | "
                    f"ADE: {ade_m*100:5.1f}cm (FDE: {fde_m*100:5.1f}cm) | "
                    f"Expert Speed: {float(vehicle.speed):4.1f}m/s | "
                    f"{status_badge}"
                )
            else:
                remaining_evals.append(item)
        pending_evaluations = remaining_evals

        # Expert Driver takes step automatically!
        observation, reward, terminated, truncated, info = env.step([0.0, 0.0])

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
            print(f"\n[Shadow Mode] Scenario completed at step {step_idx}!")
            break

        elapsed = time.monotonic() - step_started
        if elapsed < step_dt:
            time.sleep(step_dt - elapsed)

    env.close()

    print("\n" + "=" * 75)
    print("  SHADOW MODE BENCHMARK FINAL SUMMARY")
    print("=" * 75)
    if total_predictions > 0:
        avg_ade = total_ade / total_predictions
        print(f"  Total Evaluated Trajectories : {total_predictions}")
        print(f"  Mean Alignment ADE           : {avg_ade:.3f} meters ({avg_ade*100:.1f} cm)")
        print(f"  Modes Predicted Frequency    : {modes_distribution}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LatentDrive Shadow Mode Expert Benchmark")
    parser.add_argument("--seed", type=int, default=1, help="Random scenario seed (0, 1, 2, 42)")
    parser.add_argument("--duration", type=float, default=30.0, help="Duration in seconds")
    parser.add_argument("--traffic", type=float, default=0.20, help="Traffic density")
    parser.add_argument("--no-pedestrians", action="store_true", help="Disable pedestrians")
    parser.add_argument("--headless", action="store_true", help="Run without native 3D window")
    args = parser.parse_args()

    run_shadow_mode(
        seed=args.seed,
        duration_seconds=args.duration,
        pedestrians_enabled=not args.no_pedestrians,
        traffic_density=args.traffic,
        use_onscreen=not args.headless,
    )
