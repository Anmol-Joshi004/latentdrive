import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src import metadrive_sim
from src.metadrive_sim import (
    MetaDriveSimulator,
    validate_scene_payload,
    waypoint_tracking_action,
)


class MetaDriveSimulationTests(unittest.TestCase):
    def test_validate_scene_payload(self):
        self.assertEqual(validate_scene_payload({"seed": 12, "duration_seconds": 60}), (12, 60.0))
        for payload in (
            {"seed": True, "duration_seconds": 60},
            {"seed": 1, "duration_seconds": float("nan")},
            {"seed": 1_000_001, "duration_seconds": 60},
            {"seed": 1, "duration_seconds": 9},
            {"seed": 1, "duration_seconds": 60, "pedestrians_enabled": "yes"},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate_scene_payload(payload)

    def test_waypoint_tracker_turns_toward_path_and_accelerates(self):
        straight = waypoint_tracking_action(
            [0, 0], 0.0, 0.0, [np.asarray([10.0, 0.0])], target_speed_mps=3.0
        )
        left_turn = waypoint_tracking_action(
            [0, 0], 0.0, 0.0, [np.asarray([10.0, 4.0])], target_speed_mps=3.0
        )
        right_turn = waypoint_tracking_action(
            [0, 0], 0.0, 0.0, [np.asarray([10.0, -4.0])], target_speed_mps=3.0
        )

        self.assertEqual(straight[0], 0.0)
        self.assertGreater(straight[1], 0.0)
        self.assertGreater(left_turn[0], 0.0)
        self.assertLess(right_turn[0], 0.0)

    def test_live_rollout_replans_from_camera_frames_until_scene_ends(self):
        class FakeLane:
            width = 3.5
            length = 60.0

            @staticmethod
            def local_coordinates(position):
                return float(position[0]), float(position[1])

            @staticmethod
            def position(longitudinal, lateral):
                return np.asarray([longitudinal, lateral, 0.0])

        class FakePedestrian:
            def __init__(self, position, heading_theta, random_seed):
                self.position = np.asarray(position)
                self.heading_theta = heading_theta
                self.random_seed = random_seed
                self.id = "fake-pedestrian"
                self.velocity = None

            def set_velocity(self, direction, value, in_local_frame):
                self.velocity = (direction, value, in_local_frame)

        class FakeEngine:
            def __init__(self):
                self.spawned = []
                self.cleared = []

            def spawn_object(self, object_class, **kwargs):
                pedestrian = object_class(**kwargs)
                self.spawned.append(pedestrian)
                return pedestrian

            def clear_objects(self, object_ids):
                self.cleared.extend(object_ids)

        class FakeVehicle:
            def __init__(self):
                self.position = np.asarray([0.0, 0.0])
                self.heading_theta = 0.0
                self.speed = 0.0
                self.lane = FakeLane()

        class FakeEnvironment:
            def __init__(self, config):
                self.config = config
                self.agent = FakeVehicle()
                self.engine = FakeEngine()
                self.steps = 0
                self.actions = []
                self.closed = False

            @staticmethod
            def _observation(value):
                image = np.full((16, 16, 3, 1), value / 255.0, dtype=np.float32)
                return {"image": image}

            def reset(self, seed):
                self.seed = seed
                return self._observation(0), {}

            def step(self, action):
                self.steps += 1
                self.actions.append(action)
                self.agent.position[0] += 0.1
                self.agent.speed = 1.0
                return self._observation(self.steps), 0.0, self.steps == 11, False, {
                    "arrive_dest": self.steps == 11
                }

            def render(self, **kwargs):
                return np.zeros((32, 48, 3), dtype=np.uint8)

            def close(self):
                self.closed = True

        environments = []
        prediction_frames = []
        prediction_actions = []
        original_panda_signal = object()
        panda_task_module = SimpleNamespace(signal=original_panda_signal)

        def make_environment(config):
            env = FakeEnvironment(config)
            environments.append(env)
            return env

        def fake_predict(frames, speed_mps, yaw_rate_rad_s):
            prediction_frames.append([frame.copy() for frame in frames])
            prediction_actions.append((speed_mps, yaw_rate_rad_s))
            return {
                "predicted_path": [[1.0, 0.0], [2.0, 0.1], [3.0, 0.2]],
                "selected_mode": 1,
                "num_modes": 6,
                "selected_mode_probability": 0.4,
                "inference_latency_ms": 12.5,
            }

        def fake_import(module_name):
            if module_name == "metadrive":
                return SimpleNamespace(MetaDriveEnv=make_environment)
            if module_name == "metadrive.component.sensors.rgb_camera":
                return SimpleNamespace(RGBCamera=object)
            if module_name == "metadrive.component.traffic_participants.pedestrian":
                return SimpleNamespace(Pedestrian=FakePedestrian)
            if module_name == "direct.task.Task":
                return panda_task_module
            raise AssertionError(f"Unexpected import: {module_name}")

        simulator = MetaDriveSimulator(fake_predict)
        with patch.object(metadrive_sim.importlib, "import_module", side_effect=fake_import), patch.object(
            metadrive_sim.time, "sleep"
        ):
            initial_status = simulator.start({"seed": 7, "duration_seconds": 10})
            self.assertTrue(initial_status["active"])
            deadline = time.monotonic() + 3
            while simulator._worker.is_alive() and time.monotonic() < deadline:
                simulator._worker.join(timeout=0.01)

        status = simulator.status()
        self.assertEqual(status["state"], "complete")
        self.assertEqual(status["finished_reason"], "destination_reached")
        self.assertEqual(status["prediction_count"], 2)
        self.assertEqual(status["selected_mode"], 1)
        self.assertEqual(status["num_modes"], 6)
        self.assertEqual(status["inference_latency_ms"], 12.5)
        self.assertEqual(len(prediction_frames), 2)
        np.testing.assert_allclose(prediction_actions, [(0.0, 0.0), (1.0, 0.0)])
        self.assertTrue(all(len(frames) == 8 for frames in prediction_frames))
        self.assertTrue(np.all(prediction_frames[0][-1] == 0))
        self.assertTrue(np.all(prediction_frames[1][-1] == 10))
        self.assertTrue(environments[0].config["image_observation"])
        self.assertTrue(environments[0].config["use_render"])
        self.assertEqual(environments[0].config["map"], 7)
        self.assertEqual(environments[0].config["traffic_density"], 0.08)
        self.assertEqual(environments[0].config["accident_prob"], 0.25)
        self.assertEqual(len(environments[0].engine.spawned), 1)
        self.assertEqual(environments[0].engine.spawned[0].velocity[1:], (1.0, False))
        self.assertTrue(environments[0].closed)
        self.assertTrue(environments[0].actions)
        self.assertTrue(simulator.latest_frame().startswith(b"\xff\xd8"))
        self.assertTrue(simulator.latest_camera_frame().startswith(b"\xff\xd8"))
        self.assertIs(panda_task_module.signal, original_panda_signal)


if __name__ == "__main__":
    unittest.main()
