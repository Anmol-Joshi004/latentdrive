import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import app


class LiveMetaDrivePredictionTests(unittest.TestCase):
    def test_camera_clip_is_encoded_then_decoded_into_top_mode(self):
        class FakeEncoder:
            def forward_tokens(self, clip, pool_spatial):
                self.clip = clip
                self.pool_spatial = pool_spatial
                return torch.zeros((1, 144, 768), device=clip.device), torch.zeros((1, 768))

        class FakeModel:
            def forward_from_tokens(self, tokens, actions, return_all_modes, cv_prior):
                self.tokens = tokens
                self.actions = actions
                self.return_all_modes = return_all_modes
                self.cv_prior = cv_prior
                paths = torch.zeros((1, 3, 3, 2), device=tokens.device)
                paths[0, 2] = torch.tensor([[2.0, 0.1], [4.0, 0.2], [6.0, 0.3]])
                logits = torch.tensor([[0.0, 0.0, 2.0]], device=tokens.device)
                return tokens, paths, torch.zeros((1, 2)), logits

        encoder = FakeEncoder()
        model = FakeModel()
        config = SimpleNamespace(use_action_cond=True, standardize_actions=True)
        frames = [np.full((384, 384, 3), 127, dtype=np.uint8) for _ in range(8)]
        with (
            patch.object(app, "LIVE_ENCODER", encoder),
            patch.object(app, "MODEL", model),
            patch.object(app, "PREDICTOR_CONFIG", config),
            patch.object(
                app,
                "ACTION_STATS",
                {"spd_mean": 1.0, "spd_std": 2.0, "yaw_mean": 0.0, "yaw_std": 0.1},
            ),
            patch.object(app, "DEVICE", torch.device("cpu")),
        ):
            result = app._predict_metadrive_trajectory(frames, speed_mps=3.0, yaw_rate_rad_s=0.2)

        self.assertEqual(tuple(encoder.clip.shape), (1, 8, 3, 384, 384))
        self.assertTrue(encoder.pool_spatial)
        expected_red = (127 / 255.0 - 0.485) / 0.229
        self.assertAlmostEqual(float(encoder.clip[0, 0, 0, 0, 0]), expected_red, places=5)
        self.assertEqual(tuple(model.tokens.shape), (1, 144, 768))
        self.assertTrue(model.return_all_modes)
        torch.testing.assert_close(model.actions, torch.tensor([[1.0, 2.0]]))
        self.assertEqual(result["selected_mode"], 2)
        self.assertEqual(result["num_modes"], 3)
        np.testing.assert_allclose(
            result["predicted_path"],
            [[2.0, 0.1], [4.0, 0.2], [6.0, 0.3]],
        )
        self.assertAlmostEqual(result["selected_mode_probability"], 0.787, places=3)
        self.assertEqual(tuple(model.cv_prior.shape), (1, 3, 2))


if __name__ == "__main__":
    unittest.main()
