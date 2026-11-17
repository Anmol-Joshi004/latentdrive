"""
test_flow.py — Unit tests for the WA-JEPA-style flow matching path head
=======================================================================
Runs without data or checkpoints:
    .venv/bin/python test_flow.py
"""

import os
import sys
import tempfile
import warnings

import torch

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)
warnings.filterwarnings("ignore", category=FutureWarning, module="timm")

from src.config import FlowPathConfig
from src.flow import (
    TrajectoryFlowHead,
    WaypointNormalizer,
    candidate_metrics,
    flow_checkpoint_payload,
    load_flow_head,
    select_medoid,
)

SMALL = dict(in_dim=32, hidden_dim=64, depth=2, num_heads=4, grid_size=2, grid_depth=1)
N_TOK, D_IN = 4, 32


def test_normalizer_roundtrip():
    wps = torch.randn(100, 3, 2) * torch.tensor([4.0, 0.5]) + torch.tensor([6.0, 0.1])
    norm = WaypointNormalizer().fit(wps)
    y = norm.normalize(wps)
    assert torch.allclose(y.mean(0), torch.zeros(3, 2), atol=1e-5)
    assert torch.allclose(norm.denormalize(y), wps, atol=1e-5)


def test_zero_init_predicts_mean_path():
    model = TrajectoryFlowHead(FlowPathConfig(**SMALL))
    tokens = torch.randn(4, N_TOK, D_IN)
    y_hat = model(torch.randn(4, 3, 2), torch.rand(4), tokens)
    assert y_hat.shape == (4, 3, 2)
    assert torch.count_nonzero(y_hat) == 0, "adaLN-zero head should start at the normalized mean path"


def test_loss_backward_reaches_scene_stream():
    model = TrajectoryFlowHead(FlowPathConfig(**SMALL))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens, wps = torch.randn(8, N_TOK, D_IN), torch.randn(8, 3, 2)
    # adaLN-zero: gates and the output layer must leave zero before gradient reaches the scene stream
    for _ in range(4):
        loss, stats = model.flow_matching_loss(tokens, wps)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss) and {"loss_wp0", "loss_wp1", "loss_wp2"} <= stats.keys()
    assert model.scene_proj.weight.grad.abs().sum() > 0


class _OracleHead(TrajectoryFlowHead):
    """Always predicts a fixed clean path; the sampler must land exactly on it."""

    def __init__(self, target: torch.Tensor):
        super().__init__(FlowPathConfig(**SMALL))
        self.target = target

    def denoise(self, y_t, t, scene, pooled):
        return self.target.expand_as(y_t)


def test_sampler_integrates_to_predicted_endpoint():
    target = torch.tensor([[0.3, -1.0], [1.2, 0.4], [2.0, 0.8]])
    model = _OracleHead(target).eval()
    for steps in (1, 4, 10):
        paths = model.sample(torch.randn(2, N_TOK, D_IN), num_samples=5, num_steps=steps)
        assert paths.shape == (2, 5, 3, 2)
        assert torch.allclose(paths, target.expand_as(paths), atol=1e-5)


def test_candidate_metrics_and_medoid():
    gt = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    paths = torch.stack([gt[0], gt[0] + 0.1, gt[0] + 5.0], dim=0).unsqueeze(0)  # [1, 3, 3, 2]
    m = candidate_metrics(paths, gt)
    assert m["min_ade"].item() == 0.0
    assert torch.allclose(select_medoid(paths), gt[0] + 0.1)
    assert m["endpoint_diversity"].item() > 0


def test_checkpoint_roundtrip():
    model = TrajectoryFlowHead(FlowPathConfig(**SMALL))
    model.normalizer.fit(torch.randn(50, 3, 2) * 3 + 5)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "flow.pt")
        torch.save(flow_checkpoint_payload(model, epoch=3, metrics={"val_ade_medoid": 1.0}), path)
        loaded, ckpt = load_flow_head(path)
    assert ckpt["epoch"] == 3
    assert torch.equal(loaded.normalizer.mean, model.normalizer.mean)
    tokens, y_t, t = torch.randn(2, N_TOK, D_IN), torch.randn(2, 3, 2), torch.rand(2)
    model.eval()
    assert torch.allclose(loaded(y_t, t, tokens), model(y_t, t, tokens))


def test_bimodal_scene_yields_both_modes():
    """One scene type always goes straight; the other turns left or right with p=0.5.
    Flow matching must reproduce both turns instead of regressing to their average."""
    torch.manual_seed(0)
    straight = torch.tensor([[5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])
    left = torch.tensor([[5.0, 1.0], [9.5, 3.0], [13.5, 6.0]])
    right = left * torch.tensor([1.0, -1.0])
    scene_tokens = torch.randn(2, N_TOK, D_IN)

    n = 512
    scene_id = torch.randint(0, 2, (n,))
    turn_left = torch.rand(n) < 0.5
    wps = torch.where(scene_id.view(-1, 1, 1) == 0, straight,
                      torch.where(turn_left.view(-1, 1, 1), left, right))
    wps = wps + 0.05 * torch.randn_like(wps)

    model = TrajectoryFlowHead(FlowPathConfig(**SMALL))
    model.normalizer.fit(wps)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(600):
        idx = torch.randint(0, n, (64,))
        loss, _ = model.flow_matching_loss(scene_tokens[scene_id[idx]], wps[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    gen = torch.Generator().manual_seed(1)
    paths = model.sample(scene_tokens, num_samples=64, num_steps=4, generator=gen)  # [2, 64, 3, 2]

    end_lat_turn = paths[1, :, -1, 1]
    frac_left = (end_lat_turn > 0).float().mean().item()
    assert 0.2 < frac_left < 0.8, f"turn scene collapsed to one mode (left fraction {frac_left:.2f})"
    to_mode = torch.minimum(torch.norm(paths[1] - left, dim=-1).mean(-1), torch.norm(paths[1] - right, dim=-1).mean(-1))
    assert to_mode.median().item() < 1.0, f"turn samples are not near either mode ({to_mode.median():.2f} m)"
    assert torch.norm(select_medoid(paths[:1])[0] - straight, dim=-1).mean().item() < 0.75


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} flow tests passed.")
