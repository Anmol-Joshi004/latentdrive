"""
evaluation.py — Shared setup for every evaluation script
========================================================
Loads trained predictor(s) from their checkpoints, the latent cache they were
trained on, and the log-disjoint splits, so all scripts evaluate the same
model on the same pairs.

Test-set discipline: only eval_test.py evaluates the held-out test scenes by
default. Development scripts default to the inner-validation split and need
an explicit `--split test`.
"""

import argparse
import os
from dataclasses import dataclass, field

import torch

from src.cache import SplitData, load_cache, prepare_split
from src.common import default_cache_path, default_checkpoint
from src.config import DataConfig, PredictorConfig
from src.model import load_predictor, to_vector
from src.splits import get_splits, split_masks


def add_eval_args(parser: argparse.ArgumentParser, default_split: str = "inner_val", multi_ckpt: bool = False):
    if multi_ckpt:
        parser.add_argument("--ckpt_path", type=str, nargs="+", default=None,
                            help="One or more checkpoints (e.g. one per seed); defaults to the seed-7 run")
    else:
        parser.add_argument("--ckpt_path", type=str, default=None, help="Defaults to the seed-7 run")
    parser.add_argument("--cache_path", type=str, default=None,
                        help="Latent cache; defaults to the cache recorded in the checkpoint")
    parser.add_argument("--data_root", type=str, default=None,
                        help="nuScenes root, if it differs from the one recorded in the cache")
    parser.add_argument("--split", choices=["inner_val", "test"], default=default_split,
                        help="Evaluation split" + ("" if default_split == "test" else
                                                    " (the test split is reserved for eval_test.py)"))
    parser.add_argument("--all_pairs", action="store_true",
                        help="Use every (overlapping) pair instead of non-overlapping pairs")
    return parser


@dataclass
class LoadedModel:
    model: torch.nn.Module
    cfg: PredictorConfig
    ckpt: dict
    path: str


@dataclass
class EvalContext:
    models: list[LoadedModel]
    cache: dict
    cache_path: str
    data_root: str
    nusc: object
    split_info: dict
    masks: dict
    train: SplitData
    mu_train: torch.Tensor = field(repr=False)

    @property
    def model(self) -> torch.nn.Module:
        return self.models[0].model

    @property
    def cfg(self) -> PredictorConfig:
        return self.models[0].cfg

    @property
    def dt(self) -> float:
        return self.cache["dt"]

    @property
    def lookahead_s(self) -> float:
        return self.cache["dt"] * self.cache["clip_len"]

    def split(self, name: str, non_overlapping: bool = True) -> SplitData:
        return prepare_split(self.cache, self.masks[name], self.cfg, non_overlapping=non_overlapping)


def load_eval_context(
    ckpt_paths: str | list[str] | None = None,
    cache_path: str | None = None,
    data_root: str | None = None,
    device: torch.device | str = "cpu",
) -> EvalContext:
    from nuscenes.nuscenes import NuScenes

    if ckpt_paths is None:
        ckpt_paths = [default_checkpoint()]
    elif isinstance(ckpt_paths, str):
        ckpt_paths = [ckpt_paths]

    models = []
    for path in ckpt_paths:
        model, cfg, ckpt = load_predictor(path, device)
        models.append(LoadedModel(model, cfg, ckpt, path))
    base = models[0]
    for m in models[1:]:
        if m.cfg != base.cfg:
            raise ValueError(f"{m.path} has a different predictor config than {base.path}; "
                             "multi-checkpoint evaluation expects seeds of one experiment.")

    recorded = {m.ckpt.get("cache_path") for m in models}
    if cache_path is None:
        if len(recorded) > 1:
            raise ValueError(f"Checkpoints were trained on different caches: {sorted(map(str, recorded))}")
        cache_path = recorded.pop() or default_cache_path(DataConfig(), base.cfg.pooling, base.cfg.grid)
    expected = DataConfig.from_dict(base.ckpt["data_config"]) if "data_config" in base.ckpt else None
    cache = load_cache(cache_path, expected=expected, pooling=base.cfg.pooling, grid=base.cfg.grid)

    root = data_root or cache["data_root"]
    nusc = NuScenes(version=cache["version"], dataroot=root, verbose=False)
    split_info = get_splits(nusc, cache["version"], root)
    masks = split_masks(cache["scene_names"], split_info)
    train = prepare_split(cache, masks["train"], base.cfg)
    mu_train = to_vector(train.z_future).mean(dim=0, keepdim=True)

    return EvalContext(models, cache, cache_path, root, nusc, split_info, masks, train, mu_train)


def warn_if_test(split: str, script: str):
    if split == "test":
        print(f"  [!] {script} is evaluating the held-out TEST split. Every look at the test set "
              "weakens it as an unbiased estimate; prefer eval_test.py for reported numbers.")


@torch.no_grad()
def predict(model: torch.nn.Module, split: SplitData, device, batch_size: int = 256) -> torch.Tensor:
    """Predictor output for every row of `split`, on CPU."""
    model.eval()
    outs = []
    for i in range(0, len(split), batch_size):
        x = split.x[i:i + batch_size].to(device)
        ego = split.ego_past[i:i + batch_size].to(device)
        outs.append(model(x, ego).cpu())
    if not outs:
        return split.z_past[:0].clone()
    return torch.cat(outs, dim=0)


def split_summary(ctx: EvalContext, name: str, split: SplitData) -> str:
    scenes = sorted(set(split.scenes))
    return f"{name}: {len(split)} pairs across {len(scenes)} scenes {scenes}"


def ensure_results_dir() -> str:
    from src.config import PROJECT_ROOT

    path = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(path, exist_ok=True)
    return path
