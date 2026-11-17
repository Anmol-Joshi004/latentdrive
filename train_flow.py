"""
train_flow.py — WA-JEPA-style Flow Matching over the Future Ego Path
====================================================================
Trains `TrajectoryFlowHead` on the V2 token cache (scripts/extract_tokens_255.py):

  condition : tokens_past [N, 144, 768]   (frozen V-JEPA 2.1 ViT-B tokens of the past clip)
  target    : waypoints   [N, 3, 2]       (ego frame, meters, at 0.5 s / 1.0 s / 1.5 s)

ego_speed / ego_yaw_rate are NOT used as conditions: the extractor derives both from the
anchor -> anchor+1 (0.5 s future) pose, so they would leak the first target waypoint.

Validation draws K candidate paths per sample with a few Euler steps and reports
medoid (top-1) ADE/FDE, best-of-K minADE/minFDE, and endpoint diversity.
The checkpoint with the best inner-val medoid ADE is kept.

Outputs:
  results/checkpoints_flow/best_flow.pt
  results/checkpoints_flow/last_flow.pt
  results/training_log_flow_path.csv
  results/runs_flow/
"""

import os
import sys
import csv
import math
import time
import argparse
import subprocess
import warnings

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")

from src.config import FlowPathConfig
from src.flow import TrajectoryFlowHead, candidate_metrics, flow_checkpoint_payload
from src.common import set_seed, get_device
from src.splits import resolve_cache_splits
from src.metrics import compute_ade, compute_fde, constant_velocity_trajectory, mean_trajectory_baseline


METRIC_KEYS = ("ade_medoid", "fde_medoid", "min_ade", "min_fde", "ade_sample", "fde_sample", "endpoint_diversity")


def get_git_revision_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
    except Exception:
        return "UNKNOWN_GIT_HASH"


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


@torch.no_grad()
def sample_candidates(
    model: TrajectoryFlowHead,
    tokens: torch.Tensor,
    num_candidates: int,
    num_steps: int,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Returns [N, S, K, 2] candidate paths (meters) on CPU."""
    model.eval()
    gen = make_generator(device, seed)
    out = []
    for i in range(0, len(tokens), batch_size):
        tp = tokens[i:i + batch_size].to(device).float()
        out.append(model.sample(tp, num_candidates, num_steps, generator=gen).cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def evaluate(
    model: TrajectoryFlowHead,
    tokens: torch.Tensor,
    waypoints: torch.Tensor,
    num_candidates: int,
    num_steps: int,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    gen = make_generator(device, seed)
    loss_sum = 0.0
    for i in range(0, len(tokens), batch_size):
        tp = tokens[i:i + batch_size].to(device).float()
        wp = waypoints[i:i + batch_size].to(device)
        loss, _ = model.flow_matching_loss(tp, wp, generator=gen)
        loss_sum += loss.item() * len(tp)

    paths = sample_candidates(model, tokens, num_candidates, num_steps, seed + 1, batch_size, device)
    per_sample = candidate_metrics(paths, waypoints.float())
    res = {k: v.mean().item() for k, v in per_sample.items()}
    res["loss"] = loss_sum / max(len(tokens), 1)
    return res


def cosine_warmup_scheduler(optimizer, warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.05):
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        progress = float(ep - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_flow(args):
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()

    cache = torch.load(args.token_cache_path, map_location="cpu")
    tokens_past = cache["tokens_past"]
    waypoints = cache["waypoints"].float()
    ego_speed = cache["ego_speed"]
    ego_yaw_rate = cache["ego_yaw_rate"]
    scene_names = cache["scene_names"]
    dt = cache.get("dt", 0.5)
    horizon_s = cache.get("horizon_s", 1.5)
    version = args.version or cache.get("version", "v1.0-mini")

    split_info = resolve_cache_splits(args.token_cache_path, version, data_root=args.data_root)
    train_scenes, val_scenes = set(split_info["train"]), set(split_info["inner_val"])
    train_mask = torch.tensor([s in train_scenes for s in scene_names], dtype=torch.bool)
    val_mask = torch.tensor([s in val_scenes for s in scene_names], dtype=torch.bool)
    assert train_mask.sum() > 0 and val_mask.sum() > 0, "Empty train or inner-val split"

    cfg = FlowPathConfig(
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        dropout=args.dropout,
        num_waypoints=waypoints.shape[1],
        waypoint_dim=waypoints.shape[2],
        horizon_seconds=horizon_s,
        t_sampling=args.t_sampling,
        num_sampling_steps=args.num_steps,
        num_candidates=args.num_candidates,
    )
    model = TrajectoryFlowHead(cfg)
    model.normalizer.fit(waypoints[train_mask])
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tr_tokens, tr_wps = tokens_past[train_mask], waypoints[train_mask]
    va_tokens, va_wps = tokens_past[val_mask], waypoints[val_mask]

    print(f"\n{'='*78}")
    print("  LatentDrive — WA-JEPA Flow Matching over the Future Ego Path")
    print(f"{'='*78}")
    print(f"  Device          : {device}")
    print(f"  Cache           : {args.token_cache_path} ({version}, {len(tokens_past)} pairs, horizon {horizon_s}s)")
    print(f"  Splits          : train {len(train_scenes)} scenes / {len(tr_tokens)} pairs | "
          f"inner-val {len(val_scenes)} scenes / {len(va_tokens)} pairs")
    print(f"  Flow head       : MMDiT depth={cfg.depth}, d={cfg.hidden_dim}, heads={cfg.num_heads} "
          f"({n_params:,} params)")
    print(f"  Flow time       : {cfg.t_sampling} | sampling: {cfg.num_sampling_steps} Euler steps x "
          f"{cfg.num_candidates} candidates")
    print(f"  Waypoint mean   : {model.normalizer.mean.cpu().tolist()}")
    print(f"  Waypoint std    : {model.normalizer.std.cpu().tolist()}")

    # Reference baselines on inner-val (CV uses future-derived speed/yaw, so it is an oracle-ish reference)
    mean_wps = mean_trajectory_baseline(tr_wps, len(va_wps))
    cv_wps = constant_velocity_trajectory(ego_speed[val_mask], ego_yaw_rate[val_mask], dt=dt, num_steps=cfg.num_waypoints)
    print("\n[Inner-Val Baselines]")
    print(f"  Static car               : ADE {compute_ade(torch.zeros_like(va_wps), va_wps):.3f} m | "
          f"FDE {compute_fde(torch.zeros_like(va_wps), va_wps):.3f} m")
    print(f"  Mean trajectory          : ADE {compute_ade(mean_wps, va_wps):.3f} m | FDE {compute_fde(mean_wps, va_wps):.3f} m")
    print(f"  Const. velocity (leaky)  : ADE {compute_ade(cv_wps, va_wps):.3f} m | FDE {compute_fde(cv_wps, va_wps):.3f} m")

    train_ds = TensorDataset(tr_tokens, tr_wps)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=len(train_ds) > args.batch_size,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = cosine_warmup_scheduler(optimizer, args.warmup_epochs, args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.tb_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)), exist_ok=True)
    tb = SummaryWriter(log_dir=args.tb_dir)
    fieldnames = ["epoch", "train_loss", "val_loss"] + [f"val_{k}" for k in METRIC_KEYS] + ["lr", "time_s"]
    with open(args.log_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    run_info = {
        "git_hash": get_git_revision_hash(),
        "token_cache_path": os.path.abspath(args.token_cache_path),
        "cache_version": version,
        "seed": args.seed,
        "train_scenes": sorted(train_scenes),
        "inner_val_scenes": sorted(val_scenes),
        "conditioning": "tokens_past",
    }

    K = cfg.num_candidates
    print(f"\n[Training — {args.epochs} epochs]\n")
    print(f"{'Epoch':>5} | {'TrLoss':>7} | {'ValLoss':>7} | {'ADE(med)':>8} | {'FDE(med)':>8} | "
          f"{f'minADE@{K}':>9} | {f'minFDE@{K}':>9} | {'Div(m)':>6} | {'LR':>8}")
    print("-" * 92)

    best_ade = float("inf")
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, n_seen = 0.0, 0
        for b_tok, b_wps in train_loader:
            b_tok = b_tok.to(device).float()
            b_wps = b_wps.to(device)
            loss, _ = model.flow_matching_loss(b_tok, b_wps)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += loss.item() * len(b_tok)
            n_seen += len(b_tok)
        scheduler.step()
        train_loss = loss_sum / max(n_seen, 1)

        val = evaluate(model, va_tokens, va_wps, K, cfg.num_sampling_steps, args.seed, args.eval_batch_size, device)
        lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        print(f"{epoch:>5} | {train_loss:>7.4f} | {val['loss']:>7.4f} | {val['ade_medoid']:>8.3f} | "
              f"{val['fde_medoid']:>8.3f} | {val['min_ade']:>9.3f} | {val['min_fde']:>9.3f} | "
              f"{val['endpoint_diversity']:>6.2f} | {lr:.1e}", flush=True)

        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"], "lr": lr, "time_s": elapsed}
        row.update({f"val_{k}": val[k] for k in METRIC_KEYS})
        with open(args.log_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
        tb.add_scalar("loss/train", train_loss, epoch)
        tb.add_scalar("loss/val", val["loss"], epoch)
        for k in METRIC_KEYS:
            tb.add_scalar(f"val/{k}", val[k], epoch)

        metrics = {"val_loss": val["loss"], **{f"val_{k}": val[k] for k in METRIC_KEYS}}
        payload = flow_checkpoint_payload(model, epoch, metrics, run_info)
        torch.save(payload, os.path.join(args.save_dir, "last_flow.pt"))
        if val["ade_medoid"] < best_ade:
            best_ade = val["ade_medoid"]
            torch.save(payload, os.path.join(args.save_dir, "best_flow.pt"))

    tb.close()
    print(f"\n{'='*78}")
    print(f"  Training complete in {time.time() - t_start:.1f}s")
    print(f"  Best inner-val medoid ADE : {best_ade:.3f} m")
    print(f"  Checkpoint                : {os.path.join(args.save_dir, 'best_flow.pt')}")
    print(f"{'='*78}\n")
    return best_ade


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the WA-JEPA-style flow matching path head on the V2 token cache")
    p.add_argument("--token_cache_path", type=str, default=os.path.join(_PROJECT_ROOT, "data", "tokens_144_cache_mini.pt"))
    p.add_argument("--data_root", type=str, default=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"))
    p.add_argument("--version", type=str, default=None, help="nuScenes version (default: read from cache)")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.04)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--t_sampling", type=str, default="logit_normal", choices=["logit_normal", "uniform"])
    p.add_argument("--num_steps", type=int, default=4, help="Euler sampling steps at inference")
    p.add_argument("--num_candidates", type=int, default=6, help="Candidate paths drawn per sample")
    p.add_argument("--save_dir", type=str, default=os.path.join(_PROJECT_ROOT, "results", "checkpoints_flow"))
    p.add_argument("--tb_dir", type=str, default=os.path.join(_PROJECT_ROOT, "results", "runs_flow"))
    p.add_argument("--log_csv", type=str, default=os.path.join(_PROJECT_ROOT, "results", "training_log_flow_path.csv"))
    return p


if __name__ == "__main__":
    train_flow(build_parser().parse_args())
