"""
profile_hardware.py — Hardware Performance & Latency Profiler for LatentDrive
=============================================================================
Measures memory consumption, parameter distribution, forward pass latency,
and throughput across CPU, Apple Silicon MPS, and NVIDIA CUDA devices.

Benchmarks:
  1. Frozen V-JEPA 2.1 ViT-Base Backbone (Perception Encoder)
  2. Trainable Transformer Latent Predictor (Single-token & Multi-token Sequence)
  3. Combined End-to-End Inference Pipeline

Usage:
  python profile_hardware.py
  python profile_hardware.py --device cpu
  python profile_hardware.py --batch_size 4
"""

import os
import sys
import time
import argparse
import platform
import torch
import torch.nn as nn

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.model import VJEPAEncoder, LatentPredictor, load_predictor
from src.common import set_seed, get_device, count_parameters
from src.config import PredictorConfig


def format_bytes(bytes_val: float) -> str:
    """Format bytes into MB or GB."""
    if bytes_val >= 1024 ** 3:
        return f"{bytes_val / (1024 ** 3):.2f} GB"
    return f"{bytes_val / (1024 ** 2):.2f} MB"


def sync_device(device: torch.device):
    """Synchronize device queue for precise hardware timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def get_peak_memory(device: torch.device) -> str:
    """Return device peak memory allocated."""
    if device.type == "cuda":
        return format_bytes(torch.cuda.max_memory_allocated(device))
    elif device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return format_bytes(torch.mps.current_allocated_memory())
    else:
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # On macOS ru_maxrss is in bytes, on Linux in KB
            if platform.system() == "Darwin":
                return format_bytes(usage)
            return format_bytes(usage * 1024)
        except Exception:
            return "N/A"


def benchmark_module(
    module: nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    iterations: int = 50,
    forward=None,
) -> dict:
    """
    Measures mean latency and standard deviation over repeated runs.
    """
    module.eval()
    forward = forward or module
    with torch.no_grad():
        # Warmup passes to stabilize kernels and cache
        for _ in range(warmup):
            _ = forward(sample_input)
        sync_device(device)

        times = []
        for _ in range(iterations):
            sync_device(device)
            t0 = time.perf_counter()
            _ = forward(sample_input)
            sync_device(device)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)  # Convert to ms

    mean_ms = sum(times) / len(times)
    var_ms = sum((t - mean_ms) ** 2 for t in times) / len(times)
    std_ms = var_ms ** 0.5
    throughput = 1000.0 / mean_ms * sample_input.shape[0]

    return {
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "min_ms": min(times),
        "max_ms": max(times),
        "throughput_fps": throughput,
    }


def predictor_inputs(cfg: PredictorConfig, batch_size: int, context_len: int, device) -> torch.Tensor:
    if cfg.pooling == "grid":
        shape = (batch_size, context_len, cfg.tokens_per_clip, cfg.embed_dim)
    else:
        shape = (batch_size, context_len, cfg.embed_dim)
    return torch.randn(*shape, device=device)


def run_profiler(target_device: str | None = None, batch_size: int = 1, ckpt_path: str | None = None):
    set_seed(7)

    if target_device:
        device = torch.device(target_device)
    else:
        device = get_device()

    print(f"\n{'='*75}")
    print("  LatentDrive — Dedicated Hardware Performance Profiler")
    print(f"{'='*75}")
    print(f"  Platform         : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  PyTorch Version  : {torch.__version__}")
    print(f"  Benchmark Device : {device.type.upper()}")
    if device.type == "cuda":
        print(f"  GPU Name         : {torch.cuda.get_device_name(0)}")
        print(f"  Device VRAM      : {format_bytes(torch.cuda.get_device_properties(0).total_memory)}")
    print(f"  Batch Size       : {batch_size}")
    print(f"  Baseline Memory  : {get_peak_memory(device)}")

    # 1. Profile LatentPredictor
    if ckpt_path:
        predictor, cfg, _ = load_predictor(ckpt_path, device)
    else:
        cfg = PredictorConfig()
        predictor = LatentPredictor.from_config(cfg).to(device)
    if cfg.use_ego_motion:
        ego = torch.zeros(batch_size, 2, device=device)
        model_fn = lambda z: predictor(z, ego)  # noqa: E731
    else:
        model_fn = predictor
    print(f"\n[1/3] Profiling LatentPredictor ({cfg.num_layers}-layer Transformer, {cfg.num_heads} heads, "
          f"{cfg.pooling} pooling)...")
    p_params = count_parameters(predictor)
    print(f"  Trainable Params : {p_params['trainable']:,} ({p_params['trainable']/1e6:.2f}M)")
    print(f"  Frozen Params    : {p_params['frozen']:,}")

    z_single = predictor_inputs(cfg, batch_size, 1, device)
    bench_p_single = benchmark_module(predictor, z_single, device, forward=model_fn)
    print(f"  Single-Step Latency  : {bench_p_single['mean_ms']:.2f} ± {bench_p_single['std_ms']:.2f} ms "
          f"({bench_p_single['throughput_fps']:.1f} rollouts/sec)")

    # Temporal sequence input with 4 context clips
    z_seq = predictor_inputs(cfg, batch_size, min(4, cfg.max_seq_len), device)
    bench_p_seq = benchmark_module(predictor, z_seq, device, forward=model_fn)
    print(f"  4-Step Seq Latency   : {bench_p_seq['mean_ms']:.2f} ± {bench_p_seq['std_ms']:.2f} ms "
          f"({bench_p_seq['throughput_fps']:.1f} rollouts/sec)")

    # 2. Profile V-JEPA 2 ViT-Base Encoder
    print(f"\n[2/3] Profiling VJEPAEncoder (Frozen ViT-Base 384x384)...")
    try:
        encoder = VJEPAEncoder().to(device)
        e_params = count_parameters(encoder)
        print(f"  Trainable Params : {e_params['trainable']:,}")
        print(f"  Frozen Params    : {e_params['frozen']:,} ({e_params['frozen']/1e6:.2f}M)")

        clip_input = torch.randn(batch_size, 8, 3, 384, 384, device=device)
        bench_enc = benchmark_module(encoder, clip_input, device, warmup=5, iterations=20)
        print(f"  Encoder Latency      : {bench_enc['mean_ms']:.2f} ± {bench_enc['std_ms']:.2f} ms "
              f"({bench_enc['throughput_fps']:.1f} clips/sec | {bench_enc['throughput_fps']*8:.1f} video FPS)")
        encoder_ok = True
    except Exception as e:
        print(f"  [-] Encoder profiling skipped or failed: {e}")
        encoder_ok = False
        bench_enc = None

    # 3. Overall Summary Table
    print(f"\n[3/3] Performance & Footprint Summary Table:")
    print("-" * 75)
    print(f"{'Component':<26} | {'Params':<12} | {'Latency':<14} | {'Throughput':<15}")
    print("-" * 75)
    p_train_m = f"{p_params['trainable']/1e6:.1f}M Train"
    lat_single = f"{bench_p_single['mean_ms']:.2f} ms"
    fps_single = f"{bench_p_single['throughput_fps']:.1f} steps/s"
    print(f"{'LatentPredictor (Single)':<26} | {p_train_m:<12} | {lat_single:<14} | {fps_single:<15}")

    lat_seq = f"{bench_p_seq['mean_ms']:.2f} ms"
    fps_seq = f"{bench_p_seq['throughput_fps']:.1f} steps/s"
    print(f"{'LatentPredictor (4-Token)':<26} | {p_train_m:<12} | {lat_seq:<14} | {fps_seq:<15}")

    if encoder_ok and bench_enc:
        e_frozen_m = f"{e_params['frozen']/1e6:.1f}M Frozen"
        lat_enc = f"{bench_enc['mean_ms']:.2f} ms"
        fps_enc = f"{bench_enc['throughput_fps']*8:.1f} video FPS"
        print(f"{'VJEPAEncoder (384x384)':<26} | {e_frozen_m:<12} | {lat_enc:<14} | {fps_enc:<15}")
    print("-" * 75)
    print(f"  Peak Hardware Memory : {get_peak_memory(device)}")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile LatentDrive on hardware")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--ckpt_path", type=str, default=None,
                        help="Profile the predictor architecture stored in this checkpoint")
    args = parser.parse_args()

    run_profiler(target_device=args.device, batch_size=args.batch_size, ckpt_path=args.ckpt_path)
