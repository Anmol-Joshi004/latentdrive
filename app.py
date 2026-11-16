"""
app.py — LatentDrive inspection cockpit
=======================================
A local web app for inspecting the latent world model on nuScenes scenes:

  - Scene selector with log-disjoint split labels (Train / Inner-Val / Held-Out Test)
  - Front-camera scrubber with real frame timestamps
  - Autoregressive latent rollout (1-4 steps of clip_len × dt seconds each)
  - 2D PCA projection of predicted vs. ground-truth latent trajectories
  - Device-synchronized predictor latency

Everything is rebuilt from the trained checkpoint and the latent cache it was
trained on (same predictor config, same frame sampling). Only metrics that
were actually measured are shown; anything else is reported as n/a.

Security: binds to 127.0.0.1 only, sends no CORS headers, accepts only
application/json POST bodies, validates every request field, and confines
image requests to the dataset root.

Launch:
    python app.py --port 8050
Open:
    http://127.0.0.1:8050
"""

import argparse
import json
import os
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Path & Model Setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.common import get_device
from src.dataset import dataset_from_cache
from src.evaluation import load_eval_context
from src.metrics import centered_cosine_similarity, effective_rank, r2_score_latent
from src.model import VJEPAEncoder, to_vector

MAX_HORIZON = 4
MAX_BODY_BYTES = 4096
SPLIT_LABELS = {"train": "Train", "inner_val": "Inner-Val", "test": "Held-Out Test"}

DEVICE = get_device()
ENGINE: dict = {}


def device_sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def device_memory_gb() -> float | None:
    try:
        if DEVICE.type == "cuda":
            return round(torch.cuda.memory_allocated(DEVICE) / 1e9, 2)
        if DEVICE.type == "mps":
            return round(torch.mps.current_allocated_memory() / 1e9, 2)
    except Exception:
        pass
    return None


def init_engine(ckpt_path: str | None, cache_path: str | None, data_root: str | None):
    print("[Engine] Initializing LatentDrive cockpit...")
    ctx = load_eval_context(ckpt_path, cache_path, data_root, DEVICE)
    cfg = ctx.cfg
    if cfg.use_ego_motion:
        sys.exit("The cockpit runs vision-only rollouts; use a checkpoint trained without --use_ego_motion.")

    dataset = dataset_from_cache(ctx.cache, data_root=ctx.data_root)
    encoder = VJEPAEncoder().to(DEVICE).eval()

    all_z = to_vector(torch.cat([ctx.cache["z_past"], ctx.cache["z_future"]], dim=0).float()).numpy()
    pca = PCA(n_components=2).fit(all_z)

    scene_split = {}
    for key, label in SPLIT_LABELS.items():
        for name in ctx.split_info[key]:
            scene_split[name] = label

    # Device-synchronized predictor latency on a real input shape
    sample = ctx.train.x[:1].to(DEVICE)
    with torch.no_grad():
        for _ in range(10):
            ctx.model(sample)
        device_sync()
        t0 = time.perf_counter()
        n_iters = 50
        for _ in range(n_iters):
            ctx.model(sample)
        device_sync()
        latency_ms = (time.perf_counter() - t0) / n_iters * 1000

    metrics = ctx.models[0].ckpt.get("metrics", {})
    ENGINE.update({
        "ctx": ctx,
        "cfg": cfg,
        "dataset": dataset,
        "encoder": encoder,
        "pca": pca,
        "scene_split": scene_split,
        "latency_ms": round(latency_ms, 2),
        "val_r2": metrics.get("val_r2"),
        "val_rho": metrics.get("val_centered_rho"),
        "epoch": ctx.models[0].ckpt.get("epoch"),
    })
    print(f"  Checkpoint epoch {ENGINE['epoch']} | {cfg}")
    print(f"  {len(dataset.scene_frame_records)} scenes | dt={ctx.dt:.4f}s | step={ctx.lookahead_s:.2f}s")
    print(f"  Predictor latency: {ENGINE['latency_ms']} ms (device-synchronized on {DEVICE})")


# ---------------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------------
class RequestError(ValueError):
    pass


def _bounded_int(req: dict, name: str, default: int, lo: int, hi: int) -> int:
    value = req.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RequestError(f"'{name}' must be an integer")
    if not lo <= value <= hi:
        raise RequestError(f"'{name}' must be between {lo} and {hi}")
    return value


def parse_simulate_request(body: bytes, frame_counts: list[int]) -> tuple[int, int, int]:
    try:
        req = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RequestError("Body must be valid JSON")
    if not isinstance(req, dict):
        raise RequestError("Body must be a JSON object")
    scene_idx = _bounded_int(req, "scene_idx", 0, 0, len(frame_counts) - 1)
    horizon = _bounded_int(req, "horizon", 1, 1, MAX_HORIZON)
    start_frame = _bounded_int(req, "start_frame", 0, 0, max(0, frame_counts[scene_idx] - 1))
    return scene_idx, horizon, start_frame


def parse_scene_index(path: str, n_scenes: int) -> int:
    try:
        idx = int(path.rsplit("/", 1)[-1])
    except ValueError:
        raise RequestError("Scene index must be an integer")
    if not 0 <= idx < n_scenes:
        raise RequestError("Scene index out of range")
    return idx


# ---------------------------------------------------------------------------
# Web Application Handler
# ---------------------------------------------------------------------------
class LatentCockpitHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        records = ENGINE["dataset"].scene_frame_records

        if path == "/favicon.ico" or "apple-touch" in path:
            self.send_response(204)
            self.end_headers()
        elif path in ("/", "/index.html"):
            self._serve_html()
        elif path == "/api/status":
            self._serve_status()
        elif path == "/api/scenes":
            self._serve_scenes()
        elif path.startswith("/api/scene/"):
            try:
                self._serve_scene_detail(parse_scene_index(path, len(records)))
            except RequestError as exc:
                self._serve_error(400, str(exc))
        elif path.startswith("/image/"):
            root = os.path.realpath(ENGINE["ctx"].data_root)
            full_path = os.path.realpath(os.path.join(root, urllib.parse.unquote(path[len("/image/"):])))
            if os.path.commonpath([full_path, root]) != root:
                self._serve_error(403, "Access denied")
                return
            self._serve_image(full_path)
        else:
            self._serve_error(404, "Not found")

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/simulate":
            self._serve_error(404, "Not found")
            return
        if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
            self._serve_error(415, "Content-Type must be application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_BODY_BYTES:
            self._serve_error(413 if length > MAX_BODY_BYTES else 400, "Invalid request body size")
            return
        frame_counts = [len(r["frames"]) for r in ENGINE["dataset"].scene_frame_records]
        try:
            scene_idx, horizon, start_frame = parse_simulate_request(self.rfile.read(length), frame_counts)
            self._serve_json(self._simulate(scene_idx, horizon, start_frame))
        except RequestError as exc:
            self._serve_error(400, str(exc))
        except Exception as exc:
            self._serve_error(500, f"Simulation failed: {exc}")

    # -----------------------------------------------------------------------
    # Endpoints logic
    # -----------------------------------------------------------------------
    def _serve_status(self):
        ctx, cfg = ENGINE["ctx"], ENGINE["cfg"]
        latency = ENGINE["latency_ms"]
        self._serve_json({
            "status": "ONLINE",
            "device": str(DEVICE),
            "model": f"V-JEPA 2.1 ViT-B (frozen) + LatentPredictor ({cfg.num_layers} layers, {cfg.num_heads} heads, "
                     f"{cfg.pooling} pooling, context {cfg.context_len})",
            "dataset": f"nuScenes {ctx.cache['version']} [{len(ENGINE['dataset'].scene_frame_records)} scenes]",
            "checkpoint_epoch": ENGINE["epoch"],
            "val_r2": ENGINE["val_r2"],
            "val_centered_rho": ENGINE["val_rho"],
            "predictor_latency_ms": latency,
            "fps": round(1000.0 / latency, 1) if latency > 0 else None,
            "memory_gb": device_memory_gb(),
            "dt": ctx.dt,
            "frame_hz": round(1.0 / ctx.dt, 2) if ctx.dt > 0 else None,
            "step_seconds": round(ctx.lookahead_s, 3),
            "max_horizon": MAX_HORIZON,
        })

    def _serve_scenes(self):
        dataset = ENGINE["dataset"]
        scenes_info = []
        for i, (scene, rec) in enumerate(zip(dataset.scenes, dataset.scene_frame_records)):
            log = dataset.nusc.get("log", scene["log_token"])
            location = log.get("location", "Unknown Location").replace("-", " ").title()
            scenes_info.append({
                "id": i,
                "name": scene["name"],
                "title": f"{scene['name']}: {location}",
                "description": scene["description"],
                "location": location,
                "split": ENGINE["scene_split"].get(scene["name"], "Unassigned"),
                "frames": len(rec["frames"]),
            })
        self._serve_json(scenes_info)

    def _serve_scene_detail(self, scene_idx: int):
        rec = ENGINE["dataset"].scene_frame_records[scene_idx]
        root = ENGINE["ctx"].data_root
        t0 = rec["frames"][0]["timestamp"] if rec["frames"] else 0.0
        self._serve_json({
            "scene_idx": scene_idx,
            "total_frames": len(rec["frames"]),
            "frames": [os.path.relpath(f["path"], root) for f in rec["frames"]],
            "timestamps": [round(f["timestamp"] - t0, 3) for f in rec["frames"]],
        })

    @torch.no_grad()
    def _simulate(self, scene_idx: int, horizon: int, start_frame: int) -> dict:
        ctx, cfg, dataset, encoder = ENGINE["ctx"], ENGINE["cfg"], ENGINE["dataset"], ENGINE["encoder"]
        frame_paths = [f["path"] for f in dataset.scene_frame_records[scene_idx]["frames"]]
        clip_len, K = dataset.clip_len, cfg.context_len

        # Needs K context clips before start_frame's clip and `horizon` clips after it
        first = (K - 1) * clip_len
        start_frame = min(max(start_frame, first), len(frame_paths) - clip_len * (horizon + 1))
        if start_frame < first:
            raise RequestError("Scene is too short for this horizon and context length")

        def encode(start: int) -> torch.Tensor:
            clip = dataset._load_clip(frame_paths[start:start + clip_len]).unsqueeze(0).to(DEVICE)
            return encoder(clip, pooling=cfg.pooling, grid=cfg.grid)

        t_io = time.perf_counter()
        device_sync()
        t_enc = time.perf_counter()
        window = [encode(start_frame - (K - 1 - k) * clip_len) for k in range(K)]
        device_sync()
        enc_ms = (time.perf_counter() - t_enc) * 1000
        z_anchor = window[-1]

        preds, truths, cosines, pred_times = [], [], [], []
        for step in range(1, horizon + 1):
            x = torch.stack(window, dim=1) if K > 1 else window[-1]
            device_sync()
            t_pred = time.perf_counter()
            z_pred = ctx.model(x)
            device_sync()
            pred_times.append((time.perf_counter() - t_pred) * 1000)
            z_true = encode(start_frame + clip_len * step)
            preds.append(to_vector(z_pred).cpu())
            truths.append(to_vector(z_true).cpu())
            cosines.append(round(F.cosine_similarity(preds[-1], truths[-1], dim=1).item(), 4))
            window = window[1:] + [z_pred]
        total_ms = (time.perf_counter() - t_io) * 1000

        pred_tensor, true_tensor = torch.cat(preds), torch.cat(truths)
        mu = ctx.mu_train.cpu()
        pca = ENGINE["pca"]
        p_anchor = pca.transform(to_vector(z_anchor).cpu().numpy())[0].tolist()
        gt_path = [p_anchor] + pca.transform(true_tensor.numpy()).tolist()
        pred_path = [p_anchor] + pca.transform(pred_tensor.numpy()).tolist()

        root = ctx.data_root
        quote = lambda p: f"/image/{urllib.parse.quote(os.path.relpath(p, root))}"  # noqa: E731
        return {
            "scene_idx": scene_idx,
            "start_frame": start_frame,
            "horizon_steps": horizon,
            "step_seconds": round(ctx.lookahead_s, 3),
            "seconds_ahead": round(horizon * ctx.lookahead_s, 2),
            "predictor_latency_ms": round(float(np.mean(pred_times)), 2),
            "encoder_latency_ms": round(enc_ms, 2),
            "total_pipeline_ms": round(total_ms, 2),
            "cosines": cosines,
            "avg_cosine": round(float(np.mean(cosines)), 4),
            "centered_rho": round(centered_cosine_similarity(pred_tensor, true_tensor, mu=mu), 4),
            "r2_score": round(r2_score_latent(pred_tensor, true_tensor, mu=mu), 4) if horizon > 1 else None,
            "effective_rank": round(effective_rank(pred_tensor), 2) if horizon > 1 else None,
            "pca_gt_path": gt_path,
            "pca_pred_path": pred_path,
            "past_frame_urls": [quote(p) for p in frame_paths[start_frame:start_frame + clip_len]],
            "future_frame_urls": [quote(p) for p in
                                  frame_paths[start_frame + clip_len:start_frame + clip_len * (horizon + 1)]],
        }

    # -----------------------------------------------------------------------
    # Low-level helpers
    # -----------------------------------------------------------------------
    def _serve_json(self, data, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_error(self, status: int, message: str):
        self._serve_json({"error": message}, status=status)

    def _serve_image(self, full_path: str):
        if not os.path.isfile(full_path):
            self._serve_error(404, "Image not found")
            return
        try:
            with open(full_path, "rb") as f:
                img_data = f.read()
        except OSError:
            self._serve_error(500, "Could not read image")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "public, max-age=3600")
        self.send_header("Content-Length", str(len(img_data)))
        self.end_headers()
        self.wfile.write(img_data)

    def _serve_html(self):
        html = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)


# ---------------------------------------------------------------------------
# High-Tech Mission Control HTML/JS Interface
# ---------------------------------------------------------------------------

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LATENTDRIVE // Autonomous World Model Cockpit</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    body { font-family: 'Plus Jakarta Sans', sans-serif; background-color: #07090E; }
    .mono { font-family: 'JetBrains Mono', monospace; }
    .glow-cyan { box-shadow: 0 0 25px rgba(6, 182, 212, 0.25); }
    .glow-emerald { box-shadow: 0 0 25px rgba(16, 185, 129, 0.25); }
    .grid-bg { background-size: 24px 24px; background-image: linear-gradient(to right, rgba(255, 255, 255, 0.03) 1px, transparent 1px), linear-gradient(to bottom, rgba(255, 255, 255, 0.03) 1px, transparent 1px); }
  </style>
</head>
<body class="text-slate-100 min-h-screen flex flex-col antialiased selection:bg-cyan-500 selection:text-black">

  <!-- TOP STATUS BAR -->
  <header class="border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md sticky top-0 z-50 px-6 py-3.5 flex items-center justify-between">
    <div class="flex items-center gap-4">
      <div class="flex items-center gap-2.5">
        <div class="h-3 w-3 rounded-full bg-cyan-400 animate-pulse"></div>
        <span class="font-bold text-lg tracking-wider text-white mono">LATENT<span class="text-cyan-400">DRIVE</span></span>
      </div>
      <span class="text-xs px-2.5 py-1 rounded-full bg-cyan-950/80 text-cyan-300 border border-cyan-800/60 font-semibold tracking-wide uppercase">
        V-JEPA 2 World Model // Level 1 Baseline
      </span>
      <span class="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-400 mono" id="dataset-label">--</span>
    </div>

    <!-- Telemetry Pills -->
    <div class="flex items-center gap-4 text-xs mono">
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Val Correlation:</span>
        <span class="text-emerald-400 font-bold" id="top-val-cos">--</span>
      </div>
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Val R²:</span>
        <span class="text-cyan-400 font-bold" id="top-val-r2">--</span>
      </div>
      <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
        <span class="text-slate-400 uppercase">Predictor Latency:</span>
        <span class="text-purple-400 font-bold" id="top-latency">-- ms</span>
      </div>
      <div class="bg-emerald-950/60 border border-emerald-800/60 text-emerald-300 px-3 py-1.5 rounded-lg flex items-center gap-1.5">
        <span class="h-2 w-2 rounded-full bg-emerald-400"></span>
        <span id="top-device">--</span>
      </div>
    </div>
  </header>

  <!-- MAIN COCKPIT VIEW -->
  <main class="flex-1 p-6 grid grid-cols-12 gap-6 max-w-[1750px] w-full mx-auto">

    <!-- LEFT COLUMN: Scene Selector & Camera Viewport (5 Cols) -->
    <section class="col-span-12 lg:col-span-5 flex flex-col gap-5">

      <!-- Scene Controller -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div class="flex items-center justify-between mb-3">
          <h2 class="text-sm font-semibold tracking-wide text-slate-300 uppercase mono flex items-center gap-2">
            <svg class="w-4 h-4 text-cyan-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7"/></svg>
            Driving Scene Selector
          </h2>
          <span id="scene-badge" class="text-[11px] px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800 font-semibold uppercase">
            --
          </span>
        </div>
        <select id="scene-select" class="w-full bg-slate-950 border border-slate-800 text-slate-200 text-sm rounded-xl px-3.5 py-2.5 focus:outline-none focus:border-cyan-500 font-medium">
          <!-- Populated by JS -->
        </select>
        <p id="scene-desc" class="text-xs text-slate-400 mt-2.5 leading-relaxed"></p>
      </div>

      <!-- Live Front Camera Viewport -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl flex-1 flex flex-col">
        <div class="flex items-center justify-between mb-3">
          <div class="flex items-center gap-2">
            <span class="h-2 w-2 rounded-full bg-red-500 animate-pulse"></span>
            <span class="text-xs font-bold uppercase tracking-wider text-slate-300 mono">EGO CAM_FRONT FEED</span>
          </div>
          <span class="text-xs text-slate-400 mono" id="frame-counter">Frame: 0 / 0</span>
        </div>

        <!-- Video Frame Viewport -->
        <div class="relative aspect-[16/9] w-full bg-black rounded-xl overflow-hidden border border-slate-800/80 flex items-center justify-center group">
          <img id="camera-frame" src="" alt="Camera Stream" class="w-full h-full object-cover transition-opacity duration-150">
          <div class="absolute bottom-3 left-3 bg-slate-950/80 backdrop-blur-md px-3 py-1.5 rounded-lg border border-slate-800/80 text-[11px] mono text-slate-300">
            TIMESTAMP: <span id="frame-timestamp" class="text-cyan-400">0.00s</span>
          </div>
          <div class="absolute top-3 right-3 bg-slate-950/80 backdrop-blur-md px-2.5 py-1 rounded text-[11px] mono text-slate-400 border border-slate-800">
<span id="frame-rate-label">384×384</span>
          </div>
        </div>

        <!-- Scrubber Controls -->
        <div class="mt-4 flex flex-col gap-2.5">
          <div class="flex items-center gap-3">
            <button id="btn-play" class="p-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition">
              <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>
            </button>
            <input id="frame-slider" type="range" min="0" max="39" value="0" class="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-cyan-400">
          </div>
          <div class="flex justify-between text-[11px] text-slate-500 mono px-1">
            <span>PAST BUFFER [8 Frames]</span>
            <span class="text-cyan-400 font-semibold">T_NOW</span>
            <span>FUTURE HORIZON [1-4 clips]</span>
          </div>
        </div>
      </div>

    </section>

    <!-- RIGHT COLUMN: 2D Latent Manifold & Simulation Cockpit (7 Cols) -->
    <section class="col-span-12 lg:col-span-7 flex flex-col gap-5">

      <!-- Action Simulation Bar -->
      <div class="bg-gradient-to-r from-slate-900 to-slate-950 border border-slate-800 rounded-2xl p-5 shadow-xl flex items-center justify-between">
        <div class="flex items-center gap-4">
          <div class="flex flex-col">
            <span class="text-xs uppercase text-slate-400 font-semibold mono">Prediction Horizon</span>
            <span class="text-sm font-bold text-white mt-0.5" id="horizon-label">1 Step</span>
          </div>
          <div class="flex gap-1.5 bg-slate-950 p-1 rounded-xl border border-slate-800">
            <button class="horizon-btn px-3 py-1.5 rounded-lg text-xs font-semibold mono bg-cyan-500 text-black transition" data-step="1">t+1</button>
            <button class="horizon-btn px-3 py-1.5 rounded-lg text-xs font-semibold mono text-slate-400 hover:text-white transition" data-step="2">t+2</button>
            <button class="horizon-btn px-3 py-1.5 rounded-lg text-xs font-semibold mono text-slate-400 hover:text-white transition" data-step="3">t+3</button>
            <button class="horizon-btn px-3 py-1.5 rounded-lg text-xs font-semibold mono text-slate-400 hover:text-white transition" data-step="4">t+4</button>
          </div>
        </div>

        <button id="btn-simulate" class="bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-black font-bold text-sm px-6 py-3 rounded-xl shadow-lg glow-cyan transition transform active:scale-95 flex items-center gap-2">
          <svg class="w-4 h-4 animate-spin hidden" id="sim-spinner" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"></path></svg>
          <span id="sim-text">EXECUTE LATENT PREDICTION</span>
        </button>
      </div>

      <!-- 2D PCA Trajectory Canvas & Telemetry Grid -->
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl flex-1 flex flex-col">
        <div class="flex items-center justify-between mb-4">
          <div>
            <h3 class="text-sm font-bold tracking-wider text-slate-200 uppercase mono">2D PCA Latent Space Trajectory Manifold</h3>
            <p class="text-xs text-slate-400 mt-0.5">Continuous trajectory projection comparing Ground Truth future vs. LatentDrive simulated path</p>
          </div>
          <div class="flex items-center gap-4 text-xs mono">
            <span class="flex items-center gap-1.5 text-emerald-400"><span class="h-2.5 w-2.5 rounded-full bg-emerald-500"></span> Ground Truth</span>
            <span class="flex items-center gap-1.5 text-rose-400"><span class="h-2.5 w-2.5 rounded-full bg-rose-500"></span> Predicted</span>
          </div>
        </div>

        <!-- Canvas Container -->
        <div class="relative w-full h-[340px] bg-slate-950 rounded-xl border border-slate-800/80 overflow-hidden grid-bg flex items-center justify-center">
          <canvas id="pca-canvas" width="700" height="340" class="w-full h-full"></canvas>
          <div id="canvas-overlay" class="absolute inset-0 bg-slate-950/60 backdrop-blur-sm flex flex-col items-center justify-center text-slate-400 text-xs mono gap-2">
            <svg class="w-8 h-8 text-cyan-400/80 animate-pulse" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M13 10V3L4 14h7v7l9-11h-7z"/></svg>
            Click "EXECUTE LATENT PREDICTION" to project future trajectory
          </div>
        </div>

        <!-- Performance Telemetry Cards -->
        <div class="grid grid-cols-4 gap-4 mt-5">
          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">Directional Alignment</span>
            <div class="text-xl font-bold text-emerald-400 mono mt-1" id="metric-cosine">--</div>
            <span class="text-[10px] text-slate-500">Target: ≥ 80.0%</span>
          </div>

          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">Dimensional Rank</span>
            <div class="text-xl font-bold text-cyan-400 mono mt-1" id="metric-rank">--</div>
            <span class="text-[10px] text-slate-500">Target: ≥ 10.0 dims</span>
          </div>

          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">Model Latency</span>
            <div class="text-xl font-bold text-purple-400 mono mt-1" id="metric-latency">--</div>
            <span class="text-[10px] text-slate-500">Real-time Budget: ≤ 50ms</span>
          </div>

          <div class="bg-slate-950 border border-slate-800/80 p-3.5 rounded-xl">
            <span class="text-[11px] uppercase tracking-wider text-slate-400 mono">Rollout R² (vs train mean)</span>
            <div class="text-xl font-bold text-emerald-400 mono mt-1" id="metric-r2">--</div>
            <span class="text-[10px] text-slate-500" id="metric-seconds">--</span>
          </div>
        </div>

      </div>

    </section>

  </main>

  <script>
    let currentScenes = [];
    let currentSceneIdx = 0;
    let currentFrames = [];
    let currentTimestamps = [];
    let currentFrameIdx = 0;
    let isPlaying = false;
    let playTimer = null;
    let selectedHorizon = 1;
    let stepSeconds = null;
    let frameIntervalMs = 100;

    const fmt = (v, digits) => (v === null || v === undefined) ? 'n/a' : Number(v).toFixed(digits);

    function horizonText(k) {
      return stepSeconds === null ? `${k} step${k > 1 ? 's' : ''}` : `${k} step${k > 1 ? 's' : ''} (${(k * stepSeconds).toFixed(2)}s ahead)`;
    }

    // Load initial scenes and live status
    async function init() {
      try {
        const sRes = await fetch('/api/status');
        const sData = await sRes.json();
        document.getElementById('top-val-cos').textContent = `${fmt(sData.val_centered_rho, 4)} (ρ)`;
        document.getElementById('top-val-r2').textContent = fmt(sData.val_r2, 3);
        document.getElementById('top-latency').textContent = `${fmt(sData.predictor_latency_ms, 2)} ms`;
        document.getElementById('top-device').textContent = sData.device.toUpperCase();
        document.getElementById('dataset-label').textContent = sData.dataset;
        stepSeconds = sData.step_seconds;
        if (sData.dt) frameIntervalMs = Math.max(20, Math.round(sData.dt * 1000));
        if (sData.frame_hz) document.getElementById('frame-rate-label').textContent = `384×384 // ${sData.frame_hz.toFixed(1)} Hz`;
        document.querySelectorAll('.horizon-btn').forEach(btn => {
          const k = parseInt(btn.dataset.step);
          btn.textContent = stepSeconds === null ? `t+${k}` : `t+${k} (${(k * stepSeconds).toFixed(2)}s)`;
        });
        document.getElementById('horizon-label').textContent = horizonText(selectedHorizon);
      } catch (e) {
        console.error("Status fetch failed", e);
      }

      const res = await fetch('/api/scenes');
      currentScenes = await res.json();
      const firstVal = currentScenes.find(s => s.split === 'Inner-Val');
      currentSceneIdx = firstVal ? firstVal.id : 0;

      const select = document.getElementById('scene-select');
      select.innerHTML = '';
      currentScenes.forEach(s => {
        const opt = document.createElement('option');
        opt.value = s.id;
        opt.textContent = `[${s.split}] Scene ${s.id}: ${s.title}`;
        if (s.id === currentSceneIdx) opt.selected = true;
        select.appendChild(opt);
      });

      select.addEventListener('change', (e) => loadScene(parseInt(e.target.value)));
      loadScene(currentSceneIdx);

      // Horizon buttons
      document.querySelectorAll('.horizon-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
          document.querySelectorAll('.horizon-btn').forEach(b => {
            b.className = 'horizon-btn px-3 py-1.5 rounded-lg text-xs font-semibold mono text-slate-400 hover:text-white transition';
          });
          btn.className = 'horizon-btn px-3 py-1.5 rounded-lg text-xs font-semibold mono bg-cyan-500 text-black transition';
          selectedHorizon = parseInt(btn.dataset.step);
          document.getElementById('horizon-label').textContent = horizonText(selectedHorizon);
        });
      });

      document.getElementById('btn-simulate').addEventListener('click', runSimulation);
      document.getElementById('btn-play').addEventListener('click', togglePlay);
      document.getElementById('frame-slider').addEventListener('input', (e) => showFrame(parseInt(e.target.value)));
    }

    async function loadScene(idx) {
      currentSceneIdx = idx;
      const s = currentScenes.find(sc => sc.id === idx);
      if (!s) return;
      document.getElementById('scene-desc').textContent = `${s.description} — ${s.frames} camera frames.`;

      const badge = document.getElementById('scene-badge');
      const badgeStyles = {
        'Held-Out Test': ['bg-rose-950 text-rose-400 border-rose-800', 'Held-Out Test Scene'],
        'Inner-Val': ['bg-amber-950 text-amber-400 border-amber-800', 'Inner-Validation Scene'],
        'Train': ['bg-emerald-950 text-emerald-400 border-emerald-800', 'Training Scene'],
      };
      const [cls, label] = badgeStyles[s.split] || ['bg-slate-900 text-slate-400 border-slate-700', s.split];
      badge.className = `text-[11px] px-2 py-0.5 rounded-full border font-semibold uppercase ${cls}`;
      badge.textContent = label;

      const res = await fetch(`/api/scene/${idx}`);
      const data = await res.json();
      currentFrames = data.frames;
      currentTimestamps = data.timestamps;

      const slider = document.getElementById('frame-slider');
      slider.max = currentFrames.length - 1;
      slider.value = 0;
      showFrame(0);
    }

    function showFrame(idx) {
      if (idx < 0 || idx >= currentFrames.length) return;
      currentFrameIdx = idx;
      document.getElementById('frame-slider').value = idx;
      document.getElementById('camera-frame').src = `/image/${encodeURIComponent(currentFrames[idx])}`;
      document.getElementById('frame-counter').textContent = `Frame: ${idx + 1} / ${currentFrames.length}`;
      document.getElementById('frame-timestamp').textContent = `${currentTimestamps[idx].toFixed(2)}s`;
    }

    function togglePlay() {
      isPlaying = !isPlaying;
      const btn = document.getElementById('btn-play');
      if (isPlaying) {
        btn.innerHTML = '<svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/></svg>';
        playTimer = setInterval(() => {
          let next = (currentFrameIdx + 1) % currentFrames.length;
          showFrame(next);
        }, frameIntervalMs);
      } else {
        btn.innerHTML = '<svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
        clearInterval(playTimer);
      }
    }

    async function runSimulation() {
      const spinner = document.getElementById('sim-spinner');
      const text = document.getElementById('sim-text');
      spinner.classList.remove('hidden');
      text.textContent = 'SIMULATING IN LATENT SPACE...';

      try {
        const res = await fetch('/api/simulate', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            scene_idx: currentSceneIdx,
            horizon: selectedHorizon,
            start_frame: currentFrameIdx,
          })
        });
        const data = await res.json();
        const overlay = document.getElementById('canvas-overlay');
        if (!res.ok) {
          overlay.classList.remove('hidden');
          overlay.textContent = `Simulation error: ${data.error || res.status}`;
          return;
        }

        // Update UI
        overlay.classList.add('hidden');
        document.getElementById('metric-cosine').textContent = `${(data.avg_cosine * 100).toFixed(1)}% (ρ=${fmt(data.centered_rho, 2)})`;
        document.getElementById('metric-rank').textContent = data.effective_rank === null ? 'n/a (1 step)' : `${data.effective_rank} dims`;
        document.getElementById('metric-latency').textContent = `${fmt(data.predictor_latency_ms, 2)} ms`;
        document.getElementById('metric-r2').textContent = data.r2_score === null ? 'n/a (1 step)' : fmt(data.r2_score, 3);
        document.getElementById('metric-seconds').textContent = `${data.seconds_ahead}s ahead (${data.horizon_steps} × ${data.step_seconds}s)`;
        document.getElementById('top-latency').textContent = `${fmt(data.predictor_latency_ms, 2)} ms`;
        if (data.start_frame !== currentFrameIdx) showFrame(data.start_frame);

        drawPCA(data.pca_gt_path, data.pca_pred_path);
      } catch (err) {
        console.error(err);
      } finally {
        spinner.classList.add('hidden');
        text.textContent = 'EXECUTE LATENT PREDICTION';
      }
    }

    function drawPCA(gtPath, predPath) {
      const canvas = document.getElementById('pca-canvas');
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Find bounding box for scaling
      const allPts = gtPath.concat(predPath);
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      allPts.forEach(p => {
        minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
        minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
      });

      const padX = (maxX - minX) * 0.25 || 2.0;
      const padY = (maxY - minY) * 0.25 || 2.0;
      minX -= padX; maxX += padX;
      minY -= padY; maxY += padY;

      function toScreen(pt) {
        const x = 50 + ((pt[0] - minX) / (maxX - minX)) * (canvas.width - 100);
        const y = canvas.height - 50 - ((pt[1] - minY) / (maxY - minY)) * (canvas.height - 100);
        return [x, y];
      }

      // Draw connection lines between matching steps
      for (let i = 0; i < gtPath.length; i++) {
        const g = toScreen(gtPath[i]);
        const p = toScreen(predPath[i]);
        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
        ctx.moveTo(g[0], g[1]);
        ctx.lineTo(p[0], p[1]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Draw Ground Truth line (Emerald)
      ctx.beginPath();
      ctx.strokeStyle = '#10B981';
      ctx.lineWidth = 3.5;
      gtPath.forEach((pt, i) => {
        const s = toScreen(pt);
        if (i === 0) ctx.moveTo(s[0], s[1]);
        else ctx.lineTo(s[0], s[1]);
      });
      ctx.stroke();

      // Draw Predicted line (Rose)
      ctx.beginPath();
      ctx.strokeStyle = '#F43F5E';
      ctx.lineWidth = 3.0;
      ctx.setLineDash([5, 5]);
      predPath.forEach((pt, i) => {
        const s = toScreen(pt);
        if (i === 0) ctx.moveTo(s[0], s[1]);
        else ctx.lineTo(s[0], s[1]);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw GT nodes
      gtPath.forEach((pt, i) => {
        const s = toScreen(pt);
        ctx.beginPath();
        ctx.arc(s[0], s[1], i === 0 ? 7 : 5, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? '#FFFFFF' : '#10B981';
        ctx.fill();
        ctx.strokeStyle = '#064E3B';
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = '#6EE7B7';
        ctx.font = '10px JetBrains Mono';
        ctx.fillText(i === 0 ? 't0 (Past)' : `t+${i}`, s[0] + 8, s[1] - 8);
      });

      // Draw Pred nodes
      predPath.forEach((pt, i) => {
        if (i === 0) return; // skip t0 shared start
        const s = toScreen(pt);
        ctx.beginPath();
        ctx.rect(s[0] - 5, s[1] - 5, 10, 10);
        ctx.fillStyle = '#F43F5E';
        ctx.fill();
        ctx.strokeStyle = '#881337';
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = '#FDA4AF';
        ctx.font = '10px JetBrains Mono';
        ctx.fillText(`pred_${i}`, s[0] + 8, s[1] + 14);
      });
    }

    init();
  </script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="LatentDrive inspection cockpit")
    parser.add_argument("--port", type=int, default=8050, help="Web server port (default: 8050)")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Defaults to the seed-7 run")
    parser.add_argument("--cache_path", type=str, default=None, help="Defaults to the checkpoint's cache")
    parser.add_argument("--data_root", type=str, default=None, help="Overrides the cache's nuScenes root")
    args = parser.parse_args()

    init_engine(args.ckpt_path, args.cache_path, args.data_root)

    # Loopback only: the cockpit is not meant to be reachable from other machines
    httpd = HTTPServer(("127.0.0.1", args.port), LatentCockpitHandler)
    print("\n" + "=" * 65)
    print("  LatentDrive cockpit is live")
    print("=" * 65)
    print(f"  Access URL : http://127.0.0.1:{args.port}")
    print(f"  Engine     : {ENGINE['cfg']}")
    print(f"  Device     : {DEVICE}")
    print("=" * 65 + "\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Engine] Shutting down server gracefully...")
        httpd.server_close()


if __name__ == "__main__":
    main()
