"""
app.py — LatentDrive Planning Cockpit
=====================================
Replays nuScenes scenes through the trained token world model and shows what
the model *plans*, not just how its latents move:

  - CAM_FRONT feed with all K=6 decoded trajectories projected onto the road
  - Bird's-eye view: past path, ground-truth future, every mode (opacity =
    confidence), the selected plan, the constant-velocity prior, and the path
    a Pure Pursuit + PID controller actually drives when tracking the plan
  - Hindsight check: the plan made 1.5 s ago, re-expressed in the current
    frame; its endpoint should land on the ego origin
  - Mode confidence bars, speed / heading profiles, control commands, latency
  - Receding-horizon replay: re-plans every keyframe (2 Hz) as the scene plays

Tokens come from the pre-extracted cache, so latency is predictor + decoder.

Launch:
    python app.py --checkpoint results/checkpoints/best_model_custom_ac_v3_residual_anchor.pt \
                  --cache data/tokens_144_cache_mini.pt --port 8050
Without --checkpoint the cockpit runs the constant-velocity prior only.
"""

import argparse
import glob
import json
import os
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from src.demo_engine import DemoDataset, LatentPlanner, predict_pair  # noqa: E402

DATASET: DemoDataset | None = None
PLANNER: LatentPlanner | None = None
INFER_LOCK = threading.Lock()


def default_checkpoint() -> str | None:
    ckpt_dir = os.path.join(_PROJECT_ROOT, "results", "checkpoints")
    preferred = os.path.join(ckpt_dir, "best_model.pt")
    if os.path.exists(preferred):
        return preferred
    found = sorted(glob.glob(os.path.join(ckpt_dir, "best_model_*.pt")), key=os.path.getmtime)
    return found[-1] if found else None


class CockpitHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        if not args or "/api/predict" not in str(args[0]):
            super().log_message(fmt, *args)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/status":
            self._json({
                "device": str(PLANNER.device),
                "planner": PLANNER.info,
                "dt": DATASET.dt,
                "num_pairs": len(DATASET.pair_anchor),
            })
        elif path == "/api/scenes":
            self._json(DATASET.scenes())
        elif path.startswith("/api/scene/"):
            name = urllib.parse.unquote(path[len("/api/scene/"):])
            if name not in DATASET.scene_pairs:
                self.send_error(404, "Unknown scene")
                return
            pairs = []
            for i in DATASET.scene_pairs[name]:
                _, kf = DATASET.pair_anchor[i]
                frame = DATASET.keyframes[name][kf]
                pairs.append({"pair_idx": i, "frame_index": kf, "image_url": "/image/" + frame["filename"]})
            self._json({"scene": name, "pairs": pairs})
        elif path == "/api/predict":
            try:
                idx = int(query.get("pair", ["-1"])[0])
            except ValueError:
                idx = -1
            if idx not in DATASET.pair_anchor:
                self.send_error(400, "Invalid pair index")
                return
            with INFER_LOCK:
                self._json(predict_pair(DATASET, PLANNER, idx))
        elif path.startswith("/image/"):
            rel = urllib.parse.unquote(path[len("/image/"):])
            root = os.path.abspath(DATASET.data_root)
            full = os.path.abspath(os.path.join(root, rel))
            if not full.startswith(root + os.sep):
                self.send_error(403, "Access Denied: Path Traversal Prohibited")
                return
            if not os.path.isfile(full):
                self.send_error(404, "Image Not Found")
                return
            with open(full, "rb") as f:
                self._send(200, f.read(), "image/jpeg", cache=True)
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self.send_error(404, "Not Found")

    def _json(self, data):
        self._send(200, json.dumps(data).encode("utf-8"), "application/json")

    def _send(self, code: int, body: bytes, ctype: str, cache: bool = False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        self.wfile.write(body)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LATENTDRIVE // Planning Cockpit</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    body { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; background-color: #07090E; }
    .mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }
    .panel { background: rgba(15, 23, 42, 0.9); border: 1px solid rgb(30, 41, 59); border-radius: 1rem; padding: 1rem; }
    .label { font-size: 11px; letter-spacing: .06em; text-transform: uppercase; color: rgb(148, 163, 184); font-family: 'JetBrains Mono', ui-monospace, monospace; }
    .swatch { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
    canvas { display: block; }
  </style>
</head>
<body class="text-slate-100 min-h-screen antialiased">

<header class="border-b border-slate-800 bg-slate-950/80 backdrop-blur sticky top-0 z-50 px-6 py-3 flex items-center justify-between">
  <div class="flex items-center gap-4">
    <div class="flex items-center gap-2.5">
      <div class="h-3 w-3 rounded-full bg-cyan-400 animate-pulse"></div>
      <span class="font-bold text-lg tracking-wider mono">LATENT<span class="text-cyan-400">DRIVE</span></span>
    </div>
    <span class="text-xs px-2.5 py-1 rounded-full bg-cyan-950/80 text-cyan-300 border border-cyan-800/60 font-semibold uppercase">Planning Cockpit</span>
    <span id="planner-pill" class="text-xs px-2.5 py-1 rounded-full border mono">loading…</span>
  </div>
  <div class="flex items-center gap-3 text-xs mono">
    <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg">PLANNER <span class="text-purple-400 font-bold" id="top-latency">--</span></div>
    <div class="bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg">DEVICE <span class="text-emerald-400 font-bold" id="top-device">--</span></div>
  </div>
</header>

<main class="p-5 grid grid-cols-12 gap-5 max-w-[1800px] mx-auto">

  <!-- LEFT: scene + camera -->
  <section class="col-span-12 xl:col-span-7 flex flex-col gap-5">
    <div class="panel">
      <div class="flex items-center justify-between mb-2">
        <span class="label">Driving scene</span>
        <span id="split-badge" class="text-[11px] px-2 py-0.5 rounded-full border font-semibold uppercase mono"></span>
      </div>
      <select id="scene-select" class="w-full bg-slate-950 border border-slate-800 text-slate-200 text-sm rounded-xl px-3 py-2 focus:outline-none focus:border-cyan-500"></select>
      <p id="scene-desc" class="text-xs text-slate-400 mt-2"></p>
    </div>

    <div class="panel">
      <div class="flex items-center justify-between mb-2">
        <div class="flex items-center gap-2"><span class="h-2 w-2 rounded-full bg-red-500 animate-pulse"></span><span class="label">CAM_FRONT · predicted plans projected on the road</span></div>
        <span class="text-xs text-slate-400 mono" id="frame-label">--</span>
      </div>
      <div class="relative w-full aspect-[16/9] bg-black rounded-xl overflow-hidden border border-slate-800">
        <img id="camera" class="absolute inset-0 w-full h-full" alt="CAM_FRONT">
        <canvas id="cam-canvas" class="absolute inset-0 w-full h-full"></canvas>
        <div class="absolute top-2 left-2 bg-slate-950/80 px-2.5 py-1.5 rounded-lg border border-slate-800 text-[11px] mono flex gap-3">
          <span>v <span id="hud-speed" class="text-cyan-300">--</span></span>
          <span>steer <span id="hud-steer" class="text-cyan-300">--</span></span>
          <span>thr <span id="hud-thr" class="text-emerald-300">--</span></span>
          <span>brk <span id="hud-brk" class="text-rose-300">--</span></span>
        </div>
      </div>
      <div class="mt-3 flex items-center gap-2">
        <button id="btn-prev" class="px-2.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs mono">◀</button>
        <button id="btn-play" class="px-3 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-black text-xs font-bold mono w-40">▶ REPLAY 2 Hz</button>
        <button id="btn-next" class="px-2.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs mono">▶</button>
        <input id="slider" type="range" min="0" max="0" value="0" class="flex-1 accent-cyan-400">
      </div>
      <div class="mt-3 flex flex-wrap gap-4 text-xs text-slate-300 mono" id="layer-toggles"></div>
    </div>
  </section>

  <!-- RIGHT: BEV + analytics -->
  <section class="col-span-12 xl:col-span-5 flex flex-col gap-5">
    <div class="panel">
      <div class="flex items-center justify-between mb-2">
        <span class="label">Bird's-eye view · ego frame (x forward ↑, y left ←)</span>
        <span id="hindsight-label" class="text-[11px] mono text-pink-300"></span>
      </div>
      <div class="relative w-full h-[380px] bg-slate-950 rounded-xl border border-slate-800 overflow-hidden">
        <canvas id="bev" class="w-full h-full"></canvas>
      </div>
    </div>

    <div class="grid grid-cols-2 gap-5">
      <div class="panel">
        <span class="label">Mode confidence (K candidate futures)</span>
        <div id="modes" class="mt-2 flex flex-col gap-1.5"></div>
      </div>
      <div class="panel">
        <span class="label">Control command (Pure Pursuit + PID)</span>
        <div id="control" class="mt-2 flex flex-col gap-2 text-xs mono"></div>
      </div>
    </div>

    <div class="grid grid-cols-2 gap-5">
      <div class="panel"><span class="label">Speed profile (m/s)</span><div class="h-[130px] mt-1"><canvas id="chart-speed" class="w-full h-full"></canvas></div></div>
      <div class="panel"><span class="label">Heading profile (deg)</span><div class="h-[130px] mt-1"><canvas id="chart-heading" class="w-full h-full"></canvas></div></div>
    </div>

    <div class="grid grid-cols-4 gap-3" id="cards"></div>
  </section>
</main>

<script>
const COLORS = {
  selected: '#22D3EE', mode: '#A78BFA', gt: '#10B981', cv: '#94A3B8',
  executed: '#F59E0B', hindsight: '#F472B6', past: '#64748B',
};
const LAYERS = [
  ['selected', 'Selected plan', true], ['modes', 'Other modes', true], ['gt', 'Ground truth', true],
  ['cv', 'CV prior', false], ['executed', 'Controller path', true], ['hindsight', 'Plan from t−1.5 s', true],
];
const layerOn = Object.fromEntries(LAYERS.map(([k, , on]) => [k, on]));
const SPLIT_STYLE = {
  test: ['Held-out test', 'bg-rose-950 text-rose-300 border-rose-800'],
  inner_val: ['Inner-val', 'bg-amber-950 text-amber-300 border-amber-800'],
  train: ['Train', 'bg-emerald-950 text-emerald-300 border-emerald-800'],
  unused: ['Unused', 'bg-slate-900 text-slate-400 border-slate-700'],
};

let scenes = [], pairs = [], cursor = 0, playing = false, last = null;

async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url); return r.json(); }
const fmt = (v, d = 2) => (v === null || v === undefined) ? '--' : Number(v).toFixed(d);

async function init() {
  const st = await getJSON('/api/status');
  const pill = document.getElementById('planner-pill');
  pill.textContent = st.planner.trained ? `MODEL ${st.planner.label}` : 'NO CHECKPOINT · CV PRIOR ONLY';
  pill.className = 'text-xs px-2.5 py-1 rounded-full border mono ' + (st.planner.trained
    ? 'bg-emerald-950/70 text-emerald-300 border-emerald-800' : 'bg-amber-950/70 text-amber-300 border-amber-700');
  document.getElementById('top-device').textContent = st.device.toUpperCase();

  const tog = document.getElementById('layer-toggles');
  LAYERS.forEach(([k, label]) => {
    const color = k === 'modes' ? COLORS.mode : COLORS[k];
    const el = document.createElement('label');
    el.className = 'flex items-center gap-1.5 cursor-pointer select-none';
    el.innerHTML = `<input type="checkbox" ${layerOn[k] ? 'checked' : ''} class="accent-cyan-400"><span class="swatch" style="background:${color}"></span>${label}`;
    el.querySelector('input').addEventListener('change', e => { layerOn[k] = e.target.checked; if (last) render(last); });
    tog.appendChild(el);
  });

  scenes = await getJSON('/api/scenes');
  const sel = document.getElementById('scene-select');
  scenes.forEach(s => {
    const o = document.createElement('option');
    o.value = s.name;
    o.textContent = `[${SPLIT_STYLE[s.split][0]}] ${s.name} · ${s.location} · ${s.num_pairs} frames`;
    sel.appendChild(o);
  });
  // Deep link: /?scene=scene-0061&step=12
  const params = new URLSearchParams(location.search);
  const start = scenes.find(s => s.name === params.get('scene'))
    || scenes.find(s => s.split === 'test') || scenes[0];
  sel.value = start.name;
  sel.addEventListener('change', e => loadScene(e.target.value));
  document.getElementById('slider').addEventListener('input', e => go(parseInt(e.target.value)));
  document.getElementById('btn-prev').addEventListener('click', () => go(cursor - 1));
  document.getElementById('btn-next').addEventListener('click', () => go(cursor + 1));
  document.getElementById('btn-play').addEventListener('click', togglePlay);
  window.addEventListener('resize', () => last && render(last));
  await loadScene(start.name, parseInt(params.get('step') || '0'));
}

async function loadScene(name, step = 0) {
  const s = scenes.find(x => x.name === name);
  const [label, cls] = SPLIT_STYLE[s.split];
  const badge = document.getElementById('split-badge');
  badge.textContent = label;
  badge.className = 'text-[11px] px-2 py-0.5 rounded-full border font-semibold uppercase mono ' + cls;
  document.getElementById('scene-desc').textContent = s.description;
  pairs = (await getJSON('/api/scene/' + encodeURIComponent(name))).pairs;
  const slider = document.getElementById('slider');
  slider.max = pairs.length - 1;
  await go(step);
}

async function go(i) {
  if (!pairs.length) return;
  cursor = Math.max(0, Math.min(pairs.length - 1, i));
  document.getElementById('slider').value = cursor;
  const data = await getJSON('/api/predict?pair=' + pairs[cursor].pair_idx);
  const img = document.getElementById('camera');
  await new Promise(res => { img.onload = res; img.onerror = res; img.src = data.image_url; });
  last = data;
  render(data);
}

async function togglePlay() {
  playing = !playing;
  const btn = document.getElementById('btn-play');
  btn.textContent = playing ? '❚❚ PAUSE' : '▶ REPLAY 2 Hz';
  while (playing) {
    const t0 = performance.now();
    if (cursor >= pairs.length - 1) { playing = false; btn.textContent = '▶ REPLAY 2 Hz'; break; }
    await go(cursor + 1);
    await new Promise(r => setTimeout(r, Math.max(0, 500 - (performance.now() - t0))));
  }
}

// ---------------------------------------------------------------- rendering
function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}

function polyline(ctx, pts, color, width, dash = [], alpha = 1) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.setLineDash(dash); ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.stroke(); ctx.restore();
}

function dots(ctx, pts, color, r, alpha = 1) {
  ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = color;
  pts.forEach(p => { ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 2 * Math.PI); ctx.fill(); });
  ctx.restore();
}

function render(d) {
  document.getElementById('frame-label').textContent =
    `frame ${d.frame_index + 1}/${d.num_frames} · t=${fmt(d.timestamp, 1)} s · step ${cursor + 1}/${pairs.length}`;
  document.getElementById('top-latency').textContent = `${fmt(d.latency.planner_ms, 1)} ms`;
  const c = d.control.first;
  document.getElementById('hud-speed').textContent = `${fmt(d.inputs.speed, 1)} m/s`;
  document.getElementById('hud-steer').textContent = `${c.steer >= 0 ? 'L' : 'R'} ${fmt(Math.abs(c.steer), 2)}`;
  document.getElementById('hud-thr').textContent = fmt(c.throttle, 2);
  document.getElementById('hud-brk').textContent = fmt(c.brake, 2);
  drawCamera(d); drawBEV(d); drawModes(d); drawControl(d); drawProfiles(d); drawCards(d);
}

function drawCamera(d) {
  const [ctx, w, h] = fitCanvas(document.getElementById('cam-canvas'));
  const sx = w / d.image_size[0], sy = h / d.image_size[1];
  const map = pts => pts.map(p => [p[0] * sx, p[1] * sy]);
  const cam = d.camera;
  if (layerOn.cv) polyline(ctx, map(cam.cv), COLORS.cv, 3, [8, 6], 0.9);
  if (layerOn.modes) cam.modes.forEach((m, k) => {
    if (k !== d.selected) polyline(ctx, map(m), COLORS.mode, 4, [], 0.25 + 0.7 * d.probs[k]);
  });
  if (layerOn.gt) polyline(ctx, map(cam.gt), COLORS.gt, 5, [], 0.95);
  if (layerOn.executed) polyline(ctx, map(cam.executed), COLORS.executed, 3, [4, 5], 0.95);
  if (layerOn.selected) {
    polyline(ctx, map(cam.modes[d.selected]), '#000', 9, [], 0.35);
    polyline(ctx, map(cam.modes[d.selected]), COLORS.selected, 6, [], 1);
  }
  const visible = cam.modes[d.selected].some(p => p[1] < d.image_size[1] && p[0] > 0 && p[0] < d.image_size[0]);
  if (!visible) {
    ctx.fillStyle = 'rgba(2,6,23,0.75)'; ctx.fillRect(w / 2 - 170, h - 34, 340, 24);
    ctx.fillStyle = '#FCD34D'; ctx.font = '11px JetBrains Mono, monospace'; ctx.textAlign = 'center';
    ctx.fillText('plan ends inside the camera blind zone — see BEV', w / 2, h - 18);
    ctx.textAlign = 'start';
  }
}

function drawBEV(d) {
  const [ctx, w, h] = fitCanvas(document.getElementById('bev'));
  // Fit the future; keep at most ~8 m of history in view so the 1.5 s plan stays legible
  const future = [[0, 0]].concat(d.gt, ...d.modes, d.cv_prior, d.control.executed);
  const xs = future.map(p => p[0]), ys = future.map(p => p[1]);
  const xMin = Math.min(-8, ...xs) - 1, xMax = Math.max(12, ...xs) + 3;
  const yHalf = Math.max(5, ...ys.map(Math.abs)) + 2;
  const scale = Math.min((h - 30) / (xMax - xMin), (w - 30) / (2 * yHalf));
  const cx = w / 2, cy = h - 15 - (0 - xMin) * scale;
  const S = p => [cx - p[1] * scale, cy - p[0] * scale];

  // grid every 5 m
  ctx.strokeStyle = 'rgba(148,163,184,0.08)'; ctx.lineWidth = 1;
  ctx.fillStyle = 'rgba(148,163,184,0.45)'; ctx.font = '10px JetBrains Mono, monospace';
  for (let x = Math.ceil(xMin / 5) * 5; x <= xMax; x += 5) {
    const [, py] = S([x, 0]); ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
    ctx.fillText(`${x} m`, 6, py - 3);
  }
  for (let y = -Math.floor(yHalf / 5) * 5; y <= yHalf; y += 5) {
    const [px] = S([0, y]); ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
  }

  const withOrigin = pts => [[0, 0]].concat(pts);
  dots(ctx, d.past.map(S), COLORS.past, 3);
  polyline(ctx, withOrigin(d.past.slice().reverse()).map(S), COLORS.past, 2, [], 0.7);
  if (layerOn.cv) polyline(ctx, withOrigin(d.cv_prior).map(S), COLORS.cv, 2, [6, 5]);
  if (layerOn.modes) d.modes.forEach((m, k) => {
    if (k === d.selected) return;
    polyline(ctx, withOrigin(m).map(S), COLORS.mode, 2.5, [], 0.2 + 0.75 * d.probs[k]);
    dots(ctx, m.map(S), COLORS.mode, 2.5, 0.2 + 0.75 * d.probs[k]);
  });
  if (layerOn.hindsight && d.hindsight) {
    polyline(ctx, d.hindsight.path.map(S), COLORS.hindsight, 2, [3, 4]);
    dots(ctx, [S(d.hindsight.path[d.hindsight.path.length - 1])], COLORS.hindsight, 4);
  }
  if (layerOn.gt) { polyline(ctx, withOrigin(d.gt).map(S), COLORS.gt, 3.5); dots(ctx, d.gt.map(S), COLORS.gt, 4); }
  if (layerOn.executed) polyline(ctx, d.control.executed.map(S), COLORS.executed, 2.5, [4, 4]);
  if (layerOn.selected) {
    const sel = d.modes[d.selected];
    polyline(ctx, withOrigin(sel).map(S), COLORS.selected, 4);
    dots(ctx, sel.map(S), COLORS.selected, 4.5);
    sel.forEach((p, i) => {
      const [px, py] = S(p); ctx.fillStyle = '#A5F3FC'; ctx.fillText(`${(i + 1) * d.dt}s`, px + 7, py + 3);
    });
  }
  const t = d.control.first.target_xy;
  if (layerOn.executed && (t[0] || t[1])) {
    const [tx, ty] = S(t); ctx.strokeStyle = COLORS.executed; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(tx, ty, 6, 0, 2 * Math.PI); ctx.stroke();
  }

  // ego box (≈4.1 m × 1.7 m, rear-axle origin)
  const corners = [[3.4, 0.85], [3.4, -0.85], [-0.7, -0.85], [-0.7, 0.85]].map(S);
  ctx.fillStyle = 'rgba(34,211,238,0.18)'; ctx.strokeStyle = '#22D3EE'; ctx.lineWidth = 1.5;
  ctx.beginPath(); corners.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
  ctx.closePath(); ctx.fill(); ctx.stroke();

  document.getElementById('hindsight-label').textContent = d.hindsight
    ? `plan from t−1.5 s missed current pose by ${fmt(d.hindsight.endpoint_error_m)} m` : '';
}

function drawModes(d) {
  const el = document.getElementById('modes');
  const order = d.probs.map((p, k) => k).sort((a, b) => d.probs[b] - d.probs[a]);
  el.innerHTML = order.map(k => {
    const p = d.probs[k], isSel = k === d.selected;
    const ade = d.modes[k].reduce((s, q, i) => s + Math.hypot(q[0] - d.gt[i][0], q[1] - d.gt[i][1]), 0) / d.gt.length;
    return `<div class="flex items-center gap-2 text-[11px] mono">
      <span class="w-10 ${isSel ? 'text-cyan-300 font-bold' : 'text-slate-400'}">${isSel ? '▶ ' : ''}m${k}</span>
      <div class="flex-1 h-2.5 bg-slate-800 rounded"><div class="h-full rounded" style="width:${(p * 100).toFixed(1)}%;background:${isSel ? COLORS.selected : COLORS.mode}"></div></div>
      <span class="w-12 text-right text-slate-300">${(p * 100).toFixed(1)}%</span>
      <span class="w-16 text-right text-slate-500">${ade.toFixed(2)} m</span>
    </div>`;
  }).join('') + `<div class="text-[10px] text-slate-500 mono mt-1">bar = confidence · right = ADE vs ground truth</div>`;
}

function bar(label, v, color, signed = false) {
  const pct = signed ? Math.abs(v) * 50 : v * 100;
  const left = signed ? (v >= 0 ? 50 - pct : 50) : 0;
  return `<div><div class="flex justify-between text-slate-400"><span>${label}</span><span class="text-slate-200">${fmt(v, 3)}</span></div>
    <div class="relative h-2 bg-slate-800 rounded mt-0.5">${signed ? '<div class="absolute left-1/2 top-0 h-full w-px bg-slate-500"></div>' : ''}
    <div class="absolute top-0 h-full rounded" style="left:${left}%;width:${pct}%;background:${color}"></div></div></div>`;
}

function drawControl(d) {
  const c = d.control.first;
  const err = d.control.tracking_error_m;
  document.getElementById('control').innerHTML =
    bar('steer (+ left)', c.steer, COLORS.selected, true) +
    bar('throttle', c.throttle, COLORS.gt) +
    bar('brake', c.brake, '#F43F5E') +
    `<div class="text-slate-400 mt-1">target speed <span class="text-slate-200">${fmt(c.target_speed)} m/s</span></div>
     <div class="text-slate-400">tracking err @1.5 s <span class="text-amber-300">${fmt(err[err.length - 1])} m</span></div>`;
}

function lineChart(id, series, unit) {
  const [ctx, w, h] = fitCanvas(document.getElementById(id));
  const pad = { l: 34, r: 8, t: 8, b: 18 };
  const xs = series.flatMap(s => s.x), ys = series.flatMap(s => s.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  const span = Math.max(y1 - y0, unit === 'deg' ? 4 : 1);
  y0 -= 0.15 * span; y1 = y0 + 1.3 * span;
  const X = x => pad.l + (x - x0) / (x1 - x0 || 1) * (w - pad.l - pad.r);
  const Y = y => h - pad.b - (y - y0) / (y1 - y0) * (h - pad.t - pad.b);
  ctx.fillStyle = 'rgba(148,163,184,0.6)'; ctx.font = '10px JetBrains Mono, monospace';
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  for (let k = 0; k <= 3; k++) {
    const v = y0 + (y1 - y0) * k / 3, py = Y(v);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.fillText(v.toFixed(1), 2, py + 3);
  }
  [...new Set(series[0].x)].forEach(t => ctx.fillText(`${t}s`, X(t) - 8, h - 4));
  series.forEach(s => {
    polyline(ctx, s.x.map((x, i) => [X(x), Y(s.y[i])]), s.color, 2, s.dash || []);
    if (s.dots) dots(ctx, s.x.map((x, i) => [X(x), Y(s.y[i])]), s.color, 3);
  });
}

function drawProfiles(d) {
  const p = d.profiles;
  const speed = [
    { x: p.t, y: p.gt_speed, color: COLORS.gt, dots: true },
    { x: p.t, y: p.pred_speed, color: COLORS.selected, dots: true },
    { x: p.t, y: p.exec_speed, color: COLORS.executed, dash: [4, 4] },
  ];
  if (d.velocity_probe) speed.push({ x: [0], y: [d.velocity_probe.speed], color: '#E879F9', dots: true });
  lineChart('chart-speed', speed, 'm/s');
  lineChart('chart-heading', [
    { x: p.t, y: p.gt_heading_deg, color: COLORS.gt, dots: true },
    { x: p.t, y: p.pred_heading_deg, color: COLORS.selected, dots: true },
  ], 'deg');
}

function card(label, value, sub, color) {
  return `<div class="bg-slate-950 border border-slate-800 p-3 rounded-xl">
    <div class="text-[10px] uppercase tracking-wider text-slate-400 mono">${label}</div>
    <div class="text-lg font-bold mono mt-0.5" style="color:${color}">${value}</div>
    <div class="text-[10px] text-slate-500 mono">${sub}</div></div>`;
}

function drawCards(d) {
  const m = d.metrics;
  const probe = d.velocity_probe;
  document.getElementById('cards').innerHTML =
    card('Top-1 ADE', `${fmt(m.ade)} m`, `FDE ${fmt(m.fde)} m`, COLORS.selected) +
    card(`Best-of-${d.modes.length} ADE`, `${fmt(m.min_ade)} m`, `FDE ${fmt(m.min_fde)} m`, COLORS.mode) +
    card('CV prior ADE', `${fmt(m.cv_ade)} m`, `FDE ${fmt(m.cv_fde)} m`, COLORS.cv) +
    card('Hindsight', d.hindsight ? `${fmt(d.hindsight.endpoint_error_m)} m` : '--', 'plan t−1.5 s → now', COLORS.hindsight) +
    card('Input v / ω', `${fmt(d.inputs.speed, 1)}`, `ω ${fmt(d.inputs.yaw_rate, 3)} rad/s`, '#E2E8F0') +
    card('Probe v / ω', probe ? fmt(probe.speed, 1) : '--', probe ? `ω ${fmt(probe.yaw_rate, 3)} rad/s` : 'no model', '#E879F9') +
    card('Planner', `${fmt(d.latency.planner_ms, 1)} ms`, 'predictor + decoder', '#C084FC') +
    card('Controller', `${fmt(d.latency.control_ms, 1)} ms`, '1.5 s preview @ 20 Hz', COLORS.executed);
}

init();
</script>
</body>
</html>
"""


def main():
    global DATASET, PLANNER
    parser = argparse.ArgumentParser(description="LatentDrive Planning Cockpit")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="LatentWorldModelV2 checkpoint (default: newest results/checkpoints/best_model*.pt)")
    parser.add_argument("--no-checkpoint", action="store_true", help="Run the constant-velocity prior only")
    parser.add_argument("--cache", type=str, default=os.path.join(_PROJECT_ROOT, "data", "tokens_144_cache_mini.pt"))
    parser.add_argument("--data_root", type=str, default=os.path.join(_PROJECT_ROOT, "data", "nuscenes_mini"))
    parser.add_argument("--version", type=str, default=None)
    args = parser.parse_args()

    version = args.version or ("v1.0-mini" if "mini" in args.data_root else "v1.0-trainval")
    ckpt = None if args.no_checkpoint else (args.checkpoint or default_checkpoint())

    print("[Cockpit] Loading token cache and nuScenes metadata...")
    DATASET = DemoDataset(args.cache, args.data_root, version)
    print(f"  {len(DATASET.pair_anchor)} pairs across {len(DATASET.scene_pairs)} scenes")
    PLANNER = LatentPlanner(ckpt, dt=DATASET.dt)
    print(f"  Planner: {PLANNER.info['label']} on {PLANNER.device}")
    if not PLANNER.info["trained"]:
        print("  WARNING: no checkpoint found; showing the constant-velocity prior only.")

    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), CockpitHandler)
    print(f"\n  LatentDrive Planning Cockpit → http://localhost:{args.port}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Cockpit] Shutting down.")
        httpd.server_close()


if __name__ == "__main__":
    main()
