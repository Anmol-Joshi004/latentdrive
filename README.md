# LatentDrive: Non-Generative Latent Future World Model for Autonomous Driving

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![V-JEPA 2](https://img.shields.io/badge/Encoder-V--JEPA%202.1%20ViT--B-008080.svg)](https://github.com/facebookresearch/vjepa2)
[![Dataset](https://img.shields.io/badge/Dataset-nuScenes-green.svg)](https://www.nuscenes.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

LatentDrive is a self-supervised, non-generative latent world model for autonomous driving based on **Joint-Embedding Predictive Architectures (V-JEPA 2)**. Rather than generating raw camera pixels (which expends capacity on high-frequency entropy such as clouds, foliage, and surface textures), LatentDrive forecasts future driving scene evolutions directly within a continuous 768-dimensional invariant latent representation space.

---

## Method Overview

Generative world models for autonomous driving synthesize future frames in pixel space. While visually intuitive, pixel synthesis introduces inference latency and forces neural networks to model driving-irrelevant visual details.

LatentDrive models driving scene dynamics directly in latent space:
1. **Perception**: A frozen Vision Transformer encoder (**Meta V-JEPA 2.1 ViT-Base**, distilled from ViT-Giant) maps video sequences to invariant representations $z_t \in \mathbb{R}^{768}$ at native $384 \times 384$ resolution (2,304 spatio-temporal tokens per 8-frame clip).
2. **Residual Dynamics**: Rather than predicting future latent vectors from scratch, the **Residual LatentPredictor** forecasts residual motion displacements:
   $$\hat{z}_{t+1} = z_t + \Delta(z_t)$$
   The final linear projection layer is zero-initialized ($\mathbf{W} = \mathbf{0}, \mathbf{b} = \mathbf{0}$), ensuring training initiates exactly at the Copy-the-Past baseline and learns true dynamic updates monotonically.
3. **Log-Disjoint Partitioning**: Scenes are partitioned strictly by continuous driving session (`logfile`). Scenes recorded within the same logfile share camera mounting, weather, and road lighting, and are never mixed across train, inner-validation, or test sets.

```
┌───────────────────────────────────────────────┐
│       Raw Camera Stream (CAM_FRONT)           │
└───────────────────────┬───────────────────────┘
                        │
                        ▼
┌───────────────────────────────────────────────┐
│     Frozen V-JEPA 2.1 ViT-Base Encoder        │  ◄── Invariant Representation Space
│     (384x384, 8 frames, 2304 tokens, 768-D)   │      (Weights strictly frozen)
└───────────────────────┬───────────────────────┘
                        │ z_past
                        ▼
┌───────────────────────────────────────────────┐
│      Residual LatentPredictor Transformer     │  ◄── 3-Layer Transformer (8 heads, 512-D)
│        Δz = Predictor(z_past, context)        │      Zero-Initialized Output Projection
└───────────────────────┬───────────────────────┘
                        │ z_pred = z_past + Δz
                        ▼
┌───────────────────────────────────────────────┐
│       Downstream Physical Ego-Pose Probe      │  ◄── Metric Physical Trajectory Decoding
│     [Δx_longitudinal, Δy_lateral] (meters)    │      (Benchmarked vs Constant-Velocity)
└───────────────────────────────────────────────┘
```

---

## Data Partitioning & Protocol

To eliminate data leakage between train, validation, and evaluation splits, partitions are constructed at the physical logfile level:

| Split | Role | nuScenes Mini | nuScenes TrainVal |
| :--- | :--- | :---: | :---: |
| **Train** | Gradient updates for dynamic residual predictor | 7 scenes (5 logs) | Scaled by available logs |
| **Inner-Val** | Checkpoint selection & hyperparameter tuning | 1 scene (`scene-0796`, 1 log) | Log-disjoint subset |
| **Held-Out Test** | Official validation scenes (untouched until final eval) | 2 scenes (`scene-0103`, `scene-0916`, 2 logs) | Official val scenes |

*Temporal sampling rate: Dense sensor sweeps ($\Delta t \approx 0.0843\text{ s}$, 8-frame lookahead $= 0.67\text{ s}$ per step).*

---

## Benchmark Results

### 1. Held-Out One-Shot Test Set Evaluation (`eval_test.py`)

Evaluated on official held-out test scenes ($N = 220$ pairs) using the checkpoint selected by inner-validation:

| Method | MSE Loss $\downarrow$ | Raw Cosine $\uparrow$ | Centered $\rho$ (Pearson) $\uparrow$ | Test $R^2$ $\uparrow$ | Relative L2 $\downarrow$ | Effective Rank $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Predict-the-Mean (Centroid)** | $0.0457$ | $0.9706$ | $0.0000$ | $0.0000$ | $0.2400$ | $1.3$ |
| **Copy-the-Past (Static car)** | $0.0162$ | $0.9897$ | $0.8260$ | $+0.6465$ | $0.1403$ | $86.4$ |
| **LatentPredictor (Ours)** | **$0.0169$** | **$0.9892$** | **$0.8121$** | **$+0.6298$** | **$0.1442$** | **$88.2$** |

### 2. Downstream Metric Physical Ego-Pose Decoding (`eval_probe_pose.py`)

Decodes metric forward and lateral vehicle displacement ($[\Delta x_{\text{long}}, \Delta y_{\text{lat}}]$ in meters) directly from latent vision representations:

| Method / Representation | FDE (meters) $\downarrow$ | Forward Error $\downarrow$ | Lateral Drift $\downarrow$ | Pearson Correlation ($r$) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **Static Baseline (Zero Motion)** | $3.59\text{ m}$ | $3.58\text{ m}$ | $0.12\text{ m}$ | N/A |
| **Mean-Trajectory Baseline** | $1.10\text{ m}$ | $1.07\text{ m}$ | $0.12\text{ m}$ | $0.0000$ |
| **Constant-Velocity (Ego Odometry)** | $0.63\text{ m}$ | $0.54\text{ m}$ | $0.17\text{ m}$ | $0.9304$ |
| **True $z_{\text{future}}$ (Feature Upper Bound)** | $1.08\text{ m}$ | $1.06\text{ m}$ | $0.11\text{ m}$ | $0.4597$ |
| **Past $z_{\text{past}}$ (Feature Baseline)** | $1.10\text{ m}$ | $1.08\text{ m}$ | $0.11\text{ m}$ | $0.4585$ |
| **LatentPredictor Linear Probe (Ours)** | **$1.09\text{ m}$** | **$1.08\text{ m}$** | **$0.11\text{ m}$ ($11\text{ cm}$)** | **$0.4544$** |
| **LatentPredictor 2-Layer MLP Probe** | **$1.25\text{ m}$** | **$1.21\text{ m}$** | **$0.17\text{ m}$** | **$0.4703$** |

### 3. Scientific Reality Verification (`test_reality.py`)

| Test | Objective | Measured | Threshold | Result |
| :--- | :--- | :---: | :---: | :---: |
| **1. Within-Scene Circular Shift** | Measures temporal synchronization against phase shifts | $\Delta \rho = +0.1891$ | $\ge +0.1000$ | **PASS** |
| **2. Effective Rank Non-Collapse** | Verifies dimensional non-collapse ($e^{H(p)}$) | $88.23$ / $768.0$ | $\ge 40.0$ | **PASS** |
| **3. Static Zero-Motion Continuity** | Assesses temporal consistency on frozen inputs | $0.9996$ cosine | $\ge 0.9000$ | **PASS** |
| **4. Dynamic Physical Motion Probe** | GroupKFold cross-log motion classifier | $1.0000$ accuracy | $\ge 0.5500$ | **PASS** |

### 4. Multi-Step Autoregressive Horizon Rollouts (`benchmark_rollout.py`)

Recursive autoregressive rollout over multi-step horizons ($h=1$ to $4$ steps, $\Delta t = 0.67\text{ s}$ per step):

| Horizon Step | Lookahead | Evaluation Points ($N$) | Model Centered $\rho$ | Copy Centered $\rho$ | Model $R^2$ | Copy $R^2$ | Rel L2 Error |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$t+1$** | $0.67\text{ s}$ | 221 | **$0.9117$** | $0.9175$ | **$0.8204$** | $0.8282$ | $0.1324$ |
| **$t+2$** | $1.35\text{ s}$ | 213 | **$0.8387$** | $0.8538$ | **$0.6755$** | $0.6952$ | $0.1780$ |
| **$t+3$** | $2.02\text{ s}$ | 205 | **$0.7836$** | $0.8089$ | **$0.5658$** | $0.6005$ | $0.2056$ |
| **$t+4$** | $2.70\text{ s}$ | 197 | **$0.7336$** | $0.7659$ | **$0.4619$** | $0.5065$ | $0.2281$ |

---

## Interactive Inspection Cockpit (`app.py`)

A standalone web application for model inspection:
* **Camera Scrubber**: Browse front-camera video frames with nuScenes metadata and log-disjoint split indicators.
* **Synchronized Telemetry**: Measures device-synchronized predictor latency using `torch.mps.synchronize()` / `torch.cuda.synchronize()`.
* **2D PCA Manifold Projection**: Tracks predicted vs ground-truth latent trajectories in representation space.
* **Security & Offline Hardening**: Binds strictly to `127.0.0.1`, validates against path traversal attacks, and includes system font fallbacks.

Launch the interface:
```bash
python app.py --port 8050
```
Then navigate to `http://127.0.0.1:8050`.

---

## Repository Structure

```
latentdrive/
├── checkpoints/
│   └── vjepa2_1_vitb_dist_vitG_384.pt  # Meta V-JEPA 2.1 checkpoint (1.5 GB)
├── data/
│   ├── nuscenes_mini/                  # NuScenes dataset files
│   └── latents_pretrained_cache.pt     # Cached 384x384 latent features with provenance metadata
├── results/
│   ├── checkpoints/                    # best_model.pt (residual predictor checkpoint)
│   ├── test_metrics.json               # One-shot test evaluation output with git/checkpoint hash
│   ├── pose_probe_trajectory.png       # Physical ego-pose decoding plot
│   ├── rollout_horizon_curve.png       # Multi-step autoregressive rollout curves
│   └── training_curves.png             # Training convergence figures
├── src/
│   ├── common.py                       # Device helpers, seed control, cache validator
│   ├── dataset.py                      # NuScenes loader with sweep traversal and boundary checks
│   ├── model.py                        # VJEPAEncoder & Residual LatentPredictor
│   ├── regularizer.py                  # VICReg variance/covariance regularizer
│   ├── splits.py                       # Log-disjoint partition generator
│   └── metrics.py                      # Centered cosine, R^2, effective rank, NLE
├── train.py                            # Model training with log-disjoint validation
├── train_flow.py                       # Flow matching path head training (WA-JEPA action stream)
├── eval_test.py                        # Strictly one-shot test set evaluation
├── eval_flow.py                        # One-shot multi-seed test evaluation of the flow path head
├── test_flow.py                        # Unit tests for the flow path head
├── eval_probe_pose.py                  # Downstream metric ego-pose decoder probe
├── benchmark_baselines.py              # Log-disjoint baseline comparison suite
├── benchmark_rollout.py                # Multi-step autoregressive horizon benchmark
├── test_reality.py                     # 4-test scientific reality verification suite
├── profile_hardware.py                 # Latency, throughput, and memory profiler
├── sbatch_train.sh                     # Slurm submission script for GPU clusters
├── scripts/
│   └── transfer_to_dgx.sh              # Dataset transfer script
├── requirements.txt                    # Pinned package dependencies
└── README.md
```

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/Anmol-Joshi004/latentdrive.git
cd latentdrive

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Checkpoints & Data

1. Place Meta's pretrained V-JEPA 2.1 ViT-Base checkpoint into `checkpoints/`:
   `checkpoints/vjepa2_1_vitb_dist_vitG_384.pt`
2. Place nuScenes data into `data/nuscenes_mini/` (or your preferred storage path).

### 3. Training & Evaluation

- **Train the Residual Predictor:**
  ```bash
  python train.py --epochs 10 --batch_size 16
  ```

- **Evaluate on Held-Out Test Scenes:**
  ```bash
  python eval_test.py
  ```

- **Evaluate Downstream Metric Pose Decoding:**
  ```bash
  python eval_probe_pose.py
  ```

- **Run Reality Verification Tests:**
  ```bash
  python test_reality.py
  ```

- **Run Multi-Step Rollout Benchmark:**
  ```bash
  python benchmark_rollout.py
  ```

- **Submit Cluster Job (Slurm):**
  ```bash
  sbatch sbatch_train.sh
  ```

### 4. Flow Matching Path Head (WA-JEPA action stream, path only)

Generates multiple candidate 1.5 s ego paths from the cached past tokens via conditional flow matching
([WA-JEPA](https://arxiv.org/abs/2608.20974), Eq. 11–16), using the V2 token cache from `scripts/extract_tokens_255.py`.

* **Condition**: `tokens_past` only (`ego_speed` / `ego_yaw_rate` are derived from the 0.5 s future pose and would leak the target).
* **Target**: per-step standardized waypoints $Y$ at 0.5 s, 1.0 s, 1.5 s; noisy path $Y_t = (1-t)\epsilon + tY$.
* **Head** (`src/flow.py`): small MMDiT (joint attention over scene and path tokens, adaLN-zero on flow time + pooled scene) predicting the clean path; MSE loss.
* **Inference**: 4 Euler steps on $v = (\hat{Y} - Y_t)/(1-t)$ from independent noise draws → K candidates; top-1 is the candidate medoid.

```bash
python train_flow.py --token_cache_path data/tokens_144_cache_mini.pt --epochs 60
python eval_flow.py  --token_cache_path data/tokens_144_cache_mini.pt --plot results/flow_candidates.png
python test_flow.py  # unit tests, no data required
```

---

## Technical Specifications

### Visual Perception Encoder
* **Architecture**: Meta V-JEPA 2.1 ViT-Base (`vjepa2_1_vitb_dist_vitG_384.pt`, 87M parameters)
* **Input**: $384 \times 384 \times 3$, 8 frames per clip ($\Delta t \approx 0.0843\text{ s}$)
* **Patch Size**: $16 \times 16 \times 2$ (2,304 spatio-temporal tokens per clip)
* **Embedding Dimension**: 768
* **Status**: Strictly frozen (`eval()` mode with `torch.no_grad()`)

### Residual Dynamics Predictor
* **Architecture**: 3-layer TransformerEncoder (Pre-LN, 8 attention heads, 512 hidden dimension)
* **Output Projection**: Zero-initialized linear layer ($\hat{z} = z_{\text{anchor}} + \Delta z$)
* **Trainable Parameters**: 10.2M
* **Optimization**: AdamW, Cosine Annealing, MSE loss

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
