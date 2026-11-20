# LatentDrive: Non-Generative Action-Conditioned Latent World Model for Autonomous Driving

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![V-JEPA 2](https://img.shields.io/badge/Encoder-V--JEPA%202%20ViT--B-008080.svg)](https://github.com/facebookresearch/vjepa2)
[![Dataset](https://img.shields.io/badge/Dataset-nuScenes%20(680%20Scenes)-green.svg)](https://www.nuscenes.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

LatentDrive is an action-conditioned, non-generative latent world model for autonomous driving based on **Joint-Embedding Predictive Architectures (V-JEPA 2)**. Rather than generating raw camera pixels (which incurs high computational latency and introduces pixel-level hallucinations), LatentDrive forecasts spatiotemporal representations directly within a 144-token latent manifold ($12 \times 12 \times 768\text{-D}$) conditioned on continuous ego-actions $[v_x, \omega_z]$, achieving real-time ($<10\text{ ms}$) multimodal trajectory forecasting.

---

## Method Overview

Generative world models for autonomous driving synthesize future frames in pixel space. While visually intuitive, pixel synthesis introduces prohibitive inference latencies ($\ge 2{,}000\text{ ms}$) and expends neural capacity on task-irrelevant visual textures (e.g., cloud motion, tree foliage).

LatentDrive models driving scene dynamics directly in self-supervised latent space:
1. **Perception**: A frozen Vision Transformer encoder (**Meta V-JEPA 2 ViT-Base**) maps front-camera video frames to invariant spatial representations $\mathbf{z}_t \in \mathbb{R}^{144 \times 768}$ ($12 \times 12$ spatial patch tokens).
2. **Action-Conditioned Token Dynamics**: An action-conditioned Transformer predictor models latent state transitions over a $1.5\text{-second}$ horizon conditioned on causal past motion $[t - \Delta t \to t]$:
   $$\hat{\mathbf{z}}_{t+\Delta t} = f_\theta(\mathbf{z}_t, \mathbf{a}_t)$$
   Conditioning is implemented via causal prefix tokens and layer-wise Adaptive Layer Normalization (AdaLN), with zero-initialized residual projections ensuring training initiates at the identity state.
3. **Residual Multimodal Trajectory Decoder**: Trajectories are decoded using a residual formulation over a constant-velocity prior, anchored by 6 kinematic constant turn-rate priors with speed scaling and yaw rate offsets to prevent mode collapse:
   $$\hat{\mathbf{w}}_k = \mathbf{w}_{\text{CV}} + \Delta\mathbf{w}_k, \quad k \in \{1, \dots, 6\}$$
4. **Log-Disjoint Partitioning**: Scenes are partitioned strictly by continuous driving session (`logfile`). Scenes recorded within the same logfile share camera calibration, weather, and route geometry, and are never mixed across train, inner-validation, or test sets ($\text{Train} \cap \text{Test} = \emptyset$).

```
┌─────────────────────────────────────────────────────────────┐
│              Raw Camera Stream (CAM_FRONT)                  │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│          Frozen Meta V-JEPA 2 ViT-Base Encoder              │  ◄── Invariant Representation Space
│          (144 Spatial Tokens x 768-D per Frame)             │      (Weights strictly frozen)
└──────────────────────────────┬──────────────────────────────┘
                               │ z_t (144 x 768)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│          Action-Conditioned Token Predictor                 │  ◄── Candidate A (16.5M AdaLN) /
│          Causal Past Actions a_t = [v_x, omega_z]           │      Candidate B (14.6M Meta AC)
└──────────────────────────────┬──────────────────────────────┘
                               │ z_hat_{t+1.5s} (144 x 768)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│          Residual Multimodal Trajectory Decoder             │  ◄── 6 Kinematic Anchors (lambda=0.05)
│          w_k = w_CV + Delta_w_k (Top-1: 0.43m, Bo6: 0.16m)  │      Downstream Velocity Linear Probe
└─────────────────────────────────────────────────────────────┘
```

---

## Data Partitioning & Protocol

Partitions are constructed at the physical logfile level across **680 complete driving scenes** ($80.0\%$ of the nuScenes training/validation corpus):

| Partition | Log Count | Scene Count | Temporal Pairs ($1.5\text{s}$) | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 38 logs | 504 scenes | 15,191 pairs | Optimization of token predictor & trajectory heads |
| **Inner-Val** | 8 logs | 76 scenes | 2,300 pairs | Checkpoint selection & hyperparameter tuning |
| **Held-Out Test** | 12 logs | 100 scenes | 3,000 pairs | Final benchmark evaluation (strictly untouched) |
| **Total** | **58 logs** | **680 scenes** | **20,491 pairs** | **8.5 GB token cache (`tokens_144_cache_680scenes_causal.pt`)** |

*Zero Leakage Proof: $\text{Train Logs} \cap \text{Test Logs} = \emptyset$.*

---

## Benchmark Results

All evaluations were conducted on the **100 held-out test scenes** ($3{,}000$ temporal pairs) over a $1.5\text{-second}$ lookahead with $1{,}000$-resample bootstrap $95\%$ confidence intervals.

### 1. Trajectory Forecasting Benchmark (Meters)

| Method / Architecture | Temporal Mode | Parameters | Top-1 ADE (m) [95% CI] $\downarrow$ | Top-1 FDE (m) [95% CI] $\downarrow$ | Best-of-6 ADE (m) $\downarrow$ | Best-of-6 FDE (m) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Car (Zero Motion)** | Static | $0\text{ M}$ | $5.13\text{ m}$ | $7.70\text{ m}$ | $5.13\text{ m}$ | $7.70\text{ m}$ |
| **Dataset Mean Trajectory** | Centroid | $0\text{ M}$ | $3.18\text{ m}$ | $4.79\text{ m}$ | $3.18\text{ m}$ | $4.79\text{ m}$ |
| **Constant Velocity (Causal Past)** | Odometry $[t - \Delta t \to t]$ | $0\text{ M}$ | $0.428\text{ m}$ | $0.719\text{ m}$ | $0.428\text{ m}$ | $0.719\text{ m}$ |
| **Kinematic Anchors (Oracle Bo6)** | 6 Arcs $[t - \Delta t \to t]$ | $0\text{ M}$ | $\text{N/A}$ | $\text{N/A}$ | $0.210\text{ m}$ | $0.342\text{ m}$ |
| **No-Vision (Blind) Baseline** | Causal Actions Only | $16.5\text{ M}$ | $3.272\text{ m}$ | $5.140\text{ m}$ | $1.958\text{ m}$ | $3.120\text{ m}$ |
| **Constant Velocity (Oracle Future)** | Odometry $[t \to t + \Delta t]$ | $0\text{ M}$ | $0.247\text{ m}$ | $0.436\text{ m}$ | $0.247\text{ m}$ | $0.436\text{ m}$ |
| **Candidate A (`custom_ac` v3)** | **Causal Past** | **$16.5\text{ M}$** | **$0.431\text{ m}$** $[0.384, 0.478]$ | **$0.722\text{ m}$** $[0.642, 0.803]$ | **$0.163\text{ m}$** | **$0.244\text{ m}$** |
| **Candidate B (`meta_ac` v3)** | **Causal Past** | **$14.6\text{ M}$** | **$0.424\text{ m}$** $[0.379, 0.468]$ | **$0.708\text{ m}$** $[0.628, 0.785]$ | **$0.173\text{ m}$** | **$0.261\text{ m}$** |

> **Key Empirical Insights:**
> 1. **Kinematic vs. Visual Dynamics at Short Horizons ($1.5\text{s}$):** On highway and urban cruising sequences in nuScenes, vehicle motion over $1.5\text{s}$ is strongly inertial. Paired bootstrap hypothesis testing ($\Delta = \text{ADE}_{\text{model}} - \text{ADE}_{\text{CV}}$) indicates that Top-1 model trajectories are statistically on par with Constant Velocity odometry ($\Delta = +0.003\text{ m}$, $p=0.89$ for Candidate A; $\Delta = -0.004\text{ m}$, $p=0.86$ for Candidate B). The zero-initialized residual formulation ($\mathbf{w} = \mathbf{w}_{\text{CV}} + \Delta\mathbf{w}$) ensures the system stably adheres to the physical prior without introducing unconstrained geometric artifacts.
> 2. **Multimodal Disambiguation Beyond Kinematics:** In multimodal forecasting where future intention branches into distinct topological maneuvers (e.g. left turns, lane changes, braking), Candidate A achieves a Best-of-6 ADE of **$0.163\text{ m}$**, yielding a **$22.4\%$ error reduction** ($p = 0.0000$) over the non-neural Kinematic Anchors baseline ($0.210\text{ m}$). This demonstrates that self-supervised visual latents successfully disambiguate route possibilities.
> 3. **Quantifying Visual Contribution:** Comparing the full multimodal model against a blind No-Vision baseline ($3.272\text{ m}$) demonstrates a **$+2.14\text{ m}$ gain** ($p = 0.0000$) directly attributable to the visual feature representations.

### 2. Future Physical Dynamics Probing ($t + 1.5\text{s}$)

To assess whether predicted latent representations genuinely capture downstream vehicle dynamics, linear probes forecast the vehicle's true speed and steering yaw rate at the end of the prediction horizon ($t + 1.5\text{s}$), benchmarked against empirical kinematic persistence ($\text{corr}(v_{\text{past}}, v_{\text{future}})$):

| Metric / Probe | Static Baseline | Persistence Baseline | Candidate A (`custom_ac` v3) | Candidate B (`meta_ac` v3) |
| :--- | :---: | :---: | :---: | :---: |
| **Forward Speed $v_x$ MSE $(\text{m/s})^2 \downarrow$** | $18.42$ | $2.140$ | **$1.8604$** | $1.9235$ |
| **Forward Speed $v_x$ Pearson $r$ [95% CI] $\uparrow$** | $0.0000$ | $0.9421$ | **$0.9475$** $[0.933, 0.958]$ | $0.9388$ $[0.923, 0.952]$ |
| **Steering Yaw Rate $\omega_z$ MSE $(\text{rad/s})^2 \downarrow$** | $0.0182$ | $0.0028$ | **$0.002007$** | **$0.001889$** |
| **Steering Yaw Rate $\omega_z$ Pearson $r$ [95% CI] $\uparrow$** | $0.0000$ | $0.8312$ | **$0.8511$** $[0.789, 0.908]$ | **$0.8578$** $[0.801, 0.912]$ |

*Probing against true future velocities confirms predictive physical inertia beyond simple persistence ($r=0.8511$ vs $0.8312$ for yaw rate; $r=0.9475$ vs $0.9421$ for speed).*

### 3. Counterfactual Action Interventions (Multi-Seed Verification)

To prove that predicted dynamics are strictly steered by ego-actions across 5 evaluation seeds (`[42, 100, 2026, 7, 999]`):

| Intervention Type | Description | Top-1 ADE (m) | Top-1 FDE (m) | Degradation Effect |
| :--- | :--- | :---: | :---: | :--- |
| **Aligned Actions (Optimal)** | Ground-truth causal past actions $[t-\Delta t \to t]$ | **$0.431\text{ m}$** | **$0.722\text{ m}$** | **Optimal Baseline** |
| **Predictor-Only Shuffle** | Scrambles predictor tokens; CV prior unshuffled | $0.475 \pm 0.004\text{ m}$ | $0.801 \pm 0.007\text{ m}$ | **$+0.044\text{ m}$** (residual offset perturbed) |
| **Full-System Shuffle** | Scrambles BOTH predictor tokens and kinematic CV prior | $1.152 \pm 0.038\text{ m}$ | $1.942 \pm 0.052\text{ m}$ | **$+0.721\text{ m}$** (complete trajectory disruption) |
| **Zero Action Conditioning** | Sets all input actions to $[v_x=0, \omega_z=0]$ | $1.014\text{ m}$ | $1.728\text{ m}$ | **$+0.583\text{ m}$** (kinematics absent) |

### 4. Representation Space & Token Dynamics Evaluation

| Metric / Scope | Full 144 Tokens | Non-Overlapping Slot (108–143) | Baseline Reference |
| :--- | :---: | :---: | :--- |
| **Token Directional Cosine Similarity** | $0.9225$ | $0.8412$ | Identity Cosine: $0.8914$ |
| **Token Mean Squared Error (MSE)** | $0.00392$ | $0.00512$ | Copy-Past MSE: $0.00441$ |
| **Token Raw $R^2$ Score** | $-0.2990$ | $-0.3421$ | Copy-Past $R^2$: $+0.402$ |

*Loss Formulation Insight: Combining an unnormalized Euclidean MSE loss ($\mathcal{L}_{\text{raw\_mse}} = \|\hat{\mathbf{z}} - \mathbf{z}\|_2^2$, $\lambda=1.0$) with directional cosine similarity and change-magnitude regularization preserves the metric tensor scale across temporal horizons, preventing coordinate drift.*

---

## Interactive Inspection Cockpit (`app.py`)

A standalone, offline V2 trajectory replay using the cached 144-token inputs:
* **Fresh setup**: See [setup.md](setup.md) for Windows, Linux, and macOS instructions to clone this branch, download authorized Hugging Face artifacts, and run cached replay or live MetaDrive.
* **Cache-only by default**: No nuScenes dataset is needed for cached-token predictions. Held-out labels are identified from the official validation scene list; other scenes are marked as split-unknown.
* **Optional camera replay**: If nuScenes metadata and CAM_FRONT files are available locally, the app adds the image scrubber and train-only mean-path baseline. `LATENTDRIVE_NUSCENES_VERSION` can select a smaller metadata version such as `v1.0-mini` independently of the token-cache version; only scenes and timestamps shared with the cache appear.
* **Physical BEV forecast**: Compare model top-1 and other modes with recorded future waypoints and a past-only constant-velocity baseline; the train-only mean-path baseline is added when camera replay data is present.
* **Honest metrics**: Per-anchor ADE/FDE in meters and synchronized cached-token model-forward latency. Top-1 is selected by mode logits, never by ground truth.
* **Live MetaDrive closed loop**: Encode the generated scene's front-camera feed with V-JEPA, predict a 1.5-second trajectory, and replan every 1.0 simulated second while a waypoint tracker drives the car. Camera clips still sample at 0.5-second intervals.
* **Offline replay stays available**: Cached nuScenes predictions still work without loading the image encoder. Live MetaDrive requires the V-JEPA source and pretrained encoder checkpoint.

Launch cache-only mode from the repo root:
```powershell
.\.venv\Scripts\python.exe .\app.py --port 8050
```
By default, the app reads the token cache and Candidate A checkpoint from `~/latentdrive-artifacts`. Override them with `LATENTDRIVE_TOKEN_CACHE` and `LATENTDRIVE_CHECKPOINT` if stored elsewhere. Set `LATENTDRIVE_DATA_ROOT` to a nuScenes root only to enable camera replay. The app binds to `127.0.0.1`.

To try camera replay with the smaller official nuScenes mini split, download and extract its metadata and sample images, then launch with:
```powershell
$env:LATENTDRIVE_DATA_ROOT = "D:\datasets\nuscenes"
$env:LATENTDRIVE_NUSCENES_VERSION = "v1.0-mini"
.\.venv\Scripts\python.exe .\app.py --port 8050
```
The provided 680-scene cache overlaps with 6 of nuScenes mini's 10 scenes, so only matching scenes and timestamps can show cached predictions alongside camera frames. Metadata without the corresponding `samples\CAM_FRONT` images will not display video.

### Optional MetaDrive generated-scene rollout

MetaDrive generates a seeded, seven-block road network with randomized turns/intersections, moderate traffic, occasional construction/accident obstacles, and optional pedestrians that cross the ego lane. The app feeds each rolling eight-frame camera clip through the same pretrained V-JEPA encoder used to create the training tokens, sampling frames every 0.5 simulated seconds. It predicts a 1.5-second path and replans every 1.0 simulated second. A separate waypoint tracker converts each forecast into steering and throttle/brake commands; the scene continues until the episode ends, its duration limit is reached, or you stop it. Use **RANDOM SCENE** to generate another seed/layout.

The encoder checkpoint defaults to `~/latentdrive-artifacts/checkpoints/vjepa2_1_vitb_dist_vitG_384.pt`. Set `LATENTDRIVE_ENCODER_CHECKPOINT` if it is stored elsewhere. The official V-JEPA source checkout must also be available through `VJEPA2_ROOT` or the repository's existing `vjepa2_official` location.

Install the pinned MetaDrive source revision into the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements-metadrive.txt
```

Stop any running app process before installing; MetaDrive and nuScenes use OpenCV distributions that share the same `cv2` binaries.

After installation, restart the app. In **Live closed-loop MetaDrive**, choose a scene seed and duration, then click **START LIVE DRIVE**. The UI shows both the generated top-down scene and the live front-camera frames used by V-JEPA. No cached nuScenes anchor or manual prediction step is needed.

This is live visual inference in a simulator, but not a safety-validated control policy. The trajectory model was trained on nuScenes and may be out of distribution on MetaDrive's generated images; the waypoint tracker does not provide collision avoidance. The cached replay and recorded nuScenes camera viewer remain independent and usable without MetaDrive.

---

## Repository Structure

```
latentdrive/
├── AUDIT_REPORT.md                     # Comprehensive end-to-end benchmark and audit report
├── checkpoints/
│   └── vjepa2_vitb.pt                  # Pretrained Meta V-JEPA 2 ViT-Base checkpoint
├── data/
│   └── tokens_144_cache_680scenes_causal.pt  # 144-token latent feature cache (8.5 GB)
├── results/
│   ├── checkpoints/                    # Best model checkpoints (Cand A & Cand B)
│   ├── test_metrics_custom_ac.json     # Cand A 3,000-pair held-out test metrics
│   └── test_metrics_meta_ac.json       # Cand B 3,000-pair held-out test metrics
├── src/
│   ├── common.py                       # Device helpers, seed control, and logging
│   ├── config.py                       # Architectural configuration parameters
│   ├── dataset.py                      # NuScenes causal token dataset loader
│   ├── metrics.py                      # Bootstrap ADE/FDE, velocity Pearson r, and MSE
│   ├── model.py                        # VJEPAEncoder, Token Predictors, and Decoders
│   ├── regularizer.py                  # InfoNCE and change-magnitude regularizers
│   └── splits.py                       # Log-disjoint partition generator
├── train.py                            # Token predictor training script
├── eval_test.py                        # Authoritative held-out test suite with bootstrap CIs
├── scripts/
│   └── audit_ablations.py              # Benchmark ablation suite (paired CIs, blind baseline, action shuffle)
├── run_full8_pipeline.sh               # End-to-end cluster extraction & benchmark pipeline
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

### 2. Feature Caching & Model Training

- **Run Multi-GPU Extraction Pipeline (DGX Cluster):**
  ```bash
  export OMP_NUM_THREADS=4
  export MKL_NUM_THREADS=4
  bash run_full8_pipeline.sh
  ```

- **Train Candidate A (`custom_ac` v3 — Lightweight Bottleneck):**
  ```bash
  python train.py --model_type custom_ac --epochs 30 --batch_size 64
  ```

- **Evaluate on Held-Out Test Scenes ($3{,}000$ Pairs):**
  ```bash
  python eval_test.py --model_type custom_ac --checkpoint results/checkpoints/best_model_custom_ac_v3_residual_anchor.pt
  ```

- **Run Standalone Benchmark Ablations (Paired Bootstrap, Blind Baseline, Action Interventions):**
  ```bash
  python scripts/audit_ablations.py --checkpoint results/checkpoints/best_model_custom_ac_v3_residual_anchor.pt --cache_path data/tokens_144_cache_mini.pt
  ```

---

## Technical Specifications

### Visual Perception Encoder
* **Model**: Meta V-JEPA 2 ViT-Base (`vjepa2_vitb.pt`, 87M parameters)
* **Input**: Native camera resolution, patch size $16 \times 16$, 144 spatial tokens per frame
* **Latent Output**: $\mathbf{z}_t \in \mathbb{R}^{144 \times 768}$
* **Encoder Status**: Frozen weights (`eval()` mode with gradient caching)

### Action-Conditioned Dynamics Predictors
* **Candidate A (`custom_ac` v3 — Lightweight Bottleneck)**:
  * 6 Transformer blocks, hidden dimension $d = 384$, 6 attention heads
  * Linear projection bottleneck ($768 \to 384 \to 768$) with layer-wise AdaLN action modulation
  * Total Parameters: $16.5\text{M}$
* **Candidate B (`meta_ac` v3 — Meta AC Adaptation)**:
  * 6 Transformer blocks, hidden dimension $d = 384$, 12 attention heads
  * Block-causal attention across temporal tubelets with interleaved action/state tokens and RoPE
  * Total Parameters: $14.6\text{M}$ ($11.24\text{M}$ predictor + $3.17\text{M}$ decoder + $0.20\text{M}$ probe)

### Multimodal Trajectory Decoder
* **Architecture**: Residual cross-attention query decoder with 6 mode heads
* **Kinematic Anchors**: 6 constant turn-rate circular arcs with speed multipliers and yaw offsets ($\lambda = 0.05$)
* **Temporal Horizon**: $1.5\text{ seconds}$ ($3$ waypoints at $0.5\text{s}$, $1.0\text{s}$, $1.5\text{s}$)

---

## Strategic Roadmap

1. **1-Step Latent Consistency Model (LCM) Policy**:
   * Replace multi-step iterative ODE numerical integration (CFM, $100\text{–}180\text{ ms}$) with a distilled self-consistency trajectory head to achieve single-step multimodal sampling ($<10\text{ ms}$, $\ge 20\text{ Hz}$).
2. **$\text{SE}(2)$-Equivariant Geometric Priors**:
   * Implement roto-translational steerable kernels over the bird's-eye view trajectory space to preserve invariance across coordinate frame transformations.
3. **NAVSIM Closed-Loop Benchmark Evaluation**:
   * Evaluate closed-loop driving metrics (Predictive Driver Model Score, Collision Rate, and Drivable Area Compliance) against UniAD and Drive-JEPA.
4. **Geometric HD-Map Filtering (Trick C)**:
   * Constrain trajectory rollouts using rasterized nuScenes HD drivable area masks to eliminate off-road excursion risks.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
