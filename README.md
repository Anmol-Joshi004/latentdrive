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
3. **Residual Multimodal Trajectory Decoder**: Trajectories are decoded using a residual formulation over a constant-velocity prior, anchored by 6 kinematic bicycle priors to prevent mode collapse:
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
│          Causal Past Actions a_t = [v_x, omega_z]           │      Candidate B (49.8M Meta AC)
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
| **Constant Velocity (Oracle Future)** | Odometry $[t \to t + \Delta t]$ | $0\text{ M}$ | $0.247\text{ m}$ | $0.436\text{ m}$ | $0.247\text{ m}$ | $0.436\text{ m}$ |
| **Candidate A (`custom_ac` v3)** | **Causal Past** | **$16.5\text{ M}$** | **$0.431\text{ m}$** $[0.384, 0.478]$ | **$0.722\text{ m}$** $[0.642, 0.803]$ | **$0.163\text{ m}$** | **$0.244\text{ m}$** |
| **Candidate B (`meta_ac` v3)** | **Causal Past** | **$49.8\text{ M}$** | **$0.424\text{ m}$** $[0.379, 0.468]$ | **$0.708\text{ m}$** $[0.628, 0.785]$ | **$0.173\text{ m}$** | **$0.261\text{ m}$** |

### 2. Physical Dynamics Probing

Linear probes trained on predicted latents $\hat{\mathbf{z}}_{t+\Delta t}$ evaluate dynamic fidelity against ego-vehicle telemetry:

| Metric / Probe | Static Baseline | Candidate A (`custom_ac` v3) | Candidate B (`meta_ac` v3) |
| :--- | :---: | :---: | :---: |
| **Forward Speed $v_x$ MSE $(\text{m/s})^2 \downarrow$** | $18.42$ | **$1.8604$** | $1.9235$ |
| **Forward Speed $v_x$ Pearson $r$ [95% CI] $\uparrow$** | $0.0000$ | **$0.9475$** $[0.933, 0.958]$ | $0.9388$ $[0.923, 0.952]$ |
| **Steering Yaw Rate $\omega_z$ MSE $(\text{rad/s})^2 \downarrow$** | $0.0182$ | **$0.002007$** | **$0.001889$** |
| **Steering Yaw Rate $\omega_z$ Pearson $r$ [95% CI] $\uparrow$** | $0.0000$ | **$0.8511$** $[0.789, 0.908]$ | **$0.8578$** $[0.801, 0.912]$ |

### 3. Causal Action-Shuffle Sensitivity Verification

To prove that predicted dynamics are strictly steered by ego-actions and do not leak future information:

| Condition / Candidate | Top-1 ADE (m) | Top-1 FDE (m) | Token Cosine | Verification Status |
| :--- | :---: | :---: | :---: | :--- |
| **Candidate A Aligned Actions** | **$0.431\text{ m}$** | **$0.722\text{ m}$** | **$0.9225$** | Ground-truth causal conditioning |
| **Candidate A Shuffled Actions** | $0.475\text{ m}$ | $0.801\text{ m}$ | $0.9204$ | **$+0.044\text{ m}$ error surge (Sensitivity confirmed)** |
| **Candidate B Aligned Actions** | **$0.424\text{ m}$** | **$0.708\text{ m}$** | **$0.9231$** | Ground-truth causal conditioning |
| **Candidate B Shuffled Actions** | $0.466\text{ m}$ | $0.783\text{ m}$ | $0.9179$ | **$+0.042\text{ m}$ error surge (Sensitivity confirmed)** |

---

## Interactive Inspection Cockpit (`app.py`)

A standalone web application for model inspection:
* **Camera Scrubber**: Browse front-camera video frames with nuScenes metadata and log-disjoint split indicators.
* **Synchronized Telemetry**: Measures device-synchronized predictor latency using `torch.cuda.synchronize()` / `torch.mps.synchronize()`.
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
  * 12 Transformer blocks, hidden dimension $d = 768$, 12 attention heads
  * Block-causal action cross-attention
  * Total Parameters: $49.8\text{M}$

### Multimodal Trajectory Decoder
* **Architecture**: Residual cross-attention query decoder with 6 mode heads
* **Kinematic Anchors**: 6 bicycle-model trajectory priors regularized via distillation loss ($\lambda = 0.05$)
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
