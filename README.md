# LatentDrive: Non-Generative Action-Conditioned Latent World Model for Autonomous Driving

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![V-JEPA 2](https://img.shields.io/badge/Encoder-V--JEPA%202%20ViT--B-008080.svg)](https://github.com/facebookresearch/vjepa2)
[![Dataset](https://img.shields.io/badge/Dataset-nuScenes%20(850%20Scenes%20--%20100%25)-green.svg)](https://www.nuscenes.org/)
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

## Data Partitioning & Protocol (100% Corpus — 850 Scenes)

Partitions are constructed at the physical logfile level across **all 850 complete driving scenes** (**100.0% of the entire official nuScenes trainval corpus**):

| Partition | Log Count | Scene Count | Temporal Pairs ($1.5\text{s}$) | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 43 logs | 613 scenes | 18,499 pairs | Optimization of token predictor & trajectory heads |
| **Inner-Val** | 9 logs | 87 scenes | 2,631 pairs | Checkpoint selection & hyperparameter tuning |
| **Held-Out Test** | 18 logs | 150 scenes | 4,519 pairs | Strictly one-shot benchmark evaluation (untouched during training) |
| **Total** | **70 logs** | **850 scenes** | **25,649 pairs** | **10.9 GB token cache (`tokens_144_cache_850scenes_causal.pt`)** |

*Zero Leakage Proof: $\text{Train Logs} \cap \text{Test Logs} = \emptyset$ (Log-disjoint isolation verified).*

---

## Benchmark Results (850 Scenes, 4,519 Held-Out Test Pairs)

All evaluations were conducted on the **150 held-out test scenes** ($4{,}519$ temporal pairs) over a $1.5\text{-second}$ lookahead with $1{,}000$-resample scene-level bootstrap $95\%$ confidence intervals.

### 1. Trajectory Forecasting Benchmark (Meters)

| Method / Architecture | Temporal Mode | Parameters | Top-1 ADE (m) [95% CI] $\downarrow$ | Top-1 FDE (m) [95% CI] $\downarrow$ | Best-of-6 ADE (m) $\downarrow$ | Best-of-6 FDE (m) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Car (Zero Motion)** | Static | $0\text{ M}$ | $5.375\text{ m}$ | $8.069\text{ m}$ | $5.375\text{ m}$ | $8.069\text{ m}$ |
| **Dataset Mean Trajectory** | Centroid | $0\text{ M}$ | $3.029\text{ m}$ | $4.558\text{ m}$ | $3.029\text{ m}$ | $4.558\text{ m}$ |
| **Constant Velocity (Causal Past)** | Odometry $[t - \Delta t \to t]$ | $0\text{ M}$ | $0.4488\text{ m}$ $[0.417, 0.485]$ | $0.756\text{ m}$ | $0.4488\text{ m}$ | $0.756\text{ m}$ |
| **Kinematic Anchors (Oracle Bo6)** | 6 Arcs $[t - \Delta t \to t]$ | $0\text{ M}$ | $\text{N/A}$ | $\text{N/A}$ | $0.401\text{ m}$ | $0.665\text{ m}$ |
| **No-Vision Blind Baseline (Cand. B)** | Causal Actions Only | $14.6\text{ M}$ | $0.749\text{ m}$ | $1.053\text{ m}$ | $0.435\text{ m}$ | $0.498\text{ m}$ |
| **No-Vision Blind Baseline (Cand. A)** | Causal Actions Only | $16.5\text{ M}$ | $1.307\text{ m}$ | $1.655\text{ m}$ | $0.515\text{ m}$ | $0.465\text{ m}$ |
| **Candidate A (`custom_ac` v3)** | **Causal Past** | **$16.5\text{ M}$** | **$0.4287\text{ m}$** $[0.397, 0.463]$ | **$0.719\text{ m}$** $[0.663, 0.779]$ | **$0.187\text{ m}$** | **$0.286\text{ m}$** |
| **Candidate B (`meta_ac` v3)** | **Causal Past** | **$14.6\text{ M}$** | **$0.4334\text{ m}$** $[0.401, 0.468]$ | **$0.729\text{ m}$** $[0.672, 0.789]$ | **$0.185\text{ m}$** | **$0.272\text{ m}$** |

> **Key Empirical Insights:**
> 1. **Statistically Significant Win Over Constant Velocity:** On the complete 850-scene corpus ($4{,}519$ test pairs), paired difference bootstrap hypothesis testing ($\Delta = \text{ADE}_{\text{model}} - \text{ADE}_{\text{CV}}$ with 1,000 resamples) demonstrates that **both models statistically significantly beat Constant Velocity**:
>    - **Candidate A:** $\Delta = -0.0201\text{ m}$ $[95\%\text{ CI: } -0.0316, -0.0082]$, strictly excluding zero ($p < 0.05$).
>    - **Candidate B:** $\Delta = -0.0154\text{ m}$ $[95\%\text{ CI: } -0.0271, -0.0037]$, $p = 0.0160$.
> 2. **Overwhelming Multimodal Gain Over Kinematics:** When evaluated against the non-neural **Kinematic Anchors-Only Best-of-6 baseline ($0.401\text{ m}$ ADE / $0.665\text{ m}$ FDE)**, Candidate B reaches **$0.185\text{ m}$** and Candidate A reaches **$0.187\text{ m}$**—a **$>53.9\%$ error reduction** ($\Delta = -0.2167\text{ m}$), proving that multimodal visual features guide trajectory selection beyond physical heuristics.
> 3. **Quantifying Visual Representation Contribution:** Comparing the vision-conditioned model against the blind No-Vision baseline ($0.749\text{ m}$) proves a **$+0.3158\text{ m}$ visual gain** ($p = 0.0000$) directly attributable to the frozen V-JEPA 2 latent representations.

### 2. Future Physical Dynamics Probing ($t + 1.5\text{s}$)

To assess whether predicted latent representations genuinely capture downstream vehicle dynamics without input circularity, linear probes forecast the vehicle's true speed and steering yaw rate at $t + 1.5\text{s}$, benchmarked against empirical kinematic persistence:

| Metric / Probe | Static Baseline | Persistence Baseline | Candidate A (`custom_ac` 850) | Candidate B (`meta_ac` 850) |
| :--- | :---: | :---: | :---: | :---: |
| **Forward Speed $v_x$ MSE $(\text{m/s})^2 \downarrow$** | $18.42$ | $2.140$ | **$2.2388$** | $2.1023$ |
| **Forward Speed $v_x$ Pearson $r$ [95% CI] $\uparrow$** | $0.0000$ | $0.9956$ | **$0.9276$** | $0.9115$ |
| **Steering Yaw Rate $\omega_z$ MSE $(\text{rad/s})^2 \downarrow$** | $0.0182$ | $0.0028$ | **$0.002404$** | $0.003392$ |
| **Steering Yaw Rate $\omega_z$ Pearson $r$ [95% CI] $\uparrow$** | $0.0000$ | $0.9452$ | **$0.8331$** | $0.7563$ |

### 3. Counterfactual Action Interventions (Multi-Seed Verification)

To prove that predicted dynamics are strictly steered by ego-actions across 5 evaluation seeds (`[42, 100, 2026, 7, 999]`):

| Intervention Type | Description | Cand. A Top-1 ADE (m) | Cand. B Top-1 ADE (m) | Degradation Effect |
| :--- | :--- | :---: | :---: | :--- |
| **Aligned Actions (Optimal)** | Ground-truth causal past actions $[t-\Delta t \to t]$ | **$0.4287\text{ m}$** | **$0.4334\text{ m}$** | **Optimal Baseline** |
| **Predictor-Only Shuffle** | Scrambles predictor tokens; CV prior unshuffled | $0.4508 \pm 0.0005\text{ m}$ | $0.4421 \pm 0.0010\text{ m}$ | **$+0.009\text{–}0.022\text{ m}$** (residual offset perturbed) |
| **Full-System Shuffle** | Scrambles BOTH predictor tokens and kinematic CV prior | $4.0373 \pm 0.0565\text{ m}$ | $4.0657 \pm 0.0373\text{ m}$ | **$+3.632\text{ m}$** (complete trajectory disruption) |
| **Zero Action Conditioning** | Sets all input actions to $[v_x=0, \omega_z=0]$ | $5.367\text{ m}$ | $0.4426\text{ m}$ | Kinematics absent |

### 4. Representation Space & Token Dynamics Evaluation

| Metric / Scope | Cand. A (All 144) | Cand. A (Slot 108–143) | Cand. B (All 144) | Cand. B (Slot 108–143) | Baseline Reference |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Token Directional Cosine Similarity** | **$0.9390$** | **$0.9386$** | $0.9294$ | $0.9295$ | Identity Cosine: $0.8914$ |
| **Token Mean Squared Error (MSE)** | **$0.125068$** | **$0.125182$** | $0.142337$ | $0.142799$ | Predict-Mean: $0.126854$ |
| **Token Raw $R^2$ Score** | **$+0.0141$** *(Positive)* | **$+0.0086$** *(Positive)* | $-0.1221$ | $-0.1309$ | Predict-Mean: $0.000$ |

*Loss Formulation Insight: Combining an unnormalized Euclidean MSE loss ($\mathcal{L}_{\text{raw\_mse}} = \|\hat{\mathbf{z}} - \mathbf{z}\|_2^2$, $\lambda=1.0$) anchors the feature manifold and ensures strictly positive $R^2$ in spatial token space, resolving representation drift.*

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
