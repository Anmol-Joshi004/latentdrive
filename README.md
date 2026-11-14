# LatentDrive: Non-Generative Latent Future World Model for Autonomous Driving

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![V-JEPA 2](https://img.shields.io/badge/Encoder-V--JEPA%202%20ViT--B-008080.svg)](https://github.com/facebookresearch/vjepa2)
[![Dataset](https://img.shields.io/badge/Dataset-nuScenes-green.svg)](https://www.nuscenes.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

LatentDrive is a self-supervised latent world modeling framework for autonomous driving based on **Joint-Embedding Predictive Architectures (V-JEPA 2)**. Rather than expending computational bandwidth on generative pixel-by-pixel synthesis (reconstructing high-frequency visual noise like clouds, foliage, or lighting variations), LatentDrive forecasts future driving scene evolutions directly within a continuous 768-dimensional semantic representation space.

---

## Overview

World models for autonomous systems frequently rely on generative diffusion or autoregressive pixel generation (e.g., GAIA-1, DriveDreamer). While visually realistic, pixel synthesis introduces significant computational latency and forces models to dedicate capacity to driving-irrelevant details.

LatentDrive eliminates the pixel decoder entirely:
1. **Perception**: A frozen Vision Transformer (ViT-Base) encoder extracts invariant spatio-temporal representations $z_t \in \mathbb{R}^{768}$ from camera video sequences.
2. **Prediction**: A 3-layer Transformer predictor forecasts future scene latents $z_{t+1}$ conditioned on historical context.
3. **Regularization**: The **SigReg** objective (Variance Hinge + Covariance Decorrelation) mathematically prevents dimensional collapse without requiring contrastive negative pairs.

```
┌─────────────────────────────────┐
│  Raw Camera Stream (CAM_FRONT)  │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│   V-JEPA 2 ViT-Base Encoder     │  ◄── Frozen Representation Space
│     (768-D Latent State)        │
└────────────────┬────────────────┘
                 │ z_past
                 ▼
┌─────────────────────────────────┐
│   Transformer Latent Predictor  │  ◄── 3-Layer Transformer (10.2M Params)
│      (Self-Attention Blocks)    │
└────────────────┬────────────────┘
                 │ z_pred
                 ▼
┌─────────────────────────────────┐
│     Multi-Step Autoregressive   │  ◄── Horizon Rollouts (t+4s, t+8s, t+12s, t+16s)
│        Rollout Simulation       │
└─────────────────────────────────┘
```

---

## Empirical Benchmarks

### 1. Generalization on Held-Out Roads (nuScenes)

The model is trained on Scenes 0–7 and evaluated strictly on completely unseen roads (Scenes 8 & 9).

| Metric | Keyframes Baseline (254 Pairs) | Dense Sweeps (1,099 Pairs) | Gain |
| :--- | :---: | :---: | :---: |
| **Training Pairs (Scenes 0–7)** | 204 | **881** | $+331\%$ |
| **Validation Pairs (Scenes 8–9)** | 50 | **218** | $+336\%$ |
| **Peak Unseen Road Cosine Alignment** | `0.8656` (86.6%) | **`0.9328` (93.3%)** | **$+6.72\%$** |
| **Validation Normalized L2 Error** | `0.6099` | **`0.4212`** | **$-30.9\%$** |
| **Effective Rank ($e^{H(p)}$)** | $10.89$ | **$26.18$** | **$+140\%$** |

### 2. Multi-Step Autoregressive Horizon Rollouts

Autoregressive stability is assessed by recursively feeding the model's predicted future state $z_{t+k}$ as input for subsequent forecasts across extended temporal horizons on unseen roads:

| Horizon | Time Ahead | Cosine Alignment | Normalized L2 Error | Status |
| :---: | :---: | :---: | :---: | :---: |
| **$t+1$** | 4 seconds | **`0.9305`** | `0.4092` | Optimal |
| **$t+2$** | 8 seconds | **`0.8941`** | `0.4725` | Minimal Drift |
| **$t+3$** | 12 seconds | **`0.8668`** | `0.5357` | High Fidelity |
| **$t+4$** | 16 seconds | **`0.8315`** | `0.6004` | Stable |

### 3. Scientific Reality Verification Suite

To verify that the representation captures genuine driving dynamics rather than trivial collapse or identity shortcuts, the framework executes four validation protocols:

1. **Cross-Video Permutation ($\Delta = +0.0421$, threshold $\ge 0.02$)**:  
   The true temporal future achieves significantly higher alignment than shuffled futures from different scenes ($p < 0.001$).
2. **Effective Rank Anti-Collapse ($26.18$, threshold $\ge 10.0$)**:  
   The singular value entropy $e^{H(p)}$ confirms representations utilize 26 independent principal dimensions in 768-D space.
3. **Frozen Frame Continuity ($0.9080$, threshold $\ge 0.80$)**:  
   Static input sequences correctly preserve spatial inertia under static conditions.
4. **Linear Probe Semantic Readout ($74.17\%$, random chance $50.0\%$)**:  
   A linear classifier trained on frozen latents extracts scene temporal progression with high fidelity.

---

## Interactive Mission Control Cockpit

The repository includes a standalone web inspection application (`app.py`) for interactive evaluation:

* **Camera Sequence Scrubber**: Browse high-resolution front-camera frames across driving scenes.
* **On-Demand Neural Rollout**: Execute real-time multi-step forward simulations on local hardware (Apple Silicon MPS / CUDA).
* **Live Telemetry HUD**: Monitor instantaneous cosine similarity, relative error, and dimensional health metrics.
* **2D PCA Manifold Projection**: View the predicted latent trajectory versus ground truth on a fitted principal component manifold.

To launch the interface:
```bash
python app.py --port 8050
```
Then navigate to `http://localhost:8050` in a web browser.

---

## Repository Structure

```
latentdrive/
├── data/                            # NuScenes dataset and cached latent tensors
│   ├── nuscenes_mini/               # Raw nuScenes v1.0-mini files
│   ├── latents_cache.pt             # Cached keyframe representations (254 pairs)
│   └── latents_sweeps_cache.pt      # Cached dense sweep representations (1,099 pairs)
├── results/
│   ├── checkpoints/                 # Saved model weights (best_model.pt)
│   ├── training_curves.png          # 4-panel train/validation performance curves
│   ├── latent_distribution.png      # Feature distribution and variance plots
│   ├── latent_pca_trajectory.png    # 2D PCA temporal manifold trajectory
│   ├── rollout_horizon_curve.png    # Autoregressive multi-step degradation curve
│   └── training_log.csv             # Epoch-by-epoch metric logs
├── src/
│   ├── dataset.py                   # NuScenes loader with temporal sliding-window
│   ├── model.py                     # V-JEPA encoder & Transformer predictor definitions
│   ├── regularizer.py               # SigReg anti-collapse regularizer
│   └── metrics.py                   # Directional cosine sim, effective rank, NLE
├── train.py                         # End-to-end training loop with latent caching
├── test_reality.py                  # 4-test scientific verification suite
├── benchmark_rollout.py             # Autoregressive multi-step rollout evaluation
├── visualize_results.py             # Publication figure generation script
├── app.py                           # Mission Control Cockpit web application
├── requirements.txt                 # Pinned dependencies
└── README.md
```

---

## Installation & Quickstart

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/Anmol-Joshi004/latentdrive.git
cd latentdrive

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

1. Download **nuScenes v1.0-mini** from [nuscenes.org](https://www.nuscenes.org/nuscenes).
2. Extract the archive into the `data/` directory:
   ```
   data/nuscenes_mini/
   ├── maps/
   ├── samples/
   ├── sweeps/
   └── v1.0-mini/
   ```

### 3. Training

Train the Latent Transformer Predictor on the dense temporal sweep dataset:

```bash
# Trains for 50 epochs on Apple Silicon MPS or CUDA
python train.py --use_sweeps --epochs 50
```
*Note: On initial execution, the script extracts and caches representations to `data/latents_sweeps_cache.pt`. Subsequent runs train directly from memory in under 60 seconds.*

### 4. Evaluation & Benchmarking

Run the autoregressive multi-step horizon benchmark:
```bash
python benchmark_rollout.py
```

Run the four-part scientific verification test suite:
```bash
python test_reality.py
```

Generate updated publication figures:
```bash
python visualize_results.py
```

---

## Technical Details

### Representation Encoder
* **Backbone**: Meta V-JEPA 2.1 ViT-Base (`vjepa2_1_vitb_dist_vitG_384.pt`, 80M params)
* **Input Resolution**: $384 \times 384 \times 3$, 8 frames per clip (sampled at 2 Hz)
* **Embedding Dimension**: 768
* **Encoder Status**: Frozen (`eval()` mode with `torch.no_grad()`)

### Predictor Architecture
* **Type**: Transformer Latent Predictor
* **Layers**: 3 TransformerEncoderLayer blocks (Pre-LN)
* **Attention Heads**: 4
* **Hidden Dimension**: 512
* **Feedforward Dimension**: 2048
* **Parameter Count**: 10.2M trainable parameters

### Loss Function
$$\mathcal{L}_{\text{total}} = \lambda_{\text{pred}} \mathcal{L}_{\text{SmoothL1}}(z_{\text{pred}}, z_{\text{true}}) + \alpha \mathcal{L}_{\text{var}} + \beta \mathcal{L}_{\text{cov}}$$
* $\lambda_{\text{pred}} = 1.0$: Direct representation alignment.
* $\alpha = 25.0$: Variance hinge penalty enforcing $\text{Std}(z) \ge 1.0$.
* $\beta = 1.0$: Off-diagonal covariance penalty enforcing statistical decorrelation.

---

## Research Roadmap

- [x] **Phase 1: Deterministic Latent Predictor Baseline** (93.3% alignment, 1,099 sweep pairs)
- [x] **Phase 2: Long-Horizon Autoregressive Verification** (16-second rollouts, 4/4 reality checks)
- [x] **Phase 3: Interactive Mission Control Inspection Platform** (`app.py`)
- [ ] **Phase 4: Continuous Latent Flow Matching (`Flow-JEPA`)** — Addressing multimodal future distributions using optimal transport velocity fields.
- [ ] **Phase 5: Action Conditioning (`V-JEPA 2-AC`)** — Controllable ego-vehicle dynamics conditioned on steering and velocity inputs.
- [ ] **Phase 6: Downstream Trajectory Waypoint Decoding** — Projecting latent forecasts into metric $(x, y)$ vehicle trajectories.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
