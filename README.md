# LatentDrive: Non-Generative Latent Future World Model for Autonomous Driving

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![V-JEPA 2](https://img.shields.io/badge/Encoder-V--JEPA%202.1%20ViT--B-008080.svg)](https://github.com/facebookresearch/vjepa2)
[![Dataset](https://img.shields.io/badge/Dataset-nuScenes-green.svg)](https://www.nuscenes.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

LatentDrive is a self-supervised, non-generative latent world model for autonomous driving built on **Joint-Embedding Predictive Architectures (V-JEPA 2)**. Instead of generating future camera pixels, it forecasts how a driving scene evolves directly in the 768-dimensional representation space of a frozen V-JEPA 2.1 encoder.

> **Current status.** The pipeline is complete, but the trained predictor does **not** yet beat the copy-the-past baseline (predicting that the latent doesn't change). The results below come from an earlier version of the pipeline and are kept for reference until they are regenerated with the current scripts (see [Reproducing results](#reproducing-results)).

---

## Method Overview

1. **Perception**: a frozen **Meta V-JEPA 2.1 ViT-Base** encoder (distilled from ViT-Giant) maps an 8-frame, 384 × 384 front-camera clip to 2,304 spatio-temporal tokens. By default they are mean-pooled into one vector $z_t \in \mathbb{R}^{768}$ per clip; `--pooling grid` keeps a grid × grid map of spatial tokens instead.
2. **Residual dynamics**: the **LatentPredictor** (a small Pre-LN Transformer) predicts the next clip's latent as a residual update of the most recent clip:
   $$\hat{z}_{t+1} = z_t + \Delta(z_{t-K+1}, \dots, z_t)$$
   Its output layer is zero-initialised, so an untrained predictor is exactly the copy-the-past baseline. By default $K = 1$; `--context_len K` feeds the $K$ most recent non-overlapping clips.
3. **Log-disjoint partitioning**: scenes are split by recording session (`logfile`), so scenes that share camera mounting, weather and lighting never cross between train, inner-validation and test.

```
┌───────────────────────────────────────────────┐
│       Raw Camera Stream (CAM_FRONT)           │
└───────────────────────┬───────────────────────┘
                        ▼
┌───────────────────────────────────────────────┐
│     Frozen V-JEPA 2.1 ViT-Base Encoder        │  extracted once into a latent cache
│     (384x384, 8 frames, 2304 tokens, 768-D)   │  (extract_latents.py)
└───────────────────────┬───────────────────────┘
                        │ z_past (1 or K clips)
                        ▼
┌───────────────────────────────────────────────┐
│      Residual LatentPredictor Transformer     │  3 layers, 4 heads, 512 hidden
│        z_pred = z_last + Δ(context)           │  zero-initialised output
└───────────────────────┬───────────────────────┘
                        ▼
┌───────────────────────────────────────────────┐
│   Evaluation vs. copy-the-past, mean, ridge   │  + metric ego-motion probe
└───────────────────────────────────────────────┘
```

---

## Data Partitioning & Protocol

| Split | Role | nuScenes Mini | nuScenes TrainVal |
| :--- | :--- | :---: | :---: |
| Train | Gradient updates | 7 scenes (5 logs) | 85% of available training logs |
| Inner-Val | Checkpoint selection and all development evaluation | 1 scene (`scene-0796`, 1 log) | 15% of available training logs |
| Held-Out Test | Final evaluation with `eval_test.py` only | 2 scenes (`scene-0103`, `scene-0916`, 2 logs) | Official val scenes on disk |

Evaluation protocol used by the current scripts:

- **Non-overlapping pairs.** The sliding window moves 2 frames at a time, so neighbouring pairs share most of their frames. Reported tables use non-overlapping pairs only (`--all_pairs` to include every pair).
- **Confidence intervals.** `eval_test.py` reports 95% intervals from a bootstrap that resamples whole scenes, for every method and for the model-minus-copy-the-past difference. With only 2 mini test scenes these intervals are unreliable (they can look deceptively narrow); use trainval for trustworthy intervals.
- **Multiple seeds.** `run_seeds.sh` trains seeds 7, 8 and 9; `eval_test.py` reports each seed and the mean ± std.
- **Test-set discipline.** Only `eval_test.py` evaluates the test split by default. Every other script evaluates inner-val unless given `--split test`.
- **R² is relative to the training-set centroid** $\mu_{train}$, so predict-the-mean scores exactly 0 by construction.

---

## Results From the Earlier Pipeline (to be regenerated)

These numbers were produced before the fixes in this version. They came from a latent cache built by extraction code that wasn't part of the repository, used overlapping test pairs, a single seed, and no confidence intervals. Treat them as indicative only.

### Held-out test set (N = 220 overlapping pairs, 2 scenes, lookahead 0.67 s)

| Method | MSE ↓ | Raw Cosine ↑ | Centered ρ ↑ | R² (vs train mean) ↑ | Relative L2 ↓ | Effective Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Predict-the-Mean | 0.0457 | 0.9706 | 0.0000 | 0.0000 | 0.2400 | 1.3 |
| Copy-the-Past | **0.0162** | **0.9897** | **0.8260** | **0.6465** | **0.1403** | 86.4 |
| LatentPredictor | 0.0169 | 0.9892 | 0.8121 | 0.6298 | 0.1442 | 88.2 |

The predictor is slightly worse than copy-the-past on every accuracy metric.

### Metric ego-motion probe (forward and lateral displacement over 0.67 s)

| Method / Representation | FDE ↓ | Forward Error ↓ | Lateral Error ↓ | Pearson r |
| :--- | :---: | :---: | :---: | :---: |
| Static (zero motion) | 3.59 m | 3.58 m | 0.12 m | N/A |
| Mean trajectory | 1.10 m | 1.07 m | 0.12 m | N/A |
| Constant velocity (odometry) | **0.63 m** | **0.54 m** | 0.17 m | 0.9304 |
| Probe on true future z (upper bound) | 1.08 m | 1.06 m | 0.11 m | 0.4597 |
| Probe on z_past | 1.10 m | 1.08 m | 0.11 m | 0.4585 |
| Probe on predicted z | 1.09 m | 1.08 m | 0.11 m | 0.4544 |
| MLP probe on predicted z | 1.25 m | 1.21 m | 0.17 m | 0.4703 |

Even the true future latent decodes ego motion no better than the mean trajectory, so the mean-pooled 768-D vector carries little ego-motion information. The earlier constant-velocity baseline also compared a 7-interval past displacement to an 8-interval future one; the current script rescales it by the duration ratio, which can only make that baseline stronger.

### Multi-step autoregressive rollout (0.67 s per step)

| Horizon | Points | Model ρ | Copy ρ | Model R² | Copy R² |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.67 s | 221 | 0.9117 | **0.9175** | 0.8204 | **0.8282** |
| 1.35 s | 213 | 0.8387 | **0.8538** | 0.6755 | **0.6952** |
| 2.02 s | 205 | 0.7836 | **0.8089** | 0.5658 | **0.6005** |
| 2.70 s | 197 | 0.7336 | **0.7659** | 0.4619 | **0.5065** |

The gap to copy-the-past grows with the horizon. Rollout pairs are sampled differently from the cached pairs, so these one-step numbers aren't comparable with the test-set table.

The earlier reality tests (`test_reality.py`) all passed, but three of the four would also pass for an untrained model. The current version requires a margin over copy-the-past for the two evidence tests and labels the other two as sanity checks.

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/Anmol-Joshi004/latentdrive.git
cd latentdrive

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # version ranges
# or, for an exact environment: pip install -r requirements.lock
```

`requirements.txt` holds version ranges. Generate `requirements.lock` on the training machine with `pip freeze > requirements.lock` and commit it to pin exact versions.

### 2. V-JEPA 2 source, weights and data

1. Clone Meta's V-JEPA 2 code and point `VJEPA2_ROOT` at it (defaults to `../vjepa2_official` next to this repository):
   ```bash
   git clone https://github.com/facebookresearch/vjepa2 /path/to/vjepa2
   export VJEPA2_ROOT=/path/to/vjepa2
   ```
   Both this repository and vjepa2 have a top-level `src` package. Python can only combine them while both are namespace packages, so **do not add an `__init__.py` to this repository's `src/`**. Scripts that only use the predictor (most evaluation scripts) don't need V-JEPA at all.
2. Place the V-JEPA 2.1 ViT-Base checkpoint at `checkpoints/vjepa2_1_vitb_dist_vitG_384.pt`.
3. Place nuScenes in `data/nuscenes_mini/` (or pass `--data_root`).

### 3. Workflow

```bash
# 1. Encode every clip pair once (native ~12 Hz sweeps, 8-frame clips, step 2)
python extract_latents.py

# 2. Train (one run per seed) and evaluate all seeds on the held-out test scenes
./run_seeds.sh

# Or a single run:
python train.py --seed 7                  # writes results/runs/seed_7/
python eval_test.py                       # test split, non-overlapping pairs, bootstrap CIs

# 3. Development diagnostics (inner-val by default)
python benchmark_baselines.py             # mean, copy-the-past, ridge Δz, model
python eval_probe_pose.py                 # metric ego-motion probe
python benchmark_rollout.py               # multi-step rollout (needs the encoder)
python test_reality.py                    # evidence tests + sanity checks
python visualize_results.py               # training curves, Δz distribution, PCA path
python profile_hardware.py                # latency / memory
```

The latent cache path encodes its settings (for example `data/latents_v1.0-mini_hzfull_c8_s2_mean.pt`), and every checkpoint records the cache it was trained on, so evaluation scripts find the right cache automatically. A cache whose settings don't match is rejected rather than silently reused.

### 4. Modelling options

All options are off by default, which reproduces the original model.

| Flag | Effect | Needs a new cache? |
| :--- | :--- | :---: |
| `--context_len K` | Feed the K most recent non-overlapping clips instead of one | No |
| `--pooling grid --grid G` | Predict a G × G map of spatial tokens (averaged over time) instead of one vector | Yes: `extract_latents.py --pooling grid --grid G` |
| `--standardize` | Train on per-dimension standardized latents; outputs are mapped back to the original scale | No |
| `--use_ego_motion` | Add past ego displacement from odometry as an input token. Results are **vision + odometry**, not vision-only | No |
| `--num_heads`, `--num_layers`, `--hidden_dim`, `--dropout` | Predictor architecture (stored in the checkpoint) | No |
| `--alpha_var`, `--beta_cov`, `--target_std` | VICReg-style regulariser on predictions (off by default) | No |

Example: `RUN_TAG=ctx4 ./run_seeds.sh --context_len 4 --standardize`.

### 5. Cluster job

`sbatch_train.sh` extracts a trainval cache, trains seeds 7, 8 and 9, and evaluates them on the same dataset with explicit `--cache_path` and `--data_root`.

---

## Reproducing results

1. Extract the mini cache with the default settings.
2. Run `./run_seeds.sh` and keep `results/test_metrics.json`.
3. Run the variants, e.g. `RUN_TAG=ctx4 ./run_seeds.sh --context_len 4`, `RUN_TAG=std ./run_seeds.sh --standardize`, and a grid cache with `RUN_TAG=grid3 ./run_seeds.sh --pooling grid --grid 3`.
4. Replace the tables above with the regenerated numbers and their confidence intervals.

---

## Inspection Cockpit (`app.py`)

```bash
python app.py --port 8050      # then open http://127.0.0.1:8050
```

- Scene selector with Train / Inner-Val / Held-Out Test labels and a front-camera scrubber with real frame timestamps.
- Autoregressive rollout of 1–4 steps (each step is `clip_len × dt` seconds) with a 2D PCA view of predicted vs. true latents.
- Device-synchronized predictor latency. Metrics that weren't measured are shown as n/a.
- Binds to `127.0.0.1` only, sends no CORS headers, accepts only JSON request bodies, validates every request field, and confines image requests to the dataset root. The page loads Tailwind and fonts from public CDNs.

---

## Repository Structure

```
latentdrive/
├── checkpoints/                        # V-JEPA 2.1 checkpoint (not in git)
├── data/                               # nuScenes + latent caches (not in git)
├── results/
│   ├── runs/seed_<N>/                  # best_model.pt, last_model.pt, training_log.csv, tb/
│   └── test_metrics.json               # eval_test.py report (git hash, checkpoint SHA256s, CIs)
├── src/                                # no __init__.py on purpose (see setup)
│   ├── config.py                       # DataConfig and PredictorConfig
│   ├── common.py                       # seeding, devices, cache validation, default paths
│   ├── cache.py                        # cache extraction/loading, context and non-overlap selection
│   ├── dataset.py                      # nuScenes loader, ego displacements, dataset_from_cache
│   ├── evaluation.py                   # shared evaluation setup and test-split guard
│   ├── model.py                        # VJEPAEncoder, LatentPredictor, checkpoint helpers
│   ├── regularizer.py                  # VICReg-style variance/covariance regulariser
│   ├── splits.py                       # log-disjoint partitions
│   └── metrics.py                      # cosine, centered ρ, R², effective rank, scene bootstrap
├── extract_latents.py                  # build a latent cache
├── train.py                            # train one predictor
├── run_seeds.sh                        # train several seeds, then eval_test.py
├── eval_test.py                        # held-out test evaluation
├── benchmark_baselines.py              # mean / copy / ridge / model comparison
├── benchmark_rollout.py                # multi-step rollout
├── eval_probe_pose.py                  # metric ego-motion probe
├── test_reality.py                     # evidence tests and sanity checks
├── visualize_results.py                # figures
├── profile_hardware.py                 # latency and memory profiler
├── verify_dataset.py                   # dataset inspection
├── app.py                              # inspection cockpit
├── sbatch_train.sh                     # Slurm job
├── scripts/transfer_to_dgx.sh          # dataset transfer
└── requirements.txt
```

---

## Technical Specifications

### Visual Perception Encoder
* **Architecture**: Meta V-JEPA 2.1 ViT-Base (`vjepa2_1_vitb_dist_vitG_384.pt`, 87M parameters)
* **Input**: $384 \times 384 \times 3$, 8 frames per clip (native sweep rate, $\Delta t \approx 0.083\text{ s}$ by default; the exact value is measured and stored in each cache)
* **Patch Size**: $16 \times 16 \times 2$ (2,304 spatio-temporal tokens per clip)
* **Embedding Dimension**: 768
* **Status**: frozen (`eval()` mode, `torch.no_grad()`)

### Residual Dynamics Predictor (defaults)
* **Architecture**: 3-layer TransformerEncoder (Pre-LN, 4 attention heads, 512 hidden dimension)
* **Output Projection**: zero-initialised linear layer ($\hat{z} = z_{\text{last}} + \Delta z$)
* **Trainable Parameters**: 10.25M (mean pooling, no ego token)
* **Optimization**: AdamW, cosine annealing, MSE loss; regulariser off by default

With a single clip of input, attention runs over one token, so the default predictor behaves like a residual MLP and the head count has no effect. Heads matter once `--context_len` or `--pooling grid` provides several tokens.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
