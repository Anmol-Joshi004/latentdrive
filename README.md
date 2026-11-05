# LatentDrive

**BTP Research Project — IIT Indore, CSE Department**

> Latent Future Prediction for Autonomous Driving using Joint-Embedding Predictive Architectures (V-JEPA 2)

---

## What This Project Does

Instead of generating pixel-by-pixel future video frames (which is slow and wasteful), this project trains a lightweight **Latent Predictor** to forecast what the driving scene will look like in abstract feature space — in milliseconds, without drawing a single pixel.

**Two-Level Research Goal:**
1. **Level 1:** Accurately predict the future latent representation of a driving scene from past frames.
2. **Level 2 (future):** Use those predictions to plan optimal driving actions (steering/speed) without pixel decoding.

---

## Project Structure

```
latentdrive/
├── data/                    # nuScenes-mini dataset (not committed to git)
├── src/
│   ├── dataset.py           # Loads (Past 16 frames, Future 16 frames) pairs
│   ├── model.py             # V-JEPA ViT Encoder + Latent Predictor
│   ├── regularizer.py       # SigReg / VICReg anti-collapse regularizer
│   └── metrics.py           # Cosine similarity, Effective Rank, Gaussian checks
├── train.py                 # Main training script
├── test_reality.py          # 4-test scientific proof that results are real
├── visualize_results.py     # Plots accuracy curves, PCA maps, Gaussian distribution
├── requirements.txt         # Pinned Python dependencies
└── README.md
```

---

## Setup

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Dataset

Uses **nuScenes v1.0-mini** (~3.8 GB).
Download from: https://www.nuscenes.org/nuscenes (free registration required)
Extract into: `data/nuscenes_mini/`
