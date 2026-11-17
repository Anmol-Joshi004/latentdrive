#!/usr/bin/env bash
#SBATCH --job-name=latentdrive_255
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/raid/asrivastava/latentdrive/slurm_logs/train_%j.out
#SBATCH --error=/raid/asrivastava/latentdrive/slurm_logs/train_%j.err

# =============================================================================
# sbatch_train.sh — Slurm Submission Script for LatentDrive on NVIDIA DGX A100
# =============================================================================
# Queues cleanly behind running cluster jobs requesting exactly 1 A100 GPU.
# Trains the Residual LatentPredictor across the 255-scene dataset scale-up.
# =============================================================================

set -euo pipefail

echo "================================================================="
echo "  Slurm Job ID    : ${SLURM_JOB_ID}"
echo "  Submit Host     : $(hostname)"
echo "  Allocated GPU   : ${CUDA_VISIBLE_DEVICES:-0}"
echo "  Start Time      : $(date)"
echo "================================================================="

# Environment setup
WORK_DIR="/raid/asrivastava/latentdrive"
DATA_ROOT="/raid/asrivastava/nuscenes"
export PYTHONNOUSERSITE=1
mkdir -p "${WORK_DIR}/slurm_logs"
cd "${WORK_DIR}"

# Activate python virtual environment / conda
if [ -d ".venv" ]; then
    source .venv/bin/activate
elif command -v conda &> /dev/null; then
    conda activate latentdrive || true
fi

# Print GPU status
nvidia-smi

PREDICTOR_TYPE="${PREDICTOR_TYPE:-custom_ac}"  # "custom_ac" (ours) or "meta_ac" (official Meta V-JEPA 2-AC)
TOKEN_CACHE="${WORK_DIR}/data/tokens_144_cache_255scenes.pt"

# Roadmap Step 1: Pre-extract 144 spatio-temporal tokens & physical waypoints at 1.5s horizon
if [ ! -f "${TOKEN_CACHE}" ]; then
    echo "================================================================="
    echo "  [Roadmap Step 1] Extracting 144 tokens & 1.5s waypoints across scenes..."
    echo "================================================================="
    python scripts/extract_tokens_255.py \
        --dataroot "${DATA_ROOT}" \
        --version v1.0-trainval \
        --output "${TOKEN_CACHE}" \
        --batch_size 32 \
        --num_workers 8
fi

# Roadmap Steps 1 & 2: Train TokenPredictor V2 + TrajectoryDecoder + VelocityProbe
echo "================================================================="
echo "  [Roadmap Steps 1 & 2] Training Token Predictor & Trajectory Decoder..."
echo "  Predictor Engine: ${PREDICTOR_TYPE}"
echo "================================================================="
python train.py \
    --model_type token_v2 \
    --predictor_type "${PREDICTOR_TYPE}" \
    --token_cache_path "${TOKEN_CACHE}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --seed 7

# Run One-Shot Test Set Evaluation on 43 Held-Out Test Scenes
echo "================================================================="
echo "  [Evaluation] Strictly One-Shot Held-Out Test Set Evaluation..."
echo "================================================================="
python eval_test.py \
    --cache_path "${TOKEN_CACHE}" \
    --ckpt_path "${WORK_DIR}/results/checkpoints/best_model.pt" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval

echo "================================================================="
echo "  Job Complete at: $(date)"
echo "================================================================="
