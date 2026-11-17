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
echo "  Slurm Job ID    : ${SLURM_JOB_ID:-manual}"
echo "  Submit Host     : $(hostname)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
echo "  Allocated GPU   : ${CUDA_VISIBLE_DEVICES}"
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

TOKEN_CACHE="${WORK_DIR}/data/tokens_144_cache_510scenes.pt"

# Roadmap Step 1: Pre-extract 144 spatio-temporal tokens & physical waypoints at 1.5s horizon across 510 scenes
if [ ! -f "${TOKEN_CACHE}" ]; then
    echo "================================================================="
    echo "  [Roadmap Step 1] Extracting 144 tokens & 1.5s waypoints across 510 scenes..."
    echo "================================================================="
    python scripts/extract_tokens_255.py \
        --dataroot "${DATA_ROOT}" \
        --version v1.0-trainval \
        --output "${TOKEN_CACHE}" \
        --batch_size 16 \
        --num_workers 8
fi

# =============================================================================
# Candidate A: Custom Lightweight AC Predictor (Roadmap Steps 1 & 2)
# =============================================================================
echo "================================================================="
echo "  [Candidate A] Training Custom AC Token Predictor (30 Epochs)..."
echo "================================================================="
python train.py \
    --model_type token_v2 \
    --predictor_type custom_ac \
    --token_cache_path "${TOKEN_CACHE}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --seed 7

echo "================================================================="
echo "  [Candidate A Evaluation] Strictly One-Shot Test Set Evaluation..."
echo "================================================================="
python eval_test.py \
    --cache_path "${TOKEN_CACHE}" \
    --ckpt_path "${WORK_DIR}/results/checkpoints/best_model_custom_ac.pt" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval

# =============================================================================
# Candidate B: Meta V-JEPA 2-AC Official Engine (Roadmap Steps 1 & 2)
# =============================================================================
echo "================================================================="
echo "  [Candidate B] Training Meta V-JEPA 2-AC Predictor (30 Epochs)..."
echo "================================================================="
python train.py \
    --model_type token_v2 \
    --predictor_type meta_ac \
    --token_cache_path "${TOKEN_CACHE}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --seed 7

echo "================================================================="
echo "  [Candidate B Evaluation] Strictly One-Shot Test Set Evaluation..."
echo "================================================================="
python eval_test.py \
    --cache_path "${TOKEN_CACHE}" \
    --ckpt_path "${WORK_DIR}/results/checkpoints/best_model_meta_ac.pt" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval

echo "================================================================="
echo "  Both Candidates Complete at: $(date)"
echo "================================================================="
