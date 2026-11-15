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

# Execute Residual Predictor Training across 255 NuScenes Scenes
python train.py \
    --version v1.0-trainval \
    --data_root "${DATA_ROOT}" \
    --epochs 50 \
    --batch_size 128 \
    --lr 0.0003 \
    --seed 7

# Run One-Shot Test Set Evaluation
python eval_test.py

echo "================================================================="
echo "  Job Complete at: $(date)"
echo "================================================================="
