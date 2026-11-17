#!/usr/bin/env bash
# =============================================================================
# run_experiments_dgx.sh — Full 30-Epoch Training & Eval for Candidates A & B
# =============================================================================
set -euo pipefail

WORK_DIR="/raid/asrivastava/latentdrive"
DATA_ROOT="/raid/asrivastava/nuscenes"
TOKEN_CACHE="${WORK_DIR}/data/tokens_144_cache_510scenes.pt"
LOG_FILE="${WORK_DIR}/slurm_logs/pipeline_510scenes.log"

cd "${WORK_DIR}"
mkdir -p "${WORK_DIR}/slurm_logs"

export CUDA_VISIBLE_DEVICES=7
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

source .venv/bin/activate

echo "=================================================================" >> "${LOG_FILE}"
echo "  LatentDrive Sequential 30-Epoch Benchmark (510 Scenes)" >> "${LOG_FILE}"
echo "  Started at : $(date)" >> "${LOG_FILE}"
echo "  GPU Device : ${CUDA_VISIBLE_DEVICES}" >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"

# 1. Candidate A: Custom AC Predictor (30 Epochs)
echo "=================================================================" >> "${LOG_FILE}"
echo "  [Candidate A] Training Custom AC Token Predictor (30 Epochs)..." >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
python -u train.py \
    --model_type token_v2 \
    --predictor_type custom_ac \
    --token_cache_path "${TOKEN_CACHE}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --seed 7 >> "${LOG_FILE}" 2>&1

echo "=================================================================" >> "${LOG_FILE}"
echo "  [Candidate A Evaluation] Strictly One-Shot Test Set Evaluation..." >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${TOKEN_CACHE}" \
    --ckpt_path "${WORK_DIR}/results/checkpoints/best_model_custom_ac.pt" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval >> "${LOG_FILE}" 2>&1

# 2. Candidate B: Meta V-JEPA 2-AC Official Engine (30 Epochs)
echo "=================================================================" >> "${LOG_FILE}"
echo "  [Candidate B] Training Meta V-JEPA 2-AC Predictor (30 Epochs)..." >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
python -u train.py \
    --model_type token_v2 \
    --predictor_type meta_ac \
    --token_cache_path "${TOKEN_CACHE}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --seed 7 >> "${LOG_FILE}" 2>&1

echo "=================================================================" >> "${LOG_FILE}"
echo "  [Candidate B Evaluation] Strictly One-Shot Test Set Evaluation..." >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${TOKEN_CACHE}" \
    --ckpt_path "${WORK_DIR}/results/checkpoints/best_model_meta_ac.pt" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval >> "${LOG_FILE}" 2>&1

echo "=================================================================" >> "${LOG_FILE}"
echo "  ALL TRAINING AND EVALUATION COMPLETED AT: $(date)" >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
