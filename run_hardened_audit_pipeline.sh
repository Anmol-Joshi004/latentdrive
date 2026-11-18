#!/usr/bin/env bash
# =============================================================================
# run_hardened_audit_pipeline.sh — Full Leakage-Free Audit Benchmark Pipeline
# =============================================================================
set -euo pipefail
trap '' TERM

WORK_DIR="/raid/asrivastava/latentdrive"
DATA_ROOT="/raid/asrivastava/nuscenes"
TOKEN_CACHE="${WORK_DIR}/data/tokens_144_cache_510scenes_causal.pt"
LOG_FILE="${WORK_DIR}/slurm_logs/pipeline_hardened_causal.log"
PID_FILE="${WORK_DIR}/slurm_logs/pipeline_hardened_causal.pid"

cd "${WORK_DIR}"
mkdir -p "${WORK_DIR}/slurm_logs" "${WORK_DIR}/results/checkpoints"

echo "=================================================================" >> "${LOG_FILE}"
echo "  Hardened Audit Benchmark Pipeline on DGX A100 (GPU 7)" >> "${LOG_FILE}"
echo "  Resume / Start Time : $(date)" >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"

export CUDA_VISIBLE_DEVICES=7
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

source .venv/bin/activate

# Print initial GPU state
nvidia-smi >> "${LOG_FILE}" 2>&1

# Step 1: Extract clean, leakage-free token cache with causal past motion
if [ ! -f "${TOKEN_CACHE}" ]; then
    echo "=================================================================" >> "${LOG_FILE}"
    echo "  [Step 1/4] Extracting Causal 144-Token Cache across 510 Scenes..." >> "${LOG_FILE}"
    echo "=================================================================" >> "${LOG_FILE}"
    python -u scripts/extract_tokens_255.py \
        --dataroot "${DATA_ROOT}" \
        --version v1.0-trainval \
        --output "${TOKEN_CACHE}" \
        --batch_size 16 \
        --num_workers 8 >> "${LOG_FILE}" 2>&1
else
    echo "  [Step 1/4] Token cache already exists at ${TOKEN_CACHE}" >> "${LOG_FILE}"
fi

# Step 2: Candidate A (custom_ac) with causal motion and action standardization
CKPT_A="${WORK_DIR}/results/checkpoints/best_model_custom_ac_causal_v2.pt"
if [ -f "${CKPT_A}" ]; then
    echo "=================================================================" >> "${LOG_FILE}"
    echo "  [Step 2/4] Candidate A already completed! Checkpoint: ${CKPT_A}" >> "${LOG_FILE}"
    echo "=================================================================" >> "${LOG_FILE}"
else
    echo "=================================================================" >> "${LOG_FILE}"
    echo "  [Step 2/4] Training Candidate A (custom_ac) — 30 Epochs..." >> "${LOG_FILE}"
    echo "=================================================================" >> "${LOG_FILE}"
    python -u train.py \
        --model_type token_v2 \
        --predictor_type custom_ac \
        --token_cache_path "${TOKEN_CACHE}" \
        --data_root "${DATA_ROOT}" \
        --version v1.0-trainval \
        --action_mode causal_past \
        --standardize_actions \
        --select_metric val_ade \
        --epochs 30 \
        --batch_size 64 \
        --lr 0.00015 \
        --seed 7 \
        --run_tag causal_v2 >> "${LOG_FILE}" 2>&1
fi

# Step 3: Candidate B (meta_ac) with RoPE, causal attention, causal motion, standardization
CKPT_B="${WORK_DIR}/results/checkpoints/best_model_meta_ac_causal_v2.pt"
LAST_B="${WORK_DIR}/results/checkpoints/last_model_meta_ac_causal_v2.pt"

RESUME_ARG=""
if [ -f "${LAST_B}" ]; then
    echo "  [Step 3/4] Found existing checkpoint for Candidate B, resuming from ${LAST_B}..." >> "${LOG_FILE}"
    RESUME_ARG="--resume ${LAST_B}"
fi

echo "=================================================================" >> "${LOG_FILE}"
echo "  [Step 3/4] Training Candidate B (meta_ac) with RoPE — 30 Epochs..." >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
python -u train.py \
    --model_type token_v2 \
    --predictor_type meta_ac \
    --token_cache_path "${TOKEN_CACHE}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --use_rope \
    --frame_causal \
    --action_mode causal_past \
    --standardize_actions \
    --select_metric val_ade \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --seed 7 \
    --run_tag causal_v2 \
    ${RESUME_ARG} >> "${LOG_FILE}" 2>&1

# Step 4: Authoritative Evaluation & Paired Difference Hypothesis Testing
echo "=================================================================" >> "${LOG_FILE}"
echo "  [Step 4/4] Paired Difference Hypothesis Testing (1000 Bootstraps)..." >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${TOKEN_CACHE}" \
    --ckpt_path "${CKPT_B}" \
    --compare_ckpt "${CKPT_A}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --batch_size 64 \
    --n_boot 1000 >> "${LOG_FILE}" 2>&1

echo "=================================================================" >> "${LOG_FILE}"
echo "  ALL STEPS COMPLETE AT: $(date)" >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
