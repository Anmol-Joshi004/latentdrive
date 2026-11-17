#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — Background runner for 510-Scene Token Extraction, Training & Eval
# =============================================================================
set -euo pipefail

WORK_DIR="/raid/asrivastava/latentdrive"
cd "${WORK_DIR}"
mkdir -p "${WORK_DIR}/slurm_logs"
LOG_FILE="${WORK_DIR}/slurm_logs/pipeline_510scenes.log"
PID_FILE="${WORK_DIR}/slurm_logs/pipeline_510scenes.pid"

echo "================================================================="
echo "  Launching LatentDrive Full Pipeline on NVIDIA DGX A100 (GPU 7)"
echo "  Log destination : ${LOG_FILE}"
echo "  PID destination : ${PID_FILE}"
echo "================================================================="

export CUDA_VISIBLE_DEVICES=7
export PYTHONNOUSERSITE=1

nohup bash sbatch_train.sh > "${LOG_FILE}" 2>&1 &
PID=$!
echo "${PID}" > "${PID_FILE}"
echo "  Successfully started background pipeline with PID: ${PID}"
echo "  Monitor with: tail -f ${LOG_FILE}"
echo "================================================================="
