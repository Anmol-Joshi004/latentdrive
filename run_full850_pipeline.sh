#!/usr/bin/env bash
# =============================================================================
# run_full850_pipeline.sh — Complete 850-Scene NuScenes Pipeline (100% Coverage)
# =============================================================================
# Executes:
#   1. Complete 850-scene CAM_FRONT verification across full nuScenes trainval.
#   2. 144 spatio-temporal token & 1.5s horizon trajectory extraction (ViT-Base).
#   3. Candidate A (Custom Lightweight AC) training (30 epochs, raw MSE anchor).
#   4. Candidate A strictly one-shot test set evaluation & statistical CIs.
#   5. Candidate B (Meta V-JEPA 2-AC Official Engine) training (30 epochs).
#   6. Candidate B strictly one-shot test set evaluation & statistical CIs.
#   7. Candidate A vs Candidate B paired difference hypothesis testing.
#   8. Standalone Section 10 external audit ablation battery.
# =============================================================================
set -euo pipefail

WORK_DIR="/raid/asrivastava/latentdrive"
DATA_ROOT="/raid/asrivastava/nuscenes"
LOG_DIR="${WORK_DIR}/slurm_logs"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES=6
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

source "${WORK_DIR}/.venv/bin/activate"

LOG_FILE="${LOG_DIR}/pipeline_full850.log"

echo "=================================================================" >> "${LOG_FILE}"
echo "  [Full 850 Pipeline] 100% NuScenes Trainval Corpus (850 Scenes)" >> "${LOG_FILE}"
echo "  Resumed/Started at: $(date)" >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"

cd "${WORK_DIR}"

# Step 1: Verify Available Scene Count
echo "=== Step 1: Verifying Available NuScenes Scenes ===" >> "${LOG_FILE}"
python -u -c "
from nuscenes import NuScenes
import os
nusc = NuScenes(version='v1.0-trainval', dataroot='${DATA_ROOT}', verbose=False)
complete = []
for s in nusc.scene:
    kf = nusc.get('sample', s['first_sample_token'])
    cam_front = nusc.get('sample_data', kf['data']['CAM_FRONT'])
    if os.path.exists(os.path.join('${DATA_ROOT}', cam_front['filename'])):
        complete.append(s['name'])
print(f'Total Complete Scenes Available: {len(complete)} / {len(nusc.scene)} ({len(complete)/len(nusc.scene)*100:.1f}%)')
assert len(complete) == 850, f'Expected 850 scenes, but found {len(complete)}'
" >> "${LOG_FILE}" 2>&1

CACHE_OUT="${WORK_DIR}/data/tokens_144_cache_850scenes_causal.pt"

# Step 2: Extract Tokens across all 850 scenes
if [ ! -f "${CACHE_OUT}" ]; then
    echo "=== Step 2: Extracting Tokens to ${CACHE_OUT} ===" >> "${LOG_FILE}"
    python -u scripts/extract_tokens_255.py \
        --dataroot "${DATA_ROOT}" \
        --version v1.0-trainval \
        --output "${CACHE_OUT}" \
        --batch_size 16 \
        --num_workers 4 >> "${LOG_FILE}" 2>&1
else
    echo "=== Step 2: Using Existing Token Cache at ${CACHE_OUT} ===" >> "${LOG_FILE}"
fi

# Step 3: Train Candidate A (Custom Lightweight AC Predictor) with raw MSE scale anchoring
CKPT_A="${WORK_DIR}/results/checkpoints/best_model_custom_ac_850scenes.pt"
LAST_A="${WORK_DIR}/results/checkpoints/last_model_custom_ac_850scenes.pt"
RESUME_A=""
if [ -f "${LAST_A}" ]; then
    RESUME_A="--resume ${LAST_A}"
    echo "=== Step 3: Resuming Candidate A from ${LAST_A} ===" >> "${LOG_FILE}"
else
    echo "=== Step 3: Training Candidate A (Custom AC Predictor, 30 Epochs) ===" >> "${LOG_FILE}"
fi
python -u train.py \
    --model_type token_v2 \
    --predictor_type custom_ac \
    --token_cache_path "${CACHE_OUT}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --lambda_raw_mse 1.0 \
    --seed 7 \
    --run_tag 850scenes \
    ${RESUME_A} >> "${LOG_FILE}" 2>&1

# Step 4: Strictly One-Shot Test Set Evaluation for Candidate A
echo "=== Step 4: Re-evaluating Candidate A on 850-Scene Test Set ===" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${CACHE_OUT}" \
    --ckpt_path "${CKPT_A}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval >> "${LOG_FILE}" 2>&1

# Step 5: Train Candidate B (Meta V-JEPA 2-AC Official Engine) with raw MSE scale anchoring
CKPT_B="${WORK_DIR}/results/checkpoints/best_model_meta_ac_850scenes.pt"
LAST_B="${WORK_DIR}/results/checkpoints/last_model_meta_ac_850scenes.pt"
RESUME_B=""
if [ -f "${LAST_B}" ]; then
    RESUME_B="--resume ${LAST_B}"
    echo "=== Step 5: Resuming Candidate B from ${LAST_B} ===" >> "${LOG_FILE}"
else
    echo "=== Step 5: Training Candidate B (Meta V-JEPA 2-AC, 30 Epochs) ===" >> "${LOG_FILE}"
fi
python -u train.py \
    --model_type token_v2 \
    --predictor_type meta_ac \
    --token_cache_path "${CACHE_OUT}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.00015 \
    --lambda_raw_mse 1.0 \
    --seed 7 \
    --run_tag 850scenes \
    ${RESUME_B} >> "${LOG_FILE}" 2>&1

# Step 6: Strictly One-Shot Test Set Evaluation for Candidate B
echo "=== Step 6: Re-evaluating Candidate B on 850-Scene Test Set ===" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${CACHE_OUT}" \
    --ckpt_path "${CKPT_B}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval >> "${LOG_FILE}" 2>&1

# Step 7: Paired Difference Hypothesis Testing (Candidate B vs Candidate A)
echo "=== Step 7: Paired Hypothesis Testing (Candidate B vs Candidate A) ===" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${CACHE_OUT}" \
    --ckpt_path "${CKPT_B}" \
    --compare_ckpt "${CKPT_A}" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval >> "${LOG_FILE}" 2>&1

# Step 8: Standalone Audit Ablations on Candidate B
echo "=== Step 8: Standalone Audit Ablation Battery ===" >> "${LOG_FILE}"
python -u scripts/audit_ablations.py \
    --checkpoint "${CKPT_B}" \
    --cache_path "${CACHE_OUT}" \
    --output "${WORK_DIR}/results/audit_ablations_850scenes_meta_ac.json" >> "${LOG_FILE}" 2>&1

echo "=================================================================" >> "${LOG_FILE}"
echo "  FULL 850 PIPELINE COMPLETE: $(date)" >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
