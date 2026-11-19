#!/usr/bin/env bash
# =============================================================================
# run_full8_pipeline.sh — End-to-end Token Extraction & Re-evaluation (680 Scenes)
# =============================================================================
set -euo pipefail

WORK_DIR="/raid/asrivastava/latentdrive"
DATA_ROOT="/raid/asrivastava/nuscenes"
LOG_DIR="${WORK_DIR}/slurm_logs"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES=7
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

source "${WORK_DIR}/.venv/bin/activate"

LOG_FILE="${LOG_DIR}/pipeline_full8.log"

echo "=================================================================" > "${LOG_FILE}"
echo "  [Full8 Pipeline] 680 Scenes Token Extraction & Re-evaluation" >> "${LOG_FILE}"
echo "  Started at: $(date)" >> "${LOG_FILE}"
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
print(f'Total Complete Scenes Available: {len(complete)} / {len(nusc.scene)}')
" >> "${LOG_FILE}" 2>&1

# Step 2: Extract Tokens across all 680 scenes
CACHE_OUT="${WORK_DIR}/data/tokens_144_cache_680scenes_causal.pt"
echo "=== Step 2: Extracting Tokens to ${CACHE_OUT} ===" >> "${LOG_FILE}"
python -u scripts/extract_tokens_255.py \
    --dataroot "${DATA_ROOT}" \
    --version v1.0-trainval \
    --output "${CACHE_OUT}" \
    --batch_size 16 \
    --num_workers 4 >> "${LOG_FILE}" 2>&1

# Step 3: Re-evaluate Candidate A (custom_ac v3) on new full test split
echo "=== Step 3: Re-evaluating Candidate A on 680-Scene Test Set ===" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${CACHE_OUT}" \
    --ckpt_path "${WORK_DIR}/results/checkpoints/best_model_custom_ac_v3_residual_anchor.pt" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval >> "${LOG_FILE}" 2>&1

# Step 4: Re-evaluate Candidate B (meta_ac v3) on new full test split
echo "=== Step 4: Re-evaluating Candidate B on 680-Scene Test Set ===" >> "${LOG_FILE}"
python -u eval_test.py \
    --cache_path "${CACHE_OUT}" \
    --ckpt_path "${WORK_DIR}/results/checkpoints/best_model_meta_ac_v3_residual_anchor.pt" \
    --data_root "${DATA_ROOT}" \
    --version v1.0-trainval >> "${LOG_FILE}" 2>&1

echo "=================================================================" >> "${LOG_FILE}"
echo "  FULL8 PIPELINE COMPLETE: $(date)" >> "${LOG_FILE}"
echo "=================================================================" >> "${LOG_FILE}"
