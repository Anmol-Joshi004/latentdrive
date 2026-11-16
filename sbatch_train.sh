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
# sbatch_train.sh — Slurm job for LatentDrive on the 255-scene trainval subset
# =============================================================================
# 1. Extract latents once into an explicit cache path
# 2. Train one predictor per seed against that cache
# 3. Evaluate all seeds on the held-out test scenes of the same dataset
# =============================================================================

set -euo pipefail

echo "================================================================="
echo "  Slurm Job ID    : ${SLURM_JOB_ID}"
echo "  Submit Host     : $(hostname)"
echo "  Allocated GPU   : ${CUDA_VISIBLE_DEVICES:-0}"
echo "  Start Time      : $(date)"
echo "================================================================="

WORK_DIR="/raid/asrivastava/latentdrive"
DATA_ROOT="/raid/asrivastava/nuscenes"
VERSION="v1.0-trainval"
CACHE_PATH="${WORK_DIR}/data/latents_trainval_hzfull_c8_s2_mean.pt"
SEEDS="${SEEDS:-7 8 9}"
export VJEPA2_ROOT="${VJEPA2_ROOT:-/raid/asrivastava/vjepa2}"

mkdir -p "${WORK_DIR}/slurm_logs"
cd "${WORK_DIR}"

if [ -d ".venv" ]; then
    source .venv/bin/activate
elif command -v conda &> /dev/null; then
    conda activate latentdrive || true
fi

nvidia-smi

# 1. Latent extraction (skipped if the cache already exists)
if [ ! -f "${CACHE_PATH}" ]; then
    python extract_latents.py \
        --version "${VERSION}" \
        --data_root "${DATA_ROOT}" \
        --cache_path "${CACHE_PATH}"
fi

# 2. One training run per seed
CKPTS=()
for SEED in ${SEEDS}; do
    OUT_DIR="results/runs/trainval/seed_${SEED}"
    python train.py \
        --version "${VERSION}" \
        --data_root "${DATA_ROOT}" \
        --cache_path "${CACHE_PATH}" \
        --epochs 50 \
        --batch_size 128 \
        --lr 0.0003 \
        --seed "${SEED}" \
        --out_dir "${OUT_DIR}"
    CKPTS+=("${OUT_DIR}/best_model.pt")
done

# 3. Held-out test evaluation on the same dataset and cache
python eval_test.py \
    --ckpt_path "${CKPTS[@]}" \
    --cache_path "${CACHE_PATH}" \
    --data_root "${DATA_ROOT}"

echo "================================================================="
echo "  Job Complete at: $(date)"
echo "================================================================="
