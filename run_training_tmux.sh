#!/usr/bin/env bash
# =============================================================================
# run_training_tmux.sh — Launch Candidate A & B sequentially inside detached tmux
# =============================================================================
set -euo pipefail

SESSION_NAME="latentdrive_run"

# Kill existing session if present
tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true

tmux new-session -d -s "${SESSION_NAME}" bash -c '
    cd /raid/asrivastava/latentdrive
    export CUDA_VISIBLE_DEVICES=7
    export PYTHONNOUSERSITE=1
    export PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=4
    export MKL_NUM_THREADS=4

    source .venv/bin/activate
    mkdir -p slurm_logs

    LOG="slurm_logs/pipeline_510scenes.log"

    echo "=================================================================" >> "${LOG}"
    echo "  LatentDrive Sequential Training & Evaluation (510 Scenes)" >> "${LOG}"
    echo "  Started at : $(date)" >> "${LOG}"
    echo "  GPU Device : ${CUDA_VISIBLE_DEVICES}" >> "${LOG}"
    echo "=================================================================" >> "${LOG}"

    # -------------------------------------------------------------------------
    # Candidate A: Custom Lightweight AC Predictor (30 Epochs)
    # -------------------------------------------------------------------------
    echo "=================================================================" >> "${LOG}"
    echo "  [Candidate A] Training Custom AC Token Predictor (30 Epochs)..." >> "${LOG}"
    echo "=================================================================" >> "${LOG}"
    python -u train.py \
        --model_type token_v2 \
        --predictor_type custom_ac \
        --token_cache_path /raid/asrivastava/latentdrive/data/tokens_144_cache_510scenes.pt \
        --data_root /raid/asrivastava/nuscenes \
        --version v1.0-trainval \
        --epochs 30 \
        --batch_size 64 \
        --lr 0.00015 \
        --seed 7 >> "${LOG}" 2>&1

    echo "=================================================================" >> "${LOG}"
    echo "  [Candidate A Evaluation] Strictly One-Shot Test Set Evaluation..." >> "${LOG}"
    echo "=================================================================" >> "${LOG}"
    python -u eval_test.py \
        --cache_path /raid/asrivastava/latentdrive/data/tokens_144_cache_510scenes.pt \
        --ckpt_path /raid/asrivastava/latentdrive/results/checkpoints/best_model_custom_ac.pt \
        --data_root /raid/asrivastava/nuscenes \
        --version v1.0-trainval >> "${LOG}" 2>&1

    # -------------------------------------------------------------------------
    # Candidate B: Meta V-JEPA 2-AC Official Engine (30 Epochs)
    # -------------------------------------------------------------------------
    echo "=================================================================" >> "${LOG}"
    echo "  [Candidate B] Training Meta V-JEPA 2-AC Predictor (30 Epochs)..." >> "${LOG}"
    echo "=================================================================" >> "${LOG}"
    python -u train.py \
        --model_type token_v2 \
        --predictor_type meta_ac \
        --token_cache_path /raid/asrivastava/latentdrive/data/tokens_144_cache_510scenes.pt \
        --data_root /raid/asrivastava/nuscenes \
        --version v1.0-trainval \
        --epochs 30 \
        --batch_size 64 \
        --lr 0.00015 \
        --seed 7 >> "${LOG}" 2>&1

    echo "=================================================================" >> "${LOG}"
    echo "  [Candidate B Evaluation] Strictly One-Shot Test Set Evaluation..." >> "${LOG}"
    echo "=================================================================" >> "${LOG}"
    python -u eval_test.py \
        --cache_path /raid/asrivastava/latentdrive/data/tokens_144_cache_510scenes.pt \
        --ckpt_path /raid/asrivastava/latentdrive/results/checkpoints/best_model_meta_ac.pt \
        --data_root /raid/asrivastava/nuscenes \
        --version v1.0-trainval >> "${LOG}" 2>&1

    echo "=================================================================" >> "${LOG}"
    echo "  ALL TRAINING AND EVALUATION COMPLETED AT: $(date)" >> "${LOG}"
    echo "=================================================================" >> "${LOG}"
'

echo "Successfully started tmux session: ${SESSION_NAME}"
tmux ls
