#!/usr/bin/env bash
# =============================================================================
# run_seeds.sh — Train one predictor per seed, then evaluate them together
# =============================================================================
# Usage:
#   ./run_seeds.sh                                   # seeds 7 8 9, default settings
#   SEEDS="7 8 9 10 11" ./run_seeds.sh --context_len 4 --standardize
#
# Extra arguments are passed to train.py. Each run writes to
# results/runs/seed_<seed>/, or results/runs/<RUN_TAG>/seed_<seed>/ when RUN_TAG
# is set (use a tag per experiment so variants don't overwrite each other).
# eval_test.py then reports every seed plus the mean ± std and
# scene-bootstrap confidence intervals.
# =============================================================================

set -euo pipefail

SEEDS="${SEEDS:-7 8 9}"
RUN_TAG="${RUN_TAG:-}"
cd "$(dirname "$0")"

CKPTS=()
for SEED in ${SEEDS}; do
    OUT_DIR="results/runs/${RUN_TAG:+${RUN_TAG}/}seed_${SEED}"
    echo "=== Training seed ${SEED} -> ${OUT_DIR} ==="
    python train.py --seed "${SEED}" --out_dir "${OUT_DIR}" "$@"
    CKPTS+=("${OUT_DIR}/best_model.pt")
done

echo "=== Held-out test evaluation over seeds: ${SEEDS} ==="
python eval_test.py --ckpt_path "${CKPTS[@]}"
