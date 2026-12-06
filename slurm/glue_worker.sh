#!/bin/bash
# One array task = GLUE CSV for one (axis, labeling layer). Env: REPO MODEL DATASET EXP_DIR OUT_DIR AXES TARGETS
# (space-separated). Task index -> axis = AXES[i / n_targets], layer = TARGETS[i % n_targets].
set -euo pipefail
cd "$REPO"
read -r -a A <<< "$AXES"; read -r -a T <<< "$TARGETS"
AX=${A[$((SLURM_ARRAY_TASK_ID / ${#T[@]}))]}; TL=${T[$((SLURM_ARRAY_TASK_ID % ${#T[@]}))]}
echo "axis=$AX target=$TL exp_dir=$EXP_DIR out_dir=$OUT_DIR host=$(hostname)"
.venv/bin/python -m analysis.geometry --model "$MODEL" --dataset "$DATASET" --glue --axes "$AX" --targets "$TL" \
    --exp_dir "$EXP_DIR" --out_dir "$OUT_DIR"
