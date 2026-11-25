#!/bin/bash
# CPU-only merge of shards into the single-run layout. Env: REPO SAVE_DIR N_EXP AXES
set -euo pipefail
cd "$REPO"
read -r -a AXES_ARR <<< "$AXES"
.venv/bin/python merge_shards.py --save_dir "$SAVE_DIR" --n_exp "$N_EXP" --axes "${AXES_ARR[@]}" ${MERGE_ARGS:-}
