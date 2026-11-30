#!/bin/bash
# One array task = one (axis, experiment-range) shard of neurofeedback.py.
# Launched by slurm/submit_sharded.sh; do not call directly. Env (passed via --export):
#   REPO MODEL DATASET N_EXP N_SHARDS AXES (space-separated)
set -euo pipefail
cd "$REPO"
read -r -a AXES_ARR <<< "$AXES"
IDX=$SLURM_ARRAY_TASK_ID
AXIS=${AXES_ARR[$((IDX / N_SHARDS))]}
PER=$((N_EXP / N_SHARDS))
SHARD=$((IDX % N_SHARDS))
START=$((SHARD * PER))
END=$((START + PER))
[ "$SHARD" -eq $((N_SHARDS - 1)) ] && END=$N_EXP   # last shard absorbs any remainder
SUB="shards/${AXIS}_${START}_${END}"
echo "task=$IDX axis=$AXIS exps=[$START,$END) out_subdir=$SUB host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ulimit -c 0
.venv/bin/python neurofeedback.py --model "$MODEL" --dataset "$DATASET" \
    --axes "$AXIS" --exp_start "$START" --exp_end "$END" --out_subdir "$SUB"
