#!/bin/bash
# Submit a sharded neurofeedback run: one GPU array job (axes x experiment ranges) plus a dependent CPU merge job.
#
#   slurm/submit_sharded.sh --model gemma3_4b --dataset commonsense [--n_exp 100] [--n_shards 4]
#                           [--axes "lr pcascore_pc1 ..."] [--max_jobs 32] [--time 01:30:00] [--dry_run]
#
# Prep (main_prep.py) must already be done for the model/dataset. Results land in the usual experiment dir after the
# merge job finishes; per-shard outputs stay in <experiment dir>/shards/ until you delete them.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=""; DATASET="commonsense"; N_EXP=100; N_SHARDS=4; MAX_JOBS=32; TIME="01:30:00"; DRY=0
AXES="lr pcascore_pc1 pcascore_pc2 pcascore_pc4 pcascore_pc8 pcascore_pc32 pcascore_pc128 pcascore_pc512"
PARTITION="gpu"; LOG_DIR="$HOME/nf_logs"
while [ $# -gt 0 ]; do case "$1" in
  --model) MODEL=$2; shift 2;; --dataset) DATASET=$2; shift 2;; --n_exp) N_EXP=$2; shift 2;;
  --n_shards) N_SHARDS=$2; shift 2;; --axes) AXES=$2; shift 2;; --max_jobs) MAX_JOBS=$2; shift 2;;
  --time) TIME=$2; shift 2;; --dry_run) DRY=1; shift;; --partition) PARTITION=$2; shift 2;;
  *) echo "unknown arg $1"; exit 2;; esac; done
[ -n "$MODEL" ] || { echo "--model required"; exit 2; }
read -r -a AXES_ARR <<< "$AXES"
N_JOBS=$(( ${#AXES_ARR[@]} * N_SHARDS ))
[ "$N_JOBS" -le "$MAX_JOBS" ] || { echo "Would submit $N_JOBS GPU jobs > max_jobs=$MAX_JOBS"; exit 1; }
[ "$N_SHARDS" -le "$N_EXP" ] || { echo "n_shards > n_exp"; exit 1; }

# Experiment dir, computed the same way as configs/settings.py (needs only the resolved model name).
SAVE_DIR=$(cd "$REPO" && .venv/bin/python -I - <<PY
import sys; sys.path.insert(0, "$REPO")
from configs.settings import MODEL_ALIASES, get_experiment_dir
m = MODEL_ALIASES.get("$MODEL", "$MODEL")
print(get_experiment_dir(m, m, "$DATASET"))
PY
)
echo "model=$MODEL dataset=$DATASET n_exp=$N_EXP shards/axis=$N_SHARDS -> $N_JOBS GPU jobs; save_dir=$SAVE_DIR"
CLASH=""
for a in "${AXES_ARR[@]}"; do
  { [ -e "$SAVE_DIR/scores_$a.npz" ] || [ -e "$SAVE_DIR/hiddens_$a.bin" ]; } && CLASH="$CLASH $a"
done
[ -d "$SAVE_DIR/shards" ] && CLASH="$CLASH shards/"
if [ -n "$CLASH" ]; then
  echo "WARNING: $SAVE_DIR already contains results for:$CLASH; move them aside first (merge refuses to overwrite)."
  [ "$DRY" -eq 1 ] || exit 1
fi
[ "$DRY" -eq 1 ] && { echo "dry run: nothing submitted"; exit 0; }
mkdir -p "$LOG_DIR"
# Claim the folder now: queued jobs create nothing until they start, so without this a second submission
# (by anyone, from any session) made before the first job starts would pass the check above.
mkdir -p "$SAVE_DIR/shards"
EXPORTS="ALL,REPO=$REPO,MODEL=$MODEL,DATASET=$DATASET,N_EXP=$N_EXP,N_SHARDS=$N_SHARDS,AXES=$AXES,SAVE_DIR=$SAVE_DIR"
ARR=$(sbatch --parsable --partition="$PARTITION" --gres=gpu:1 --cpus-per-task=4 --mem=28G --time="$TIME" \
      --array=0-$((N_JOBS - 1)) --job-name=nf_shard --output="$LOG_DIR/nf_shard-%A_%a.out" \
      --export="$EXPORTS" "$REPO/slurm/nf_shard_worker.sh") || { rmdir "$SAVE_DIR/shards" 2>/dev/null; echo "submission failed"; exit 1; }
echo "submitted GPU array $ARR (tasks 0-$((N_JOBS - 1)))"
MRG=$(sbatch --parsable --partition=general --cpus-per-task=2 --mem=16G --time=01:00:00 \
      --dependency=afterok:"$ARR" --kill-on-invalid-dep=yes --job-name=nf_merge \
      --output="$LOG_DIR/nf_merge-%j.out" --export="$EXPORTS" "$REPO/slurm/merge_job.sh")
echo "submitted merge job $MRG (runs after $ARR succeeds); logs in $LOG_DIR"
