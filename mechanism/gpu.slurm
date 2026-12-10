#!/bin/bash
# GPU job for the mechanism experiments (one 24 GB GPU). Submit from the repo root, for example:
#   sbatch --job-name=attention mechanism/gpu.slurm .venv/bin/python -m mechanism.attention_patterns
#SBATCH --job-name=mechanism_gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=results/logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
ulimit -c 0
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname): $* =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$@"
echo "== $(date -Is) finished =="
