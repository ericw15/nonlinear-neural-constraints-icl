#!/bin/bash
# GPU job template for the HUIT Open OnDemand cluster (one NVIDIA L4 24 GB per node).
# Usage (from the repo root):
#   mkdir -p results/logs
#   sbatch --job-name=prep --time=01:00:00 submit_huit.slurm \
#       .venv/bin/python main_prep.py --model gemma3_4b --dataset commonsense

#SBATCH --job-name=nf_icl
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
ulimit -c 0                 # no core dumps
export PYTHONUNBUFFERED=1   # progress shows up in the log as it happens
export TOKENIZERS_PARALLELISM=false

echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

echo "== $(date -Is) running: $* =="
"$@"
echo "== $(date -Is) finished =="
