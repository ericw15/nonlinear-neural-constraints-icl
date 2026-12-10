#!/bin/bash
# CPU job for the mechanism experiments. Submit from the repo root, for example:
#   sbatch --job-name=learner_ceiling mechanism/cpu.slurm .venv/bin/python -m mechanism.learner_ceiling
#SBATCH --job-name=mechanism_cpu
#SBATCH --partition=general
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=results/logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname): $* =="
"$@"
echo "== $(date -Is) finished =="
