#!/bin/bash

#SBATCH --time=5:00:00
#SBATCH --job-name=nf_icl
#SBATCH --output=slurm-%x-%j.out
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH -q inferno
#SBATCH --nodes=1
#SBATCH --partition=gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --constraint=[A100-80GB|H100]
#SBATCH --mem=48G

module load anaconda3
module load cuda/12.6.1
conda activate lm
ulimit -c 0  # disable core dumps
"$@"
