#!/bin/bash
#SBATCH -J w9stage
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
# usage: sbatch ubai/stage.sbatch <stage> [workers] [extra args]
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w9
cd ~/ailab_w9
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
STAGE=$1; WORKERS=${2:-31}; shift; shift
python -W ignore scripts/run_stage.py $STAGE --workers $WORKERS --threads 2 "$@" > results/${STAGE}_${SLURM_JOB_ID}.out 2>&1
