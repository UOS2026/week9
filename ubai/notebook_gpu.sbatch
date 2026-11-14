#!/bin/bash
#SBATCH -J w9nb
#SBATCH -p gpu1,gpu6,gpu2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -o results/slurm_nb_%j.out
# usage: sbatch ubai/notebook_gpu.sbatch <notebook.ipynb in ~/ailab_w9> <executed name>
# Runs from ~/ailab_w9 so the notebook finds external/, dataset/ and results/ladder/.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w9g
cd ~/ailab_w9
nvidia-smi --query-gpu=name --format=csv,noheader
jupyter nbconvert --to notebook --execute "$1" --output-dir final --output "$2" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
