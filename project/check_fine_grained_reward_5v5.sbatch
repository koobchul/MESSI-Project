#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu4
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --job-name=fine-reward-5v5
#SBATCH --output=./fine-reward-5v5.%j.out
#SBATCH --error=./fine-reward-5v5.%j.err
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ":${LOADEDMODULES:-}:" == *:cuda/11.8.0:* ]]; then
    module unload cuda/11.8.0
fi
set -u
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
"${MESSI_PYTHON:-"$HOME/miniconda3/envs/messi/bin/python"}" -u \
    -m project.check_fine_grained_reward_5v5 \
    --output "project/eval_logs/fine_grained_reward_5v5_${SLURM_JOB_ID:-local-$$}" "$@"
printf '[COMPLETED] job=%s finished_at=%s\n' "${SLURM_JOB_ID:-local}" "$(date -Is)"
