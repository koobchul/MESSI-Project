#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --partition=gpu6
#SBATCH --job-name=role-ppo-11v11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --output=./role-ppo-11v11.%N.%j.out
#SBATCH --error=./role-ppo-11v11.%N.%j.err
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ":${LOADEDMODULES:-}:" == *:cuda/11.8.0:* ]]; then
    module unload cuda/11.8.0
fi
set -u
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
if "${MESSI_PYTHON:-"$HOME/miniconda3/envs/messi/bin/python"}" -u \
    -m project.run_role_reward_ppo_11v11 \
    --output "project/eval_logs/role_reward_ppo_${SLURM_JOB_ID:-local-$$}" "$@"; then
    printf '[COMPLETED] job=%s finished_at=%s\n' "${SLURM_JOB_ID:-local}" "$(date -Is)"
else
    status=$?
    printf '[FAILED] job=%s exit_code=%s finished_at=%s\n' \
        "${SLURM_JOB_ID:-local}" "$status" "$(date -Is)" >&2
    exit "$status"
fi
