#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu6
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=parallel-5v5
#SBATCH --output=./parallel-5v5.%j.out
#SBATCH --error=./parallel-5v5.%j.err
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ":${LOADEDMODULES:-}:" == *:cuda/11.8.0:* ]]; then
    module unload cuda/11.8.0
fi
set -u
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
run_dir="project/eval_logs/parallel_5v5_${SLURM_JOB_ID:-local-$$}"
seed_args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    seeds=(10 20 30)
    if [[ ! "$SLURM_ARRAY_TASK_ID" =~ ^[012]$ ]]; then
        printf 'Use --array=0-2 for training seeds 10, 20 and 30.\n' >&2
        exit 2
    fi
    seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
    run_dir="project/eval_logs/parallel_5v5_${SLURM_ARRAY_JOB_ID}/seed_${seed}"
    seed_args=(--seed "$seed")
fi
"${MESSI_PYTHON:-"$HOME/miniconda3/envs/messi/bin/python"}" -u \
    -m project.train_parallel_5v5 \
    --output "$run_dir" "$@" "${seed_args[@]}"
printf '[COMPLETED] job=%s finished_at=%s\n' "${SLURM_JOB_ID:-local}" "$(date -Is)"
