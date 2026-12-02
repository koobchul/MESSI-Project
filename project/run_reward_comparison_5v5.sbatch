#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu4
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH --job-name=reward-compare-5v5
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
run_dir="project/eval_logs/reward_comparison_5v5_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$run_dir/logs"
exec >>"$run_dir/logs/task_${SLURM_ARRAY_TASK_ID}.${HOSTNAME}.out" \
     2>>"$run_dir/logs/task_${SLURM_ARRAY_TASK_ID}.${HOSTNAME}.err"
printf 'job=%s task=%s started_at=%s\n' "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(date -Is)"

if [[ ":${LOADEDMODULES:-}:" == *:cuda/11.8.0:* ]]; then
    module unload cuda/11.8.0
fi
set -u
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
"${MESSI_PYTHON:-"$HOME/miniconda3/envs/messi/bin/python"}" -u \
    -m project.run_reward_comparison_5v5 --output "$run_dir" --task "$SLURM_ARRAY_TASK_ID" "$@"
printf '[COMPLETED] job=%s task=%s finished_at=%s\n' "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(date -Is)"
