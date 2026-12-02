#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --partition=gpu6
#SBATCH --job-name=fresh-role-11v11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=42:00:00
#SBATCH --array=0-2
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
run_dir="project/eval_logs/fresh_role_ppo_${SLURM_ARRAY_JOB_ID}"
log_dir="$run_dir/logs"
mkdir -p "$log_dir"
# 쓰기 전 잡 ID 폴더를 만든 뒤 시드별 stdout과 stderr를 모읍니다.
exec >>"$log_dir/seed_${SLURM_ARRAY_TASK_ID}.${HOSTNAME}.out" \
     2>>"$log_dir/seed_${SLURM_ARRAY_TASK_ID}.${HOSTNAME}.err"
printf 'job=%s seed=%s node=%s started_at=%s\n' \
    "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$HOSTNAME" "$(date -Is)"
if [[ ":${LOADEDMODULES:-}:" == *:cuda/11.8.0:* ]]; then
    module unload cuda/11.8.0
fi
set -u
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
if "${MESSI_PYTHON:-"$HOME/miniconda3/envs/messi/bin/python"}" -u \
    -m project.train_fresh_role_series_11v11 --seed "$SLURM_ARRAY_TASK_ID" \
    --output "$run_dir/seed_${SLURM_ARRAY_TASK_ID}" "$@"; then
    printf '[COMPLETED] job=%s seed=%s finished_at=%s\n' "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(date -Is)"
else
    status=$?
    printf '[FAILED] job=%s seed=%s exit_code=%s finished_at=%s\n' \
        "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$status" "$(date -Is)" >&2
    exit "$status"
fi
