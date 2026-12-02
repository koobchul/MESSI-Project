#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu6
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=42:00:00
#SBATCH --array=0-2
#SBATCH --job-name=5v5-to-11v11
#SBATCH --output=./5v5-to-11v11.%A_%a.out
#SBATCH --error=./5v5-to-11v11.%A_%a.err
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ":${LOADEDMODULES:-}:" == *:cuda/11.8.0:* ]]; then
    module unload cuda/11.8.0
fi
set -u
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0

if [[ $# -eq 0 || ! "${SLURM_ARRAY_TASK_ID:-}" =~ ^[012]$ ]]; then
    printf 'Usage: sbatch --array=0-2 %s <5v5 array result directory> [11v11 training options]\n' "$0" >&2
    exit 2
fi
seeds=(10 20 30)
seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
pretraining="$1/seed_$seed"
shift
python="${MESSI_PYTHON:-"$HOME/miniconda3/envs/messi/bin/python"}"
checkpoint="$pretraining/checkpoint_final.pkl"
metadata="$("$python" - "$pretraining/summary.json" "$seed" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
reward = report["field_reward"]
mode = report.get("field_actor_mode", "shared")
if (report["status"] != "complete" or report["formation_5v5"] != "2-1-1"
        or report["players_per_team"] != 5 or report["seed"] != int(sys.argv[2])
        or report["max_steps_per_match"] is not None or report["final_checkpoint"] != "checkpoint_final.pkl"
        or report["completed_sets"] != report["sets_per_seed"]):
    raise SystemExit("Expected a completed full-duration 5v5 2-1-1 run")
if reward not in ("baseline", "fine-grained") or mode not in ("shared", "position"):
    raise SystemExit("Invalid field reward or actor mode in the 5v5 run")
print(report["scheduled_matches"], reward, mode)
PY
)"
read -r offset reward actor_mode <<<"$metadata"
run_dir="project/eval_logs/transfer_11v11_${SLURM_ARRAY_JOB_ID}/seed_$seed"
"$python" -u -m project.train_fresh_role_series_11v11 "$@" \
    --players-per-team 11 --seed "$seed" --output "$run_dir" --field-reward "$reward" --field-actor-mode "$actor_mode" \
    --init-from-5v5 "$checkpoint" --match-seed-offset "$offset"
printf '[COMPLETED] job=%s seed=%s finished_at=%s\n' "$SLURM_JOB_ID" "$seed" "$(date -Is)"
