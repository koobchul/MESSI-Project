#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --partition=gpu6
#SBATCH --job-name=compare-ppo-11v11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --output=./compare-ppo-11v11.%A_%a.%N.out
#SBATCH --error=./compare-ppo-11v11.%A_%a.%N.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
seed=$((101 + SLURM_ARRAY_TASK_ID))
output="project/eval_logs/pass_reward_ppo_compare_${SLURM_ARRAY_JOB_ID}/seed_$seed"
exec bash project/run_pass_reward_ppo_11v11.sbatch \
    --evaluate-only --output "$output" --eval-seeds "$seed" \
    --evaluation-actor trained_seed_0 project/eval_logs/pass_reward_ppo_1089338/baseline/checkpoint.pkl \
    --evaluation-actor trained_seed_1 project/eval_logs/pass_reward_ppo_1089445/baseline/checkpoint.pkl \
    --evaluation-actor trained_seed_2 project/eval_logs/pass_reward_ppo_1089447/baseline/checkpoint.pkl "$@"
