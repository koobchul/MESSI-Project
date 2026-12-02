#!/bin/bash -l
# 사용할 노드 수
#SBATCH --nodes=1
# 작업을 제출할 파티션
#SBATCH --partition=gpu6
# squeue에 표시되는 작업 이름
#SBATCH --job-name=reward-11v11
# 실행할 태스크 수
#SBATCH --ntasks=1
# 태스크당 요청하는 CPU 수
#SBATCH --cpus-per-task=3
# 노드당 요청하는 GPU 수
#SBATCH --gres=gpu:1
# 표준 출력 로그 (%N은 노드 이름, %j는 잡 ID)
#SBATCH --output=./reward-11v11.%N.%j.out
# 표준 오류 로그 (%N은 노드 이름, %j는 잡 ID)
#SBATCH --error=./reward-11v11.%N.%j.err
set -eo pipefail

# Submit from the repository root. Override allocation options on the sbatch command line.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
config=project/reward_tuning_11v11.example.json
output="project/eval_logs/reward_tuning_gpu_${SLURM_JOB_ID:-local-$$}"
if [[ $# -gt 0 && $1 != -* ]]; then
    if [[ $# -lt 2 || $2 == -* ]]; then
        echo "usage: $0 [REWARD_CONFIG OUTPUT_DIR] [batch options]" >&2
        exit 2
    fi
    config=$1
    output=$2
    shift 2
fi

printf 'start at: %s\nnode: %s\njobid: %s\n' "$(date)" "$HOSTNAME" "${SLURM_JOB_ID:-local}"
# messi 가상환경에 설치된 JAX의 CUDA 라이브러리를 사용합니다.
if [[ ":${LOADEDMODULES:-}:" == *:cuda/11.8.0:* ]]; then
    module unload cuda/11.8.0
fi
set -u

python_bin=${MESSI_PYTHON:-"$HOME/miniconda3/envs/messi/bin/python"}
printf 'python: %s\n' "$python_bin"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
exec "$python_bin" -u -m project.check_reward_tuning_11v11_seeds \
    --reward-config "$config" --output "$output" "$@"
