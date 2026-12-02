"""한 번의 명령으로 고정 길이 11v11 경기 3개를 순차 실행하고 결과를 모읍니다.

기본값은 45분 분량의 제어 스텝, 경기 시드 0/1/2, 모델 초기화 시드 0입니다.
학습이나 배치 GPU 병렬 처리가 아닌, 동일한 초기 Actor의 세 경기 보상 진단입니다.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from project.reward_tuning_11v11 import parse_candidates


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs=3, default=[0, 1, 2])
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--minutes", type=float, default=45.)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reward-config", type=Path, help="모든 경기에 적용할 보상 후보 JSON")
    args = parser.parse_args()
    # 모든 자식 프로세스가 실험 도중 편집되지 않은 같은 설정을 읽도록 복사합니다.
    try:
        config_text = args.reward_config.read_bytes() if args.reward_config is not None else None
        _, tuning = parse_candidates(config_text)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        parser.error(f"--reward-config: {error}")
    if len(set(args.seeds)) != 3:
        parser.error("서로 다른 경기 시드 3개를 지정하세요.")
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        parser.error("--minutes는 유한한 양수여야 합니다.")

    # 결과 덮어쓰기를 막고 자식 프로세스에서도 같은 절대 경로를 사용합니다.
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "diagnostic_only": True, "seeds": args.seeds, "model_seed": args.model_seed,
        "minutes_as_control_steps": args.minutes, "execution": "sequential_subprocesses",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    config_snapshot = output / "reward_config.json"
    if config_text is not None:
        config_snapshot.write_bytes(config_text)
        manifest["reward_tuning"] = tuning
    (output / "group_configuration.json").write_text(json.dumps(manifest, indent=2))
    matches = []

    for index, seed in enumerate(args.seeds, start=1):
        # 현재 활성화된 Python/JAX 환경을 그대로 사용합니다. CUDA 설정도 상속합니다.
        # 별도 프로세스로 실행하므로 각 경기 시작 시 컴파일이 다시 발생할 수 있습니다.
        match_dir = output / f"seed_{seed}"
        command = [
            sys.executable, "-u", "-m", "project.check_baseline_reward_11v11",
            "--minutes", str(args.minutes), "--seed", str(seed),
            "--model-seed", str(args.model_seed), "--output", str(match_dir),
        ]
        if tuning is not None:
            command.extend(["--reward-config", str(config_snapshot)])
        print(f"\n=== {index}/3 경기: seed={seed}, model_seed={args.model_seed} ===", flush=True)
        # 출력을 터미널에 그대로 보여줍니다. 실패하면 이전 결과를 남긴 채 묶음 실행을 중단합니다.
        subprocess.run(command, cwd=ROOT, check=True)
        summary = json.loads((match_dir / "summary.json").read_text())
        matches.append({"seed": seed, "output": str(match_dir), **summary})

        # 경기 하나가 끝날 때마다 중간 집계를 저장해 앞선 경기 결과를 확인할 수 있게 합니다.
        group = {**manifest, "completed_matches": len(matches), "matches": matches}
        (output / "group_summary.json").write_text(
            json.dumps(group, indent=2, ensure_ascii=False, allow_nan=False)
        )

    print("\n=== 세 경기 완료 ===", flush=True)
    for match in matches:
        home = match["teams_baseline_reference"][0]
        print(f"seed={match['seed']} steps={match['steps']} score={match['score']} "
              f"field_reference={home['total']:.6f} "
              f"GK={match['home_goalkeeper']['total']:.6f}", flush=True)
    print("묶음 결과:", output / "group_summary.json", flush=True)


if __name__ == "__main__":
    main()
