"""실제 5v5 규칙 정책 경기와 baseline 보상을 연결하는 짧은 CPU 진단."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import jax

from footballworld.policies import make_rule_based_policy
from project.envs.messi_5v5 import make_5v5_env
from project.envs.reward_baseline import BaselineWeights, compute_baseline_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter


def main():
    # 실행 스텝 수·난수 시드·결과 경로를 지정합니다. 학습이나 체크포인트 갱신은 하지 않습니다.
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('/tmp/baseline_reward_check.json'))
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('--steps must be positive')
    # 실행 시작 당시 소스 해시를 보관합니다. 이후 주석만 바뀌어도 파일 해시는 달라집니다.
    files = ['project/envs/reward_baseline.py', 'project/envs/reward_baseline_adapter.py',
             'project/envs/messi_5v5.py', 'src/footballworld/environment/api.py',
             'project/check_baseline_reward.py']
    source_hashes = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
    # 기존 5v5 명단·배치를 유지하고 양 팀 행동은 기존 규칙 정책으로 생성합니다.
    env, reset = make_5v5_env(args.seed)
    policy = make_rule_based_policy(env)
    roster = env.roster_metadata_si(reset.rollout)
    policy_state = policy.initialize(env.observe_all_si(reset.rollout), roster)
    # 정책과 실제 사건을 반환하는 환경 step은 각각 JIT 컴파일합니다. 첫 실행은 시간이 걸립니다.
    choose = jax.jit(lambda r, p: policy.step(env.observe_all_si(r), roster, p, jax.random.key(args.seed)))
    advance = jax.jit(lambda r, a, k: env.step_with_events(r, reset.setup, a, k))
    # 각 팀의 공격 방향과 패스 이력을 독립적으로 관리하기 위해 어댑터를 두 개 생성합니다.
    adapters = [BaselineRewardAdapter(env, team=t) for t in (0, 1)]
    rollout = reset.rollout
    rows = []
    print('Compiling policy and eventful environment step...', flush=True)
    # 경기 상태 → 규칙 정책 행동 → 실제 환경 전환 → 보상 입력 → 보상 계산 순서입니다.
    for step in range(args.steps):
        decision = choose(rollout, policy_state)
        policy_state = decision.state
        # 스텝마다 키를 결정적으로 분리하여 같은 시드로 같은 난수 흐름을 재현합니다.
        result = advance(rollout, decision.action, jax.random.fold_in(jax.random.key(args.seed+1), step))
        # 상태를 갱신하기 전에 전환 전 상태와 전환 결과를 함께 전달해야 합니다.
        for team, adapter in enumerate(adapters):
            signals = adapter.signals(rollout.state, result)
            reward = compute_baseline_reward(signals)
            # 최종 보상뿐 아니라 원시 신호·항목별 기여도 함께 저장해 오지급을 추적합니다.
            rows.append({'tick': int(rollout.state.control_tick), 'team': team,
                         'signals': asdict(signals), 'reward': asdict(reward)})
        rollout = result.rollout
        if (step+1) % 32 == 0:
            print(f'{step+1} steps checked', flush=True)
        if bool(result.done):
            break
    # 제한된 길이의 진단 결과입니다. 승률 평가나 전체 경기 성능의 증거로 해석하지 않습니다.
    # 시드·백엔드·계수·명단·코드 해시를 결과에 넣어 실행 조건을 남깁니다.
    report = {'diagnostic_only': True, 'seed': args.seed, 'backend': jax.default_backend(),
              'jax_version': jax.__version__, 'steps': len(rows)//2,
              'configuration': repr(env), 'weights': asdict(BaselineWeights()),
              'policy_configuration': repr(policy.config),
              'threefry_partitionable': bool(jax.config.jax_threefry_partitionable),
              'initial_roster': {'team_id': roster.team_id.tolist(), 'player_id': roster.player_id.tolist()},
              'final_score': rollout.state.score.tolist(),
              'adapter': {'pressure_scale_m': 10., 'pass_timeout_seconds': 5.},
              'source_sha256': source_hashes,
              'rows': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # JSON은 주석 문법이 없어 코드 설명은 이 파일에 둡니다. NaN/무한대 저장은 거부합니다.
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    # 콘솔에는 전체 경기 기록 대신 주요 연결 검증 횟수만 출력합니다.
    print(json.dumps({'report': str(args.output), 'steps': len(rows)//2,
                      'open_play_rows': sum(r['signals']['open_play_transition'] for r in rows),
                      'nonzero_reward_rows': sum(r['reward']['total'] != 0 for r in rows),
                      'events': {k: sum(r['signals'][k] for r in rows)
                                 for k in ('completed_pass', 'shot', 'tackle')}}), flush=True)


if __name__ == '__main__':
    main()
