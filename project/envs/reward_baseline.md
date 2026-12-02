# Standalone baseline reward prototype

Retained: FootballWorld authoritative goal reward (+1/-1), including score
multiplicity, is passed through. Goal/reset transitions suppress shaping to
avoid placement artifacts. Old reward modules and training entry points remain
unchanged. Reference: docs/environment/reward.md, tests/test_goal_reward.py,
project/envs/reward.py, project/envs/reward_v3.py and their tests.

Changed: a separate host-side, scalar formula adds possession-conditioned signed
progress, completed passes in any direction, actual goal-directed shots, pressure change,
contest recoveries and opponent progress. This permits isolated formula review
without growing the JAX physics/rules graph. This is heuristic shaping; optimal
policy invariance is not claimed.

All weights are experimental DESIGN_PRIOR values, not measured football
constants (see docs/reproducibility/environment-coefficient-audit.md).
Initial lambda_A=lambda_D=0.1; progress and opponent progress weights=1;
pass, shot, pressure and tackle weights=0.1. These are uncalibrated starting
values, not a performance claim. Pressure distance scale is adapter-owned and
must be explicitly selected and recorded before rollout integration.

Signal units and caller requirements are documented in BaselineSignals. At the initial formula-only stage, no
state-to-event adapter existed: pass tracking, shot geometry, tackle causal
attribution, deduplication and reset detection were deferred until the environment adapter stage described below. An action request is not an event receipt.
This host prototype is not JIT-compatible and is not connected to PPO.

Validation: PYTHONPATH=src:. python -m unittest
project.tests.test_reward_baseline -v : 8 passed. Synthetic formula tests only;
no real-match, JIT, runtime or policy-quality claims. Active Python lacks JAX,
so environment integration tests were not run. No physics hot path changed.

## Environment adapter (functional extension)

`reward_baseline_adapter.py` now converts authoritative SI state plus
`step_with_events` telemetry into BaselineSignals on the host. It keeps a single
pending pass with actor/origin/control-tick, clears it on resets, timeout or
intervening opponents, and requires verified control by a different teammate.
The default pass timeout (5 seconds) and pressure distance (10 m) are explicit
DESIGN_PRIOR choices. Pressure applies only to the same opposing carrier;
progress excludes observed kick releases and opposing contacts. A tackle needs
OUTCOME_TACKLE_WON and verified recovery from opposing possession. The existing
verified_controlled_carrier helper is reused for its physical reach/height/team
checks; restart retouch restrictions are additionally excluded.

Shots require an actual SHOT release and a final-velocity straight ray crossing
the goal aperture, with no subsequent observed ball contact. This is a bounded
geometric proxy, not an official shot-on-target or trajectory prediction: it
ignores future gravity, drag, saves and spin and may miss within-frame events.
Pass/possession detection is conservative at control-frame boundaries; full
substep possession reconstruction is not implemented. One Boolean event signal
per frame cannot count multiple successes. These limits must be reconsidered
before making training-quality claims.

The adapter and diagnostic use privileged reward-only telemetry, never extra
actor inputs. They do not change FootballWorld physics/rules, existing reward
modules or PPO behavior. Host synchronization and eventful capture are suitable
for this diagnostic, not a throughput-ready JIT training implementation.

Reproduce using the existing messi Conda Python:

```sh
JAX_THREEFRY_PARTITIONABLE=0 JAX_PLATFORMS=cpu PYTHONPATH=src:. \
/home1/1nhyo/miniconda3/envs/messi/bin/python -m unittest \
project.tests.test_reward_baseline project.tests.test_reward_baseline_adapter -v

JAX_THREEFRY_PARTITIONABLE=0 JAX_PLATFORMS=cpu PYTHONPATH=src:. \
/home1/1nhyo/miniconda3/envs/messi/bin/python -m project.check_baseline_reward \
--steps 1024 --seed 0 --output project/eval_logs/baseline_reward_connected_seed0.json
```

The first environment invocation failed before reset because modern JAX defaults
to partitionable Threefry; reruns explicitly retain FootballWorld's required
non-partitionable seeded randomness contract. No dependency installation or
Slurm submission was performed. Ruff is unavailable in the active environments.


## Completed connection validation receipt

Final command above: 18 tests passed (8 formula + 10 adapter). The added
pressure fixture initially failed because another kickoff teammate was already
nearest; the fixture now isolates the approaching player. No expected reward
was relaxed. Python compilation and git diff --check passed; Ruff was not run
because it is not installed.

Seed 0, CPU, JAX 0.10.2, existing fixed 5v5 roster and rule policy, 1,024
control steps: 2,048 team rows, 1,962 open-play rows, 635 nonzero total rewards,
12 completed forward passes, 4 successful tackle recoveries, zero rewarded
shots, final score 0:0. These counts combine both team slots. Report:
project/eval_logs/baseline_reward_connected_seed0.json. Verified finite values,
component sums, reset guards and SHA-256 equality for all recorded source files.
This bounded dirty-worktree run is diagnostic, not an authoritative full match
or policy-performance result. Goal/shot behavior is covered by constructed
transition tests, not observed in this natural rollout. Training remains
unconnected. No environment physics/rules or existing reward behavior changed.


## 한국어 코드 설명과 결과 파일

보상 계산기, 환경 연결 어댑터, 진단 실행 스크립트, 두 테스트 파일에
각 입력의 의미와 계산·검증 순서를 설명하는 한국어 주석을 추가했습니다.
이번 편집은 설명 주석만 변경했으며 보상식·계수·판정 로직은 유지합니다.
Python 구문 컴파일은 통과했습니다. 주석만 변경했으므로 경기 실행과
기능 테스트는 반복하지 않았습니다.

JSON 결과 파일은 주석을 지원하지 않아 변경하지 않았습니다. 해당 파일의
source_sha256은 실제 진단 실행 당시 코드를 가리킵니다. 이후 한국어 주석을
추가한 현재 파일은 해시가 달라질 수 있으며, 이전 결과의 해시를 새 값으로
덮어써 재실행한 것처럼 표시하지 않습니다.


## Completed-pass definition correction

The pass-direction condition was removed to match the requested baseline:
C_t = 1 when an actual pass is controlled by a different teammate, regardless
of forward, sideways or backward direction. Ball progress remains a separate
term; all weights, physical control verification, pending-pass timeout,
intervening-contact guards and reset handling are retained. This corrects an
unrequested forward-only restriction, without changing the physics/rules JAX
step or adding new compiled work. The pass origin remains diagnostic provenance.

The existing 1,024-step JSON and its forward-pass counts describe the earlier
implementation and were not overwritten or relabeled as a run of this change.

Correction validation: the documented CPU unittest command passed 19 tests
(8 formula + 11 adapter), including forward/sideways/backward receipt cases,
no duplicate payout, no prior pass, self-reception and opponent interception.
`git diff --check` passed. No new match or PPO training was run for this change.

## 기존 골키퍼 보상 이식

reward_baseline.py에 GoalkeeperWeights, GoalkeeperReward,
compute_goalkeeper_reward 및 assign_baseline_role_rewards를 추가했습니다.
보상 계수는 이전 릴리스 reward11.py의 GK 구간을 보존한 호환성·설계 prior입니다.
환경 물리·규칙, 필드 baseline 수식과 계수는 유지합니다. 호스트 계산과 역할별
보상 배정을 추가한 이유는 우리 팀 골키퍼에 필드 공격·수비 보상 대신 기존 GK
목적을 적용하기 위해서입니다. JAX physics step이나 PPO 수집기에는 추가하지 않았습니다.

GK 식(기존 기본 gamma=0.995, dt=실제 제어 주기):
- 복귀/위치: -dt * (0.002 * 페널티 에어리어 이탈 + 0.0005 * max(골문 중앙 거리-5m, 0)).
- 지역 접근: 양 상태의 낮고 느린 골문 근처 공 조건 충족 시 0.05*(gamma*phi_next-phi), phi=exp(-GK와 공 거리/3m).
- 획득/캐치: 정책 유래 실제 CATCH이면 0.2, 그렇지 않고 기존 valid 조건 충족 시 0.2*(gamma*next_possession-possession).
- 유지: 기존 valid 조건에서 양쪽 GK 제어 점유가 유지되면 0.002*dt.
- 합계: 환경 득실점 + 위 네 항목. 필드 baseline을 추가로 더하지 않습니다.

이전 항목별 적용 조건을 유지하며, terminal_frozen 행만 전체 0으로 차단합니다.
선수별 배정은 팀·골키퍼 메타데이터로 선택하고 상대 및 비활성 선수는 0입니다.
11v11 실행 파일에서만 연결되며 기존 5v5 진단 파일은 변경하지 않았습니다.

골키퍼 이식 검증 완료: JAX_PLATFORMS=cpu JAX_THREEFRY_PARTITIONABLE=0
PYTHONPATH=src:. /home1/1nhyo/miniconda3/envs/messi/bin/python -m unittest
project.tests.test_reward_baseline project.tests.test_reward_baseline_adapter
project.tests.test_reward_baseline_goalkeeper -v : 24 passed.
새 테스트는 원본 파일에서 GK 계산 구간과 helper만 추출해 수치 비교하고,
캐치 후 GK_HOLD, 정책 유래 사건 필터, 역할별 배정, 종료 후 동결을 확인합니다.
최초 비교 시 테스트 추출 harness에 원본 지역 변수 p,c 초기화가 누락되어
NameError가 발생했으며 harness를 수정한 뒤 전체 검증을 통과했습니다.
세 Python 파일의 AST 문법 검사 및 git diff --check 통과.
경기·정책 실행·GPU·Slurm·PPO 학습은 수행하지 않았습니다.
Ruff는 기존 환경에 없어 실행하지 않았습니다. 이전 경기 결과 파일은 변경하지 않았습니다.

## 첫 터치 이후의 패스 수신

실제 패스 킥 이후 공에 닿은 동료의 제어가 아직 확인되지 않으면 호스트
어댑터가 그 선수 슬롯을 기억합니다. 다른 선수가 개입하기 전에 같은 동료의
제어가 확인되면 그 프레임에 성공으로 한 번 집계합니다. 기존 즉시 수신 판정,
성공 패스 계수, 5초 추적 시간, 경기 재시작 시 초기화 조건은 유지합니다.
추적 중 다른 선수의 접촉이나 새 킥이 발생하면 이전 패스 추적을 종료합니다.
JAX 물리·규칙 전환 및 골키퍼 보상식은 이 변경의 영향을 받지 않습니다.

Slurm CPU 잡 `1103871`에서 보상 관련 단위 테스트 26개를 통과했습니다.
11대11 합성 전환 진단의 즉시 제어, 접촉 없는 한 프레임 지연, 첫 터치 이후
한 프레임 지연이 각각 성공 1회와 패스 보상 `+0.01`을 기록했습니다.
새 검증 결과는 `project/eval_logs/pass_reception_check_delayed_control_fixed/summary.json`에
저장했습니다. 해당 결과는 구성한 전환의 보상 판정 근거입니다. 풀경기나 학습은
실행하지 않았으며 이전 진단 결과는 실행 당시 소스 해시와 함께 보존했습니다.

## 전진 패스와 상대 패스 차단을 더한 비교 보상

`reward_fine_grained.py`의 `compute_fine_grained_reward`는 기존
`compute_baseline_reward`의 반환값에 두 항목을 더합니다. 기존 공격·수비 계수와
골키퍼 보상, FootballWorld 물리·규칙을 그대로 사용합니다. 새 호스트 어댑터는
동일한 전환에서 `FineGrainedReward.baseline`, 두 보너스, `total`을 비교할 수
있도록 기존 baseline 어댑터의 성공 패스 판정을 재사용합니다.

- 전진 패스 `F_t`는 실제 패스 킥 위치부터 동료의 제어 확인 프레임까지 공의
  공격 방향 변위가 `min_forward_m`보다 클 때 1입니다. 기본 문턱은 `0m`이고
  첫 터치 후 같은 선수가 수습한 경우도 기존 수신 판정을 따릅니다.
- 차단 `I_t`는 상대의 실제 `PASS` 킥 이후 우리 선수의 `OUTCOME_INTERCEPTION`
  접촉을 확인하고, 같은 선수가 제어를 확립할 때 1입니다. 다른 선수 접촉,
  새 킥, 추적 시간(기본 5초) 초과, 플레이 중단으로 기존 추적을 종료합니다.
  슛·클리어링과 단순 태클은 이 보너스의 대상이 아닙니다.
- `w_F = w_I = 0.005`는 실험용 초깃값입니다. 두 항은 최종 보상에 직접 더하고,
  계수를 모두 0으로 설정하면 기존 baseline과 동일합니다.

Slurm CPU 잡 `1104254`에서 아래 테스트 26개를 통과했습니다. 전·횡·백패스와
지연 수신, 동일 프레임 킥·수신, 상대 패스 차단 후 제어, 개입으로 끊긴 차단,
득점·재시작·패딩에서의 보너스 차단을 확인했습니다. 이 변경은 별도 런너에
연결하기 위한 모듈이며 기존 학습 잡에는 적용하지 않았습니다.

```bash
srun -p cpu1 -c 2 --time=00:05:00 env JAX_PLATFORMS=cpu JAX_THREEFRY_PARTITIONABLE=0 PYTHONPATH=src:. python -m unittest project.tests.test_reward_fine_grained project.tests.test_reward_baseline_adapter project.tests.test_reward_baseline
```

### 5v5 전환별 비교 진단

`sbatch project/check_fine_grained_reward_5v5.sbatch`로 5v5 규칙 정책 간
경기의 첫 4,096스텝을 확인합니다. `--steps 0`은 환경 종료까지 진행하고
`--fixtures-only`는 구성한 장면만 검사합니다. 한 경기의 동일 전환마다 양 팀의
기존 baseline 결과와 fine-grained 보상을 비교합니다. `summary.json`에는
팀별 사건 수·보상 합계와 구성 장면 결과를, `events.jsonl`에는 자연 경기의
킥·접촉·수신과 해당 프레임의 보너스를 저장합니다. 학습 정책이나 체크포인트를
갱신하지 않습니다.

Slurm CPU 잡 `1104849`의 구성 장면 5개가 통과했습니다. 첫 터치 후 제어한
전진 패스는 `0.010 → 0.015`, 횡·백패스는 `0.010 → 0.010`, 상대 패스 차단은
`0 → 0.005`, 상대 슛 제어는 `0 → 0`이었습니다. 첫 접촉과 제어 유지
프레임의 추가 지급은 모두 0이었습니다. 결과는
`project/eval_logs/fine_grained_reward_5v5_fixtures_validation/summary.json`에 있습니다.
이 기록은 구성한 사건에 대한 판정 검증입니다.
