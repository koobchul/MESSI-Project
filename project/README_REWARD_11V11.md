# 새 11v11 Actor 대 규칙 정책: baseline 보상 진단

`check_baseline_reward_11v11.py`는 우리 팀(팀 0)의 11명 전체를 새 공유 MLP
Actor로, 상대 팀(팀 1)을 FootballWorld 규칙 정책으로 움직입니다.
Actor는 기존 MLPActorBackbone/HybridActionHead와 표준 관측 인코더를 재사용해
11v11 입력 차원에 맞게 초기화합니다. 무작위 초기화된 가중치는 고정됩니다.
PPO 학습이나 5v5 체크포인트 전이는 없습니다. 샘플링은 스텝별 독립 키를 사용합니다.

기존 릴리스의 vendor/project/envs/messi_11v11.py에서 make_env를 불러오므로
4-4-2 배치, 명단, 기본 경기 규칙을 유지합니다. 보관본 전체를 sys.path에 넣지 않고
환경 모듈만 고유 이름으로 로드해 새 보상 코드와의 이름 충돌을 피합니다.

변경 이유: 기존 5v5 규칙 정책 간 진단과 달리 11v11에서 신경망 행동과 상대의
규칙 행동을 팀별로 선택해 실행하는 연결을 확인하기 위함입니다.
combine_team_actions의 기존 팀별 선택 동작을 재사용합니다. 환경 물리·규칙,
기존 실행 파일과 baseline 보상식·계수·사건 판정은 수정하지 않았습니다.
알려진 패스 추적 오류와 보조 보상의 설계 한계도 현재 보상 버전에 그대로 남습니다.
보상 계수 및 압박 거리·패스 추적 시간은 측정값이 아닌 실험용 설계 prior입니다.

실제 경기 사건은 보상 계산에만 쓰며 Actor에는 들어가지 않습니다. CSV 기록과
Python/NumPy 보상 처리는 호스트에서 수행합니다. 이 방식은 처리량 최적화를 한
PPO 학습 경로가 아닙니다. GPU 두 개가 보여도 모델·환경을 자동 분산하지 않습니다.

사용자 실행 예:

```bash
export PYTHONPATH=src:.
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
python -m project.check_baseline_reward_11v11 --steps 128 --seed 0 \
  --output project/eval_logs/neural11_smoke_seed0
```

`--steps 1024`는 제한된 구간, `--steps 0`은 환경 종료까지 실행합니다.
같은 output 디렉터리는 덮어쓰지 않으므로 새 경로를 지정합니다.
configuration.json은 시드·환경·명단·모델 차원·코드 해시를,
rewards.csv는 스텝별 팀 신호·보상을, summary.json은 결과 집계를 저장합니다.
initial_actor.pkl은 최초 추론용 Actor이며 전체 PPO 학습 체크포인트가 아닙니다.

검증: AST 기반 문법 검사와 git diff --check만 통과했습니다.
사용자가 직접 실행하기를 요청했으므로 환경 초기화·경기·테스트·Slurm 제출은
수행하지 않았습니다. 11v11 실행 성공이나 성능 개선을 주장하지 않습니다.

## 골키퍼 보상 분리

우리 팀 활성 필드 선수는 기존 baseline, 우리 팀 활성 골키퍼는 이전 reward11의
골키퍼 보상을 받도록 선택합니다. 신경망은 여전히 공유 Actor이고 가중치는 고정됩니다.
보상 분리는 별도 골키퍼 신경망이나 PPO 업데이트를 추가한 것이 아닙니다.

골키퍼 보상은 득실점 + 복귀/위치 벌점 + 근처 공 접근 + 획득/캐치 + 유지입니다.
이전 계수와 항목별 적용 조건을 보존하고, 종료 후 동결 스텝의 반복 벌점만 차단합니다.
특히 캐치 후 GK_HOLD 진입 시 캐치 보상을 유지하고, 캐치와 일반 획득 보상을
중복 지급하지 않습니다. 위치 벌점은 기존과 같이 전환 전 오픈플레이 기준이므로
득점 전환에도 적용될 수 있습니다. 필드 baseline의 득점 시 보조 보상 차단과 구분합니다.

rewards.csv: 양 팀 baseline 참고값 및 우리 GK 항목별 보상(gk_* 열).
player_rewards.csv: 우리 팀 선수별 실제 선택 보상(상대에게는 학습 보상 미배정).
summary.json: teams_baseline_reference는 비교용 팀 baseline이며,
home_goalkeeper와 home_player_returns가 역할별 결과입니다.

골키퍼 보상 추가 이후 검증: 보상식/어댑터/GK의 CPU 단위 테스트 24개 통과,
관련 Python 문법 검사 및 git diff --check 통과. 원본 GK 항목과의 비교를 포함합니다.
11v11 경기는 실행하지 않았습니다. 직접 확인하려면 새 output 경로로 실행하세요.

## 고정 45분 분량 × 3경기 묶음

```bash
export PYTHONPATH=src:.
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
python -m project.check_baseline_reward_11v11_group \
  --output project/eval_logs/neural11_45min_group_v0
```

기본 경기 시드는 0/1/2이고 모델 시드는 0으로 고정해 세 경기 모두 같은 초기
MLP 파라미터를 사용합니다. 경기별 행동 샘플링·환경 난수는 경기 시드로 달라집니다.
환경·보상식·골키퍼 역할 배정은 유지하고, 묶음 실행과 호스트 CLI만 추가했습니다.
기존 단일 경기 명령은 model-seed 생략 시 이전 초기화 키와 실행 경로를 유지합니다.

--minutes 45는 env.timebase.control_steps_for(2700)으로 변환합니다.
기본 dt=0.1초이므로 경기당 27,000스텝, 세 경기 합계 최대 81,000스텝입니다.
데드볼도 포함하며, 추가시간을 반영한 전반 종료나 실시간 45분을 뜻하지 않습니다.
환경이 먼저 종료되면 해당 경기만 조기 종료하며 이후 새 시드 경기를 진행합니다.

세 경기는 GPU 배치 병렬이 아닌 순차 자식 프로세스로 실행합니다. JIT 컴파일이
경기마다 다시 발생할 수 있습니다. 경기별 결과는 seed_0/seed_1/seed_2에 저장하고
각 경기 종료 후 group_summary.json에 집계합니다. 같은 output은 덮어쓰지 않습니다.
보상 버전 비교 때 같은 경기·모델 시드를 사용하세요. 업데이트는 수행하지 않습니다.

검증: 두 실행 파일의 AST 문법 검사와 git diff --check 통과.
사용자가 직접 실행하므로 경기·GPU·Slurm·PPO 실행은 하지 않았습니다.
이 변경은 보상식이나 물리 hot path를 바꾸지 않아 런타임 벤치마크는 수행하지 않았습니다.

## 같은 경기에서 보상식과 계수 비교

저장소 루트에서 실행합니다. Slurm 스크립트가 `messi` 환경의 Python을 직접 실행합니다.

양 팀을 규칙 정책으로 움직여 사건 판정부터 확인하려면 시드 하나로 실행합니다.

```bash
sbatch project/run_reward_tuning_11v11.sbatch --home-policy rule --seed 0
```

우리 팀은 FootballWorld 기본 전술 `juego_de_posicion`을 쓰고, 상대 전술 다섯
종과 각각 제어 시간 45분씩 경기합니다. `summary.json`에서
`home_contact_events`의 실제 패스·슛 릴리스와 태클 성공 기록을
`completed_passes`, `rewarded_shots`, `tackles`와 비교합니다.
전자는 환경의 접촉 사건 수이고, 후자는 추가 조건을 통과한 보상 신호가
있는 프레임 수입니다. `--seed 0`을 생략하면 기본 시드 0·1·2를 사용합니다.

기존 무학습 Actor 진단은 다음과 같이 실행합니다.

```bash
sbatch project/run_reward_tuning_11v11.sbatch
```

기본 보상 설정은 `project/reward_tuning_11v11.example.json`을 읽고 결과는
`project/eval_logs/reward_tuning_gpu_<잡ID>/`에 저장합니다.
다른 설정과 경로를 쓰려면 스크립트 이름 뒤에 JSON 경로와 결과 경로를 순서대로 넘깁니다.

이 명령은 GPU 한 개에서 경기 시드 0, 1, 2를 순차 실행합니다. 시드마다
규칙 기반 상대 다섯 팀과 치르는 11v11 경기를 한 JAX 배치로 돌리므로
총 15경기입니다. 모델 초기화 시드는 0으로 고정합니다. 시드별 결과는
`seed_0/`, `seed_1/`, `seed_2/`에 저장되며, 상위 `summary.json`에
시드와 상대 전술을 포함한 경기별 결과가 모입니다. 상대는 FootballWorld 전술 다섯 종
(`salida_lavolpiana`, `juego_de_posicion`, `gegenpress`, `catenaccio`,
`zona_mista`)을 각각 씁니다. 4-4-2 초기 명단, 경기 시드와 모델 시드는
각 배치 안에서 공유하고 경기 상태, 정책 상태, 패스 추적과 보상 누적은 경기별로 관리합니다.
기본 경기는 제어 스텝 기준 45분이며, 0.1초 간격이면 경기당 27,000스텝입니다.

기본 `--batch-mode vectorized`는 Actor, 상대 정책, 사건 포함 환경 전환을
경기 축으로 벡터화합니다. GPU 메모리나 컴파일 제약이 있으면
`--batch-mode bounded`를 인수 끝에 추가할 수 있습니다. 이 모드는 Actor를
배치로 평가하고, 상대 정책과 환경 전환은 JAX `lax.map`으로 처리합니다.
Slurm 스크립트는 기본으로 `gpu6`에서 노드 1개, CPU 3개, GPU 1개를
요청하고 `messi` 환경에 설치된 JAX CUDA 라이브러리를 사용합니다. 제출 디렉터리에
`reward-11v11.<노드>.<잡ID>.out`과 `.err`가 생성됩니다.
파티션과 시간 제한은 `sbatch` 옵션으로 덮어쓸 수 있습니다. 다른 Python이
필요하면 제출 전에 `MESSI_PYTHON`에 실행 파일 경로를 지정합니다.
기존 GPU 할당에서는 아래처럼 실행할 수 있습니다.

```bash
export PYTHONPATH=src:.
export JAX_PLATFORMS=cuda
export JAX_THREEFRY_PARTITIONABLE=0
srun python -u -m project.check_reward_tuning_11v11_seeds \
  --reward-config project/reward_tuning_11v11.example.json \
  --output project/eval_logs/reward_tuning_v2
```

짧은 연결 확인은 아래 명령으로 시드 하나만 128스텝씩 실행할 수 있습니다.

```bash
sbatch project/run_reward_tuning_11v11.sbatch --seed 0 --steps 128
```

다른 시드 묶음을 비교하려면 `--seeds 3 4 5`처럼 지정합니다. 한 경기만 자세히 기록하려면
`project.check_baseline_reward_11v11` 모듈에
`--minutes 45 --seed 0 --model-seed 0`을 지정합니다.

- 계수 실험은 예시 JSON을 복사해 `name`, `field`, `goalkeeper`를 편집합니다.
  생략한 계수는 현재 기준값을 사용합니다. 예시는 패스 계수 절반, 자체 점유 중
  후퇴 항 제거, GK 페널티 에어리어 이탈 벌점 절반을 각각 비교합니다.
- 새 필드 식은 `reward_tuning_11v11.py`의 `forward_progress_only`와
  `FIELD_FORMULAS`를 참고해 추가하고 JSON의 `field_formula`로 선택합니다.
  후보 함수는 `(signals, weights)`를 받아 `BaselineReward`를 반환합니다.
  입력 신호의 사건 판정과 압박·패스 추적 설정은 경기 내에서 공통입니다.
- 배치 `summary.json`의 `matches`에서 상대 전술별 점수, 실행 스텝,
  주요 사건 수와 `reward_comparison`을 확인합니다. 우리 팀 필드의
  득실점·공격·수비 및 GK의 위치·접근·획득/캐치·유지를 기준식과 비교합니다.
  필드 값은 팀 공통 보상 1개를 누적한 값입니다. 배치는 256스텝마다
  누적 요약을 저장합니다. 단일 경기 러너에서는 기준식의 프레임별 CSV와
  선수별 보상도 기록합니다. 설정 스냅샷과 적용 계수, 소스 해시는 실행 결과에
  저장됩니다.

같은 상태·사건에서 각 후보를 호스트에서 평가하므로 후보별 경기 재실행이
필요하지 않습니다. FootballWorld의 득실점, 재시작 시 필드 보조 보상 차단,
GK 역할 분리와 사건 판정을 유지합니다. 후보 계수는 실험용 설계값이며
GK 기본 계수는 이전 릴리스의 호환성 값입니다. Actor가 고정되어 있으므로
이 실험으로 확인하는 것은 보상의 크기와 구성입니다. 후보에 따른 경기력
변화는 정책을 각각 학습시킨 뒤 평가해야 합니다.

## PPO 정책에서 성공 패스가 적은 이유 확인

```bash
sbatch project/run_pass_reward_ppo_11v11.sbatch --diagnose-pass
```

PPO 비교와 같은 릴리스 필드 체크포인트, 규칙 기반 GK·상대, 경기 시드 0을
사용합니다. 학습 없이 초기 파라미터를 고정하고 2,048스텝을 진행합니다.
다른 길이는 `--diagnostic-steps`, 다른 시드는 `--seed`로 지정합니다.
결과는 `project/eval_logs/pass_reward_ppo_<잡ID>/summary.json`의
`rollout.pass_diagnostic`에 있습니다.

- `pass_available_player_frames`는 정책 관측의 패스 가능 선수-프레임 수입니다.
- `pass_requests`는 필드 선수가 실제 선택한 PASS 요청 수입니다.
- `pass_releases`는 해당 팀 필드 선수의 정책 유래 실제 패스 킥 수입니다.
  `matched_pass_requests`는 같은 프레임·선수의 킥과 연결된 요청 수입니다.
- `teammate_control_after_release`는 기존 패스 시간 한도 안에서 상대 접촉이나
  후속 킥 없이 다른 동료가 제어한 사례를 세는 진단 지표입니다.
  `rewarded_completed_pass_frames`는 기존 보상 어댑터가 성공으로 판정한 프레임 수입니다.
  집계 차이는 추가 조사 대상으로 보고, 각 차이를 판정 오류로 단정하지 않습니다.

`rollout.pass_request_receipts`에는 각 PASS 요청의 제어 틱, 선수 슬롯,
환경의 실행 사유와 플래그, 해당 프레임의 서브스텝 접촉을 기록합니다.
이 기록으로 관측의 패스 가능 힌트와 실제 접촉·킥 여부를 따로 확인할 수 있습니다.

경기 내용도 보관하려면 `--record-match`를 추가합니다.

```bash
sbatch project/run_pass_reward_ppo_11v11.sbatch --diagnose-pass --record-match
```

`match.jsonl`은 초기 상태 한 줄과 환경 전환마다 한 줄을 저장합니다. 선수 슬롯과
팀, 공·선수 위치, 양 팀 제출 행동, 실행 사유, 득점 및 재시작 상태, 접촉과
반칙·오프사이드·아웃 판정, 필드 보상 신호를 확인할 수 있습니다.
`summary.json`의 `pass_request_receipts`에서 찾은 `tick`으로 해당 전환을
조회할 수 있습니다. 위치는 미터 단위의 제어 프레임 기록이며 영상은 생성하지 않습니다.

우리 필드 선수가 공을 제어한 상태에서 첫 정책 행동을 확인하려면 아래처럼
실행합니다. 준비 단계에서 슬롯 8 앞에 루스볼을 배치하고 환경의 CONTROL로
실제 제어를 얻습니다. 이후에는 정책이 행동을 선택합니다. 이 실험은 킥오프
경기와 별도로 해석합니다.

```bash
sbatch project/run_pass_reward_ppo_11v11.sbatch --diagnose-pass --record-match \
  --controlled-start-slot 8 --diagnostic-steps 512
```

`summary.json`의 `controlled_start`에 첫 정책 프레임의 제어 선수와
PASS 가능 여부 및 선택 확률이 저장됩니다.

첫 정책 행동에서 공을 가진 슬롯 8의 패스만 지정하려면
`--first-pass-target-slot 4`를 추가합니다. 슬롯 4의 현재 위치를 향해
FootballWorld 규칙 정책의 기본 패스 세기와 발사각을 사용합니다.
다른 선수 및 이후 프레임의 행동은 기존 정책이 선택합니다.
`first_pass_override`는 지정한 행동의 출처와 대상을, `pass_request_receipts`는
환경이 실제로 적용한 결과를 기록합니다.

실제 동료 수신과 보상 지급만 검증하는 구성은 다음과 같습니다.

```bash
sbatch project/run_pass_reward_ppo_11v11.sbatch --diagnose-pass --record-match --controlled-start-slot 8 --first-pass-target-slot 7 --short-pass-fixture --diagnostic-steps 64
```

수신 선수를 패서 옆 약 3m에 배치합니다. 낮은 패스를 한 번 지정하고,
수신 선수는 CONTROL이 가능해질 때까지 대기한 뒤 한 번 시도합니다.
그동안 패서도 대기해 자기 패스를 다시 잡는 행동을 막습니다.
이 수치와 행동은 진단용 입력입니다. 킥, 제어, 보상은 실제 환경 전환과 기존
보상 어댑터에서 판정합니다. `scripted_receive_tick`은 CONTROL 요청 시점입니다.

## 기준 보상식의 PPO 예비 학습

```bash
sbatch project/run_pass_reward_ppo_11v11.sbatch --baseline-only
```

기본 예산은 학습 시드 0에서 27,000 제어 스텝이며, 256스텝 단위로 PPO를
갱신합니다. 마지막 청크는 남은 스텝만 사용합니다. 기존 학습 파일과 같은
릴리스 필드 체크포인트, 기본 킥오프, 규칙 기반 상대와 골키퍼를 사용합니다.
학습 대상은 우리 필드 선수 10명입니다. 환경이 먼저 끝나면 실제 실행 스텝을
기록합니다. 진단용 패스 및 수신 지정은 학습 모드에 들어가지 않습니다.

- `baseline/updates.jsonl`은 각 업데이트의 보상 항목별 합계, 절댓값 합계,
  0이 아닌 프레임 수, PPO 에포크별 손실·KL, 청크 종료 점수를 저장합니다.
- `summary.json`에는 초기 모델과 학습 결과의 평가를 함께 저장합니다.
  기본 평가 시드 101에서 같은 초기 경기 상태와 시드를 주고, 각 정책을
  27,000스텝까지 실행합니다. `--eval-seeds`, `--eval-steps`로 조절할 수 있습니다.
- 빠른 연결 확인은 `--baseline-only --train-steps 512 --eval-steps 512`입니다.
- 기준 실행과 Actor 학습률만 다르게 비교하려면 `--baseline-only
  --actor-learning-rate 1e-4`를 사용합니다. 기본 Actor 학습률과 Critic
  학습률은 각각 `3e-4`이며, 이 옵션은 Actor에만 적용됩니다.

## 필드 baseline과 기존 GK 보상으로 풀경기 PPO

```bash
sbatch project/run_role_reward_ppo_11v11.sbatch
```

필드와 골키퍼 Actor는 릴리스의 역할별 체크포인트에서 시작하고, 각각 별도
Critic과 PPO 상태를 사용합니다. 우리 필드 선수는 baseline, 우리 GK는
릴리스에서 이식한 기존 GK 보상을 받습니다. GK 이동은 릴리스의 골 에어리어
목표 변환을 재사용합니다. 상대는 FootballWorld 규칙 정책입니다.
킥오프에서 시작해 환경이 경기를 종료할 때까지 진행합니다. 짧은 확인은
`--max-steps 256`을 추가합니다.

잡별 결과의 `summary.json`은 실제 스텝 수, 종료 플래그, 역할별 파라미터
변화, 보상 항목과 GK 캐치를 기록합니다. `updates.jsonl`에는 역할별 PPO
에포크·KL·손실과 청크별 보상이 있습니다. 25,000스텝 경계를 넘는
업데이트와 경기 종료에서 역할별 체크포인트를 저장합니다.

## 체크포인트 없이 시작하는 3시드 × 6세트 × 5상대 학습

```bash
sbatch project/train_fresh_role_series_11v11.sbatch
```

배열 태스크 0·1·2는 각각 독립적인 새 필드 Actor, GK Actor, 두 Critic과
옵티마이저를 해당 시드에서 초기화합니다. 각 태스크는 GPU 1장으로 같은 4-4-2
명단을 사용하는 규칙 상대 전술 다섯 종을 같은 순서로 여섯 번 만납니다.
시드당 풀경기 30판, 세 시드 합계 90판이며 시드별 Slurm 시간 제한은 42시간입니다.
경기 순서는 Salida Lavolpiana, Juego de Posición, Gegenpress, Catenaccio,
Zona Mista입니다. 경기의 난수 시드는 `초기화 시드 + 3 × 경기 인덱스(0~29)`입니다.

각 경기 종료에서 **해당 시드의 이번 실행으로 만든** Actor, Critic 및
옵티마이저 상태를 저장하고, 다음 상대와의 경기는 이 상태에서 학습을 이어갑니다.
새 세트의 첫 경기는 직전 세트 마지막 체크포인트에서 시작합니다.
경기 환경과 규칙 정책 메모리는 새로 초기화합니다. 필드 baseline, 기존 GK 보상과
GK 이동 변환, Actor 학습률 `1e-4`를 유지합니다. 기본 실행은 환경 종료를 사용하며,
짧은 연결 확인은 `--sets-per-seed 1 --max-steps-per-match 256`을 추가합니다.

결과는 `project/eval_logs/fresh_role_ppo_<배열잡ID>/`에 모입니다.
`logs/`에는 시드와 노드별 `.out`·`.err`가 저장됩니다.
`seed_<시드>/summary.json`에는 세트와 경기 순서, 점수, 스텝, 역할별 보상과
업데이트 및 체크포인트 경로가 저장됩니다. 각 경기 하위 폴더에는 세부 PPO
로그와 체크포인트가 있습니다.

완료된 시드의 마지막 체크포인트에서 상대 다섯 팀을 한 바퀴 더 학습하려면
`--resume-series`에 그 시드 폴더를 전달합니다.

```bash
sbatch --array=0 --time=08:00:00 project/train_fresh_role_series_11v11.sbatch --resume-series project/eval_logs/fresh_role_ppo_1090839/seed_0
```

이 예시는 시드 0의 31~35번째 경기를 새 배열 잡 폴더에 기록합니다.
이전 경기 번호와 누적 학습 스텝을 이어가며, 기본 추가 세트 수는 1입니다.
`field_activity`는 필드 선수의 실제 패스·슛 릴리스, 태클 성공 기록,
오픈플레이에서 기록된 필드 점유 프레임 수를 별도로 집계합니다.

6세트 학습은 각 경기 폴더의 `field_pass_kicks.jsonl`에 필드 선수의 실제 PASS
킥을 한 줄씩 기록합니다. 킥 시점의 서브스텝, 재시작 종류(오픈플레이, 킥오프 등),
선수, 행동 출처, 이후 처음 확인된 제어 선수 또는 종료 사유(다음 킥, 재시작,
타임아웃 등)를 확인할 수 있습니다. 다음 제어는 최대 5초간 제어 프레임의
종료 상태에서 관측한 값으로, 기존 성공 패스 보상 판정과 별도입니다.
`seed_<시드>/summary.json`의 `field_pass_kicks`에 완료 경기 전체의 재시작별
킥과 후속 결과가 집계됩니다.

골키퍼와 필드 Actor를 모두 고정한 단일 체크포인트 진단은
`run_role_reward_ppo_11v11.sbatch`에 `--evaluate-checkpoint <경로>`,
`--opponent-plan <전술>`, `--trace-pass-reward`를 넘깁니다. 각 패스 킥
추적 구간의 프레임별 판정과 접촉은 `pass_reward_trace.jsonl`로 저장합니다.
`field_pass_kicks.jsonl`의 `outcome_tick`에 해당하는 판정은
`pass_reward_trace.jsonl`의 `next_tick`으로 찾을 수 있습니다.

킥오프 없이 패스 직전부터 보상 판정만 확인하는 짧은 CPU 진단입니다.

```bash
srun -p cpu1 -c 2 --time=00:05:00 env JAX_PLATFORMS=cpu JAX_THREEFRY_PARTITIONABLE=0 PYTHONPATH=src:. python -m project.check_pass_reward_reception --output "project/eval_logs/pass_reception_check_$(date +%Y%m%d_%H%M%S)"
```

실제 FootballWorld 11v11 자료구조에 오픈플레이 패스와 수신 접촉 기록을
의도적으로 구성해서 기존 어댑터에 전달합니다. 세 장면은 즉시 제어, 중간
접촉 없는 한 프레임 지연, 같은 수신자의 첫 접촉 이후 한 프레임 지연입니다.
기본 계수로 세 장면 모두 수신자의 공 제어가 확인된 프레임에 패스 보상
`+0.01`을 한 번 지급합니다. 첫 터치 후 다른 선수가 공에 닿거나, 새 킥·재시작이
발생하거나, 기존 5초 추적 시간이 끝나면 이전 패스 추적을 종료합니다.
`summary.json`에 프레임별 추적 사유와 패스 보상을 저장합니다. 이 실험은
보상 판정을 분리해 확인하며 물리에서 해당 접촉이 발생할 확률은 측정하지 않습니다.

## 5v5 사전학습 후 11v11로 전환

5v5 결과를 먼저 확인하려면 시드 0에서 5v5 풀경기 다섯 판만 제출합니다.

```bash
sbatch --array=0 --time=08:00:00 project/train_fresh_role_series_11v11.sbatch --players-per-team 5
```

결과는 새 잡의 `project/eval_logs/fresh_role_ppo_<잡ID>/seed_0/`에 저장됩니다.
`summary.json`의 `final_checkpoint`에서 전환에 사용할 모델을 찾습니다. 5v5를
한 세트 더 이어가려면 같은 명령에 `--resume-series <이전_5v5_seed_0_폴더>`를
추가합니다. 11v11로 넘기려면 `--players-per-team 5` 대신
`--init-from-5v5 <5v5_체크포인트> --sets-per-seed 1`을 사용합니다.

시드 0에서 5v5 다섯 경기 후 11v11 다섯 경기로 연결하는 첫 실행입니다.

```bash
sbatch --array=0 --time=14:00:00 project/train_fresh_role_series_11v11.sbatch --curriculum --sets-per-seed 1
```

두 단계 모두 다섯 규칙 전술을 동일한 순서로 만나고 FootballWorld의 정규
경기를 끝까지 진행합니다. `--pretraining-sets`로 5v5 세트 수를 바꾸고,
`--sets-per-seed`로 11v11 세트 수를 바꿉니다. 각각 한 세트는 다섯 경기입니다.
`--array=0`을 빼면 기본 시드 0·1·2에서 각각 독립적으로 진행합니다.

5v5는 기존 다섯 명의 명단으로 경기합니다. Actor 입력에서 양 팀 골키퍼,
좌우 수비수와 공격수의 관측을 대응하는 11v11 자리로 옮기고 나머지 선수의
관측과 연결 가중치는 0으로 둡니다. 이 배치로 5v5에서 학습한 두 Actor를
11v11의 첫 경기에서 그대로 초기값으로 씁니다. 필드·GK Critic도 이어갑니다.
Critic 첫 층은 411차원에서 747차원으로 확장하고, 기존 선수의 가중치를
Actor와 같은 포지션에 옮깁니다. 새 선수 12명의 가중치는 0에서 시작합니다.
경기 공통 특징의 가중치와 모든 편향·후속 층은 복사합니다. 5v5에서 누적된
Adam 상태는 전환 때 새로 초기화합니다. 11v11 두 번째 경기부터는
직전 경기의 Actor·Critic·옵티마이저를 모두 이어갑니다. 양쪽 단계는 현재
필드 baseline(첫 터치 후 수신 포함)과 기존 GK 보상을 동일하게 사용합니다.

`project/eval_logs/fresh_role_ppo_<배열잡ID>/seed_<시드>/`의 `5v5/`와
`11v11/`에 경기별 로그와 체크포인트를 저장합니다. 상위 `summary.json`에
전환에 사용한 5v5 체크포인트와 최종 11v11 체크포인트가 남습니다.
이미 완료한 이 방식의 5v5 체크포인트로 11v11부터 다시 시작할 때는
`--curriculum` 대신 `--init-from-5v5 <체크포인트>`를 사용합니다.
fine-grained로 학습한 모델을 같은 목표로 계속 학습할 때는 `--field-reward
fine-grained`도 전달합니다. 전환 경기의 `summary.json`에는 원본 체크포인트
해시·포메이션과 `actor_pretraining_5v5_steps`, `critic_pretraining_5v5_steps`가 남습니다.

기존 Actor 전환의 Slurm GPU 검증 잡 `1103889`는 시드 0의 5v5와 시드 3의 11v11을 각각
64스텝 학습했습니다. 두 단계 모두 `cuda:0`에서 역할별 PPO 업데이트 1회를
완료했습니다. 5v5 마지막 Actor와 11v11 초기 Actor의 모든 배열이 정확히
일치했고, 11v11의 Critic 입력 차원과 새 Adam 상태를 확인했습니다. 단계별
검증 결과는 `project/eval_logs/curriculum_check_1103889/`에 있습니다.
Critic 전환은 Slurm CPU 잡 `1107271`에서 두 포메이션의 슬롯 매핑과 동일 입력에
대한 두 Critic 출력, 잘못된 체크포인트 거부를 테스트했습니다. 실제 5v5 baseline
잡 `1103988`의 최종 체크포인트(305,665스텝)도 747차원으로 옮겼고, 선수 관측을
같은 위치에 놓은 입력에서 가치 출력 최대 오차가 `3e-7` 미만이었습니다.
`python -m unittest project.tests.test_role_training_curriculum`은 다섯 상대의
순서, 단계별 체크포인트 선택, 11v11 재개 시 시드 연속성을 확인합니다.

## 5v5 baseline과 fine-grained 비교 실험

새로 초기화하는 역할별 PPO의 Actor는 `784 → 1024 → 512 → 행동 헤드`,
Critic은 5v5에서 `411 → 1024 → 512 → 1`, 11v11에서
`747 → 1024 → 512 → 1`입니다. 필드와 골키퍼 각각 두 은닉층 뒤에
`tanh`를 적용합니다. 관측과 행동 헤드의 규격은 유지합니다.
체크포인트를 이어갈 때는 저장된 커널 형태에서 은닉층 너비를 읽습니다.
이전 `256 → 256` 체크포인트는 원래 너비로 재개하거나 11v11로 전환할 수
있습니다. 경기 `summary.json`의 `actor_hidden_widths`, `critic_hidden_widths`에
역할별로 실제 사용한 너비를 기록합니다.

```bash
sbatch project/run_reward_comparison_5v5.sbatch
```

GPU 배열 작업 여섯 개는 baseline과 fine-grained 각각 시드 0·1·2를
실행합니다. 기본 실행은 규칙 상대 다섯 팀과 정규 경기 5판씩, 총 30판을
학습합니다. `--sets-per-seed 2`를 붙이면 각 조건·시드에서 직전 모델을
이어가며 10판씩, 총 60판을 학습합니다. 같은 시드 쌍의 초기 Actor·Critic·옵티마이저,
학습 시드와 상대 순서, baseline/GK 계수와 PPO 설정을 맞춥니다. 학습에서
바뀌는 항목은 필드 보상입니다. 경기별 추가시간 때문에 실현된 학습 스텝 수는
달라질 수 있으며 집계에 함께 기록합니다.

`project/eval_logs/reward_comparison_5v5_<잡ID>/`에 조건·시드별 학습,
모델과 잡 로그를 저장합니다. 모든 태스크가 완료되면
`comparison/training.csv`에 경기별 득실점·슛·점유·패스 기록이,
`comparison/summary.json`에 시드별 누적 학습 스텝과 최종 모델 경로가 저장됩니다.
CSV에서 baseline 학습 중 집계하지 않는 전진 패스·차단 보너스 횟수는 빈 칸입니다.

`--evaluate`를 지정하면 최종 체크포인트로 별도 시드에서 같은 상대 다섯 팀과
평가하며, `comparison/evaluation.csv`와 요약 통계가 추가됩니다. 통계에는
시드별 결과, 시드 간 평균·표본 표준편차와 같은 시드의 조건 간 차이가 들어갑니다.
`field_pass_reception_rate`는
기록한 오픈플레이 필드 패스 중 다음 제어자가 동료인 비율입니다. 시도 0회인
경우는 `null`입니다. 별도로 baseline 성공 패스, 성공 전진 패스, 제어까지 한
상대 패스 차단도 공통 진단 기준으로 셉니다.

단일 훈련이나 5v5 → 11v11 실험에서도 `--field-reward fine-grained`로 동일
보상식을 선택할 수 있습니다. 기존 경로의 기본 옵션은 `baseline`입니다.

`python -m unittest project.tests.test_reward_comparison_5v5
project.tests.test_role_training_curriculum`은 두 조건×세 시드 라우팅, 학습 전용
2세트의 경기 수와 결과 집계, 평가 옵션의 동일 시드와 초기 상태 일치를 확인합니다.

### 5v5 2–1–1 포메이션

5v5 실행에 `--formation-5v5 2-1-1`을 붙이면 양 팀이 골키퍼 1명, 수비수
2명, 중앙 미드필더 1명, 중앙 공격수 1명으로 시작합니다. 각 팀의 공격 방향
기준 좌표는 골키퍼 `(-50, 0)`, 수비 `(-30, ±15)`, 미드필더 `(-21, 0)`,
공격수 `(-9, 0)`입니다. 프로젝트에서 정한 시작 배치이며 FootballWorld가
기존 방식으로 킥오프 위치와 규칙을 적용합니다. 기본 2–2 배치와 기존 보상식은
유지합니다.

5v5 체크포인트에 포메이션을 기록하고 5v5 재개·평가는 동일한 포메이션으로
실행합니다. 이전 체크포인트는 2–2로 읽습니다. 11v11로 전환할 때 새 배치의
미드필더는 4–4–2의 중앙 미드필더 관측 칸에, 공격수는 공격수 관측 칸에
대응합니다. 11v11의 팀 구성은 그대로입니다.

Slurm CPU 잡 `1105165`의 `project.tests.test_5v5_formation` 두 테스트에서
양 팀의 배치·규칙 정책 역할·관측 슬롯과 신규·기존 체크포인트를 확인했습니다.
시리즈 및 비교 라우팅 테스트 두 개와 문법 검사도 통과했습니다.

## JAX 5v5 병렬 PPO

```bash
sbatch project/train_parallel_5v5.sbatch --field-reward fine-grained
```

GPU 한 장에서 규칙 상대 다섯 팀을 한 경기씩 동시에 진행합니다. 기본
설정은 2–2 배치, 시드 0, 경기당 128 제어 스텝 수집입니다. `--field-reward
baseline`, `--formation-5v5 2-1-1`, `--seed`를 필요에 따라 지정할 수 있습니다.
다섯 경기에서 상태와 보상 추적은 독립적입니다. 각 라운드는 같은 필드·GK
모델로 수집하고 경기마다 GAE를 계산합니다. 그 뒤 두 축을 합쳐 최대 640개의
유효 경기 전환으로 역할별 PPO를 업데이트합니다. 먼저 종료한 경기의 이후
프레임은 마스크로 제외하며, 모든 경기가 끝나면 최종 모델을 저장합니다.

결과는 `project/eval_logs/parallel_5v5_<잡ID>/`에 모입니다. `summary.json`에는
상대별 점수·스텝·보상과 GPU 메모리 통계가, `updates.jsonl`에는 라운드별
유효 전환 수와 초당 처리량이 남습니다. `checkpoint_final.pkl`은 기존 11v11
실행의 `--init-from-5v5`에 전달할 수 있습니다. `--max-steps-per-match 256`은
두 수집 라운드만 확인하는 짧은 실행입니다.

Slurm CPU 잡 `1107329`에서 경기별 GAE가 개별 계산과 일치하는지, 종료·절단
경계와 패딩이 유지되는지 확인하는 테스트 두 개를 통과했습니다. 기존 순차
학습이나 FootballWorld 물리·규칙은 수정하지 않았습니다.

### 2–1–1 두 보상식, 세 시드, 여섯 경기 묶음

```bash
for reward in baseline fine-grained; do
  sbatch --array=0-2 --time=12:00:00 --job-name="parallel-5v5-${reward}" \
    project/train_parallel_5v5.sbatch --formation-5v5 2-1-1 \
    --field-reward "$reward" --sets-per-seed 6
done
```

두 배열 잡에서 태스크 `0, 1, 2`는 각각 초기화 시드 `10, 20, 30`을 사용합니다.
각 태스크는 GPU 한 장에서 90분 풀경기의 다섯 경기 묶음을 6회 학습합니다.
한 묶음의 경기 슬롯 1~5는 Salida Lavolpiana, Juego de Posición,
Gegenpress, Catenaccio, Zona Mista 순이며 다섯 경기는 동시에 진행합니다.
다음 묶음은 경기 상태와 보상 추적만 새로 시작하고 같은 Actor·Critic·Adam을
이어서 사용합니다. 보상식마다 시드당 30판, 3시드 합계 90판입니다.

결과는 `project/eval_logs/parallel_5v5_<배열잡ID>/seed_<10|20|30>/` 아래에
모입니다. 종료한 각 묶음의 모델을 `checkpoint_set_01.pkl`처럼 저장하고,
중간 저장은 `checkpoint_latest.pkl` 하나를 덮어씁니다. 최종 모델은
`checkpoint_final.pkl`입니다. 동일한 JIT 함수에 새 상태와 시드를 전달하므로
묶음마다 수집기를 다시 만들지 않습니다.

Slurm CPU 잡 `1107360`에서 배치 패딩·GAE와 세 시드의 90개 경기 시드가
중복되지 않는지를 확인하는 테스트 3개를 통과했습니다. 배열 태스크가 세 시드와
서로 다른 저장 경로로 연결되는 것도 셸에서 확인했습니다. 기존 A10 검증 잡
`1107328`은 2–2 배치의 두 수집 라운드에서 총 1,280개 전환을 학습했습니다.
그 잡에서 컴파일 이후 한 라운드의 처리량은 약 77전환/초였으며, 2–1–1의
여섯 풀경기 묶음 소요 시간을 측정한 값은 아닙니다.

### 최종 제출용 5v5 결과

기존 서버에서는 `conda activate messi` 후 저장소 루트에서 실행합니다.
환경을 새로 설치할 때는 Python 3.11과 NVIDIA 드라이버가 CUDA 13 런타임을
지원하는 GPU 노드에서 서버의 `messi` 환경과 같은 주요 버전을 사용합니다.

```bash
python -m pip install -e . 'jax[cuda13]==0.10.2' 'flax==0.12.8' 'optax==0.2.9' 'matplotlib>=3.8'
```

위의 두 배열 잡이 학습 명령입니다. 양쪽에서 2–1–1, 90분, 시드 10·20·30,
한 묶음당 같은 룰 베이스 상대 5팀, 총 6묶음, 경기당 수집 128스텝,
Actor/Critic 은닉층 1024·512, 골키퍼 보상을 공통으로 사용합니다.
`summary.json`에는 보상 가중치, 환경·소스 해시, 경기 시드, 종료 여부가 기록됩니다.

두 잡의 ID로 학습 중 승률과 득실점 곡선을 만듭니다.

```bash
BASE="baseline_배열잡ID로_교체"
FINE="fine_배열잡ID로_교체"
python -m project.report_5v5 \
  --baseline "project/eval_logs/parallel_5v5_${BASE}" \
  --fine "project/eval_logs/parallel_5v5_${FINE}" \
  --output project/eval_logs/final_5v5_report
```

`learning_curves.png`의 x축은 학습 묶음 번호입니다. y축은 승률
(승리 수 ÷ 비교 가능 경기 수, 무승부도 분모에 포함), 경기당 평균 득점,
경기당 평균 실점입니다. 한 묶음에는 온전히 종료된 동일 초기화 시드·상대·
경기 시드의 경기만 짝지어 넣습니다. 완료 후에는 묶음당 보상식별 15경기가
집계됩니다. 집계 경기 수는 `sets.csv`, 개별 경기 결과는 `matches.csv`에
있습니다. 이 점수는 PPO가 업데이트되는 학습 경기에서 측정했습니다.

`players.csv`는 양 팀의 선수 ID별로 적용된 패스 킥·슛 킥, 태클 성공 판정,
캐치, 오픈플레이에서 환경이 해당 선수를 공 소유자로 기록한 프레임 수를
제공합니다. 패스·슛 킥에는 재개 상황도 포함됩니다. 이전 2–2 기록을
`--historical`로 정리할 때는 실제로 남은 홈 필드 선수의 패스 킥·동료 수신과
골키퍼의 정책 캐치를 사용합니다. 기록이 없는 수치는 CSV에서 빈 칸입니다.

학습 잡은 경기 점수, 선수별 지표, 체크포인트를 저장합니다. 최종 성능을
평가할 때는 두 보상식에 동일한 별도 평가 시드와 룰 베이스 5개 전술을 사용합니다.

### 11v11 최종 학습 후 풀경기 영상

5v5 사전학습을 거쳐 11v11 학습까지 끝난 뒤, 11v11 학습 결과
`summary.json`의 `final_checkpoint`를 사용합니다. 모델을 고정하고 평가
시드 1010에서 Gegenpress를 상대로 킥오프부터 종료까지 한 경기만 진행합니다.
전후반 전체를 기록하되 기존 0.1초 제어 간격에서 5스텝마다 프레임을 수집해
2fps MP4 한 편을 만듭니다. 렌더링 의존성이 필요한 경우
`python -m pip install -e '.[render]'`를 실행합니다.

```bash
FINAL_11="11v11_최종_checkpoint_final.pkl_경로로_교체"
sbatch --time=04:00:00 --job-name=11v11-demo project/run_role_reward_ppo_11v11.sbatch \
  --players-per-team 11 --field-reward fine-grained --seed 1010 --opponent-plan gegenpress \
  --evaluate-checkpoint "$FINAL_11" --render-full-match
```

baseline 모델을 사용하면 `--field-reward baseline`으로 바꿉니다.
영상 잡의 `project/eval_logs/role_reward_ppo_<잡ID>/video/match.mp4`와
`summary.json`을 함께 제출합니다. 요약에는 평가 시드, 포메이션, 상대 전술,
경기장과 환경 설정, 체크포인트 SHA-256 및 영상 구간이 포함됩니다.

### 필드 Actor 공유와 포지션별 Actor 비교

공유 방식은 필드 Actor 한 개와 GK Actor 한 개를 사용합니다. 포지션별 방식은
수비·미드필더·공격 Actor의 MLP와 액션 헤드에 각각 독립적인 파라미터와
Adam 상태를 둡니다. GK Actor는 별도입니다. 5v5에서는 2–1–1의 수비 2명,
미드 1명, 공격 1명, 11v11에서는 4–4–2의 수비 4명, 미드 4명, 공격 2명이
자기 그룹의 Actor를 공유합니다.

같은 초기화 시드의 공유 필드 Actor를 세 포지션의 초기값으로 사용합니다.
첫 PPO 업데이트부터 각 포지션은 자기 선수의 행동 표본으로 학습합니다.
공통 필드 GAE, 기존 PPO 목적함수와 필드 KL 기준이 유지됩니다. 두 방식 모두
필드용·골키퍼용 Critic을 사용하며, 필드 Critic은 PPO 에폭당 한 번 업데이트합니다.
보상, 환경, 상대 순서, 배치 수집 설정은 기존과 같습니다.

포지션별 5v5 학습은 공유 방식의 학습과 같은 보상식에 대해 아래처럼 제출합니다.

```bash
sbatch --array=0-2 --time=12:00:00 --job-name=5v5-position \
  project/train_parallel_5v5.sbatch --formation-5v5 2-1-1 \
  --field-actor-mode position --field-reward baseline --sets-per-seed 6 --chunk-steps 128
```

두 방식에서 5v5 학습이 끝나면, 각각의 배열 결과 디렉터리를 넘겨 11v11
4–4–2 학습을 제출합니다. 이 스크립트는 태스크 0·1·2를 시드 10·20·30에
매핑하고, 각 시드의 완료된 5v5 요약에서 보상식과 Actor 구성을 읽습니다.
아래는 11v11에서 룰베이스 상대 5팀을 한 바퀴 도는 예시입니다. 비교할 두
실험군의 `--sets-per-seed`를 같게 설정합니다.

```bash
sbatch project/train_11v11_from_5v5.sbatch project/eval_logs/parallel_5v5_배열잡ID --sets-per-seed 1
```

11v11에선 5v5 Actor 가중치를 그대로 쓰고 두 Critic의 입력을 기존 방식으로
확장합니다. 이때 두 구조 모두 Adam을 초기화하고, 11v11의 다음 경기부터는
직전 경기 Actor·Critic·Adam을 이어받습니다. 결과는
`project/eval_logs/transfer_11v11_<배열잡ID>/seed_<시드>/summary.json`에
저장됩니다. 포지션별 11v11 모델을 평가하거나 영상으로 만들 때는 평가 명령에
`--field-actor-mode position`을 추가합니다.
