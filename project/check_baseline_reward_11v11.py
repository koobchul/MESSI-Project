"""새 11v11 신경망(우리 팀)과 규칙 정책(상대 팀)의 경기·보상 진단.

기존 릴리스의 4-4-2 환경을 재사용합니다. Actor는 무작위 초기화 후 고정하며,
baseline 보상은 기록만 합니다. PPO 학습·Critic·기존 체크포인트 로드는 없습니다.
"""

import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import pickle

import jax
import numpy as np

from footballworld.policies import make_rule_based_policy
from project.envs.obs_encoder import encode_mlp_observation
from project.envs.reward_baseline import (
    BaselineWeights, GoalkeeperWeights, compute_baseline_reward,
    compute_goalkeeper_reward, assign_baseline_role_rewards,
)
from project.envs.reward_baseline_adapter import BaselineRewardAdapter
from project.models.action_head import HybridActionHead
from project.models.action_sampling import sample_action
from project.models.mlp_actor import MLPActorBackbone
from project.reward_tuning_11v11 import load_candidates
from project.utils.team_action import combine_team_actions


ROOT = Path(__file__).resolve().parents[1]
ENV_SOURCE = ROOT / (
    "project/releases/messi11_candidate_1059401/review/"
    "candidate_runtime/vendor/project/envs/messi_11v11.py"
)


def load_environment_module():
    """환경 파일만 읽어 기존 릴리스 전체로 모듈 경로가 바뀌지 않도록 합니다."""
    # 보관본을 sys.path 앞에 넣으면 새 보상 모듈이 가려질 수 있어 환경만 고유 이름으로 불러옵니다.
    if not ENV_SOURCE.is_file():
        raise FileNotFoundError(f"11v11 환경 파일이 없습니다: {ENV_SOURCE}")
    spec = importlib.util.spec_from_file_location("baseline11_environment", ENV_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hash_match_sources(extra_sources):
    sources = [Path(__file__).resolve(), ENV_SOURCE] + [
        ROOT / name for name in (
            "project/envs/messi_5v5.py", "project/envs/obs_encoder.py",
            "project/envs/reward_baseline.py", "project/envs/reward_baseline_adapter.py",
            "project/models/mlp_actor.py", "project/models/action_head.py",
            "project/models/action_sampling.py", "project/utils/team_action.py",
            "src/footballworld/environment/api.py",
            "project/releases/messi11_candidate_1059401/review/candidate_runtime/vendor/project/envs/reward11.py",
        )
    ]
    sources.extend(extra_sources)
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }


def match_keys(seed):
    return jax.random.split(jax.random.key(seed + 10000), 5)


def initialize_actor(env, rollout, roster, model_seed):
    obs = encode_mlp_observation(env.observe_all(rollout), roster)
    backbone, head = MLPActorBackbone(hidden_dim=256), HybridActionHead()
    init_key, head_key = match_keys(model_seed)[:2]
    backbone_vars = backbone.init(init_key, obs)
    head_vars = head.init(head_key, backbone.apply(backbone_vars, obs))

    def sample_actor(current, metadata, key):
        encoded = encode_mlp_observation(env.observe_all(current), metadata)
        output = head.apply(head_vars, backbone.apply(backbone_vars, encoded))
        return sample_action(output, jax.random.fold_in(key, current.state.control_tick)).action

    return obs, {"backbone": backbone_vars["params"], "head": head_vars["params"]}, sample_actor


def main():
    # steps=0은 환경이 종료될 때까지 실행합니다. 처음에는 짧은 스텝 수로 연결을 확인합니다.
    parser = argparse.ArgumentParser(description=__doc__)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, default=1024, help="0: 경기 종료까지")
    duration.add_argument("--minutes", type=float, help="경기 시계 대신 제어 스텝 시간으로 환산한 고정 길이")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-seed", type=int, help="Actor 초기화 시드. 생략하면 경기 시드 사용")
    parser.add_argument("--output", type=Path, required=True, help="새 결과 디렉터리")
    parser.add_argument("--reward-config", type=Path, help="같은 경기에서 비교할 보상 후보 JSON")
    args = parser.parse_args()
    try:
        candidates, tuning = load_candidates(args.reward_config)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        parser.error(f"--reward-config: {error}")
    if args.steps < 0:
        parser.error("--steps must be >= 0")
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("--minutes must be finite and positive")

    # 파일 경로를 이 스크립트 기준으로 구해 작업 폴더와 관계없이 같은 환경 소스를 사용합니다.
    extra_sources = [ROOT / "project/reward_tuning_11v11.py"] if candidates else []
    source_hashes = hash_match_sources(extra_sources)
    env_module = load_environment_module()
    env, reset = env_module.make_env(seed=args.seed)
    # 데드볼 시간도 스텝에 포함합니다. 전반 종료나 추가시간을 감지하지 않습니다.
    if args.minutes is not None:
        args.steps = env.timebase.control_steps_for(args.minutes * 60., minimum=1)
        print(f"고정 길이: {args.minutes}분 → {args.steps}스텝 (dt={env.timebase.control_dt}초)", flush=True)
    rollout = reset.rollout
    roster = env.roster_metadata(rollout)
    si_roster = env.roster_metadata_si(rollout)
    teams = np.asarray(roster.team_id)
    if [int(np.sum(teams == team)) for team in (0, 1)] != [11, 11]:
        raise ValueError("11v11 requires exactly 11 players on each team")

    # 22명의 관측을 인코딩하고 입력 차원에 맞는 새 MLP 파라미터를 초기화합니다.
    # 5v5 가중치는 불러오지 않습니다. 무학습 모델의 경기력은 학습 성과가 아닙니다.
    model_seed = args.seed if args.model_seed is None else args.model_seed
    obs, actor_params, sample_actor = initialize_actor(env, rollout, roster, model_seed)
    _, _, actor_key, rule_key, physics_key = match_keys(args.seed)

    # 상대 정책의 기억 상태는 경기 내내 이어갑니다. 우리 팀 행동에는 적용하지 않습니다.
    opponent = make_rule_based_policy(env)
    rule_state = opponent.initialize(env.observe_all_si(rollout), si_roster)

    @jax.jit
    def choose(current, memory):
        # Actor는 선수별 관측만 사용합니다. 보상 계산용 특권 사건 정보는 입력하지 않습니다.
        sampled = sample_actor(current, roster, actor_key)
        rule_step = opponent.step(
            env.observe_all_si(current), si_roster, memory, rule_key
        )
        # 전체 22행을 계산해도 실제 적용하는 것은 팀 0의 신경망 행동과 팀 1의 규칙 행동뿐입니다.
        action = combine_team_actions(
            sampled, rule_step.action, roster.team_id, controlled_team=0
        )
        return action, rule_step.state

    advance = jax.jit(
        lambda current, action, key: env.step_with_events(current, reset.setup, action, key)
    )
    adapters = [BaselineRewardAdapter(env, team=team) for team in (0, 1)]
    weights = BaselineWeights()
    gk_weights = GoalkeeperWeights()

    # 같은 이름의 이전 결과를 덮어쓰지 않습니다. 재실행 시 다른 output 경로를 지정합니다.
    args.output.mkdir(parents=True, exist_ok=False)
    totals = [dict(goal=0., attack=0., defense=0., total=0.,
                   completed_passes=0, rewarded_shots=0, tackles=0) for _ in (0, 1)]
    # 필드 합계와 골키퍼 합계를 구분하고 실제 선수 슬롯에 배정한 누적 보상을 저장합니다.
    gk_totals = dict(goal=0., return_position=0., local_approach=0., acquire_or_catch=0., hold=0., total=0.)
    player_returns = np.zeros(teams.shape, dtype=np.float64)
    metadata = {
        "diagnostic_only": True,
        "home_policy": "fresh_random_MLP_frozen_no_updates_including_GK",
        "away_policy": "environment_rule_based",
        "actor_input_dim": int(obs.shape[-1]), "hidden_dim": 256,
        "seed": args.seed, "jax_version": jax.__version__,
        "model_seed": model_seed, "requested_steps": args.steps, "requested_minutes": args.minutes,
        "control_dt_seconds": env.timebase.control_dt,
        "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
        "threefry_partitionable": bool(jax.config.jax_threefry_partitionable),
        "configuration": repr(env), "opponent_configuration": repr(opponent.config),
        "formation": env_module.POSITIONS, "weights": asdict(weights),
        "goalkeeper_weights": asdict(gk_weights),
        "reward_assignment": "home active outfield=baseline; home active GK=legacy GK; away=not assigned",
        "goalkeeper_source": "project/releases/messi11_candidate_1059401/review/candidate_runtime/vendor/project/envs/reward11.py",
        "adapter": {"pressure_scale_m": 10., "pass_timeout_seconds": 5.},
        "team_ids": teams.tolist(), "player_ids": roster.player_id.tolist(),
        "source_sha256": source_hashes,
    }
    if tuning is not None:
        metadata["reward_tuning"] = tuning
    (args.output / "configuration.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)
    )
    # 추후 같은 Actor를 다시 평가할 수 있도록 초기 파라미터를 저장합니다.
    # 이것은 전체 PPO 학습 체크포인트가 아닌 추론용 초기 Actor 기록입니다.
    with (args.output / "initial_actor.pkl").open("wb") as file:
        pickle.dump({"kind": "fresh_actor_inference_only", "input_dim": int(obs.shape[-1]),
                     "actor_params": jax.device_get(actor_params)}, file)

    steps, terminated, truncated = 0, False, False
    print("장치:", metadata["devices"], "Actor 입력:", obs.shape, flush=True)
    print("우리 팀=새 MLP / 상대 팀=규칙 정책. 첫 JAX 컴파일 중...", flush=True)
    # CSV에 바로 기록해 장시간 실행에서도 전체 상태·사건 기록을 메모리에 쌓지 않습니다.
    with ((args.output / "rewards.csv").open("w", newline="") as file,
          (args.output / "player_rewards.csv").open("w", newline="") as agent_file):
        writer = None
        # 우리 팀 각 선수에게 실제로 선택한 보상을 따로 기록합니다. 상대 보상은 학습 대상이 아닙니다.
        agent_writer = csv.DictWriter(agent_file, fieldnames=["tick", "slot", "player_id", "role", "reward"])
        agent_writer.writeheader()
        while args.steps == 0 or steps < args.steps:
            action, rule_state = choose(rollout, rule_state)
            result = advance(rollout, action, jax.random.fold_in(physics_key, steps))
            # 이전 릴리스의 GK 식을 계산하고 팀 공유 필드 보상과 별도로 보관합니다.
            gk_reward = compute_goalkeeper_reward(env, rollout.state, result, gk_weights)
            for name, value in asdict(gk_reward).items():
                if not math.isfinite(value):
                    raise RuntimeError(f"nonfinite GK reward at step={steps}: {name}")
                gk_totals[name] += value
            for team, adapter in enumerate(adapters):
                signals = adapter.signals(rollout.state, result)
                reward = compute_baseline_reward(signals, weights)
                if not all(math.isfinite(v) for v in asdict(reward).values()):
                    raise RuntimeError(f"nonfinite reward at step={steps}, team={team}")
                row = {"tick": int(rollout.state.control_tick), "team": team,
                       **{f"signal_{k}": v for k, v in asdict(signals).items()},
                       **{f"reward_{k}": v for k, v in asdict(reward).items()},
                       **{f"gk_{k}": v if team == 0 else 0. for k, v in asdict(gk_reward).items()}}
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                totals[team]["goal"] += reward.goal
                totals[team]["attack"] += reward.weighted_attack
                totals[team]["defense"] += reward.weighted_defense
                totals[team]["total"] += reward.total
                totals[team]["completed_passes"] += int(signals.completed_pass)
                totals[team]["rewarded_shots"] += int(signals.shot)
                totals[team]["tackles"] += int(signals.tackle)
                if team == 0:
                    for candidate in candidates:
                        candidate.observe(signals, env, rollout.state, result, gk_reward)
                    # 골키퍼는 GK 보상만, 필드 선수는 기존 baseline만 받도록 명시적으로 선택합니다.
                    assigned = assign_baseline_role_rewards(
                        reward, gk_reward, teams, rollout.state.players.is_goalkeeper,
                        rollout.state.players.active,
                    )
                    player_returns += assigned
                    for slot in np.flatnonzero(teams == 0):
                        agent_writer.writerow({
                            "tick": int(rollout.state.control_tick), "slot": int(slot),
                            "player_id": int(roster.player_id[slot]),
                            "role": "GK" if bool(rollout.state.players.is_goalkeeper[slot]) else "field",
                            "reward": float(assigned[slot]),
                        })
            rollout = result.rollout
            steps += 1
            terminated, truncated = bool(result.terminated), bool(result.truncated)
            if steps % 64 == 0:
                file.flush()
                agent_file.flush()
                print(f"steps={steps} score={rollout.state.score.tolist()}", flush=True)
            if bool(result.done):
                break

    # 보상은 가중치 갱신에 사용하지 않았으며, 제한 스텝 종료와 환경 종료를 구분합니다.
    summary = {"steps": steps, "terminated": terminated, "truncated": truncated,
               "diagnostic_only": True, "score": rollout.state.score.tolist(), "teams_baseline_reference": totals,
               "home_goalkeeper": gk_totals, "home_player_returns": player_returns[teams == 0].tolist(),
               "home_slots": np.flatnonzero(teams == 0).tolist()}
    if candidates:
        home = totals[0]
        summary["reward_comparison"] = [{
            "name": "baseline",
            "home_field": {"goal": home["goal"], "weighted_attack": home["attack"],
                           "weighted_defense": home["defense"], "total": home["total"]},
            "home_goalkeeper": gk_totals,
        }, *(candidate.summary() for candidate in candidates)]
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("결과 디렉터리:", args.output, flush=True)


if __name__ == "__main__":
    main()
