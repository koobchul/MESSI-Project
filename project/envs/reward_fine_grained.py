"""Host-side field reward for the baseline plus two pass-related bonuses."""

# 필드 보상 비교식
#   r_base = r_goal + lambda_A * r_attack + lambda_D * r_defense
#   r_fine = r_base + w_F * F_t + w_I * I_t
# F_t는 우리 팀의 성공한 전진 패스, I_t는 상대 패스 차단 후 제어를 나타냅니다.
# 두 신호는 제어 프레임별 참·거짓 값입니다. 상태와 접촉 기록을 호스트에서
# 읽으므로 FootballWorld의 물리·규칙 스텝에 보상 계산을 넣지 않습니다.

from dataclasses import dataclass, replace
import math

import jax
import numpy as np

from footballworld.core.contact import INTENT_PASS, OUTCOME_INTERCEPTION, OUTCOME_RELEASE
from project.envs.reward_baseline import (
    BaselineReward, BaselineSignals, BaselineWeights, compute_baseline_reward,
)
from project.envs.reward_baseline_adapter import BaselineRewardAdapter


@dataclass(frozen=True)
class FineGrainedWeights:
    """Starting values for experiments, in units of the final reward."""

    # 실험용 초깃값이며 실제 경기에서 추정한 계수가 아닙니다.
    # 최종 보상에 직접 더하므로 lambda_A나 lambda_D를 한 번 더 곱하지 않습니다.
    # 둘 다 0으로 두면 같은 입력과 baseline 계수에서 최종 보상은 baseline과 같습니다.
    forward_pass: float = .005
    interception: float = .005

    def __post_init__(self):
        # 설정을 읽을 때 음수·NaN·무한대를 거릅니다.
        if any(not math.isfinite(weight) or weight < 0 for weight in vars(self).values()):
            raise ValueError("fine-grained weights must be finite and nonnegative")


@dataclass(frozen=True)
class FineGrainedSignals:
    # 한 번의 환경 전환에서 얻은 baseline 신호와 두 추가 사건의 판정값입니다.
    # 기본값 False는 해당 전환의 보너스가 0이라는 뜻입니다.
    baseline: BaselineSignals
    forward_pass: bool = False
    interception: bool = False


@dataclass(frozen=True)
class FineGrainedReward:
    # baseline과 보너스를 각각 남겨야 같은 전환의 보상 차이를 직접 비교할 수 있습니다.
    baseline: BaselineReward
    forward_pass_bonus: float
    interception_bonus: float
    total: float


def compute_fine_grained_reward(
    signals: FineGrainedSignals,
    baseline_weights: BaselineWeights = BaselineWeights(),
    weights: FineGrainedWeights = FineGrainedWeights(),
) -> FineGrainedReward:
    """Compute the original baseline and add the eligible event bonuses."""
    # 공 전진·패스·슛·압박·태클 등 기존 항목의 계산은 baseline 함수에 맡깁니다.
    base = compute_baseline_reward(signals.baseline, baseline_weights)
    # 정상 오픈플레이 전환에서만 두 보너스를 허용합니다. 득점 프레임에는
    # baseline이 반환한 득실점 보상을 유지하고, 종료 후 동결된 전환은 제외합니다.
    eligible = signals.baseline.valid and signals.baseline.open_play_transition and signals.baseline.goal_reward == 0
    # F_t에는 성공 패스 판정도 필요합니다. 기본 계수에서 성공한 전진 패스의
    # 패스 항목 합계는 baseline +0.01에 전진 보너스 +0.005를 더한 +0.015입니다.
    forward = weights.forward_pass if eligible and signals.baseline.completed_pass and signals.forward_pass else 0.
    interception = weights.interception if eligible and signals.interception else 0.
    return FineGrainedReward(base, forward, interception, base.total + forward + interception)


@dataclass(frozen=True)
class OpponentPass:
    # 실제 상대 PASS 킥이 기록된 전환의 종료 틱입니다. 추적 제한의 기준입니다.
    release_tick: int
    # 차단 접촉을 기록한 우리 선수의 슬롯입니다. -1이면 아직 후보가 없습니다.
    receiver: int = -1


def _forward_pass(baseline, previous_pass, events, after, min_forward_m):
    # baseline을 호출하기 직전에 추적하던 패스가 있으면 그 킥 위치를 사용합니다.
    origin_x = previous_pass.origin_x if previous_pass.actor >= 0 else None
    accepted_origin = None
    # 한 제어 프레임 안의 서로 다른 물리 서브스텝에서 킥과 수신이 모두 일어날
    # 수 있습니다. baseline 추적 기록을 순서대로 읽어 성공한 패스의 시작점을 찾습니다.
    for entry in baseline.pass_trace:
        if entry["reason"] == "tracking_started":
            substep, passer = entry["substep"], entry["passer"]
            contacts = events.contacts
            # 킥한 선수의 실제 공 접촉 위치에서 경기장 길이 방향 x좌표를 가져옵니다.
            match = contacts.occurred[substep] & (contacts.actor[substep] == passer)
            origin_x = float(contacts.position[substep][match][0, 0])
        elif entry["reason"] in ("reception_check", "delayed_reception_check") and entry["accepted"]:
            # 즉시 제어와 첫 터치 후 수습 모두 baseline이 수신을 확정한 시점에 판정합니다.
            accepted_origin = origin_x
    if accepted_origin is None:
        return False
    # x좌표 차이는 미터 단위입니다. 팀의 공격 방향을 곱하면 좌우 진영 어느 쪽에서도
    # 상대 골문 쪽 전진이 양수가 됩니다. 기본 문턱은 0m이며 양수일 때만 전진입니다.
    displacement = float(after.attack_direction[baseline.team]) * (float(after.ball.position[0]) - accepted_origin)
    return displacement > min_forward_m


class FineGrainedRewardAdapter:
    """Read successive FootballWorld step_with_events transitions for one team."""

    def __init__(self, env, team=0, *, pass_timeout_seconds=5., min_forward_m=0.):
        if not math.isfinite(min_forward_m) or min_forward_m < 0:
            raise ValueError("min_forward_m must be finite and nonnegative")
        # 한 경기·한 팀에 어댑터 하나를 사용합니다. baseline 추적을 켜서 수신이 확정된
        # 패스의 킥 위치를 읽고, 상대 패스에도 같은 추적 시간 제한을 적용합니다.
        self.baseline = BaselineRewardAdapter(env, team, pass_timeout_seconds=pass_timeout_seconds, trace_pass=True)
        self.min_forward_m = min_forward_m
        self.opponent_pass = None

    def reset(self):
        # 새 경기에서는 양쪽 패스 이력을 지우고 baseline의 연속 틱 검사도 초기화합니다.
        self.baseline.reset()
        self.opponent_pass = None

    def signals(self, before, result):
        # before는 제어 스텝 직전 상태, result는 step_with_events의 실제 결과입니다.
        # baseline 호출 중 패스 기록이 소비될 수 있어 기존 시작 위치를 먼저 보관합니다.
        previous_pass = self.baseline.memory
        baseline_signals = self.baseline.signals(before, result)
        if not baseline_signals.open_play_transition or not baseline_signals.valid or baseline_signals.goal_reward != 0:
            # 재시작·하프타임·득점 등으로 끊긴 상황의 패스를 다음 오픈플레이에 잇지 않습니다.
            self.opponent_pass = None
            return FineGrainedSignals(baseline_signals)

        after = result.rollout.state
        # 서브스텝의 실제 접촉·킥 기록을 호스트 배열로 읽어 시간 순서대로 판정합니다.
        events = jax.device_get(result.events)
        forward = baseline_signals.completed_pass and _forward_pass(
            self.baseline, previous_pass, events, after, self.min_forward_m,
        )
        intercepted = self._track_interception(int(before.control_tick), after, events)
        return FineGrainedSignals(baseline_signals, forward, intercepted)

    def _track_interception(self, tick, after, events):
        pending = self.opponent_pass
        # 킥 이후 기본 5초의 추적 제한을 baseline과 같은 틱 기준으로 적용합니다.
        if pending is not None and tick - pending.release_tick > self.baseline.pass_timeout:
            pending = None
        team = self.baseline.team
        contact = events.deliberate_contact
        teams = np.asarray(after.players.team_id)
        for substep, raw_actor in enumerate(contact.actor):
            kicked = contact.kick_applied[substep]
            # 추적할 상대 패스가 없고 새 킥도 없으면 이 서브스텝은 확인할 필요가 없습니다.
            if not kicked and pending is None:
                continue
            actor = int(raw_actor)
            touched = set(events.contacts.actor[substep][events.contacts.occurred[substep]].tolist())
            outcome = int(contact.outcome[substep])
            if kicked:
                # 실제 새 킥이 나올 때마다 이전 패스 추적을 끝냅니다. 상대가 PASS로
                # 공을 놓았고 이 서브스텝에 그 킥 선수만 접촉했을 때 새 추적을 시작합니다.
                enemy_pass = (0 <= actor < len(teams) and teams[actor] == 1 - team
                              and contact.intent[substep] == INTENT_PASS and outcome == OUTCOME_RELEASE
                              and touched == {actor})
                pending = OpponentPass(int(after.control_tick)) if enemy_pass else None
            else:
                # 우리 선수의 단독 접촉과 환경의 차단 결과(OUTCOME_INTERCEPTION)가
                # 함께 있어야 후보가 됩니다. 이 단계는 접촉 확인이며 보상은 제어 때 줍니다.
                if 0 <= actor < len(teams) and teams[actor] == team and outcome == OUTCOME_INTERCEPTION:
                    if touched == {actor} and pending.receiver in (-1, actor):
                        pending = replace(pending, receiver=actor)
                        continue
                receiver = pending.receiver
                # 후보가 잡힌 뒤에는 그 선수의 후속 접촉만 허용합니다. 다른 선수의
                # 물리 접촉이나 유효한 의도적 접촉 결과가 있으면 추적을 끝냅니다.
                if touched - {receiver} or (actor >= 0 and outcome != 0 and actor != receiver):
                    pending = None

        self.opponent_pass = pending
        if pending is None:
            return False
        # baseline과 같은 물리적 제어 판정을 사용합니다. 아직 루스볼이면 추적을
        # 이어가고, 제어자가 나오면 기록을 소비해 같은 패스로 두 번 지급하지 않습니다.
        carrier, owner = self.baseline._owner(after)
        if carrier < 0:
            return False
        self.opponent_pass = None
        return owner == team and carrier == pending.receiver
