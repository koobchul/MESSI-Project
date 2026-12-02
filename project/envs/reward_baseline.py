# 필드 baseline과 이전 릴리스에서 가져온 골키퍼 보상을 계산합니다. PPO 연결은 별도입니다.
"""Field baseline and legacy goalkeeper reward; no environment or training mutation.

Inputs describe one transition from the controlled team's perspective. Event
flags must come from verified outcomes, never action requests. A future rollout
adapter must track pass origin/receiver and deduplicate shots/tackles. This
field formula consumes those signals; the goalkeeper helper reads legacy event facts.
"""

from dataclasses import dataclass
import math


# frozen=True: 생성한 계수가 계산 중 실수로 바뀌지 않도록 합니다.
@dataclass(frozen=True)
class BaselineWeights:
    """Experimental DESIGN_PRIOR values, not measured football constants."""

    # 전체 공격·수비 가중치(lambda_A, lambda_D). 아래 값은 검증 전 실험용 초기값입니다.
    attack: float = 0.1
    defense: float = 0.1
    # 각 공격·수비 항목 내부의 가중치입니다. 측정된 축구 상수가 아닙니다.
    progress: float = 1.0
    completed_pass: float = 0.1
    shot: float = 0.1
    pressure: float = 0.1
    tackle: float = 0.1
    opponent_progress: float = 1.0

    def __post_init__(self):
        # 음수 계수와 NaN/무한대를 차단하여 보상 부호 오류·수치 오염을 방지합니다.
        for value in vars(self).values():
            if not math.isfinite(value) or value < 0:
                raise ValueError("weights must be finite and nonnegative")


@dataclass(frozen=True)
class BaselineSignals:
    """Verified transition signals; defaults fail closed (no shaping).

    Progress: signed attacking displacement / pitch length, only during
    continuous verified possession by the respective team. Pressure change:
    exp(-nearest_outfielder_distance / sigma) difference, only while the same
    opponent carrier retains possession. Both are bounded in [-1, 1].
    Event booleans are one-shot receipts: completed teammate pass in any direction,
    actual goal-directed shot, and a contest/tackle-caused possession recovery.
    open_play_transition requires live open play at both ends, same period and
    attack direction, with no placement/reset. valid=False marks padded rows.
    """

    # 환경이 반환한 우리 팀의 득실점 보상을 그대로 전달합니다.
    goal_reward: float = 0.0
    # 우리 팀이 계속 공을 제어한 구간의 전진 거리 / 경기장 길이. 후퇴는 음수입니다.
    progress: float = 0.0
    # 방향에 관계없이 다른 동료가 실제로 제어한 패스에 True. PASS 명령만으로는 인정하지 않습니다.
    completed_pass: bool = False
    # 실제 골문 방향 슛이 확인된 순간만 True. 공식 유효 슈팅 지표와는 구분합니다.
    shot: bool = False
    # 같은 상대 소유자에 대한 압박 정도의 변화. 가장 가까운 필드 선수 한 명을 사용합니다.
    pressure_change: float = 0.0
    # 경합·태클로 상대 제어 점유를 실제로 빼앗은 사건에만 True입니다.
    tackle: bool = False
    # 상대가 계속 점유한 구간의 상대 공격 방향 전진 거리 / 경기장 길이입니다.
    opponent_progress: float = 0.0
    # 전환 양쪽이 오픈플레이이고 재배치·전후반 전환이 없을 때만 호출자가 True로 설정합니다.
    open_play_transition: bool = False
    # 배치 길이를 맞추기 위한 가짜 스텝(padding)은 False로 설정합니다.
    valid: bool = True

    def __post_init__(self):
        # 입력 신호의 범위와 타입을 검사합니다. 이 검사는 사건의 실제 발생 여부를 증명하지는 않습니다.
        if not math.isfinite(self.goal_reward):
            raise ValueError("goal_reward must be finite")
        for value in (self.progress, self.pressure_change, self.opponent_progress):
            if not math.isfinite(value) or not -1 <= value <= 1:
                raise ValueError("normalized signals must be finite and in [-1, 1]")
        for name in ("completed_pass", "shot", "tackle", "open_play_transition", "valid"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True)
class BaselineReward:
    # 원래 항목과 가중치 적용 후 항목을 함께 반환해 각 보상의 기여를 기록할 수 있습니다.
    goal: float
    attack: float
    defense: float
    weighted_attack: float
    weighted_defense: float
    total: float


def compute_baseline_reward(
    signals: BaselineSignals,
    weights: BaselineWeights = BaselineWeights(),
) -> BaselineReward:
    """r = goal + lambda_A * attack + lambda_D * defense.

    Goals retain the authoritative environment reward exactly. Reset/goal rows
    suppress shaping; padding suppresses all reward. Returns a team scalar to
    share across agents. This host-side prototype is intentionally not JIT code.
    """
    # 1. 실제 경기 전환이 아닌 padding 행은 득실점까지 모두 무시합니다.
    if not signals.valid:
        return BaselineReward(0., 0., 0., 0., 0., 0.)
    # 2. 득점 후 중앙 배치나 재시작 이동으로 보조 보상을 얻지 못하도록 기본값은 0입니다.
    attack = defense = 0.0
    if signals.open_play_transition and signals.goal_reward == 0:
        # bool은 산술식에서 True=1, False=0으로 계산됩니다.
        # 공격 = 공 전진 + 성공한 패스(전진·횡·백패스) + 실제 골문 방향 슛
        attack = (weights.progress * signals.progress
                  + weights.completed_pass * signals.completed_pass
                  + weights.shot * signals.shot)
        # 수비 = 압박 변화 + 탈취 - 상대 전진. 상대 후퇴는 양의 보상으로 작용합니다.
        defense = (weights.pressure * signals.pressure_change
                   + weights.tackle * signals.tackle
                   - weights.opponent_progress * signals.opponent_progress)
    # 3. 전체 공격·수비 가중치를 적용하고 환경의 득실점 보상에 더합니다.
    weighted_attack = weights.attack * attack
    weighted_defense = weights.defense * defense
    # 팀 스칼라 하나를 반환합니다. 모든 동료에게 공유하는 처리는 학습 연결 시 담당합니다.
    return BaselineReward(signals.goal_reward, attack, defense, weighted_attack,
                          weighted_defense,
                          signals.goal_reward + weighted_attack + weighted_defense)


@dataclass(frozen=True)
class GoalkeeperWeights:
    """이전 reward11.py의 계수: 측정값이 아닌 호환성·설계 prior입니다."""

    gamma: float = .995
    distance_per_m_second: float = .0005
    outside_per_second: float = .002
    approach: float = .05
    acquire: float = .2
    policy_catch: float = .2
    hold_per_second: float = .002
    ball_max_speed: float = 12.
    ball_max_height: float = 1.2
    approach_scale_m: float = 3.
    distance_free_m: float = 5.
    goal_margin_m: float = .5

    def __post_init__(self):
        # 호스트 설정 단계에서만 검증하며 물리 step에는 추가하지 않습니다.
        if any(not math.isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("goalkeeper weights must be finite and nonnegative")
        if self.gamma > 1 or self.approach_scale_m <= 0:
            raise ValueError("gamma must be <= 1 and approach scale must be positive")


@dataclass(frozen=True)
class GoalkeeperReward:
    # acquire_or_catch는 캐치 보상과 일반 점유 변화 중 하나만 사용해 중복 지급하지 않습니다.
    goal: float
    return_position: float
    local_approach: float
    acquire_or_catch: float
    hold: float
    total: float


def compute_goalkeeper_reward(env, state, result, weights=GoalkeeperWeights(), controlled_team=0):
    """기존 GK 식: goal + return + local approach + acquire/catch + hold.

    SI 상태와 실제 접촉 사건을 읽는 호스트 전용 함수입니다. 이전 식의 항목별
    적용 조건도 유지합니다. 특히 캐치 후 GK_HOLD 재시작에서도 캐치를 인정하며,
    위치 벌점은 전환 전 오픈플레이 상태를 기준으로 하므로 득점 전환에도 남을 수 있습니다.
    """
    # 지연 import로 기존 순수 보상식 단위 테스트는 JAX 없이도 실행할 수 있습니다.
    import numpy as np
    from footballworld.core.contact import OUTCOME_CATCH, INTENT_SOURCE_POLICY
    from footballworld.dynamics.contact_predicates import verified_controlled_carrier

    if controlled_team not in (0, 1):
        raise ValueError("controlled_team must be 0 or 1")
    players = state.players
    slots = np.flatnonzero((np.asarray(players.team_id) == controlled_team)
                           & np.asarray(players.is_goalkeeper))
    if len(slots) != 1:
        raise ValueError("expected exactly one goalkeeper for the controlled team")
    gk = int(slots[0])
    if bool(result.terminal_frozen):
        # 종료 후 고정된 상태에 같은 위치 벌점을 반복 지급하지 않습니다.
        return GoalkeeperReward(0., 0., 0., 0., 0., 0.)

    nxt = result.rollout.state
    goal = float(result.reward[controlled_team])
    dt = float(env.timebase.control_dt)

    def open_play(s):
        return bool(s.ball.live) and int(s.restart.kind) == 0

    def possession(s):
        # 기존 환경의 물리적 제어 판정을 재사용하고 재시작 동일 선수 재접촉을 제외합니다.
        carrier = int(verified_controlled_carrier(s, env.ball, env.reach, env.action_scale))
        release = s.restart_release
        prohibited = (bool(release.active) and bool(release.untouched)
                      and 1 <= int(release.kind) <= 7 and int(release.taker) == carrier)
        return carrier == gk and not prohibited and open_play(s)

    def local(s):
        # 골 에어리어 깊이·골문 중앙 폭 안의 낮고 느린 공에만 접근 보상을 적용합니다.
        ball = np.asarray(s.ball.position)
        depth = float(ball[0]) * float(s.attack_direction[controlled_team]) + env.stadium.half_length
        eligible = (open_play(s) and bool(s.players.active[gk])
                    and 0 <= depth <= env.stadium.goal_area_length
                    and abs(float(ball[1])) <= env.stadium.goal_width / 2 - weights.goal_margin_m
                    and float(ball[2]) <= weights.ball_max_height
                    and float(np.linalg.norm(s.ball.velocity)) <= weights.ball_max_speed)
        distance = float(np.linalg.norm(np.asarray(s.players.position[gk]) - ball[:2]))
        return eligible, math.exp(-distance / weights.approach_scale_m)

    valid = (open_play(state) and open_play(nxt) and goal == 0
             and float(state.attack_direction[controlled_team]) == float(nxt.attack_direction[controlled_team]))
    pos = np.asarray(players.position[gk])
    depth = float(pos[0]) * float(state.attack_direction[controlled_team]) + env.stadium.half_length
    distance = math.hypot(depth, float(pos[1]))
    outside = (depth < 0 or depth > env.stadium.penalty_area_length
               or abs(float(pos[1])) > env.stadium.penalty_area_width / 2)
    ret = (-dt * (weights.outside_per_second * outside
                  + weights.distance_per_m_second * max(distance - weights.distance_free_m, 0.))
           if open_play(state) and bool(players.active[gk]) else 0.)
    eb, pb = local(state)
    en, pn = local(nxt)
    approach = weights.approach * (weights.gamma * pn - pb) if valid and eb and en else 0.
    before_held, after_held = possession(state), possession(nxt)
    contact = result.events.deliberate_contact
    caught = bool(np.any((np.asarray(contact.actor) == gk)
                         & (np.asarray(contact.outcome) == OUTCOME_CATCH)
                         & (np.asarray(contact.intent_source) == INTENT_SOURCE_POLICY)))
    # 캐치는 실제 정책 유래 CATCH 사건에만 지급합니다. 일반 획득 항목과 더하지 않습니다.
    acquire = (weights.policy_catch if open_play(state) and caught else
               weights.acquire * (weights.gamma * after_held - before_held) if valid else 0.)
    hold = weights.hold_per_second * dt if valid and before_held and after_held else 0.
    return GoalkeeperReward(goal, ret, approach, acquire, hold, goal + ret + approach + acquire + hold)


def assign_baseline_role_rewards(field, goalkeeper, team_id, is_goalkeeper, active, controlled_team=0):
    """고정 길이 선수별 보상: 우리 필드=baseline, 우리 GK=GK식, 상대·비활성=0."""
    import numpy as np

    teams, keepers, playing = map(np.asarray, (team_id, is_goalkeeper, active))
    if teams.ndim != 1 or teams.shape != keepers.shape or teams.shape != playing.shape:
        raise ValueError("role metadata must have matching one-dimensional shapes")
    if controlled_team not in (0, 1) or np.sum((teams == controlled_team) & keepers) != 1:
        raise ValueError("expected a valid team and exactly one goalkeeper")
    # GK에게 필드 baseline을 추가로 더하지 않습니다. 두 역할 모두 득실점은 각 식에 한 번 포함됩니다.
    return np.where((teams == controlled_team) & playing,
                    np.where(keepers, goalkeeper.total, field.total), 0.).astype(np.float32)
