"""실제 FootballWorld SI 상태/서브스텝 사건을 baseline 입력으로 변환합니다.

호스트 전용 진단 어댑터입니다. JAX 물리 step과 PPO 수집기는 변경하지 않습니다.
공식 유효 슈팅 대신 프레임 종료 속도의 직선 골문 교차 proxy를 사용합니다.
"""
from dataclasses import dataclass, replace
import math

import jax
import numpy as np

from footballworld.core.contact import (
    INTENT_PASS, INTENT_SHOT, OUTCOME_RELEASE, OUTCOME_TACKLE_WON,
    OUTCOME_TRAP, OUTCOME_INTERCEPTION, OUTCOME_CATCH,
)
from footballworld.dynamics.contact_predicates import verified_controlled_carrier
from project.envs.reward_baseline import BaselineSignals


@dataclass(frozen=True)
class PassMemory:
    # 한 번의 패스에 대한 인과 정보만 보관합니다. 매 에피소드마다 초기화합니다.
    # actor=-1은 추적 중인 패스가 없다는 뜻입니다. origin_x는 접촉 위치(m), tick은 발사 기록 시점입니다.
    actor: int = -1
    origin_x: float = 0.
    tick: int = -1
    receiver: int = -1


class BaselineRewardAdapter:
    # 팀별 인스턴스를 하나씩 사용합니다. 같은 인스턴스에 여러 경기의 상태를 섞지 않습니다.
    def __init__(self, env, team=0, pressure_scale_m=10., pass_timeout_seconds=5., *, trace_pass=False):
        if team not in (0, 1):
            raise ValueError('team must be 0 or 1')
        for value in (pressure_scale_m, pass_timeout_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('adapter scales must be finite and positive')
        self.env, self.team = env, team
        # 두 값은 실험용 설계 prior이며 실제 축구에서 측정한 계수가 아닙니다.
        self.pressure_scale_m = pressure_scale_m
        self.pass_timeout = env.timebase.control_steps_for(pass_timeout_seconds)
        self.memory = PassMemory()
        self.last_tick = None
        self.pass_trace = [] if trace_pass else None
        # 저장된 점유 번호만 믿지 않고 환경의 거리·높이·활성 선수 조건으로 실제 제어를 확인합니다.
        # 이 작은 판정만 JIT 처리하며, 전체 어댑터는 Python/NumPy 기반 호스트 코드입니다.
        self._carrier = jax.jit(lambda state: verified_controlled_carrier(
            state, env.ball, env.reach, env.action_scale))

    def reset(self):
        # 새 경기 시작 시 패스 이력과 시간 연속성 검사 기준을 함께 지웁니다.
        self.memory = PassMemory()
        self.last_tick = None
        if self.pass_trace is not None:
            self.pass_trace.clear()

    def _owner(self, state):
        # 반환값은 (선수 슬롯, 팀 번호)이며, 실제 제어자가 없으면 (-1, -1)입니다.
        actor = int(self._carrier(state))
        release = state.restart_release
        # 재시작 직후 금지된 동일 선수 재접촉은 제어 점유로 보상하지 않습니다.
        if (actor >= 0 and bool(release.active) and bool(release.untouched)
                and actor == int(release.taker)):
            actor = -1
        team = int(state.players.team_id[actor]) if actor >= 0 else -1
        return actor, team

    def _pressure(self, state, carrier):
        # 상대 소유자와 가장 가까운 우리 필드 선수 한 명으로 exp(-거리/척도)를 계산합니다.
        # 골키퍼와 비활성 선수는 제외하고, 접근 선수가 늘어도 보상을 합산하지 않습니다.
        players = state.players
        eligible = (np.asarray(players.active) & ~np.asarray(players.is_goalkeeper)
                    & (np.asarray(players.team_id) == self.team))
        if not eligible.any():
            return 0.
        distances = np.linalg.norm(np.asarray(players.position)[eligible]
                                   - np.asarray(players.position)[carrier], axis=1)
        return math.exp(-float(distances.min()) / self.pressure_scale_m)

    def signals(self, before, result):
        """연속된 step_with_events 결과를 시간 순서로 한 번씩 전달합니다."""
        # 1. 실제 전환 전후 상태를 받아 누락·중복 호출을 검사합니다.
        after = result.rollout.state
        trace = self.pass_trace
        if trace is not None:
            trace.clear()
        tick, next_tick = int(before.control_tick), int(after.control_tick)
        if self.last_tick is not None and tick != self.last_tick:
            raise ValueError('non-contiguous or duplicate transition; reset adapter for a new episode')
        if next_tick < tick or next_tick > tick + 1:
            raise ValueError('expected one environment control step')
        self.last_tick = next_tick
        goal = float(result.reward[self.team])
        valid = not bool(result.terminal_frozen)
        # 2. 재시작·하프타임·득점 배치·불완전한 사건 처리는 보조 보상 대상에서 제외합니다.
        # 득실점은 result.reward를 그대로 보존하고, 이미 종료되어 동결된 행만 무효로 처리합니다.
        safe = bool(
            valid and next_tick == tick + 1 and before.ball.live and after.ball.live
            and int(before.restart.kind) == 0 and int(after.restart.kind) == 0
            and not result.restart_opened and not result.halftime_reset
            and not result.event_budget_exhausted and result.contest_override_valid
            and np.array_equal(before.attack_direction, after.attack_direction)
            and np.array_equal(before.score, after.score)
            and np.array_equal(before.players.player_id, after.players.player_id)
        )
        if not safe or goal != 0:
            if trace is not None:
                trace.append({
                    "reason": "frame_ineligible", "pending_passer": self.memory.actor,
                    "frame_checks": {
                        "valid": valid, "consecutive": next_tick == tick + 1,
                        "before_live": bool(before.ball.live), "after_live": bool(after.ball.live),
                        "before_restart": int(before.restart.kind), "after_restart": int(after.restart.kind),
                        "restart_opened": bool(result.restart_opened), "halftime_reset": bool(result.halftime_reset),
                        "event_budget_exhausted": bool(result.event_budget_exhausted),
                        "contest_override_valid": bool(result.contest_override_valid),
                        "same_attack_direction": bool(np.array_equal(before.attack_direction, after.attack_direction)),
                        "same_score": bool(np.array_equal(before.score, after.score)),
                        "same_roster": bool(np.array_equal(before.players.player_id, after.players.player_id)),
                        "goal_reward": goal,
                    },
                })
            self.memory = PassMemory()
            return BaselineSignals(goal_reward=goal, valid=valid)
        old_actor, old_team = self._owner(before)
        actor, owner = self._owner(after)
        # 3. 서브스텝별 실제 접촉 기록을 CPU로 가져옵니다. 행동 요청과 실현 사건은 구분합니다.
        events = jax.device_get(result.events)
        contact = events.deliberate_contact
        touched_all = np.asarray(events.contacts.actor)[np.asarray(events.contacts.occurred)]
        # 양 끝의 점유만 같아도 중간에 킥/상대 접촉이 있었다면 연속 점유로 간주하지 않습니다.
        released = bool(np.asarray(contact.kick_applied).any())
        continuous = (old_team == owner and owner >= 0 and not released
                      and all(int(after.players.team_id[int(p)]) == owner for p in touched_all if int(p) >= 0))
        # SI 좌표는 미터 단위입니다. 공격 방향 부호를 적용하고 경기장 전체 길이로 나눕니다.
        direction = float(before.attack_direction[self.team])
        dx = float(after.ball.position[0] - before.ball.position[0])
        progress = direction * dx / self.env.stadium.length if continuous and owner == self.team else 0.
        opponent = -direction * dx / self.env.stadium.length if continuous and owner == 1-self.team else 0.
        # 상대 소유자가 바뀌는 순간의 거리 차이를 압박 성과로 잘못 보상하지 않습니다.
        pressure = (self._pressure(after, actor) - self._pressure(before, old_actor)
                    if continuous and old_actor == actor and actor >= 0 and owner == 1-self.team else 0.)

        # 4. 사건을 시간 순서로 읽어 패스 수신·태클 성공·실제 슛을 추출합니다.
        # 현재 신호는 bool이므로 같은 프레임의 여러 사건을 횟수로 누적하지는 않습니다.
        completed = shot = tackle = False
        # 오래된 패스 기록으로 나중의 우연한 점유를 패스 성공으로 연결하지 않습니다.
        if tick - self.memory.tick > self.pass_timeout:
            if trace is not None and self.memory.actor >= 0:
                trace.append({"reason": "timeout", "passer": self.memory.actor})
            self.memory = PassMemory()
        for i, raw_actor in enumerate(contact.actor):
            who = int(raw_actor)
            touched = np.asarray(events.contacts.actor[i])[np.asarray(events.contacts.occurred[i])]
            if self.memory.actor >= 0:
                # 제어가 아직 성립하지 않았다면 실제로 공에 닿은 동료 한 명을 기억합니다.
                passer, receiver = self.memory.actor, self.memory.receiver
                contact_slots = {int(p) for p in touched}
                other_slots = contact_slots - {passer}
                allowed = {receiver} if receiver >= 0 else {passer, actor}
                if actor < 0 and receiver < 0 and len(other_slots) == 1:
                    candidate = next(iter(other_slots))
                    if (0 <= candidate < len(after.players.team_id)
                            and int(after.players.team_id[candidate]) == self.team
                            and bool(after.players.active[candidate])
                            and not bool(contact.kick_applied[i])):
                        self.memory = replace(self.memory, receiver=candidate)
                        allowed.add(candidate)
                        if trace is not None:
                            trace.append({"reason": "receiver_touch_pending", "substep": i,
                                          "passer": passer, "receiver_slot": candidate})
                if not contact_slots <= allowed:
                    if trace is not None:
                        trace.append({"reason": "intervening_contact", "substep": i, "passer": passer,
                                      "contact_slots": [int(p) for p in touched], "verified_carrier_slot": actor})
                    self.memory = PassMemory()
            if who < 0 or int(contact.outcome[i]) == 0:
                continue
            own = int(after.players.team_id[who]) == self.team
            # 방향과 무관하게 다른 동료의 실제 제어가 확인되면 패스 성공입니다.
            if self.memory.receiver >= 0 and who != self.memory.receiver:
                if trace is not None:
                    trace.append({"reason": "intervening_deliberate_contact", "substep": i,
                                  "passer": self.memory.actor, "contact_slot": who})
                self.memory = PassMemory()
            if self.memory.actor >= 0 and self.memory.receiver < 0 and who != self.memory.actor:
                completed = bool(
                    own and who == actor and owner == self.team
                    and int(contact.outcome[i]) in (OUTCOME_TRAP, OUTCOME_INTERCEPTION, OUTCOME_CATCH)
                    and not bool(contact.kick_applied[i]))
                if trace is not None:
                    trace.append({"reason": "reception_check", "substep": i, "passer": self.memory.actor,
                                  "contact_slot": who, "contact_outcome": int(contact.outcome[i]),
                                  "contact_kicked": bool(contact.kick_applied[i]), "own_contact": own,
                                  "verified_carrier_slot": actor, "verified_carrier_team": owner,
                                  "accepted": completed})
                self.memory = PassMemory()
            # CHALLENGE 명령만으로는 부족하며, 환경의 태클 성공과 최종 제어 회복을 요구합니다.
            if int(contact.outcome[i]) == OUTCOME_TACKLE_WON:
                tackle = bool(own and who == actor and owner == self.team and old_team == 1-self.team)
            if bool(contact.kick_applied[i]):
                if trace is not None and self.memory.actor >= 0:
                    trace.append({"reason": "new_kick", "substep": i, "passer": self.memory.actor, "contact_slot": who})
                self.memory = PassMemory()
                if own and int(contact.outcome[i]) == OUTCOME_RELEASE:
                    # 접촉 발생 위치가 확인될 때만 패스 시작점을 저장합니다.
                    matches = np.asarray(events.contacts.occurred[i]) & (np.asarray(events.contacts.actor[i]) == who)
                    if int(contact.intent[i]) == INTENT_PASS and matches.any():
                        origin = np.asarray(events.contacts.position[i])[matches][0]
                        self.memory = PassMemory(who, float(origin[0]), next_tick)
                    if trace is not None and int(contact.intent[i]) == INTENT_PASS:
                        trace.append({"reason": "tracking_started" if matches.any() else "missing_release_contact",
                                      "substep": i, "passer": who})
                    if int(contact.intent[i]) == INTENT_SHOT:
                        # 이후 접촉이 있으면 종료 속도를 이 슛에 귀속할 수 없으므로 제외합니다.
                        later = np.asarray(events.contacts.occurred[i+1:]).any()
                        same_step_others = any(int(p) != who for p in touched)
                        if not later and not same_step_others:
                            pos, vel = np.asarray(after.ball.position), np.asarray(after.ball.velocity)
                            vx = float(vel[0])
                            # 종료 속도를 유지한다고 가정한 골라인 도달 시간과 교차점을 계산합니다.
                            # 중력·항력·회전·향후 선방을 계산하지 않으므로 공식 유효 슈팅이 아닙니다.
                            travel = (direction*self.env.stadium.half_length-float(pos[0])) / vx if direction*vx > 0 else -1.
                            projected = pos + vel * max(travel, 0.)
                            shot = bool(travel > 0 and abs(float(projected[1])) <= self.env.stadium.goal_width/2
                                        and 0 <= float(projected[2]) <= self.env.stadium.goal_height)
        # 첫 터치를 한 동료가 다른 접촉이나 새 킥 없이 제어를 확립하면 한 번 인정합니다.
        if self.memory.receiver >= 0 and actor == self.memory.receiver and owner == self.team:
            if trace is not None:
                trace.append({"reason": "delayed_reception_check", "passer": self.memory.actor,
                              "receiver_slot": actor, "accepted": True})
            completed = True
            self.memory = PassMemory()
        elif owner == 1-self.team or (self.memory.receiver >= 0 and actor >= 0):
            if trace is not None and self.memory.actor >= 0:
                reason = "opponent_control" if owner == 1-self.team else "different_carrier"
                trace.append({"reason": reason, "passer": self.memory.actor, "carrier_slot": actor})
            self.memory = PassMemory()
        return BaselineSignals(goal, progress, completed, shot, pressure, tackle, opponent, True, valid)
