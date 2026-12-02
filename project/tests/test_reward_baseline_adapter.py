"""실제 환경 자료구조로 만드는 통제된 전환 테스트. 경기 성능 평가는 아닙니다."""
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp

from footballworld.environment.transition import _empty_substep_events
from footballworld.core.contact import INTENT_PASS, INTENT_SHOT, OUTCOME_RELEASE, OUTCOME_TRAP, OUTCOME_TACKLE_WON
from project.envs.messi_5v5 import make_5v5_env
from project.envs.reward_baseline import compute_baseline_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter


class AdapterTests(unittest.TestCase):
    @classmethod
    # 환경 초기화는 클래스 전체에서 한 번만 수행해 테스트 준비 비용을 줄입니다.
    def setUpClass(cls):
        cls.env, cls.reset = make_5v5_env(seed=0)

    # 각 테스트에는 새 어댑터를 사용해 이전 테스트의 패스 이력이 섞이지 않게 합니다.
    def setUp(self):
        self.adapter = BaselineRewardAdapter(self.env)

    # 실제 환경 상태 구조를 복사해 공·선수·점유를 통제합니다. 자연 경기에서 발생한 장면은 아닙니다.
    def state(self, tick=0, x=0., carrier=1):
        s = self.reset.rollout.state
        positions = s.players.position.at[carrier].set(jnp.array([x+.2, 0.]))
        return s._replace(control_tick=jnp.int32(tick),
            players=s.players._replace(position=positions),
            ball=s.ball._replace(position=jnp.array([x, 0., .11]), live=jnp.bool_(True)),
            restart=s.restart._replace(kind=jnp.int32(0)),
            possession=s.possession._replace(player=jnp.int32(carrier),
                team=s.players.team_id[carrier], control_ticks=jnp.int32(2)))

    # 환경 결과와 같은 필드를 가진 가짜 결과를 만듭니다. 필요한 접촉만 서브스텝 하나에 주입합니다.
    def result(self, after, actor=-1, intent=0, outcome=0, kick=False, **overrides):
        events = jax.tree.map(lambda x: jnp.expand_dims(x, 0), _empty_substep_events(jnp.float32))
        if actor >= 0:
            contact = events.deliberate_contact._replace(actor=jnp.array([actor]), intent=jnp.array([intent]),
                outcome=jnp.array([outcome]), kick_applied=jnp.array([kick]))
            contacts = events.contacts._replace(occurred=events.contacts.occurred.at[0, 0].set(True),
                actor=events.contacts.actor.at[0, 0].set(actor),
                position=events.contacts.position.at[0, 0].set(jnp.array([0., 0., .11])))
            events = events._replace(deliberate_contact=contact, contacts=contacts)
        fields = dict(rollout=self.reset.rollout._replace(state=after), reward=jnp.zeros(2),
                      terminal_frozen=False, restart_opened=False, halftime_reset=False,
                      event_budget_exhausted=False, contest_override_valid=True, events=events)
        # 재시작·득점 등 테스트별 예외 조건만 선택적으로 덮어씁니다.
        fields.update(overrides)
        return SimpleNamespace(**fields)

    # 실제 제어 거리 안에서 공을 전진시키면 공격 방향과 경기장 길이에 맞는 신호가 나오는지 검사합니다.
    def test_verified_progress(self):
        signals = self.adapter.signals(self.state(), self.result(self.state(1, x=1.)))
        self.assertAlmostEqual(signals.progress, float(self.state().attack_direction[0])/self.env.stadium.length)
        self.assertNotEqual(compute_baseline_reward(signals).total, 0.)

    # 점유 번호가 남아 있어도 선수가 공에서 멀어지면 전진 보상을 인정하지 않아야 합니다.
    def test_stale_possession_not_rewarded(self):
        s = self.state(1, x=1.)
        s = s._replace(players=s.players._replace(position=s.players.position.at[1].set(jnp.array([30., 0.]))))
        self.assertEqual(self.adapter.signals(self.state(), self.result(s)).progress, 0.)

    # 재배치·사건 예산 소진에서는 보조 보상을 차단하고, 득점 보상 자체는 유지하는지 검사합니다.
    def test_reset_goal_and_invalid_rows(self):
        for overrides in ({'halftime_reset': True}, {'restart_opened': True}, {'event_budget_exhausted': True}):
            self.adapter.reset()
            signals = self.adapter.signals(self.state(), self.result(self.state(1, x=10.), **overrides))
            self.assertFalse(signals.open_play_transition)
            self.assertEqual(compute_baseline_reward(signals).total, 0.)
        self.adapter.reset()
        signals = self.adapter.signals(self.state(), self.result(self.state(1), reward=jnp.array([1., -1.])))
        self.assertEqual(compute_baseline_reward(signals).total, 1.)

    # 전진·백·횡패스 모두 동료의 실제 수신 때 한 번만 보상하며 킥 자체에는 보상하지 않습니다.
    def test_completed_pass_any_direction_and_no_duplicate(self):
        for x, y in ((5., 0.), (-5., 0.), (0., 5.)):
            with self.subTest(receive_position=(x, y)):
                self.adapter.reset()
                start = self.state()
                flying = self.state(1, x=.5)
                flying = flying._replace(possession=flying.possession._replace(control_ticks=jnp.int32(0)))
                first = self.adapter.signals(start, self.result(flying, 1, INTENT_PASS, OUTCOME_RELEASE, True))
                self.assertFalse(first.completed_pass)
                received = self.state(2, x=x, carrier=2)
                # 횡패스도 실제 제어 반경 안에서 받도록 공과 수신자의 y 좌표를 함께 옮깁니다.
                received = received._replace(
                    ball=received.ball._replace(position=jnp.array([x, y, .11])),
                    players=received.players._replace(position=received.players.position.at[2].set(jnp.array([x+.2, y]))))
                signal = self.adapter.signals(flying, self.result(received, 2, 1, OUTCOME_TRAP))
                self.assertTrue(signal.completed_pass)
                self.assertAlmostEqual(compute_baseline_reward(signal).weighted_attack, .01)
                following = received._replace(control_tick=jnp.int32(3))
                self.assertFalse(self.adapter.signals(received, self.result(following)).completed_pass)

    # 자기 패스를 본인이 다시 잡거나 패스 기록 없이 동료가 제어한 경우에는 패스 성공이 아닙니다.
    def test_pass_requires_prior_release_and_different_receiver(self):
        start = self.state()
        after = self.state(1, x=1., carrier=2)
        self.assertFalse(self.adapter.signals(start, self.result(after, 2, 1, OUTCOME_TRAP)).completed_pass)
        self.adapter.reset()
        flying = self.state(1)
        self.adapter.signals(start, self.result(flying, 1, INTENT_PASS, OUTCOME_RELEASE, True))
        self.assertFalse(self.adapter.signals(flying, self.result(self.state(2), 1, 1, OUTCOME_TRAP)).completed_pass)

    def test_first_touch_can_precede_verified_reception(self):
        start = self.state()
        flying = self.state(1)
        flying = flying._replace(possession=flying.possession._replace(control_ticks=jnp.int32(0)))
        touched = flying._replace(control_tick=jnp.int32(2))
        received = self.state(3, x=1., carrier=2)
        self.adapter.signals(start, self.result(flying, 1, INTENT_PASS, OUTCOME_RELEASE, True))
        contact = self.result(touched, 2, 1, OUTCOME_TRAP)
        self.assertFalse(self.adapter.signals(flying, contact).completed_pass)
        self.assertEqual(self.adapter.memory.receiver, 2)
        # Control can become verifiable after the touch, without another contact receipt.
        reward = self.adapter.signals(touched, self.result(received))
        self.assertTrue(reward.completed_pass)
        self.assertAlmostEqual(compute_baseline_reward(reward).weighted_attack, .01)
        self.assertFalse(self.adapter.signals(received, self.result(self.state(4, x=1., carrier=2))).completed_pass)

    def test_pending_receiver_is_discarded_on_interruption(self):
        for reason in ("opponent_touch", "other_teammate_touch", "restart", "timeout", "new_kick"):
            with self.subTest(reason=reason):
                self.adapter.reset()
                self.adapter.pass_timeout = 2 if reason == "timeout" else 50
                start = self.state()
                flying = self.state(1)
                flying = flying._replace(possession=flying.possession._replace(control_ticks=jnp.int32(0)))
                touched = flying._replace(control_tick=jnp.int32(2))
                self.adapter.signals(start, self.result(flying, 1, INTENT_PASS, OUTCOME_RELEASE, True))
                self.adapter.signals(flying, self.result(touched, 2, 1, OUTCOME_TRAP))
                self.assertEqual(self.adapter.memory.receiver, 2)
                middle = touched._replace(control_tick=jnp.int32(3))
                interruption = {
                    "opponent_touch": self.result(middle, 6, 1, OUTCOME_TRAP),
                    "other_teammate_touch": self.result(middle, 3, 1, OUTCOME_TRAP),
                    "restart": self.result(middle, restart_opened=True),
                    "timeout": self.result(middle),
                    "new_kick": self.result(middle, 2, INTENT_SHOT, OUTCOME_RELEASE, True),
                }[reason]
                self.assertFalse(self.adapter.signals(touched, interruption).completed_pass)
                if reason == "timeout":
                    following = middle._replace(control_tick=jnp.int32(4))
                    self.adapter.signals(middle, self.result(following))
                    middle = following
                end = self.state(int(middle.control_tick) + 1, x=1., carrier=2)
                self.assertFalse(self.adapter.signals(middle, self.result(end, 2, 1, OUTCOME_TRAP)).completed_pass)

    # 패스 뒤 상대가 공을 제어하면 나중에 동료가 얻어도 이전 패스 성공으로 인정하지 않습니다.
    def test_opponent_touch_breaks_pass(self):
        s = self.state()
        mid = self.state(1, x=1., carrier=6)
        self.adapter.signals(s, self.result(mid, 1, INTENT_PASS, OUTCOME_RELEASE, True))
        signal = self.adapter.signals(mid, self.result(self.state(2, x=5., carrier=2), 2, 1, OUTCOME_TRAP))
        self.assertFalse(signal.completed_pass)

    # 환경의 태클 성공 판정과 실제 점유 회복이 함께 있어야 탈취 신호가 발생합니다.
    def test_realized_tackle_required(self):
        signal = self.adapter.signals(self.state(carrier=6), self.result(self.state(1), 1, 5, OUTCOME_TACKLE_WON))
        self.assertTrue(signal.tackle)
        self.adapter.reset()
        self.assertFalse(self.adapter.signals(self.state(carrier=6), self.result(self.state(1))).tackle)

    # 골문 방향 속도가 같아도 실제 킥 적용 기록이 없으면 슛 보상을 주지 않습니다.
    def test_shot_requires_actual_release_and_goal_direction(self):
        after = self.state(1)
        direction = float(after.attack_direction[0])
        after = after._replace(ball=after.ball._replace(velocity=jnp.array([20.*direction, 0., 0.])))
        self.assertTrue(self.adapter.signals(self.state(), self.result(after, 1, INTENT_SHOT, OUTCOME_RELEASE, True)).shot)
        self.adapter.reset()
        self.assertFalse(self.adapter.signals(self.state(), self.result(after, 1, INTENT_SHOT, OUTCOME_RELEASE, False)).shot)

    # 양 끝의 점유 팀이 같아도 중간 킥이 있으면 연속 점유 전진으로 중복 해석하지 않습니다.
    def test_kick_is_not_continuous_possession_progress(self):
        signal = self.adapter.signals(self.state(), self.result(self.state(1, x=1.), 1, INTENT_PASS, OUTCOME_RELEASE, True))
        self.assertEqual(signal.progress, 0.)

    # 같은 상대 소유자에게 접근할 때만 압박 변화가 생기며 소유자 교체 때는 차이를 보상하지 않습니다.
    def test_pressure_same_carrier_only(self):
        before = self.state(carrier=6)
        # 킥오프 배치에서 이미 가까운 다른 동료의 영향을 제거해 접근 변화만 분리합니다.
        positions = before.players.position.at[:5].set(jnp.array([30., 30.]))
        before = before._replace(players=before.players._replace(position=positions))
        after = before._replace(control_tick=jnp.int32(1))
        after = after._replace(players=after.players._replace(
            position=after.players.position.at[1].set(jnp.array([1., 0.]))))
        self.assertGreater(self.adapter.signals(before, self.result(after)).pressure_change, 0.)
        self.adapter.reset()
        self.assertEqual(self.adapter.signals(before, self.result(self.state(1, carrier=7))).pressure_change, 0.)

    # 같은 전환을 다시 전달하면 예외를 내어 실수로 같은 사건을 중복 처리하지 않게 합니다.
    def test_duplicate_transition_rejected(self):
        result = self.result(self.state(1))
        self.adapter.signals(self.state(), result)
        with self.assertRaises(ValueError):
            self.adapter.signals(self.state(), result)


# python -m unittest project.tests.test_reward_baseline_adapter -v로도 실행할 수 있습니다.
if __name__ == '__main__':
    unittest.main()
