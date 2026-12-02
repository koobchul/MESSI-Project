# 인위적으로 만든 입력으로 보상식을 검증합니다. 실제 경기·정책 성능 테스트는 아닙니다.
"""Dedicated formula validation; run with Python unittest (no JAX needed)."""
import unittest
from dataclasses import replace

from project.envs.reward_baseline import (
    BaselineSignals, BaselineWeights, compute_baseline_reward,
)


class BaselineRewardTests(unittest.TestCase):
    # 기본 입력은 확인된 사건이 없으므로 보상도 0이어야 합니다.
    def test_idle_and_default_inputs(self):
        self.assertEqual(compute_baseline_reward(BaselineSignals()).total, 0.)

    # 공격=0.2+0.1+0.1=0.4, 수비=0.03+0.1-0.1=0.03, 합계=0.043인지 검사합니다.
    def test_attack_and_defense_formula(self):
        s = BaselineSignals(progress=.2, completed_pass=True, shot=True,
                            pressure_change=.3, tackle=True, opponent_progress=.1,
                            open_play_transition=True)
        r = compute_baseline_reward(s)
        self.assertAlmostEqual(r.attack, .4)
        self.assertAlmostEqual(r.defense, .03)
        self.assertAlmostEqual(r.total, .043)
        self.assertAlmostEqual(r.total, r.goal + r.weighted_attack + r.weighted_defense)

    # 득점·실점이 있으면 보조 신호가 들어와도 환경의 골 보상만 유지해야 합니다.
    def test_goals_preserved_despite_reset_signals(self):
        for goal in (-1., 1., 2.):
            s = BaselineSignals(goal_reward=goal, progress=1., shot=True,
                                tackle=True, open_play_transition=True)
            r = compute_baseline_reward(s)
            self.assertEqual(r.total, goal)
            self.assertEqual((r.attack, r.defense), (0., 0.))

    # 오픈플레이가 아닌 전환은 보조 보상 0, padding은 전체 보상 0인지 확인합니다.
    def test_placement_and_padding(self):
        s = BaselineSignals(progress=1., completed_pass=True, shot=True, tackle=True)
        self.assertEqual(compute_baseline_reward(s).total, 0.)
        self.assertEqual(compute_baseline_reward(replace(s, goal_reward=1., valid=False)).total, 0.)

    # 우리 전진·압박 증가는 이득, 상대 전진은 손해이며 반대 변화는 부호도 반대여야 합니다.
    def test_signed_progress_and_pressure(self):
        for field, sign in (("progress", 1), ("pressure_change", 1), ("opponent_progress", -1)):
            with self.subTest(field=field):
                forward = compute_baseline_reward(BaselineSignals(**{field: .2}, open_play_transition=True))
                backward = compute_baseline_reward(BaselineSignals(**{field: -.2}, open_play_transition=True))
                self.assertGreater(sign * forward.total, 0.)
                self.assertAlmostEqual(forward.total, -backward.total)

    # 공격·수비 가중치를 0으로 두면 보조 신호가 있어도 보조 보상은 없어야 합니다.
    def test_zero_weights_recover_sparse_reward(self):
        s = BaselineSignals(progress=1., shot=True, tackle=True, open_play_transition=True)
        self.assertEqual(compute_baseline_reward(s, BaselineWeights(attack=0., defense=0.)).total, 0.)

    # 다음 입력의 사건 플래그가 False이면 추가 지급하지 않습니다. 자동 중복 감지를 검증하는 것은 아닙니다.
    def test_events_do_not_repeat_without_receipts(self):
        event = BaselineSignals(completed_pass=True, shot=True, tackle=True, open_play_transition=True)
        self.assertGreater(compute_baseline_reward(event).total, 0.)
        self.assertEqual(compute_baseline_reward(BaselineSignals(open_play_transition=True)).total, 0.)

    # NaN·무한대·범위 초과 신호·음수 가중치·bool이 아닌 사건 값을 거부하는지 확인합니다.
    def test_invalid_inputs_rejected(self):
        for value in (float('nan'), float('inf'), -1.1, 1.1):
            with self.assertRaises(ValueError):
                BaselineSignals(progress=value)
        for value in (float('nan'), float('inf'), -1.):
            with self.assertRaises(ValueError):
                BaselineWeights(attack=value)
        with self.assertRaises(ValueError):
            BaselineSignals(shot=2)


# 파일 직접 실행 또는 python -m unittest로 위 검사를 실행합니다.
if __name__ == '__main__':
    unittest.main()
