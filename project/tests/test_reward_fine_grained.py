from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp

from footballworld.core.contact import (
    INTENT_CONTROL, INTENT_PASS, INTENT_SHOT, OUTCOME_INTERCEPTION, OUTCOME_RELEASE, OUTCOME_TRAP,
)
from project.envs.reward_baseline import BaselineSignals, compute_baseline_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter
from project.envs.reward_fine_grained import (
    FineGrainedRewardAdapter, FineGrainedSignals, FineGrainedWeights, compute_fine_grained_reward,
)
from project.tests import test_reward_baseline_adapter as fixture


class FineGrainedRewardTests(unittest.TestCase):
    def test_formula_preserves_baseline_and_gates_bonuses(self):
        base = BaselineSignals(progress=.05, completed_pass=True, open_play_transition=True)
        for signal, expected in ((base, (.005, .005)), (replace(base, goal_reward=1.), (0., 0.)),
                                 (replace(base, open_play_transition=False), (0., 0.)),
                                 (replace(base, valid=False), (0., 0.)),
                                 (replace(base, completed_pass=False), (0., .005))):
            with self.subTest(signal=signal):
                result = compute_fine_grained_reward(FineGrainedSignals(signal, True, True))
                self.assertEqual(result.baseline, compute_baseline_reward(signal))
                self.assertEqual((result.forward_pass_bonus, result.interception_bonus), expected)
                self.assertAlmostEqual(result.total, result.baseline.total + sum(expected))
        self.assertEqual(compute_fine_grained_reward(FineGrainedSignals(base, True, True),
                                                    weights=FineGrainedWeights(0., 0.)).total,
                         compute_baseline_reward(base).total)


class FineGrainedAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = fixture.AdapterTests()
        cls.fixtures.setUpClass()

    def setUp(self):
        self.adapter = FineGrainedRewardAdapter(self.fixtures.env)
        self.control = BaselineRewardAdapter(self.fixtures.env)
        self.state = self.fixtures.state
        self.result = self.fixtures.result

    def loose(self, tick, carrier=1):
        state = self.state(tick, carrier=carrier)
        return state._replace(possession=state.possession._replace(control_ticks=jnp.int32(0)))

    def signals(self, before, result):
        actual = self.adapter.signals(before, result)
        self.assertEqual(actual.baseline, self.control.signals(before, result))
        return actual

    def test_forward_direction_and_delayed_control(self):
        for distance in (4., 0., -4.):
            with self.subTest(distance=distance):
                self.adapter.reset()
                self.control.reset()
                start, flight, touch = self.state(), self.loose(1), self.loose(2)
                self.assertFalse(self.signals(start, self.result(flight, 1, INTENT_PASS, OUTCOME_RELEASE, True)).forward_pass)
                self.assertFalse(self.signals(flight, self.result(touch, 2, INTENT_CONTROL, OUTCOME_TRAP)).forward_pass)
                direction = int(start.attack_direction[0])
                received = self.state(3, x=distance * direction, carrier=2)
                signal = self.signals(touch, self.result(received))
                self.assertTrue(signal.baseline.completed_pass)
                self.assertEqual(signal.forward_pass, distance > 0)
                same_control = received._replace(control_tick=jnp.int32(4))
                self.assertFalse(self.signals(received, self.result(same_control)).forward_pass)

    def test_forward_pass_completed_in_one_control_frame(self):
        before = self.state()
        after = self.state(1, x=3. * int(before.attack_direction[0]), carrier=2)
        release = self.result(after, 1, INTENT_PASS, OUTCOME_RELEASE, True)
        receive = self.result(after, 2, INTENT_CONTROL, OUTCOME_TRAP)
        receive.events = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), release.events, receive.events)
        self.assertTrue(self.signals(before, receive).forward_pass)

    def test_interception_counts_when_same_player_establishes_control(self):
        start, flight, touch = self.state(carrier=6), self.loose(1, 6), self.loose(2)
        self.assertFalse(self.signals(start, self.result(flight, 6, INTENT_PASS, OUTCOME_RELEASE, True)).interception)
        self.assertFalse(self.signals(flight, self.result(touch, 2, INTENT_CONTROL, OUTCOME_INTERCEPTION)).interception)
        received = self.state(3, x=1., carrier=2)
        signal = self.signals(touch, self.result(received))
        self.assertTrue(signal.interception)
        self.assertFalse(signal.baseline.tackle)
        self.assertAlmostEqual(compute_fine_grained_reward(signal).interception_bonus, .005)
        same_control = received._replace(control_tick=jnp.int32(4))
        self.assertFalse(self.signals(received, self.result(same_control)).interception)

    def test_interception_rejects_other_plays_and_interruption(self):
        for case in ('shot', 'teammate_pass', 'reset', 'other_touch', 'trap', 'wrong_carrier'):
            with self.subTest(case=case):
                self.adapter.reset()
                self.control.reset()
                passer = 1 if case == 'teammate_pass' else 6
                start, flight, middle = self.state(carrier=passer), self.loose(1, passer), self.loose(2)
                intent = INTENT_SHOT if case == 'shot' else INTENT_PASS
                self.signals(start, self.result(flight, passer, intent, OUTCOME_RELEASE, True))
                options = {'reset': self.result(middle, halftime_reset=True),
                           'other_touch': self.result(middle, 7, INTENT_CONTROL, OUTCOME_TRAP)}
                self.signals(flight, options.get(case, self.result(middle)))
                after = self.state(3, carrier=3 if case == 'wrong_carrier' else 2)
                outcome = OUTCOME_TRAP if case == 'trap' else OUTCOME_INTERCEPTION
                self.assertFalse(self.signals(middle, self.result(after, 2, INTENT_CONTROL, outcome)).interception)


if __name__ == '__main__':
    unittest.main()
