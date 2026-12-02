"""골키퍼 보상 이식과 역할별 배정을 검증합니다. 경기는 실행하지 않습니다."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.constants import RK_GK_HOLD
from footballworld.core.contact import OUTCOME_CATCH, INTENT_SOURCE_POLICY
from footballworld.environment.transition import _empty_substep_events
from project.envs.reward_baseline import (
    BaselineSignals, GoalkeeperWeights, GoalkeeperReward,
    compute_baseline_reward, compute_goalkeeper_reward, assign_baseline_role_rewards,
)

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'project/releases/messi11_candidate_1059401/review/candidate_runtime/vendor/project/envs'


class GoalkeeperRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 실제 기존 11v11 명단으로 초기화하되 step이나 정책 실행은 하지 않습니다.
        spec = importlib.util.spec_from_file_location('gk_test_env', VENDOR / 'messi_11v11.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.env, cls.initial = module.make_env(seed=0)

        # 이전 파일에서 GK에 필요한 원본 함수·계수·계산 구간만 추출합니다.
        # 필드 전술 모듈을 가짜로 대체하지 않고, 기존 GK 수식 자체와 비교하기 위함입니다.
        source = (VENDOR / 'reward11.py').read_text()
        tree = ast.parse(source)
        selected = [node for node in tree.body if
                    (isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom))
                    or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CONFIG' for t in node.targets))
                    or (isinstance(node, ast.FunctionDef) and node.name in ('carrier', 'possession', 'gk_local'))]
        namespace = {}
        exec(compile(ast.Module(body=selected, type_ignores=[]), 'legacy_gk_helpers', 'exec'), namespace)
        block = source[source.index('    gk=jnp.argmax'):source.index('    from project.envs.tactical_reward')]
        body = ('def legacy(env,state,result,gamma=.995):\n'
                '    nxt=result.rollout.state;dt=env.timebase.control_dt;p=state.players;c=result.events.deliberate_contact\n'
                '    valid=open_play(state)&open_play(nxt)&(state.attack_direction[0]==nxt.attack_direction[0])&(result.reward[0]==0)\n'
                + block + '    return jnp.asarray([ret,ga,gc,gh])\n')
        exec(body, namespace)
        cls.legacy = staticmethod(namespace['legacy'])

    def state(self, x=-51., ball_x=-51., held=False):
        # 골문 근처의 낮은 공과 GK 위치를 독립적으로 설정합니다.
        s = self.initial.rollout.state
        return s._replace(
            ball=s.ball._replace(position=jnp.array([ball_x, .2, .11]), velocity=jnp.zeros(3), live=jnp.bool_(True)),
            players=s.players._replace(position=s.players.position.at[0].set(jnp.array([x, 0.]))),
            restart=s.restart._replace(kind=jnp.int32(0)),
            possession=s.possession._replace(player=jnp.int32(0 if held else -1), team=jnp.int32(0 if held else -1), control_ticks=jnp.int32(2 if held else 0)),
        )

    def result(self, s, catch=False, source=INTENT_SOURCE_POLICY, goal=0., frozen=False):
        # 실제 사건 자료구조에 캐치 사실만 주입하는 통제된 입력입니다.
        events = jax.tree.map(lambda x: jnp.expand_dims(x, 0), _empty_substep_events(jnp.float32))
        if catch:
            events = events._replace(deliberate_contact=events.deliberate_contact._replace(
                actor=jnp.array([0]), outcome=jnp.array([OUTCOME_CATCH]), intent_source=jnp.array([source])))
        return SimpleNamespace(rollout=self.initial.rollout._replace(state=s), events=events,
                               reward=jnp.array([goal, -goal]), terminal_frozen=frozen)

    def test_original_four_components_match(self):
        # 접근·획득·상실·유지·골문 이탈·득점 전환의 원본 식과 수치 일치를 확인합니다.
        cases = [(self.state(x=-49.), self.state()),
                 (self.state(), self.state(held=True)),
                 (self.state(held=True), self.state()),
                 (self.state(held=True), self.state(held=True)),
                 (self.state(x=-20.), self.state(x=-20.))]
        for before, after in cases:
            for goal in (0., 1., -1.):
                with self.subTest(x=float(before.players.position[0, 0]), goal=goal):
                    result = self.result(after, goal=goal)
                    actual = compute_goalkeeper_reward(self.env, before, result)
                    expected = np.asarray(self.legacy(self.env, before, result))
                    np.testing.assert_allclose(
                        [actual.return_position, actual.local_approach, actual.acquire_or_catch, actual.hold],
                        expected, atol=1e-7, rtol=1e-5)
                    self.assertAlmostEqual(actual.total, goal + float(expected.sum()), places=6)

    def test_policy_catch_survives_keeper_hold_restart(self):
        # 캐치로 GK_HOLD가 열려도 +0.2를 유지하고 일반 점유 획득과 중복 지급하지 않습니다.
        before = self.state()
        after = self.state(held=True)
        after = after._replace(restart=after.restart._replace(kind=jnp.int32(RK_GK_HOLD)))
        result = self.result(after, catch=True)
        actual = compute_goalkeeper_reward(self.env, before, result)
        self.assertEqual(actual.acquire_or_catch, .2)
        self.assertEqual(actual.hold, 0.)
        np.testing.assert_allclose(
            [actual.return_position, actual.local_approach, actual.acquire_or_catch, actual.hold],
            np.asarray(self.legacy(self.env, before, result)), atol=1e-7)
        self.assertEqual(compute_goalkeeper_reward(self.env, before, self.result(after, catch=True, source=0)).acquire_or_catch, 0.)

    def test_frozen_transition_is_zero(self):
        # 원본에서 별도로 막지 않았던 종료 후 반복 벌점을 외부 진단 단계에서 차단합니다.
        s = self.state(x=-20.)
        self.assertEqual(compute_goalkeeper_reward(self.env, s, self.result(s, frozen=True)).total, 0.)

    def test_per_player_role_assignment(self):
        # GK에게 필드 보상을 더하지 않고 상대 및 비활성 선수는 배정 대상에서 제외합니다.
        p = self.initial.rollout.state.players
        field = compute_baseline_reward(BaselineSignals(goal_reward=1.))
        keeper = GoalkeeperReward(1., -.2, 0., 0., 0., .8)
        active = p.active.at[1].set(False)
        rewards = assign_baseline_role_rewards(field, keeper, p.team_id, p.is_goalkeeper, active)
        np.testing.assert_allclose(rewards[:11], [.8, 0.] + [1.] * 9)
        np.testing.assert_array_equal(rewards[11:], 0.)

    def test_invalid_goalkeeper_configuration(self):
        # 보상 부호·나눗셈 오류가 생기는 잘못된 설정은 계산 전에 거부합니다.
        for kwargs in ({'gamma': 1.1}, {'approach_scale_m': 0.}, {'acquire': -1.}):
            with self.assertRaises(ValueError):
                GoalkeeperWeights(**kwargs)
        p = self.initial.rollout.state.players
        field = compute_baseline_reward(BaselineSignals())
        keeper = GoalkeeperReward(0., 0., 0., 0., 0., 0.)
        with self.assertRaises(ValueError):
            assign_baseline_role_rewards(field, keeper, p.team_id, jnp.zeros_like(p.is_goalkeeper), p.active)


if __name__ == '__main__':
    unittest.main()
