import unittest

import jax.numpy as jnp
import numpy as np

from footballworld.environment.tactics import (
    ROLE_CENTRE_BACK, ROLE_CENTRE_FORWARD, ROLE_CENTRE_MIDFIELDER, ROLE_GOALKEEPER,
)
from footballworld.policies import make_rule_based_policy
from project.envs.messi_5v5 import make_5v5_env, make_5v5_rosters, reset_5v5_env
from project.models.intent_guard import RELEASE_11V11_OBS_DIM
from project.run_pass_reward_ppo_11v11 import encode_release_observation
from project.run_role_reward_ppo_11v11 import (
    FIVE_ACTOR_LAYOUT, FIVE_ROLES, checkpoint_kind, five_player_slots, initialize_5v5_actors, load_5v5_actors,
)
from project.check_baseline_reward_11v11 import load_environment_module


class FiveAsideFormationTests(unittest.TestCase):
    def test_authored_211_is_used_by_both_teams_and_policy(self):
        env, initial = make_5v5_env(seed=0, formation="2-1-1")
        reset = reset_5v5_env(env, 1, formation="2-1-1")
        expect_positions = np.array(((-50, 0), (-30, -15), (-30, 15), (-21, 0), (-9, 0)) * 2)
        expect_role = (ROLE_GOALKEEPER, ROLE_CENTRE_BACK, ROLE_CENTRE_BACK,
                       ROLE_CENTRE_MIDFIELDER, ROLE_CENTRE_FORWARD) * 2
        policy = make_rule_based_policy(env)
        for game in (initial, reset):
            rollout = game.rollout
            roster = env.roster_metadata(rollout)
            roster_si = env.roster_metadata_si(rollout)
            observations = env.observe_all_si(rollout)
            memory = policy.initialize(observations, roster_si)
            # Kickoff may reposition players. Match setup preserves the authored
            # formation in the second-half world orientation.
            future_direction = -np.asarray(rollout.state.attack_direction)[np.asarray(roster.team_id)]
            np.testing.assert_allclose(game.setup.second_half_positions * future_direction[:, None], expect_positions)
            np.testing.assert_array_equal(memory.role, expect_role)
            slots = jnp.asarray(five_player_slots("2-1-1"))
            roles = jnp.eye(4)[jnp.asarray(FIVE_ROLES["2-1-1"] * 2)]
            encoded = encode_release_observation(env, rollout, roster, observations, roster_si, roles, slots)
            self.assertEqual(encoded.shape, (10, RELEASE_11V11_OBS_DIM))
            # Each observer's is_self marker lives in its mapped 11v11 slot.
            players = np.asarray(encoded[:, :660]).reshape(10, 22, 30)
            np.testing.assert_array_equal(np.argmax(players[:, :, 27], axis=1), slots)
        self.assertEqual([p.initial_position for p in make_5v5_rosters()[0]][-2:], [(-10., -8.), (-10., 8.)])

    def test_new_and_legacy_checkpoint_player_slots(self):
        release_roles = load_environment_module().ROLES * 2
        for formation in ("2-2", "2-1-1"):
            self.assertEqual(tuple(release_roles[slot] for slot in five_player_slots(formation)), FIVE_ROLES[formation] * 2)
            actors = {"field": {"backbone": {"Dense_0": {"kernel": jnp.ones((RELEASE_11V11_OBS_DIM, 2))}}}}
            initialize_5v5_actors(actors, formation)
            payload = {"kind": checkpoint_kind(5), "actor_layout": FIVE_ACTOR_LAYOUT, "cumulative_steps": 64,
                       "actor_params": actors}
            if formation != "2-2":
                payload["formation_5v5"] = formation
            restored = load_5v5_actors(payload, actors)
            kernel = np.asarray(restored["field"]["backbone"]["Dense_0"]["kernel"])
            live_slots = np.flatnonzero(kernel[:660].reshape(22, 30, 2).any(axis=(1, 2)))
            np.testing.assert_array_equal(live_slots, five_player_slots(formation))
            wrong = "2-2" if formation == "2-1-1" else "2-1-1"
            with self.assertRaisesRegex(ValueError, "matching formation"):
                load_5v5_actors(payload, actors, expected_formation=wrong)


if __name__ == "__main__":
    unittest.main()
