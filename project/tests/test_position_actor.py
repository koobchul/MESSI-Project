import unittest

import jax
import jax.numpy as jnp
import numpy as np

from project.algorithms.buffer import Transition
from project.algorithms.optim import make_optimizer
from project.algorithms.update import ppo_update_epochs
from project.models.action_head import HybridActionHead
from project.models.action_sampling import action_log_prob, sample_action
from project.models.critic import CentralizedCritic
from project.models.intent_guard import RELEASE_11V11_OBS_DIM, apply_retouch_guard
from project.models.mlp_actor import MLPActorBackbone
from project.models.position_actor import (
    FIELD_POSITIONS, PositionLayers, field_position_sizes, position_actor_optimizer,
    require_actor_mode, split_field_actor,
)
from project.run_role_reward_ppo_11v11 import (
    FIVE_ACTOR_LAYOUT, FIVE_ROLES, checkpoint_kind, initialize_5v5_actors,
    initialize_role_actors, load_5v5_actors, load_environment_module, unused_player_rows,
)


class PositionActorTests(unittest.TestCase):
    def setUp(self):
        self.backbone = MLPActorBackbone(8, 4)
        self.head = HybridActionHead()
        self.obs = jax.random.normal(jax.random.key(8), (5, RELEASE_11V11_OBS_DIM))
        self.slots = {"field": np.arange(1, 5), "gk": np.asarray([0])}
        self.shared = initialize_5v5_actors(
            initialize_role_actors(self.backbone, self.head, self.obs, self.slots, 10), "2-1-1",
        )
        self.position = split_field_actor(self.shared)

    def test_jitted_routing_and_gradient_isolation(self):
        sizes = field_position_sizes(FIVE_ROLES["2-1-1"], self.slots["field"])
        self.assertEqual(sizes, (2, 1, 1))
        full_roles = load_environment_module().ROLES
        self.assertEqual(field_position_sizes(full_roles, np.arange(1, 11)), (4, 4, 2))
        with self.assertRaises(ValueError):
            field_position_sizes(FIVE_ROLES["2-2"], self.slots["field"])

        backbone = PositionLayers(self.backbone, sizes)
        head = PositionLayers(self.head, sizes)

        @jax.jit
        def distribution(params, obs):
            latent = backbone.apply({"params": params["backbone"]}, obs)
            return head.apply({"params": params["head"]}, latent)

        field_obs = jnp.broadcast_to(self.obs[1:], (2, 4, self.obs.shape[-1]))
        latent = self.backbone.apply({"params": self.shared["field"]["backbone"]}, field_obs)
        expected = self.head.apply({"params": self.shared["field"]["head"]}, latent)
        params = self.position["field"]
        actual = distribution(params, field_obs)
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_allclose(left, right, atol=1e-6)
        grads = jax.grad(lambda p: distribution(p, field_obs).intent_logits[..., :2, :].sum())(params)
        for position in FIELD_POSITIONS:
            leaves = jax.tree.leaves({layer: groups[position] for layer, groups in grads.items()})
            self.assertEqual(any(np.any(leaf) for leaf in leaves), position == "def")
        optimizer = position_actor_optimizer(make_optimizer())
        updates, _ = optimizer.update(grads, optimizer.init(params), params)
        for position in ("mid", "fwd"):
            self.assertFalse(any(np.any(leaf) for leaf in jax.tree.leaves(
                {layer: groups[position] for layer, groups in updates.items()}
            )))

    def test_four_actors_are_transferred_and_legacy_checkpoint_is_rejected(self):
        checkpoint = {
            "kind": checkpoint_kind(5), "actor_layout": FIVE_ACTOR_LAYOUT,
            "formation_5v5": "2-1-1", "field_actor_mode": "position", "cumulative_steps": 128,
            "actor_params": self.position,
        }
        require_actor_mode(checkpoint, "position")
        with self.assertRaises(ValueError):
            require_actor_mode(checkpoint, "shared")
        with self.assertRaises(ValueError):
            require_actor_mode({}, "position")

        full_slots = {"field": np.arange(1, 11), "gk": np.asarray([0])}
        template = split_field_actor(initialize_role_actors(
            self.backbone, self.head, jnp.zeros((22, RELEASE_11V11_OBS_DIM)), full_slots, 20,
        ))
        transferred = load_5v5_actors(checkpoint, template, expected_formation="2-1-1")
        for left, right in zip(jax.tree.leaves(transferred), jax.tree.leaves(self.position), strict=True):
            np.testing.assert_array_equal(left, right)
        kernel = self.position["field"]["backbone"]["mid"]["Dense_0"]
        row = int(unused_player_rows("2-1-1")[0])
        field = self.position["field"]
        mid = {**field["backbone"]["mid"], "Dense_0": {**kernel, "kernel": kernel["kernel"].at[row, 0].set(1)}}
        invalid = {**self.position, "field": {**field, "backbone": {**field["backbone"], "mid": mid}}}
        with self.assertRaisesRegex(ValueError, "nonzero weights"):
            load_5v5_actors({**checkpoint, "actor_params": invalid}, template)

    def test_ppo_uses_the_same_single_field_critic_update(self):
        observations = jnp.broadcast_to(self.obs[1:], (3, 4, self.obs.shape[-1]))
        observations = observations.at[..., -6:].set(1)
        shared = self.shared["field"]
        latent = self.backbone.apply({"params": shared["backbone"]}, observations)
        dist = apply_retouch_guard(self.head.apply({"params": shared["head"]}, latent), observations)
        samples = sample_action(dist, jax.random.key(40))
        log_prob = action_log_prob(dist, samples.action.intent, samples.pre_tanh_continuous)
        value_obs = jnp.ones((3, 8))
        critic = CentralizedCritic(8, 4)
        critic_params = critic.init(jax.random.key(41), value_obs)["params"]
        ends = jnp.zeros(3, dtype=bool)
        values = critic.apply({"params": critic_params}, value_obs)
        returns = jnp.array([-1., 1., 2.])
        batch = Transition(observations, value_obs, samples.action.intent, samples.pre_tanh_continuous,
                           log_prob, values, returns, ends, ends, ends, retouch_guard_enabled=True)
        optimizer = make_optimizer()
        variants = (
            (shared, optimizer, self.backbone, self.head),
            (self.position["field"], position_actor_optimizer(optimizer),
             PositionLayers(self.backbone, (2, 1, 1)), PositionLayers(self.head, (2, 1, 1))),
        )
        results = [
            ppo_update_epochs(
                actor, critic_params, actor_opt.init(actor), optimizer.init(critic_params),
                actor_opt, optimizer, backbone, head, critic, batch, returns - values, returns,
                num_epochs=1, valid_mask=~ends, actor_valid_mask=jnp.ones((3, 4), dtype=bool),
            )
            for actor, actor_opt, backbone, head in variants
        ]
        for index in (1, 3):
            for shared_leaf, position_leaf in zip(jax.tree.leaves(results[0][index]),
                                                  jax.tree.leaves(results[1][index]), strict=True):
                np.testing.assert_array_equal(shared_leaf, position_leaf)
        for position in FIELD_POSITIONS:
            before = jax.tree.leaves({layer: groups[position] for layer, groups in self.position["field"].items()})
            after = jax.tree.leaves({layer: groups[position] for layer, groups in results[1][0].items()})
            self.assertTrue(any(np.any(left != right) for left, right in zip(before, after, strict=True)))
