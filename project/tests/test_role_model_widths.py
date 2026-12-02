import unittest

import jax
import jax.numpy as jnp

from project.models.action_head import HybridActionHead
from project.models.critic import CentralizedCritic
from project.models.intent_guard import RELEASE_11V11_OBS_DIM
from project.models.mlp_actor import MLPActorBackbone
from project.run_role_reward_ppo_11v11 import FRESH_HIDDEN_WIDTHS, mlp_hidden_widths


class RoleModelWidthsTests(unittest.TestCase):
    def test_fresh_actor_and_critics_use_requested_widths(self):
        self.assertEqual(FRESH_HIDDEN_WIDTHS, (1024, 512))
        obs = jnp.zeros((2, RELEASE_11V11_OBS_DIM))
        actor = MLPActorBackbone(*FRESH_HIDDEN_WIDTHS)
        actor_params = actor.init(jax.random.key(0), obs)
        self.assertEqual(mlp_hidden_widths(actor_params["params"]), (1024, 512))
        latent = jax.jit(actor.apply)(actor_params, obs)
        self.assertEqual(latent.shape, (2, 512))
        head = HybridActionHead()
        output = head.apply(head.init(jax.random.key(1), latent), latent)
        self.assertEqual(output.intent_logits.shape, (2, 6))
        self.assertEqual(output.continuous_mean.shape, (2, 7))
        self.assertEqual(output.continuous_log_std.shape, (2, 7))

        critic = CentralizedCritic(*FRESH_HIDDEN_WIDTHS)
        for input_size in (411, 747):
            state = jnp.zeros((2, input_size))
            params = critic.init(jax.random.key(2), state)
            self.assertEqual(mlp_hidden_widths(params["params"]), (1024, 512))
            self.assertEqual(params["params"]["Dense_2"]["kernel"].shape, (512, 1))
            self.assertEqual(jax.jit(critic.apply)(params, state).shape, (2,))

    def test_legacy_default_weights_load_with_inferred_widths(self):
        for model_class, input_size in ((MLPActorBackbone, 784), (CentralizedCritic, 411)):
            original = model_class()
            inputs = jnp.ones((1, input_size))
            params = original.init(jax.random.key(0), inputs)
            widths = mlp_hidden_widths(params["params"])
            self.assertEqual(widths, (256, 256))
            restored = model_class(*widths)
            self.assertTrue(jnp.array_equal(restored.apply(params, inputs), original.apply(params, inputs)))


if __name__ == "__main__":
    unittest.main()
