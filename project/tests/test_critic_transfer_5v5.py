import unittest

import jax
import jax.numpy as jnp
import numpy as np

from project.models.critic import CentralizedCritic
from project.run_role_reward_ppo_11v11 import ROLES, five_player_slots, transfer_5v5_critics


class CriticTransferTests(unittest.TestCase):
    def setUp(self):
        self.critic = CentralizedCritic(hidden_dim=8, second_hidden_dim=4)
        self.small = jax.random.normal(jax.random.key(0), (4, 411))
        self.source = {role: self.critic.init(jax.random.key(1 + i), self.small)["params"]
                       for i, role in enumerate(ROLES)}
        self.template = {role: self.critic.init(jax.random.key(3 + i), jnp.zeros((1, 747)))["params"]
                         for i, role in enumerate(ROLES)}

    def test_transfers_both_roles_and_preserves_values_with_padded_inputs(self):
        apply = jax.jit(lambda params, obs: self.critic.apply({"params": params}, obs))
        for formation in ("2-2", "2-1-1"):
            with self.subTest(formation=formation):
                slots = np.asarray(five_player_slots(formation))
                players = np.zeros((4, 22, 28), dtype=np.float32)
                players[:, slots] = np.asarray(self.small[:, :280]).reshape(4, 10, 28)
                full = jnp.concatenate((players.reshape(4, 616), self.small[:, 280:]), axis=-1)
                critics = transfer_5v5_critics({"critic_params": self.source}, self.template, formation)
                for role in ROLES:
                    before, after = self.source[role], critics[role]
                    np.testing.assert_allclose(apply(after, full), apply(before, self.small), atol=1e-6, rtol=1e-6)
                    kernel = np.asarray(after["Dense_0"]["kernel"])
                    unused = np.setdiff1d(np.arange(22), slots)
                    self.assertFalse(kernel[:616].reshape(22, 28, 8)[unused].any())
                    np.testing.assert_array_equal(kernel[616:], before["Dense_0"]["kernel"][280:])
                    for name in ("Dense_1", "Dense_2"):
                        for param in ("bias", "kernel"):
                            np.testing.assert_array_equal(after[name][param], before[name][param])

    def test_rejects_missing_critic_wrong_layout_and_nonfinite_weights(self):
        for payload, message in (
            ({"critic_params": {"field": self.source["field"]}}, "compatible field and goalkeeper"),
            ({"critic_params": self.template}, "incompatible input layout"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                transfer_5v5_critics(payload, self.template, "2-2")
        self.source["gk"]["Dense_1"]["bias"] = jnp.full((4,), jnp.nan)
        with self.assertRaisesRegex(ValueError, "nonfinite weights"):
            transfer_5v5_critics({"critic_params": self.source}, self.template, "2-2")


if __name__ == "__main__":
    unittest.main()
