import unittest

import jax.numpy as jnp
import numpy as np

from project.algorithms.gae import compute_masked_gae
from project.train_parallel_5v5 import CHUNK_STEPS, GAMMA, OPPONENT_PLANS, complete_rows, flatten_samples, match_gae, match_seeds


class ParallelFiveAsideTests(unittest.TestCase):
    def test_six_sets_follow_opponent_order_with_distinct_match_seeds(self):
        self.assertEqual(len(OPPONENT_PLANS), 5)
        self.assertEqual(match_seeds(10, 0), [10, 13, 16, 19, 22])
        self.assertEqual(match_seeds(10, 1), [25, 28, 31, 34, 37])
        scheduled = [value for seed in (10, 20, 30) for group in range(6) for value in match_seeds(seed, group)]
        self.assertEqual(len(scheduled), 90)
        self.assertEqual(len(set(scheduled)), len(scheduled))

    def test_each_match_preserves_its_own_bootstrap_and_boundary(self):
        rewards = jnp.array([[1., 10.], [2., 20.], [999., 30.]])
        values = jnp.array([[.2, .3], [.4, .5], [999., .6]])
        bootstrap = jnp.array([50., 7.])
        terminated = jnp.array([[False, False], [True, False], [False, False]])
        truncated = jnp.array([[False, False], [False, False], [False, True]])
        valid = jnp.array([[True, True], [True, True], [False, True]])
        advantages, returns = match_gae(rewards, values, bootstrap, terminated, truncated, valid)
        for index in range(2):
            expected_adv, expected_returns = compute_masked_gae(
                rewards[:, index], values[:, index], bootstrap[index], terminated[:, index],
                truncated[:, index], valid[:, index], GAMMA,
            )
            np.testing.assert_allclose(advantages[:, index], expected_adv)
            np.testing.assert_allclose(returns[:, index], expected_returns)
        self.assertEqual(float(returns[2, 0]), 0.)
        self.assertAlmostEqual(float(returns[1, 0]), 2.)
        self.assertAlmostEqual(float(returns[2, 1]), 30. + GAMMA * 7., places=5)

    def test_padding_keeps_all_match_slots_and_flattens_after_time(self):
        row = jnp.arange(10).reshape(5, 2) + 1
        padded = complete_rows([row, -row], CHUNK_STEPS)
        self.assertEqual(padded.shape, (128, 5, 2))
        flat = flatten_samples(padded)
        self.assertEqual(flat.shape, (640, 2))
        np.testing.assert_array_equal(flat[:5], row)
        np.testing.assert_array_equal(flat[5:10], -row)
        self.assertFalse(np.asarray(flat[10:]).any())


if __name__ == "__main__":
    unittest.main()
