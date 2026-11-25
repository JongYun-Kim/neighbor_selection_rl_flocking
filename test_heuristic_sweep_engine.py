"""Parity and contract tests for the lean, batched heuristic sweep engine."""
import unittest

import numpy as np

from envs.env import NeighborSelectionFlockingEnv, config_to_env_input
from eval.common import rollout
from eval.heuristic_policies import create_policy
from eval.heuristic_sweep_engine import SUPPORTED_POLICIES, _components, initial_state, run_batch
from eval.heuristics import manuscript_config


class SweepEngineTest(unittest.TestCase):
    def test_seeded_reset_matches_environment(self):
        for seed in (0, 7, 1500):
            for n, bound in ((10, 125.), (20, 250.), (40, 500.)):
                cfg = manuscript_config(dict(n_agents=n, initial_position_bound=bound, max_steps=3))
                env = NeighborSelectionFlockingEnv(config_to_env_input(cfg, seed_id=seed))
                env.seed(seed)
                env.reset()
                np.testing.assert_array_equal(initial_state(seed, n, bound), env.state["agent_states"])

    def test_all_basic_policies_exact_short_trajectory_parity(self):
        setting = dict(n_agents=20, initial_position_bound=250., max_steps=120)
        for name in SUPPORTED_POLICIES:
            with self.subTest(name=name):
                result = run_batch([dict(policy=name)], [0, 7], environment=setting, record_states=True)
                for row in result:
                    policy_seed = row["policy_rng_seed"]
                    def factory(env):
                        return create_policy(name, env, {}, policy_seed)[0]
                    rec, _, _, _ = rollout(None, manuscript_config(setting), row["seed"],
                                            policy_factory=factory, proximity_inclusive=True)
                    for field in ("agent_states", "control_inputs", "binary_actions", "phi", "s_ent", "n_comp_r0", "reward", "deg_mean", "min_pair"):
                        np.testing.assert_array_equal(row["_series"][field], rec[field], err_msg="{} {}".format(name, field))

    def test_batch_partition_does_not_change_results(self):
        setting = dict(n_agents=10, initial_position_bound=125., max_steps=100)
        specs = [dict(arm_id="p0", policy="random", parameters={"selection_probability": 0.}),
                 dict(arm_id="p7", policy="random", parameters={"selection_probability": .7})]
        a = run_batch(specs, [2, 3, 4], environment=setting, batch_size=1, record_states=True)
        b = run_batch(specs, [2, 3, 4], environment=setting, batch_size=3, record_states=True)
        self.assertEqual([(r["arm_id"], r["seed"]) for r in a], [(r["arm_id"], r["seed"]) for r in b])
        for left, right in zip(a, b):
            for field in left["_series"]:
                np.testing.assert_array_equal(left["_series"][field], right["_series"][field])

    def test_graph_components_include_boundary_and_disconnected_sets(self):
        adjacency = np.array([[[1, 1, 0], [1, 1, 0], [0, 0, 1]], np.ones((3, 3), bool)], dtype=bool)
        np.testing.assert_array_equal(_components(adjacency), [2, 1])

    def test_highest_degree_equals_nearest_with_matching_count(self):
        setting = dict(max_steps=30)
        rows = run_batch([dict(policy="nearest", parameters={"k": 3}),
                          dict(policy="highest_degree", parameters={"beta": 3})], [11], environment=setting, record_states=True)
        np.testing.assert_array_equal(rows[0]["_series"]["agent_states"], rows[1]["_series"]["agent_states"])

    def test_invalid_inputs_rejected(self):
        cases = [([], [0], {}), ([dict(policy="mti")], [0], {}),
                 ([dict(policy="fc")], [0, 0], {}),
                 ([dict(policy="nearest", parameters={"k": 0})], [0], {}),
                 ([dict(policy="fc")], [0], {"environment": {"comm_range": 30}}),
                 ([dict(policy="fc")], [0], {"batch_size": 0})]
        for specs, seeds, kwargs in cases:
            with self.assertRaises(ValueError):
                run_batch(specs, seeds, **kwargs)


if __name__ == "__main__":
    unittest.main()
