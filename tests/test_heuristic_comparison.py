"""Manuscript metric, pairing, and rollout lifecycle regression tests."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from envs.env import NeighborSelectionFlockingEnv
from eval.common import rollout
from eval.heuristics import episode_row, manuscript_config, parse_seeds, summarize


class BoundaryEnv(NeighborSelectionFlockingEnv):
    def reset(self):
        super().reset()
        self.state["agent_states"][:] = [[0., 0., 15., 0., 0.],
                                          [60., 0., 15., 0., 0.]]
        self.rel_state = self.get_relative_state(self.state)
        return self.get_obs(self.state, self.rel_state, np.zeros(2))


class HeuristicComparisonTest(unittest.TestCase):
    def fixture(self, success=True, name="fc", seed=0):
        horizon = 400
        phi = np.full(horizon + 1, .9)
        if success:
            phi[40:] = 1.
        rec = {"phi": phi, "s_ent": np.full(horizon + 1, 20.),
               "n_comp_r0": np.ones(horizon + 1),
               "control_inputs": np.full((horizon, 2), .2),
               "reward": np.r_[np.nan, np.full(horizon, -.4)],
               "min_pair": np.full(horizon + 1, 25.),
               "deg_mean": np.r_[np.nan, np.ones(horizon)]}
        meta = {"effective_policy": {"implementation_id": "local_" + name,
                                     "status": "local_acs_baseline"},
                "max_steps": horizon, "n_agents": 2, "dt": .1, "speed": 15.,
                "seed": seed, "policy_rng_seed": 42, "initial_state_sha256": f"seed-{seed}",
                "steps_done": horizon, "run_kind": "smoke_horizon"}
        return rec, meta

    def test_current_onset_costs_are_separate_from_reward_cost(self):
        row = episode_row("fc", *self.fixture())
        self.assertEqual(row["t_detect_step"], 99)
        self.assertEqual(row["t_onset_step"], 40)
        self.assertAlmostEqual(row["tc_seconds"], 4.)
        self.assertAlmostEqual(row["E1"], 12.)
        self.assertAlmostEqual(row["E2"], .16)
        self.assertAlmostEqual(row["J_with_time_penalty"], 16.)
        self.assertEqual(row["proximity_rule"], "distance <= r0")

    def test_nonconvergence_cost_is_undefined_but_horizon_cost_is_available(self):
        row = episode_row("fc", *self.fixture(success=False))
        self.assertEqual(row["success"], 0)
        self.assertTrue(np.isnan(row["tc_seconds"]))
        self.assertTrue(np.isnan(row["E1"]))
        self.assertTrue(np.isnan(row["E2"]))
        self.assertAlmostEqual(row["E1_to_onset_or_horizon"], 120.)
        self.assertAlmostEqual(row["E2_to_onset_or_horizon"], 1.6)

    def test_broken_metric_series_is_not_scored_as_nonconvergence(self):
        rec, meta = self.fixture()
        rec["phi"][15] = np.nan
        with self.assertRaisesRegex(ValueError, "phi"):
            episode_row("fc", rec, meta)

    def test_pairing_hash_and_success_only_aggregation(self):
        rows = []
        for seed, success in ((0, True), (1, False)):
            for name in ("fc", "nearest"):
                rows.append(episode_row(name, *self.fixture(success, name, seed)))
        frame = pd.DataFrame(rows)
        summary, pairs = summarize(frame)
        np.testing.assert_array_equal(summary.n_success, [1, 1])
        np.testing.assert_allclose(summary.E1_median, [12., 12.])
        np.testing.assert_array_equal(pairs.n_paired_success, [1, 1, 1])
        self.assertTrue(pairs.wilcoxon_two_sided_p.isna().all())
        frame.loc[frame.policy == "nearest", "initial_state_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "initial states differ"):
            summarize(frame)

    def test_pairing_refuses_missing_or_duplicate_seeds(self):
        rows = [episode_row(name, *self.fixture(name=name)) for name in ("fc", "nearest")]
        frame = pd.DataFrame(rows)
        frame.loc[frame.policy == "nearest", "seed"] = 1
        with self.assertRaisesRegex(ValueError, "unpaired seeds"):
            summarize(frame)
        with self.assertRaisesRegex(ValueError, "duplicate FC"):
            summarize(pd.DataFrame([rows[0], rows[0], rows[1]]))

    def test_seed_ranges_are_inclusive_and_duplicates_rejected(self):
        self.assertEqual(parse_seeds("0-2,7"), [0, 1, 2, 7])
        for value in ("1-0", "-1", "0,0", "0-2,2", "0,", "4294967296"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_seeds(value)

    def test_nominal_settings_are_pinned(self):
        cfg = manuscript_config({"n_agents": 20, "max_steps": 6000,
                                 "initial_position_bound": 250.})
        self.assertTrue(cfg.env.use_fixed_episode_length)
        self.assertFalse(cfg.env.is_training)
        self.assertFalse(cfg.env.apply_to_heading_only)
        self.assertEqual(cfg.env.max_time_steps, 6000)
        self.assertEqual(cfg.env.obs_position_scale, "legacy")
        self.assertTrue(cfg.env.use_rotated_ego_obs)
        self.assertIsNone(cfg.env.comm_range)
        self.assertAlmostEqual(cfg.control.max_turn_rate, 8/15)

    def test_rollout_factory_lifecycle_and_inclusive_radius(self):
        cfg = manuscript_config({"n_agents": 2, "max_steps": 2,
                                 "initial_position_bound": 250.})
        instances = []

        class Policy:
            def __init__(self):
                self.resets = 0
                self.env = None

            def reset(self):
                self.resets += 1

            def set_env(self, env):
                self.env = env

            def __call__(self, obs):
                self.assert_bound = self.env is not None and self.resets == 1
                return obs["neighbor_masks"].astype(np.int8)

        def factory(env):
            policy = Policy()
            instances.append(policy)
            return policy

        with patch("eval.common.NeighborSelectionFlockingEnv", BoundaryEnv):
            inclusive = rollout(None, cfg, 0, policy_factory=factory,
                                proximity_inclusive=True)
            strict = rollout(None, cfg, 0, policy_factory=factory,
                             proximity_inclusive=False)
        self.assertEqual(inclusive[0]["n_comp_r0"][0], 1)
        self.assertEqual(strict[0]["n_comp_r0"][0], 2)
        self.assertTrue(all(p.assert_bound for p in instances))
        self.assertEqual(inclusive[3]["steps_done"], 2)
        np.testing.assert_array_equal(inclusive[0]["agent_states"][0],
                                      strict[0]["agent_states"][0])


if __name__ == "__main__":
    unittest.main()
