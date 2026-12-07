"""Physical-unit and history regressions for the audited heuristic adapters."""
import json
import unittest

import numpy as np

from envs.env import Config, NeighborSelectionFlockingEnv, config_to_env_input, load_dict
from eval.heuristic_policies import (
    DEFAULT_PARAMETERS,
    POLICY_NAMES,
    POLICY_NOTES,
    create_policy,
)


class HeuristicPoliciesTest(unittest.TestCase):
    def make_env(self, n=4, L=250., scale="legacy", max_agents=None):
        data = load_dict("envs/default_env_config.yaml")
        data["control"]["initial_position_bound"] = L
        data["env"].update(
            num_agents_pool=[n] if max_agents is None else [n, max_agents],
            max_time_steps=100,
            task_type="acs",
            observation_type="ego_centric",
            use_rotated_ego_obs=True,
            obs_position_scale=scale,
            periodic_boundary=False,
            action_type="binary_vector",
            continuous_action=False,
            use_fixed_episode_length=True,
        )
        return NeighborSelectionFlockingEnv(config_to_env_input(Config(**data), seed_id=42))

    def reset_state(self, env, positions, headings=None, comm_range=None):
        p = np.asarray(positions, dtype=float)
        h = np.zeros(len(p)) if headings is None else np.asarray(headings, dtype=float)
        velocity = env.config.control.speed * np.column_stack((np.cos(h), np.sin(h)))
        return env.custom_reset(p, velocity, h[:, None],
                                num_agents_max=env.num_agents_max,
                                comm_range=comm_range)

    def replay_frame(self, env, positions, headings, step):
        """Replay a prescribed state without pretending it is an env transition."""
        p = np.asarray(positions, dtype=float)
        h = np.asarray(headings, dtype=float)
        n = len(p)
        env.state["agent_states"][:n, :2] = p
        env.state["agent_states"][:n, 2:4] = env.config.control.speed * np.column_stack((np.cos(h), np.sin(h)))
        env.state["agent_states"][:n, 4] = h
        env.rel_state = env.get_relative_state(env.state)
        env.time_step = step
        return env.get_obs(env.state, env.rel_state, np.zeros(env.num_agents_max))

    def assert_valid_action(self, action, obs):
        n = len(obs["padding_mask"])
        self.assertEqual(action.shape, (n, n))
        self.assertTrue(np.issubdtype(action.dtype, np.integer))
        self.assertTrue(np.all((action == 0) | (action == 1)))
        np.testing.assert_array_equal(np.diag(action), np.ones(n))
        valid = obs["neighbor_masks"] & obs["padding_mask"][:, None] & obs["padding_mask"][None, :]
        # The environment uses diagonal placeholders even for padded slots.
        np.fill_diagonal(valid, True)
        self.assertFalse(np.any(action.astype(bool) & ~valid))

    def test_registry_covers_twelve_existing_rules(self):
        expected = {"random", "distance", "nearest", "farthest", "voronoi", "mti",
                    "highest_degree", "mfnn", "visual_attention", "active_search",
                    "gazing_preference", "motion_salience"}
        self.assertTrue(expected.issubset(set(POLICY_NAMES)))
        self.assertTrue(expected.issubset(set(DEFAULT_PARAMETERS)))
        self.assertTrue(expected.issubset(set(POLICY_NOTES)))

    def test_distance_radius_is_meters_across_deployment_and_obs_scales(self):
        # A 60 m cutoff must never become 125 m merely by increasing L.
        for L in (250., 500.):
            for scale in ("legacy", "r0_log"):
                with self.subTest(L=L, scale=scale):
                    env = self.make_env(L=L, scale=scale)
                    obs = self.reset_state(env, [[0, 0], [59, 0], [61, 0], [0, 100]])
                    policy, _ = create_policy("distance", env, {"radius_m": 60.}, seed=3)
                    action = policy(obs)
                    self.assert_valid_action(action, obs)
                    self.assertEqual(set(np.flatnonzero(action[0])), {0, 1})

    def test_nearest_and_farthest_k_excludes_self(self):
        env = self.make_env(n=5)
        obs = self.reset_state(env, [[0, 0], [10, 0], [0, 20], [30, 0], [0, 40]])
        for name, expected in (("nearest", {0, 1, 2}), ("farthest", {0, 3, 4})):
            with self.subTest(name=name):
                policy, _ = create_policy(name, env, {"k": 2}, seed=3)
                action = policy(obs)
                self.assert_valid_action(action, obs)
                self.assertEqual(set(np.flatnonzero(action[0])), expected)
                np.testing.assert_array_equal(action.sum(axis=1), np.full(5, 3))

    def test_all_rules_respect_sparse_masks_and_padding(self):
        env = self.make_env(n=4, max_agents=6)
        obs = self.reset_state(env, [[0, 0], [10, 0], [30, 0], [15, 20]], comm_range=18.)
        for name in POLICY_NAMES:
            with self.subTest(name=name):
                policy, metadata = create_policy(name, env, {}, seed=17)
                self.assertIsInstance(metadata, dict)
                self.assert_valid_action(policy(obs), obs)
                json.dumps(metadata, allow_nan=False)

    def test_highest_degree_is_nearest_on_complete_graph(self):
        env = self.make_env(n=7)
        rng = np.random.RandomState(4)
        obs = self.reset_state(env, rng.uniform(-120., 120., (7, 2)), rng.uniform(-np.pi, np.pi, 7))
        highest, _ = create_policy("highest_degree", env, {"beta": 3}, seed=3)
        nearest, _ = create_policy("nearest", env, {"k": 3}, seed=3)
        np.testing.assert_array_equal(highest(obs), nearest(obs))

    def test_voronoi_collinear_fallback_keeps_masks_and_diagonal(self):
        env = self.make_env(n=4, max_agents=6)
        obs = self.reset_state(env, [[0, 0], [10, 0], [20, 0], [30, 0]], comm_range=15.)
        policy, _ = create_policy("voronoi", env, {}, seed=3)
        action = policy(obs)
        self.assert_valid_action(action, obs)
        expected = obs["neighbor_masks"].copy()
        expected &= obs["padding_mask"][:, None] & obs["padding_mask"][None, :]
        np.fill_diagonal(expected, True)
        np.testing.assert_array_equal(action, expected.astype(np.int8))

    def test_voronoi_physical_graph_independent_of_obs_scaling(self):
        p = np.random.RandomState(2026).uniform(-120., 120., (8, 2))
        actions = []
        for scale in ("legacy", "r0_log"):
            env = self.make_env(n=8, scale=scale)
            obs = self.reset_state(env, p)
            policy, _ = create_policy("voronoi", env, {}, seed=3)
            actions.append(policy(obs))
        np.testing.assert_array_equal(*actions)

    def test_seed_restarts_random_stream_without_shared_policy_state(self):
        env = self.make_env(n=8)
        obs = self.reset_state(env, np.random.RandomState(1).normal(size=(8, 2))*50.)
        first, _ = create_policy("random", env, {"selection_probability": .5}, seed=81)
        first_sequence = [first(obs) for _ in range(4)]
        second, _ = create_policy("random", env, {"selection_probability": .5}, seed=81)
        for expected in first_sequence:
            np.testing.assert_array_equal(second(obs), expected)

    def test_mti_factory_drops_prior_episode_modes(self):
        env = self.make_env(n=3)
        obs = self.reset_state(env, [[0, 0], [5, 0], [10, 2]])
        parameters = {"k": 1, "radius_m": 12.5, "threshold_a": .1, "threshold_b": .5}
        first, _ = create_policy("mti", env, parameters, seed=0)
        first(obs)  # All headings align, so TOP transitions to MET.
        obs = self.reset_state(env, [[0, 0], [100, 0], [200, 2]])
        second, _ = create_policy("mti", env, parameters, seed=0)
        action = second(obs)
        # Fresh TOP mode selects one neighbor, although none is within R.
        np.testing.assert_array_equal(action.sum(axis=1), [2, 2, 2])

    def test_mti_metric_mode_keeps_physical_radius_across_scales(self):
        for L in (250., 500.):
            for scale in ("legacy", "r0_log"):
                with self.subTest(L=L, scale=scale):
                    env = self.make_env(L=L, scale=scale)
                    obs = self.reset_state(env, [[0, 0], [59, 0], [61, 0], [0, 100]])
                    policy, _ = create_policy(
                        "mti", env, {"k": 2, "radius_m": 60.,
                                     "threshold_a": .1, "threshold_b": .5}, seed=3)
                    policy(obs)  # Aligned headings change the next mode to MET.
                    self.assertEqual(set(np.flatnonzero(policy(obs)[0])), {0, 1})

    def test_visual_attention_uses_nonconstant_physical_velocity_chi(self):
        env = self.make_env(n=4)
        obs = self.reset_state(env, [[0, 0], [10, 0], [0, 10], [-10, 0]],
                               [0., np.pi/2, np.pi/2, 0.])
        policy, _ = create_policy("visual_attention", env, {}, seed=12)
        action = policy(obs)
        self.assert_valid_action(action, obs)
        # For neighbors perpendicular to, along, and against their radial
        # position directions, normalized chi=(1+vhat_j.rhat_ij)/2 is .5,1,0.
        np.testing.assert_allclose(policy.last_chis[0, 1:], [.5, 1., 0.], atol=1e-12)
        self.assertGreater(np.ptp(policy.last_chis[0, 1:]), .9)

    def test_mst_uses_tau_seconds_of_history_at_dt_point_one(self):
        env = self.make_env(n=3)
        obs = self.reset_state(env, [[0, 0], [10, 0], [0, 25]], [0., 1., 2.])
        policy, _ = create_policy(
            "motion_salience", env,
            {"motion_salience_threshold": 10., "time_interval": 1.,
             "scaling_factor": 100., "k_neighbors": 2,
             "velocity_diff_threshold": .01}, seed=2)
        self.assertAlmostEqual(env.config.env.dt, .1)
        self.assertEqual(policy.history_steps, 10)
        for frame in range(11):
            angle = .02 * frame
            # Prescribed states isolate the salience time lag from the ACS law.
            positions = [[0, 0], [10*np.cos(angle), 10*np.sin(angle)], [0, 25]]
            obs = self.replay_frame(env, positions, [0., 1., 2.], frame)
            action = policy(obs)
            self.assert_valid_action(action, obs)
            if frame < 10:
                self.assertEqual(int(action[0].sum()), 3)
        # 0.2 rad over 1 s * 100 = 20; a one-frame implementation yields 2.
        self.assertAlmostEqual(policy.last_salience[0, 1], 20., places=8)
        self.assertEqual(set(np.flatnonzero(action[0])), {0, 1})

    def test_mst_does_not_invent_los_motion_from_ego_heading_rotation(self):
        env = self.make_env(n=3)
        positions = [[0, 0], [10, 0], [0, 25]]
        self.reset_state(env, positions, [0., 1., 2.])
        policy, _ = create_policy("motion_salience", env,
                                  {"time_interval": 1., "motion_salience_threshold": 1.,
                                   "k_neighbors": 2}, seed=2)
        for frame in range(11):
            # Physical LOS is fixed; only the ego heading rotates.
            obs = self.replay_frame(env, positions, [.04*frame, 1., 2.], frame)
            action = policy(obs)
        self.assertAlmostEqual(policy.last_salience[0, 1], 0., places=8)
        self.assertAlmostEqual(policy.last_salience[0, 2], 0., places=8)
        self.assertEqual(int(action[0].sum()), 3)

    def test_mst_rejects_unrepresentable_time_lag(self):
        env = self.make_env(n=3)
        self.reset_state(env, [[0, 0], [10, 0], [0, 25]])
        for tau in (.05, .15):
            with self.subTest(tau=tau):
                with self.assertRaises(ValueError):
                    create_policy("motion_salience", env, {"time_interval": tau}, seed=2)


if __name__ == "__main__":
    unittest.main()
