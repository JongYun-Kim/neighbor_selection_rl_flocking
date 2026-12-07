"""Regression tests for the main criterion-of-record C2 protocol and C2-for-eval."""
from dataclasses import FrozenInstanceError
import unittest

import numpy as np

from eval.protocol import (C2_EVAL_ID, C2_EVAL_W100, DEFAULT_EVAL_CRITERION,
                           MAIN_C2_V1, MAIN_C2_V1_ID, criterion_metadata,
                           first_fire_c2, judge_episode, judge_episode_c2,
                           judge_episode_c2_eval)


class MainC2ProtocolTest(unittest.TestCase):
    @staticmethod
    def passing_series(length=300):
        phi = np.full(length, 0.99, dtype=np.float64)
        spatial = np.full(length, 40.0, dtype=np.float64)
        components = np.ones(length, dtype=np.int64)
        return phi, spatial, components

    def test_main_spec_is_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            MAIN_C2_V1.phi_goal = 0.97

    def test_eval_c2_keeps_historical_public_aliases(self):
        from eval import eval_c2

        self.assertIs(eval_c2.t_fire_c2, first_fire_c2)
        self.assertEqual(eval_c2.PHI_GOAL, MAIN_C2_V1.phi_goal)
        self.assertEqual(eval_c2.W_A, MAIN_C2_V1.alignment_window)
        self.assertEqual(eval_c2.W, MAIN_C2_V1.stability_window)
        self.assertEqual(eval_c2.EPS, MAIN_C2_V1.spatial_band_epsilon)
        phi, spatial, components = self.passing_series()
        self.assertEqual(
            eval_c2.t_fire_c2(phi=phi, s=spatial, comp=components), 299)

    def test_strict_phi_and_spatial_band_boundaries(self):
        phi, spatial, components = self.passing_series()
        phi[-1] = MAIN_C2_V1.phi_goal
        self.assertEqual(first_fire_c2(phi, spatial, components), -1)

        phi[:] = 0.99
        # 150 values at 39 and 150 at 41 give mean=40 and p2p/mean=0.05
        # exactly, which must fail the strict '< 0.05' boundary.
        spatial[:150] = 39.0
        spatial[150:] = 41.0
        self.assertEqual(first_fire_c2(phi, spatial, components), -1)

    def test_alignment_uses_last_50_samples(self):
        phi, spatial, components = self.passing_series(length=301)
        phi[250] = MAIN_C2_V1.phi_goal
        # At index 299 the bad value remains inside [250, 299].  At index 300,
        # the 50-sample window is [251, 300], so the criterion first fires.
        self.assertEqual(first_fire_c2(phi, spatial, components), 300)

    def test_stability_uses_last_300_samples(self):
        phi, spatial, components = self.passing_series(length=301)
        components[0] = 2
        self.assertEqual(first_fire_c2(phi, spatial, components), 300)

    def test_t_plus_one_indexing_has_earliest_fire_at_299(self):
        phi, spatial, components = self.passing_series(length=299)
        self.assertEqual(first_fire_c2(phi, spatial, components), -1)

        phi, spatial, components = self.passing_series(length=300)
        self.assertEqual(first_fire_c2(phi, spatial, components), 299)

    def test_episode_j_uses_steps_one_through_fire_inclusive(self):
        phi, spatial, components = self.passing_series(length=301)
        reward = np.full(301, -2.0, dtype=np.float32)
        reward[0] = np.nan
        reward[300] = -1000.0  # after t_fire=299; must not contribute

        judged = judge_episode_c2(phi, spatial, components, reward)
        self.assertEqual(judged["t_fire"], 299)
        self.assertEqual(judged["success"], 1)
        self.assertEqual(judged["J"], 2.0 * 299)

        components[:] = 2
        failed = judge_episode_c2(phi, spatial, components, reward)
        self.assertEqual(failed["t_fire"], -1)
        self.assertEqual(failed["success"], 0)
        self.assertTrue(np.isnan(failed["J"]))


class C2EvalProtocolTest(unittest.TestCase):
    """C2-for-eval: W=100 stability, t_c = max(t_detect - 99, phi run start)."""

    @staticmethod
    def passing_series(length):
        phi = np.full(length, 0.99, dtype=np.float64)
        spatial = np.full(length, 40.0, dtype=np.float64)
        components = np.ones(length, dtype=np.int64)
        reward = np.full(length, -2.0, dtype=np.float32)
        reward[0] = np.nan
        return phi, spatial, components, reward

    def judge_both(self, phi, spatial, components, reward):
        return (judge_episode_c2(phi, spatial, components, reward),
                judge_episode_c2_eval(phi, spatial, components, reward))

    def test_eval_spec_and_registry(self):
        self.assertEqual(DEFAULT_EVAL_CRITERION, C2_EVAL_ID)
        self.assertEqual(C2_EVAL_W100.stability_window, 100)
        self.assertEqual(
            (C2_EVAL_W100.phi_goal, C2_EVAL_W100.alignment_window,
             C2_EVAL_W100.spatial_band_epsilon),
            (MAIN_C2_V1.phi_goal, MAIN_C2_V1.alignment_window,
             MAIN_C2_V1.spatial_band_epsilon))
        self.assertEqual(criterion_metadata(C2_EVAL_ID)["stamp"], "window_start")
        self.assertEqual(criterion_metadata(MAIN_C2_V1_ID)["stamp"], "window_end")
        with self.assertRaises(ValueError):
            criterion_metadata("c2_v2")

    def test_late_alignment_binds_the_onset_to_the_phi_run(self):
        phi, spatial, components, reward = self.passing_series(600)
        phi[:400] = 0.5
        v1, c2eval = self.judge_both(phi, spatial, components, reward)
        self.assertEqual((v1["t_fire"], v1["J"]), (449, 2.0 * 449))
        self.assertEqual(
            (c2eval["t_detect"], c2eval["t_fire"], c2eval["stamp_bound"]),
            (449, 400, "phi"))
        self.assertEqual((c2eval["success"], c2eval["J"]), (1, 2.0 * 400))

    def test_late_merge_binds_the_onset_to_the_window_start(self):
        phi, spatial, components, reward = self.passing_series(1000)
        components[:600] = 2
        v1, c2eval = self.judge_both(phi, spatial, components, reward)
        self.assertEqual(v1["t_fire"], 899)
        self.assertEqual(
            (c2eval["t_detect"], c2eval["t_fire"], c2eval["stamp_bound"]),
            (699, 600, "window"))
        self.assertEqual(c2eval["J"], 2.0 * 600)

    def test_satisfied_from_index_zero_converges_at_zero(self):
        phi, spatial, components, reward = self.passing_series(300)
        c2eval = judge_episode_c2_eval(phi, spatial, components, reward)
        self.assertEqual((c2eval["t_detect"], c2eval["t_fire"]), (99, 0))
        self.assertEqual((c2eval["success"], c2eval["J"]), (1, 0.0))
        self.assertEqual(c2eval["stamp_bound"], "window")
        self.assertEqual(
            first_fire_c2(phi, spatial, components, spec=C2_EVAL_W100), 99)

    def test_onset_tie_between_run_start_and_window_start_is_the_window(self):
        # The phi run starts exactly at the window start: ``run > start`` is
        # strict, so the window is the binding bound; one step later, phi is.
        phi, spatial, components, reward = self.passing_series(1000)
        components[:600] = 2
        phi[:600] = 0.5
        tie = judge_episode_c2_eval(phi, spatial, components, reward)
        self.assertEqual((tie["t_detect"], tie["t_fire"], tie["stamp_bound"]),
                         (699, 600, "window"))
        phi[600] = 0.5
        late = judge_episode_c2_eval(phi, spatial, components, reward)
        self.assertEqual((late["t_detect"], late["t_fire"], late["stamp_bound"]),
                         (699, 601, "phi"))

    def assert_failure_sentinel(self, judged):
        self.assertEqual((judged["t_fire"], judged["t_detect"],
                          judged["stamp_bound"], judged["success"]),
                         (-1, -1, "", 0))
        self.assertTrue(np.isnan(judged["J"]))

    def test_strict_phi_and_spatial_band_boundaries(self):
        # With 100 samples index 99 is the only candidate firing index.
        phi, spatial, components, reward = self.passing_series(100)
        phi[-1] = C2_EVAL_W100.phi_goal
        self.assert_failure_sentinel(
            judge_episode_c2_eval(phi, spatial, components, reward))

        phi[:] = 0.99
        # 50 values at 39 and 50 at 41 give mean=40 and p2p/mean=0.05
        # exactly, which must fail the strict '< 0.05' boundary.
        spatial[:50] = 39.0
        spatial[50:] = 41.0
        self.assert_failure_sentinel(
            judge_episode_c2_eval(phi, spatial, components, reward))

    def test_too_short_series_and_no_merge_are_failures(self):
        self.assert_failure_sentinel(
            judge_episode_c2_eval(*self.passing_series(99)))
        phi, spatial, components, reward = self.passing_series(1000)
        components[:] = 2
        self.assert_failure_sentinel(
            judge_episode_c2_eval(phi, spatial, components, reward))

    def test_dispatch_by_criterion_id(self):
        series = self.passing_series(600)
        series[0][:400] = 0.5
        self.assertEqual(judge_episode(MAIN_C2_V1_ID, *series),
                         judge_episode_c2(*series))
        self.assertEqual(judge_episode(C2_EVAL_ID, *series),
                         judge_episode_c2_eval(*series))
        with self.assertRaises(ValueError):
            judge_episode("c2_v2", *series)


if __name__ == "__main__":
    unittest.main()
