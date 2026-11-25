"""Selection leakage, pairing and failure-aware inferential checks."""
import json
import unittest

import numpy as np
import pandas as pd

from eval.heuristic_study_analysis import (
    holm_adjust, paired_vs_fc, report_text, select, statistical_fallacy_scan,
    summarize,
)


def episode(arm, policy, params, seed, *, split="validation", success=True,
            tc=10., e1=20., e2=5., role="candidate"):
    return {"arm_id": arm, "policy": policy,
            "parameters_json": json.dumps(params), "split": split, "seed": seed,
            "policy_rng_seed": 42, "success": int(success),
            "t_onset_step": int(round(tc * 10)) if success else -1,
            "t_detect_step": int(round(tc * 10)) + 99 if success else -1,
            "tc_seconds": tc if success else np.nan,
            "E1": e1 if success else np.nan, "E2": e2 if success else np.nan,
            "initial_state_sha256": "paired-seed-{}".format(seed), "arm_role": role}


class HeuristicStudyAnalysisTest(unittest.TestCase):
    def validation(self):
        rows = []
        for seed in range(1000, 1004):
            rows.extend([
                episode("fc", "fc", {}, seed),
                episode("nearest_2", "nearest", {"k": 2}, seed, tc=5, e1=6, e2=7),
                episode("nearest_10", "nearest", {"k": 10}, seed, tc=6, e1=5, e2=8),
                episode("nearest_19", "nearest", {"k": 19}, seed, tc=7, e1=7, e2=5),
                episode("nearest_1", "nearest", {"k": 1}, seed, tc=1, e1=1, e2=1,
                        success=seed != 1003),
                episode("nearest_12", "nearest", {"k": 12}, seed, tc=8, e1=8, e2=8,
                        role="untuned"),
                episode("voronoi", "voronoi", {}, seed),
            ])
        return pd.DataFrame(rows)

    def final(self):
        rows = []
        for seed in range(1500, 1510):
            rows.extend([
                episode("fc", "fc", {}, seed, split="final", role="untuned"),
                episode("nearest_2", "nearest", {"k": 2}, seed, split="final",
                        success=seed < 1507, tc=9, e1=18, e2=4),
                episode("random_half", "random", {"selection_probability": .5}, seed,
                        split="final", tc=10, e1=20, e2=5, role="untuned"),
            ])
        return pd.DataFrame(rows)

    def test_reliability_first_then_three_distinct_objectives(self):
        selection = select(self.validation())
        family = selection["families"]["nearest"]
        self.assertEqual(family["max_success"], 4)
        self.assertEqual(family["representatives"], {
            "tc_seconds": "nearest_2", "E1": "nearest_10", "E2": "nearest_19"})
        self.assertNotIn("nearest_1", family["eligible_arm_ids"])
        # The fast but less reliable arm is descriptive Pareto, not a winner.
        self.assertIn("nearest_1", family["pareto_arm_ids"])
        self.assertNotIn("nearest_12", family["pareto_arm_ids"])
        self.assertEqual(len(family["candidates"]), 5)
        self.assertEqual(selection["families"]["fc"]["representatives"], {})
        self.assertEqual(selection["families"]["voronoi"]["representatives"], {})
        self.assertIn("untuned", [candidate["arm_role"] for candidate in family["candidates"]])
        json.dumps(selection, allow_nan=False)

    def test_ties_use_numeric_parameter_order_not_string_arm_order(self):
        rows = pd.DataFrame([
            episode(arm, "nearest", {"k": k}, seed)
            for seed in range(1000, 1003)
            for arm, k in (("a_ten", 10), ("z_two", 2))
        ])
        selected = select(rows)
        self.assertEqual(set(selected["families"]["nearest"]["representatives"].values()), {"z_two"})
        permuted = select(rows.sample(frac=1, random_state=42))
        self.assertEqual(selected, permuted)

    def test_validation_selection_rejects_heldout_or_overlapping_seeds(self):
        with self.assertRaisesRegex(ValueError, "expected split"):
            select(self.final())
        rows = self.validation()
        rows.loc[rows.seed == 1000, "seed"] = 1500
        with self.assertRaisesRegex(ValueError, "validation seeds"):
            select(rows)
        rows = self.validation()
        rows.loc[0, "split"] = "final"
        with self.assertRaisesRegex(ValueError, "across validation and final"):
            summarize(rows)

    def test_no_success_family_has_undefined_representatives_not_zero_costs(self):
        rows = pd.DataFrame([episode("r0", "distance", {"radius_m": 1}, seed,
                                     success=False) for seed in range(1000, 1003)])
        summary = summarize(rows)
        self.assertEqual(summary.n_success.iloc[0], 0)
        self.assertTrue(summary.E1_median.isna().all())
        self.assertEqual(select(rows)["families"]["distance"]["representatives"],
                         {"tc_seconds": None, "E1": None, "E2": None})
        rows.loc[0, "E1"] = 0.
        with self.assertRaisesRegex(ValueError, "failed E1"):
            summarize(rows)

    def test_summary_counts_failure_and_cost_only_successes(self):
        summary = summarize(self.final()).set_index("arm_id")
        nearest = summary.loc["nearest_2"]
        self.assertEqual(nearest.n_runs, 10)
        self.assertEqual(nearest.n_success, 7)
        self.assertAlmostEqual(nearest.success_rate, .7)
        self.assertAlmostEqual(nearest.E1_median, 18.)
        self.assertLess(nearest.success_wilson95_low, .7)
        self.assertGreater(nearest.success_wilson95_high, .7)
        self.assertGreater(summary.loc["fc"].success_wilson95_low, 0.)
        self.assertLess(summary.loc["fc"].success_wilson95_low, 1.)

    def test_pairing_never_intersects_or_silently_drops_missing_rows(self):
        rows = self.final()
        with self.assertRaisesRegex(ValueError, "same complete set"):
            paired_vs_fc(rows.iloc[1:], n_bootstrap=10)
        rows.loc[rows.arm_id == "nearest_2", "initial_state_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "initial-state hashes"):
            paired_vs_fc(rows, n_bootstrap=10)
        rows = self.final()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired_vs_fc(pd.concat([rows, rows.iloc[:1]]), n_bootstrap=10)

    def test_holm_step_down_undefined_tests_and_monotonicity(self):
        result = holm_adjust([.01, .04, .03, np.nan, 1.])
        np.testing.assert_allclose(result[[0, 1, 2, 4]], [.04, .09, .09, 1.])
        self.assertTrue(np.isnan(result[3]))
        with self.assertRaises(ValueError):
            holm_adjust([1.1])

    def test_heldout_effects_and_separate_mcnemar_holm_family(self):
        result = paired_vs_fc(self.final(), n_bootstrap=1000, rng_seed=17)
        nearest = result[result.arm_id == "nearest_2"]
        self.assertEqual(len(nearest), 3)
        np.testing.assert_array_equal(nearest.n_paired_all, [10, 10, 10])
        np.testing.assert_array_equal(nearest.n_paired_success, [7, 7, 7])
        np.testing.assert_allclose(nearest.failure_rate_difference, [.3, .3, .3])
        np.testing.assert_allclose(nearest.mcnemar_exact_p, [.25, .25, .25])
        # Count two arm tests, not six repeated metric-row copies of McNemar.
        np.testing.assert_allclose(nearest.mcnemar_holm_p, [.5, .5, .5])
        np.testing.assert_array_equal(nearest.mcnemar_holm_family_size, [2, 2, 2])
        np.testing.assert_array_equal(result.wilcoxon_holm_family_size, [6] * 6)
        effects = nearest.set_index("metric")
        self.assertAlmostEqual(effects.loc["tc_seconds", "median_difference"], -1.)
        self.assertAlmostEqual(effects.loc["E1", "median_difference"], -2.)
        self.assertAlmostEqual(effects.loc["E2", "median_difference"], -1.)
        np.testing.assert_allclose(effects.median_difference_bootstrap95_low,
                                   effects.median_difference)
        np.testing.assert_allclose(effects.median_difference_bootstrap95_high,
                                   effects.median_difference)
        self.assertTrue((result.wilcoxon_holm_p >= result.wilcoxon_two_sided_p).all())
        other = result[result.arm_id == "random_half"]
        np.testing.assert_allclose(other.wilcoxon_two_sided_p, [1., 1., 1.])
        np.testing.assert_allclose(other.mcnemar_exact_p, [1., 1., 1.])
        # Deterministic independent per-arm RNG: order of input rows is irrelevant.
        again = paired_vs_fc(self.final().sample(frac=1, random_state=1),
                             n_bootstrap=1000, rng_seed=17)
        pd.testing.assert_frame_equal(result, again)

    def test_zero_cosuccess_retains_undefined_efficiency_but_counts_failures(self):
        rows = pd.DataFrame([
            episode(name, policy, params, seed, split="final", success=name == "fc")
            for seed in range(1500, 1503)
            for name, policy, params in (("fc", "fc", {}), ("r0", "distance", {"radius_m": 1}))
        ])
        result = paired_vs_fc(rows, n_bootstrap=25)
        self.assertTrue(result.median_difference.isna().all())
        self.assertTrue(result.median_difference_bootstrap95_low.isna().all())
        self.assertTrue(result.wilcoxon_two_sided_p.isna().all())
        np.testing.assert_allclose(result.failure_rate_difference, [1., 1., 1.])
        np.testing.assert_allclose(result.failure_rate_difference_bootstrap95_low, [1., 1., 1.])

    def test_multiple_fc_or_arm_parameter_drift_rejected(self):
        rows = self.final()
        rows.loc[rows.arm_id == "random_half", "policy"] = "fc"
        with self.assertRaisesRegex(ValueError, "exactly one FC"):
            paired_vs_fc(rows, n_bootstrap=10)
        rows = self.validation()
        rows.loc[0, "parameters_json"] = '{"unexpected":1}'
        with self.assertRaisesRegex(ValueError, "arm identity changes"):
            summarize(rows)

    def test_optional_provenance_rejects_old_criterion_or_non_nominal_runs(self):
        rows = self.final().assign(criterion_id="c2_eval_w100_start",
                                   proximity_rule="distance <= r0", steps_done=6000,
                                   n_agents=20, dt=.1, run_kind="full_horizon")
        self.assertEqual(len(summarize(rows)), 3)
        for field, wrong in (("criterion_id", "main_c2_v1"),
                             ("proximity_rule", "distance < r0"),
                             ("steps_done", 50), ("n_agents", 40),
                             ("dt", .2), ("run_kind", "smoke_horizon")):
            with self.subTest(field=field):
                altered = rows.copy()
                altered.loc[0, field] = wrong
                with self.assertRaisesRegex(ValueError, field):
                    summarize(altered)
                with self.assertRaisesRegex(ValueError, field):
                    paired_vs_fc(altered, n_bootstrap=10)

    def test_eleven_fallacy_categories_and_report_do_not_certify_chronology(self):
        scan = statistical_fallacy_scan()
        self.assertEqual(len(scan), 11)
        self.assertEqual(len({item["id"] for item in scan}), 11)
        fork = next(item for item in scan if item["id"] == "forking_paths")
        self.assertEqual(fork["status"], "UNVERIFIED_CHRONOLOGY")
        self.assertEqual(next(item for item in statistical_fallacy_scan(True)
                              if item["id"] == "forking_paths")["status"], "DOCUMENTED")
        text = report_text(summarize(self.validation()), select(self.validation()),
                           summarize(self.final()), paired_vs_fc(self.final(), n_bootstrap=10))
        self.assertIn("11/11", text)
        self.assertIn("UNVERIFIED_CHRONOLOGY", text)
        self.assertIn("untuned", text)


if __name__ == "__main__":
    unittest.main()
