"""Search-space, reduction and refinement guards for the expensive study."""
import unittest

from eval.heuristic_study import coarse_grid, refined_specs, final_specs


class StudyPlanTest(unittest.TestCase):
    def test_grid_exhausts_k_and_includes_defaults(self):
        specs = coarse_grid()
        for policy, key in (("nearest", "k"), ("farthest", "k"), ("highest_degree", "beta")):
            self.assertEqual({s["parameters"][key] for s in specs if s["policy"] == policy}, set(range(1,20)))
        lookup = {s["arm_id"]: s for s in specs}
        for policy in ("nearest", "farthest", "highest_degree"):
            self.assertEqual(lookup[policy + "_19"]["alias_of"], "fc")
        self.assertEqual(lookup["highest_degree_12"]["alias_of"], "nearest_12")
        self.assertEqual(lookup["random_1p0"]["alias_of"], "fc")
        self.assertEqual(lookup["mfnn_2"]["alias_of"], "nearest_1")
        self.assertEqual(len(lookup), len(specs))

    def test_refinement_numeric_identity_and_boundaries(self):
        specs = coarse_grid()
        selection = {"families": {
            "random": {"representatives": dict(tc_seconds="random_0p5", E1="random_1p0", E2="random_0p0")},
            "distance": {"representatives": dict(tc_seconds="distance_60p0", E1="distance_60p0", E2="distance_60p0")},
            "mfnn": {"representatives": dict(tc_seconds="mfnn_257", E1="mfnn_257", E2="mfnn_257")}}}
        more = refined_specs(selection, specs)
        self.assertIn(513, [s["parameters"]["k"] for s in more if s["policy"] == "mfnn"])
        for s in more:
            self.assertFalse(any(x["policy"] == s["policy"] and x["parameters"] == s["parameters"] for x in specs))
            if s["policy"] == "random":
                self.assertLessEqual(s["parameters"]["selection_probability"], 1)
                self.assertGreaterEqual(s["parameters"]["selection_probability"], 0)

    def test_final_contains_untuned_baselines_and_deduplicates_winners(self):
        specs = coarse_grid()
        selection = {"families": {"nearest": {"representatives": {
            "tc_seconds":"nearest_18", "E1":"nearest_18", "E2":"nearest_18"}}}}
        chosen = final_specs(selection, specs)
        ids = [s["arm_id"] for s in chosen]
        self.assertIn("nearest_12", ids)
        self.assertIn("nearest_18", ids)
        self.assertIn("random_0p5", ids)
        self.assertIn("distance_60p0", ids)
        self.assertIn("mfnn_13", ids)
        self.assertEqual(len(ids),len(set(ids)))


if __name__ == "__main__":
    unittest.main()
