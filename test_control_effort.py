"""Unit tests for full-artifact main-C2 control-effort analysis."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eval.analysis.control_effort import (
    EVENT_OFFSETS,
    HORIZON_METRICS,
    MAINTENANCE_METRICS,
    SUCCESS_METRICS,
    analyze_episode,
    compute_effort_metrics,
    discover_bundle_episodes,
    event_aligned,
    maintenance_effort,
    paired_vs_pure_acs,
    run_from_bundle,
    summarize_event_aligned,
)
from eval.artifacts import FULL_SCHEMA_VERSION
from eval.protocol import C2_EVAL_ID, MAIN_C2_V1_ID, criterion_metadata


def _episode_arrays(horizon=299, n_agents=2, phi_from=0):
    states = np.zeros((horizon + 1, n_agents, 5), dtype=np.float64)
    states[:, :, 0] = np.arange(n_agents, dtype=np.float64)
    states[:, :, 2] = 15.0
    controls = np.ones((horizon, n_agents), dtype=np.float64)
    pointer = np.tile(np.arange(n_agents, dtype=np.int16), (horizon, 1))
    binary = np.tile(np.eye(n_agents, dtype=bool), (horizon, 1, 1))
    spatial = np.sqrt(np.var(states[:, :, :2], axis=1).sum(axis=1))
    velocity = np.sqrt(np.var(states[:, :, 2:4], axis=1).sum(axis=1))
    phi = np.ones(horizon + 1, dtype=np.float32)
    phi[:phi_from] = 0.5  # index 0 is recomputed from the aligned states
    components = np.ones(horizon + 1, dtype=np.float32)
    reward = np.concatenate([
        np.asarray([np.nan], dtype=np.float32),
        np.full(horizon, -1.0, dtype=np.float32),
    ])
    return states, controls, pointer, binary, spatial, velocity, phi, components, reward


def _write_new(path: Path, policy="pure_acs", seed=7, phi_from=0):
    states, controls, pointer, binary, spatial, velocity, phi, components, reward = _episode_arrays(
        phi_from=phi_from)
    meta = {
        "N": 2, "policy": policy, "seed": seed, "horizon": 299,
        "dt": 0.2, "speed": 3.0, "r0": 60.0,
    }
    np.savez_compressed(
        path,
        schema_version=np.asarray(FULL_SCHEMA_VERSION),
        meta=np.asarray(json.dumps(meta)),
        agent_states=states,
        pointer_actions=pointer,
        binary_actions=binary,
        control_inputs=controls,
        s_ent=spatial,
        v_ent=velocity,
        phi=phi,
        n_comp_r0=components,
        reward=reward,
    )


def _write_legacy(path: Path, policy="best_deterministic", seed=7):
    states, controls, pointer, binary, spatial, velocity, phi, components, reward = _episode_arrays()
    np.savez_compressed(
        path,
        schema_version=np.asarray("1.1"),
        episode_index=np.asarray(0),
        seed=np.asarray(seed),
        action_seed=np.asarray(seed + 1),
        num_agents=np.asarray(2),
        horizon=np.asarray(299),
        policy_variant=np.asarray(policy),
        checkpoint_kind=np.asarray("best_01"),
        action_mode=np.asarray("deterministic"),
        dt=np.asarray(0.2),
        speed=np.asarray(3.0),
        r0=np.asarray(60.0),
        agent_states=states,
        pointer_actions=pointer,
        binary_actions=binary,
        control_inputs=controls,
        spatial_entropy=spatial[1:],
        velocity_entropy=velocity[1:],
        phi=phi[1:],
        proximity_components=components[1:],
        original_rewards=reward[1:],
    )


def _write_bundle(root: Path, phi_from=0) -> Path:
    """A canonical two-policy population bundle (N=2, seed 7)."""
    episode_rows = []
    for policy in ("pure_acs", "deterministic"):
        episode = (root / "episodes" / "population" / "checkpoint_1"
                   / "N2" / policy / "seed_00007.npz")
        episode.parent.mkdir(parents=True, exist_ok=True)
        _write_new(episode, policy=policy, seed=7, phi_from=phi_from)
        episode_rows.append({"path": str(episode.relative_to(root))})
    (root / "manifest.json").write_text(json.dumps({
        "schema_version": "evaluation-bundle-2.0",
        "suite": "population_v1",
        "status": "completed",
        "run_id": "test-run",
        "fingerprint": "abc123",
        "spec": {
            "num_agents": [2], "policies": ["pure_acs", "deterministic"],
            "seeds": [7], "horizon": 299, "dt": 0.2,
            "speed": 3.0, "r0": 60.0,
        },
    }), encoding="utf-8")
    with (root / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path"])
        writer.writeheader()
        writer.writerows(episode_rows)
    return root


def _csv_dicts(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ControlEffortMetricTest(unittest.TestCase):
    def test_l1_l2_pre_post_and_event_alignment(self):
        control = np.asarray([[1.0, -1.0], [2.0, 0.0], [3.0, 1.0], [9.0, 9.0]])
        metrics, temporal = compute_effort_metrics(control, t_fire=3, dt=0.5, speed=2.0)
        self.assertEqual(metrics["l1_integral_to_c2"], 0.5 * (1.0 + 1.0 + 2.0))
        self.assertEqual(metrics["env_l1_cost_to_c2"], 4.0)
        self.assertEqual(metrics["l2_energy_to_c2"], 0.5 * (1.0 + 2.0 + 5.0))
        self.assertEqual(metrics["pre100_mean_abs"], 1.0)
        self.assertEqual(metrics["post100_mean_abs"], 5.5)

        aligned = event_aligned(temporal["l1_rate"], 3, np.asarray([-2, -1, 0, 1, 2]))
        np.testing.assert_allclose(aligned[:4], [1.0, 1.0, 2.0, 9.0])
        self.assertTrue(np.isnan(aligned[4]))

    def test_new_and_legacy_full_recompute_main_c2(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            new_path, legacy_path = root / "new.npz", root / "legacy.npz"
            _write_new(new_path)
            _write_legacy(legacy_path)

            new = analyze_episode(new_path, criterion=MAIN_C2_V1_ID)
            legacy = analyze_episode(legacy_path, criterion=MAIN_C2_V1_ID)
            for item in (new, legacy):
                self.assertEqual(item["row"]["t_fire"], 299)
                self.assertEqual(item["row"]["success"], 1)
                self.assertEqual(item["row"]["J"], 299.0)
                self.assertAlmostEqual(item["row"]["env_l1_cost_to_c2"], 179.4)
                self.assertEqual(item["row"]["official_c2_complete_horizon"], 0)
            self.assertEqual(new["row"]["legacy"], 0)
            self.assertEqual(legacy["row"]["legacy"], 1)

    def test_manifest_and_episodes_csv_take_discovery_priority(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            episode = root / "episodes" / "population" / "ck" / "N2" / "pure_acs" / "seed_00007.npz"
            episode.parent.mkdir(parents=True)
            _write_new(episode)
            (root / "ignored.npz").write_bytes(b"not-an-npz")
            (root / "manifest.json").write_text(
                json.dumps({"schema_version": "bundle", "spec": {"dt": 0.2, "speed": 3.0}}),
                encoding="utf-8")
            with (root / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["path"])
                writer.writeheader()
                writer.writerow({"path": str(episode.relative_to(root))})

            found_root, manifest, paths = discover_bundle_episodes(root)
            self.assertEqual(found_root, root.resolve())
            self.assertEqual(manifest["spec"]["dt"], 0.2)
            self.assertEqual(paths, [episode.resolve()])

            manifest_path = root / "manifest.json"
            running = json.loads(manifest_path.read_text(encoding="utf-8"))
            running["status"] = "running"
            manifest_path.write_text(json.dumps(running), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not 'completed'"):
                discover_bundle_episodes(root)

    def test_seed_pairing_requires_pure_acs_and_same_initial_state(self):
        base = {
            "N": 20, "seed": 3, "policy": "pure_acs", "success": 1,
            "initial_state_sha256": "same",
        }
        learned = {
            "N": 20, "seed": 3, "policy": "deterministic", "success": 1,
            "initial_state_sha256": "same",
        }
        for metric in SUCCESS_METRICS + HORIZON_METRICS:
            base[metric] = 2.0
            learned[metric] = 1.0
        rows = paired_vs_pure_acs([base, learned])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["delta_env_l1_cost_to_c2"], -1.0)
        self.assertEqual(rows[0]["percent_change_env_l1_cost_to_c2"], -50.0)

        learned["initial_state_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "initial states are not paired"):
            paired_vs_pure_acs([base, learned])

    def test_run_from_bundle_writes_csv_plots_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _write_bundle(Path(temporary) / "bundle")

            output = root / "custom-analysis"
            result = run_from_bundle(root, output=output, criterion=MAIN_C2_V1_ID)

            self.assertEqual(result["episodes"], 2)
            self.assertEqual(result["pairs"], 1)
            self.assertEqual(result["animations"], 0)
            self.assertTrue((output / "episode_control_effort.csv").is_file())
            self.assertTrue((output / "paired_vs_pure_acs.csv").is_file())
            self.assertTrue((output / "event_aligned.csv").is_file())
            self.assertTrue((output / "control_effort_manifest.json").is_file())
            self.assertTrue((output / "plots" / "effort_to_main_c2.png").is_file())
            self.assertTrue((output / "plots" / "paired_vs_pure_acs.png").is_file())
            self.assertTrue((output / "plots" / "pre_post_main_c2.png").is_file())
            self.assertTrue((output / "plots" / "event_aligned_control.png").is_file())
            analysis_manifest = json.loads(
                (output / "control_effort_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(analysis_manifest["protocol"]["id"], "main_c2_v1")
            self.assertEqual(analysis_manifest["schema_version"],
                             "main-c2-control-effort-1.0")
            self.assertNotIn("criterion", analysis_manifest)
            self.assertNotIn("criterion", result)
            self.assertFalse(Path(analysis_manifest["source_bundle"]).is_absolute())
            self.assertTrue(all(
                not Path(value).is_absolute()
                for key, value in analysis_manifest["outputs"].items()
                if key.endswith("_csv")
            ))
            with (output / "episode_control_effort.csv").open(
                    newline="", encoding="utf-8") as stream:
                first = next(csv.DictReader(stream))
            self.assertFalse(Path(first["path"]).is_absolute())
            for name in ("criterion_id", "t_detect", "stamp_bound", *MAINTENANCE_METRICS):
                self.assertNotIn(name, first)
            json.dumps(result, allow_nan=False)


class C2EvalControlEffortTest(unittest.TestCase):
    """C2-for-eval anchors every convergence window at t_c, which may be < 200."""

    def test_windows_keep_their_anchor_when_the_initial_state_converged(self):
        # l1_rate[t] == t, so a shifted window would change every mean below.
        control = np.repeat(np.arange(300, dtype=np.float64)[:, None], 2, axis=1)
        metrics, temporal = compute_effort_metrics(control, t_fire=0, dt=0.5, speed=2.0)
        self.assertEqual(metrics["l1_integral_to_c2"], 0.0)
        self.assertTrue(np.isnan(metrics["mean_abs_to_c2"]))
        self.assertTrue(np.isnan(metrics["rms_to_c2"]))
        self.assertTrue(np.isnan(metrics["pre100_mean_abs"]))
        self.assertTrue(np.isnan(metrics["pre100_rms"]))
        # post window [-1, 99): index -1 is missing, the mean is over 0..98
        self.assertEqual(metrics["post100_mean_abs"], 49.0)
        aligned = event_aligned(temporal["l1_rate"], 0, np.asarray([-1, 0, 1, 2]))
        self.assertTrue(np.isnan(aligned[:2]).all())
        np.testing.assert_array_equal(aligned[2:], [0.0, 1.0])
        self.assertEqual(maintenance_effort(temporal["l1_rate"], temporal["l2_rate"], 0),
                         {"post_c2_mean_abs": 149.5,
                          "post_c2_mean_square": float(np.mean(np.arange(300.0) ** 2))})

    def test_maintenance_runs_from_t_fire_to_the_horizon_and_fails_to_nan(self):
        l1_rate = np.asarray([9.0, 9.0, 1.0, 3.0])
        l2_rate = np.asarray([81.0, 81.0, 1.0, 9.0])
        self.assertEqual(maintenance_effort(l1_rate, l2_rate, 2),
                         {"post_c2_mean_abs": 2.0, "post_c2_mean_square": 5.0})
        failed = maintenance_effort(l1_rate, l2_rate, -1)
        self.assertEqual(set(failed), set(MAINTENANCE_METRICS))
        self.assertTrue(all(np.isnan(value) for value in failed.values()))

    def test_event_window_is_nan_padded_before_index_zero(self):
        values = np.arange(1000, dtype=np.float64)
        aligned = event_aligned(values, 50, EVENT_OFFSETS)
        offsets = EVENT_OFFSETS
        self.assertTrue(np.isnan(aligned[offsets < -49]).all())
        self.assertEqual(int(np.sum(offsets < -49)), 151)
        np.testing.assert_array_equal(aligned[offsets >= -49], 49 + offsets[offsets >= -49])

        analyses = []
        for seed, t_fire in ((0, 50), (1, 400)):
            analyses.append({
                "row": {"N": 2, "policy": "det", "seed": seed, "dt": 0.1,
                        "success": 1, "t_fire": t_fire},
                "l1_rate": values, "l2_rate": values})
        rows = {(row["metric"], row["offset_steps"]): row
                for row in summarize_event_aligned(analyses)}
        early = rows[("l1_rate", -100)]
        self.assertEqual((early["n"], early["mean"]), (1, 299.0))
        both = rows[("l1_rate", 0)]
        self.assertEqual((both["n"], both["mean"]), (2, (49.0 + 399.0) / 2))

    def test_analyze_episode_judges_under_the_selected_criterion(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "new.npz"
            _write_new(path, phi_from=150)
            v1 = analyze_episode(path, criterion=MAIN_C2_V1_ID)["row"]
            c2eval = analyze_episode(path)["row"]
        self.assertEqual((v1["t_fire"], v1["J"]), (299, 299.0))
        for name in ("criterion_id", "t_detect", "stamp_bound", *MAINTENANCE_METRICS):
            self.assertNotIn(name, v1)
        self.assertEqual(
            (c2eval["criterion_id"], c2eval["t_fire"], c2eval["t_detect"],
             c2eval["stamp_bound"], c2eval["success"], c2eval["J"]),
            (C2_EVAL_ID, 150, 199, "phi", 1, 150.0))
        columns = list(c2eval)
        self.assertEqual(columns.index("criterion_id") + 1, columns.index("t_fire"))
        self.assertAlmostEqual(c2eval["l1_integral_to_c2"], 0.2 * 150)
        self.assertEqual((c2eval["post_c2_mean_abs"], c2eval["post_c2_mean_square"]),
                         (1.0, 1.0))

    def test_run_from_bundle_writes_c2_eval_beside_the_v1_location(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _write_bundle(Path(temporary) / "bundle", phi_from=150)
            result = run_from_bundle(root)
            output = root / "analysis" / "control_effort_c2eval"
            self.assertEqual(Path(result["output_dir"]), output.resolve())
            self.assertEqual(result["criterion"], C2_EVAL_ID)
            self.assertFalse((root / "analysis" / "control_effort").exists())

            manifest = json.loads(
                (output / "control_effort_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], "c2-eval-control-effort-1.0")
            self.assertEqual(manifest["criterion"], criterion_metadata(C2_EVAL_ID))
            self.assertEqual(manifest["protocol"]["id"], MAIN_C2_V1_ID)

            episodes = _csv_dicts(output / "episode_control_effort.csv")
            self.assertEqual({(row["criterion_id"], row["t_fire"], row["t_detect"],
                               row["stamp_bound"]) for row in episodes},
                             {(C2_EVAL_ID, "150", "199", "phi")})
            self.assertTrue(all(row["post_c2_mean_abs"] == "1.0" for row in episodes))
            pairs = _csv_dicts(output / "paired_vs_pure_acs.csv")
            self.assertEqual(pairs[0]["criterion_id"], C2_EVAL_ID)
            self.assertEqual(pairs[0]["delta_post_c2_mean_abs"], "0.0")

            # t_c = 150: the event index is 149, offsets below -149 have no data
            events = {(row["metric"], int(row["offset_steps"])): row
                      for row in _csv_dicts(output / "event_aligned.csv")
                      if row["policy"] == "deterministic"}
            self.assertEqual(events[("l1_rate", -150)]["n"], "0")
            self.assertEqual(events[("l1_rate", -150)]["mean"], "nan")
            self.assertEqual(events[("l1_rate", -149)]["n"], "1")
            self.assertEqual(events[("l1_rate", -149)]["criterion_id"], C2_EVAL_ID)

            with self.assertRaisesRegex(ValueError, "V1 location"):
                run_from_bundle(root, output_dir=root / "analysis" / "control_effort")
            with self.assertRaisesRegex(ValueError, "holds c2_eval_w100_start"):
                run_from_bundle(root, criterion=MAIN_C2_V1_ID, output_dir=output)
            with self.assertRaisesRegex(ValueError, "once"):
                run_from_bundle(root, output=root / "a", output_dir=root / "b")
            with self.assertRaisesRegex(ValueError, "unknown C2 criterion"):
                run_from_bundle(root, criterion="c2_v2")

    def test_run_from_bundle_survives_convergence_at_the_initial_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _write_bundle(Path(temporary) / "bundle")
            result = run_from_bundle(root)
            output = Path(result["output_dir"])
            episodes = _csv_dicts(output / "episode_control_effort.csv")
            # J sums an empty reward slice; the judge returns -0.0 == 0.0
            self.assertEqual({(row["t_fire"], row["t_detect"], float(row["J"]))
                              for row in episodes}, {("0", "99", 0.0)})
            self.assertEqual({row["pre100_mean_abs"] for row in episodes}, {"nan"})
            events = {int(row["offset_steps"]): row["n"]
                      for row in _csv_dicts(output / "event_aligned.csv")
                      if row["policy"] == "deterministic" and row["metric"] == "l1_rate"}
            self.assertEqual((events[0], events[1]), ("0", "1"))
            self.assertEqual(len(result["outputs"]["plots"]), 4)


if __name__ == "__main__":
    unittest.main()
