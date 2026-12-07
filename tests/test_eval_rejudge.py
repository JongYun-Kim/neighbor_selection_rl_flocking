"""Re-judging stored lanes under a C2 criterion (``eval.rejudge``).

Each test builds a tiny lane whose series fire at known indices: with alignment
starting at 150 main C2 fires at 299 while C2-for-eval detects at 199 and
stamps t_c = 150 at the phi run start; with the spatial band settling at 150
main C2 never fires inside the 400-step horizon while C2-for-eval detects at
249 and stamps t_c = 150 at the window start.  The tests pin that the V1
validation still stops a tampered lane, that main_c2_v1 reproduces the stored
tables byte for byte, that nothing is written outside ``--out``, and that every
multi-input reader refuses mixed criteria.
"""
import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from eval import population, rejudge
from eval.artifacts import (FULL_SCHEMA_VERSION, atomic_save_npz,
                            canonical_json, json_compatible)
from eval.c2_suite import _write_csv as c2_write_csv
from eval.eval_c2 import judge_npz as c2_judge_npz
from eval.protocol import (C2_EVAL_ID, DEFAULT_EVAL_CRITERION, MAIN_C2_V1_ID,
                           criterion_metadata, judge_episode)
from eval.run_knn_refs import judge_npz as knnref_judge_npz
from eval.sensitivity import analysis as sensitivity_analysis
from eval.sensitivity.config import OAT_CONFIG_PATH, load_sensitivity_config
from eval.sensitivity.runner import (SparseAccumulator, _expected_meta,
                                     episode_path)


HORIZON = 400
# (phi, s_ent) designs; n_comp_r0 is always one component.
DESIGNS = {
    # main C2 299; C2-eval t_detect 199, t_c 150 ("phi")
    "late": lambda: (np.where(np.arange(HORIZON + 1) < 150, 0.5, 0.99),
                     np.full(HORIZON + 1, 40.0)),
    # main C2 never; C2-eval t_detect 249, t_c 150 ("window"): before 150
    # every window holds both levels, so none sits inside the 5% band
    "band": lambda: (np.full(HORIZON + 1, 0.99),
                     np.where((np.arange(HORIZON + 1) < 150)
                              & (np.arange(HORIZON + 1) % 2 == 1), 80.0, 40.0)),
    "never": lambda: (np.full(HORIZON + 1, 0.5), np.full(HORIZON + 1, 40.0)),
}
LANE_DESIGNS = {("deterministic", 0): "late", ("deterministic", 1): "band",
                ("pure_acs", 0): "never", ("pure_acs", 1): "late"}
EXPECTED_C2_EVAL = {"late": (150, 1, 199, "phi"), "band": (150, 1, 249, "window"),
                    "never": (-1, 0, -1, "")}
EXPECTED_V1 = {"late": (299, 1), "band": (-1, 0), "never": (-1, 0)}


def _series(design):
    phi, s_ent = DESIGNS[design]()
    return (np.asarray(phi, dtype=np.float32), np.asarray(s_ent, dtype=np.float32),
            np.ones(HORIZON + 1, dtype=np.int16))


def _snapshot(root):
    return {path.relative_to(root).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(root).rglob("*")) if path.is_file()}


def _rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


# --------------------------------------------------------------- fixtures
POPULATION_SPEC = {
    "num_agents": [2], "policies": ["deterministic", "pure_acs"],
    "seeds": [0, 1], "bound": 250.0, "horizon": HORIZON, "backend": "cpu",
    "batch_size": 1, "effective_config_sha256_by_num_agents": {"2": "config"},
    "dt": 0.1, "speed": 15.0, "r0": 60.0, "rho": 1.0,
}


def _population_episode(bundle, policy, seed, design):
    spec, n_agents = POPULATION_SPEC, 2
    states = np.zeros((HORIZON + 1, n_agents, 5), dtype=np.float64)
    states[:, :, 0] = [0.0, 10.0 + seed]
    states[:, :, 2] = spec["speed"]
    binary = np.tile(np.eye(n_agents, dtype=bool), (HORIZON, 1, 1))
    controls = np.zeros((HORIZON, n_agents), dtype=np.float64)
    derived = population._derived_full_series(
        states, binary, controls, dt=spec["dt"], speed=spec["speed"],
        rho=spec["rho"], r0=spec["r0"])
    series = {name: np.asarray(derived[name], dtype=np.float32)
              for name in population.SCALAR_SERIES}
    series["phi"], series["s_ent"], series["n_comp_r0"] = _series(design)
    meta = {
        "run_id": "unit-pop", "suite": population.SUITE_ID,
        "protocol_id": population.PROTOCOL_ID, "fingerprint": "fingerprint",
        "checkpoint_id": "checkpoint", "checkpoint_hash": "package",
        "num_agents": n_agents, "bound": spec["bound"], "seed": seed,
        "action_seed": population.derive_action_seed(seed, n_agents),
        "policy": policy, "horizon": HORIZON, "backend": "cpu",
        "batch_size": 1, "config_sha256": "config", "dt": spec["dt"],
        "speed": spec["speed"], "r0": spec["r0"], "rho": spec["rho"],
        "initial_state_sha256": population._state_hash(states[0]),
    }
    path = population._episode_path(bundle, "checkpoint", n_agents, policy, seed)
    payload = {
        "schema_version": np.asarray(FULL_SCHEMA_VERSION),
        "agent_states": states,
        "pointer_actions": np.tile(np.arange(n_agents, dtype=np.int16),
                                   (HORIZON, 1)),
        "binary_actions": binary, "control_inputs": controls,
        "deg_agents": derived["deg_agents"], **series,
    }
    # The stored summary is what eval.population._recomputed_summary derives.
    judgment = judge_episode(MAIN_C2_V1_ID, series["phi"], series["s_ent"],
                             series["n_comp_r0"], series["reward"])
    summary = {
        "run_id": meta["run_id"], "suite": meta["suite"],
        "protocol_id": meta["protocol_id"],
        "checkpoint_id": meta["checkpoint_id"],
        "checkpoint_hash": meta["checkpoint_hash"],
        "num_agents": n_agents, "bound": meta["bound"], "seed": seed,
        "action_seed": meta["action_seed"], "policy": policy,
        "horizon": HORIZON, **judgment,
        "phi_ss": population._nanmedian(series["phi"][-300:]),
        "sigma_p_ss": population._nanmedian(series["s_ent"][-300:]),
        "min_pair": float(np.nanmin(series["min_pair"])),
        "deg_ss": population._nanmedian(series["deg_mean"][-300:]),
        "churn_ss": population._nanmedian(series["churn"][-300:]),
        "n_comp_end": float(series["n_comp_r0"][-1]),
    }
    meta["summary"] = json_compatible(summary)
    payload.update({
        "meta": np.asarray(canonical_json(meta)),
        "t_fire": np.asarray(judgment["t_fire"], dtype=np.int32),
        "success": np.asarray(judgment["success"], dtype=np.int8),
        "J": np.asarray(judgment["J"], dtype=np.float64),
    })
    atomic_save_npz(path, payload)
    summary["path"] = path.relative_to(bundle).as_posix()
    return summary


def build_population_bundle(root):
    bundle = Path(root) / "population"
    rows = [_population_episode(bundle, policy, seed, LANE_DESIGNS[policy, seed])
            for policy in POPULATION_SPEC["policies"]
            for seed in POPULATION_SPEC["seeds"]]
    population.summarize(rows, bundle)
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": "evaluation-bundle-2.0", "suite": population.SUITE_ID,
        "status": "completed", "run_id": "unit-pop", "fingerprint": "fingerprint",
        "checkpoint": {"id": "checkpoint", "package_sha256": "package",
                       "archive": "checkpoint"},
        "spec": POPULATION_SPEC,
    }))
    return bundle


class _FakeEnv:
    def __init__(self, setting, seed):
        states = np.zeros((setting.num_agents, 5), dtype=np.float64)
        states[:, 0] = np.arange(setting.num_agents, dtype=np.float64) + seed
        states[:, 2] = setting.speed
        self.state = {"agent_states": states,
                      "padding_mask": np.ones(setting.num_agents, dtype=bool)}


SENSITIVITY_POLICIES = {"deterministic": "learned_deterministic",
                        "pure_acs": "pure_acs"}


def build_sensitivity_bundle(root):
    bundle = Path(root) / "sensitivity"
    setting = load_sensitivity_config(OAT_CONFIG_PATH).setting_map()["baseline"]
    job = {"run_id": "unit-sens", "fingerprint": "fingerprint",
           "checkpoint_id": "checkpoint", "checkpoint_hash": "package",
           "horizon": HORIZON, "policy_interval_seconds": 0.1,
           "device": "cpu", "batch_size": 1}
    rows = []
    for short, policy in SENSITIVITY_POLICIES.items():
        for seed in (0, 1):
            accumulator = SparseAccumulator(_FakeEnv(setting, seed), setting,
                                            horizon=HORIZON)
            phi, s_ent, n_comp = _series(LANE_DESIGNS[short, seed])
            accumulator.series.update(
                phi=phi, s_ent=s_ent, n_comp_r0=n_comp,
                v_ent=np.ones(HORIZON + 1, dtype=np.float32))
            accumulator.series["reward"][1:] = -0.5
            for name, value in (("mean_selected_neighbors", 5.0),
                                ("mean_abs_control", 0.1),
                                ("max_abs_control", 0.2),
                                ("control_saturation_fraction", 0.0)):
                accumulator.steps[name][:] = value
            meta = _expected_meta(job, setting, policy, seed, "config")
            payload, summary = accumulator.payload(meta)
            path = episode_path(bundle, setting.setting_id, policy, seed)
            atomic_save_npz(path, payload)
            summary["path"] = path.relative_to(bundle).as_posix()
            rows.append(summary)
    sensitivity_analysis.write_summary_tables(rows, bundle)
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": "sensitivity-bundle-1.0", "suite": "sensitivity_v1",
        "status": "completed", "run_id": "unit-sens",
        "fingerprint": "fingerprint", "episode_count": len(rows),
        "checkpoint": {"id": "checkpoint", "package_sha256": "package"},
        "spec": {"config": {"settings": [dataclasses.asdict(setting)],
                            "policies": list(SENSITIVITY_POLICIES.values()),
                            "seeds": [0, 1], "macro_steps": HORIZON,
                            "policy_interval_seconds": 0.1,
                            "factors": list(setting.memberships)},
                 "backend": "cpu", "batch_size": 1,
                 "effective_config_sha256_by_setting": {"baseline": "config"}},
    }))
    return bundle


def _c2_series_payload(design, meta):
    phi, s_ent, n_comp = _series(design)
    reward = np.full(HORIZON + 1, -0.5, dtype=np.float32)
    reward[0] = np.nan
    rank_dev = np.full(HORIZON + 1, 0.25, dtype=np.float32)
    rank_dev[0] = np.nan
    return {"meta": np.asarray(json.dumps(meta)), "phi": phi, "s_ent": s_ent,
            "n_comp_r0": n_comp, "reward": reward,
            "min_pair": np.full(HORIZON + 1, 3.0, dtype=np.float32),
            "deg_mean": np.full(HORIZON + 1, 4.0, dtype=np.float32),
            "churn": np.full(HORIZON + 1, 0.01, dtype=np.float32),
            "rank_dev": rank_dev}


C2_DESIGNS = {1500: "late", 1501: "band", 1502: "never"}


def build_c2_bundle(root):
    bundle = Path(root) / "c2_confirm"
    label = "unit-c2_ck000007"
    rows = []
    for seed, design in C2_DESIGNS.items():
        path = bundle / "episodes" / "c2_confirm" / label / f"{label}_s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **_c2_series_payload(design, {"seed": seed}))
        row = c2_judge_npz(path)
        row.update({"checkpoint_id": "checkpoint_000007",
                    "checkpoint_iteration": 7, "checkpoint_tree_sha256": "t" * 64,
                    "checkpoint_package_sha256": "p" * 64, "label": label,
                    "lane": "confirm",
                    "path": path.relative_to(bundle).as_posix()})
        rows.append(row)
    c2_write_csv(bundle / "summaries" / f"{label}_summary.csv", rows)
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": "evaluation-bundle-2.0", "suite": "c2_confirm",
        "status": "completed", "run_id": "unit-c2",
        "checkpoints": [{"checkpoint": "/x/checkpoint_000007",
                         "iteration": 7}]}))
    return bundle, label


def build_knnref_root(root, cond="k12_L250_N20"):
    root = Path(root) / "knnref_src"
    for seed, design in C2_DESIGNS.items():
        path = root / cond / f"{cond}_s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"k": 12, "initial_position_bound": 250.0, "n_agents": 20,
                "seed": seed}
        np.savez_compressed(path, **_c2_series_payload(design, meta))
    # exactly as eval.run_knn_refs.main writes it
    paths = sorted(str(path) for path in (root / cond).glob("*.npz"))
    frame = pd.DataFrame([knnref_judge_npz(p) for p in paths]).sort_values("seed")
    frame.to_csv(root / f"{cond}_summary.csv", index=False)
    return root, cond


# ------------------------------------------------------------------ tests
class _Temporary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)


class PopulationLane(_Temporary):
    def setUp(self):
        super().setUp()
        self.bundle = build_population_bundle(self.base / "src")

    def test_v1_reproduces_the_stored_summaries_byte_for_byte(self):
        out = self.base / "v1"
        rejudge.rejudge_population(self.bundle, out, MAIN_C2_V1_ID)
        for relative in population.SUMMARY_PATHS:
            self.assertEqual((out / relative).read_bytes(),
                             (self.bundle / relative).read_bytes(), relative)

    def test_c2_eval_rows_carry_t_c_and_the_judgment_fields(self):
        before = _snapshot(self.bundle)
        result = rejudge.rejudge_population(self.bundle, self.base / "c2")
        self.assertEqual(_snapshot(self.bundle), before)
        self.assertEqual(result["criterion"], DEFAULT_EVAL_CRITERION)
        rows = _rows(self.base / "c2" / "summaries" / "episodes.csv")
        stored = {(row["policy"], row["seed"]): row
                  for row in _rows(self.bundle / "summaries" / "episodes.csv")}
        with (self.base / "c2" / "summaries" / "episodes.csv").open() as stream:
            header = next(csv.reader(stream))
        with (self.bundle / "summaries" / "episodes.csv").open() as stream:
            self.assertEqual(header, next(csv.reader(stream))
                             + ["criterion_id", "t_detect", "stamp_bound"])
        for row in rows:
            design = LANE_DESIGNS[row["policy"], int(row["seed"])]
            self.assertEqual(
                (int(row["t_fire"]), int(row["success"]), int(row["t_detect"]),
                 row["stamp_bound"], row["criterion_id"]),
                EXPECTED_C2_EVAL[design] + (C2_EVAL_ID,), design)
            view = population.load_episode(self.bundle / row["path"])
            expected_j = judge_episode(C2_EVAL_ID, view["phi"], view["s_ent"],
                                       view["n_comp_r0"], view["reward"])["J"]
            if np.isnan(expected_j):
                self.assertEqual(row["J"], "")
            else:
                self.assertEqual(float(row["J"]), expected_j)
            original = stored[row["policy"], row["seed"]]
            self.assertEqual(
                (int(original["t_fire"]), int(original["success"])),
                EXPECTED_V1[design])
            for name in ("phi_ss", "sigma_p_ss", "min_pair", "deg_ss",
                         "churn_ss", "n_comp_end", "path"):
                self.assertEqual(row[name], original[name], name)
        aggregate = {row["policy"]: row for row in _rows(
            self.base / "c2" / "summaries" / "aggregate.csv")}
        self.assertEqual((aggregate["deterministic"]["failures"],
                          float(aggregate["deterministic"]["t_fire_median"])),
                         ("0", 150.0))
        manifest = json.loads((self.base / "c2" / rejudge.MANIFEST_NAME)
                              .read_text())
        self.assertEqual(manifest["criterion"], criterion_metadata(C2_EVAL_ID))
        entry = manifest["entries"]["population"]
        self.assertEqual((entry["episode_count"], entry["success_count"],
                          entry["main_c2_v1_success_count"]), (4, 3, 2))
        self.assertEqual(entry["source"], str(self.bundle))
        self.assertIn("git_head", entry)

    def test_outputs_stay_under_out(self):
        before = _snapshot(self.base)
        rejudge.rejudge_population(self.bundle, self.base / "out")
        after = _snapshot(self.base)
        created = sorted(set(after) - set(before))
        self.assertEqual(created, sorted(
            ["out/" + path.as_posix() for path in population.SUMMARY_PATHS]
            + ["out/" + rejudge.MANIFEST_NAME]))
        self.assertEqual({name: after[name] for name in before}, before)

    def test_v1_tampering_still_stops_before_anything_is_written(self):
        stored = self.bundle / "summaries" / "episodes.csv"
        original = stored.read_bytes()
        stored.write_bytes(original.replace(b",299,", b",298,", 1))
        for criterion in (MAIN_C2_V1_ID, C2_EVAL_ID):
            with self.assertRaisesRegex(ValueError, "differs from validated"):
                rejudge.rejudge_population(self.bundle, self.base / criterion,
                                           criterion)
            self.assertFalse((self.base / criterion).exists())
        stored.write_bytes(original)

        path = population._episode_path(self.bundle, "checkpoint", 2,
                                        "deterministic", 0)
        with np.load(path) as archive:
            payload = {key: archive[key] for key in archive.files}
        payload["t_fire"] = np.asarray(150, dtype=np.int32)
        atomic_save_npz(path, payload)
        with self.assertRaisesRegex(ValueError, "stored top-level t_fire"):
            rejudge.rejudge_population(self.bundle, self.base / "episode")
        self.assertFalse((self.base / "episode").exists())

    def test_bundle_locations_and_foreign_files_are_refused(self):
        for out in (self.bundle, self.bundle / "summaries",
                    self.bundle / "analysis" / "c2eval"):
            with self.assertRaisesRegex(ValueError, "bundle"):
                rejudge.rejudge_population(self.bundle, out)
        foreign = self.base / "foreign"
        (foreign / "summaries").mkdir(parents=True)
        (foreign / "summaries" / "episodes.csv").write_text("stored\n")
        with self.assertRaisesRegex(ValueError, "refusing to replace"):
            rejudge.rejudge_population(self.bundle, foreign)
        self.assertEqual((foreign / "summaries" / "episodes.csv").read_text(),
                         "stored\n")

        out = self.base / "again"
        rejudge.rejudge_population(self.bundle, out)
        rejudge.rejudge_population(self.bundle, out)
        with self.assertRaisesRegex(ValueError, "holds c2_eval_w100_start"):
            rejudge.rejudge_population(self.bundle, out, MAIN_C2_V1_ID)


class SensitivityLane(_Temporary):
    def setUp(self):
        super().setUp()
        self.bundle = build_sensitivity_bundle(self.base / "src")

    def test_v1_reproduces_summaries_and_analysis(self):
        out = self.base / "v1"
        rejudge.rejudge_sensitivity(self.bundle, out, MAIN_C2_V1_ID)
        for name in sensitivity_analysis.SUMMARY_FILENAMES.values():
            self.assertEqual((out / "summaries" / name).read_bytes(),
                             (self.bundle / "summaries" / name).read_bytes(), name)
        reference = self.base / "reference"
        shutil.copytree(self.bundle, reference)
        sensitivity_analysis.write_analysis(reference)
        written = sorted(path.name for path in (out / "analysis").iterdir())
        self.assertEqual(written, sorted(
            path.name for path in (reference / "analysis").iterdir()))
        for name in rejudge.ANALYSIS_TABLES:
            self.assertEqual(
                (out / "analysis" / f"{name}.csv").read_bytes(),
                (reference / "analysis" / f"{name}.csv").read_bytes(), name)

    def test_c2_eval_rows_carry_t_c_and_keep_the_tail_statistics(self):
        before = _snapshot(self.bundle)
        rejudge.rejudge_sensitivity(self.bundle, self.base / "c2")
        self.assertEqual(_snapshot(self.bundle), before)
        stored = {(row["policy"], row["seed"]): row
                  for row in _rows(self.bundle / "summaries" / "episodes.csv")}
        rows = _rows(self.base / "c2" / "summaries" / "episodes.csv")
        self.assertEqual(len(rows), 4)
        short = {value: key for key, value in SENSITIVITY_POLICIES.items()}
        for row in rows:
            design = LANE_DESIGNS[short[row["policy"]], int(row["seed"])]
            t_fire, success, t_detect, bound = EXPECTED_C2_EVAL[design]
            self.assertEqual(
                (int(row["t_fire"]), int(row["success"]), int(row["t_detect"]),
                 row["stamp_bound"], row["criterion_id"]),
                (t_fire, success, t_detect, bound, C2_EVAL_ID), design)
            if success:
                self.assertAlmostEqual(float(row["t_fire_seconds"]), 15.0)
                self.assertAlmostEqual(float(row["restricted_time_seconds"]),
                                       15.0)
                self.assertEqual(float(row["J"]), 0.5 * t_fire)
            else:
                self.assertEqual(row["t_fire_seconds"], "")
                self.assertAlmostEqual(float(row["restricted_time_seconds"]),
                                       (HORIZON + 1) * 0.1)
            original = stored[row["policy"], row["seed"]]
            self.assertEqual(int(original["t_fire"]), EXPECTED_V1[design][0])
            for name in ("phi_ss", "sigma_p_ss", "n_comp_end",
                         "mean_abs_control"):
                self.assertEqual(row[name], original[name], name)
        aggregate = _rows(self.base / "c2" / "analysis" / "aggregate.csv")
        learned = [row for row in aggregate
                   if row["policy"] == "learned_deterministic"]
        self.assertEqual(learned[0]["success_count"], "2")
        for name in sensitivity_analysis.PLOT_FILENAMES:
            self.assertTrue((self.base / "c2" / "analysis" / name).is_file())

    def test_v1_tampering_still_stops(self):
        stored = self.bundle / "summaries" / "episodes.csv"
        stored.write_bytes(stored.read_bytes().replace(b",299,", b",298,", 1))
        with self.assertRaisesRegex(ValueError, "differs from episode rows"):
            rejudge.rejudge_sensitivity(self.bundle, self.base / "out")
        self.assertFalse((self.base / "out").exists())

    def test_the_sensitivity_tables_refuse_mixed_criteria(self):
        v1 = pd.read_csv(self.bundle / "summaries" / "episodes.csv")
        rejudge.rejudge_sensitivity(self.bundle, self.base / "c2")
        c2 = pd.read_csv(self.base / "c2" / "summaries" / "episodes.csv")
        sensitivity_analysis.analyze(v1)
        sensitivity_analysis.analyze(c2)
        mixed = pd.concat([v1[v1.seed == 0], c2[c2.seed == 1]],
                          ignore_index=True)
        with self.assertRaisesRegex(ValueError, "mix C2 criteria"):
            sensitivity_analysis.analyze(mixed)


class C2AndKnnrefLanes(_Temporary):
    def setUp(self):
        super().setUp()
        self.bundle, self.label = build_c2_bundle(self.base / "src")
        self.knnref, self.cond = build_knnref_root(self.base / "src")
        self.stored_c2 = self.bundle / "summaries" / f"{self.label}_summary.csv"
        self.stored_knnref = self.knnref / f"{self.cond}_summary.csv"

    def _pair_judge(self, base):
        from eval import pair_judge
        argv = ["pair_judge", "--base", str(base), "--seeds", "1500-1502",
                "--arm", "dknn=dknn", "--arm", "k12=knnref:12,250,20"]
        stream = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(stream):
            pair_judge.main()
        return stream.getvalue()

    def test_v1_reproduces_the_stored_summaries_byte_for_byte(self):
        out = self.base / "v1"
        rejudge.rejudge_c2(self.bundle, out, MAIN_C2_V1_ID, label="dknn")
        rejudge.rejudge_knnref(self.knnref, out, MAIN_C2_V1_ID)
        self.assertEqual((out / "eval" / "dknn_summary.csv").read_bytes(),
                         self.stored_c2.read_bytes())
        self.assertEqual((out / "knnref" / f"{self.cond}_summary.csv")
                         .read_bytes(), self.stored_knnref.read_bytes())
        self.assertIn("=== arms @ seeds 1500-1502 ===",
                      self._pair_judge(out / "eval"))

    def test_c2_eval_rows_carry_t_c_and_pair_judge_reads_them(self):
        before = _snapshot(self.base / "src")
        out = self.base / "c2"
        rejudge.rejudge_c2(self.bundle, out, label="dknn")
        rejudge.rejudge_knnref(self.knnref, out)
        self.assertEqual(_snapshot(self.base / "src"), before)
        for path, stored in ((out / "eval" / "dknn_summary.csv", self.stored_c2),
                             (out / "knnref" / f"{self.cond}_summary.csv",
                              self.stored_knnref)):
            with path.open() as stream, stored.open() as original:
                self.assertEqual(next(csv.reader(stream)),
                                 next(csv.reader(original))
                                 + ["criterion_id", "t_detect", "stamp_bound"])
            stored_rows = {row["seed"]: row for row in _rows(stored)}
            for row in _rows(path):
                design = C2_DESIGNS[int(row["seed"])]
                self.assertEqual(
                    (int(row["t_fire"]), int(row["success"]),
                     int(row["t_detect"]), row["stamp_bound"]),
                    EXPECTED_C2_EVAL[design], (path.name, design))
                if int(row["success"]):
                    self.assertEqual(float(row["J"]), 75.0)
                original = stored_rows[row["seed"]]
                self.assertEqual(int(original["t_fire"]), EXPECTED_V1[design][0])
                for name in set(row) & {"phi_ss", "sigma_p_ss", "min_pair",
                                        "rank_dev_ss", "label", "path", "k"}:
                    self.assertEqual(row[name], original[name], name)
        printed = self._pair_judge(out / "eval")
        self.assertIn("dknn", printed)
        manifest = json.loads((out / rejudge.MANIFEST_NAME).read_text())
        self.assertEqual(sorted(manifest["entries"]),
                         ["eval/dknn", f"knnref/{self.cond}"])
        self.assertEqual(manifest["entries"]["eval/dknn"]["source_summary"],
                         str(self.stored_c2))

    def test_pair_judge_refuses_mixed_criteria(self):
        out = self.base / "c2"
        rejudge.rejudge_c2(self.bundle, out, label="dknn")
        rejudge.rejudge_knnref(self.knnref, out)
        shutil.copy(self.stored_knnref,
                    out / "knnref" / f"{self.cond}_summary.csv")
        with self.assertRaisesRegex(SystemExit, "different C2 criteria"):
            self._pair_judge(out / "eval")
        mixed = pd.read_csv(out / "eval" / "dknn_summary.csv")
        mixed.loc[0, "criterion_id"] = np.nan
        mixed.to_csv(out / "eval" / "dknn_summary.csv", index=False)
        with self.assertRaisesRegex(SystemExit, "mixes C2 criteria"):
            self._pair_judge(out / "eval")
        with self.assertRaisesRegex(ValueError, "holds c2_eval_w100_start"):
            rejudge.rejudge_knnref(self.knnref, out, MAIN_C2_V1_ID)

    def test_v1_tampering_still_stops(self):
        for stored, call in (
                (self.stored_c2, lambda out: rejudge.rejudge_c2(
                    self.bundle, out, label="dknn")),
                (self.stored_knnref, lambda out: rejudge.rejudge_knnref(
                    self.knnref, out))):
            original = stored.read_bytes()
            stored.write_bytes(original.replace(b",299,", b",298,", 1))
            self.assertNotEqual(stored.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "disagrees with the stored"):
                call(self.base / "out")
            self.assertFalse((self.base / "out").exists())
            stored.write_bytes(original)

    def test_a_staging_copy_is_never_replaced(self):
        staging = self.base / "staging"
        (staging / "eval").mkdir(parents=True)
        shutil.copy(self.stored_c2, staging / "eval" / "dknn_summary.csv")
        with self.assertRaisesRegex(ValueError, "refusing to replace"):
            rejudge.rejudge_c2(self.bundle, staging, label="dknn")
        self.assertEqual((staging / "eval" / "dknn_summary.csv").read_bytes(),
                         self.stored_c2.read_bytes())


class UnifiedCli(_Temporary):
    @staticmethod
    def _run(argv):
        import eval.__main__ as unified

        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = unified.main(argv)
        return code, json.loads(stream.getvalue())

    def test_rejudge_reaches_the_module(self):
        bundle, _ = build_c2_bundle(self.base / "src")
        code, result = self._run([
            "rejudge", "c2", "--source", str(bundle), "--out",
            str(self.base / "out"), "--label", "dknn"])
        self.assertEqual((code, result["criterion"]), (0, DEFAULT_EVAL_CRITERION))
        self.assertTrue((self.base / "out" / "eval" / "dknn_summary.csv").is_file())
        code, result = self._run([
            "rejudge", "c2", "--source", str(bundle), "--out",
            str(self.base / "v1"), "--criterion", MAIN_C2_V1_ID])
        self.assertEqual(sorted(result["entries"]), ["eval/unit-c2_ck000007"])

    def test_flags_and_defaults(self):
        import eval.__main__ as unified

        parser = unified._parser()
        args = parser.parse_args(["rejudge", "knnref", "--source", "a",
                                  "--out", "b", "--conditions", "k12_L250_N20"])
        self.assertEqual((args.criterion, args.conditions),
                         (DEFAULT_EVAL_CRITERION, ["k12_L250_N20"]))
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["rejudge", "c2", "--source", "a"],
                         ["rejudge", "c2", "--source", "a", "--out", "b",
                          "--label", "../x"],
                         ["rejudge", "c2", "--source", "a", "--out", "b",
                          "--criterion", "c2_w300"]):
                with self.assertRaises(SystemExit):
                    parser.parse_args(argv)
        effort = parser.parse_args(["sensitivity", "effort", "--run", "r",
                                    "--out", "o"])
        compare = parser.parse_args(["sensitivity", "effort-compare", "--arm",
                                     "a=b.csv", "--out", "o", "--criterion",
                                     MAIN_C2_V1_ID])
        self.assertEqual((effort.output, effort.criterion, compare.criterion),
                         (Path("o"), DEFAULT_EVAL_CRITERION, MAIN_C2_V1_ID))

    def test_control_effort_passes_the_criterion_and_out(self):
        with mock.patch("eval.analysis.control_effort.run_from_bundle",
                        return_value={"ok": True}) as run:
            code, result = self._run(["control-effort", "--run", "r",
                                      "--out", "o"])
            self.assertEqual((code, result), (0, {"ok": True}))
            run.assert_called_once_with(Path("r"), output=Path("o"),
                                        animations=False,
                                        criterion=DEFAULT_EVAL_CRITERION)
            run.reset_mock()
            self._run(["control-effort", "--run", "r", "--criterion",
                       MAIN_C2_V1_ID])
            run.assert_called_once_with(Path("r"), output=None,
                                        animations=False,
                                        criterion=MAIN_C2_V1_ID)


if __name__ == "__main__":
    unittest.main()
