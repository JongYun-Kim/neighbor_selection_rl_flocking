"""Re-judge stored evaluation lanes under a C2 criterion.

The stored episodes were collected and labelled under main C2 (V1).  Each lane
is re-read, every episode is checked against its stored V1 outcome with the
lane's own validator (a mismatch stops the run), and only then is the outcome
judged under the selected criterion.  The lane's summary tables are written
below an explicit output root in the layout the existing readers expect:

    population   <out>/summaries/{episodes,aggregate,paired_vs_acs,paired_stats_vs_acs}.csv
    sensitivity  <out>/summaries/*.csv and <out>/analysis/ (as ``sensitivity plot``)
    c2           <out>/eval/<label>_summary.csv
    knnref       <out>/knnref/<cond>_summary.csv

so ``python -m eval.pair_judge --base <out>/eval --arm dknn=dknn --arm
k12=knnref:12,250,20`` reads a re-judged c2/knnref root unchanged.

Column names are kept.  Under C2-eval ``t_fire`` holds the convergence time
t_c, ``success``/``J`` (and the sensitivity ``t_fire_seconds`` /
``restricted_time_seconds``) follow it, and each row also carries
``criterion_id``, ``t_detect`` and ``stamp_bound``; trajectory statistics such
as ``phi_ss`` or ``min_pair`` are kept as stored.  ``main_c2_v1`` reproduces the
stored tables byte for byte.  ``<out>/rejudge_manifest.json`` records the
criterion, sources, episode counts and git HEAD; an existing file below
``<out>`` is replaced only when that manifest says the same lane wrote it, and
``<out>`` may not be a bundle or lie in a bundle's summaries/ or analysis/.

    python -m eval rejudge population --source <bundle>/population --out <dir>
    python -m eval rejudge c2 --source <bundle>/c2_confirm --label dknn --out <dir>
    python -m eval rejudge knnref --source test_results/knnref_r1 --out <dir>
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from eval.artifacts import atomic_write_json, load_episode
from eval.protocol import (CRITERIA, DEFAULT_EVAL_CRITERION, MAIN_C2_V1_ID,
                           criterion_metadata, judge_episode)
from eval.run_support import write_csv_atomic
from utils.paths import repo_root


SCHEMA_VERSION = "rejudge-1.0"
MANIFEST_NAME = "rejudge_manifest.json"
LANES = ("population", "sensitivity", "c2", "knnref")
C2_SUITES = ("c2_confirm", "c2_dev")
# The tables eval.sensitivity.analysis.write_analysis writes besides its plots.
ANALYSIS_TABLES = ("aggregate", "paired_vs_acs", "dominance",
                   "overall_dominance")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _git_head() -> Dict[str, Any]:
    def run(*args):
        return subprocess.check_output(("git",) + args, cwd=repo_root(),
                                       text=True, stderr=subprocess.DEVNULL)
    try:
        return {"git_head": run("rev-parse", "HEAD").strip(),
                "git_dirty": bool(run("status", "--porcelain",
                                      "--untracked-files=no").strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"git_head": None, "git_dirty": None}


def _rejudged(row: Mapping[str, Any], series: Sequence[np.ndarray],
              criterion: str) -> Dict[str, Any]:
    """Return ``row`` with its outcome judged under ``criterion``.

    ``row`` already passed the V1 check, so a main_c2_v1 row comes back as is.
    ``series`` is ``(phi, s_ent, n_comp_r0, reward)`` exactly as the lane's
    own V1 judge read them.
    """
    item = dict(row)
    if criterion == MAIN_C2_V1_ID:
        return item
    judgment = judge_episode(criterion, *series)
    item.update({
        "t_fire": int(judgment["t_fire"]),
        "success": int(judgment["success"]),
        "J": float(judgment["J"]),
    })
    item.update({
        "criterion_id": criterion,
        "t_detect": int(judgment["t_detect"]),
        "stamp_bound": str(judgment["stamp_bound"]),
    })
    return item


def _bundle(source: os.PathLike, suites: Sequence[str]) -> Tuple[Path, Dict[str, Any]]:
    supplied = Path(source).expanduser().resolve()
    root = supplied.parent if supplied.name == "manifest.json" else supplied
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no bundle manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("suite") not in suites:
        raise ValueError(f"expected a {'/'.join(suites)} bundle, got suite "
                         f"{manifest.get('suite')!r}: {root}")
    if manifest.get("status") != "completed":
        raise ValueError(
            f"bundle status is {manifest.get('status')!r}, not 'completed': {root}")
    return root, manifest


def _prepare_output(out: os.PathLike, criterion: str,
                    targets: Mapping[str, str]) -> Tuple[Path, Dict[str, Any]]:
    """Resolve ``out`` and refuse anything that could replace stored data.

    ``targets`` maps each output path (relative to ``out``) to the manifest
    entry that writes it.  An existing target may only be replaced by the
    entry that the root's manifest says wrote it.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"unknown C2 criterion: {criterion!r}")
    out = Path(out).expanduser().resolve()
    for directory in (out,) + tuple(out.parents):
        if (directory.name in ("summaries", "analysis")
                and (directory.parent / "manifest.json").is_file()):
            raise ValueError(f"--out {out} lies inside the bundle directory "
                             f"{directory}; choose a separate output root")
    if (out / "manifest.json").exists():
        raise ValueError(f"--out {out} is a bundle root; choose a separate "
                         f"output root")
    path = out / MANIFEST_NAME
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        found = record.get("criterion", {}).get("id")
        if found != criterion:
            raise ValueError(f"{out} holds {found} re-judged outputs; use "
                             f"another --out for {criterion}")
    else:
        record = {"schema_version": SCHEMA_VERSION,
                  "criterion": criterion_metadata(criterion),
                  "protocol_id": MAIN_C2_V1_ID, "entries": {}}
    owners = {output: name for name, entry in record["entries"].items()
              for output in entry["outputs"]}
    for target, entry in targets.items():
        if (out / target).exists() and owners.get(target) != entry:
            raise ValueError(f"refusing to replace {out / target}: "
                             f"{MANIFEST_NAME} does not record it as written "
                             f"by {entry}")
    return out, record


def _record(out: Path, record: Dict[str, Any],
            entries: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    provenance = _git_head()
    for name, entry in entries.items():
        record["entries"][name] = {**entry, **provenance}
    atomic_write_json(out / MANIFEST_NAME, record)
    return {"out": str(out), "manifest": str(out / MANIFEST_NAME),
            "criterion": record["criterion"]["id"],
            "entries": {name: record["entries"][name] for name in entries}}


def _counts(v1_rows: Sequence[Mapping[str, Any]],
            rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    return {"episode_count": len(rows),
            "success_count": sum(int(row["success"]) for row in rows),
            "main_c2_v1_success_count": sum(int(row["success"])
                                            for row in v1_rows)}


# ----------------------------------------------------------- population
def rejudge_population(source: os.PathLike, out: os.PathLike,
                       criterion: str = DEFAULT_EVAL_CRITERION) -> Dict[str, Any]:
    """Re-judge a population bundle into ``<out>/summaries``.

    Every episode passes :func:`eval.population.validate_population_episode`
    and the bundle's stored summaries are checked against the validated V1 rows
    before :func:`eval.population.summarize` writes the re-judged ones.
    """
    from eval import population

    bundle, manifest = _bundle(source, (population.SUITE_ID,))
    outputs = [path.as_posix() for path in population.SUMMARY_PATHS]
    out, record = _prepare_output(
        out, criterion, {name: "population" for name in outputs})
    spec = manifest["spec"]
    checkpoint_id = manifest["checkpoint"]["id"]
    v1_rows, rows, initial_hashes = [], [], {}
    # Mirrors eval.population.validate_bundle (non-deep).
    for n_agents in spec["num_agents"]:
        for policy in spec["policies"]:
            for seed in spec["seeds"]:
                path = population._episode_path(
                    bundle, checkpoint_id, int(n_agents), policy, int(seed))
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                expected = {
                    "run_id": manifest["run_id"], "suite": population.SUITE_ID,
                    "protocol_id": population.PROTOCOL_ID,
                    "fingerprint": manifest["fingerprint"],
                    "checkpoint_id": checkpoint_id,
                    "checkpoint_hash": manifest["checkpoint"]["package_sha256"],
                    "num_agents": int(n_agents), "bound": float(spec["bound"]),
                    "seed": int(seed),
                    "action_seed": population.derive_action_seed(
                        int(seed), int(n_agents)),
                    "policy": policy, "horizon": int(spec["horizon"]),
                    "backend": spec["backend"],
                    "batch_size": int(spec["batch_size"]),
                    "config_sha256": spec[
                        "effective_config_sha256_by_num_agents"][str(int(n_agents))],
                    "dt": float(spec["dt"]), "speed": float(spec["speed"]),
                    "r0": float(spec["r0"]), "rho": float(spec["rho"]),
                }
                view = load_episode(path)
                summary = population.validate_population_episode(view, expected)
                state_hash = population._state_hash(
                    np.asarray(view["agent_states"])[0])
                key = (int(n_agents), int(seed))
                if key in initial_hashes and initial_hashes[key] != state_hash:
                    raise ValueError(
                        f"initial state mismatch across policies for {key}")
                initial_hashes[key] = state_hash
                summary["path"] = path.relative_to(bundle).as_posix()
                v1_rows.append(summary)
                rows.append(_rejudged(summary, (
                    view["phi"], view["s_ent"], view["n_comp_r0"],
                    view["reward"]), criterion))
    population._verify_summary_files(v1_rows, bundle)
    population.summarize(rows, out)
    return _record(out, record, {"population": {
        "lane": "population", "source": str(bundle),
        "source_run_id": manifest["run_id"], **_counts(v1_rows, rows),
        "outputs": outputs}})


# ---------------------------------------------------------- sensitivity
def rejudge_sensitivity(source: os.PathLike, out: os.PathLike,
                        criterion: str = DEFAULT_EVAL_CRITERION) -> Dict[str, Any]:
    """Re-judge a sensitivity bundle into ``<out>/summaries`` and ``<out>/analysis``.

    Every episode passes :func:`eval.sensitivity.runner.validate_sensitivity_episode`
    and the stored summaries are verified against the validated V1 rows.  Only
    the outcome columns change: ``phi_ss`` / ``sigma_p_ss`` keep the stored
    last-300-sample medians.
    """
    import pandas as pd

    from eval.sensitivity import analysis, runner

    bundle, manifest = _bundle(source, (runner.SUITE_ID,))
    outputs = ([f"summaries/{name}"
                for name in analysis.SUMMARY_FILENAMES.values()]
               + [f"analysis/{name}.csv" for name in ANALYSIS_TABLES]
               + [f"analysis/{name}" for name in analysis.PLOT_FILENAMES])
    out, record = _prepare_output(
        out, criterion, {name: "sensitivity" for name in outputs})
    spec = manifest["spec"]
    resolved = spec["config"]
    v1_rows, rows, initial_hashes = [], [], {}
    # Mirrors eval.sensitivity.runner.validate_sensitivity_bundle.
    for raw_setting in resolved["settings"]:
        setting = runner._setting_from_manifest(raw_setting)
        for policy in resolved["policies"]:
            for seed_value in resolved["seeds"]:
                seed = int(seed_value)
                job = {
                    "run_id": manifest["run_id"],
                    "fingerprint": manifest["fingerprint"],
                    "checkpoint_id": manifest["checkpoint"]["id"],
                    "checkpoint_hash": manifest["checkpoint"]["package_sha256"],
                    "horizon": int(resolved["macro_steps"]),
                    "policy_interval_seconds": float(
                        resolved["policy_interval_seconds"]),
                    "device": spec["backend"],
                    "batch_size": int(spec["batch_size"]),
                }
                expected = runner._expected_meta(
                    job, setting, policy, seed,
                    spec["effective_config_sha256_by_setting"][setting.setting_id])
                path = runner.episode_path(bundle, setting.setting_id, policy, seed)
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                summary, initial_hash = runner.validate_sensitivity_episode(
                    path, expected)
                key = (setting.setting_id, seed)
                if key in initial_hashes and initial_hashes[key] != initial_hash:
                    raise ValueError(
                        f"initial state mismatch across policies for {key}")
                initial_hashes[key] = initial_hash
                summary["path"] = path.relative_to(bundle).as_posix()
                v1_rows.append(summary)
                payload, _ = runner._load_sparse(path)
                item = _rejudged(summary, (
                    payload["phi"], payload["s_ent"], payload["n_comp_r0"],
                    payload["reward"]), criterion)
                if criterion != MAIN_C2_V1_ID:
                    interval = float(summary["policy_interval_seconds"])
                    t_fire = int(item["t_fire"])
                    item["t_fire_seconds"] = (float(t_fire * interval)
                                              if t_fire >= 0 else float("nan"))
                    item["restricted_time_seconds"] = float(
                        t_fire * interval if t_fire >= 0
                        else (int(summary["horizon"]) + 1) * interval)
                rows.append(item)
    if int(manifest.get("episode_count", -1)) != len(rows):
        raise ValueError("sensitivity manifest episode count mismatch")
    analysis.verify_summary_tables(v1_rows, bundle)
    analysis.write_summary_tables(rows, out)
    # Read back like ``sensitivity plot --run <bundle>`` reads its own table.
    analysis.write_analysis(pd.read_csv(out / "summaries" / "episodes.csv"),
                            output_dir=out / "analysis")
    return _record(out, record, {"sensitivity": {
        "lane": "sensitivity", "source": str(bundle),
        "source_run_id": manifest["run_id"], **_counts(v1_rows, rows),
        "outputs": outputs}})


# ------------------------------------------------------- c2 and knnref
def _read_summary(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def _same_cell(text: str, value: Any) -> bool:
    """Compare one stored CSV cell with the value a V1 judge recomputed."""
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return text == ""
    try:
        return float(text) == float(value)
    except (TypeError, ValueError):
        return text == str(value)


def _require_stored(stored: Mapping[str, str], judged: Mapping[str, Any],
                    path: Path, summary: Path) -> None:
    for name, value in judged.items():
        if name not in stored:
            raise ValueError(f"{summary} has no {name} column")
        if not _same_cell(stored[name], value):
            raise ValueError(
                f"re-judged main C2 {name}={value!r} disagrees with the stored "
                f"summary row {stored[name]!r} in {summary}: {path}")


def _series(path: Path) -> Tuple[np.ndarray, ...]:
    with np.load(path) as archive:
        return tuple(np.asarray(archive[name])
                     for name in ("phi", "s_ent", "n_comp_r0", "reward"))


def _name(value: str, what: str) -> str:
    if not NAME_PATTERN.fullmatch(str(value)):
        raise ValueError(f"{what} must contain only letters, digits, dot, "
                         f"underscore and hyphen: {value!r}")
    return str(value)


def rejudge_c2(source: os.PathLike, out: os.PathLike,
               criterion: str = DEFAULT_EVAL_CRITERION, *,
               label: Optional[str] = None,
               seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Re-judge a C2 lane bundle into ``<out>/eval/<label>_summary.csv``.

    Each stored summary row is recomputed with :func:`eval.eval_c2.judge_npz`
    and must equal the stored row.  ``label`` renames the output of a
    one-candidate bundle (the r1 staging copies are ``dknn`` / ``fullnn``);
    ``seeds`` restricts the rows, for spot checks.
    """
    from eval.c2_suite import _label
    from eval.eval_c2 import judge_npz

    bundle, manifest = _bundle(source, C2_SUITES)
    lane_labels = [_label(item, manifest["run_id"])
                   for item in manifest["checkpoints"]]
    if label is not None and len(lane_labels) != 1:
        raise ValueError(f"--label names one output, but {bundle} holds "
                         f"{len(lane_labels)} candidates")
    names = {lane_label: _name(label if label is not None else lane_label,
                               "label")
             for lane_label in lane_labels}
    out, record = _prepare_output(out, criterion, {
        f"eval/{name}_summary.csv": f"eval/{name}" for name in names.values()})
    wanted = None if seeds is None else {int(seed) for seed in seeds}

    tables, entries = {}, {}
    for lane_label, name in names.items():
        summary = bundle / "summaries" / f"{lane_label}_summary.csv"
        header, stored_rows = _read_summary(summary)
        v1_rows, rows = [], []
        for stored in stored_rows:
            if wanted is not None and int(stored["seed"]) not in wanted:
                continue
            path = bundle / stored["path"]
            judged = judge_npz(path)
            _require_stored(stored, judged, path, summary)
            row = {column: judged[column] if column in judged else stored[column]
                   for column in header}
            v1_rows.append(row)
            rows.append(_rejudged(row, _series(path), criterion))
        if not rows:
            raise ValueError(f"no rows selected from {summary}")
        output = f"eval/{name}_summary.csv"
        tables[output] = rows
        entries[f"eval/{name}"] = {
            "lane": "c2", "source": str(bundle),
            "source_summary": str(summary), **_counts(v1_rows, rows),
            "outputs": [output]}
    for output, rows in tables.items():
        write_csv_atomic(out / output, rows)
    return _record(out, record, entries)


def rejudge_knnref(source: os.PathLike, out: os.PathLike,
                   criterion: str = DEFAULT_EVAL_CRITERION, *,
                   conditions: Optional[Sequence[str]] = None,
                   seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Re-judge nearest-k references into ``<out>/knnref/<cond>_summary.csv``.

    ``source`` is a run_knn_refs output directory holding ``<cond>/*.npz`` and
    ``<cond>_summary.csv``; every condition with both is taken unless
    ``conditions`` names some.  Each episode is recomputed with
    :func:`eval.run_knn_refs.judge_npz` and must equal its stored row, and the
    stored seeds must be exactly the episodes on disk.
    """
    from eval.run_knn_refs import judge_npz

    root = Path(source).expanduser().resolve()
    if conditions is None:
        conditions = sorted(
            path.name[:-len("_summary.csv")]
            for path in root.glob("*_summary.csv")
            if (root / path.name[:-len("_summary.csv")]).is_dir())
    conditions = [_name(cond, "condition") for cond in conditions]
    if not conditions:
        raise ValueError(f"no <cond>_summary.csv with its episode directory "
                         f"under {root}")
    out, record = _prepare_output(out, criterion, {
        f"knnref/{cond}_summary.csv": f"knnref/{cond}" for cond in conditions})
    wanted = None if seeds is None else {int(seed) for seed in seeds}

    tables, entries = {}, {}
    for cond in conditions:
        summary = root / f"{cond}_summary.csv"
        _, stored_rows = _read_summary(summary)
        stored_by_seed = {int(row["seed"]): row for row in stored_rows}
        if len(stored_by_seed) != len(stored_rows):
            raise ValueError(f"duplicate seeds in {summary}")
        paths = sorted((root / cond).glob("*.npz"))
        if wanted is not None:
            # run_knn_refs names episodes ..._s<seed>.npz; the stored row
            # comparison below still checks the seed recorded inside.
            paths = [path for path in paths
                     if int(path.stem.rsplit("_s", 1)[1]) in wanted]
        judged_rows = [judge_npz(str(path)) for path in paths]
        if wanted is None and sorted(
                int(row["seed"]) for row in judged_rows) != sorted(stored_by_seed):
            raise ValueError(f"{summary} seeds differ from the episodes in "
                             f"{root / cond}")
        v1_rows, rows = [], []
        for path, judged in zip(paths, judged_rows):
            stored = stored_by_seed.get(int(judged["seed"]))
            if stored is None:
                raise ValueError(f"{path} has no row in {summary}")
            _require_stored(stored, judged, path, summary)
            v1_rows.append(judged)
            rows.append(_rejudged(judged, _series(path), criterion))
        if not rows:
            raise ValueError(f"no rows selected from {summary}")
        # run_knn_refs writes the summary sorted by seed.
        order = np.argsort([int(row["seed"]) for row in rows], kind="stable")
        output = f"knnref/{cond}_summary.csv"
        tables[output] = [rows[index] for index in order]
        entries[f"knnref/{cond}"] = {
            "lane": "knnref", "source": str(root / cond),
            "source_summary": str(summary), **_counts(v1_rows, rows),
            "outputs": [output]}
    for output, rows in tables.items():
        write_csv_atomic(out / output, rows)
    return _record(out, record, entries)


def rejudge(lane: str, source: os.PathLike, out: os.PathLike,
            criterion: str = DEFAULT_EVAL_CRITERION, *,
            label: Optional[str] = None,
            conditions: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Dispatch ``python -m eval rejudge`` to the lane's function."""
    if label is not None and lane != "c2":
        raise ValueError("--label applies to the c2 lane only")
    if conditions is not None and lane != "knnref":
        raise ValueError("--conditions applies to the knnref lane only")
    if lane == "population":
        return rejudge_population(source, out, criterion)
    if lane == "sensitivity":
        return rejudge_sensitivity(source, out, criterion)
    if lane == "c2":
        return rejudge_c2(source, out, criterion, label=label)
    if lane == "knnref":
        return rejudge_knnref(source, out, criterion, conditions=conditions)
    raise ValueError(f"unknown lane {lane!r}; expected one of {LANES}")


__all__ = [
    "LANES",
    "MANIFEST_NAME",
    "SCHEMA_VERSION",
    "rejudge",
    "rejudge_c2",
    "rejudge_knnref",
    "rejudge_population",
    "rejudge_sensitivity",
]
