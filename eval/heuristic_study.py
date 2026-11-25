"""Reproducible validation-grid search and frozen held-out heuristic study."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd

from eval.artifacts import atomic_open, atomic_save_npz, atomic_write_json
from eval.heuristic_study_analysis import select, summarize, paired_vs_fc, statistical_fallacy_scan
from eval.heuristic_sweep_engine import run_batch
from utils.paths import repo_path

ROOT = Path(repo_path())
DEFAULT_OUTPUT = ROOT / "artifacts/heuristic_study_20261103"
SOURCE_ZIP = Path("/home/chohanse/Downloads/Neighbor_Selection_RL___Scientifics_Reports_Nature (1).zip")
ENVIRONMENT = {"n_agents": 20, "initial_position_bound": 250.0, "max_steps": 6000}


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean_json(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def save_csv(frame, path):
    with atomic_open(path, "w") as handle:
        frame.to_csv(handle, index=False)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arm(policy, parameter=None, value=None, **extra):
    parameters = {} if parameter is None else {parameter: value}
    token = str(value).replace(".", "p") if parameter is not None else ""
    return {"arm_id": policy + ("_" + token if token else ""),
            "policy": policy, "parameters": parameters, **extra}


def coarse_grid():
    specs = [arm("fc"), arm("voronoi")]
    for name in ("nearest", "farthest", "highest_degree"):
        specs.extend(arm(name, "beta" if name == "highest_degree" else "k", k)
                     for k in range(1, 20))
    specs.extend(arm("random", "selection_probability", round(p / 20, 2)) for p in range(21))
    radii = list(range(5, 251, 5)) + list(range(275, 501, 25)) + [600, 800, 1000]
    specs.extend(arm("distance", "radius_m", float(radius)) for radius in radii)
    sectors = list(range(1, 65)) + [80, 96, 128, 192, 256]
    specs.extend(arm("mfnn", "k", count + 1) for count in sectors)
    return assign_aliases(specs)


def assign_aliases(specs):
    for spec in specs:
        p, params = spec["policy"], spec["parameters"]
        target = None
        if p == "highest_degree":
            target = "fc" if params["beta"] == 19 else f"nearest_{params['beta']}"
        elif p in ("nearest", "farthest") and params["k"] == 19:
            target = "fc"
        elif p == "random" and params["selection_probability"] == 1:
            target = "fc"
        elif p == "mfnn" and params["k"] == 2:
            target = "nearest_1"
        spec["alias_of"] = target or ""
    return specs


def source_identity():
    files = ["eval/heuristic_study.py", "eval/heuristic_sweep_engine.py",
             "eval/heuristic_study_analysis.py", "eval/heuristic_policies.py",
             "eval/common.py", "eval/protocol.py", "envs/env.py", "baselines.py",
             "legacy/baselines_extra.py"]
    return {"zip_path": str(SOURCE_ZIP), "zip_sha256": sha_file(SOURCE_ZIP),
            "main_tex_sha256": hashlib.sha256(zipfile.ZipFile(SOURCE_ZIP).read("main.tex")).hexdigest(),
            "source_sha256": {p: sha_file(ROOT / p) for p in files}}


def plan(output):
    path = output / "study_plan.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result["source_identity"] != source_identity():
            raise ValueError("study source changed since plan was frozen")
        return result
    result = {
        "schema_version": "heuristic-parameter-study-1.0", "source_identity": source_identity(),
        "environment": ENVIRONMENT, "policy_seed": 42,
        "validation_seeds": list(range(1000, 1100)), "final_seeds": list(range(1500, 2000)),
        "criterion": {"id": "c2_eval_w100_start", "phi_goal": .98,
                      "alignment_samples": 50, "stability_samples": 100,
                      "spatial_relative_band": .05, "proximity": "distance <= 60m",
                      "stamp": "window onset, bounded by continuous phi-run onset"},
        "selection": "maximize observed validation success; separately minimize median tc,E1,E2 among max-success arms",
        "coarse_grid": coarse_grid(),
        "refinement_rule": "for each validation-selected radius/p representative: +/-5m at1m, +/-0.05p at0.01; exclude existing points; same validation seeds only",
        "boundary_rule": "if selected MFNN sector count is largest declared count, extend512,1024 once; report all results and grid-limited optimum",
        "final_rule": "freeze selections before tuned heldout runs; evaluate distinct representatives and defaults on500 paired unseen seeds",
        "alias_rule": "highest(beta)=nearest(beta); nearest19=farthest19=random1=FC; MFNN1sector=nearest1; aliases reuse identical trajectories explicitly",
        "metric_rule": "success rate and Wilson95 on all runs; tc/E1/E2 median/IQR on successes; paired differences on co-successes; errors never failures",
        "multiple_testing": "Holm over all final arm/metric Wilcoxon tests; separate Holm over McNemar tests",
        "scope": "nominal N20,L250 only; no global continuous-parameter or swarm-size optimum claim",
    }
    result["plan_sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    atomic_write_json(path, result)
    return result


def _worker(job):
    spec, split = job["spec"], job["split"]
    directory = Path(job["output"]) / split
    stem = directory / "arms" / spec["arm_id"]
    csv_path, meta_path = stem.with_suffix(".csv"), stem.with_suffix(".json")
    if csv_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text())
        if metadata.get("plan_sha256") != job["fingerprint"] or metadata.get("seeds") != job["seeds"]:
            raise ValueError("cached arm identity differs")
        frame = pd.read_csv(csv_path)
        if len(frame) != len(job["seeds"]) or set(frame.seed) != set(job["seeds"]):
            raise ValueError("cached arm is incomplete")
        return {"arm_id": spec["arm_id"], "rows": len(frame), "cached": True}
    start = time.monotonic()
    actual = {key: spec[key] for key in ("arm_id", "policy", "parameters")}
    rows = run_batch([actual], job["seeds"], policy_seed=42,
                     environment=ENVIRONMENT, batch_size=job["batch_size"], return_series=True)
    series = [row.pop("_series") for row in rows]
    for row in rows:
        # Record requested parameters for tuning and resolved parameters separately.
        resolved = row.pop("parameters")
        row.update(parameters_json=json.dumps(spec["parameters"], sort_keys=True, separators=(",", ":")),
                   resolved_parameters_json=json.dumps(resolved, sort_keys=True),
                   split=split, alias_of="", computed_arm_id=spec["arm_id"],
                   run_kind="full_horizon")
    frame = pd.DataFrame(rows)
    data = {key: np.stack([entry[key] for entry in series]) for key in series[0]}
    data["seeds"] = np.asarray(job["seeds"], dtype=np.int64)
    data["meta"] = np.asarray(json.dumps({"arm": spec, "plan_sha256": job["fingerprint"], "split": split}))
    atomic_save_npz(directory / "series" / (spec["arm_id"] + ".npz"), data)
    save_csv(frame, csv_path)
    atomic_write_json(meta_path, {"plan_sha256": job["fingerprint"], "seeds": job["seeds"],
                                 "elapsed_seconds": time.monotonic() - start,
                                 "rows": len(frame), "csv_sha256": sha_file(csv_path)})
    return {"arm_id": spec["arm_id"], "rows": len(frame), "cached": False,
            "elapsed_seconds": time.monotonic() - start}


def evaluate(specs, split, output, study_plan, workers, batch_size):
    lookup = {s["arm_id"]: s for s in specs}
    # Aliases may refer to arms outside the final display set; include computation dependencies.
    universe = {s["arm_id"]: s for s in study_plan["coarse_grid"] + specs}
    compute = {}
    for spec in specs:
        target = spec.get("alias_of") or spec["arm_id"]
        compute[target] = universe[target]
    seeds = study_plan["validation_seeds" if split == "validation" else "final_seeds"]
    jobs = [{"spec": spec, "split": split, "output": str(output), "seeds": seeds,
             "fingerprint": study_plan["plan_sha256"], "batch_size": batch_size}
            for spec in compute.values()]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
        futures = {executor.submit(_worker, job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(f"{split} [{i}/{len(jobs)}] {result}", flush=True)
            atomic_write_json(output / (split + "_progress.json"),
                              {"finished_arms": i, "phase_arms": len(jobs), "last": result})
    tables = []
    for spec in specs:
        target = spec.get("alias_of") or spec["arm_id"]
        frame = pd.read_csv(output / split / "arms" / (target + ".csv"))
        frame["arm_id"] = spec["arm_id"]
        frame["policy"] = spec["policy"]
        frame["parameters_json"] = json.dumps(spec["parameters"], sort_keys=True, separators=(",", ":"))
        frame["alias_of"] = spec.get("alias_of", "")
        frame["computed_arm_id"] = target
        if spec.get("alias_of"):
            frame["implementation_id"] = "algebraic_alias_" + spec["policy"]
        tables.append(frame)
    rows = pd.concat(tables, ignore_index=True)
    save_csv(rows, output / split / "episodes.csv")
    save_csv(summarize(rows), output / split / "summary.csv")
    return rows


def refined_specs(selection, existing):
    by_id = {spec["arm_id"]: spec for spec in existing}
    additions = {}
    for name in ("random", "distance"):
        family = selection["families"][name]
        for candidate in set(family["representatives"].values()) - {None}:
            spec = by_id[candidate]
            key = "selection_probability" if name == "random" else "radius_m"
            center = spec["parameters"][key]
            if name == "random":
                values = [round(i / 100, 2) for i in range(max(0, round(center * 100) - 5), min(100, round(center * 100) + 5) + 1)]
            else:
                values = [float(i) for i in range(max(1, round(center) - 5), round(center) + 6)]
            for value in values:
                new = arm(name, key, value)
                # Numeric equality, not decimal formatting, determines existing arms.
                if not any(s["policy"] == name and s["parameters"] == new["parameters"] for s in existing):
                    additions[new["arm_id"]] = new
    family = selection["families"]["mfnn"]
    if any(by_id[key]["parameters"]["k"] == 257 for key in family["representatives"].values() if key):
        for sectors in (512, 1024):
            new = arm("mfnn", "k", sectors + 1)
            additions[new["arm_id"]] = new
    return assign_aliases(list(additions.values()))


def final_specs(selection, existing):
    by_id = {s["arm_id"]: s for s in existing}
    selected = {"fc", "voronoi", "nearest_12", "farthest_12", "highest_degree_12", "random_0p5", "distance_60p0", "mfnn_13"}
    for family in selection["families"].values():
        selected.update(value for value in family["representatives"].values() if value)
    return [dict(by_id[key]) for key in sorted(selected)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "validation", "final", "analysis"))
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1:
        raise ValueError("workers and batch-size must be positive")
    output = args.outdir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    study_plan = plan(output)
    specs = study_plan["coarse_grid"]
    if args.phase == "plan":
        print(json.dumps({"declared_arms": len(specs), "unique_compute_arms": sum(not s["alias_of"] for s in specs),
                          "validation_seeds": len(study_plan["validation_seeds"]),
                          "final_seeds": len(study_plan["final_seeds"]), "plan_sha256": study_plan["plan_sha256"]}, indent=2))
    elif args.phase == "validation":
        rows = evaluate(specs, "validation", output, study_plan, args.workers, args.batch_size)
        coarse_selection = select(rows)
        atomic_write_json(output / "coarse_selection.json", coarse_selection)
        more = refined_specs(coarse_selection, specs)
        atomic_write_json(output / "refined_specs.json", more)
        specs += more
        if more:
            rows = evaluate(specs, "validation", output, study_plan, args.workers, args.batch_size)
        selection = select(rows)
        chosen = final_specs(selection, specs)
        selection["final_specs"] = chosen
        selection["selection_frozen_unix"] = time.time()
        atomic_write_json(output / "frozen_selection.json", selection)
        print("Selection frozen. Final arms:", len(chosen), flush=True)
    elif args.phase == "final":
        selection = json.loads((output / "frozen_selection.json").read_text())
        rows = evaluate(selection["final_specs"], "final", output, study_plan, args.workers, args.batch_size)
        atomic_write_json(output / "final" / "completion.json", {"completed_unix": time.time(), "rows": len(rows),
                          "selection_sha256": sha_file(output / "frozen_selection.json"),
                          "selection_frozen_before_final": True})
    else:
        rows = pd.read_csv(output / "final" / "episodes.csv")
        summary = summarize(rows)
        paired = paired_vs_fc(rows, n_bootstrap=10000)
        save_csv(summary, output / "final" / "summary.csv")
        save_csv(paired, output / "final" / "paired_vs_fc.csv")
        atomic_write_json(output / "statistical_checks.json", clean_json(statistical_fallacy_scan(selection_frozen_before_final=True)))
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
