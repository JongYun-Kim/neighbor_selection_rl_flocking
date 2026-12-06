"""CPU comparison of local heuristic adapters under the supplied manuscript.

Run ``python -m eval.heuristics --help``. Historical collection summaries are
not consumed: every episode is judged from its trajectory using current C2.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

from eval.artifacts import atomic_open, atomic_write_json
from eval.common import build_config, rollout, save_run
from eval.heuristic_policies import POLICY_NAMES, create_policy
from eval.protocol import C2_EVAL_ID, criterion_metadata, judge_episode
from eval.stats import wilson
from utils.paths import repo_path


SCHEMA = "heuristic-comparison-1.0"
DEFAULT_CONFIG = Path(repo_path("eval", "heuristic_configs", "manuscript_nominal.json"))
DEFAULT_OUTPUT = Path(repo_path("artifacts", "heuristic_comparison", "nominal"))
ROOT = Path(repo_path())
METRICS = ("tc_seconds", "E1", "E2")


def parse_seeds(value):
    """Inclusive ranges and comma lists; reject duplicates rather than reweight."""
    result = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            raise ValueError("seed list contains an empty token")
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2:
                raise ValueError("seed ranges must look like 1500-1999")
            start, stop = map(int, parts)
            if stop < start:
                raise ValueError("seed range is reversed")
            result.extend(range(start, stop + 1))
        else:
            result.append(int(token))
    if not result or min(result) < 0 or max(result) >= 2**32:
        raise ValueError("seeds must be integers in [0, 2**32)")
    if len(set(result)) != len(result):
        raise ValueError("duplicate seeds would bias the comparison")
    return result


def _positive_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"schema_version", "manuscript_path", "environment", "seeds",
                "policy_seed", "policies"}
    if set(data) != expected or data["schema_version"] != SCHEMA:
        raise ValueError(f"config must use {SCHEMA} and keys {sorted(expected)}")
    env = data["environment"]
    if set(env) != {"n_agents", "initial_position_bound", "max_steps"}:
        raise ValueError("unexpected environment keys")
    if _positive_int(env["n_agents"], "n_agents") < 2:
        raise ValueError("n_agents must be >= 2")
    _positive_int(env["max_steps"], "max_steps")
    bound = env["initial_position_bound"]
    if isinstance(bound, bool) or not isinstance(bound, (int, float)) or not np.isfinite(bound) or bound <= 0:
        raise ValueError("initial_position_bound must be positive and finite")
    if isinstance(data["policy_seed"], bool) or not isinstance(data["policy_seed"], int) or not 0 <= data["policy_seed"] < 2**32:
        raise ValueError("policy_seed must be an integer in [0, 2**32)")
    policies = data["policies"]
    if not isinstance(policies, dict) or not policies or set(policies) - set(POLICY_NAMES):
        raise ValueError(f"policies must be a nonempty subset of {POLICY_NAMES}")
    if "fc" not in policies or any(not isinstance(p, dict) for p in policies.values()):
        raise ValueError("policies must include fc and each parameter set must be an object")
    parse_seeds(data["seeds"])
    return data


def manuscript_config(environment):
    cfg = build_config(environment["n_agents"], environment["max_steps"],
                       environment["initial_position_bound"])
    # Pin the paper setting even if unrelated repository defaults later change.
    for key, value in dict(speed=15.0, max_turn_rate=8/15, beta=1/3,
                           lam=5.0, sig=1.0, k1=1.0, k2=3.0, r0=60.0,
                           rho=1.0).items():
        setattr(cfg.control, key, value)
    for key, value in dict(dt=0.1, comm_range=None, periodic_boundary=False,
                           task_type="acs", action_type="binary_vector",
                           continuous_action=False, apply_to_heading_only=False,
                           observation_type="ego_centric", use_rotated_ego_obs=True,
                           obs_position_scale="legacy", is_training=False,
                           reward_mode="legacy", termination_mode="legacy",
                           use_fixed_episode_length=True, evaluation_diagnostics=True,
                           expose_aux_target=False, expose_global_stats=False).items():
        setattr(cfg.env, key, value)
    return cfg


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_identity(path):
    files = ["eval/heuristics.py", "eval/heuristic_policies.py", "eval/common.py",
             "eval/protocol.py", "eval/stats.py", "eval/artifacts.py", "baselines.py",
             "legacy/baselines_extra.py", "envs/env.py", "dynamic_k_nn.py",
             "utils/utils.py", "envs/default_env_config.yaml"]
    identity = {"manuscript_path": None, "manuscript_sha256": None,
                "main_tex_sha256": None,
                "code_sha256": {name: _sha(ROOT / name) for name in files},
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    if path is not None:  # null: run without pinning a manuscript archive
        manuscript = Path(path).expanduser().resolve()
        with zipfile.ZipFile(manuscript) as archive:
            main = archive.read("main.tex")
        identity.update(manuscript_path=str(manuscript),
                        manuscript_sha256=_sha(manuscript),
                        main_tex_sha256=hashlib.sha256(main).hexdigest())
    return identity


def _plain_json(value):
    """Strict JSON for manifests; CSV alone represents undefined metrics as NaN."""
    if isinstance(value, dict):
        return {k: _plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(v) for v in value]
    if isinstance(value, np.generic):
        return _plain_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def episode_row(name, rec, meta):
    expected = meta["max_steps"] + 1
    for key in ("phi", "s_ent", "n_comp_r0"):
        if np.asarray(rec[key]).shape != (expected,) or not np.isfinite(rec[key]).all():
            raise ValueError(f"invalid or incomplete {key} trajectory")
    if np.asarray(rec["reward"]).shape != (expected,) or not np.isfinite(rec["reward"][1:]).all():
        raise ValueError("invalid reward trajectory")
    judged = judge_episode(C2_EVAL_ID, rec["phi"], rec["s_ent"],
                           rec["n_comp_r0"], rec["reward"])
    t = int(judged["t_fire"])
    success = bool(judged["success"])
    control = np.asarray(rec["control_inputs"], dtype=np.float64)
    if control.shape != (meta["max_steps"], meta["n_agents"]) or not np.isfinite(control).all():
        raise ValueError("invalid or incomplete control trajectory")
    l1 = np.abs(control).mean(axis=1)
    l2 = np.square(control).mean(axis=1)
    stop = t if success else len(control)
    dt, speed = meta["dt"], meta["speed"]
    return {
        "policy": name, "implementation_id": meta["effective_policy"]["implementation_id"],
        "status": meta["effective_policy"]["status"],
        "seed": meta["seed"], "policy_rng_seed": meta["policy_rng_seed"],
        "criterion_id": C2_EVAL_ID, "proximity_rule": "distance <= r0",
        "success": int(success), "t_onset_step": t,
        "t_detect_step": int(judged["t_detect"]), "stamp_bound": judged["stamp_bound"],
        "tc_seconds": t * dt if success else np.nan,
        "E1": float(speed * dt * l1[:stop].sum()) if success else np.nan,
        "E2": float(dt * l2[:stop].sum()) if success else np.nan,
        "J_with_time_penalty": judged["J"],
        "E1_to_onset_or_horizon": float(speed * dt * l1[:stop].sum()),
        "E2_to_onset_or_horizon": float(dt * l2[:stop].sum()),
        "post_onset_mean_abs_u": float(l1[t:].mean()) if success and t < len(control) else np.nan,
        "post_onset_mean_u2": float(l2[t:].mean()) if success and t < len(control) else np.nan,
        "min_pair_full_m": float(np.nanmin(rec["min_pair"])),
        "min_pair_after_onset_m": float(np.nanmin(rec["min_pair"][t:])) if success else np.nan,
        "mean_selected_neighbors": float(np.nanmean(rec["deg_mean"])),
        "initial_state_sha256": meta["initial_state_sha256"],
        "steps_done": meta["steps_done"], "run_kind": meta["run_kind"],
    }


def _run_one(job):
    name, seed = job["policy"], job["seed"]
    path = Path(job["path"])
    try:
        if path.exists():
            if not job["resume"]:
                raise FileExistsError(f"raw artifact already exists: {path}")
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(str(archive["meta"]))
                if (meta.get("run_fingerprint") != job["fingerprint"]
                        or meta.get("policy") != name or meta.get("seed") != seed):
                    raise ValueError(f"cached trajectory identity differs: {path}")
                rec = {key: archive[key] for key in archive.files if key != "meta"}
            expected = job["environment"]["max_steps"]
            if meta.get("steps_done") != expected or len(rec["phi"]) != expected + 1:
                raise ValueError("cached trajectory is incomplete")
            initial_hash = hashlib.sha256(rec["agent_states"][0].tobytes()).hexdigest()
            if initial_hash != meta.get("initial_state_sha256"):
                raise ValueError("cached initial state hash differs")
            return {"row": episode_row(name, rec, meta), "cached": True}

        cfg = manuscript_config(job["environment"])
        policy_seed = int(np.random.SeedSequence(
            [job["policy_seed"], seed]).generate_state(1)[0])
        meta = dict(policy=name, policy_rng_seed=policy_seed,
                    run_fingerprint=job["fingerprint"],
                    run_kind=job["run_kind"], proximity_rule="distance <= r0")

        def factory(env):
            policy, effective = create_policy(name, env, job["parameters"], policy_seed)
            meta["effective_policy"] = effective
            return policy

        rec, positions, times, actual = rollout(
            None, cfg, seed, pos_stride=10, extra_meta=meta,
            policy_factory=factory, proximity_inclusive=True)
        actual["initial_state_sha256"] = hashlib.sha256(
            rec["agent_states"][0].tobytes()).hexdigest()
        row = episode_row(name, rec, actual)
        save_run(str(path), rec, positions, times, actual)
        return {"row": row, "cached": False}
    except Exception as error:
        # An implementation crash is never counted as a non-converged flock.
        return {"error": {"policy": name, "seed": seed,
                          "exception": type(error).__name__, "message": str(error)}}


def summarize(episodes):
    summaries, pairs = [], []
    fc = episodes[episodes.policy == "fc"].set_index("seed").sort_index()
    if fc.index.has_duplicates:
        raise ValueError("duplicate FC seeds")
    for name, rows in episodes.groupby("policy", sort=False):
        rows = rows.set_index("seed").sort_index()
        if rows.index.has_duplicates or not rows.index.equals(fc.index):
            raise ValueError(f"unpaired seeds in {name}")
        if not rows.initial_state_sha256.equals(fc.initial_state_sha256):
            raise ValueError(f"initial states differ between {name} and fc")
        successful = rows[rows.success == 1]
        lo, hi = wilson(len(successful), len(rows))
        item = {"policy": name, "implementation_id": rows.implementation_id.iloc[0],
                "status": rows.status.iloc[0], "n_runs": len(rows),
                "n_success": len(successful), "success_rate": len(successful) / len(rows),
                "success_wilson95_low": lo, "success_wilson95_high": hi,
                "criterion_id": C2_EVAL_ID, "proximity_rule": "distance <= r0",
                "run_kind": rows.run_kind.iloc[0]}
        for metric in METRICS:
            values = successful[metric]
            for label, q in (("q25", .25), ("median", .5), ("q75", .75)):
                item[f"{metric}_{label}"] = float(values.quantile(q))
        summaries.append(item)
        if name == "fc":
            continue
        worse = int(((rows.success == 0) & (fc.success == 1)).sum())
        better = int(((rows.success == 1) & (fc.success == 0)).sum())
        both = (rows.success == 1) & (fc.success == 1)
        for metric in METRICS:
            delta = (rows.loc[both, metric] - fc.loc[both, metric]).to_numpy()
            n = len(delta)
            p = np.nan
            if n >= 6:
                p = float(stats.wilcoxon(delta, alternative="two-sided").pvalue) if np.any(delta) else 1.0
            pairs.append({"policy": name, "reference": "fc", "metric": metric,
                          "n_paired_success": n,
                          "median_difference": float(np.median(delta)) if n else np.nan,
                          "q25_difference": float(np.quantile(delta, .25)) if n else np.nan,
                          "q75_difference": float(np.quantile(delta, .75)) if n else np.nan,
                          "wilcoxon_two_sided_p": p,
                          "wilcoxon_note": "raw unadjusted p" if n >= 6 else "not tested: fewer than 6 paired successes",
                          "fails_where_fc_succeeds": worse, "succeeds_where_fc_fails": better,
                          "mcnemar_exact_p": float(stats.binomtest(worse, worse + better, .5).pvalue) if worse + better else 1.0,
                          "criterion_id": C2_EVAL_ID,
                          "implementation_id": rows.implementation_id.iloc[0],
                          "status": rows.status.iloc[0], "run_kind": rows.run_kind.iloc[0]})
    pair_columns = ["policy", "reference", "metric", "n_paired_success",
                    "median_difference", "q25_difference", "q75_difference",
                    "wilcoxon_two_sided_p", "wilcoxon_note",
                    "fails_where_fc_succeeds", "succeeds_where_fc_fails",
                    "mcnemar_exact_p", "criterion_id", "implementation_id", "status", "run_kind"]
    return pd.DataFrame(summaries), pd.DataFrame(pairs, columns=pair_columns)


def _write_csv(frame, path):
    with atomic_open(Path(path), "w") as stream:
        frame.to_csv(stream, index=False)


def _plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = summary.policy.tolist()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    axes[0, 0].bar(x, summary.success_rate)
    axes[0, 0].errorbar(
        x, summary.success_rate,
        yerr=np.maximum(0, np.stack([summary.success_rate - summary.success_wilson95_low,
                                    summary.success_wilson95_high - summary.success_rate])),
        fmt="none", color="black", capsize=3)
    axes[0, 0].set(title="Success rate (Wilson 95% interval)", ylim=(0, 1.05))
    for ax, metric, title in zip(axes.flat[1:], METRICS,
                                 ("Time to convergence [s]", "Turning cost E1", "Control energy E2")):
        median = summary[f"{metric}_median"].to_numpy()
        valid = np.isfinite(median)
        ax.bar(x[valid], median[valid])
        ax.errorbar(x[valid], median[valid], yerr=np.stack([
            median[valid] - summary[f"{metric}_q25"].to_numpy()[valid],
            summary[f"{metric}_q75"].to_numpy()[valid] - median[valid]]),
            fmt="none", color="black", capsize=3)
        ax.set_title(title + " (successful runs; median / IQR)")
    for ax in axes.flat:
        ax.set_xticks(x, labels, rotation=55, ha="right")
        ax.grid(axis="y", alpha=.2)
    count = int(summary.n_runs.iloc[0])
    fig.suptitle(f"Local ACS heuristic comparison: {count} paired seeds; {C2_EVAL_ID}\n"
                 "Exploratory adapters are identified in summary.csv; small runs are validation only")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", help="inclusive ranges or commas; e.g. 0-1 or 1500-1999")
    parser.add_argument("--policies", help="comma list from configured policies; fc is included")
    parser.add_argument("--steps", type=int, help="override 6000 only for explicitly labelled smoke runs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    if args.workers < 1:
        raise ValueError("workers must be >= 1")
    if args.steps is not None:
        config["environment"]["max_steps"] = _positive_int(args.steps, "steps")
    if args.seeds is not None:
        config["seeds"] = args.seeds
    seeds = parse_seeds(config["seeds"])
    if args.policies is not None:
        names = [name.strip() for name in args.policies.split(",")]
        if len(set(names)) != len(names) or set(names) - set(config["policies"]):
            raise ValueError("policies must be unique names present in config")
        names = list(dict.fromkeys(["fc"] + names))
        config["policies"] = {name: config["policies"][name] for name in names}
    run_kind = "full_horizon" if config["environment"]["max_steps"] == 6000 else "smoke_horizon"
    source = _source_identity(config["manuscript_path"])
    # Resolve parameters before starting a large run, including --dry-run.
    from envs.env import NeighborSelectionFlockingEnv, config_to_env_input
    cfg = manuscript_config(config["environment"])
    env = NeighborSelectionFlockingEnv(config_to_env_input(cfg, seed_id=seeds[0]))
    env.seed(seeds[0])
    env.reset()
    policies = {}
    for name, params in config["policies"].items():
        _, policies[name] = create_policy(name, env, params, config["policy_seed"])
    plan = {"schema_version": SCHEMA, "config": config, "resolved_env_config": cfg.dict(),
            "criterion": {**criterion_metadata(C2_EVAL_ID), "proximity_rule": "distance <= r0"},
            "source": source, "seeds": seeds, "policies": _plain_json(policies),
            "policy_seed_rule": "SeedSequence([policy_seed, episode_seed]); fresh policy per episode",
            "run_kind": run_kind, "device": "cpu",
            "expected_episodes": len(seeds) * len(config["policies"]),
            "summary_rule": "success rate on all episodes; median/IQR of E1,E2,tc only on successes",
            "pair_rule": "identical initial-state hashes; paired differences on co-successes",
            "statistical_note": "Wilcoxon raw p-values; suppressed with fewer than 6 co-successes; no multiple-comparison adjustment"}
    canonical = json.dumps(plan, sort_keys=True, allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    plan["run_fingerprint"] = fingerprint
    if args.dry_run:
        print(json.dumps(plan, indent=2, allow_nan=False))
        return
    output = args.outdir.expanduser().resolve()
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if not args.resume:
            raise FileExistsError("output already exists; use --resume or a new --outdir")
        if old.get("run_fingerprint") != fingerprint:
            raise ValueError("resume refused: config, code, manuscript, or seeds changed")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("output is nonempty and has no manifest; choose a new --outdir")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {**plan, "state": "running", "workers": args.workers}
    atomic_write_json(manifest_path, manifest)
    jobs = [{"policy": name, "parameters": params, "seed": seed,
             "policy_seed": config["policy_seed"], "environment": config["environment"],
             "path": str(output / "raw" / name / f"seed_{seed:06d}.npz"),
             "fingerprint": fingerprint, "resume": args.resume, "run_kind": run_kind}
            for seed in seeds for name, params in config["policies"].items()]
    rows, errors = [], []
    start = time.monotonic()

    def collect(results):
        for index, result in enumerate(results, 1):
            if "error" in result:
                errors.append(result["error"])
                print(f"[{index}/{len(jobs)}] ERROR {result['error']}", flush=True)
            else:
                row = result["row"]
                rows.append(row)
                print(f"[{index}/{len(jobs)}] {row['policy']} seed={row['seed']} "
                      f"success={row['success']} tc={row['tc_seconds']:.1f}s "
                      f"E1={row['E1']:.3f} E2={row['E2']:.3f} "
                      f"{'cached' if result['cached'] else ''}", flush=True)
    try:
        if args.workers == 1:
            collect(map(_run_one, jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.workers,
                                     mp_context=mp.get_context("spawn")) as pool:
                collect(pool.map(_run_one, jobs))
        if errors:
            atomic_write_json(output / "errors.json", errors)
            _write_csv(pd.DataFrame(rows), output / "episodes.partial.csv")
            raise RuntimeError(f"{len(errors)} episode(s) crashed; excluded from scoring, see errors.json")
        episodes = pd.DataFrame(rows)
        summary, paired = summarize(episodes)
        _write_csv(episodes, output / "episodes.csv")
        _write_csv(summary, output / "summary.csv")
        _write_csv(paired, output / "paired_vs_fc.csv")
        _plot(summary, output / "comparison.png")
        for filename in ("errors.json", "episodes.partial.csv"):
            (output / filename).unlink(missing_ok=True)
        manifest.update(state="completed", completed_episodes=len(rows),
                        elapsed_seconds=time.monotonic() - start)
        atomic_write_json(manifest_path, manifest)
        print(f"Saved {len(rows)} episodes and comparison to {output}", flush=True)
    except BaseException as exc:
        manifest.update(state="failed", completed_episodes=len(rows),
                        error=f"{type(exc).__name__}: {exc}",
                        elapsed_seconds=time.monotonic() - start)
        atomic_write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
