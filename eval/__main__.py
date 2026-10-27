"""Unified command line for the maintained evaluation workflow."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from eval.defaults import DEFAULT_CHECKPOINT
from eval.protocol import CRITERIA, DEFAULT_EVAL_CRITERION
from utils.paths import repo_path


DEFAULT_ROOT = Path(os.environ.get(
    "ARTIFACT_ROOT", repo_path("test_results", "evaluation")
))
DEFAULT_DEVICE = os.environ.get("DEVICE", "cpu").strip().lower()
if DEFAULT_DEVICE == "gpu":
    DEFAULT_DEVICE = "cuda"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
DEVICE_PATTERN = re.compile(r"^(?:cpu|cuda(?::[0-9]+)?)$")


def _run_id(value):
    if not RUN_ID_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "run ID must contain only letters, digits, dot, underscore, and hyphen"
        )
    return value


def _device(value):
    value = str(value).strip().lower()
    if value == "gpu":
        value = "cuda"
    if not DEVICE_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("device must be cpu or cuda[:index]")
    return value


def _arm_path(value):
    """One NAME=PATH arm, parsed by the helper eval.rmetrics already uses."""
    from eval.rmetrics import _arm_argument

    return _arm_argument(value)


def _comma_ints(value):
    try:
        values = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not values or any(item < 2 for item in values) or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("agent counts must be unique integers >=2")
    return values


def _comma_strings(value):
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("expected a unique comma-separated list")
    return values


def _vmax_token(value):
    """One --vmax token: a bare float, or a scoped ``N:RANKING=VALUE``."""
    text = str(value).strip()
    if "=" not in text:
        try:
            return float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(
                "expected a float or N:RANKING=VALUE, got {!r}".format(value))
    scope, _, number = text.partition("=")
    agents, separator, ranking = scope.partition(":")
    try:
        if not separator:
            raise ValueError(scope)
        return (int(agents), ranking.strip(), float(number))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "scoped --vmax must look like 20:centroid_distance=280") from error


def _resolve_vmax(tokens, ranking_types):
    """Collapse --vmax tokens into the scalar-or-mapping form the API takes."""
    if not tokens:
        return None
    scalars = [item for item in tokens if not isinstance(item, tuple)]
    scoped = [item for item in tokens if isinstance(item, tuple)]
    if scalars and scoped:
        raise ValueError("--vmax takes either one bare value or scoped tokens")
    if scalars:
        if len(scalars) != 1:
            raise ValueError("--vmax accepts at most one bare value")
        return scalars[0]
    mapping = {}
    for num_agents, ranking, value in scoped:
        if ranking not in ranking_types:
            raise ValueError("unknown --vmax ranking {!r}; expected one of {}".format(
                ranking, ", ".join(ranking_types)))
        mapping[(num_agents, ranking)] = value
    return mapping


def _add_criterion(parser, help_text="C2 criterion to judge under"):
    parser.add_argument(
        "--criterion", choices=tuple(CRITERIA), default=DEFAULT_EVAL_CRITERION,
        help=help_text + " (default: %(default)s; main_c2_v1 reproduces the "
                         "recorded outputs)")


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m eval",
        description=("Main-C2 checkpoint, population, sensitivity, validation, "
                     "and analysis tools"),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Dispatch is delegated to checkpoint_selection.main before this parser is
    # invoked; registering the name here keeps the unified top-level help
    # complete without duplicating its option definitions.
    subparsers.add_parser(
        "checkpoints", help="rank a training run and export finalist checkpoints")

    c2 = subparsers.add_parser("c2", help="run the staged C2 dev/confirmation lane")
    c2.add_argument("--lane", choices=("dev", "confirm"), required=True)
    source = c2.add_mutually_exclusive_group()
    source.add_argument("--candidates", type=Path)
    source.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="checkpoint to evaluate (default: %(default)s)",
    )
    c2.add_argument("--run-id", required=True, type=_run_id)
    c2.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    c2.add_argument("--workers", type=int, default=8)
    c2.add_argument("--seeds", help="custom A-B or comma list; marks the run non-official")
    c2.add_argument("--steps", type=int, default=6000)
    c2.add_argument("--bound", type=float, default=250.0)
    c2.add_argument("--n-agents", type=int, default=20)
    c2.add_argument("--repair-invalid", action="store_true")

    population = subparsers.add_parser(
        "population", help="N=10/20/40 full-trace policy population evaluation")
    population.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="checkpoint to evaluate (default: %(default)s)",
    )
    population.add_argument("--run-id", required=True, type=_run_id)
    population.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    population.add_argument("--num-agents", type=_comma_ints, default=[10, 20, 40])
    population.add_argument("--seeds", default="0-49")
    population.add_argument("--steps", type=int, default=6000)
    population.add_argument("--bound", type=float, default=250.0)
    population.add_argument("--policies", type=_comma_strings,
                            default=list(("deterministic", "stochastic", "pure_acs")),
                            help=("comma list; default: deterministic,stochastic,"
                                  "pure_acs. The opt-in arm knn12 (fixed k=12 "
                                  "nearest neighbors) needs a binary_vector "
                                  "checkpoint run"))
    population.add_argument("--device", type=_device, default=DEFAULT_DEVICE)
    population.add_argument("--batch-size", type=int)
    population.add_argument("--workers", type=int, default=8)
    population.add_argument("--repair-invalid", action="store_true")
    population.add_argument("--dry-run", action="store_true")

    sensitivity = subparsers.add_parser(
        "sensitivity", help="configurable OAT and refined sensitivity diagnostics")
    sensitivity_commands = sensitivity.add_subparsers(
        dest="sensitivity_command", required=True)
    sensitivity_run = sensitivity_commands.add_parser(
        "run", help="run or resume a sensitivity bundle")
    sensitivity_run.add_argument("--config", required=True, type=Path)
    sensitivity_run.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help="checkpoint to evaluate (default: %(default)s)")
    sensitivity_run.add_argument("--run-id", required=True, type=_run_id)
    sensitivity_run.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    sensitivity_run.add_argument("--device", type=_device, default=DEFAULT_DEVICE)
    sensitivity_run.add_argument("--batch-size", type=int)
    sensitivity_run.add_argument("--workers", type=int, default=8)
    sensitivity_run.add_argument("--repair-invalid", action="store_true")
    sensitivity_run.add_argument("--dry-run", action="store_true")
    sensitivity_run.add_argument("--factors", type=_comma_strings)
    sensitivity_run.add_argument("--settings", type=_comma_strings)
    sensitivity_run.add_argument("--policies", type=_comma_strings)
    sensitivity_run.add_argument("--seeds")

    sensitivity_validate = sensitivity_commands.add_parser(
        "validate", help="validate sparse sensitivity evidence and summaries")
    sensitivity_validate.add_argument("--run", required=True, type=Path)
    sensitivity_validate.add_argument("--write-report", action="store_true")
    sensitivity_validate.add_argument("--rebuild-summaries", action="store_true")

    sensitivity_plot = sensitivity_commands.add_parser(
        "plot", help="write the four core sensitivity tables and figures")
    sensitivity_plot.add_argument("--run", required=True, type=Path)
    sensitivity_plot.add_argument("--output", type=Path)

    sensitivity_effort = sensitivity_commands.add_parser(
        "effort",
        help="post-hoc L1/peak/saturation control effort (L2 is not recorded)")
    sensitivity_effort.add_argument("--run", required=True, type=Path)
    sensitivity_effort.add_argument(
        "--output", "--out", dest="output", type=Path,
        help="default: <bundle>/analysis/control_effort[_c2eval]")
    sensitivity_effort.add_argument(
        "--arm", help="arm label recorded on every emitted row")
    sensitivity_effort.add_argument(
        "--no-event-aligned", action="store_true",
        help="skip event_aligned.csv")
    sensitivity_effort.add_argument("--settings", type=_comma_strings)
    sensitivity_effort.add_argument("--policies", type=_comma_strings)
    sensitivity_effort.add_argument("--seeds", help="A-B or comma list")
    _add_criterion(sensitivity_effort)

    sensitivity_effort_compare = sensitivity_commands.add_parser(
        "effort-compare",
        help=("put sensitivity effort arms side by side; different checkpoints "
              "are never a controlled comparison"))
    sensitivity_effort_compare.add_argument(
        "--arm", action="append", required=True, type=_arm_path,
        metavar="NAME=EPISODE_SENSITIVITY_EFFORT_CSV")
    sensitivity_effort_compare.add_argument("--out", required=True, type=Path)
    sensitivity_effort_compare.add_argument(
        "--exclude-setting", action="append", metavar="SETTING_ID",
        help="repeatable; replaces the default exclusion list")
    _add_criterion(sensitivity_effort_compare,
                   "C2 criterion every arm must be judged under")

    validate = subparsers.add_parser("validate", help="validate a population bundle")
    validate.add_argument("--run", required=True, type=Path)
    validate.add_argument("--deep", action="store_true")
    validate.add_argument(
        "--write-report",
        action="store_true",
        help="write validation.json; validation is read-only by default",
    )
    validate.add_argument(
        "--rebuild-summaries",
        action="store_true",
        help=("replace summary CSVs from validated episodes and write "
              "validation.json"),
    )

    # Analysis parsers intentionally keep their public surface here; the
    # implementation modules also expose main(argv) for direct use/testing.
    radii = subparsers.add_parser("radii", help="single-episode cutoff-radius view")
    radii.add_argument("--run", required=True, type=Path)
    radii.add_argument("--n", type=int, required=True)
    radii.add_argument("--seed", type=int, required=True)
    radii.add_argument(
        "--output",
        type=Path,
        help=("default: canonical bundle analysis/radii; required outside a "
              "legacy/noncanonical input"),
    )
    radii.add_argument("--animation", action="store_true")
    radii.add_argument(
        "--policy", default="deterministic",
        help="policy directory to read (default: %(default)s)")

    heatmaps = subparsers.add_parser("heatmaps", help="ranked population cutoff heatmaps")
    heatmaps.add_argument("--run", required=True, type=Path)
    heatmaps.add_argument(
        "--output",
        type=Path,
        help=("default: canonical bundle analysis/ranked_heatmaps; required "
              "outside a legacy/noncanonical input"),
    )
    heatmaps.add_argument("--t-max-seconds", type=float)
    heatmaps.add_argument("--with-entropies", action="store_true")
    heatmaps.add_argument(
        "--policy", default="deterministic",
        help="policy directory to read (default: %(default)s)")
    heatmaps.add_argument(
        "--vmax", action="append", type=_vmax_token, metavar="V|N:RANKING=V",
        help=("pin the colour scale instead of auto-scaling per (N, ranking); "
              "repeat N:RANKING=VALUE to share one scale across several arms"))
    heatmaps.add_argument(
        "--vmax-floor-seconds", type=float, metavar="T",
        help=("robust opt-in: scale to the maximum over t>=T, clipping the "
              "start transient on purpose"))
    heatmaps.add_argument(
        "--vmax-round", type=float, default=10.0, metavar="M",
        help="round a --vmax-floor-seconds scale up to this multiple (default: %(default)s)")

    control = subparsers.add_parser("control-effort", help="main-C2 L1/L2 effort analysis")
    control.add_argument("--run", required=True, type=Path)
    control.add_argument(
        "--output", "--out", dest="output",
        type=Path,
        help=("default: canonical bundle analysis/control_effort[_c2eval]; "
              "required outside a legacy/noncanonical input"),
    )
    control.add_argument("--animations", action="store_true")
    _add_criterion(control)

    rejudge = subparsers.add_parser(
        "rejudge",
        help=("re-judge a stored lane under a C2 criterion into a separate "
              "output root (stored files are never written)"))
    rejudge.add_argument(
        "lane", choices=("population", "sensitivity", "c2", "knnref"))
    rejudge.add_argument(
        "--source", required=True, type=Path,
        help=("population/sensitivity/c2 bundle directory, or a run_knn_refs "
              "output directory for knnref"))
    rejudge.add_argument(
        "--out", required=True, type=Path,
        help=("output root; summaries mirror the bundle layout "
              "(summaries/, analysis/, eval/, knnref/)"))
    _add_criterion(rejudge)
    rejudge.add_argument(
        "--label", type=_run_id,
        help="c2 only: write eval/<LABEL>_summary.csv (default: the lane label)")
    rejudge.add_argument(
        "--conditions", type=_comma_strings,
        help="knnref only: comma list such as k12_L250_N20 (default: all)")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "checkpoints":
        from eval.checkpoint_selection import main as checkpoint_main
        return checkpoint_main(argv[1:])

    parser = _parser()
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) <= 0:
        parser.error("--workers must be positive")
    if getattr(args, "steps", 1) <= 0:
        parser.error("--steps must be positive")

    if args.command == "c2":
        from eval.c2_suite import (
            candidates_from_json, evaluate_c2_lane, explicit_candidate)
        from eval.population import parse_int_range
        if args.lane == "confirm" and args.candidates:
            parser.error("confirmation requires --checkpoint, never --candidates")
        candidates = (candidates_from_json(args.candidates) if args.candidates
                      else [explicit_candidate(args.checkpoint)])
        seeds = parse_int_range(args.seeds) if args.seeds else None
        bundle = args.output_root.expanduser().resolve() / args.run_id / f"c2_{args.lane}"
        _, ranking = evaluate_c2_lane(
            candidates, args.lane, bundle, args.run_id, workers=args.workers,
            seeds=seeds, steps=args.steps, bound=args.bound, n_agents=args.n_agents,
            repair_invalid=args.repair_invalid)
        print(json.dumps({"bundle": str(bundle), "ranking": ranking}, indent=2,
                         sort_keys=True, allow_nan=False))
        return 0

    if args.command == "population":
        from eval.population import parse_int_range, run_population
        if args.device.startswith("cuda") and args.batch_size is None:
            parser.error("CUDA population evaluation requires explicit --batch-size")
        batch_size = 1 if args.batch_size is None else args.batch_size
        if batch_size <= 0:
            parser.error("--batch-size must be positive")
        bundle = args.output_root.expanduser().resolve() / args.run_id / "population"
        manifest = run_population(
            args.checkpoint, bundle, args.run_id, num_agents=args.num_agents,
            seeds=parse_int_range(args.seeds), horizon=args.steps, bound=args.bound,
            policies=args.policies, device=args.device, batch_size=batch_size,
            workers=args.workers, repair_invalid=args.repair_invalid,
            dry_run=args.dry_run)
        print(json.dumps({"bundle": str(bundle), "manifest": manifest}, indent=2,
                         sort_keys=True, allow_nan=False))
        return 0

    if args.command == "sensitivity":
        if args.sensitivity_command == "run":
            from eval.run_support import parse_int_range
            from eval.sensitivity.config import (
                SensitivityConfigError, load_sensitivity_config)
            from eval.sensitivity.runner import run_sensitivity
            if args.device.startswith("cuda") and args.batch_size is None:
                parser.error("CUDA sensitivity evaluation requires explicit --batch-size")
            batch_size = 1 if args.batch_size is None else args.batch_size
            if batch_size <= 0:
                parser.error("--batch-size must be positive")
            try:
                config = load_sensitivity_config(
                    args.config,
                    factors=args.factors,
                    settings=args.settings,
                    policies=args.policies,
                    seeds=parse_int_range(args.seeds) if args.seeds else None,
                )
            except (SensitivityConfigError, ValueError) as error:
                parser.error(str(error))
            bundle = (
                args.output_root.expanduser().resolve() / args.run_id / "sensitivity")
            manifest = run_sensitivity(
                args.checkpoint, bundle, args.run_id, config,
                device=args.device, batch_size=batch_size, workers=args.workers,
                repair_invalid=args.repair_invalid, dry_run=args.dry_run)
            print(json.dumps(
                {"bundle": str(bundle), "manifest": manifest}, indent=2,
                sort_keys=True, allow_nan=False))
            return 0
        if args.sensitivity_command == "validate":
            from eval.sensitivity.runner import validate_sensitivity_bundle
            result = validate_sensitivity_bundle(
                args.run, write_report=args.write_report,
                rebuild_summaries=args.rebuild_summaries)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.sensitivity_command == "plot":
            from eval.sensitivity.analysis import write_analysis
            result = write_analysis(args.run, output_dir=args.output)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.sensitivity_command == "effort":
            from eval.analysis.sensitivity_effort import run_from_bundle
            from eval.run_support import parse_int_range
            try:
                seeds = parse_int_range(args.seeds) if args.seeds else None
            except ValueError as error:
                parser.error(str(error))
            result = run_from_bundle(
                args.run, output=args.output, arm=args.arm,
                event_aligned=not args.no_event_aligned,
                settings=args.settings, policies=args.policies, seeds=seeds,
                criterion=args.criterion)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.sensitivity_command == "effort-compare":
            from eval.analysis.sensitivity_effort import (
                DEFAULT_COMPARE_EXCLUSIONS, run_compare)
            exclusions = (
                DEFAULT_COMPARE_EXCLUSIONS if args.exclude_setting is None
                else tuple(args.exclude_setting))
            result = run_compare(dict(args.arm), args.out, exclusions,
                                 criterion=args.criterion)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0
        raise AssertionError(args.sensitivity_command)

    if args.command == "validate":
        from eval.population import validate_bundle
        result = validate_bundle(
            args.run,
            deep=args.deep,
            write_report=args.write_report,
            rebuild_summaries=args.rebuild_summaries,
        )
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.command == "radii":
        from eval.analysis.radii import run_from_bundle
        outputs = run_from_bundle(args.run, args.n, args.seed, output=args.output,
                                  animation=args.animation, policy=args.policy)
        print(json.dumps(outputs, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.command == "heatmaps":
        from eval.analysis.heatmaps import run_from_bundle
        from eval.analysis.population import RANKING_TYPES
        try:
            vmax = _resolve_vmax(args.vmax, RANKING_TYPES)
        except ValueError as error:
            parser.error(str(error))
        outputs = run_from_bundle(args.run, output=args.output,
                                  t_max_seconds=args.t_max_seconds,
                                  with_entropies=args.with_entropies,
                                  policy=args.policy, vmax=vmax,
                                  vmax_floor_seconds=args.vmax_floor_seconds,
                                  vmax_round_to=args.vmax_round)
        print(json.dumps(outputs, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.command == "control-effort":
        from eval.analysis.control_effort import run_from_bundle
        outputs = run_from_bundle(args.run, output=args.output,
                                  animations=args.animations,
                                  criterion=args.criterion)
        print(json.dumps(outputs, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.command == "rejudge":
        from eval.rejudge import rejudge
        result = rejudge(args.lane, args.source, args.out, args.criterion,
                         label=args.label, conditions=args.conditions)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
