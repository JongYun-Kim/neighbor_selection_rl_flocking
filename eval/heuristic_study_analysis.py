"""Validation-only parameter selection and paired held-out heuristic statistics.

The unit of analysis is one initial-condition seed at N=20. Failed episodes
retain undefined convergence costs; they are never imputed as zero. No weighted
scalar trades away reliability for speed or effort. All selection candidates,
including rejected ones, remain in the returned selection record.
"""
from __future__ import annotations

import hashlib
import json
from math import isfinite
from typing import Mapping
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from eval.stats import wilson


METRICS = ("tc_seconds", "E1", "E2")
VALIDATION_RANGE = (1000, 1099)
FINAL_RANGE = (1500, 1999)
REQUIRED = ("arm_id", "policy", "parameters_json", "split", "seed", "policy_rng_seed",
            "success", "t_onset_step", "t_detect_step", *METRICS, "initial_state_sha256")
SELECTION_RULE = ("maximize observed validation success count; among those candidates, "
                  "separately minimize successful-run median tc_seconds, E1, E2; "
                  "break exact ties by ascending numeric parameter values then arm_id")


def _parameters(value):
    data = json.loads(value) if isinstance(value, str) else value
    if not isinstance(data, dict):
        raise ValueError("parameters_json must encode a JSON object")
    # Disallow nonstandard JSON NaN/Infinity and unexpected object values.
    json.dumps(data, allow_nan=False)
    return data


def _parameter_order(value):
    def item(obj):
        if isinstance(obj, dict):
            return (4, tuple((str(key), item(val)) for key, val in sorted(obj.items())))
        if isinstance(obj, list):
            return (3, tuple(item(val) for val in obj))
        if isinstance(obj, bool):
            return (0, int(obj))
        if isinstance(obj, (int, float)):
            return (1, float(obj))
        if isinstance(obj, str):
            return (2, obj)
        if obj is None:
            return (5, "")
        raise ValueError("unsupported parameter value")
    return item(_parameters(value))


def _validated(rows, expected_split=None, require_pairing=True):
    if not isinstance(rows, pd.DataFrame) or rows.empty:
        raise ValueError("episode rows must be a nonempty DataFrame")
    missing = set(REQUIRED) - set(rows.columns)
    if missing:
        raise ValueError("missing episode columns: {}".format(sorted(missing)))
    frame = rows.copy()
    if frame[list(REQUIRED)].drop(columns=list(METRICS)).isna().any().any():
        raise ValueError("episode identity, outcome and timing fields cannot be missing")
    for col in ("arm_id", "policy", "split", "initial_state_sha256"):
        if not frame[col].map(lambda value: isinstance(value, str) and bool(value)).all():
            raise ValueError("{} must contain nonempty strings".format(col))
    if frame["split"].nunique() != 1:
        raise ValueError("never aggregate or select across validation and final splits")
    split = frame["split"].iloc[0]
    if expected_split is not None and split != expected_split:
        raise ValueError("expected split={!r}; got {!r}".format(expected_split, split))
    for col in ("seed", "policy_rng_seed", "success", "t_onset_step", "t_detect_step"):
        values = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError("{} must be integral and finite".format(col))
        frame[col] = values.astype(np.int64)
    if not frame["success"].isin([0, 1]).all():
        raise ValueError("success must be exactly 0 or 1")
    for col in ("seed", "policy_rng_seed"):
        if ((frame[col] < 0) | (frame[col] >= 2 ** 32)).any():
            raise ValueError("{} must be in [0,2**32)".format(col))
    if expected_split in ("validation", "final"):
        lo, hi = VALIDATION_RANGE if expected_split == "validation" else FINAL_RANGE
        if not frame.seed.between(lo, hi).all():
            raise ValueError("{} seeds must lie in {}..{}".format(expected_split, lo, hi))
    # The API also accepts old, minimal fixtures. When provenance is supplied,
    # never let a smoke run, old criterion or another population silently enter
    # this full-horizon nominal study's parameter selection or held-out tables.
    for column, expected in (("criterion_id", "c2_eval_w100_start"),
                             ("proximity_rule", "distance <= r0"),
                             ("run_kind", "full_horizon")):
        if column in frame and not frame[column].eq(expected).all():
            raise ValueError("{} must be {!r} for this study".format(column, expected))
    for column, expected in (("steps_done", 6000), ("n_agents", 20)):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
            if not np.equal(values, expected).all():
                raise ValueError("{} must be {} for this study".format(column, expected))
    if "dt" in frame:
        values = pd.to_numeric(frame["dt"], errors="raise").to_numpy(dtype=float)
        if not np.isclose(values, .1, rtol=0, atol=1e-12).all():
            raise ValueError("dt must be 0.1 for this study")
    frame["parameters_json"] = frame.parameters_json.map(
        lambda value: json.dumps(_parameters(value), sort_keys=True, separators=(",", ":"), allow_nan=False))
    if frame.duplicated(["arm_id", "seed"]).any():
        raise ValueError("duplicate arm/seed episode would reweight observations")
    succeeded = frame.success == 1
    for metric in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="raise")
        values = frame.loc[succeeded, metric].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("successful {} must be finite and nonnegative".format(metric))
        if not frame.loc[~succeeded, metric].isna().all():
            raise ValueError("failed {} must stay undefined/NaN, never zero or a horizon value".format(metric))
    if ((frame.loc[succeeded, "t_onset_step"] < 0)
            | (frame.loc[succeeded, "t_detect_step"] < frame.loc[succeeded, "t_onset_step"])).any():
        raise ValueError("successful timing indices are invalid")
    if not (frame.loc[~succeeded, ["t_onset_step", "t_detect_step"]] == -1).all().all():
        raise ValueError("failed timing indices must be -1")
    if not np.allclose(frame.loc[succeeded, "tc_seconds"],
                       .1 * frame.loc[succeeded, "t_onset_step"], rtol=0, atol=1e-8):
        raise ValueError("tc_seconds must equal 0.1*t_onset_step for this nominal study")
    reference_seeds = None
    for arm, group in frame.groupby("arm_id", sort=True):
        if group.policy.nunique() != 1 or group.parameters_json.nunique() != 1:
            raise ValueError("arm identity changes within {}".format(arm))
        seeds = tuple(sorted(group.seed.tolist()))
        if reference_seeds is None:
            reference_seeds = seeds
        elif require_pairing and seeds != reference_seeds:
            raise ValueError("every arm must have the same complete set of paired seeds")
    if require_pairing and frame.groupby("seed").initial_state_sha256.nunique().gt(1).any():
        raise ValueError("paired initial-state hashes differ")
    return frame


def summarize(rows):
    """One row per arm; Wilson CI includes failures, costs include successes only."""
    rows = _validated(rows)
    output = []
    for arm, group in rows.groupby("arm_id", sort=True):
        valid = group[group.success == 1]
        count, total = len(valid), len(group)
        lo, hi = wilson(count, total)
        row = {"arm_id": arm, "policy": group.policy.iloc[0],
               "parameters_json": group.parameters_json.iloc[0], "split": group.split.iloc[0],
               "n_runs": total, "n_success": count, "n_failure": total - count,
               "success_rate": count / total,
               "success_wilson95_low": lo, "success_wilson95_high": hi}
        for column in ("arm_role", "implementation_id", "status", "alias_of", "selection_label"):
            if column in group:
                if group[column].fillna("").astype(str).nunique() != 1:
                    raise ValueError("{} changes within an arm".format(column))
                row[column] = group[column].iloc[0]
        if row["policy"] == "highest_degree":
            row["algebraic_alias"] = "nearest(beta) on complete graph; not independent algorithmic evidence"
        for metric in METRICS:
            for name, quantile in (("q25", .25), ("median", .5), ("q75", .75)):
                row[metric + "_" + name] = float(valid[metric].quantile(quantile))
        output.append(row)
    return pd.DataFrame(output)


def _json_plain(value):
    if isinstance(value, Mapping):
        return {str(key): _json_plain(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_plain(val) for val in value]
    if isinstance(value, np.generic):
        return _json_plain(value.item())
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def _pareto(candidates):
    """Non-dominated arms: more successes and lower conditional medians preferred."""
    vectors = []
    for candidate in candidates:
        vectors.append(np.array([-candidate["n_success"], *[
            candidate[metric + "_median"] if np.isfinite(candidate[metric + "_median"]) else np.inf
            for metric in METRICS]], dtype=float))
    front = []
    for index, candidate in enumerate(candidates):
        dominated = any(np.all(other <= vectors[index]) and np.any(other < vectors[index])
                        for j, other in enumerate(vectors) if j != index)
        if not dominated:
            front.append(candidate["arm_id"])
    return front


def select(validation_rows):
    """Freeze three separate representatives per parameterized family.

    Input must contain validation seeds 1000..1099 only. No held-out outcome is
    consumed. The returned JSON-compatible record includes all candidate scores
    and the four-objective (success/conditional time/E1/E2) Pareto front. Pareto
    membership is descriptive and does not override the reliability-first rule.
    """
    rows = _validated(validation_rows, expected_split="validation")
    summary = summarize(rows)
    families = {}
    for policy, group in summary.groupby("policy", sort=True):
        candidates = group.to_dict(orient="records")
        candidates.sort(key=lambda row: (_parameter_order(row["parameters_json"]), row["arm_id"]))
        maximum = max(candidate["n_success"] for candidate in candidates)
        eligible = [candidate for candidate in candidates if candidate["n_success"] == maximum]
        representatives = {}
        if policy not in ("fc", "voronoi"):
            for metric in METRICS:
                usable = [candidate for candidate in eligible
                          if np.isfinite(candidate[metric + "_median"])]
                chosen = min(usable, key=lambda candidate: (
                    candidate[metric + "_median"], _parameter_order(candidate["parameters_json"]),
                    candidate["arm_id"])) if usable else None
                representatives[metric] = chosen["arm_id"] if chosen is not None else None
        families[policy] = {
            "max_success": maximum,
            "eligible_arm_ids": [candidate["arm_id"] for candidate in eligible],
            "representatives": representatives,
            "pareto_arm_ids": _pareto(candidates),
            "candidates": candidates,
            "selection_note": ("fixed reference: no parameter selection" if policy in ("fc", "voronoi")
                               else "no successful validation arm: representatives undefined" if maximum == 0
                               else "observed grid optimum only; conditional medians are not failure penalties"),
        }
        if policy == "highest_degree":
            families[policy]["alias_note"] = "algebraic nearest(beta) alias on complete graph; validate separately and do not count as independent support"
    evidence = rows.sort_values(["arm_id", "seed"])[list(REQUIRED)].to_json(orient="records", double_precision=15)
    return _json_plain({
        "schema_version": "heuristic-selection-1.0", "selection_rule": SELECTION_RULE,
        "selection_split": "validation", "validation_seeds": sorted(rows.seed.unique().tolist()),
        "validation_rows_sha256": hashlib.sha256(evidence.encode()).hexdigest(),
        "heldout_seed_range": list(FINAL_RANGE), "families": families,
        "scope": "observed declared parameter grid at N=20 only; not global optimality or generalization",
        "tie_break": "ascending parsed numeric parameter values, then arm_id",
        "pareto_rule": "non-dominated on success count (maximize), successful tc/E1/E2 medians (minimize); descriptive only",
        "requires_frozen_selection_before_final": True,
    })


def holm_adjust(pvalues):
    """Holm step-down FWER correction; undefined tests remain undefined."""
    values = np.asarray(pvalues, dtype=float)
    out = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) and ((values[valid] < 0) | (values[valid] > 1)).any():
        raise ValueError("p-values must be in [0,1]")
    order = valid[np.argsort(values[valid], kind="stable")]
    if len(order):
        corrected = np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1))
        out[order] = np.minimum(1., corrected)
    return out


def _bootstrap_interval(values, statistic, resamples, rng):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.nan, np.nan
    estimates = np.empty(resamples, dtype=float)
    # Bounded allocation for the 500-seed final lane, independent of arm count.
    for start in range(0, resamples, 1000):
        stop = min(start + 1000, resamples)
        sample = values[rng.integers(0, len(values), size=(stop - start, len(values)))]
        estimates[start:stop] = np.median(sample, axis=1) if statistic == "median" else sample.mean(axis=1)
    low, high = np.quantile(estimates, [.025, .975])
    return float(low), float(high)


def _rng(seed, label):
    digest = hashlib.sha256(label.encode()).digest()
    pieces = np.frombuffer(digest[:16], dtype="<u4").astype(np.uint32).tolist()
    return np.random.default_rng(np.random.SeedSequence([int(seed), *pieces]))


def paired_vs_fc(final_rows, n_bootstrap=10000, rng_seed=20261103):
    """Paired final-seed comparisons, one row per non-FC arm and outcome.

    Costs compare co-successes only; failure-rate differences bootstrap all
    paired seeds. Percentile CIs are marginal 95% intervals. Wilcoxon p-values
    receive one Holm correction over every tested arm/outcome; exact McNemar
    p-values receive a separate Holm correction over unique compared arms.
    """
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    if isinstance(rng_seed, bool) or not isinstance(rng_seed, int) or not 0 <= rng_seed < 2 ** 32:
        raise ValueError("rng_seed must be an integer in [0,2**32)")
    rows = _validated(final_rows, expected_split="final")
    fc_ids = rows.loc[rows.policy == "fc", "arm_id"].unique()
    if len(fc_ids) != 1:
        raise ValueError("exactly one FC reference arm is required")
    fc_id = fc_ids[0]
    fc = rows[rows.arm_id == fc_id].set_index("seed").sort_index()
    output, success_tests = [], []
    for arm, group in rows.groupby("arm_id", sort=True):
        if arm == fc_id:
            continue
        group = group.set_index("seed").sort_index()
        # Same seeds/hashes were already validated, never intersect silently.
        worse = int(((group.success == 0) & (fc.success == 1)).sum())
        better = int(((group.success == 1) & (fc.success == 0)).sum())
        failure_delta = (fc.success - group.success).to_numpy(dtype=float)
        fail_ci = _bootstrap_interval(failure_delta, "mean", n_bootstrap,
                                      _rng(rng_seed, arm + ":failure_rate"))
        mcnemar_p = float(stats.binomtest(worse, worse + better, .5).pvalue) if worse + better else 1.
        success_tests.append((arm, mcnemar_p))
        both = (group.success == 1) & (fc.success == 1)
        shared = {"arm_id": arm, "policy": group.policy.iloc[0],
                  "parameters_json": group.parameters_json.iloc[0], "reference_arm_id": fc_id,
                  "split": "final", "n_paired_all": len(group), "n_paired_success": int(both.sum()),
                  "n_arm_success": int(group.success.sum()), "n_fc_success": int(fc.success.sum()),
                  "fails_where_fc_succeeds": worse, "succeeds_where_fc_fails": better,
                  "failure_rate_difference": float(failure_delta.mean()),
                  "failure_rate_difference_bootstrap95_low": fail_ci[0],
                  "failure_rate_difference_bootstrap95_high": fail_ci[1],
                  "success_rate_difference": float(-failure_delta.mean()),
                  "success_rate_difference_bootstrap95_low": -fail_ci[1],
                  "success_rate_difference_bootstrap95_high": -fail_ci[0],
                  "mcnemar_exact_p": mcnemar_p,
                  "mcnemar_note": "two-sided exact discordant-pair binomial" if worse + better else "no discordant pairs; p=1 does not establish equivalence",
                  "n_bootstrap": n_bootstrap, "bootstrap_rng_seed": rng_seed,
                  "bootstrap_ci_note": "marginal percentile 95%; costs conditional on co-success; failure differences use all paired seeds",
                  "difference_direction": "arm minus FC; positive time/cost/failure difference is worse"}
        for column in ("arm_role", "implementation_id", "status", "alias_of", "selection_label"):
            if column in group:
                shared[column] = group[column].iloc[0]
        if group.policy.iloc[0] == "highest_degree":
            shared["algebraic_alias"] = "nearest(beta) on complete graph; not independent support"
        for metric in METRICS:
            delta = (group.loc[both, metric] - fc.loc[both, metric]).to_numpy(dtype=float)
            low, high = _bootstrap_interval(delta, "median", n_bootstrap, _rng(rng_seed, arm + ":" + metric))
            pvalue = np.nan
            note = "not tested: fewer than 6 paired successes"
            if len(delta) >= 6:
                if not np.any(delta):
                    pvalue, note = 1., "all paired differences are zero; p=1 does not establish equivalence"
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        pvalue = float(stats.wilcoxon(delta, alternative="two-sided", zero_method="wilcox").pvalue)
                    note = "two-sided signed-rank; assumes exchangeable pairs and symmetric paired-difference distribution"
            quantiles = np.quantile(delta, [.25, .5, .75]) if len(delta) else np.full(3, np.nan)
            output.append({**shared, "metric": metric,
                           "q25_difference": float(quantiles[0]), "median_difference": float(quantiles[1]),
                           "q75_difference": float(quantiles[2]),
                           "median_difference_bootstrap95_low": low,
                           "median_difference_bootstrap95_high": high,
                           "wilcoxon_two_sided_p": pvalue, "wilcoxon_note": note})
    result = pd.DataFrame(output)
    if result.empty:
        return result
    result["wilcoxon_holm_p"] = holm_adjust(result.wilcoxon_two_sided_p.to_numpy())
    adjusted = dict(zip([arm for arm, _ in success_tests], holm_adjust([p for _, p in success_tests])))
    result["mcnemar_holm_p"] = result.arm_id.map(adjusted)
    result["wilcoxon_holm_family_size"] = int(result.wilcoxon_two_sided_p.notna().sum())
    result["mcnemar_holm_family_size"] = len(success_tests)
    return result


def statistical_fallacy_scan(selection_frozen_before_final=False):
    """All 11 ARS statistical-fallacy categories, with explicit residual limits.

    This is a study-specific interpretation checklist, not a claim that the
    source manuscript or every possible analysis is free of statistical errors.
    The chronology field is an explicit caller assertion supported by its plan
    and selection artifacts; this function cannot establish it from scores.
    """
    records = [
        ("simpson", "Simpson's paradox", "LIMITED", "Single N=20 condition; no cross-size or cross-condition pooling. Subgroup reversals outside this condition were not assessed."),
        ("ecological", "Ecological fallacy", "CHECKED_SCOPE", "The unit is an initial-condition run. Run-level differences do not establish agent-level effects or real-UAV performance."),
        ("berkson", "Berkson's paradox", "CAUTION", "Cost comparisons condition on both methods succeeding; this selected subset can differ in difficulty. Always report all-seed success rates and the co-success denominator."),
        ("collider", "Collider bias", "CAUTION", "Co-success is affected by both policies. Conditional cost differences do not estimate an unconditional all-run effect; no failure cost is imputed."),
        ("base_rate", "Base-rate neglect", "CHECKED_SCOPE", "Success/failure denominators and Wilson intervals use every paired initial condition, separately from conditional efficiency summaries."),
        ("regression_to_mean", "Regression to the mean", "CAUTION", "Validation winners are selected extremes. Final seeds are disjoint; a held-out result does not prove global optimality or eliminate validation winner's curse."),
        ("survivorship", "Survivorship bias", "CAUTION", "E1/E2/time are defined only for successful runs; comparison uses co-successes. Failures remain NaN and are reported via paired all-seed success differences."),
        ("look_elsewhere", "Look-elsewhere effect", "CHECKED_WITH_LIMITS", "Retain the entire validation grid. Final Wilcoxon tests are Holm-corrected across arms×metrics; McNemar tests have a separate Holm family. Bootstrap intervals remain marginal, not simultaneous."),
        ("forking_paths", "Garden of forking paths", "DOCUMENTED" if selection_frozen_before_final else "UNVERIFIED_CHRONOLOGY", "Declared grid, split, three objectives and deterministic tie-break must be frozen before final simulation. " + ("Caller reports saved pre-final selection evidence; this checklist does not independently certify the timestamp." if selection_frozen_before_final else "No pre-final selection receipt was asserted; do not call the result preregistered or confirmatory.")),
        ("causation", "Correlation versus causation", "CHECKED_SCOPE", "Paired policy interventions support simulator-specific comparisons at fixed N=20; extrapolation to physical UAVs or a general causal mechanism is unsupported."),
        ("reverse_causality", "Reverse causality", "CHECKED_SCOPE", "The frozen policy/parameter is applied before each trajectory outcome. Held-out outcomes must not feed back into parameter selection."),
    ]
    return [{"id": identifier, "name": name, "status": status, "finding": finding}
            for identifier, name, status, finding in records]


def report_text(validation_summary, selection, final_summary, paired, *,
                selection_frozen_before_final=False):
    """Render a self-contained Korean Markdown appendix; no file is written."""
    scan = statistical_fallacy_scan(selection_frozen_before_final)
    lines = ["# 기본 휴리스틱 파라미터 검증·독립 최종 평가", "",
             "검증은 초기조건 seed 1000–1099, 최종 평가는 1500–1999로 분리한다. "
             "N=20 명목 조건과 선언한 파라미터 격자에 한정된 결과다. 전역 최적값이나 다른 개체 수로의 일반화를 의미하지 않는다.", "",
             "파라미터는 검증 성공 횟수를 먼저 최대화하고, 동률 집합에서 수렴시간·E1·E2의 성공 에피소드 중앙값을 각각 최소화한다. "
             "단일 가중합으로 세 목표를 합치지 않는다. FC 및 고정 k=12, p=0.5, 반경 60m, MFNN 12구역은 선택된 대표와 구분해 untuned 기준값으로 유지한다.", "",
             "## 검증 격자 전체 결과", "", validation_summary.to_markdown(index=False), "",
             "## 검증에서 고정한 대표", ""]
    chosen = []
    for policy, record in selection["families"].items():
        chosen.append({"policy": policy, "max_validation_success": record["max_success"],
                       **record["representatives"], "pareto_arm_ids": ", ".join(record["pareto_arm_ids"])})
    lines.extend([pd.DataFrame(chosen).to_markdown(index=False), "", "## 최종 평가", "",
                  final_summary.to_markdown(index=False), "", "## 동일 초기조건의 FC 대비 비교", "",
                  paired.to_markdown(index=False) if len(paired) else "FC 외 비교 대상이 없다.", "",
                  "양수 차이는 해당 방법의 시간·비용·실패율이 FC보다 큼을 뜻한다. 시간·비용은 양쪽 모두 성공한 초기 조건에서만 비교한다. "
                  "성공률은 모든 초기 조건에서 비교하며 실패 비용을 0이나 임의 벌점으로 대체하지 않는다. "
                  "95% 부트스트랩 구간은 개별 비교의 percentile 구간이다. p값의 Holm 보정과 구분하며, 유의하지 않은 결과를 동등성 증거로 해석하지 않는다. "
                  "Wilcoxon은 쌍의 교환가능성과 차이분포의 대칭성 가정을 가진다. 차수 기준은 전체 통신에서 최근접 선택과 대수적으로 같으므로 독립된 근거로 중복 계산하지 않는다.", "",
                  "## 통계 해석 오류 점검 — 11/11 범주 검토", "",
                  pd.DataFrame(scan).to_markdown(index=False), "",
                  "범주 검토는 오류가 없다는 인증이 아니다. 성공 조건부 선택 편향·다중비교·명목 N=20 한계와 선택 시점 증거를 함께 남긴다.", ""])
    return "\n".join(lines)


__all__ = ["summarize", "select", "paired_vs_fc", "holm_adjust",
           "statistical_fallacy_scan", "report_text", "METRICS", "SELECTION_RULE"]
