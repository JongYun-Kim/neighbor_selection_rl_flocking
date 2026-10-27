"""Canonical C2 convergence protocol and episode judgment.

``MAIN_C2_V1`` is the criterion the episodes were collected and labelled under,
and the one training uses (the env keeps its own copy).  The strict
inequalities and rolling-window indexing in this module intentionally match the
historical :mod:`eval.eval_c2` implementation exactly.

``C2_EVAL_W100`` ("C2-for-eval", id ``c2_eval_w100_start``) is the criterion
evaluation reports: the same three conditions with a 100-sample stability
window, and the convergence time stamped at the start of the qualifying
window rather than at its end (see :func:`judge_episode_c2_eval`).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class C2ProtocolSpec:
    """Immutable parameters of the main C2 convergence criterion."""

    phi_goal: float
    alignment_window: int
    stability_window: int
    spatial_band_epsilon: float


MAIN_C2_V1 = C2ProtocolSpec(
    phi_goal=0.98,
    alignment_window=50,
    stability_window=300,
    spatial_band_epsilon=0.05,
)

C2_EVAL_W100 = C2ProtocolSpec(
    phi_goal=0.98,
    alignment_window=50,
    stability_window=100,
    spatial_band_epsilon=0.05,
)

MAIN_C2_V1_ID = "main_c2_v1"
C2_EVAL_ID = "c2_eval_w100_start"
DEFAULT_EVAL_CRITERION = C2_EVAL_ID

# id -> (spec, which end of the qualifying window the convergence time marks)
CRITERIA = {
    MAIN_C2_V1_ID: (MAIN_C2_V1, "window_end"),
    C2_EVAL_ID: (C2_EVAL_W100, "window_start"),
}


def first_fire_c2(phi, s, comp, spec=MAIN_C2_V1):
    """Return the first C2 firing index, or ``-1`` when C2 never fires.

    Index zero is the initial state and subsequent indices are post-step states.
    Consequently, with the main 300-sample stability window the earliest
    possible firing index is 299.  Boundary comparisons are deliberately
    strict: ``phi > goal`` and relative spatial band ``< epsilon``.
    """
    pphi = pd.Series(phi)
    ps = pd.Series(s)
    pcomp = pd.Series(comp)
    align = (
        pphi.rolling(spec.alignment_window).min() > spec.phi_goal
    ).values
    cohesion = (
        pcomp.rolling(spec.stability_window).max() == 1
    ).values
    spatial_band = (
        (ps.rolling(spec.stability_window).max()
         - ps.rolling(spec.stability_window).min())
        / ps.rolling(spec.stability_window).mean()
    ).values
    with np.errstate(invalid="ignore"):
        converged = (
            align
            & cohesion
            & (spatial_band < spec.spatial_band_epsilon)
        )
    hits = np.flatnonzero(converged)
    return int(hits[0]) if hits.size else -1


def judge_episode_c2(phi, spatial_entropy, n_components, reward,
                     spec=MAIN_C2_V1):
    """Judge one episode and return the canonical summary fields.

    ``reward[0]`` corresponds to the initial state and is excluded.  On a
    success, J includes rewards from step 1 through the firing step, inclusive;
    on a failure J remains NaN.  ``np.nansum`` is retained for bit-compatible
    treatment of the initial/archived NaNs.
    """
    t_fire = first_fire_c2(phi, spatial_entropy, n_components, spec=spec)
    j_value = (
        float(-np.nansum(reward[1:t_fire + 1]))
        if t_fire >= 0 else np.nan
    )
    return {
        "t_fire": t_fire,
        "success": int(t_fire >= 0),
        "J": j_value,
    }


def phi_run_start(phi, t, goal):
    """Return the first index of the run of ``phi > goal`` that ends at ``t``."""
    phi = np.asarray(phi, dtype=np.float64)
    bad = np.flatnonzero(~(phi[:t + 1] > goal))
    return int(bad[-1]) + 1 if bad.size else 0


def onset_c2(phi, s, comp, spec=C2_EVAL_W100):
    """Return ``(t_detect, t_onset, bound)``, or ``(-1, -1, "")`` without a fire.

    ``t_detect`` is the first firing index under ``spec`` (the end of the
    first qualifying window).  ``t_onset`` is the start of that window,
    ``t_detect - (stability_window - 1)``, moved later to the start of the
    ``phi > goal`` run containing ``t_detect`` when alignment began inside the
    window; ``bound`` records which of the two ("window" or "phi") set it.
    Every condition therefore holds from ``t_onset`` through ``t_detect``.
    """
    t_detect = first_fire_c2(phi, s, comp, spec=spec)
    if t_detect < 0:
        return -1, -1, ""
    run_start = phi_run_start(phi, t_detect, spec.phi_goal)
    if run_start > t_detect - (spec.alignment_window - 1):
        raise RuntimeError(
            f"phi run starting at {run_start} is shorter than the alignment "
            f"window at firing index {t_detect}")
    window_start = t_detect - (spec.stability_window - 1)
    if run_start > window_start:
        return t_detect, run_start, "phi"
    return t_detect, window_start, "window"


def judge_episode_c2_eval(phi, spatial_entropy, n_components, reward,
                          spec=C2_EVAL_W100):
    """Judge one episode under C2-for-eval.

    ``t_fire`` holds the convergence time ``t_onset`` of :func:`onset_c2`, so
    consumers of the V1 fields read the reported convergence time unchanged;
    ``t_detect`` and ``stamp_bound`` are extra.  On a success J includes the
    rewards from step 1 through ``t_onset``, inclusive; on a failure every
    index is ``-1`` and J is NaN.
    """
    t_detect, t_onset, bound = onset_c2(
        phi, spatial_entropy, n_components, spec=spec)
    j_value = (
        float(-np.nansum(reward[1:t_onset + 1]))
        if t_onset >= 0 else np.nan
    )
    return {
        "t_fire": t_onset,
        "success": int(t_detect >= 0),
        "J": j_value,
        "t_detect": t_detect,
        "stamp_bound": bound,
    }


def judge_episode(criterion, phi, spatial_entropy, n_components, reward):
    """Judge one episode under the criterion named by ``criterion``."""
    if criterion == MAIN_C2_V1_ID:
        return judge_episode_c2(phi, spatial_entropy, n_components, reward)
    if criterion == C2_EVAL_ID:
        return judge_episode_c2_eval(
            phi, spatial_entropy, n_components, reward)
    raise ValueError(f"unknown C2 criterion: {criterion!r}")


def criterion_metadata(criterion):
    """Return the parameters and stamping rule of ``criterion`` as a dict."""
    if criterion not in CRITERIA:
        raise ValueError(f"unknown C2 criterion: {criterion!r}")
    spec, stamp = CRITERIA[criterion]
    return {
        "id": criterion,
        "phi_goal": spec.phi_goal,
        "alignment_window": spec.alignment_window,
        "stability_window": spec.stability_window,
        "spatial_band_epsilon": spec.spatial_band_epsilon,
        "stamp": stamp,
        "J_interval": "rewards of steps 1..t_fire inclusive",
        "effort_interval": "controls[:t_fire] (states 1..t_fire)",
    }


__all__ = [
    "C2ProtocolSpec",
    "MAIN_C2_V1",
    "C2_EVAL_W100",
    "MAIN_C2_V1_ID",
    "C2_EVAL_ID",
    "DEFAULT_EVAL_CRITERION",
    "CRITERIA",
    "first_fire_c2",
    "judge_episode_c2",
    "phi_run_start",
    "onset_c2",
    "judge_episode_c2_eval",
    "judge_episode",
    "criterion_metadata",
]
