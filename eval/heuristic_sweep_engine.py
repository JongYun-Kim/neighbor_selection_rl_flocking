"""Batched NumPy ACS engine for fixed-horizon basic-heuristic studies.

Trajectory arithmetic deliberately mirrors envs.env, including its float32
relative-state, control, and newly-created velocity arrays. Numba, when present,
is used only for exact integer graph traversal and selecting sector minima; no
floating control arithmetic is compiled and fastmath is never enabled.

This engine supports the nominal manuscript physical/controller settings with
variable N, deployment L and horizon. It does not silently support arbitrary
environment configs or change the canonical convergence judge.
"""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace
from typing import Mapping

import numpy as np
from scipy.spatial import QhullError, Voronoi

from eval.heuristic_policies import create_policy
from eval.protocol import C2_EVAL_ID, judge_episode

try:
    from numba import njit
except ImportError:
    njit = None


ENGINE_ID = "batch_numpy_acs_float32_boundaries_v1"
SUPPORTED_POLICIES = ("fc", "random", "distance", "nearest", "farthest",
                      "voronoi", "highest_degree", "mfnn",
                      "active_search", "motion_salience", "gazing_preference", "visual_attention")
DEFAULT_ENVIRONMENT = {"n_agents": 20, "initial_position_bound": 250.0, "max_steps": 6000}


def initial_state(seed, n_agents=20, initial_position_bound=250.0):
    """Mirror Gym 0.23's PCG64 seeded reset without importing RLlib/PyTorch."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed))))
    n = int(rng.choice(np.asarray([n_agents])))
    half = float(initial_position_bound) / 2
    positions = rng.uniform(-half, half, size=(n, 2))
    headings = rng.uniform(-math.pi, math.pi, size=n)
    velocities = 15.0 * np.stack((np.cos(headings), np.sin(headings)), axis=1)
    return np.concatenate((positions, velocities, headings[:, None]), axis=1)


def _components_impl(adjacency):
    batch, n, _ = adjacency.shape
    result = np.empty(batch, dtype=np.int32)
    for b in range(batch):
        seen = np.zeros(n, dtype=np.bool_)
        stack = np.empty(n, dtype=np.int64)
        count = 0
        for source in range(n):
            if seen[source]:
                continue
            count += 1
            seen[source] = True
            stack[0] = source
            length = 1
            while length:
                length -= 1
                current = stack[length]
                for j in range(n):
                    if adjacency[b, current, j] and not seen[j]:
                        seen[j] = True
                        stack[length] = j
                        length += 1
        result[b] = count
    return result


def _sector_minima_impl(distances, sectors, sector_counts):
    batch, n, _ = distances.shape
    result = np.zeros((batch, n, n), dtype=np.bool_)
    for b in range(batch):
        for i in range(n):
            result[b, i, i] = True
            for j in range(n):
                if i == j:
                    continue
                best = True
                for k in range(n):
                    if k != i and sectors[b, i, k] == sectors[b, i, j]:
                        if distances[b, i, k] < distances[b, i, j] or (distances[b, i, k] == distances[b, i, j] and k < j):
                            best = False
                            break
                if best:
                    result[b, i, j] = True
    return result


_components = njit(cache=True)(_components_impl) if njit else _components_impl
_sector_minima = njit(cache=True)(_sector_minima_impl) if njit else _sector_minima_impl


def _actions(policy, parameters, positions, headings, distances, rngs, fallback_counts):
    """Complete-graph actions, matching local heuristic adapters' tie rules."""
    batch, n = positions.shape[:2]
    diagonal = np.arange(n)
    if policy == "fc":
        return np.ones((batch, n, n), dtype=np.bool_)
    if policy == "random":
        probability = np.asarray([p["selection_probability"] for p in parameters])[:, None, None]
        action = np.stack([rng.rand(n, n) for rng in rngs]) < probability
    elif policy == "distance":
        radius = np.asarray([p["radius_m"] for p in parameters])[:, None, None]
        action = distances <= radius
    elif policy in ("nearest", "farthest", "highest_degree"):
        # All degrees are identical on a complete graph, so highest_degree is kNN.
        key = "beta" if policy == "highest_degree" else "k"
        counts = np.minimum(n - 1, np.asarray([p[key] for p in parameters]))
        ranked_distances = -distances if policy == "farthest" else distances.copy()
        ranked_distances[:, diagonal, diagonal] = np.inf
        ranks = np.argsort(ranked_distances, axis=-1, kind="stable")
        action = np.zeros_like(distances, dtype=np.bool_)
        take = np.arange(n)[None, None, :] < counts[:, None, None]
        np.put_along_axis(action, ranks, np.broadcast_to(take, ranks.shape), axis=2)
    elif policy == "mfnn":
        relative = positions[:, None, :, :] - positions[:, :, None, :]
        c, s = np.cos(headings)[:, :, None], np.sin(headings)[:, :, None]
        x = relative[..., 0] * c + relative[..., 1] * s
        y = -relative[..., 0] * s + relative[..., 1] * c
        angle = np.arctan2(y, x)
        counts = np.asarray([p["k"] - 1 for p in parameters], dtype=np.int64)
        sectors = np.minimum(counts[:, None, None] - 1,
                             np.floor((angle + math.pi) * counts[:, None, None] / (2 * math.pi)).astype(np.int64))
        action = _sector_minima(distances, sectors, counts)
    elif policy == "voronoi":
        action = np.zeros((batch, n, n), dtype=np.bool_)
        for b in range(batch):
            points = positions[b]
            fallback = (n < 3 or len(np.unique(points, axis=0)) != n
                        or np.linalg.matrix_rank(points - points[:1]) < 2)
            if not fallback:
                try:
                    diagram = Voronoi(points)
                    for a, c in diagram.ridge_points:
                        action[b, a, c] = action[b, c, a] = True
                except QhullError:
                    fallback = True
            if fallback:
                action[b] = True
                fallback_counts[b] += 1
    else:
        raise ValueError("unsupported policy {}".format(policy))
    action[:, diagonal, diagonal] = True
    return action


def _control(states, action):
    """Mirror get_relative_state/get_acs_control without algebraic rewrites."""
    n = states.shape[1]
    p = (states[:, None, :, :2] - states[:, :, None, :2]).astype(np.float32)
    v = (states[:, None, :, 2:4] - states[:, :, None, 2:4]).astype(np.float32)
    th = (states[:, None, :, 4] - states[:, :, None, 4]).astype(np.float32)
    eps = np.eye(n) * np.finfo(float).eps
    r = np.linalg.norm(p, axis=3) + eps[None, :, :]
    counts = (action + eps[None, :, :]).sum(axis=2)
    psi = (1 + r ** 2) ** (-1 / 3)
    heading_error = np.sin(th)
    u_cs = (5.0 / counts) * (psi * heading_error * action).sum(axis=2)
    sig_nv = 1.0 / (counts * 15.0)
    k1_2r2 = 1.0 / (2 * r ** 2)
    k2_2r = 3.0 / (2 * r)
    v_dot_p = np.einsum("bijk,bijk->bij", v, p)
    r_minus_r0 = r - 60.0
    sin_th_i, cos_th_i = -np.sin(states[:, :, 4]), np.cos(states[:, :, 4])
    dir_dot_p = sin_th_i[:, :, None] * p[..., 0] + cos_th_i[:, :, None] * p[..., 1]
    u_coh = sig_nv * np.sum((k1_2r2 * v_dot_p + k2_2r * r_minus_r0) * dir_dot_p * action, axis=2)
    return np.clip(u_cs + u_coh, -8 / 15, 8 / 15).astype(np.float32)


def _next_state(states, control):
    result = np.empty_like(states)
    result[..., :2] = states[..., :2] + states[..., 2:4] * .1
    # float32 multiplication BEFORE the double-precision heading addition.
    result[..., 4] = states[..., 4] + control * .1
    velocity = (15.0 * np.stack((np.cos(result[..., 4]), np.sin(result[..., 4])), axis=-1)).astype(np.float32)
    result[..., 2:4] = velocity
    return result


def _metric_values(states):
    pos, vel = states[..., :2], states[..., 2:4]
    spatial = np.sqrt(pos.var(axis=1).sum(axis=1)).astype(np.float32)
    unit = vel / np.maximum(np.linalg.norm(vel, axis=2), 1e-12)[..., None]
    phi = np.linalg.norm(unit.mean(axis=1), axis=1).astype(np.float32)
    distances = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
    proximity = distances <= 60.0
    components = _components(proximity).astype(np.float32)
    idx = np.arange(pos.shape[1])
    distances[:, idx, idx] = np.inf
    minimum = distances.min(axis=(1, 2)).astype(np.float32)
    return phi, spatial, components, minimum, distances


def _simulate_chunk(policy, parameters, seeds, initial_states, rng_seeds, steps,
                    *, record_states=False):
    states = np.stack(initial_states).astype(np.float64)
    batch, n = states.shape[:2]
    rec = {name: np.full((batch, steps + 1), np.nan, dtype=np.float32)
           for name in ("phi", "s_ent", "n_comp_r0", "min_pair", "reward", "deg_mean")}
    # Effort means use float64, matching episode_row's converted controls.
    rec["mean_abs_u"] = np.empty((batch, steps), dtype=np.float64)
    rec["mean_square_u"] = np.empty((batch, steps), dtype=np.float64)
    if record_states:
        rec["agent_states"] = np.empty((batch, steps + 1, n, 5), dtype=np.float64)
        rec["control_inputs"] = np.empty((batch, steps, n), dtype=np.float64)
        rec["binary_actions"] = np.empty((batch, steps, n, n), dtype=np.bool_)
        rec["agent_states"][:, 0] = states
    rngs = [np.random.RandomState(seed) for seed in rng_seeds]
    from eval.heuristic_attention_batch import AttentionBatch, POLICIES
    selector = AttentionBatch(policy, parameters, rngs, n) if policy in POLICIES else None
    fallback_counts = np.zeros(batch, dtype=np.int64)
    phi, spatial, comps, minimum, distances = _metric_values(states)
    for name, values in zip(("phi", "s_ent", "n_comp_r0", "min_pair"), (phi, spatial, comps, minimum)):
        rec[name][:, 0] = values
    for t in range(steps):
        action = selector(states) if selector is not None else _actions(policy, parameters, states[..., :2], states[..., 4], distances, rngs, fallback_counts)
        control = _control(states, action)
        rec["mean_abs_u"][:, t] = np.abs(control.astype(np.float64)).mean(axis=1)
        rec["mean_square_u"][:, t] = np.square(control.astype(np.float64)).mean(axis=1)
        rewards = -(1.5 * np.abs(control) + .1 * np.ones((batch, n), dtype=np.float32))
        rec["reward"][:, t + 1] = rewards.sum(axis=1) / n
        rec["deg_mean"][:, t + 1] = (action.sum(axis=(1, 2)) - n) / n
        states = _next_state(states, control)
        phi, spatial, comps, minimum, distances = _metric_values(states)
        for name, values in zip(("phi", "s_ent", "n_comp_r0", "min_pair"), (phi, spatial, comps, minimum)):
            rec[name][:, t + 1] = values
        if record_states:
            rec["agent_states"][:, t + 1] = states
            rec["control_inputs"][:, t] = control
            rec["binary_actions"][:, t] = action
    return rec, fallback_counts


def _validate_environment(environment):
    supplied = {} if environment is None else environment
    if not isinstance(supplied, Mapping) or set(supplied) - set(DEFAULT_ENVIRONMENT):
        raise ValueError("environment supports only n_agents, initial_position_bound and max_steps")
    values = dict(DEFAULT_ENVIRONMENT, **supplied)
    for key in ("n_agents", "max_steps"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < (2 if key == "n_agents" else 1):
            raise ValueError("invalid {}".format(key))
        values[key] = int(value)
    bound = values["initial_position_bound"]
    if isinstance(bound, bool) or not isinstance(bound, (float, int, np.floating, np.integer)) or not np.isfinite(bound) or bound <= 0:
        raise ValueError("initial_position_bound must be positive and finite")
    values["initial_position_bound"] = float(bound)
    return values


def run_batch(specs, seeds, policy_seed=42, *, environment=None, batch_size=32,
              return_series=False, record_states=False):
    """Evaluate basic arms × seeds and return scalar rows in arm-major order.

    Each spec is ``{arm_id, policy, parameters}``; arm_id/parameters are optional.
    Rows carry canonical C2-onset, E1/E2, initial-state hashes and implementation
    metadata. Set return_series for compact scalar trajectories in ``_series``.
    record_states additionally exposes full states/actions/controls for parity
    checks and small exemplars; it should stay false during parameter sweeps.
    """
    environment = _validate_environment(environment)
    if not isinstance(specs, (list, tuple)) or not specs:
        raise ValueError("specs must be a nonempty list")
    if isinstance(policy_seed, bool) or not isinstance(policy_seed, (int, np.integer)) or not 0 <= policy_seed < 2 ** 32:
        raise ValueError("policy_seed must be in [0, 2**32)")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    seeds = list(seeds)
    if not seeds or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or not 0 <= s < 2 ** 32 for s in seeds):
        raise ValueError("seeds must be nonempty integers in [0, 2**32)")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds")
    # The adapter's validated parameter contract does not need a simulator.
    env = SimpleNamespace(config=SimpleNamespace(
        env=SimpleNamespace(dt=.1, periodic_boundary=False),
        control=SimpleNamespace(speed=15.0)),
        episode_position_bound=environment["initial_position_bound"])
    initial_states, initial_hashes, rng_seeds = {}, {}, {}
    for seed in seeds:
        seed = int(seed)
        state = initial_state(seed, environment["n_agents"], environment["initial_position_bound"])
        initial_states[seed] = state
        initial_hashes[seed] = hashlib.sha256(state.tobytes()).hexdigest()
        rng_seeds[seed] = int(np.random.SeedSequence([int(policy_seed), seed]).generate_state(1)[0])
    canonical = []
    ids = set()
    for spec in specs:
        if not isinstance(spec, Mapping) or set(spec) - {"arm_id", "policy", "parameters"}:
            raise ValueError("spec supports only arm_id, policy, parameters")
        policy_name = spec.get("policy")
        if policy_name not in SUPPORTED_POLICIES:
            raise ValueError("unsupported sweep policy {!r}".format(policy_name))
        arm_id = spec.get("arm_id", policy_name)
        if not isinstance(arm_id, str) or not arm_id or arm_id in ids:
            raise ValueError("arm_id must be a nonempty unique string")
        ids.add(arm_id)
        _, metadata = create_policy(policy_name, env, spec.get("parameters", {}), rng_seeds[int(seeds[0])])
        canonical.append((arm_id, policy_name, metadata))
    rows = []
    steps = environment["max_steps"]
    for arm_id, policy, metadata in canonical:
        for begin in range(0, len(seeds), batch_size):
            group = [int(s) for s in seeds[begin:begin + batch_size]]
            rec, fallbacks = _simulate_chunk(policy, [metadata["parameters"]] * len(group), group,
                                             [initial_states[s] for s in group],
                                             [rng_seeds[s] for s in group], steps,
                                             record_states=record_states)
            for b, seed in enumerate(group):
                judged = judge_episode(C2_EVAL_ID, rec["phi"][b], rec["s_ent"][b],
                                       rec["n_comp_r0"][b], rec["reward"][b])
                onset = int(judged["t_fire"])
                success = bool(judged["success"])
                stop = onset if success else steps
                l1, l2 = rec["mean_abs_u"][b], rec["mean_square_u"][b]
                e1, e2 = float(1.5 * l1[:stop].sum()), float(.1 * l2[:stop].sum())
                row = {
                    "arm_id": arm_id, "policy": policy, "parameters": dict(metadata["parameters"]),
                    "implementation_id": metadata["implementation_id"], "status": metadata["status"],
                    "engine_id": ENGINE_ID, "seed": seed, "policy_rng_seed": rng_seeds[seed],
                    "n_agents": environment["n_agents"], "initial_position_bound": environment["initial_position_bound"],
                    "criterion_id": C2_EVAL_ID, "proximity_rule": "distance <= r0",
                    "success": int(success), "t_onset_step": onset,
                    "t_detect_step": int(judged["t_detect"]), "stamp_bound": judged["stamp_bound"],
                    "tc_seconds": onset * .1 if success else np.nan,
                    "E1": e1 if success else np.nan, "E2": e2 if success else np.nan,
                    "J_with_time_penalty": judged["J"],
                    "E1_to_onset_or_horizon": e1, "E2_to_onset_or_horizon": e2,
                    "post_onset_mean_abs_u": float(l1[onset:].mean()) if success and onset < steps else np.nan,
                    "post_onset_mean_u2": float(l2[onset:].mean()) if success and onset < steps else np.nan,
                    "min_pair_full_m": float(rec["min_pair"][b].min()),
                    "min_pair_after_onset_m": float(rec["min_pair"][b, onset:].min()) if success else np.nan,
                    "mean_selected_neighbors": float(np.nanmean(rec["deg_mean"][b])),
                    "initial_state_sha256": initial_hashes[seed], "steps_done": steps,
                    "run_kind": "heuristic_sweep", "voronoi_fallback_count": int(fallbacks[b]),
                }
                if return_series or record_states:
                    row["_series"] = {key: value[b].copy() for key, value in rec.items()}
                rows.append(row)
    return rows


__all__ = ["ENGINE_ID", "SUPPORTED_POLICIES", "DEFAULT_ENVIRONMENT", "run_batch"]
