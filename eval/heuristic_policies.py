"""Local, versioned ACS comparison policies.

The legacy implementations remain untouched. These adapters use the same current
physical positions/headings available over the complete communication graph;
they never change ACS or the convergence criterion. In particular, the attention
policies are *ACS selection adaptations*, not reproductions of their source
controllers. Visual attention's unit-vector score is an explicitly exploratory
local model choice; its original DLN-S equations have not been verified.

Create a fresh policy for each episode, after resetting its environment. All
actions include the environment-required diagonal, also for padded slots; all
off-diagonal selections respect the supplied observation masks.
"""
from collections import deque
import math
from numbers import Real
from typing import Mapping

import numpy as np
from scipy.spatial import QhullError, Voronoi

from baselines import create_baseline


POLICY_NAMES = (
    "fc", "random", "distance", "nearest", "farthest", "voronoi", "mti",
    "highest_degree", "mfnn", "active_search", "gazing_preference",
    "motion_salience", "visual_attention",
)

DEFAULT_PARAMETERS = {
    "fc": {},
    "random": {"selection_probability": 0.5},
    "distance": {"radius_m": 60.0},
    "nearest": {"k": 12},
    "farthest": {"k": 12},
    "voronoi": {},
    "mti": {"k": 12, "radius_m": 60.0, "threshold_a": 0.1, "threshold_b": 0.5},
    "highest_degree": {"beta": 12},
    "mfnn": {"k": 13},
    "active_search": {"time_window": 10, "alignment_enabled": True, "search_enabled": True},
    "gazing_preference": {"theta_g": math.pi / 3, "lambda_coef": 3.0, "beta": 0.5},
    "motion_salience": {
        "motion_salience_threshold": 1.0, "velocity_diff_threshold": 0.2,
        "k_neighbors": 7, "time_interval": 1.0, "scaling_factor": 100.0,
    },
    "visual_attention": {"selection_preference": 1.0, "robot_radius_m": 1.0},
}

POLICY_NOTES = {
    "fc": "All valid external neighbors; the diagonal is the ACS representation of self.",
    "random": "Each eligible directed external edge is independently resampled with probability p each step.",
    "distance": "Physical metric radius in meters, independent of observation normalization; radius is fixed during an episode.",
    "nearest": "k external nearest neighbors; ties resolve by agent index; k clips to availability.",
    "farthest": "k external farthest neighbors; ties resolve by agent index; k clips to availability.",
    "voronoi": "Euclidean physical Voronoi adjacency. Fewer than three, duplicate, collinear, or Qhull-failing points fall back to all valid neighbors.",
    "mti": "Legacy TOP/MET switching adapted to ACS; physical metric radius is converted to legacy normalized units. Original paper equation fidelity is not certified.",
    "highest_degree": "Descending eligible incoming degree, then nearest distance/index. On a complete graph degrees tie, so this duplicates nearest(beta).",
    "mfnn": "k includes self: select at most one external nearest neighbor in each of k-1 body-frame angular sectors.",
    "active_search": "Legacy bearing-history selection only. No FoV filter or isolated-agent search rotation is added; time_window beyond 2 only changes stored history. This is not the original Active Search controller.",
    "gazing_preference": "Legacy body-frame preference sampling only; beta is documented but unused by selection. ACS replaces the source paper's separate positional/gaze forces; original milling dynamics are not reproduced.",
    "motion_salience": "Local common-world LOS variant with an actual tau-second lag. This is an ACS selection adaptation; original full equations remain unverified.",
    "visual_attention": "Exploratory local unit-vector score, not verified original DLN-S. Physical visual angle and known heading/speed replace dead legacy velocity logic; no self candidate is sampled.",
}


def _real(value, key, minimum=None, maximum=None, strict=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number".format(key))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("{} must be finite".format(key))
    if minimum is not None and (number <= minimum if strict else number < minimum):
        raise ValueError("{} is below its allowed range".format(key))
    if maximum is not None and number > maximum:
        raise ValueError("{} is above its allowed range".format(key))
    return number


def _integer(value, key, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("{} must be an integer".format(key))
    number = int(value)
    if number < minimum:
        raise ValueError("{} must be >= {}".format(key, minimum))
    return number


def _parameters(name, supplied):
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, Mapping):
        raise ValueError("parameters must be a mapping")
    unknown = set(supplied) - set(DEFAULT_PARAMETERS[name])
    if unknown:
        raise ValueError("Unknown {} parameters: {}".format(name, sorted(map(str, unknown))))
    values = dict(DEFAULT_PARAMETERS[name])
    values.update(supplied)
    for key, value in list(values.items()):
        if key in ("k", "beta") and name != "gazing_preference":
            values[key] = _integer(value, key, 2 if name == "mfnn" else 1)
        elif key in ("k_neighbors", "time_window"):
            values[key] = _integer(value, key)
        elif key in ("alignment_enabled", "search_enabled"):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("{} must be boolean".format(key))
            values[key] = bool(value)
        elif key in ("selection_probability", "beta"):
            values[key] = _real(value, key, 0, 1)
        elif key == "theta_g":
            values[key] = _real(value, key, -math.pi / 2, math.pi / 2)
        elif key in ("threshold_a", "threshold_b"):
            values[key] = _real(value, key, 0, math.pi)
        elif key == "motion_salience_threshold":
            values[key] = _real(value, key, 0)
        else:
            values[key] = _real(value, key, 0, strict=True)
    return values


def _snapshot(env, obs):
    """Read current physical geometry, using masks from the policy observation."""
    padding = np.asarray(obs["padding_mask"], dtype=bool)
    n = len(padding)
    mask = np.asarray(obs["neighbor_masks"], dtype=bool)
    if mask.shape != (n, n):
        raise ValueError("neighbor_masks must be square and match padding_mask")
    states = np.asarray(env.state["agent_states"], dtype=float)
    if states.ndim != 2 or states.shape[0] != n or states.shape[1] < 5:
        raise ValueError("env.state agent_states must have shape (N, >=5)")
    if not np.isfinite(states[padding, :5]).all():
        raise ValueError("active physical states must be finite")
    positions, headings = states[:, :2], states[:, 4]
    relative = positions[None, :, :] - positions[:, None, :]
    c, s = np.cos(headings)[:, None], np.sin(headings)[:, None]
    body = np.stack((relative[..., 0] * c + relative[..., 1] * s,
                     -relative[..., 0] * s + relative[..., 1] * c), axis=-1)
    valid = mask & padding[:, None] & padding[None, :]
    external = valid.copy()
    np.fill_diagonal(external, False)
    return positions, headings, relative, body, np.linalg.norm(relative, axis=-1), padding, external


def _action(n):
    return np.eye(n, dtype=np.int8)


def _rank(ids, distances, count, farthest=False):
    order = np.lexsort((ids, -distances if farthest else distances))
    return ids[order[:min(count, len(ids))]]


class _LocalPolicy:
    def __init__(self, name, env, parameters, seed, metadata):
        self.name, self.env, self.parameters, self.seed = name, env, parameters, seed
        self.metadata = metadata
        self.reset()

    def reset(self):
        self.rng = np.random.RandomState(self.seed)
        if self.name == "voronoi":
            self.fallback_count = 0
            self.metadata["voronoi_fallback_count"] = 0

    def set_env(self, env):
        self.env = env


class _GraphPolicy(_LocalPolicy):
    def __call__(self, obs):
        positions, _, _, body, distances, padding, valid = _snapshot(self.env, obs)
        n = len(padding)
        action = _action(n)
        p = self.parameters
        if self.name == "fc":
            action |= valid.astype(np.int8)
        elif self.name == "random":
            action |= (valid & (self.rng.rand(n, n) < p["selection_probability"])).astype(np.int8)
        elif self.name == "distance":
            action |= (valid & (distances <= p["radius_m"])).astype(np.int8)
        elif self.name == "voronoi":
            active = np.flatnonzero(padding)
            points = positions[active]
            # Complete-graph fallback is explicit, deterministic, and unperturbed.
            fallback = (len(active) < 3 or len(np.unique(points, axis=0)) != len(active)
                        or np.linalg.matrix_rank(points - points[:1]) < 2)
            if not fallback:
                try:
                    diagram = Voronoi(points)
                    adj = np.zeros_like(valid)
                    for a, b in diagram.ridge_points:
                        adj[active[a], active[b]] = adj[active[b], active[a]] = True
                    action |= (valid & adj).astype(np.int8)
                except QhullError:
                    fallback = True
            if fallback:
                self.fallback_count = getattr(self, "fallback_count", 0) + 1
                self.metadata["voronoi_fallback_count"] = self.fallback_count
                action |= valid.astype(np.int8)
        else:
            degrees = valid.sum(axis=0)
            for i in np.flatnonzero(padding):
                ids = np.flatnonzero(valid[i])
                if not len(ids):
                    continue
                if self.name in ("nearest", "farthest"):
                    chosen = _rank(ids, distances[i, ids], p["k"], self.name == "farthest")
                elif self.name == "highest_degree":
                    order = np.lexsort((ids, distances[i, ids], -degrees[ids]))
                    chosen = ids[order[:p["beta"]]]
                elif self.name == "mfnn":
                    angles = np.arctan2(body[i, ids, 1], body[i, ids, 0])
                    sectors = p["k"] - 1
                    membership = np.minimum(sectors - 1, np.floor((angles + math.pi) * sectors / (2 * math.pi)).astype(int))
                    chosen = []
                    for sector in range(sectors):
                        candidates = ids[membership == sector]
                        if len(candidates):
                            chosen.extend(_rank(candidates, distances[i, candidates], 1))
                else:
                    raise RuntimeError("Unhandled graph policy {}".format(self.name))
                action[i, chosen] = 1
        return action


class _LegacyAdapter(_LocalPolicy):
    """Preserve audited legacy selection rules in normalized body coordinates."""
    def __init__(self, name, env, parameters, seed, metadata):
        super().__init__(name, env, parameters, seed, metadata)
        args = dict(parameters)
        if name == "mti":
            radius = args.pop("radius_m")
            args["distance_threshold"] = radius / (float(env.episode_position_bound) / 2)
        self.delegate = create_baseline(name, seed=seed, **args)
        if hasattr(self.delegate, "reset"):
            self.delegate.reset()
        if hasattr(self.delegate, "set_env"):
            self.delegate.set_env(env)

    def reset(self):
        super().reset()
        if hasattr(self, "delegate"):
            self.delegate.reset()
            self.delegate.rng = np.random.RandomState(self.seed)

    def __call__(self, obs):
        _, headings, _, body, _, padding, _ = _snapshot(self.env, obs)
        relative_heading = headings[None, :] - headings[:, None]
        scaled = body / (float(self.env.episode_position_bound) / 2)
        local = np.concatenate((scaled, np.cos(relative_heading)[..., None], np.sin(relative_heading)[..., None]), axis=-1)
        adapted = dict(obs, local_agent_infos=local, padding_mask=padding)
        return self.delegate(adapted)

    def __getattr__(self, name):
        delegate = self.__dict__.get("delegate")
        if delegate is not None:
            return getattr(delegate, name)
        raise AttributeError(name)


class _MotionSaliencePolicy(_LocalPolicy):
    def reset(self):
        super().reset()
        self.history_steps = int(round(self.parameters["time_interval"] / float(self.env.config.env.dt)))
        self.direction_history = deque(maxlen=self.history_steps + 1)
        self.agent_states = None
        self.target_neighbors = None
        self.prev_directions = None
        self.last_salience = None

    def __call__(self, obs):
        _, headings, relative, _, distances, padding, valid = _snapshot(self.env, obs)
        n = len(padding)
        if self.agent_states is None or len(self.agent_states) != n:
            self.reset()
            self.agent_states = np.zeros(n, dtype=np.int8)
            self.target_neighbors = np.full(n, -1, dtype=int)
        directions = relative / np.maximum(distances[..., None], 1e-12)
        salience = np.zeros((n, n))
        if len(self.direction_history) >= self.history_steps:
            past = self.direction_history[-self.history_steps]
            dot = np.sum(directions * past, axis=-1)
            salience = np.arccos(np.clip(dot, -1, 1)) / self.parameters["time_interval"] * self.parameters["scaling_factor"]
            # Coincident points have no bearing; do not invent pi/2 motion.
            salience[(distances <= 1e-12) | (np.linalg.norm(past, axis=-1) <= 1e-12)] = 0
        self.last_salience = salience
        speed = float(self.env.config.control.speed)
        velocities = speed * np.stack((np.cos(headings), np.sin(headings)), axis=-1)
        action = _action(n)
        for i in np.flatnonzero(padding):
            candidates = np.flatnonzero(valid[i])
            if not len(candidates):
                self.agent_states[i], self.target_neighbors[i] = 0, -1
                continue
            nearest = _rank(candidates, distances[i, candidates], self.parameters["k_neighbors"])
            if self.agent_states[i] == 0:
                target = nearest[np.argmax(salience[i, nearest])]
                if salience[i, target] > self.parameters["motion_salience_threshold"]:
                    self.agent_states[i], self.target_neighbors[i] = 1, target
            else:
                target = self.target_neighbors[i]
                if target < 0 or not valid[i, target] or np.linalg.norm(velocities[i] - velocities[target]) < self.parameters["velocity_diff_threshold"]:
                    self.agent_states[i], self.target_neighbors[i] = 0, -1
            if self.agent_states[i] == 0:
                action[i, nearest] = 1
            else:
                action[i, self.target_neighbors[i]] = 1
        self.direction_history.append(directions.copy())
        self.prev_directions = directions.copy()
        return action


class _VisualAttentionPolicy(_LocalPolicy):
    def reset(self):
        super().reset()
        self.prev_visual_angles = None
        self.prev_chis = None
        self.last_chis = None
        self.last_velocities = None
        self.last_scores = None

    def __call__(self, obs):
        _, headings, relative, _, distances, padding, valid = _snapshot(self.env, obs)
        n = len(padding)
        if self.prev_visual_angles is not None and self.prev_visual_angles.shape != (n, n):
            self.reset()
        radius = self.parameters["robot_radius_m"]
        angles = 2 * np.arctan2(radius, np.maximum(distances, 1e-12))
        directions = relative / np.maximum(distances[..., None], 1e-12)
        unit_velocities = np.stack((np.cos(headings), np.sin(headings)), axis=-1)
        chis = np.clip((1 + np.sum(directions * unit_velocities[None, :, :], axis=-1)) / 2, 0, 1)
        self.last_chis = chis
        self.last_velocities = unit_velocities * float(self.env.config.control.speed)
        scores = np.zeros((n, n))
        if self.prev_visual_angles is not None:
            dt = float(self.env.config.env.dt)
            decline = np.maximum(0, (self.prev_visual_angles - angles) / np.maximum(self.prev_visual_angles, 1e-12) / dt)
            scores = decline * self.prev_chis * chis
        self.last_scores = scores
        action = _action(n)
        for i in np.flatnonzero(padding):
            candidates = np.flatnonzero(valid[i])
            if not len(candidates):
                continue
            # Divide before power to keep even large finite alpha overflow-safe.
            raw = scores[i, candidates]
            maximum = raw.max()
            weights = (raw / maximum) ** self.parameters["selection_preference"] if maximum > 0 else np.zeros(len(candidates))
            total = weights.sum()
            probabilities = weights / total if total > 0 else np.full(len(candidates), 1 / len(candidates))
            selected = self.rng.choice(candidates, p=probabilities)
            action[i, selected] = 1
        self.prev_visual_angles = angles.copy()
        self.prev_chis = chis.copy()
        return action


def create_policy(name, env, parameters=None, seed=0):
    """Return ``(episode_policy, JSON-serializable implementation_metadata)``.

    Parameters are overrides of DEFAULT_PARAMETERS, checked before construction.
    Radii are meters, angles radians, time_interval seconds, velocity differences
    m/s. For MST the interval must be an integer multiple of the environment dt;
    warmup uses ordinary kNN until the full lag has been observed.
    """
    if not isinstance(name, str) or name not in POLICY_NAMES:
        raise ValueError("Unknown policy {!r}; choose from {}".format(name, POLICY_NAMES))
    seed = _integer(seed, "seed", 0)
    if seed >= 2 ** 32:
        raise ValueError("seed must be smaller than 2**32")
    p = _parameters(name, parameters)
    dt = _real(env.config.env.dt, "env.dt", 0, strict=True)
    _real(env.config.control.speed, "control.speed", 0, strict=True)
    if env.config.env.periodic_boundary:
        raise ValueError("Local paper-comparison policies require nonperiodic geometry")
    bound = _real(env.episode_position_bound, "episode_position_bound", 0, strict=True)
    status = "local_acs_baseline"
    if name in ("mti", "active_search", "gazing_preference", "motion_salience"):
        status = "acs_selection_adaptation"
    if name == "visual_attention":
        status = "exploratory_acs_adaptation"
    implementation_id = "local_{}_v1".format(name)
    if name == "visual_attention":
        implementation_id = "local_visual_attention_unit_vectors_v1"
    elif name == "motion_salience":
        implementation_id = "local_motion_salience_world_lag_v1"
    metadata = {
        "policy": name, "implementation_id": implementation_id,
        "status": status, "parameters": dict(p), "seed": seed,
        "notes": POLICY_NOTES[name],
        "state_access": "current env physical positions/headings, all-to-all available; velocities derived from configured constant speed and heading",
        "frame": "physical Euclidean geometry; body frame for directional rules",
        "tie_break": "agent index after primary criteria (legacy MTI retains its original argpartition)",
        "episode_lifecycle": "fresh object per episode, explicit reset supported",
        "original_full_controller_reproduced": False,
    }
    if name in ("distance", "mti"):
        metadata["radius_normalized_legacy"] = 2 * p["radius_m"] / bound
    if name == "voronoi":
        metadata["degenerate_fallback"] = "all_valid_neighbors"
        metadata["voronoi_fallback_count"] = 0
    if name == "motion_salience":
        lag = p["time_interval"] / dt
        if lag < 1 or not np.isclose(lag, round(lag), rtol=0, atol=1e-9):
            raise ValueError("time_interval must be an integer multiple of env.dt, and >= env.dt")
        metadata.update({"frame": "common world frame line-of-sight directions", "history_steps": int(round(lag)),
                         "warmup": "ordinary kNN until tau seconds of history exist", "original_equations_verified": False})
        policy = _MotionSaliencePolicy(name, env, p, seed, metadata)
    elif name == "visual_attention":
        metadata.update({"original_equations_verified": False,
                         "local_model_choice": "unit vectors are a local exploratory choice, not verified original DLN-S",
                         "formula": "theta=2*atan(radius_m/distance_m); chi=(1+unit(v_j).unit(p_j-p_i))/2; c=max(0,(theta_prev-theta)/(theta_prev*dt))*chi_prev*chi; probability proportional to c**alpha; uniform external fallback"})
        policy = _VisualAttentionPolicy(name, env, p, seed, metadata)
    elif name in ("mti", "active_search", "gazing_preference"):
        policy = _LegacyAdapter(name, env, p, seed, metadata)
    else:
        policy = _GraphPolicy(name, env, p, seed, metadata)
    return policy, metadata
