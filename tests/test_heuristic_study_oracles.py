"""Independent geometry/statistical oracles for the seven-rule local study.

Reference graphs are constructed with scalar physical squared distances, cone
dot products, and perpendicular-bisector halfplanes. They do not call the policy
ranking/sector helpers or SciPy Voronoi/Delaunay as their oracle.
"""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from eval.heuristic_policies import DEFAULT_PARAMETERS, create_policy


NAMES = ("random", "distance", "nearest", "farthest", "voronoi", "highest_degree", "mfnn")


def fixture(points, headings=None, mask=None, padding=None, L=250.):
    points = np.asarray(points, dtype=float)
    n = len(points)
    headings = np.zeros(n) if headings is None else np.asarray(headings, dtype=float)
    padding = np.ones(n, dtype=bool) if padding is None else np.asarray(padding, dtype=bool)
    mask = np.ones((n, n), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    states = np.column_stack((points, 15*np.cos(headings), 15*np.sin(headings), headings))
    env = SimpleNamespace(state={"agent_states": states}, episode_position_bound=L,
                          config=SimpleNamespace(env=SimpleNamespace(dt=.1, periodic_boundary=False),
                                                 control=SimpleNamespace(speed=15.)))
    obs = {"neighbor_masks": mask, "padding_mask": padding}
    return env, obs


def distance2(points, i, j):
    return sum((float(points[i][axis])-float(points[j][axis]))**2 for axis in (0, 1))


def independent_voronoi(points):
    """Pair bisector has a positive-length interval closest to i/j iff ridge.

    Parameterize its points as midpoint + t*perpendicular(pj-pi). Every other
    site's Voronoi inequality is a half-line in t. Nonempty positive-length
    intersection means a shared ridge; an isolated vertex is not an edge.
    """
    p = np.asarray(points, dtype=float)
    n = len(p)
    graph = np.eye(n, dtype=np.int8)
    for i in range(n):
        for j in range(i+1, n):
            midpoint = (p[i]+p[j])/2
            delta = p[j]-p[i]
            perpendicular = np.array([-delta[1], delta[0]])
            lower, upper = -math.inf, math.inf
            feasible = True
            for k in range(n):
                if k in (i, j):
                    continue
                other = p[k]-p[i]
                coefficient = float(2*perpendicular.dot(other))
                limit = float(p[k].dot(p[k])-p[i].dot(p[i])-2*midpoint.dot(other))
                if abs(coefficient) < 1e-10:
                    if limit < -1e-8:
                        feasible = False
                        break
                elif coefficient > 0:
                    upper = min(upper, limit/coefficient)
                else:
                    lower = max(lower, limit/coefficient)
            if feasible and upper-lower > 1e-9:
                graph[i, j] = graph[j, i] = 1
    return graph


def physical_oracle(name, points, headings, obs, parameters):
    n = len(points)
    result = np.eye(n, dtype=np.int8)
    available = obs["neighbor_masks"] & obs["padding_mask"][:, None] & obs["padding_mask"][None, :]
    np.fill_diagonal(available, False)
    incoming = [sum(bool(available[i, j]) for i in range(n)) for j in range(n)]
    if name == "voronoi":
        active = list(np.flatnonzero(obs["padding_mask"]))
        graph = independent_voronoi(np.asarray(points)[active])
        for a, i in enumerate(active):
            for b, j in enumerate(active):
                if i != j and available[i, j] and graph[a, b]:
                    result[i, j] = 1
        return result
    for i in range(n):
        candidates = [j for j in range(n) if available[i, j]]
        if name == "distance":
            selected = [j for j in candidates if distance2(points, i, j) <= parameters["radius_m"]**2]
        elif name in ("nearest", "farthest"):
            sign = -1 if name == "farthest" else 1
            selected = sorted(candidates, key=lambda j: (sign*distance2(points, i, j), j))[:parameters["k"]]
        elif name == "highest_degree":
            selected = sorted(candidates, key=lambda j: (-incoming[j], distance2(points, i, j), j))[:parameters["beta"]]
        elif name == "mfnn":
            count = parameters["k"]-1
            selected = []
            # Interior cone membership via dot product to the cone bisector;
            # independently avoids the implementation's atan2/floor partition.
            for sector in range(count):
                center = headings[i]-math.pi+(sector+.5)*2*math.pi/count
                direction = np.array([math.cos(center), math.sin(center)])
                half_angle_cos = math.cos(math.pi/count)
                inside = []
                for j in candidates:
                    vector = np.asarray(points[j])-np.asarray(points[i])
                    radius = math.sqrt(distance2(points, i, j))
                    if float(vector.dot(direction)) > radius*half_angle_cos + 1e-10:
                        inside.append(j)
                if inside:
                    selected.append(min(inside, key=lambda j: (distance2(points, i, j), j)))
        else:
            raise AssertionError(name)
        result[i, selected] = 1
    return result


class PhysicalStudyOracleTest(unittest.TestCase):
    def test_six_deterministic_rules_against_independent_oracles(self):
        rng = np.random.RandomState(1103)
        for trial in range(12):
            n = 11
            points = rng.uniform(-125., 125., (n, 2))
            headings = rng.uniform(-math.pi, math.pi, n)
            padding = np.array([True]*9+[False]*2)
            mask = rng.uniform(size=(n, n)) > .3  # Directed sparse case too.
            env, obs = fixture(points, headings, mask, padding)
            configs = [("distance", {"radius_m": r}) for r in (20., 60., 125.)]
            configs += [(name, {"k": k}) for name in ("nearest", "farthest") for k in (1, 4, 19)]
            configs += [("highest_degree", {"beta": k}) for k in (1, 4, 19)]
            configs += [("mfnn", {"k": sectors+1}) for sectors in (1, 2, 3, 4, 7, 12, 19)]
            configs += [("voronoi", {})]
            for name, parameters in configs:
                with self.subTest(trial=trial, name=name, parameters=parameters):
                    policy, _ = create_policy(name, env, parameters, seed=99)
                    actual = policy(obs)
                    expected = physical_oracle(name, points, headings, obs, parameters)
                    np.testing.assert_array_equal(actual, expected)

    def test_rigid_translation_rotation_invariance(self):
        rng = np.random.RandomState(93)
        p = rng.uniform(-125., 125., (20, 2))
        h = rng.uniform(-math.pi, math.pi, 20)
        for rotation in (.371, 1.413, -2.112):
            R = np.array([[math.cos(rotation), -math.sin(rotation)],
                          [math.sin(rotation), math.cos(rotation)]])
            moved = p @ R.T + [1734.9, -884.1]
            env, obs = fixture(p, h)
            transformed, obs2 = fixture(moved, h+rotation)
            for name in NAMES:
                with self.subTest(rotation=rotation, name=name):
                    a, _ = create_policy(name, env, seed=71)
                    b, _ = create_policy(name, transformed, seed=71)
                    np.testing.assert_array_equal(a(obs), b(obs2))

    def test_distance_boundary_inclusive_and_k_ties_index_order(self):
        # All four candidates are exactly 60 m away; distance includes boundary,
        # rank selectors choose the two lowest indices deterministically.
        p = [[0, 0], [60, 0], [0, 60], [-60, 0], [0, -60]]
        env, obs = fixture(p)
        rule, _ = create_policy("distance", env, {"radius_m": 60.})
        self.assertEqual(set(np.flatnonzero(rule(obs)[0])), {0, 1, 2, 3, 4})
        for name, params in (("nearest", {"k": 2}), ("farthest", {"k": 2}),
                             ("highest_degree", {"beta": 2})):
            with self.subTest(name=name):
                rule, _ = create_policy(name, env, params)
                self.assertEqual(set(np.flatnonzero(rule(obs)[0])), {0, 1, 2})

    def test_mfnn_occupied_cone_and_equal_distance_ties(self):
        # 4 equal sectors, one empty; one tie in first quadrant resolved by id.
        p = [[0, 0], [3, 4], [4, 3], [20, 1], [-3, 4], [-3, -4]]
        env, obs = fixture(p)
        rule, _ = create_policy("mfnn", env, {"k": 5})
        self.assertEqual(set(np.flatnonzero(rule(obs)[0])), {0, 1, 4, 5})
        self.assertLessEqual(int((rule(obs)[0] != 0).sum())-1, 4)

    def test_voronoi_cocircular_square_has_no_diagonal_ridge(self):
        p = [[0, 0], [10, 0], [10, 10], [0, 10]]
        env, obs = fixture(p)
        rule, _ = create_policy("voronoi", env)
        expected = np.array([[1, 1, 0, 1], [1, 1, 1, 0],
                             [0, 1, 1, 1], [1, 0, 1, 1]], dtype=np.int8)
        np.testing.assert_array_equal(rule(obs), expected)

    def test_parameter_endpoint_reductions(self):
        points = np.random.RandomState(7).normal(size=(20, 2))*90.
        env, obs = fixture(points)
        fc, _ = create_policy("fc", env)
        expected_fc = fc(obs)
        for name, parameters in (("random", {"selection_probability": 1.}),
                                 ("nearest", {"k": 19}),
                                 ("farthest", {"k": 19}),
                                 ("highest_degree", {"beta": 19})):
            with self.subTest(name=name):
                policy, _ = create_policy(name, env, parameters)
                np.testing.assert_array_equal(policy(obs), expected_fc)
        none, _ = create_policy("random", env, {"selection_probability": 0.})
        np.testing.assert_array_equal(none(obs), np.eye(20, dtype=np.int8))
        one_sector, _ = create_policy("mfnn", env, {"k": 2})
        nearest_one, _ = create_policy("nearest", env, {"k": 1})
        np.testing.assert_array_equal(one_sector(obs), nearest_one(obs))

    def test_random_frequency_and_cross_edge_independence(self):
        p = np.random.RandomState(71).uniform(-125., 125., (7, 2))
        mask = np.ones((7, 7), dtype=bool)
        mask[0, 2] = mask[1, 3] = False
        padding = np.array([True]*6+[False])
        env, obs = fixture(p, mask=mask, padding=padding)
        valid = mask & padding[:, None] & padding[None, :]
        np.fill_diagonal(valid, False)
        for probability in (.1, .5, .9):
            rule, _ = create_policy("random", env, {"selection_probability": probability}, seed=702)
            samples = np.stack([rule(obs) for _ in range(4000)])
            eligible = samples[:, valid].astype(float)
            frequencies = eligible.mean(axis=0)
            tolerance = 6*math.sqrt(probability*(1-probability)/len(samples))
            self.assertTrue(np.all(np.abs(frequencies-probability) < tolerance))
            # Per-edge Bernoulli independence also means consecutive draws and
            # different edges have expected joint probability p^2.
            joint = (eligible[:, 0]*eligible[:, 1]).mean()
            self.assertLess(abs(joint-probability**2), .035)
            temporal = (eligible[1:, 0]*eligible[:-1, 0]).mean()
            self.assertLess(abs(temporal-probability**2), .035)
            invalid = ~valid
            np.fill_diagonal(invalid, False)
            self.assertFalse(samples[:, invalid].any())

    def test_complete_graph_degree_equals_knn_on_actual_acs_trajectories(self):
        # Algebraically the graphs are identical at every state, so deterministic
        # ACS transitions with identical initial state must remain identical.
        # These paired trajectories test that the production integration obeys it.
        from envs.env import NeighborSelectionFlockingEnv, config_to_env_input
        from eval.heuristics import manuscript_config
        cfg = manuscript_config({"n_agents": 20, "max_steps": 160,
                                 "initial_position_bound": 250.})
        for k in (1, 12, 19):
            e1 = NeighborSelectionFlockingEnv(config_to_env_input(cfg, seed_id=17))
            e2 = NeighborSelectionFlockingEnv(config_to_env_input(cfg, seed_id=17))
            o1, o2 = e1.reset(), e2.reset()
            p1, _ = create_policy("nearest", e1, {"k": k}, seed=17)
            p2, _ = create_policy("highest_degree", e2, {"beta": k}, seed=17)
            for step in range(160):
                with self.subTest(k=k, step=step):
                    a1, a2 = p1(o1), p2(o2)
                    np.testing.assert_array_equal(a1, a2)
                    o1, r1, d1, _ = e1.step(a1)
                    o2, r2, d2, _ = e2.step(a2)
                    np.testing.assert_array_equal(e1.state["agent_states"], e2.state["agent_states"])
                    self.assertEqual((r1, d1), (r2, d2))

    def test_nominal_defaults_match_documented_first_two_groups(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root/"eval/heuristic_configs/manuscript_nominal.json").read_text())
        for name in NAMES:
            merged = dict(DEFAULT_PARAMETERS[name])
            merged.update(config["policies"][name])
            self.assertEqual(merged, DEFAULT_PARAMETERS[name])
        self.assertEqual(DEFAULT_PARAMETERS["nearest"]["k"], 12)
        self.assertEqual(DEFAULT_PARAMETERS["farthest"]["k"], 12)
        self.assertEqual(DEFAULT_PARAMETERS["distance"]["radius_m"], 60.)
        self.assertEqual(DEFAULT_PARAMETERS["mfnn"]["k"]-1, 12)
        guide = (root/"docs/heuristic-guide.html").read_text()
        self.assertIn("ids:['random','distance','nearest','farthest']", guide)
        self.assertIn("ids:['voronoi','highest_degree','mfnn']", guide)
        self.assertIn("실제 기본값 12구역(k=13)", guide)


if __name__ == "__main__":
    unittest.main()
