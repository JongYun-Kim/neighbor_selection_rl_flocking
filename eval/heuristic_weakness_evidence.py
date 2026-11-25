"""Episode-level evidence for the per-rule weaknesses in the visual report.

Stages (each reads the previous stages' outputs under OUT/data):
  features  per-episode features from the stored 6000-step series of every key setting
  resim     re-simulate failures and samples with the study runner (bit-identical to the
            stored trajectories) and compute trajectory metrics (straggler geometry,
            selection churn, turn saturation, milling, MTI/MST mode counts)
  extra     trajectory metrics of the stored default runs of the state/attention rules
  residual  each method's success-first setting on 40 seeds: per-step |u| and selection churn -> data/residual*
  interventions  k-NN k=15 failures: who has to select whom for a straggler to return; FC with a displaced
            straggler; successful k=15 runs that split again after the verdict -> data/interventions.json
  stats     every statistic quoted by the report -> data/stats.json
  examples  numbers for the trajectory examples quoted by the report -> data/examples.json
  figures   evidence figures (PNG)
  manifest  sha256 of data, figures and this file -> MANIFEST.json

Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_weakness_evidence --stage all
"""
import argparse
import csv
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
OUT = S / 'weakness_evidence_20261119'
DATA = OUT / 'data'
SEEDS = np.arange(1500, 2000)
R0, UMAX = 60.0, 8 / 15
ENV = dict(n_agents=20, initial_position_bound=250.0, max_steps=6000)
FINAL = S / 'final/episodes.csv'
MTI_EP = S / 'mti_dense_20261112/final/episodes.csv'
DENSE_EP = S / 'attention_dense_20261112/final/episodes.csv'
MST_DENSE = 'dense_motion_salience_eedceba16b'
MTI_BEST = {'k': 18, 'radius_m': 190.0, 'threshold_a': 0.1, 'threshold_b': 0.5}
MTI_K17 = {'k': 17, 'radius_m': 120.0, 'threshold_a': 0.1, 'threshold_b': 0.5}
MST_BEST = {'k_neighbors': 19, 'motion_salience_threshold': 300.0, 'time_interval': 1.0,
            'velocity_diff_threshold': 0.2, 'scaling_factor': 100.0}


# ----------------------------------------------------------------------------- geometry

def comps(p):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    return connected_components(csr_matrix(d <= R0), directed=False)


def milling(states):
    """|sum of angular momenta about the centroid| / sum of their magnitudes (0 = none, 1 = rigid mill)."""
    p, v = states[..., :2], states[..., 2:4]
    c = p - p.mean(-2, keepdims=True)
    cross = c[..., 0] * v[..., 1] - c[..., 1] * v[..., 0]
    return np.abs(cross.sum(-1)) / (np.linalg.norm(c, axis=-1) * np.linalg.norm(v, axis=-1)).sum(-1)


def polar(states):
    return np.abs(np.exp(1j * states[..., 4]).mean(-1))


# ----------------------------------------------------------------------------- re-simulation

def run(policy, params, seed, log_modes=False):
    """One episode with the study runner; optional per-step MTI modes or MST focus flags."""
    from eval.common import rollout
    from eval.heuristic_policies import create_policy
    from eval.heuristics import manuscript_config
    cfg = manuscript_config(ENV)
    policy_seed = int(np.random.SeedSequence([42, seed]).generate_state(1)[0])
    modes = []

    def factory(env):
        p, _ = create_policy(policy, env, params, policy_seed)
        if not log_modes:
            return p
        target = p.__dict__.get('delegate', p)

        def wrapped(obs):
            action = p(obs)
            state = getattr(target, 'modes', None)
            if state is None:
                state = getattr(target, 'agent_states', None)
            modes.append(np.array(state[:20]).copy())
            return action
        return wrapped
    rec, _, _, _ = rollout(None, cfg, seed, pos_stride=10, extra_meta={}, policy_factory=factory, proximity_inclusive=True)
    if log_modes:
        rec['modes'] = np.array(modes)
    return rec


def metrics(rec):
    st, act, u = rec['agent_states'], rec['binary_actions'], rec['control_inputs']
    T = act.shape[0]
    idx = np.arange(20)
    a = act.copy()
    a[:, idx, idx] = False
    out = {'phi_check': float(rec['phi'][-1]), 'sent_check': float(rec['s_ent'][-1])}
    n, lab = comps(st[-1, :, :2])
    sizes = np.bincount(lab)
    out['final_sizes'] = sorted(map(int, sizes), reverse=True)
    if n >= 2:
        big = np.argmax(sizes)
        A, B = lab == big, lab != big
        h = np.angle(np.exp(1j * st[-1, A, 4]).mean())
        rel = st[-1, B, :2] - st[-1, A, :2].mean(0)
        out['small_along'] = float(np.median(rel @ np.array([np.cos(h), np.sin(h)])))
        out['small_cross'] = float(np.median(rel @ np.array([-np.sin(h), np.cos(h)])))
        out['small_heading_diff_deg'] = float(np.degrees(np.angle(np.exp(1j * st[-1, B, 4]).mean() / np.exp(1j * h))))
        sampled = st[::10]
        gaps = np.linalg.norm(sampled[:, A][:, :, None, :2] - sampled[:, B][:, None, :, :2], axis=-1).min((1, 2))
        out['gap_min_end'] = float(gaps[-1])
        within = np.flatnonzero(gaps <= R0)
        out['split_time'] = int(within[-1]) if len(within) else -1
        late = a[T - 1000:T]
        out['big_to_small'] = float(late[:, A][:, :, B].sum((1, 2)).mean())
        out['small_to_big'] = float(late[:, B][:, :, A].sum((1, 2)).mean() / B.sum())
    late = slice(T - 1000, T)
    out['milling_late'] = float(milling(st[-1000:]).mean())
    out['polar_late'] = float(polar(st[-1000:]).mean())
    out['milling_early'] = float(milling(st[:600]).mean())
    d = np.linalg.norm(st[-1, :, None, :2] - st[-1, None, :, :2], axis=-1)
    d[idx, idx] = np.inf
    out['nn_lt1m_end'] = int((d.min(1) < 1).sum())
    out['churn_early'] = float((a[1:600] != a[:599]).sum((1, 2)).mean() / 380)
    out['churn_late'] = float((a[T - 999:T] != a[T - 1000:T - 1]).sum((1, 2)).mean() / 380)
    out['sat_early'] = float((np.abs(u[:600]) >= UMAX * 0.999).mean())
    out['sat_late'] = float((np.abs(u[late]) >= UMAX * 0.999).mean())
    out['absu_late'] = float(np.abs(u[late]).mean())
    indeg, outdeg = a.sum(1), a.sum(2)
    out['indeg0_frac_early'] = float((indeg[:600] == 0).mean())
    out['indeg0_frac_late'] = float((indeg[late] == 0).mean())
    out['outdeg0_frac_late'] = float((outdeg[late] == 0).mean())
    out['outdeg_early'] = float(outdeg[:300].mean())
    out['outdeg_late'] = float(outdeg[late].mean())
    if 'modes' in rec:
        m = rec['modes'].astype(int)
        switch = m[1:] != m[:-1]
        entries = (m[1:] == 1) & (m[:-1] == 0)
        out['mode_switches'] = int(switch.sum())
        out['mode_switches_late'] = int(switch[-1000:].sum())
        out['mode1_frac_early'] = float(m[:300].mean())
        out['mode1_frac_late'] = float(m[-1000:].mean())
        out['mode_entries'] = int(entries.sum())
        out['mode_entries_by_100s'] = [int(entries[i:i + 1000].sum()) for i in range(0, T - 1, 1000)]
    return out


def episode_table(path, arm):
    rows = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r['arm_id'] == arm and r.get('split', 'final') in ('final', ''):
                rows.setdefault(int(r['seed']), r)
    assert sorted(rows) == list(SEEDS), (path, arm)
    return rows


def column(path, arm, key):
    rows = episode_table(path, arm)
    out = []
    for s in SEEDS:
        try:
            out.append(float(rows[s][key]))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.array(out)


def jobs():
    def failed(path, arm):
        return [int(s) for s, ok in zip(SEEDS, column(path, arm, 'success')) if ok == 0]

    def succeeded(path, arm, n):
        return [int(s) for s, ok in zip(SEEDS, column(path, arm, 'success')) if ok == 1][:n]
    sample = list(range(1500, 1560))
    out = []

    def add(arm, policy, params, seeds, log=False):
        out.extend([arm, policy, params, int(s), log] for s in seeds)
    add('nearest_12', 'nearest', {'k': 12}, failed(FINAL, 'nearest_12') + succeeded(FINAL, 'nearest_12', 40))
    add('nearest_8', 'nearest', {'k': 8}, failed(FINAL, 'nearest_8'))
    add('nearest_15', 'nearest', {'k': 15}, failed(FINAL, 'nearest_15'))
    add('mti_k17_r120', 'mti', MTI_K17, failed(MTI_EP, 'mti_k17_r120'), True)
    add('voronoi', 'voronoi', {}, failed(FINAL, 'voronoi') + succeeded(FINAL, 'voronoi', 30))
    add('distance_100p0', 'distance', {'radius_m': 100.0}, failed(FINAL, 'distance_100p0')[:60] + succeeded(FINAL, 'distance_100p0', 30))
    add('farthest_12', 'farthest', {'k': 12}, failed(FINAL, 'farthest_12') + succeeded(FINAL, 'farthest_12', 40))
    add('farthest_18', 'farthest', {'k': 18}, sample)
    add('random_0p97', 'random', {'selection_probability': 0.97}, sample)
    add('random_0p5', 'random', {'selection_probability': 0.5}, sample[:30])
    add('mfnn_89', 'mfnn', {'k': 89}, sample)
    add('mfnn_13', 'mfnn', {'k': 13}, sample[:40])
    add('fc', 'fc', {}, sample)
    add('mti_k18_r190', 'mti', MTI_BEST, SEEDS, True)
    add('mst_k19_c300', 'motion_salience', MST_BEST, SEEDS, True)
    return out


def _job(args):
    arm, policy, params, seed, log = args
    m = metrics(run(policy, params, seed, log_modes=log))
    m.update(arm=arm, seed=seed)
    return m


def stage_resim(workers):
    todo = jobs()
    path = DATA / 'traj_metrics.jsonl'
    partial = path.with_suffix('.partial')
    with Pool(workers) as pool, open(partial, 'w') as f:
        for i, m in enumerate(pool.imap(_job, [tuple(j) for j in todo], chunksize=4)):
            f.write(json.dumps(m) + '\n')
            if i % 100 == 0:
                print('resim', i, '/', len(todo), flush=True)
    partial.replace(path)


# ----------------------------------------------------------------------------- residual steering of every method

RESIDUAL_SEEDS = tuple(range(1500, 1540))
# each method's success-first setting other than FC (section 04); Highest Degree beta=15 runs identically to k-NN k=15
RESIDUAL = (
    ('fc', 'FC', 'fc', {}),
    ('random_0p97', 'Random p=0.97', 'random', {'selection_probability': 0.97}),
    ('distance_191p0', 'Metric Distance R=191', 'distance', {'radius_m': 191.0}),
    ('nearest_15', 'k-NN k=15 = Highest Degree β=15', 'nearest', {'k': 15}),
    ('farthest_18', 'k-Farthest k=18', 'farthest', {'k': 18}),
    ('voronoi', 'Voronoi', 'voronoi', {}),
    ('mfnn_89', 'MFNN 88구역', 'mfnn', {'k': 89}),
    ('mti_k18_r190', 'MTI k=18, R=190', 'mti', MTI_BEST),
    ('mst_k19_c300', 'MST k=19, C=300', 'motion_salience', MST_BEST),
    ('active_w10', 'Active Search', 'active_search', {'alignment_enabled': True, 'search_enabled': True, 'time_window': 10}),
    ('gaze_plus60', 'Gazing Preference θ=60°', 'gazing_preference', {'beta': 0.5, 'lambda_coef': 3.0, 'theta_g': 1.0471975511965976}),
    ('visual_a1p0', 'Visual Attention α=1', 'visual_attention', {'robot_radius_m': 1.0, 'selection_preference': 1.0}),
)
RESIDUAL_STORED = {'farthest_18': (S / 'non_fc_optima_20261105/episodes.csv', 'farthest_18'),
                   'mti_k18_r190': (MTI_EP, 'mti_k18_r190'), 'mst_k19_c300': (DENSE_EP, MST_DENSE),
                   'active_w10': (DENSE_EP, 'active_w10'), 'gaze_plus60': (DENSE_EP, 'gaze_plus60'), 'visual_a1p0': (DENSE_EP, 'visual_a1p0')}


def _cool():
    from eval.heuristic_knn_full_final import wait_until_cool
    wait_until_cool()


def _residual_job(job):
    from eval.protocol import C2_EVAL_ID, judge_episode
    arm, policy, params, seed = job
    _cool()
    rec = run(policy, params, seed)
    judged = judge_episode(C2_EVAL_ID, rec['phi'], rec['s_ent'], rec['n_comp_r0'], rec['reward'])
    m = metrics(rec)
    u = np.abs(np.asarray(rec['control_inputs'], dtype=float)).mean(1)
    row = dict(arm=arm, seed=seed, success=int(judged['success']), onset=int(judged['t_fire']),
               churn_early=m['churn_early'], churn_late=m['churn_late'], absu_late=m['absu_late'], sat_late=m['sat_late'])
    return row, u.reshape(-1, 5).mean(1).astype(np.float32)          # 0.5 s means


def stage_residual(workers):
    todo = [(arm, policy, params, s) for arm, _, policy, params in RESIDUAL for s in RESIDUAL_SEEDS]
    rows, series = [], {}
    with Pool(workers) as pool:
        for i, (row, u) in enumerate(pool.imap(_residual_job, todo, chunksize=2)):
            rows.append(row)
            series.setdefault(row['arm'], {})[row['seed']] = u
            if i % 40 == 0:
                print('residual', i, '/', len(todo), flush=True)
    for arm, _, _, _ in RESIDUAL:                     # the re-run must reproduce the stored final outcomes
        path, name = RESIDUAL_STORED.get(arm, (FINAL, arm))
        stored = episode_table(path, name)
        for r in rows:
            if r['arm'] == arm:
                ok = int(float(stored[r['seed']]['success']))
                assert ok == r['success'] and (not ok or int(stored[r['seed']]['t_onset_step']) == r['onset']), (arm, r['seed'])
    with open(DATA / 'residual.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    np.savez_compressed(DATA / 'residual_u.npz', **{arm: np.stack([series[arm][s] for s in RESIDUAL_SEEDS]) for arm in series})


# ----------------------------------------------------------------------------- k-NN k=15 straggler interventions

KNN_MAIN = 15
TRAIL_SEED = 1546                 # k-NN k=15 failure with one straggler directly behind (picked as typical from traj_metrics)
T_INTERVENE = 3000
FC_CASES = ('fc_s1779', 'fc_s1570', 'fc_s1606')


def _split_at(st, t):
    n, lab = comps(st[t, :, :2])
    big = np.argmax(np.bincount(lab))
    return lab != big


def _intervene_job(job):
    """From 300 s on, change who selects whom on a k-NN failure and see whether the straggler(s) return.
    none: unchanged; strag_all: the straggler selects all flock members; half: every second flock member
    (by index) also selects the straggler; flock_all: every flock member also selects it; fc: everyone switches to FC."""
    from eval.common import rollout
    from eval.heuristic_policies import create_policy
    from eval.heuristics import manuscript_config
    seed, mode = job
    _cool()
    cfg = manuscript_config(ENV)
    ps = int(np.random.SeedSequence([42, seed]).generate_state(1)[0])
    box = {}

    def factory(env):
        knn, _ = create_policy('nearest', env, {'k': KNN_MAIN}, ps)
        fc = create_policy('fc', env, {}, ps)[0] if mode == 'fc' else None
        step = [0]

        def policy(obs):
            act = knn(obs)
            if step[0] >= T_INTERVENE:
                if 'B' not in box:
                    box['B'] = _split_at(np.asarray(env.state['agent_states'])[None], 0)
                B = box['B']
                A = ~B
                if mode == 'fc':
                    act = fc(obs)
                elif mode != 'none':
                    act = act.copy()
                    if mode == 'strag_all':
                        act[B, :] = 1
                    elif mode == 'flock_all':
                        act[np.ix_(A, B)] = 1
                    elif mode == 'half':
                        act[np.ix_(np.flatnonzero(A)[::2], B)] = 1
            step[0] += 1
            return act
        return policy
    rec, _, _, _ = rollout(None, cfg, seed, pos_stride=10, extra_meta={}, policy_factory=factory, proximity_inclusive=True)
    st, act, u = rec['agent_states'], rec['binary_actions'], rec['control_inputs']
    B = box['B']
    A = ~B
    gaps = np.array([np.linalg.norm(st[t][A][:, None, :2] - st[t][B][None, :, :2], axis=-1).min() for t in range(T_INTERVENE, 6001, 10)])
    joined = np.flatnonzero(gaps <= R0)
    c = st[:, A, :2].mean(1)
    speed = np.linalg.norm(np.diff(c, axis=0), axis=1) / 0.1
    a = act.copy()
    i = np.arange(20)
    a[:, i, i] = False
    window = slice(T_INTERVENE + 1, T_INTERVENE + 50)
    return dict(seed=seed, mode=mode, n_small=int(B.sum()), gap_300=float(gaps[0]), gap_600=float(gaps[-1]),
                rejoin_after_s=float(joined[0]) if len(joined) else None, n_comp_end=int(comps(st[-1, :, :2])[0]),
                phi_min_after=float(rec['phi'][T_INTERVENE:].min()),
                flock_speed_mean_first20s=float(speed[T_INTERVENE:T_INTERVENE + 200].mean()),
                flock_selects_strag=float(a[window][:, A][:, :, B].sum((1, 2)).mean() / B.sum()),
                strag_selects_flock=float(a[window][:, B][:, :, A].sum((1, 2)).mean() / B.sum()),
                flock_absu_first20s=float(np.abs(u[T_INTERVENE:T_INTERVENE + 200][:, A]).mean()))


def _fc_displaced_job(job):
    """FC persistence test: move the rearmost agent of a converged FC flock to D m directly behind the centre of
    the other 19 (lateral offset y0, same heading) and run FC for 600 s."""
    from eval.common import rollout
    from eval.heuristic_policies import create_policy
    from eval.heuristics import manuscript_config
    case, D, y0 = job
    _cool()
    final = np.load(S / f'nonfc_trajectory_cases_20261112/raw/{case}.npz')['agent_states'][-1].copy()
    h = np.angle(np.exp(1j * final[:, 4]).mean())
    e, nrm = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
    idx = int(np.argmin((final[:, :2] - final[:, :2].mean(0)) @ e))
    others = [i for i in range(20) if i != idx]
    final[:, :2] -= final[others, :2].mean(0)
    final[idx, :2] = -D * e + y0 * nrm
    final[idx, 4] = h
    final[idx, 2:4] = 15.0 * e
    cfg = manuscript_config(ENV)

    def factory(env):
        env.state['agent_states'] = final.copy()
        env.rel_state = env.get_relative_state(state=env.state)
        return create_policy('fc', env, {}, 0)[0]
    rec, _, _, _ = rollout(None, cfg, 1500, pos_stride=10, extra_meta={}, policy_factory=factory, proximity_inclusive=True)
    st = rec['agent_states']
    gap = lambda t: float(np.linalg.norm(st[t, others, :2] - st[t, idx, :2], axis=1).min())
    within = [t for t in range(0, 6001, 10) if gap(t) <= R0]
    return dict(case=case, D=D, y0=y0, gap_0=gap(0), gap_20s=gap(200), gap_end=gap(6000),
                first_within_s=within[0] / 10 if within else None, n_comp_end=int(comps(st[-1, :, :2])[0]))


def _resplit_job(seed):
    """Successful k-NN runs that ended split: where the straggler was when convergence was judged."""
    from eval.protocol import C2_EVAL_ID, judge_episode
    _cool()
    rec = run('nearest', {'k': KNN_MAIN}, seed)
    st, act = rec['agent_states'], rec['binary_actions']
    judged = judge_episode(C2_EVAL_ID, rec['phi'], rec['s_ent'], rec['n_comp_r0'], rec['reward'])
    B = _split_at(st, 6000)
    A = ~B
    others = list(np.flatnonzero(A))
    small = int(np.flatnonzero(B)[0])
    gap = lambda t: float(np.linalg.norm(st[t][A][:, None, :2] - st[t][B][None, :, :2], axis=-1).min())
    det = int(judged['t_detect'])
    nc = np.asarray(rec['n_comp_r0'])
    split = det + 1 + int(np.flatnonzero(nc[det + 1:] > 1)[0])
    a = act[-1].copy()
    a[np.arange(20), np.arange(20)] = False
    along, cross, _ = _offset(st, small, others, 6000)
    return dict(seed=seed, n_small=int(B.sum()), tc=judged['t_fire'] / 10, detect_s=det / 10, gap_at_detect=gap(det),
                first_split_after_s=split / 10, gap_end=gap(6000), along_end=along, cross_end=cross,
                flock_selects_small_end=int(a[np.ix_(A, B)].sum()))


def stage_interventions(workers):
    fails = [int(s) for s, ok in zip(SEEDS, column(FINAL, f'nearest_{KNN_MAIN}', 'success')) if ok == 0]
    ok = column(FINAL, f'nearest_{KNN_MAIN}', 'success') == 1
    nc_end = _series_prior(f'nearest_{KNN_MAIN}')['n_comp_r0'][:, -1]
    ended_split = [int(s) for s, good, n in zip(SEEDS, ok, nc_end) if good and n > 1]
    with Pool(workers) as pool:
        inter = pool.map(_intervene_job, [(s, m) for m in ('none', 'strag_all', 'half', 'flock_all', 'fc') for s in fails], chunksize=2)
        displaced = pool.map(_fc_displaced_job, [(c, D, y) for c in FC_CASES for D in (100.0, 150.0, 250.0) for y in (0.0, 15.0)])
        resplit = pool.map(_resplit_job, ended_split)
    (DATA / 'interventions.json').write_text(json.dumps(dict(k=KNN_MAIN, t_intervene_s=T_INTERVENE / 10, failures=fails,
                                                            interventions=inter, fc_displaced=displaced, resplit=resplit), indent=1))


# ----------------------------------------------------------------------------- stored series

def _series_prior(arm):
    z = np.load(S / 'final/series' / f'{arm}.npz')
    assert (z['seeds'] == SEEDS).all()
    return {k: z[k] for k in ('phi', 's_ent', 'n_comp_r0', 'min_pair', 'deg_mean', 'mean_abs_u')}


def _series_farthest18():
    import glob
    zs = [np.load(p) for p in sorted(glob.glob(str(S / 'non_fc_optima_20261105/chunks/*/final/series/farthest_18.npz')))]
    seeds = np.concatenate([z['seeds'] for z in zs])
    order = np.argsort(seeds)
    assert (seeds[order] == SEEDS).all()
    return {k: np.concatenate([z[k] for z in zs])[order] for k in ('phi', 's_ent', 'n_comp_r0', 'min_pair', 'deg_mean', 'mean_abs_u')}


def _series_mti(arm):
    out = {k: [] for k in ('phi', 's_ent', 'n_comp_r0', 'mean_abs_u')}
    init = []
    for s in SEEDS:
        z = np.load(S / 'mti_dense_20261112/final/arms' / arm / f'seed_{s:06d}.npz')
        for k in out:
            out[k].append(z[k])
        init.append(z['initial_state'])
    out = {k: np.stack(v) for k, v in out.items()}
    out['initial_state'] = np.stack(init)
    return out


def _series_dense(arm):
    import glob
    import gzip
    parts, seeds_all = {}, []
    for meta in sorted(glob.glob(str(S / 'attention_dense_20261112/final/chunks' / f'{arm}_*.bin.json'))):
        info = json.load(open(meta))
        raw = gzip.decompress(Path(meta.replace('.json', '.gz')).read_bytes())
        fields = {}
        for spec in info['fields']:  # byte-plane layout, see heuristic_attention_dense_audit.decode
            dt = np.dtype(spec['dtype'])
            size = int(np.prod(spec['shape'])) * dt.itemsize
            planes = np.frombuffer(raw[spec['offset']:spec['offset'] + size], dtype='u1').reshape(dt.itemsize, -1)
            values = planes.T.copy().reshape(-1).view(dt).reshape(spec['shape'])
            assert hashlib.sha256(values.tobytes()).hexdigest() == spec['decoded_sha256']
            fields[spec['name']] = values
        seeds_all.append(fields['seeds'])
        for k in ('phi', 's_ent', 'n_comp_r0'):
            parts.setdefault(k, []).append(fields[k])
    seeds = np.concatenate(seeds_all)
    first = {}
    for i, s in enumerate(seeds):
        if 1500 <= s < 2000:
            first.setdefault(int(s), i)
    index = np.array([first[int(s)] for s in SEEDS])
    return {k: np.concatenate(v)[index].astype(float) for k, v in parts.items()}


def _series_extra(policy):
    out = {k: [] for k in ('phi', 's_ent', 'n_comp_r0', 'min_pair', 'deg_mean')}
    for s in SEEDS:
        z = np.load(S / 'extra_five_nominal_20261105/raw' / policy / f'seed_{s:06d}.npz')
        for k in out:
            out[k].append(z[k])
    return {k: np.stack(v) for k, v in out.items()}


SERIES = {
    'fc': lambda: _series_prior('fc'),
    'random_0p97': lambda: _series_prior('random_0p97'), 'random_0p5': lambda: _series_prior('random_0p5'),
    'distance_191p0': lambda: _series_prior('distance_191p0'), 'distance_100p0': lambda: _series_prior('distance_100p0'),
    'distance_90p0': lambda: _series_prior('distance_90p0'), 'distance_60p0': lambda: _series_prior('distance_60p0'),
    'nearest_8': lambda: _series_prior('nearest_8'), 'nearest_11': lambda: _series_prior('nearest_11'),
    'nearest_12': lambda: _series_prior('nearest_12'), 'nearest_15': lambda: _series_prior('nearest_15'),
    'farthest_12': lambda: _series_prior('farthest_12'), 'farthest_18': _series_farthest18,
    'voronoi': lambda: _series_prior('voronoi'), 'mfnn_13': lambda: _series_prior('mfnn_13'), 'mfnn_89': lambda: _series_prior('mfnn_89'),
    'mti_k18_r190': lambda: _series_mti('mti_k18_r190'), 'mti_k17_r120': lambda: _series_mti('mti_k17_r120'),
    'mti_k18_r250': lambda: _series_mti('mti_k18_r250'), 'mst_k19_c300': lambda: _series_dense(MST_DENSE),
    'mti_default': lambda: _series_extra('mti'), 'mst_default': lambda: _series_extra('motion_salience'),
    'active': lambda: _series_extra('active_search'), 'gazing': lambda: _series_extra('gazing_preference'),
    'visual': lambda: _series_extra('visual_attention'),
}


def _first_hold(mask, w):
    c = np.cumsum(np.pad(mask.astype(int), ((0, 0), (1, 0))), axis=1)
    ok = (c[:, w:] - c[:, :-w]) == w
    return np.where(ok.any(1), ok.argmax(1) + w - 1, -1)


def _stab_mask(s, w=100):
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(s, w, axis=1)
    rel = (win.max(-1) - win.min(-1)) / np.maximum(win.mean(-1), 1e-9)
    m = np.zeros_like(s, dtype=bool)
    m[:, w - 1:] = rel < 0.05
    return m


def stage_features():
    result, init = {}, None
    for arm, load in SERIES.items():
        s = load()
        if 'initial_state' in s and init is None:
            init = s['initial_state']
        phi, sent, nc = s['phi'], s['s_ent'], s['n_comp_r0']
        f = {'t_align': _first_hold(phi > 0.98, 50), 't_conn': _first_hold(nc == 1, 100), 't_stab': _first_hold(_stab_mask(sent), 100),
             'late_frag': (nc[:, 5000:] > 1).mean(1), 'late_ncomp': nc[:, -1], 'late_phi': phi[:, 5000:].mean(1),
             'late_phi_hi': (phi[:, 5000:] > 0.98).mean(1), 'sent_growth': sent[:, -1] / np.maximum(sent[:, 3000], 1e-9), 'sent_end': sent[:, -1]}
        if 'deg_mean' in s:
            f['deg_early'] = np.nanmean(s['deg_mean'][:, :300], 1)
            f['deg_late'] = np.nanmean(s['deg_mean'][:, 5000:], 1)
        if 'mean_abs_u' in s:
            f['u_late'] = s['mean_abs_u'][:, 5000:].mean(1)
        result[arm] = f
        print('features', arm, flush=True)
    np.savez_compressed(DATA / 'features.npz', initial_state=init,
                        **{f'{a}__{k}': np.asarray(v, dtype=float) for a, d in result.items() for k, v in d.items()})


# ----------------------------------------------------------------------------- stored default trajectories

def _extra_job(args):
    policy, seed = args
    z = np.load(S / 'extra_five_nominal_20261105/raw' / policy / f'seed_{seed:06d}.npz')
    rec = {k: z[k] for k in ('agent_states', 'binary_actions', 'control_inputs', 'phi', 's_ent')}
    m = metrics(rec)
    a = rec['binary_actions'].copy()
    idx = np.arange(20)
    a[:, idx, idx] = False
    late = a[-1000:]
    m['mutual_pairs_late'] = float(((late & late.transpose(0, 2, 1)).sum((1, 2)) / 2).mean())
    iso = a.sum(2) == 0
    first = [int(np.argmax(iso[:, i])) if iso[:, i].any() else -1 for i in range(20)]
    m['agents_isolated_end'] = int(iso[-1].sum())
    hits = [x for x in first if x >= 0]
    m['median_first_isolation_s'] = float(np.median(hits) / 10) if hits else None
    m['phi_at_first_isolation'] = float(np.median([rec['phi'][x] for x in hits])) if hits else None
    m.update(arm='X_' + policy, seed=seed)
    return m


def stage_extra(workers):
    todo = [(p, s) for p in ('fc', 'mti', 'active_search', 'motion_salience', 'gazing_preference', 'visual_attention') for s in range(1500, 2000, 2)]
    with Pool(workers) as pool, open(DATA / 'extra_metrics.jsonl', 'w') as f:
        for m in pool.imap(_extra_job, todo, chunksize=4):
            f.write(json.dumps(m) + '\n')


# ----------------------------------------------------------------------------- statistics

EPISODE_ARM = {'mst_k19_c300': (DENSE_EP, MST_DENSE)}
for _arm in ('mti_k18_r190', 'mti_k17_r120', 'mti_k18_r250'):
    EPISODE_ARM[_arm] = (MTI_EP, _arm)
EXTRA_POLICY = {'mti_default': 'mti', 'mst_default': 'motion_salience', 'active': 'active_search',
                'gazing': 'gazing_preference', 'visual': 'visual_attention'}


def outcome(arm, key):
    if arm in EXTRA_POLICY:
        rows = {}
        with open(S / 'extra_five_nominal_20261105/episodes.csv', newline='') as f:
            for r in csv.DictReader(f):
                if r['policy'] == EXTRA_POLICY[arm]:
                    rows[int(r['seed'])] = r
        return np.array([float(rows[s][key]) if rows[s].get(key) not in ('', None) else np.nan for s in SEEDS])
    path, name = EPISODE_ARM.get(arm, (FINAL if arm != 'farthest_18' else S / 'non_fc_optima_20261105/episodes.csv', arm))
    return column(path, name, key)


def _q(x, p):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else None


def _med(x):
    return _q(x, .5)


QUANTILES = (.1, .25, .5, .75, .9)
POST_VERDICT = ('fc', 'random_0p97', 'random_0p5', 'distance_191p0', 'nearest_8', 'nearest_11', 'nearest_15', 'farthest_18', 'farthest_12',
                'voronoi', 'mfnn_89', 'mfnn_13', 'mti_k18_r190', 'mst_k19_c300')


def _quantiles_all(t):
    """Quantiles of the convergence time over all 500 runs, a failure counting as slower than 600 s (None)."""
    x = np.where(np.isfinite(t), t, np.inf)
    return [None if not np.isfinite(v) else float(v) for v in np.quantile(x, QUANTILES, method='inverted_cdf')]


def _tercile_null(arm, fc_t, shuffles=2000):
    """Why the report no longer splits seeds by FC's own time: the same split of a shuffled copy of the rule's
    times (no link to the initial condition) gives the same pattern."""
    t = outcome(arm, 'tc_seconds')
    cuts = np.quantile(fc_t, [1 / 3, 2 / 3])
    group = np.digitize(fc_t, cuts)

    def split(x):
        d = x - fc_t
        return [float(np.nanmedian(d[group == i])) for i in range(3)]
    rng = np.random.default_rng(0)
    null = np.array([split(rng.permutation(t)) for _ in range(shuffles)])
    return dict(fc_cuts_s=cuts.tolist(), observed=split(t), shuffled_mean=null.mean(0).tolist())


def _post_verdict(arm):
    """Successful runs that lose r0-connectivity or alignment after the convergence verdict."""
    s = SERIES[arm]()
    phi, nc = s['phi'], s['n_comp_r0']
    ok = outcome(arm, 'success') == 1
    det = outcome(arm, 't_detect_step')
    out = dict(success=int(ok.sum()), lost_conn=0, lost_phi=0, lost_any=0, end_split=0, end_not_converged=0)
    for i in np.flatnonzero(ok):
        t = int(det[i])
        c, p = nc[i, t + 1:] > 1, ~(phi[i, t + 1:] > 0.98)
        out['lost_conn'] += int(c.any())
        out['lost_phi'] += int(p.any())
        out['lost_any'] += int((c | p).any())
        out['end_split'] += int(nc[i, -1] > 1)
        out['end_not_converged'] += int(nc[i, -1] > 1 or not phi[i, -1] > 0.98)
    return out


def _intervention_summary():
    iv = json.loads((DATA / 'interventions.json').read_text())
    out = dict(k=iv['k'], n_failures=len(iv['failures']), modes={})
    for mode in ('none', 'strag_all', 'half', 'flock_all', 'fc'):
        rows = [r for r in iv['interventions'] if r['mode'] == mode]
        rej = [r['rejoin_after_s'] for r in rows if r['rejoin_after_s'] is not None]
        out['modes'][mode] = dict(n=len(rows), one_group_end=sum(r['n_comp_end'] == 1 for r in rows), reached_r0=len(rej),
                                  rejoin_median_s=_med(rej), rejoin_max_s=max(rej) if rej else None,
                                  flock_selects_strag_median=_med([r['flock_selects_strag'] for r in rows]),
                                  strag_selects_flock_median=_med([r['strag_selects_flock'] for r in rows]),
                                  flock_speed_first20s_median=_med([r['flock_speed_mean_first20s'] for r in rows]),
                                  flock_speed_first20s_min=min(r['flock_speed_mean_first20s'] for r in rows),
                                  phi_min_median=_med([r['phi_min_after'] for r in rows]),
                                  flock_absu_first20s_median=_med([r['flock_absu_first20s'] for r in rows]),
                                  gap_300_median=_med([r['gap_300'] for r in rows]), gap_600_median=_med([r['gap_600'] for r in rows]))
    d = iv['fc_displaced']
    out['fc_displaced'] = dict(n=len(d), one_group_end=sum(r['n_comp_end'] == 1 for r in d),
                               gap_start=[min(r['gap_0'] for r in d), max(r['gap_0'] for r in d)],
                               gap_end=[min(r['gap_end'] for r in d), max(r['gap_end'] for r in d)],
                               within_r0_by_s={str(D): max(r['first_within_s'] for r in d if r['D'] == D) for D in (100.0, 150.0, 250.0)})
    out['resplit'] = iv['resplit']
    return out


def _residual_summary():
    rows = [json.loads(l) for l in open(DATA / 'residual.jsonl')]
    out = {}
    for arm, label, _, _ in RESIDUAL:
        r = [x for x in rows if x['arm'] == arm]
        ok = [x for x in r if x['success']]
        out[arm] = dict(label=label, n=len(r), n_success=len(ok), onset_median_s=_med([x['onset'] / 10 for x in ok]),
                        churn_late=_med([x['churn_late'] for x in r]), churn_early=_med([x['churn_early'] for x in r]),
                        absu_late=_med([x['absu_late'] for x in r]), sat_late=_med([x['sat_late'] for x in r]))
    return out


def stage_stats():
    from scipy import stats as sps
    F = np.load(DATA / 'features.npz')
    feat = lambda arm, k: F[f'{arm}__{k}']
    traj = [json.loads(l) for l in open(DATA / 'traj_metrics.jsonl')]
    extra = [json.loads(l) for l in open(DATA / 'extra_metrics.jsonl')]
    init = F['initial_state']
    pos, head = init[:, :, :2], init[:, :, 4]
    d = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=-1)
    d[:, np.arange(20), np.arange(20)] = np.inf
    centred = np.linalg.norm(pos - pos.mean(1, keepdims=True), axis=-1)
    initial = {'iso': d.min(-1).max(1), 'outlier': centred.max(1), 'spread': centred.mean(1), 'phi0': np.abs(np.exp(1j * head).mean(1))}
    fc_t = outcome('fc', 'tc_seconds')
    out = {'arms': {}, 'traj': {}, 'extra': {}}
    for arm in SERIES:
        s = outcome(arm, 'success').astype(bool)
        t = outcome(arm, 'tc_seconds')
        item = {'n_success': int(s.sum())}
        fail = ~s
        if fail.any():
            frag = feat(arm, 'late_frag') > 0.5
            item['fail_modes'] = {'fragmented': int((fail & frag).sum()),
                                  'connected_misaligned': int((fail & ~frag & (feat(arm, 'late_phi_hi') < 0.5)).sum()),
                                  'aligned_unstable': int((fail & ~frag & (feat(arm, 'late_phi_hi') >= 0.5)).sum())}
            item['fail_late_ncomp_median'] = _med(feat(arm, 'late_ncomp')[fail])
            item['fail_late_phi_median'] = _med(feat(arm, 'late_phi')[fail])
            item['fail_sent_end_median'] = _med(feat(arm, 'sent_end')[fail])
            item['fail_sent_growth_median'] = _med(feat(arm, 'sent_growth')[fail])
            if 5 <= fail.sum() <= 495:
                item['initial_auc'] = {}
                for k, v in initial.items():
                    test = sps.mannwhitneyu(v[fail], v[s])
                    item['initial_auc'][k] = {'auc': float(test.statistic / (fail.sum() * s.sum())), 'p': float(test.pvalue)}
        if s.any():
            ta, tcn, ts = (feat(arm, k)[s] / 10 for k in ('t_align', 't_conn', 't_stab'))
            item['t_align'], item['t_conn'], item['t_stab'] = _med(ta), _med(tcn), _med(ts)
            item['tc'] = {'q50': _q(t, .5), 'q90': _q(t, .9), 'q95': _q(t, .95), 'max': float(np.nanmax(t))}
            both = s & np.isfinite(fc_t)
            if arm != 'fc' and both.sum() > 20:
                diff = t[both] - fc_t[both]
                item['slower10'], item['faster10'] = int((diff > 10).sum()), int((diff < -10).sum())
                item['rho_with_fc'] = float(sps.spearmanr(fc_t[both], t[both]).statistic)
            item['quantiles_all'] = _quantiles_all(t)
        for key in ('post_onset_mean_u2', 'min_pair_after_onset_m', 'min_pair_full_m', 'mean_selected_neighbors'):
            v = outcome(arm, key)
            if np.isfinite(v).any():
                item[key] = {'median': _med(v), 'p5': _q(v, .05)}
        if f'{arm}__deg_early' in F.files:
            item['deg_early'], item['deg_late'] = _med(feat(arm, 'deg_early')), _med(feat(arm, 'deg_late'))
        if f'{arm}__u_late' in F.files:
            item['u_late'] = _med(feat(arm, 'u_late'))
        out['arms'][arm] = item
    # failure overlap among fixed-k settings and other rules
    fails = {a: ~outcome(a, 'success').astype(bool) for a in ('nearest_8', 'nearest_11', 'nearest_15', 'distance_100p0', 'voronoi', 'farthest_12', 'mti_k17_r120')}
    pairs = {}
    names = list(fails)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_, b_ = fails[names[i]], fails[names[j]]
            pairs[f'{names[i]}|{names[j]}'] = {'both': int((a_ & b_).sum()), 'jaccard': float((a_ & b_).sum() / max((a_ | b_).sum(), 1))}
    knn = np.stack([fails[a] for a in ('nearest_8', 'nearest_11', 'nearest_15')])
    out['overlap'] = {'pairs': pairs, 'knn_any': int(knn.any(0).sum()), 'knn_all': int(knn.all(0).sum()),
                      'knn_max_jaccard': max(v['jaccard'] for k, v in pairs.items() if k.count('nearest') == 2)}
    # trajectory metrics of re-simulated episodes
    success = {}
    for arm in {r['arm'] for r in traj}:
        ok = outcome(arm, 'success') if arm != 'farthest_18' else np.ones(500)
        success[arm] = {int(s): int(o) for s, o in zip(SEEDS, ok)}
    for arm in sorted({r['arm'] for r in traj}):
        rows = [r for r in traj if r['arm'] == arm]
        failed = [r for r in rows if success[arm][r['seed']] == 0]
        item = {'n': len(rows), 'n_failed': len(failed)}
        split = [r for r in failed if 'small_along' in r]
        if split:
            sizes = {}
            for r in split:
                key = '+'.join(map(str, r['final_sizes'][1:]))
                sizes[key] = sizes.get(key, 0) + 1
            item['straggler'] = {
                'n': len(split), 'sizes': dict(sorted(sizes.items(), key=lambda kv: -kv[1])),
                'single': sum(1 for r in split if r['final_sizes'][1:] == [1]),
                'split_time_median': _med([r['split_time'] for r in split]), 'split_time_p90': _q([r['split_time'] for r in split], .9),
                'along_median': _med([r['small_along'] for r in split]), 'cross_median': _med([r['small_cross'] for r in split]),
                'along_share': float(np.mean([abs(r['small_along']) > abs(r['small_cross']) for r in split])),
                'behind_share': float(np.mean([r['small_along'] < 0 and abs(r['small_along']) > abs(r['small_cross']) for r in split])),
                'heading_diff_median': _med([abs(r['small_heading_diff_deg']) for r in split]),
                'gap_median': _med([r['gap_min_end'] for r in split]),
                'gap_60_70_share': float(np.mean([60 < r['gap_min_end'] <= 70 for r in split])),
                'small_to_big_median': _med([r['small_to_big'] for r in split]), 'big_to_small_median': _med([r['big_to_small'] for r in split]),
                'no_coupling_share': float(np.mean([r['small_to_big'] == 0 and r['big_to_small'] == 0 for r in split])),
                'picked_back': int(sum(r['big_to_small'] > 0 for r in split))}
            if arm.startswith('nearest_'):
                k = int(arm.split('_')[1])
                item['straggler']['selects_all_k'] = int(sum(abs(r['small_to_big'] - k) < 1e-9 for r in split))
        for key in ('churn_early', 'churn_late', 'sat_early', 'sat_late', 'absu_late', 'nn_lt1m_end', 'milling_late', 'polar_late', 'milling_early',
                    'indeg0_frac_early', 'outdeg_early', 'outdeg_late', 'mode_switches', 'mode_switches_late', 'mode1_frac_early', 'mode_entries'):
            subset = [r[key] for r in rows if r.get(key) is not None]
            if subset:
                item[key] = {'median': _med(subset), 'p90': _q(subset, .9)}
        ok_rows = [r for r in rows if success[arm][r['seed']] == 1]
        if ok_rows:
            item['success_nn_lt1m_end'] = {'median': _med([r['nn_lt1m_end'] for r in ok_rows]), 'p90': _q([r['nn_lt1m_end'] for r in ok_rows], .9)}
        if failed:
            item['failed_sat_late'] = _med([r['sat_late'] for r in failed])
            item['failed_absu_late'] = _med([r['absu_late'] for r in failed])
            item['failed_polar_late'] = _med([r['polar_late'] for r in failed])
            item['failed_milling_late'] = _med([r['milling_late'] for r in failed])
        out['traj'][arm] = item
    # MTI / MST mode statistics against slowdowns
    for arm, path, name, key in (('mti_k18_r190', MTI_EP, 'mti_k18_r190', 'mode_switches'), ('mst_k19_c300', DENSE_EP, MST_DENSE, 'mode_entries')):
        rows = sorted((r for r in traj if r['arm'] == arm), key=lambda r: r['seed'])
        t = dict(zip(SEEDS, column(path, name, 'tc_seconds')))
        own = np.array([t[r['seed']] for r in rows])                  # the rule's own time, never a difference from FC
        x = np.array([r[key] for r in rows])
        slow = own >= np.quantile(own, 2 / 3)
        info = {'n': len(rows), 'rho_own_time': float(sps.spearmanr(x, own).statistic), 'median': _med(x), 'p90': _q(x, .9),
                'slow_third_from_s': float(np.quantile(own, 2 / 3)), 'x_slow_third': _med(x[slow]), 'x_rest': _med(x[~slow])}
        if arm == 'mti_k18_r190':
            mill = np.array([r['milling_early'] for r in rows])
            info.update(rho_milling_own_time=float(sps.spearmanr(mill, own).statistic),
                        milling_slow_third=_med(mill[slow]), milling_rest=_med(mill[~slow]),
                        switches_late_median=_med([r['mode_switches_late'] for r in rows]), met_frac_first30=_med([r['mode1_frac_early'] for r in rows]))
        else:
            fct = dict(zip(SEEDS, fc_t))                              # grouped by MST's own focus entries, not by FC's time
            diff = own - np.array([fct[r['seed']] for r in rows])
            info.update(zero_n=int((x == 0).sum()), zero_diff_median=_med(diff[x == 0]), heavy_diff_median=_med(diff[x >= 20]),
                        zero_tc_median=_med(own[x == 0]), heavy_n=int((x >= 20).sum()),
                        heavy_tc_median=_med(own[x >= 20]), first100_mean=float(np.mean([r['mode_entries_by_100s'][0] for r in rows])),
                        after100_mean=float(np.mean([sum(r['mode_entries_by_100s'][1:]) for r in rows])))
        out['modes_' + arm] = info
    # stored default trajectories
    for arm in sorted({r['arm'] for r in extra}):
        rows = [r for r in extra if r['arm'] == arm]
        item = {'n': len(rows)}
        for key in ('sat_early', 'sat_late', 'absu_late', 'milling_late', 'polar_late', 'mutual_pairs_late', 'agents_isolated_end',
                    'median_first_isolation_s', 'phi_at_first_isolation', 'indeg0_frac_early', 'outdeg_late', 'churn_late'):
            v = [r[key] for r in rows if r.get(key) is not None]
            if v:
                item[key] = {'median': _med(v), 'p10': _q(v, .1), 'p90': _q(v, .9)}
        groups = [len(r['final_sizes']) for r in rows]
        item['groups_median'] = _med(groups)
        item['largest_group_median'] = _med([r['final_sizes'][0] for r in rows])
        item['single_group_share'] = float(np.mean([g == 1 for g in groups]))
        item['all_separate_share'] = float(np.mean([g == 20 for g in groups]))
        out['extra'][arm] = item
    out['fc_milling_early_share_gt03'] = float(np.mean([r['milling_early'] > 0.3 for r in traj if r['arm'] == 'fc']))
    out['tercile_null'] = {a: _tercile_null(a, fc_t) for a in ('nearest_15', 'mti_k18_r190', 'mfnn_89')}
    out['post_verdict'] = {a: _post_verdict(a) for a in POST_VERDICT}
    out['interventions'] = _intervention_summary()
    out['residual'] = _residual_summary()
    (DATA / 'stats.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------- trajectory examples

def _offset(st, idx, others, t):
    p = st[t, :, :2]
    c = p[others].mean(0)
    h = np.angle(np.exp(1j * st[t, others, 4]).mean())
    rel = p[idx] - c
    return float(rel @ [np.cos(h), np.sin(h)]), float(rel @ [-np.sin(h), np.cos(h)]), float(np.linalg.norm(p[others] - p[idx], axis=1).min())


def _mutual_pairs(dd):
    """Pairs whose members are each other's nearest neighbour, closest first."""
    near = dd.argmin(1)
    return sorted({tuple(sorted((i, int(near[i])))) for i in range(len(dd)) if near[near[i]] == i}, key=lambda ij: dd[ij])


def stage_examples():
    fc_t = dict(zip(SEEDS, outcome('fc', 'tc_seconds')))
    ex = {}
    rec = run('nearest', {'k': KNN_MAIN}, TRAIL_SEED)          # a typical single-straggler failure of the main k
    st, act = rec['agent_states'], rec['binary_actions']
    n, lab = comps(st[-1, :, :2])
    small = int(np.flatnonzero(lab != np.argmax(np.bincount(lab)))[0])
    others = [i for i in range(20) if i != small]
    along, cross, gap = _offset(st, small, others, 6000)
    within = [t for t in range(0, 6001, 10) if _offset(st, small, others, t)[2] <= R0]
    ex['knn_trail'] = dict(seed=TRAIL_SEED, k=KNN_MAIN, n_groups_end=int(n), straggler=small, split_s=within[-1] / 10, along=along, cross=cross,
                           gap=gap, picked_by_flock_late=float(act[-1000:, others, small].sum(1).mean()),
                           picks_flock_late=float(act[-1000:, small, others].sum(1).mean()),
                           gap_at=[_offset(st, small, others, t)[2] for t in (1000, 2000, 3000, 6000)])
    rec = run('distance', {'radius_m': 100.0}, 1502)
    st, act = rec['agent_states'], rec['binary_actions']
    n, lab = comps(st[-1, :, :2])
    lonely = [int(i) for i in np.flatnonzero(lab != np.argmax(np.bincount(lab)))]
    outdeg = act.sum(2) - 1
    ex['distance_1502'] = dict(seed=1502, lonely=lonely, n_lonely=len(lonely), outdeg_end=[int(outdeg[-1, i]) for i in lonely],
                               isolated=[i for i in lonely if outdeg[-1, i] == 0],
                               isolated_from_s=[float(np.flatnonzero(outdeg[:, i] > 0)[-1] / 10 + 0.1) for i in lonely if outdeg[-1, i] == 0],
                               pair_only=[i for i in lonely if outdeg[-1, i] > 0 and all(j in lonely for j in np.flatnonzero(act[-1, i]) if j != i)],
                               sent_end=float(rec['s_ent'][-1]))
    rec = run('farthest', {'k': 12}, 1560)
    st = rec['agent_states']
    ex['farthest_1560'] = dict(seed=1560, polar_late=float(polar(st[-1000:]).mean()), milling_late=float(milling(st[-1000:]).mean()),
                               sat_late=float((np.abs(rec['control_inputs'][-1000:]) >= UMAX * 0.999).mean()), sent_end=float(rec['s_ent'][-1]))
    rec = run('farthest', {'k': 18}, 1542)
    st = rec['agent_states']
    dd = np.linalg.norm(st[-1, :, None, :2] - st[-1, None, :, :2], axis=-1)
    np.fill_diagonal(dd, np.inf)
    pairs = _mutual_pairs(dd)
    end_fc = run('fc', {}, 1542)['agent_states'][-1, :, :2]
    dfc = np.linalg.norm(end_fc[:, None] - end_fc[None], axis=-1)
    np.fill_diagonal(dfc, np.inf)
    ex['farthest18_1542'] = dict(seed=1542, close_cm=sorted({round(float(x) * 100) for x in dd.min(1) if x < 1}), n_close=int((dd.min(1) < 1).sum()),
                                 pairs_lt1_m=[float(dd[i, j]) for i, j in pairs if dd[i, j] < 1],
                                 pairs_1to5_m=[float(dd[i, j]) for i, j in pairs if 1 <= dd[i, j] < 5], fc_min_pair_m=float(dfc.min()))
    ex['voronoi_1769'] = dict(seed=1769, tc=float(column(FINAL, 'voronoi', 'tc_seconds')[1769 - 1500]), fc_tc=fc_t[1769])
    rec = run('mti', MTI_BEST, 1815, log_modes=True)
    st, modes = rec['agent_states'], rec['modes'].astype(int)
    fc = run('fc', {}, 1815)
    m = milling(st)
    fc_align = int(np.argmax(polar(fc['agent_states']) > 0.98)) / 10
    ex['mti_1815'] = dict(seed=1815, fc_tc=fc_t[1815], tc=float(column(MTI_EP, 'mti_k18_r190', 'tc_seconds')[1815 - 1500]),
                          milling_max_30_80=float(m[300:800].max()), milling_min_40_70=float(m[400:700].min()),
                          fc_milling_max=float(milling(fc['agent_states'][:1300]).max()), met_max_before_80=int(modes[:800].sum(1).max()),
                          fc_align_s=fc_align, mti_align_s=float(np.argmax(polar(st) > 0.98)) / 10)
    rec = run('motion_salience', MST_BEST, 1828, log_modes=True)
    st, focus = rec['agent_states'], rec['modes'].astype(int)
    ncomp = [comps(st[t, :, :2])[0] for t in range(0, 3600, 10)]
    ex['mst_1828'] = dict(seed=1828, fc_tc=fc_t[1828], tc=float(column(DENSE_EP, MST_DENSE, 'tc_seconds')[1828 - 1500]),
                          max_groups=int(max(ncomp)), entries=int(((focus[1:] == 1) & (focus[:-1] == 0)).sum()), max_focus=int(focus.sum(1).max()))
    z = np.load(S / 'extra_five_nominal_20261105/raw/mti/seed_001500.npz')
    act, phi = z['binary_actions'], z['phi']
    outdeg = act.sum(2) - 1
    iso = outdeg == 0
    first = int(np.argmax(iso.any(1)))
    all_iso = int(np.argmax(iso.all(1))) if iso.all(1).any() else None
    ex['mti_default_1500'] = dict(seed=1500, first_isolation_s=first / 10, phi_at_first=float(phi[first]), all_isolated_s=None if all_iso is None else all_iso / 10,
                                  phi_peak=float(phi[:first + 1].max()), phi_end=float(phi[-1]))
    for policy in ('gazing_preference', 'visual_attention', 'active_search'):
        z = np.load(S / 'extra_five_nominal_20261105/raw' / policy / 'seed_001500.npz')
        st = z['agent_states']
        ex[f'{policy}_1500'] = dict(seed=1500, milling_late=float(milling(st[-1000:]).mean()), polar_late=float(polar(st[-1000:]).mean()),
                                   sat_late=float((np.abs(z['control_inputs'][-1000:]) >= UMAX * 0.999).mean()), sent_end=float(z['s_ent'][-1]),
                                   groups_end=int(comps(st[-1, :, :2])[0]))
    (DATA / 'examples.json').write_text(json.dumps(ex, indent=1, ensure_ascii=False, default=float))


# ----------------------------------------------------------------------------- figures

FIGURES = ['fig_trailing.png', 'fig_tail.png', 'fig_residual.png', 'fig_distance.png', 'fig_farthest.png',
           'fig_voronoi.png', 'fig_mti.png', 'fig_mst.png', 'fig_single.png']


def stage_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib import font_manager
    from scipy import stats as sps
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10, 'figure.dpi': 130,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
    F = np.load(DATA / 'features.npz')
    traj = [json.loads(l) for l in open(DATA / 'traj_metrics.jsonl')]
    extra = [json.loads(l) for l in open(DATA / 'extra_metrics.jsonl')]
    st_json = json.loads((DATA / 'stats.json').read_text())
    ex = json.loads((DATA / 'examples.json').read_text())
    fc_t = outcome('fc', 'tc_seconds')
    GREY, RED, TEAL, ORANGE, BLUE, PURPLE, INK = '#9aa5a8', '#c0392b', '#0a7d6c', '#d9822b', '#2f6fa3', '#7d5ba6', '#34495e'
    log_fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f'1e{int(round(np.log10(v)))}')

    def paths(ax, st, highlight=(), stride=10, alpha=.35):
        for i in range(st.shape[1]):
            hot = i in highlight
            ax.plot(st[::stride, i, 0], st[::stride, i, 1], lw=1.4 if hot else .8, color=RED if hot else GREY, alpha=.95 if hot else alpha)
        p, h = st[-1, :, :2], st[-1, :, 4]
        span = max(np.ptp(st[:, :, 0]), np.ptp(st[:, :, 1]), 50)
        for i in range(st.shape[1]):
            ax.annotate('', xy=(p[i, 0] + span * .04 * np.cos(h[i]), p[i, 1] + span * .04 * np.sin(h[i])), xytext=(p[i, 0], p[i, 1]),
                        arrowprops=dict(arrowstyle='-|>', color=RED if i in highlight else INK, lw=1, mutation_scale=8))
        ax.set_aspect('equal')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')

    # trailing straggler (main k)
    ex_t = ex['knn_trail']
    rec = run('nearest', {'k': KNN_MAIN}, ex_t['seed'])
    st, act = rec['agent_states'], rec['binary_actions']
    small = ex_t['straggler']
    others = [i for i in range(20) if i != small]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    paths(ax[0], st[:1200], highlight=(small,))
    ax[0].set_title(f'k-NN k={KNN_MAIN} · seed {ex_t["seed"]} · 0–120 s (빨강: 떨어진 1대)')
    track = np.array([(t / 10, *_offset(st, small, others, t)) for t in range(0, 6001, 10)])
    a = ax[1]
    a.plot(track[:, 0], track[:, 1], color=RED, label='진행 방향 거리 (음수 = 뒤)')
    a.plot(track[:, 0], track[:, 2], color=BLUE, label='옆 방향 거리')
    a.plot(track[:, 0], track[:, 3], color='k', lw=.8, label='가장 가까운 개체까지')
    a.axhline(60, color=ORANGE, ls='--', lw=.8)
    a.text(598, 64, 'r0 = 60 m', ha='right', color=ORANGE, fontsize=8)
    a.set_xlabel('시간 (s)')
    a.set_ylabel('무리 중심 기준 위치 (m)')
    a.legend(fontsize=7, loc='center right')
    a.set_title('같은 방향으로 바로 뒤에서 600 s 동안 간격 고정')
    a = ax[2]
    for arm, color, label in (('nearest_15', RED, 'k-NN k=15 = Highest Degree β=15'), ('nearest_8', ORANGE, 'k-NN k=8'),
                              ('mti_k17_r120', BLUE, 'MTI k=17, R=120')):
        pts = [(r['small_cross'], r['small_along']) for r in traj if r['arm'] == arm and 'small_along' in r and abs(r['small_along']) < 400 and abs(r['small_cross']) < 400]
        a.scatter(*zip(*pts), s=14, color=color, alpha=.7, label=f'{label} ({len(pts)})')
    a.axhline(0, color=GREY, lw=.6)
    a.axvline(0, color=GREY, lw=.6)
    a.annotate('무리 진행 방향', xy=(0, 130), xytext=(0, 60), ha='center', arrowprops=dict(arrowstyle='->'))
    a.set_xlim(-200, 200)
    a.set_ylim(-220, 180)
    a.set_aspect('equal')
    a.set_xlabel('옆 방향 (m)')
    a.set_ylabel('진행 방향 (m, 음수 = 뒤)')
    a.legend(fontsize=7, loc='upper right')
    a.set_title('실패 에피소드 전체: 600 s 시점 떨어진 개체 위치')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_trailing.png')
    plt.close(fig)

    # where the gain comes from: share of the 500 runs converged by each time
    tail_arms = (('fc', INK, 'FC'), ('nearest_15', RED, f'k-NN k={KNN_MAIN}'), ('mti_k18_r190', BLUE, 'MTI k=18, R=190'), ('mfnn_89', PURPLE, 'MFNN 88구역'))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    grid = np.logspace(1, np.log10(600), 500)
    for arm, colour, label in tail_arms:
        t = outcome(arm, 'tc_seconds')
        share = np.array([(t <= g).mean() for g in grid])
        n_ok = int(np.isfinite(t).sum())
        ax[0].plot(grid, share, color=colour, lw=1.6, label=f'{label} (수렴 {n_ok}/500)')
        fine = np.linspace(10, 40, 301)
        ax[1].plot(fine, [(t <= g).mean() for g in fine], color=colour, lw=1.6, label=label)
    ax[0].set_xscale('log')
    ax[0].set_xticks([10, 20, 30, 50, 100, 200, 600])
    ax[0].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].set_xlabel('시간 (s, log)')
    ax[0].set_ylabel('그 시간까지 수렴한 비율 (500회)')
    ax[0].set_title('시간별 누적 수렴 비율 (실패한 실행은 끝까지 수렴하지 않은 것으로 셈)')
    ax[0].legend(fontsize=8, loc='lower right')
    ax[0].grid(alpha=.3)
    ax[1].set_xlim(10, 40)
    ax[1].set_ylim(0, .75)
    ax[1].set_xlabel('시간 (s)')
    ax[1].set_title('확대: 빠른 쪽 (10–40 s)')
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_tail.png')
    plt.close(fig)

    # residual steering of every method in one graph (same 40 seeds, success-first setting of each method)
    res_rows = [json.loads(l) for l in open(DATA / 'residual.jsonl')]
    U = np.load(DATA / 'residual_u.npz')
    t_u = (np.arange(U['fc'].shape[1]) + .5) * .5
    family = {'fc': ('#2f4b5f', '-'), 'random_0p97': ('#0d6150', '-'), 'distance_191p0': ('#0d6150', '--'), 'nearest_15': ('#0d6150', ':'),
              'farthest_18': ('#0d6150', '-.'), 'voronoi': ('#6a4b8a', '-'), 'mfnn_89': ('#6a4b8a', '--'), 'mti_k18_r190': ('#a06a1c', '-'),
              'mst_k19_c300': ('#a06a1c', '--'), 'active_w10': ('#9b3c3c', '-'), 'gaze_plus60': ('#9b3c3c', '--'), 'visual_a1p0': ('#9b3c3c', ':')}
    fig, ax = plt.subplots(figsize=(12, 6.6), constrained_layout=True)
    ends = []
    for arm, label, _, _ in RESIDUAL:
        colour, style = family[arm]
        med = np.maximum(np.median(U[arm], 0), 1e-10)
        ax.plot(t_u, med, color=colour, ls=style, lw=2.2 if arm == 'fc' else 1.4, zorder=3 if arm == 'fc' else 2)
        onsets = [x['onset'] / 10 for x in res_rows if x['arm'] == arm and x['success']]
        if onsets:
            t0 = float(np.median(onsets))
            ax.scatter([t0], [med[min(int(t0 / .5), len(med) - 1)]], s=28, color=colour, edgecolor='white', lw=.8, zorder=4)
        late = float(np.median([x['absu_late'] for x in res_rows if x['arm'] == arm]))
        ends.append([np.log10(max(med[-200:].mean(), 1e-10)), label, colour, style, late, len(onsets)])
    ends.sort(key=lambda e: e[0])                     # spread the end labels at least 0.32 decades apart
    placed = []
    for e in ends:
        y = e[0] if not placed else max(e[0], placed[-1] + .32)
        placed.append(y)
    shift = max(0, placed[-1] - 0.05)                  # keep the top label inside the axis
    placed = [p - shift if shift else p for p in placed]
    for (y0, label, colour, style, late, n_ok), y in zip(ends, placed):
        ax.plot([600, 612, 626], [10 ** y0, 10 ** y0, 10 ** y], color=colour, lw=.7, clip_on=False)
        ax.text(629, 10 ** y, f'{label}  ({late:.0e} rad/s{"" if n_ok else ", 수렴 0/40"})', color=colour, fontsize=8.3, va='center', clip_on=False)
    ax.set_yscale('log')
    ax.set_ylim(1e-9, 1.5)
    ax.set_xlim(0, 600)
    ax.yaxis.set_major_formatter(log_fmt)
    ax.set_xlabel('시간 (s)')
    ax.set_ylabel('평균 |u| (rad/s, 40개 초기조건의 중앙값, 로그 축)')
    ax.set_title('수렴 뒤 남는 조향: 각 방법의 04번 성공률 우선 설정, 같은 40개 초기조건(seed 1500–1539)', loc='left')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c, lw=2, label=l) for c, l in (('#2f4b5f', '기준 (FC)'), ('#0d6150', '개수·거리 계열'), ('#6a4b8a', '공간 구조 계열'),
                                                                           ('#a06a1c', '전환 계열'), ('#9b3c3c', '지각·주의 계열'))]
              + [Line2D([], [], marker='o', ls='', color='#55696c', markeredgecolor='white', label='수렴 시점 중앙값')],
              fontsize=8, frameon=False, loc='lower left', ncol=3)
    fig.savefig(OUT / 'fig_residual.png')
    plt.close(fig)

    # Metric Distance: trajectory only
    rec = run('distance', {'radius_m': 100.0}, 1502)
    st, act = rec['agent_states'], rec['binary_actions']
    lonely = ex['distance_1502']['lonely']
    outdeg = act.sum(2) - 1
    end = 1500
    fig, a = plt.subplots(figsize=(9, 7))
    for i in range(20):
        hot = i in lonely
        a.plot(st[:end:5, i, 0], st[:end:5, i, 1], color=RED if hot else GREY, lw=1.4 if hot else .7, alpha=.95 if hot else .5, zorder=3 if hot else 2)
    a.scatter(st[0, :, 0], st[0, :, 1], s=14, facecolor='white', edgecolor=INK, lw=.8, zorder=4, label='시작 위치')
    for i in lonely:
        zero = np.flatnonzero(outdeg[:, i] > 0)
        t0 = int(zero[-1]) + 1 if len(zero) and zero[-1] + 1 < end else None
        if t0 is not None:
            a.scatter([st[t0, i, 0]], [st[t0, i, 1]], s=40, marker='X', color=RED, zorder=5)
            a.annotate(f'{t0 / 10:.1f} s부터 이웃 0명', st[t0, i, :2], xytext=(8, 6), textcoords='offset points', fontsize=8, color=RED)
        a.annotate('', st[end - 1, i, :2], st[end - 60, i, :2], arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.2, mutation_scale=10), zorder=5)
    pair = ex['distance_1502']['pair_only']
    if pair:
        a.annotate(f'서로만 고르는 {len(pair)}대 (무리와는 선택 0)', st[end - 1, pair, :2].mean(0), xytext=(-150, 18), textcoords='offset points', fontsize=8.5, color=RED)
    c = st[end - 1, [i for i in range(20) if i not in lonely], :2].mean(0)
    a.annotate('무리', c, xytext=(10, -14), textcoords='offset points', fontsize=9, color=INK)
    a.set_aspect('equal', adjustable='datalim')
    a.set_xlabel('x (m)')
    a.set_ylabel('y (m)')
    a.legend(handles=[plt.Line2D([], [], color=GREY, lw=1, label='무리 개체'), plt.Line2D([], [], color=RED, lw=1.4, label=f'떨어진 개체 ({len(lonely)}대)'),
                      plt.Line2D([], [], marker='X', ls='', color=RED, label='이웃이 0명이 된 지점'),
                      plt.Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=INK, label='시작 위치')], fontsize=8, frameon=False, loc='best')
    a.set_title(f'Metric Distance R=100 m · seed 1502 · 0–{end // 10} s', loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_distance.png')
    plt.close(fig)

    # k-Farthest
    rec = run('farthest', {'k': 12}, 1560)
    st = rec['agent_states']
    st18 = run('farthest', {'k': 18}, 1542)['agent_states']
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15, .9]))
    paths(ax[0], st[5400:], stride=5, alpha=.5)
    ax[0].set_title('k-Farthest k=12 · seed 1560 (실패) · 540–600 s')
    a = ax[1]
    t = np.arange(st.shape[0]) / 10
    a.plot(t, polar(st), color=TEAL, label='정렬도 φ')
    a.plot(t, milling(st), color=RED, label='회전 정도')
    a.plot(t[:-1], np.abs(rec['control_inputs']).mean(1) / UMAX, color=GREY, lw=.6, label='평균 |u| / 최대 선회율')
    a.set_xlabel('시간 (s)')
    a.legend(fontsize=7)
    a.set_title('뭉쳐 있지만 600 s 내내 정렬 안 됨')
    a = ax[2]
    e18 = ex['farthest18_1542']
    dd = np.linalg.norm(st18[-1, :, None, :2] - st18[-1, None, :, :2], axis=-1)
    np.fill_diagonal(dd, np.inf)
    p = st18[-1, :, :2] - st18[-1, :, :2].mean(0)
    close = [(i, j, RED if dd[i, j] < 1 else ORANGE) for i, j in _mutual_pairs(dd) if dd[i, j] < 5]
    paired = {k for i, j, _ in close for k in (i, j)}
    rest = [i for i in range(20) if i not in paired]
    a.scatter(p[rest, 0], p[rest, 1], s=22, color=INK, zorder=3)
    for i, j, colour in close:                 # a pair closer than 1 m draws as one dot, so ring every close pair
        mid = p[[i, j]].mean(0)
        a.scatter(*p[[i, j]].T, s=22, color=colour, zorder=4)
        a.scatter([mid[0]], [mid[1]], s=260, facecolor='none', edgecolor=colour, lw=1.6, zorder=5)
        label = f'{dd[i, j] * 100:.0f} cm' if dd[i, j] < 1 else f'{dd[i, j]:.1f} m'
        a.annotate(f'2대 · {label}', mid, fontsize=7.5, color=colour, xytext=(9, 5), textcoords='offset points', zorder=6)
    n_red = sum(c == RED for _, _, c in close)
    from matplotlib.lines import Line2D
    a.legend(handles=[Line2D([], [], marker='o', ls='', markersize=11, markerfacecolor='none', markeredgecolor=RED, mew=1.6, label=f'1 m 안에 붙은 두 대 ({n_red}쌍)'),
                      Line2D([], [], marker='o', ls='', markersize=11, markerfacecolor='none', markeredgecolor=ORANGE, mew=1.6, label=f'1–5 m 안의 두 대 ({len(close) - n_red}쌍)'),
                      Line2D([], [], marker='o', ls='', markersize=5, color=INK, label='그 밖의 개체')], fontsize=7.5, loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False)
    a.text(1.03, 0.72, f'같은 초기조건의 FC(600 s):\n가장 가까운 두 대도 {e18["fc_min_pair_m"]:.1f} m', transform=a.transAxes, fontsize=8, color=INK, va='top')
    a.set_aspect('equal')
    a.set_xlabel('x (m, 무리 중심 기준)')
    a.set_ylabel('y (m)')
    a.set_title('k-Farthest k=18 · seed 1542 · 600 s 배치')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_farthest.png')
    plt.close(fig)

    # Voronoi
    st = np.load(S / 'nonfc_trajectory_cases_20261112/raw/voronoi_s1769.npz')['agent_states']
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    paths(ax[0], st[:1900], stride=10, alpha=.3)
    ax[0].set_title(f'Voronoi · seed 1769 (중앙값 성공 {ex["voronoi_1769"]["tc"]:.1f} s) · 0–190 s')
    a = ax[1]
    gaps = [r['gap_min_end'] for r in traj if r['arm'] == 'voronoi' and 'gap_min_end' in r]
    a.hist(gaps, bins=np.arange(55, 80, 1), color=RED, alpha=.8)
    a.axvline(60, color=ORANGE, ls='--')
    a.text(60.4, a.get_ylim()[1] * .92, 'r0 = 60 m (연결 기준)', color=ORANGE, fontsize=8)
    a.set_xlabel('600 s 시점 떨어진 개체와 무리 사이 최소 거리 (m)')
    a.set_ylabel('실패 에피소드 수')
    a.set_title(f'떨어진 개체가 있는 실패 {len(gaps)}회의 간격')
    a = ax[2]
    for arm, c, lab in (('fc', TEAL, 'FC'), ('voronoi', RED, 'Voronoi')):
        v = F[f'{arm}__t_conn'] / 10
        v = v[v >= 0]
        a.hist(v, bins=np.linspace(0, 600, 61), color=c, alpha=.6, label=f'{lab} (중앙값 {np.median(v):.0f} s)')
    a.set_xlabel('r0 연결이 100상태 유지되기까지 (s)')
    a.set_ylabel('에피소드 수')
    a.legend(fontsize=8)
    a.set_title('모이는 데 걸리는 시간')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_voronoi.png')
    plt.close(fig)

    # MTI
    rec = run('mti', MTI_BEST, 1815, log_modes=True)
    st, modes = rec['agent_states'], rec['modes'].astype(int)
    fc = run('fc', {}, 1815)['agent_states']
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    paths(ax[0], st[300:800], stride=5, alpha=.45)
    ax[0].set_title('MTI k=18, R=190 · seed 1815 · 30–80 s: 소용돌이')
    a = ax[1]
    t = np.arange(1300) / 10
    a.plot(t, milling(st[:1300]), color=RED, label='MTI 회전 정도')
    a.plot(t, polar(st[:1300]), color=TEAL, label='MTI 정렬도 φ')
    a.plot(t, polar(fc[:1300]), color=INK, ls='--', lw=.9, label='FC 정렬도 φ (같은 초기조건)')
    a2 = a.twinx()
    a2.fill_between(t, modes[:1300].sum(1), color=BLUE, alpha=.15, step='post')
    a2.set_ylabel('MET 모드 개체 수', color=BLUE)
    a2.set_ylim(0, 20)
    a.set_xlabel('시간 (s)')
    a.legend(fontsize=7, loc='center left')
    a.set_title(f'FC {ex["mti_1815"]["fc_tc"]:.1f} s → MTI {ex["mti_1815"]["tc"]:.1f} s')
    a = ax[2]
    rows = sorted((r for r in traj if r['arm'] == 'mti_k18_r190'), key=lambda r: r['seed'])
    t_m = dict(zip(SEEDS, outcome('mti_k18_r190', 'tc_seconds')))
    fcd = dict(zip(SEEDS, fc_t))
    xs = [r['milling_early'] for r in rows]                   # fixed 60 s window; switch counts grow with run length by construction
    ys = [t_m[r['seed']] for r in rows]                       # the rule's own time (a difference from FC would mix in FC's noise)
    a.scatter(xs, ys, s=7, color=BLUE, alpha=.5, lw=0)
    a.set_yscale('log')
    a.set_xlabel('처음 60 s 평균 회전 정도')
    a.set_ylabel('MTI 수렴 시간 (s, log)')
    a.set_title(f'초반 소용돌이가 클수록 느림 (Spearman ρ={st_json["modes_mti_k18_r190"]["rho_milling_own_time"]:.2f}, n=500)')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_mti.png')
    plt.close(fig)

    # MST
    rec = run('motion_salience', MST_BEST, 1828, log_modes=True)
    st, focus = rec['agent_states'], rec['modes'].astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    paths(ax[0], st[:3500], stride=10, alpha=.3)
    ax[0].set_title(f'MST k=19, C=300 · seed 1828 · 0–350 s (FC {ex["mst_1828"]["fc_tc"]:.1f} s → {ex["mst_1828"]["tc"]:.0f} s)')
    a = ax[1]
    tt = np.arange(0, 3600, 10)
    a.step(tt / 10, [comps(st[i, :, :2])[0] for i in tt], color=RED, where='post', label='무리 수')
    a2 = a.twinx()
    a2.plot(np.arange(3600) / 10, focus[:3600].sum(1), color=PURPLE, lw=.7)
    a2.set_ylabel('한 명에게 집중 중인 개체 수', color=PURPLE)
    a.set_xlabel('시간 (s)')
    a.set_ylabel('r0 연결 성분 수')
    a.set_title('집중이 켜질 때마다 쪼개졌다 합쳐짐')
    a = ax[2]
    rows = sorted((r for r in traj if r['arm'] == 'mst_k19_c300'), key=lambda r: r['seed'])
    t_s = dict(zip(SEEDS, outcome('mst_k19_c300', 'tc_seconds')))
    xs = [r['mode_entries'] for r in rows]
    ys = [t_s[r['seed']] for r in rows]
    a.scatter(xs, ys, s=7, color=PURPLE, alpha=.5, lw=0)
    a.set_yscale('log')
    a.set_xlabel('에피소드 전체 집중 진입 횟수')
    a.set_ylabel('MST 수렴 시간 (s, log)')
    a.set_title(f'집중 진입이 많을수록 느림 (ρ={st_json["modes_mst_k19_c300"]["rho_own_time"]:.2f}, n=500)')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_mst.png')
    plt.close(fig)

    # single-neighbour rules and the MTI default
    R = S / 'extra_five_nominal_20261105/raw'
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, policy, title, sl in ((ax[0, 0], 'gazing_preference', 'Gazing Preference · seed 1500 · 540–600 s', slice(5400, 6001)),
                                 (ax[0, 1], 'visual_attention', 'Visual Attention · seed 1500 · 540–600 s', slice(5400, 6001)),
                                 (ax[0, 2], 'active_search', 'Active Search · seed 1500 · 0–300 s', slice(0, 3001))):
        paths(a, np.load(R / policy / 'seed_001500.npz')['agent_states'][sl], stride=5, alpha=.45)
        a.set_title(title, fontsize=9)
    a = ax[1, 0]
    z = np.load(R / 'mti/seed_001500.npz')
    outdeg = z['binary_actions'].sum(2) - 1
    a.plot(np.arange(1200) / 10, outdeg[:1200].mean(1), color=BLUE, label='평균 이웃 수')
    a.plot(np.arange(1200) / 10, (outdeg[:1200] == 0).sum(1), color=RED, label='이웃 0명인 개체 수')
    a.plot(np.arange(1201) / 10, z['phi'][:1201] * 20, color=TEAL, ls='--', label='정렬도 φ × 20')
    a.set_xlabel('시간 (s)')
    a.legend(fontsize=7)
    a.set_title('MTI 기본값(k=12, R=60) · seed 1500', fontsize=9)
    arms = [('X_fc', 'FC'), ('X_mti', 'MTI 기본'), ('X_motion_salience', 'MST 기본'), ('X_active_search', 'Active'), ('X_gazing_preference', 'Gazing'), ('X_visual_attention', 'Visual')]
    for a, key, label, fmt in ((ax[1, 1], 'sat_late', '500–600 s 최대 선회율에 걸린 비율 (%)', lambda v: f'{v * 100:.0f}%'),
                               (ax[1, 2], 'milling_late', '500–600 s 회전 정도 (0 없음, 1 완전 회전)', lambda v: f'{v:.2f}')):
        vals = [st_json['extra'][k][key]['median'] for k, _ in arms]
        shown = [v * 100 for v in vals] if key == 'sat_late' else vals
        a.bar([l for _, l in arms], shown, color=[GREY, BLUE, PURPLE, ORANGE, RED, TEAL])
        for i, v in enumerate(vals):
            a.text(i, shown[i], fmt(v), ha='center', va='bottom', fontsize=8)
        a.set_ylabel(label)
        a.tick_params(axis='x', rotation=25)
    ax[1, 1].set_title('기본 설정 250회의 최대 선회 비율', fontsize=9)
    ax[1, 2].set_title('기본 설정 250회의 회전 정도', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_single.png')
    plt.close(fig)


def stage_manifest():
    files = sorted(p for p in DATA.glob('*') if p.is_file() and p.suffix != '.partial') + [OUT / f for f in FIGURES]
    manifest = {'schema': 'heuristic-weakness-evidence-1', 'created_unix': time.time(),
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'resim_jobs': len(jobs()), 'files': {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (OUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=['features', 'resim', 'extra', 'residual', 'interventions', 'stats', 'examples',
                                                           'figures', 'manifest', 'all'])
    parser.add_argument('--workers', type=int, default=3, help='keep small: this machine shut down under a heavy parallel run')
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    order = ['features', 'resim', 'extra', 'residual', 'interventions', 'stats', 'examples', 'figures', 'manifest']
    for stage in order if args.stage == 'all' else [args.stage]:
        started = time.time()
        {'features': stage_features, 'resim': lambda: stage_resim(args.workers), 'extra': lambda: stage_extra(args.workers),
         'residual': lambda: stage_residual(args.workers), 'interventions': lambda: stage_interventions(args.workers),
         'stats': stage_stats, 'examples': stage_examples, 'figures': stage_figures, 'manifest': stage_manifest}[stage]()
        print(f'{stage} done in {time.time() - started:.0f} s', flush=True)


if __name__ == '__main__':
    main()
