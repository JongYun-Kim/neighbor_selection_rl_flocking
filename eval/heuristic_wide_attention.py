"""Widened-range one-neighbour rules: the two settings that converge at all outside the original axes.

  Gazing Preference  beta=0.5, lambda=8, theta_g=-60 deg   (attention_expansion arm wide_gazing_preference_7152bb6eac)
  Active Search      time_window=1                         (arm active_w1; the history rule is off, so each agent
                                                            picks one uniformly random neighbour every step)

Both are re-simulated on the final seeds 1500-1999 with the batch engine and checked against the stored final
outcomes, then compared success vs failure to explain why the few successes happen.

Stages: series -> data/<arm>.npz (1 s series + 1 s states) and data/<arm>_episodes.json; repeats -> data/repeats.json
        (same seed, 20 random draws); stats -> data/stats.json;
        figures -> fig_wide_*.png; manifest -> MANIFEST.json
Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_wide_attention --stage all
"""
import argparse
import csv
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
EXP = S / 'attention_expansion_20261111'
OUT = S / 'wide_attention_20261120'
DATA = OUT / 'data'
SEEDS = list(range(1500, 2000))
R0, UMAX = 60.0, 8 / 15
STEPS = 6000
ARMS = {
    'gaze': dict(arm_id='wide_gazing_preference_7152bb6eac', policy='gazing_preference',
                 label='Gazing Preference λ=8 · θ=-60°'),
    'active': dict(arm_id='active_w1', policy='active_search', label='Active Search 이력 1스텝'),
}
CHUNK = 10
FIGS = ('fig_wide_success_paths', 'fig_wide_why')


def _cool():
    from eval.heuristic_knn_full_final import wait_until_cool
    wait_until_cool(limit=88.0, resume=80.0)


def stored(arm_id):
    out = {}
    with open(EXP / 'final/episodes.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['arm_id'] == arm_id:
                out[int(r['seed'])] = r
    assert sorted(out) == SEEDS, arm_id
    return out


def fc_outcomes():
    out = {}
    with open(S / 'final/episodes.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['arm_id'] == 'fc':
                out[int(r['seed'])] = (int(float(r['success'])), float(r['tc_seconds']) if r['tc_seconds'] else None)
    assert sorted(out) == SEEDS
    return out


def parameters(key):
    with open(EXP / 'final/summary.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['arm_id'] == ARMS[key]['arm_id']:
                return json.loads(r['parameters_json'])
    raise KeyError(key)


# ----------------------------------------------------------------------------- series

def _milling(st):
    p, v = st[..., :2], st[..., 2:4]
    c = p - p.mean(-2, keepdims=True)
    cross = c[..., 0] * v[..., 1] - c[..., 1] * v[..., 0]
    return np.abs(cross.sum(-1)) / (np.linalg.norm(c, axis=-1) * np.linalg.norm(v, axis=-1)).sum(-1)


def _first_hold(mask, w):
    c = np.concatenate(([0], np.cumsum(mask.astype(int))))
    ok = (c[w:] - c[:-w]) == w
    return int(np.argmax(ok) + w - 1) if ok.any() else -1


def _stab_mask(s, w=100):
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(s, w)
    rel = (win.max(-1) - win.min(-1)) / np.maximum(win.mean(-1), 1e-9)
    m = np.zeros_like(s, dtype=bool)
    m[w - 1:] = rel < 0.05
    return m


def _job(args):
    key, seeds = args
    from eval.heuristic_sweep_engine import _simulate_chunk, initial_state
    from eval.protocol import C2_EVAL_ID, judge_episode
    from eval.heuristic_policies import create_policy
    from types import SimpleNamespace
    _cool()
    params = parameters(key)
    env = SimpleNamespace(config=SimpleNamespace(env=SimpleNamespace(dt=.1, periodic_boundary=False),
                                                 control=SimpleNamespace(speed=15.0)), episode_position_bound=250.0)
    rng_seeds = [int(np.random.SeedSequence([42, s]).generate_state(1)[0]) for s in seeds]
    _, meta = create_policy(ARMS[key]['policy'], env, params, rng_seeds[0])
    rec, _ = _simulate_chunk(ARMS[key]['policy'], [meta['parameters']] * len(seeds), seeds,
                             [initial_state(s, 20, 250.0) for s in seeds], rng_seeds, STEPS, record_states=True)
    out = []
    idx = np.arange(20)
    for b, seed in enumerate(seeds):
        st, act, u = rec['agent_states'][b], rec['binary_actions'][b], rec['control_inputs'][b]
        j = judge_episode(C2_EVAL_ID, rec['phi'][b], rec['s_ent'][b], rec['n_comp_r0'][b], rec['reward'][b])
        a = act.copy()
        a[:, idx, idx] = False
        target = a.argmax(2)                                     # the single chosen neighbour of each agent
        indeg0 = (a.sum(1) == 0).mean(1)                         # share of agents nobody picked
        d = np.linalg.norm(st[:-1, :, None, :2] - st[:-1, None, :, :2], axis=-1)
        sel_d = np.take_along_axis(d, target[..., None], axis=2)[..., 0]
        d[:, idx, idx] = np.inf
        nn_d = d.min(2)
        sat = (np.abs(u) >= UMAX - 1e-6).mean(1)
        # how often an agent keeps the same neighbour as one step earlier
        keep = np.concatenate(([np.nan], (target[1:] == target[:-1]).mean(1)))
        mill = _milling(st[::10])
        phi, ncomp, sent = rec['phi'][b].astype(float), rec['n_comp_r0'][b].astype(float), rec['s_ent'][b].astype(float)
        per_s = lambda x: x[:6000].reshape(600, 10).mean(1)
        out.append(dict(
            seed=seed, success=int(bool(j['success'])), onset=int(j['t_fire']),
            t_align=_first_hold(phi > 0.98, 50), t_conn=_first_hold(ncomp == 1, 100), t_stab=_first_hold(_stab_mask(sent), 100),
            phi=phi[::10].astype(np.float32), ncomp=ncomp[::10].astype(np.float32), sent=sent[::10].astype(np.float32),
            mill=mill.astype(np.float32), sat=per_s(sat).astype(np.float32), indeg0=per_s(indeg0).astype(np.float32),
            sel_d=per_s(np.median(sel_d, 1)).astype(np.float32), nn_d=per_s(np.median(nn_d, 1)).astype(np.float32),
            keep=per_s(np.nan_to_num(keep, nan=0.0)).astype(np.float32),
            states=np.concatenate((st[::10, :, :2], st[::10, :, 4:5]), -1).astype(np.float32)))
    return key, out


def stage_series(workers, keys):
    DATA.mkdir(parents=True, exist_ok=True)
    for key in keys:
        ref = stored(ARMS[key]['arm_id'])
        jobs = [(key, SEEDS[i:i + CHUNK]) for i in range(0, len(SEEDS), CHUNK)]
        rows = []
        t0 = time.time()
        with Pool(workers) as pool:
            for n, (_, part) in enumerate(pool.imap(_job, jobs), 1):
                rows += part
                print(f'{key} {n}/{len(jobs)} chunks {time.time() - t0:.0f}s', flush=True)
        rows.sort(key=lambda r: r['seed'])
        for r in rows:
            s = ref[r['seed']]
            assert r['success'] == int(float(s['success'])), (key, r['seed'])
            if r['success']:
                assert abs(r['onset'] * .1 - float(s['tc_seconds'])) < 1e-6, (key, r['seed'])
        series = ('phi', 'ncomp', 'sent', 'mill', 'sat', 'indeg0', 'sel_d', 'nn_d', 'keep', 'states')
        np.savez_compressed(DATA / f'{key}.npz', seed=np.array(SEEDS), **{k: np.stack([r[k] for r in rows]) for k in series})
        (DATA / f'{key}_episodes.json').write_text(json.dumps(
            [{k: r[k] for k in ('seed', 'success', 'onset', 't_align', 't_conn', 't_stab')} for r in rows]))
        print(key, 'stored outcomes reproduced:', sum(r['success'] for r in rows), '/ 500', flush=True)


# ----------------------------------------------------------------------------- repeats

DRAWS = 20


def _repeat_job(args):
    key, seed = args
    from eval.heuristic_sweep_engine import _simulate_chunk, initial_state
    from eval.protocol import C2_EVAL_ID, judge_episode
    from eval.heuristic_policies import create_policy
    from types import SimpleNamespace
    _cool()
    params = parameters(key)
    env = SimpleNamespace(config=SimpleNamespace(env=SimpleNamespace(dt=.1, periodic_boundary=False),
                                                 control=SimpleNamespace(speed=15.0)), episode_position_bound=250.0)
    # draw 0 is the study's own random stream (policy seed 42); draws 1.. use policy seeds 1001..
    rng = [int(np.random.SeedSequence([42 if d == 0 else 1000 + d, seed]).generate_state(1)[0]) for d in range(DRAWS)]
    _, meta = create_policy(ARMS[key]['policy'], env, params, rng[0])
    rec, _ = _simulate_chunk(ARMS[key]['policy'], [meta['parameters']] * DRAWS, [seed] * DRAWS,
                             [initial_state(seed, 20, 250.0)] * DRAWS, rng, STEPS)
    out = []
    for b in range(DRAWS):
        j = judge_episode(C2_EVAL_ID, rec['phi'][b], rec['s_ent'][b], rec['n_comp_r0'][b], rec['reward'][b])
        out.append(dict(draw=b, success=int(bool(j['success'])), tc=float(j['t_fire']) * .1 if j['success'] else None))
    return key, seed, out


def stage_repeats(workers):
    """Same initial condition, different random draws: 5 stored successes and 5 stored failures per rule."""
    jobs = []
    for key in ARMS:
        ep = json.loads((DATA / f'{key}_episodes.json').read_text())
        succ = [e['seed'] for e in ep if e['success']]
        fail = [e['seed'] for e in ep if not e['success']]
        pick = list(np.random.default_rng(7).choice(succ, 5, replace=False)) + list(np.random.default_rng(8).choice(fail, 5, replace=False))
        jobs += [(key, int(s)) for s in pick]
    res = {k: {} for k in ARMS}
    stored_ok = {k: {e['seed']: e['success'] for e in json.loads((DATA / f'{k}_episodes.json').read_text())} for k in ARMS}
    with Pool(workers) as pool:
        for key, seed, out in pool.imap(_repeat_job, jobs):
            assert out[0]['success'] == stored_ok[key][seed], (key, seed)   # draw 0 reproduces the stored run
            res[key][str(seed)] = dict(stored_success=stored_ok[key][seed], draws=out)
            print(key, seed, 'stored', stored_ok[key][seed], 'draw successes', sum(o['success'] for o in out), '/', DRAWS, flush=True)
    (DATA / 'repeats.json').write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- stats

def _load(key):
    z = np.load(DATA / f'{key}.npz')
    ep = json.loads((DATA / f'{key}_episodes.json').read_text())
    return z, ep


def _auc(pos, neg):
    """P(a success value > a failure value), ties counted half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None]).mean()
    eq = (pos[:, None] == neg[None]).mean()
    return float(gt + eq / 2)


def _med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def stage_stats():
    fc = fc_outcomes()
    init = {}
    from eval.heuristic_sweep_engine import initial_state
    for s in SEEDS:
        st = initial_state(s, 20, 250.0)
        init[s] = dict(phi0=float(np.abs(np.exp(1j * st[:, 4]).mean())),
                       spread0=float(np.sqrt(st[:, :2].var(0).sum())))
    out = {}
    for key in ARMS:
        z, ep = _load(key)
        succ = np.array([e['success'] for e in ep], bool)
        onset = np.array([e['onset'] for e in ep])
        seeds = np.array([e['seed'] for e in ep])
        fc_t = np.array([fc[s][1] if fc[s][0] else np.inf for s in seeds])
        phi0 = np.array([init[s]['phi0'] for s in seeds])
        spread0 = np.array([init[s]['spread0'] for s in seeds])
        t_align = np.array([e['t_align'] for e in ep]); t_conn = np.array([e['t_conn'] for e in ep]); t_stab = np.array([e['t_stab'] for e in ep])
        fail = ~succ
        # which condition a failed run never held
        never = dict(align=int((fail & (t_align < 0)).sum()), conn=int((fail & (t_conn < 0)).sum()), stab=int((fail & (t_stab < 0)).sum()),
                     all_held_apart=int((fail & (t_align >= 0) & (t_conn >= 0) & (t_stab >= 0)).sum()))
        # exclusive: the first condition (connection, then alignment, then stability) a failed run never held
        c_conn = fail & (t_conn < 0)
        c_align = fail & ~c_conn & (t_align < 0)
        c_stab = fail & ~c_conn & ~c_align & (t_stab < 0)
        fail_class = dict(conn=int(c_conn.sum()), align=int(c_align.sum()), stab=int(c_stab.sum()),
                          apart=int((fail & ~c_conn & ~c_align & ~c_stab).sum()))
        assert sum(fail_class.values()) == int(fail.sum())
        resplit, end_conn = 0, 0
        for k in np.flatnonzero(succ):
            after = z['ncomp'][k, int(np.ceil(onset[k] / 10)) + 1:]
            resplit += int((after > 1).any())
            end_conn += int(z['ncomp'][k, -1] == 1)
        late = slice(500, 600)
        mill_late, phi_late, ncomp_late = z['mill'][:, late].mean(1), z['phi'][:, late].mean(1), z['ncomp'][:, late].mean(1)
        early = slice(0, 60)
        mill_early, phi_early, sat_early = z['mill'][:, early].mean(1), z['phi'][:, early].mean(1), z['sat'][:, early].mean(1)
        sat_all = z['sat'].mean(1)
        conn_share = (z['ncomp'] == 1).mean(1)
        # FC-time terciles of the seeds: how often each converges
        q = np.quantile(fc_t[np.isfinite(fc_t)], [1 / 3, 2 / 3])
        terc = np.digitize(fc_t, q)
        by_terc = [dict(n=int((terc == k).sum()), success=int((succ & (terc == k)).sum())) for k in range(3)]
        d = dict(
            n=len(ep), n_success=int(succ.sum()), tc=dict(q25=float(np.quantile(onset[succ] * .1, .25)), median=float(np.median(onset[succ] * .1)),
                                                        q75=float(np.quantile(onset[succ] * .1, .75)), min=float(onset[succ].min() * .1), max=float(onset[succ].max() * .1)),
            never_held=never, fail_class=fail_class, post_verdict=dict(resplit=resplit, connected_at_600=end_conn),
            fail_groups=dict(t60=_med(z['ncomp'][fail, 60]), t300=_med(z['ncomp'][fail, 300]), t600=_med(z['ncomp'][fail, 600]),
                             connected_share=_med((z['ncomp'][fail] == 1).mean(1))),
            fail_phi_late_hi=_med((z['phi'][fail, 500:] > 0.98).mean(1)),
            fail_late=dict(mill=_med(mill_late[fail]), phi=_med(phi_late[fail]), ncomp=_med(ncomp_late[fail]),
                           connected_share=_med(conn_share[fail]), mill_gt_05=float((mill_late[fail] > 0.5).mean())),
            succ_late=dict(mill=_med(mill_late[succ]), phi=_med(phi_late[succ]), ncomp=_med(ncomp_late[succ])),
            early=dict(mill_succ=_med(mill_early[succ]), mill_fail=_med(mill_early[fail]), auc_mill=_auc(mill_early[succ], mill_early[fail]),
                       phi_succ=_med(phi_early[succ]), phi_fail=_med(phi_early[fail]), auc_phi=_auc(phi_early[succ], phi_early[fail]),
                       sat_succ=_med(sat_early[succ]), sat_fail=_med(sat_early[fail])),
            sat_all=dict(succ=_med(sat_all[succ]), fail=_med(sat_all[fail])),
            initial=dict(phi0_succ=_med(phi0[succ]), phi0_fail=_med(phi0[fail]), auc_phi0=_auc(phi0[succ], phi0[fail]),
                         spread0_succ=_med(spread0[succ]), spread0_fail=_med(spread0[fail]), auc_spread0=_auc(spread0[succ], spread0[fail])),
            fc=dict(fc_tc_succ=_med(fc_t[succ]), fc_tc_fail=_med(fc_t[fail & np.isfinite(fc_t)]),
                    auc_fc=_auc(-np.minimum(fc_t[succ], 999), -np.minimum(fc_t[fail], 999)), terciles=by_terc,
                    tercile_edges=[float(x) for x in q], fc_fail_n=int((~np.isfinite(fc_t)).sum()),
                    slower_than_fc=int((onset[succ] * .1 > fc_t[succ]).sum())),
            keep=dict(succ=_med(z['keep'][succ].mean(1)), fail=_med(z['keep'][fail].mean(1))),
            indeg0=dict(succ=_med(z['indeg0'][succ].mean(1)), fail=_med(z['indeg0'][fail].mean(1))),
            sel_d=dict(succ=_med(z['sel_d'][succ, :60].mean(1)), fail=_med(z['sel_d'][fail, :60].mean(1))),
            # the moment each condition was first held, successes only
            succ_cond=dict(t_align=_med(t_align[succ] * .1), t_conn=_med(t_conn[succ] * .1), t_stab=_med(t_stab[succ] * .1)),
        )
        # time-resolved: mill/phi medians per second for successes and failures (for figures)
        d['curves'] = {k: dict(succ=np.median(z[k][succ], 0).round(4).tolist(), fail=np.median(z[k][fail], 0).round(4).tolist())
                       for k in ('mill', 'phi', 'ncomp', 'sat')}
        order = np.argsort(onset[succ])
        ss = seeds[succ][order]
        d['examples'] = dict(fast=int(ss[0]), median=int(ss[len(ss) // 2]), slow=int(ss[-1]),
                             fail=int(seeds[fail][np.argmin(np.abs(mill_late[fail] - np.median(mill_late[fail])))]))
        rp = json.loads((DATA / 'repeats.json').read_text())[key]
        cnt = {s: sum(o['success'] for o in v['draws']) for s, v in rp.items()}
        d['repeats'] = dict(draws=DRAWS, per_seed={s: dict(stored=rp[s]['stored_success'], successes=cnt[s]) for s in rp},
                            stored_success_range=[min(c for s, c in cnt.items() if rp[s]['stored_success']), max(c for s, c in cnt.items() if rp[s]['stored_success'])],
                            stored_fail_range=[min(c for s, c in cnt.items() if not rp[s]['stored_success']), max(c for s, c in cnt.items() if not rp[s]['stored_success'])],
                            fail_seeds_with_success=sum(1 for s, c in cnt.items() if not rp[s]['stored_success'] and c > 0),
                            success_seeds_with_failure=sum(1 for s, c in cnt.items() if rp[s]['stored_success'] and c < DRAWS))
        out[key] = d
        print(key, json.dumps({k: v for k, v in d.items() if k != 'curves'}, ensure_ascii=False), flush=True)
    (DATA / 'stats.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------- figures (filled in after the stats)

def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 9.5, 'figure.dpi': 130,
                         'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def _paths(ax, st, t0, t1, title, mark_end=True):
    p = st[t0:t1 + 1]
    for i in range(p.shape[1]):
        ax.plot(p[:, i, 0], p[:, i, 1], lw=0.6, color='#8a9a98', alpha=0.8)
    ax.scatter(p[0, :, 0], p[0, :, 1], s=7, facecolors='none', edgecolors='#8a9a98', lw=0.6)
    if mark_end:
        e = p[-1]
        ax.quiver(e[:, 0], e[:, 1], np.cos(e[:, 2]), np.sin(e[:, 2]), color='#9b3c3c', scale=22, width=0.008, headwidth=4)
    ax.set_aspect('equal', 'datalim')
    ax.set_title(title)
    ax.tick_params(labelsize=7)


def stage_figures():
    plt = _plt()
    st = json.loads((DATA / 'stats.json').read_text())
    # 1) successful runs (fast / median / slow) and one typical failure, for both rules
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for row, key in enumerate(ARMS):
        z, ep = _load(key)
        on = {e['seed']: e['onset'] for e in ep}
        ex = st[key]['examples']
        for col, (kind, label) in enumerate((('fast', '가장 빠른 성공'), ('median', '중간 성공'), ('slow', '가장 느린 성공'))):
            s = ex[kind]
            t1 = int(np.ceil(on[s] / 10))
            _paths(axes[row, col], z['states'][s - 1500], 0, t1, f'{label} · seed {s} · {on[s] / 10:.0f} s')
        s = ex['fail']
        _paths(axes[row, 3], z['states'][s - 1500], 500, 600, f'실패 예 · seed {s} · 500–600 s', mark_end=True)
        axes[row, 0].set_ylabel(ARMS[key]['label'] + '\n\ny (m)')
    fig.text(0.01, 0.005, '회색 선: 0 s부터 수렴 판정 시점까지의 궤적(실패 예는 마지막 100 s), 빈 원: 시작 위치, 빨간 화살표: 마지막 위치와 진행 방향.', fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / 'fig_wide_success_paths.png')
    plt.close(fig)
    _why_figure(plt, st)


def _why_figure(plt, st):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), gridspec_kw=dict(width_ratios=[1.5, 1, 1.1]))
    green, red, grey = '#2f7d5b', '#b34237', '#8a9a98'
    for row, key in enumerate(ARMS):
        z, ep = _load(key)
        on = {e['seed']: e['onset'] for e in ep}
        d = st[key]
        t = np.arange(601)
        ax = axes[row, 0]
        if key == 'gaze':
            s = d['examples']['median']
            ax.step(t, z['ncomp'][s - 1500], where='post', color=red, lw=1)
            ax.set_ylabel('무리 수 (60 m 기준)', color=red)
            ax2 = ax.twinx()
            ax2.plot(t, z['phi'][s - 1500], color=green, lw=0.8)
            ax2.set_ylim(0, 1.02)
            ax2.set_ylabel('정렬도 φ', color=green)
            ax2.spines['right'].set_visible(True)
            ax.axvline(on[s] / 10, color='k', lw=0.8, ls='--')
            ax.text(on[s] / 10 + 4, ax.get_ylim()[1] * 0.92, f'수렴 판정 {on[s] / 10:.0f} s', fontsize=8)
            ax.set_title(f'성공 예 seed {s}: 작은 무리들이 잠깐 한데 모였을 때 판정, 그 뒤 다시 갈라짐')
        else:
            s, f = d['examples']['median'], d['examples']['fail']
            ax.plot(t, z['phi'][f - 1500], color=grey, lw=0.7, label=f'실패 seed {f}')
            ax.plot(t, z['phi'][s - 1500], color=green, lw=0.8, label=f'성공 seed {s}')
            ax.axhline(0.98, color='k', lw=0.7, ls=':')
            ax.axvline(on[s] / 10, color=green, lw=0.8, ls='--')
            ax.set_ylim(0.85, 1.0)
            ax.set_xlim(100, 600)
            ax.set_ylabel('정렬도 φ')
            ax.legend(loc='lower right', fontsize=7.5, frameon=False)
            ax.set_title('모인 뒤에도 φ가 0.97 근처에서 흔들림: 0.98 위에 5 s 머물러야 성공')
        ax.set_xlabel('시간 (s)')
        # failure classes
        ax = axes[row, 1]
        fc = d['fail_class']
        labels = ['연결을 10 s\n유지 못함', '정렬을 5 s\n유지 못함', '공간 안정\n못함', '각각은 만족,\n동시에는 아님']
        vals = [fc['conn'], fc['align'], fc['stab'], fc['apart']]
        ax.barh(labels[::-1], vals[::-1], color=[grey, grey, grey, grey])
        for i, v in enumerate(vals[::-1]):
            ax.text(v + 4, i, str(v), va='center', fontsize=8)
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_title(f'실패 {d["n"] - d["n_success"]}회가 끝내 못 채운 조건')
        ax.tick_params(labelsize=7.5)
        # repeats
        ax = axes[row, 2]
        per = d['repeats']['per_seed']
        order = sorted(per, key=lambda s: (-per[s]['stored'], -per[s]['successes']))
        ys = np.arange(len(order))[::-1]
        ax.barh(ys, [per[s]['successes'] for s in order], color=[green if per[s]['stored'] else grey for s in order])
        ax.set_yticks(ys)
        ax.set_yticklabels([f'seed {s}' + (' (원래 성공)' if per[s]['stored'] else ' (원래 실패)') for s in order], fontsize=7)
        for y, s in zip(ys, order):
            ax.text(per[s]['successes'] + 0.3, y, f'{per[s]["successes"]}/{DRAWS}', va='center', fontsize=7.5)
        ax.set_xlim(0, DRAWS)
        ax.set_title(f'같은 초기조건, 무작위 선택만 바꿔 {DRAWS}번')
        axes[row, 0].annotate(ARMS[key]['label'], xy=(0, 1.13), xycoords='axes fraction', fontsize=10, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_wide_why.png')
    plt.close(fig)


def stage_manifest():
    files = [f'{f}.png' for f in FIGS] + ['data/stats.json', 'data/repeats.json'] + [f'data/{k}{s}' for k in ARMS for s in ('.npz', '_episodes.json')]
    (OUT / 'MANIFEST.json').write_text(json.dumps(dict(
        created_unix=time.time(), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files={f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['series', 'repeats', 'stats', 'figures', 'manifest', 'all'], required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--arms', default='gaze,active')
    a = ap.parse_args()
    if a.stage in ('series', 'all'):
        stage_series(a.workers, a.arms.split(','))
    if a.stage in ('repeats', 'all'):
        stage_repeats(a.workers)
    if a.stage in ('stats', 'all'):
        stage_stats()
    if a.stage in ('figures', 'all'):
        stage_figures()
    if a.stage in ('manifest', 'all'):
        stage_manifest()


if __name__ == '__main__':
    main()
