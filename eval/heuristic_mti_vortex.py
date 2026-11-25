"""Is the MTI vortex caused by MTI? A paired search over the 500 final seeds.

MTI (k=18, R=190) switches each agent between TOP (its 18 nearest) and MET (everyone within 190 m).
For every final seed, FC and MTI are re-run and the milling index |sum of angular momenta about the
centroid| / sum of their magnitudes is recorded every second. A vortex is a 10 s mean milling of at
least VORTEX within the first WINDOW_S seconds, the same window for both rules (a rule that converges
later would otherwise get more time to mill). The comparison is symmetric: seeds where only MTI forms
a vortex (FC below CALM) are set against seeds where only FC forms one (MTI below CALM).

Stages
  series   : FC and MTI on the 500 final seeds -> series.npz, series.json (must reproduce the stored outcomes)
  switch   : MTI mode logs: a typical seed (every step) and 40 sample seeds (switches per second) -> switch.npz, switch.json
  figures  : fig_mti_vortex_pairs.png, fig_mti_vortex_examples.png, fig_mti_vortex_counts.png, fig_mti_switch.png
  manifest : sha256 of the outputs and this file -> MANIFEST.json

Run (CPU temperature: keep --workers small):
  env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_mti_vortex --stage series --workers 3
"""
import argparse
import csv
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from eval import heuristic_weakness_evidence as W

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
OUT = S / 'mti_vortex_20261119'
SEEDS = tuple(range(1500, 2000))
MTI = {'k': 18, 'radius_m': 190.0, 'threshold_a': 0.1, 'threshold_b': 0.5}
ARMS = {'fc': ('fc', {}), 'mti': ('mti', MTI)}
WINDOW_S = 150
VORTEX, CALM = 0.5, 0.3          # 10 s mean milling: vortex at or above VORTEX, no vortex below CALM


def _judge(rec):
    from eval.protocol import C2_EVAL_ID, judge_episode
    j = judge_episode(C2_EVAL_ID, rec['phi'], rec['s_ent'], rec['n_comp_r0'], rec['reward'])
    return int(j['success']), int(j['t_fire'])


def _per_second(x):
    return np.asarray(x[:6000], dtype=float).reshape(600, 10).mean(1).astype(np.float32)


def peak(mill):
    """Largest 10 s mean milling in the first WINDOW_S seconds, and the second at which that 10 s window starts."""
    roll = np.convolve(mill[:WINDOW_S], np.ones(10) / 10, mode='valid')
    return float(roll.max()), int(roll.argmax())


def longest(mill):
    """Longest run of seconds (anywhere in 600 s) whose 10 s mean milling is at least VORTEX."""
    best = cur = 0
    for hot in np.convolve(mill, np.ones(10) / 10, mode='valid') >= VORTEX:
        cur = cur + 1 if hot else 0
        best = max(best, cur)
    return best


def first_vortex_s(mill):
    roll = np.convolve(mill[:WINDOW_S], np.ones(10) / 10, mode='valid')
    hit = np.flatnonzero(roll >= VORTEX)
    return int(hit[0]) if len(hit) else None


def series_job(job):
    arm, seed = job
    W._cool()
    policy, params = ARMS[arm]
    rec = W.run(policy, params, seed, log_modes=(arm == 'mti'))
    st = rec['agent_states']
    success, onset = _judge(rec)
    out = dict(arm=arm, seed=seed, success=success, onset=onset)
    arrays = dict(mill=_per_second(W.milling(st[:6000])), phi=_per_second(rec['phi'][:6000]))
    if arm == 'mti':
        arrays['met'] = _per_second(np.asarray(rec['modes'], dtype=float).mean(1))
    return out, arrays


def _stored(arm):
    path, name = {'fc': (W.FINAL, 'fc'), 'mti': (W.MTI_EP, 'mti_k18_r190')}[arm]
    rows = W.episode_table(path, name)
    return {s: (int(float(rows[s]['success'])), int(rows[s]['t_onset_step'])) for s in SEEDS}


def _check(rows):
    """The re-runs must reproduce the stored final outcomes (success and onset step) wherever they exist."""
    for arm in {r['arm'] for r in rows}:
        stored = _stored(arm)
        if stored is None:
            continue
        for r in rows:
            if r['arm'] == arm:
                ok, onset = stored[r['seed']]
                assert ok == r['success'] and (not ok or onset == r['onset']), (arm, r['seed'])


def stage_series(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a, s) for a in ('fc', 'mti') for s in SEEDS]
    rows, arrays = [], {}
    with Pool(workers) as pool:
        for i, (row, arr) in enumerate(pool.imap(series_job, jobs, chunksize=2)):
            rows.append(row)
            for k, v in arr.items():
                arrays.setdefault(f'{row["arm"]}__{k}', {})[row['seed']] = v
            if i % 100 == 0:
                print('series', i, '/', len(jobs), flush=True)
    _check(rows)
    np.savez_compressed(OUT / 'series.npz', **{k: np.stack([v[s] for s in SEEDS]) for k, v in arrays.items()})
    (OUT / 'series.json').write_text(json.dumps(dict(seeds=list(SEEDS), rows=rows), indent=1))


SWITCH_SEEDS = tuple(range(1500, 1540))


def mti_switch_counts():
    """Episode-level TOP<->MET switch counts of the 500 final MTI runs (weakness evidence re-simulation)."""
    rows = [json.loads(l) for l in open(W.DATA / 'traj_metrics.jsonl')]
    return {r['seed']: r['mode_switches'] for r in rows if r['arm'] == 'mti_k18_r190'}


def typical_seed():
    """The seed closest to the median in both switch count and MTI convergence time."""
    counts = mti_switch_counts()
    rows = json.loads((OUT / 'series.json').read_text())['rows']
    tc = {r['seed']: r['onset'] / 10 for r in rows if r['arm'] == 'mti'}
    mc, mt = np.median(list(counts.values())), np.median(list(tc.values()))
    return min(SEEDS, key=lambda s: (abs(counts[s] - mc) / mc + abs(tc[s] - mt) / mt, s))


def switch_job(seed):
    W._cool()
    rec = W.run('mti', MTI, seed, log_modes=True)
    m = np.asarray(rec['modes'], dtype=np.int8)[:6000]          # 1 = MET, 0 = TOP, one row per control step
    success, onset = _judge(rec)
    flips = np.concatenate([np.zeros((1, 20), bool), m[1:] != m[:-1]])
    per_s = (flips.sum(1).reshape(600, 10).sum(1) / 20).astype(np.float32)   # switches per agent per second
    return dict(seed=seed, success=success, onset=onset, switches=int(flips.sum())), per_s, m


def stage_switch(workers):
    ex = typical_seed()
    seeds = sorted(set(SWITCH_SEEDS) | {ex})
    with Pool(workers) as pool:
        done = pool.map(switch_job, seeds)
    counts = mti_switch_counts()
    for row, _, _ in done:                    # the logged runs must match the stored outcomes and switch counts
        assert row['switches'] == counts[row['seed']], row
    _check([dict(r, arm='mti') for r, _, _ in done])
    np.savez_compressed(OUT / 'switch.npz', seeds=np.array(seeds), per_second=np.stack([p for _, p, _ in done]),
                        example_modes=next(m for r, _, m in done if r['seed'] == ex))
    (OUT / 'switch.json').write_text(json.dumps(dict(example=ex, rows=[r for r, _, _ in done]), indent=1))


def switch_summary():
    counts = mti_switch_counts()
    rows = json.loads((OUT / 'series.json').read_text())['rows']
    tc = {r['seed']: r['onset'] / 10 for r in rows if r['arm'] == 'mti'}
    rate = np.array([counts[s] / 20 / tc[s] for s in SEEDS])           # switches per agent per second before convergence
    sw = json.loads((OUT / 'switch.json').read_text())
    z = np.load(OUT / 'switch.npz')
    ex = sw['example']
    er = next(r for r in sw['rows'] if r['seed'] == ex)
    m = z['example_modes']
    flips = np.concatenate([np.zeros((1, 20), bool), m[1:] != m[:-1]])
    win = np.convolve(flips.sum(1)[:er['onset']], np.ones(60), mode='valid')        # densest 6 s before convergence
    start = int(win.argmax())
    return dict(rate_median=float(np.median(rate)), rate_p10=float(np.quantile(rate, .1)), rate_p90=float(np.quantile(rate, .9)),
                switches_median=float(np.median(list(counts.values()))), example=ex, example_tc=er['onset'] / 10, example_switches=er['switches'],
                example_burst_start_s=start / 10, example_burst_switches=int(win.max()),
                after_convergence_switches=int(flips[er['onset'] + 100:].sum()),
                sample_after_onset_rate_median=float(np.median([z['per_second'][i][int(np.ceil(r['onset'] / 10)) + 10:].mean()
                                                                for i, r in enumerate(sw['rows'])])))


def classify():
    z = np.load(OUT / 'series.npz')
    rows = json.loads((OUT / 'series.json').read_text())['rows']
    onset = {(r['arm'], r['seed']): r['onset'] / 10 if r['success'] else None for r in rows}
    out = []
    for i, s in enumerate(SEEDS):
        pf, tf = peak(z['fc__mill'][i])
        pm, tm = peak(z['mti__mill'][i])
        out.append(dict(seed=s, fc_peak=pf, mti_peak=pm, mti_peak_s=tm, fc_tc=onset[('fc', s)], mti_tc=onset[('mti', s)],
                        mti_vortex_from_s=first_vortex_s(z['mti__mill'][i]),
                        met_during_vortex=float(z['mti__met'][i][tm:tm + 10].mean()),
                        fc_longest=longest(z['fc__mill'][i]), mti_longest=longest(z['mti__mill'][i]),
                        fc_early=float(z['fc__mill'][i][:60].mean()), mti_early=float(z['mti__mill'][i][:60].mean())))
    return out


def summary():
    from scipy import stats
    cls = classify()
    n = len(cls)
    q = lambda f: sum(1 for c in cls if f(c))
    only_mti = [c for c in cls if c['mti_peak'] >= VORTEX and c['fc_peak'] < CALM]
    only_fc = [c for c in cls if c['fc_peak'] >= VORTEX and c['mti_peak'] < CALM]
    out = dict(n=n, window_s=WINDOW_S, vortex=VORTEX, calm=CALM,
               mti_vortex=q(lambda c: c['mti_peak'] >= VORTEX), fc_vortex=q(lambda c: c['fc_peak'] >= VORTEX),
               both=q(lambda c: c['mti_peak'] >= VORTEX and c['fc_peak'] >= VORTEX), only_mti=len(only_mti), only_fc=len(only_fc),
               fc_peak_median=float(np.median([c['fc_peak'] for c in cls])), mti_peak_median=float(np.median([c['mti_peak'] for c in cls])),
               mti_higher=q(lambda c: c['mti_peak'] > c['fc_peak']))
    if (OUT / 'switch.json').exists():
        out['switch'] = switch_summary()
    out['wilcoxon_p'] = float(stats.wilcoxon([c['mti_peak'] for c in cls], [c['fc_peak'] for c in cls]).pvalue)
    b, c_ = out['only_mti'], out['only_fc']
    out['mcnemar_p'] = float(stats.binomtest(b, b + c_, .5).pvalue) if b + c_ else 1.0
    for arm in ('fc', 'mti'):
        long_ = [c[f'{arm}_longest'] for c in cls]
        out[f'{arm}_vortex_10s'] = int(sum(x >= 10 for x in long_))
        out[f'{arm}_vortex_20s'] = int(sum(x >= 20 for x in long_))
        out[f'{arm}_vortex_30s'] = int(sum(x >= 30 for x in long_))
        early = [c[f'{arm}_early'] for c in cls]
        tc = [c[f'{arm}_tc'] for c in cls]
        out[f'{arm}_rho_early_milling_own_time'] = float(stats.spearmanr(early, tc).statistic)
    if only_fc:
        out['only_fc_fc_tc_median'] = float(np.median([c['fc_tc'] for c in only_fc]))
        out['only_fc_mti_tc_median'] = float(np.median([c['mti_tc'] for c in only_fc]))
        out['only_fc_slower_share'] = float(np.mean([c['fc_tc'] > c['mti_tc'] for c in only_fc]))
    if only_mti:
        out['only_mti_fc_tc_median'] = float(np.median([c['fc_tc'] for c in only_mti]))
        out['only_mti_mti_tc_median'] = float(np.median([c['mti_tc'] for c in only_mti]))
        out['only_mti_slower_share'] = float(np.mean([c['mti_tc'] > c['fc_tc'] for c in only_mti]))
        out['only_mti_met_during_vortex_median'] = float(np.median([c['met_during_vortex'] for c in only_mti]))
        out['all_met_during_peak_median'] = float(np.median([c['met_during_vortex'] for c in cls]))
    return out


def examples():
    """The strongest vortex of one rule on a seed where the other rule stayed calm: (only MTI, only FC)."""
    cls = classify()
    only_mti = sorted((c for c in cls if c['mti_peak'] >= VORTEX and c['fc_peak'] < CALM), key=lambda c: (-c['mti_longest'], c['seed']))
    only_fc = sorted((c for c in cls if c['fc_peak'] >= VORTEX and c['mti_peak'] < CALM), key=lambda c: (-c['fc_longest'], c['seed']))
    return dict(only_mti=only_mti[0]['seed'], only_fc=only_fc[0]['seed'])


def stage_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib import font_manager
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 9.5, 'figure.dpi': 130,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
    GREY, LIGHT, RED, BLUE, INK, ORANGE, TEAL, PURPLE = '#9aa5a8', '#d5dadb', '#c0392b', '#2f6fa3', '#34495e', '#d9822b', '#0a7d6c', '#7d5ba6'
    cls, summ = classify(), summary()
    z = np.load(OUT / 'series.npz')

    # 1. paired peaks
    fig, ax = plt.subplots(figsize=(6.2, 5.6), constrained_layout=True)
    fp, mp = np.array([c['fc_peak'] for c in cls]), np.array([c['mti_peak'] for c in cls])
    only = (mp >= VORTEX) & (fp < CALM)
    rev = (fp >= VORTEX) & (mp < CALM)
    ax.scatter(fp[~only & ~rev], mp[~only & ~rev], s=10, color=GREY, alpha=.6, lw=0, label='그 밖의 초기조건')
    ax.scatter(fp[only], mp[only], s=16, color=RED, alpha=.85, lw=0, label=f'MTI만 소용돌이 ({only.sum()}개)')
    ax.scatter(fp[rev], mp[rev], s=16, color=BLUE, alpha=.85, lw=0, label=f'FC만 소용돌이 ({rev.sum()}개)')
    ax.plot([0, 1], [0, 1], color=INK, lw=.7, ls='--')
    ax.axhline(VORTEX, color=RED, lw=.6, ls=':')
    ax.axvline(CALM, color=GREY, lw=.6, ls=':')
    for key, colour in (('only_mti', RED), ('only_fc', BLUE)):
        seed = examples()[key]
        i = SEEDS.index(seed)
        ax.annotate(f'seed {seed}', (fp[i], mp[i]), xytext=(6, -10), textcoords='offset points', fontsize=8, color=colour)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_xlabel(f'FC: 처음 {WINDOW_S} s 안의 최대 회전 정도 (10 s 평균)')
    ax.set_ylabel(f'MTI k=18, R=190: 같은 지표')
    ax.set_title(f'같은 초기조건 500개 (대각선 위 = MTI가 더 크게 돎 {summ["mti_higher"]}개, 아래 {summ["n"] - summ["mti_higher"]}개)', loc='left')
    ax.legend(fontsize=8, loc='lower right', frameon=False)
    fig.savefig(OUT / 'fig_mti_vortex_pairs.png')
    plt.close(fig)

    # 2. examples: FC vs MTI paths during the vortex, milling, alignment and MET share over time
    ex = examples()
    seeds = [ex['only_mti'], ex['only_fc']]
    fig = plt.figure(figsize=(13.5, 3.9 * len(seeds)), constrained_layout=True)
    grid = fig.add_gridspec(len(seeds), 3, width_ratios=[1, 1, 1.4])
    for row, seed in enumerate(seeds):
        i = SEEDS.index(seed)
        c = next(x for x in cls if x['seed'] == seed)
        hot = 'mti' if seed == ex['only_mti'] else 'fc'
        start = peak(z[f'{hot}__mill'][i])[1]
        t0, t1 = max(0, start - 10), min(WINDOW_S, start + 30)
        for col, (arm, label, colour) in enumerate((('fc', 'FC', INK), ('mti', 'MTI k=18, R=190', BLUE))):
            policy, params = ARMS[arm]
            st = W.run(policy, params, seed)['agent_states']
            a = fig.add_subplot(grid[row, col])
            seg = st[t0 * 10:t1 * 10:5, :, :2]
            for j in range(20):
                a.plot(seg[:, j, 0], seg[:, j, 1], color=colour, lw=.7, alpha=.8)
            a.scatter(seg[-1, :, 0], seg[-1, :, 1], s=8, color=colour)
            tc = c['fc_tc'] if arm == 'fc' else c['mti_tc']
            a.set_aspect('equal', adjustable='datalim')
            tag = 'MTI만 소용돌이' if hot == 'mti' else 'FC만 소용돌이'
            a.set_title(f'seed {seed} ({tag}) · {label} · {t0}–{t1} s\n수렴 {tc:.1f} s · 처음 {WINDOW_S} s 최대 회전 정도 {peak(z[f"{arm}__mill"][i])[0]:.2f}', loc='left')
            a.set_xlabel('x (m)')
            a.set_ylabel('y (m)')
        a = fig.add_subplot(grid[row, 2])
        tt = np.arange(600) + .5
        keep = tt <= max(c['mti_tc'], c['fc_tc']) + 20
        a.plot(tt[keep], z['fc__mill'][i][keep], color=INK, lw=1.2, label='FC 회전 정도')
        a.plot(tt[keep], z['mti__mill'][i][keep], color=BLUE, lw=1.2, label='MTI 회전 정도')
        a.plot(tt[keep], z['mti__phi'][i][keep], color=BLUE, lw=.8, ls='--', label='MTI 정렬도 φ')
        a.plot(tt[keep], z['fc__phi'][i][keep], color=INK, lw=.8, ls='--', label='FC 정렬도 φ')
        a.fill_between(tt[keep], 0, z['mti__met'][i][keep], color=ORANGE, alpha=.18, lw=0, label='MTI의 MET 모드 비율')
        a.axvline(c['fc_tc'], color=INK, lw=.7, ls=':')
        a.axvline(c['mti_tc'], color=BLUE, lw=.7, ls=':')
        a.axvspan(t0, t1, color=LIGHT, alpha=.4, lw=0)
        a.set_ylim(0, 1.02)
        a.set_xlabel('시간 (s)  ·  점선 = 각 방법의 수렴 시점, 회색 띠 = 왼쪽 궤적 구간')
        a.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.savefig(OUT / 'fig_mti_vortex_examples.png')
    plt.close(fig)

    # 3. how often each rule forms a vortex, and who is delayed when only one does
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    labels = ['처음 150 s 안에\n한 번이라도', '10 s 이상\n이어짐', '20 s 이상', '30 s 이상']
    fc_counts = [summ['fc_vortex'], summ['fc_vortex_10s'], summ['fc_vortex_20s'], summ['fc_vortex_30s']]
    mti_counts = [summ['mti_vortex'], summ['mti_vortex_10s'], summ['mti_vortex_20s'], summ['mti_vortex_30s']]
    x = np.arange(4)
    ax[0].bar(x - .19, fc_counts, width=.36, color=INK, label='FC')
    ax[0].bar(x + .19, mti_counts, width=.36, color=BLUE, label='MTI k=18, R=190')
    for xi, (f, m) in enumerate(zip(fc_counts, mti_counts)):
        ax[0].text(xi - .19, f, str(f), ha='center', va='bottom', fontsize=8)
        ax[0].text(xi + .19, m, str(m), ha='center', va='bottom', fontsize=8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labels, fontsize=8)
    ax[0].set_ylabel('초기조건 수 (500개 중)')
    ax[0].set_title('소용돌이(10 s 평균 회전 정도 ≥ 0.5)가 생긴 초기조건 수', loc='left')
    ax[0].legend(fontsize=8, frameon=False)
    groups = [(f'MTI만 소용돌이\n({summ["only_mti"]}개)', [c for c in cls if c['mti_peak'] >= VORTEX and c['fc_peak'] < CALM]),
              (f'FC만 소용돌이\n({summ["only_fc"]}개)', [c for c in cls if c['fc_peak'] >= VORTEX and c['mti_peak'] < CALM])]
    rng = np.random.default_rng(0)
    for gi, (label, members) in enumerate(groups):
        for arm, dx, colour in (('fc', -.18, INK), ('mti', .18, BLUE)):
            vals = [c[f'{arm}_tc'] for c in members]
            ax[1].scatter(gi + dx + rng.uniform(-.06, .06, len(vals)), vals, s=12, color=colour, alpha=.7, lw=0)
            ax[1].plot([gi + dx - .12, gi + dx + .12], [np.median(vals)] * 2, color=colour, lw=2.2)
            ax[1].text(gi + dx - .14, np.median(vals), f'{np.median(vals):.1f} s', fontsize=8, color=colour, va='center', ha='right')
    ax[1].set_yscale('log')
    ax[1].set_yticks([15, 20, 30, 50, 100])
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlim(-.6, 1.5)
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels([g[0] for g in groups], fontsize=8)
    ax[1].set_ylabel('수렴 시간 (s, log)')
    from matplotlib.lines import Line2D
    ax[1].legend(handles=[Line2D([], [], color=INK, lw=2, label='FC'), Line2D([], [], color=BLUE, lw=2, label='MTI')], fontsize=8, frameon=False, loc='upper center')
    ax[1].set_title('소용돌이가 생긴 쪽이 늦어짐 (같은 초기조건, 막대 = 중앙값)', loc='left')
    fig.savefig(OUT / 'fig_mti_vortex_counts.png')
    plt.close(fig)
    if (OUT / 'switch.json').exists():
        figure_switch(plt, INK, ORANGE, GREY, BLUE)


def figure_switch(plt, INK, ORANGE, GREY, BLUE):
    from matplotlib.colors import ListedColormap
    z = np.load(OUT / 'switch.npz')
    sw = json.loads((OUT / 'switch.json').read_text())
    ss = switch_summary()
    m = z['example_modes']
    tc = ss['example_tc']
    cmap = ListedColormap(['#dfe4e5', ORANGE])
    fig = plt.figure(figsize=(13, 7.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
    a = fig.add_subplot(grid[0, :])
    end = int(min(600, tc + 25) * 10)
    a.imshow(m[:end].T, aspect='auto', cmap=cmap, interpolation='nearest', extent=(0, end / 10, 20.5, .5))
    a.axvline(tc, color=INK, lw=1.2, ls='--')
    a.text(tc + .5, 1, f'수렴 판정 {tc:.1f} s', color=INK, fontsize=8, va='top')
    b0 = ss['example_burst_start_s']
    a.add_patch(plt.Rectangle((b0, .5), 6, 20, fill=False, ec=BLUE, lw=1.4))
    a.set_xlabel('시간 (s)')
    a.set_ylabel('개체')
    a.set_yticks([1, 5, 10, 15, 20])
    a.set_title(f'MTI k=18, R=190 · seed {ss["example"]} (전환 횟수·수렴 시간이 중앙값에 가장 가까운 실행): 개체 20대의 모드 '
                f'(주황 = MET, 회색 = TOP) · 수렴까지 전환 {ss["example_switches"]}회', loc='left')
    a = fig.add_subplot(grid[1, 0])
    lo, hi = int(b0 * 10), int(b0 * 10) + 60
    a.imshow(m[lo:hi].T, aspect='auto', cmap=cmap, interpolation='nearest', extent=(lo / 10, hi / 10, 20.5, .5))
    for x in np.arange(lo, hi + 1) / 10:
        a.axvline(x, color='white', lw=.3)
    a.set_xlabel('시간 (s, 0.1 s = 제어 1스텝)')
    a.set_ylabel('개체')
    a.set_yticks([1, 5, 10, 15, 20])
    a.set_title(f'확대 (파란 상자): {b0:.1f}–{b0 + 6:.1f} s 동안 전환 {ss["example_burst_switches"]}회\n(개체당 {ss["example_burst_switches"] / 20:.1f}회)', loc='left')
    a = fig.add_subplot(grid[1, 1])
    rows = sw['rows']
    aligned = []
    for i, r in enumerate(rows):
        k = int(round(r['onset'] / 10))
        x = np.full(150, np.nan)
        seg = z['per_second'][i][max(0, k - 90):k + 60]
        x[90 - (k - max(0, k - 90)):90 - (k - max(0, k - 90)) + len(seg)] = seg
        aligned.append(x)
    aligned = np.array(aligned)
    tt = np.arange(-90, 60) + .5
    a.fill_between(tt, np.nanquantile(aligned, .25, axis=0), np.nanquantile(aligned, .75, axis=0), color=ORANGE, alpha=.25, lw=0)
    a.plot(tt, np.nanmedian(aligned, axis=0), color=ORANGE, lw=1.5)
    a.axvline(0, color=INK, lw=1, ls='--')
    a.set_xlim(-90, 60)
    a.set_xlabel('수렴 판정 시점 기준 시간 (s)')
    a.set_ylabel('개체당 초당 전환 횟수')
    a.set_title(f'전환은 수렴 전에만 일어남 ({len(rows)}개 초기조건, 중앙값과 사분위 범위)', loc='left')
    a = fig.add_subplot(grid[1, 2])
    counts = mti_switch_counts()
    tcs = {r['seed']: r['onset'] / 10 for r in json.loads((OUT / 'series.json').read_text())['rows'] if r['arm'] == 'mti'}
    rate = [counts[s] / 20 / tcs[s] for s in SEEDS]
    a.hist(rate, bins=30, color=ORANGE, alpha=.8)
    a.axvline(ss['rate_median'], color=INK, lw=1.2)
    a.text(ss['rate_median'] + .05, a.get_ylim()[1] * .97, f'중앙값 {ss["rate_median"]:.2f}회/s', color=INK, fontsize=8, va='top',
           bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1))
    a.set_xlabel('수렴 전 개체당 초당 전환 횟수')
    a.set_ylabel('실행 수 (500회 중)')
    a.set_title('최종 500회 전체: 개체마다 약 1초에 한 번씩 모드가 바뀜' if 0.7 <= ss['rate_median'] <= 1.4 else '최종 500회 전체: 수렴 전 전환 빈도', loc='left')
    fig.savefig(OUT / 'fig_mti_switch.png')
    plt.close(fig)


def stage_manifest():
    files = [p.name for p in sorted(OUT.glob('*')) if p.suffix in ('.json', '.npz', '.png') and p.name != 'MANIFEST.json']
    (OUT / 'MANIFEST.json').write_text(json.dumps(dict(
        created_unix=time.time(), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), summary=summary(), examples=examples(),
        example_details={k: next(c for c in classify() if c['seed'] == v) for k, v in examples().items()},
        files={f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['series', 'switch', 'figures', 'manifest', 'summary'], required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.stage == 'summary':
        print(json.dumps(summary(), indent=1))
        return
    {'series': lambda: stage_series(args.workers), 'switch': lambda: stage_switch(args.workers), 'figures': stage_figures,
     'manifest': stage_manifest}[args.stage]()


if __name__ == '__main__':
    main()
