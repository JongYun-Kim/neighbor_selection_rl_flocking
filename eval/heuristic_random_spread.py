"""Why Random p=0.97 matches FC only in the median: per-initial-condition spread, two trajectory examples
and repeated random draws on the same initial conditions.

Stages
  examples : re-run FC and Random p=0.97 on the slow and fast example seeds (positions kept; must reproduce the
             stored convergence times) -> examples.json, examples.npz
  repeats  : re-run Random p=0.97 with 20 other policy RNG seeds on the slow, fast and a typical seed -> repeats.json
  figures  : fig_random_spread_bars.png, fig_random_spread_paths.png, fig_random_spread_repeats.png
  manifest : sha256 of the outputs and this file, plus the summary numbers -> MANIFEST.json

One process only; it pauses while the CPU is hot (this machine shut down under a heavy parallel run).
Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_random_spread --stage examples
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
OUT = S / 'random_spread_20261119'
SEEDS = range(1500, 2000)
R0 = 60.0
SLOW, FAST = 1915, 1547          # largest slowdown and (near-)largest speedup of p=0.97 against FC
REPEATS = 20
P = {'selection_probability': 0.97}


def outcomes(arm):
    rows = {int(r['seed']): r for r in csv.DictReader((S / 'final/episodes.csv').open())
            if r['arm_id'] == arm and r.get('split', 'final') == 'final'}
    assert sorted(rows) == list(SEEDS), arm
    return {s: (float(rows[s]['tc_seconds']) if int(float(rows[s]['success'])) else None) for s in SEEDS}


def episode(policy, params, seed, policy_seed):
    from eval.common import rollout
    from eval.heuristic_knn_full_final import wait_until_cool
    from eval.heuristic_policies import create_policy
    from eval.heuristics import episode_row, manuscript_config
    wait_until_cool()
    cfg = manuscript_config(dict(n_agents=20, initial_position_bound=250.0, max_steps=6000))
    meta = dict(policy=policy, policy_rng_seed=policy_seed, run_fingerprint='random_spread_20261119',
                run_kind='full_horizon', proximity_rule='distance <= r0')

    def factory(env):
        p, effective = create_policy(policy, env, params, policy_seed)
        meta['effective_policy'] = effective
        return p
    rec, _, _, actual = rollout(None, cfg, seed, pos_stride=10, extra_meta=meta, policy_factory=factory, proximity_inclusive=True)
    actual['initial_state_sha256'] = hashlib.sha256(rec['agent_states'][0].tobytes()).hexdigest()
    return rec, episode_row(policy, rec, actual)


def study_seed(seed):
    return int(np.random.SeedSequence([42, seed]).generate_state(1)[0])


def groups(p):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    n, lab = connected_components(csr_matrix(d <= R0), directed=False)
    big = np.argmax(np.bincount(lab))
    gap = float(d[np.ix_(lab == big, lab != big)].min()) if n > 1 else 0.0
    return n, lab, int((lab == big).sum()), gap


def resplit(big, tc):
    """Frames (0.5 s) after the swarm first became one r0-connected group and before the convergence time
    in which it was split again; the initial gathering is not counted."""
    joined = np.flatnonzero(big == 20)
    if not len(joined):
        return np.array([], dtype=int)
    first, stop = int(joined[0]), int(round(tc / 0.5))
    return first + np.flatnonzero(big[first:stop + 1] < 20)


def stage_examples():
    OUT.mkdir(parents=True, exist_ok=True)
    fc, p97 = outcomes('fc'), outcomes('random_0p97')
    examples, arrays = {}, {}
    for seed in (SLOW, FAST):
        for arm, policy, params in (('fc', 'fc', {}), ('random_0p97', 'random', P)):
            rec, row = episode(policy, params, seed, study_seed(seed))
            stored = fc[seed] if arm == 'fc' else p97[seed]
            assert row['success'] and abs(row['tc_seconds'] - stored) < 1e-9, (arm, seed, row['tc_seconds'], stored)
            st = np.asarray(rec['agent_states'])
            info = [groups(st[t, :, :2]) for t in range(0, 6001, 5)]
            big = np.array([g[2] for g in info])
            gap = np.array([g[3] for g in info])
            lab = np.array([g[1] for g in info], dtype=np.int16)
            again = resplit(big, row['tc_seconds'])
            key = f'{arm}_s{seed}'
            item = dict(arm=arm, seed=seed, tc=row['tc_seconds'], E1=row['E1'], E2=row['E2'],
                        first_joined_s=float(np.flatnonzero(big == 20)[0] * 0.5), resplit_frames=int(len(again)))
            if len(again):
                worst = int(again[np.argmax(gap[again])])
                item.update(resplit_first_s=float(again[0] * 0.5), resplit_last_s=float(again[-1] * 0.5),
                            resplit_gap_max_m=float(gap[worst]), resplit_gap_max_at_s=worst * 0.5,
                            minority=[int(i) for i in np.flatnonzero(lab[worst] != np.argmax(np.bincount(lab[worst])))])
            examples[key] = item
            arrays[f'{key}__xy'] = st[::5, :, :2].astype(np.float32)          # 0.5 s resolution
            arrays[f'{key}__big'] = big
            arrays[f'{key}__gap'] = gap
            arrays[f'{key}__phi'] = np.asarray(rec['phi'], dtype=np.float32)
            print('example', key, item, flush=True)
    np.savez_compressed(OUT / 'examples.npz', **arrays)
    (OUT / 'examples.json').write_text(json.dumps(examples, indent=1))


def typical_seed(fc, p97):
    """A seed where p=0.97 and FC differ by at most 0.5 s and FC is closest to its median time."""
    med = np.median(list(fc.values()))
    return min(SEEDS, key=lambda s: (abs(p97[s] - fc[s]) > 0.5, abs(fc[s] - med), s))


def repeat_job(job):
    seed, j = job
    ps = int(np.random.SeedSequence([42, seed, j]).generate_state(1)[0])
    _, row = episode('random', P, seed, ps)
    return seed, j, (row['tc_seconds'] if row['success'] else None)


def stage_repeats(workers):
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    fc, p97 = outcomes('fc'), outcomes('random_0p97')
    seeds = (SLOW, FAST, typical_seed(fc, p97))
    with Pool(workers) as pool:
        done = pool.map(repeat_job, [(s, j) for s in seeds for j in range(1, REPEATS + 1)])
    repeats = {}
    for seed in seeds:
        times = [t for s, j, t in sorted(done) if s == seed]
        repeats[str(seed)] = dict(fc_tc=fc[seed], stored_tc=p97[seed], repeat_tc=times)
        print('repeats', seed, repeats[str(seed)], flush=True)
    (OUT / 'repeats.json').write_text(json.dumps(repeats, indent=1))


def summary():
    fc, p97, dist = outcomes('fc'), outcomes('random_0p97'), outcomes('distance_191p0')
    out = dict(slow_seed=SLOW, fast_seed=FAST, typical_seed=typical_seed(fc, p97), n=500,
               spearman_fc_p97=float(_spearman(np.array(list(fc.values())), np.array(list(p97.values())))))
    for name, other in (('random_0p97', p97), ('distance_191', dist)):
        d = np.array([other[s] - fc[s] for s in SEEDS])
        out[name] = dict(slower10=int((d >= 10).sum()), faster10=int((d <= -10).sum()), within10=int((np.abs(d) < 10).sum()),
                         median_diff=float(np.median(d)), max_tc=float(max(other.values())))
    out['fc_max_tc'] = float(max(fc.values()))
    return out


def _spearman(a, b):
    from scipy import stats
    return stats.spearmanr(a, b).statistic


def stage_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10, 'figure.dpi': 130,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
    GREY, LIGHT, RED, BLUE, INK, ORANGE = '#9aa5a8', '#d5dadb', '#c0392b', '#2f6fa3', '#34495e', '#d9822b'
    A = np.load(OUT / 'examples.npz')
    ex, rep, summ = json.loads((OUT / 'examples.json').read_text()), json.loads((OUT / 'repeats.json').read_text()), summary()
    fc, p97, dist = outcomes('fc'), outcomes('random_0p97'), outcomes('distance_191p0')

    # 1. sorted per-initial-condition differences
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.8), sharey=True, constrained_layout=True)
    panels = ((axes[0], p97, 'Random p=0.97: 같은 초기조건에서 FC와의 수렴 시간 차이', summ['random_0p97']),
              (axes[1], dist, 'Metric Distance R=191 (무작위성 없는 규칙, 비교용): FC와의 수렴 시간 차이', summ['distance_191']))
    for ax, other, label, counts in panels:
        seeds = sorted(SEEDS, key=lambda s: other[s] - fc[s])
        d = np.array([other[s] - fc[s] for s in seeds])
        colors = np.where(d >= 10, RED, np.where(d <= -10, BLUE, LIGHT))
        ax.bar(np.arange(500), d, width=1.0, color=colors, linewidth=0)
        ax.axhline(0, color=INK, lw=.7)
        for y in (10, -10):
            ax.axhline(y, color=GREY, lw=.6, ls='--')
        ax.set_xlim(-3, 503)
        ax.set_xticks([])
        ax.set_ylabel('수렴 시간 차이 (s)\n양수 = FC보다 느림')
        ax.set_title(label, loc='left')
        ax.text(420, 45, f'10 s 이상 느림 {counts["slower10"]}개', color=RED, ha='right', va='center', fontsize=9)
        ax.text(70, -45, f'10 s 이상 빠름 {counts["faster10"]}개', color=BLUE, ha='left', va='center', fontsize=9)
        ax.text(250, 22, f'±10 s 안 {counts["within10"]}개 · 차이의 중앙값 {counts["median_diff"]:+.1f} s', color=INK, ha='center', fontsize=9)
        if other is p97:
            for seed, tag, xy_text, ha in ((SLOW, '느린 예', (455, 82), 'right'), (FAST, '빠른 예', (45, -80), 'left')):
                i = seeds.index(seed)
                ax.annotate(f'seed {seed} ({tag}): FC {fc[seed]:.1f} s → {p97[seed]:.1f} s', (i, d[i]), xytext=xy_text,
                            fontsize=8, color=INK, ha=ha, va='center', arrowprops=dict(arrowstyle='-', color=INK, lw=.7))
        ax.set_xlabel('최종 500개 초기조건 (차이 순으로 정렬, 막대 하나 = 초기조건 하나)')
    fig.savefig(OUT / 'fig_random_spread_bars.png')
    plt.close(fig)

    # 2. trajectories: slow and fast example, FC vs p=0.97, plus group size and alignment over time
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(10.5, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(4, 3, width_ratios=[1, 1, 1.15])
    for row, (seed, tag) in enumerate(((SLOW, '느린 예'), (FAST, '빠른 예'))):
        runs = [('fc', 'FC', INK), ('random_0p97', 'Random p=0.97', ORANGE)]
        horizon = max(ex[f'{a}_s{seed}']['tc'] for a, _, _ in runs) + 15
        for col, (arm, label, colour) in enumerate(runs):
            key = f'{arm}_s{seed}'
            e = ex[key]
            xy = A[f'{key}__xy'][:int((e['tc'] + 10) / 0.5) + 1]          # each run to its own convergence + 10 s
            ax = fig.add_subplot(grid[2 * row:2 * row + 2, col])
            minority = set(e.get('minority', []))
            for i in range(20):
                ax.plot(xy[:, i, 0], xy[:, i, 1], lw=1.3 if i in minority else .6, color=RED if i in minority else GREY,
                        alpha=1 if i in minority else .8, zorder=3 if i in minority else 2)
            ax.scatter(xy[0, :, 0], xy[0, :, 1], s=10, facecolor='white', edgecolor=INK, lw=.7, zorder=4)
            note = ''
            if minority:
                g = int(e['resplit_gap_max_at_s'] / 0.5)
                inside = np.array([i not in minority for i in range(20)])
                ax.scatter(xy[g, inside, 0], xy[g, inside, 1], s=13, marker='s', color='#7f8c8d', zorder=5)
                ax.scatter(xy[g, ~inside, 0], xy[g, ~inside, 1], s=16, marker='s', color=RED, zorder=6)
                note = (f' · 다시 갈라짐 {e["resplit_first_s"]:.0f}–{e["resplit_last_s"]:.0f} s,'
                        f'\n가장 벌어진 순간 {e["resplit_gap_max_at_s"]:.0f} s에 {e["resplit_gap_max_m"]:.0f} m')
            k = int(e['tc'] / 0.5)
            ax.scatter(xy[k, :, 0], xy[k, :, 1], s=9, color='black', zorder=7)
            ax.set_aspect('equal', adjustable='datalim')
            ax.set_title(f'seed {seed} ({tag}) · {label}\n수렴 {e["tc"]:.1f} s{note}', loc='left', fontsize=9)
            ax.set_xlabel('x (m)')
            ax.set_ylabel('y (m)')
        for sub, (field, ylabel) in enumerate((('big', '연결된 가장 큰 무리 (대)'), ('phi', '정렬도 φ'))):
            ax = fig.add_subplot(grid[2 * row + sub, 2])
            for arm, label, colour in runs:
                key = f'{arm}_s{seed}'
                y = A[f'{key}__{field}']
                t = np.arange(len(y)) * (0.5 if field == 'big' else 0.1)
                keep = t <= horizon
                ax.plot(t[keep], y[keep], color=colour, lw=1.2, label=label, drawstyle='steps-post' if field == 'big' else 'default')
                ax.axvline(ex[key]['tc'], color=colour, lw=.8, ls='--')
            if field == 'big':
                ax.set_ylim(9.5, 20.5)
                ax.legend(fontsize=7, frameon=False, loc='lower center')
                ax.set_title('점선 = 각 방법의 수렴 판정 시점', loc='left', fontsize=8)
            else:
                ax.axhline(0.98, color=GREY, lw=.6, ls=':')
                ax.set_xlabel('시간 (s)')
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, horizon)
    handles = [Line2D([], [], color=GREY, lw=1, label='개체 궤적 (수렴 + 10 s까지)'),
               Line2D([], [], color=RED, lw=1.3, label='다시 떨어져 나간 개체'),
               Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=INK, label='시작 위치'),
               Line2D([], [], marker='s', ls='', color='#7f8c8d', label='가장 벌어진 순간의 위치 (빨강 = 떨어진 개체)'),
               Line2D([], [], marker='o', ls='', color='black', markersize=4, label='수렴 판정 시점의 위치')]
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(.5, -.03))
    fig.savefig(OUT / 'fig_random_spread_paths.png')
    plt.close(fig)

    # 3. same initial condition, other random draws
    order = [str(SLOW), str(summ['typical_seed']), str(FAST)]
    tags = {str(SLOW): '느린 예', str(FAST): '빠른 예', str(summ['typical_seed']): 'FC와 거의 같았던 예'}
    fig, ax = plt.subplots(figsize=(9.2, 3.1), constrained_layout=True)
    rng = np.random.default_rng(0)
    ticks = []
    for y, seed in enumerate(order):
        r = rep[seed]
        vals = [v for v in r['repeat_tc'] if v is not None]
        fails = sum(v is None for v in r['repeat_tc'])
        ax.scatter(vals, y + rng.uniform(-.12, .12, len(vals)), s=18, color=ORANGE, alpha=.85, lw=0,
                   label=f'p=0.97, 다른 무작위 추첨 {REPEATS}회' if y == 0 else None)
        ax.scatter([r['stored_tc']], [y], s=64, marker='D', facecolor='none', edgecolor=RED, lw=1.3,
                   label='p=0.97, 최종 평가에 쓰인 추첨' if y == 0 else None, zorder=4)
        ax.plot([r['fc_tc']] * 2, [y - .3, y + .3], color=INK, lw=2, label='FC (무작위성 없음)' if y == 0 else None)
        ticks.append(f'seed {seed} ({tags[seed]})\n{REPEATS}회 범위 {min(vals):.0f}–{max(vals):.0f} s, 중앙값 {np.median(vals):.0f} s'
                     + (f', 실패 {fails}회' if fails else ''))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(ticks, fontsize=8)
    ax.set_ylim(len(order) - .4, -.6)
    ax.set_xlabel('수렴 시간 (s)')
    ax.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(.4, -.25), ncol=3)
    fig.savefig(OUT / 'fig_random_spread_repeats.png')
    plt.close(fig)


def stage_manifest():
    files = ['examples.json', 'examples.npz', 'repeats.json', 'fig_random_spread_bars.png', 'fig_random_spread_paths.png',
             'fig_random_spread_repeats.png']
    (OUT / 'MANIFEST.json').write_text(json.dumps(dict(
        created_unix=time.time(), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), summary=summary(),
        files={f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['examples', 'repeats', 'figures', 'summary', 'manifest'], required=True)
    parser.add_argument('--workers', type=int, default=3, help='repeats only; keep small (CPU temperature)')
    args = parser.parse_args()
    if args.stage == 'summary':
        print(json.dumps(summary(), indent=1))
        return
    {'examples': stage_examples, 'repeats': lambda: stage_repeats(args.workers), 'figures': stage_figures,
     'manifest': stage_manifest}[args.stage]()


if __name__ == '__main__':
    main()
