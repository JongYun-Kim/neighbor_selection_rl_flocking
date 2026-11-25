"""Snapshots for two weaknesses that are hard to see in statistics.

  k-Farthest k=12: the swarm is connected early but stays misaligned for minutes (seed 1672, a median success).
  Voronoi: a converged flock keeps wide gaps (seed 1769, a median success), and a failure is a straggler that
  flies coupled to the flock just outside r0 (seed 1808), because the ACS bonding force vanishes at r0 = 60 m,
  the same distance the convergence judge uses for connectivity.

Stages: simulate -> snapshots.json/.npz (must reproduce the stored outcomes); stats -> case_stats.json; figures; manifest.
Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_case_snapshots --stage simulate
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from eval import heuristic_weakness_evidence as W

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
OUT = S / 'case_snapshots_20261120'
R0 = 60.0
RUNS = {'farthest12_1672': ('farthest', {'k': 12}, 1672, 'farthest_12'), 'fc_1672': ('fc', {}, 1672, 'fc'),
        'voronoi_1769': ('voronoi', {}, 1769, 'voronoi'), 'fc_1769': ('fc', {}, 1769, 'fc'),
        'voronoi_1808': ('voronoi', {}, 1808, 'voronoi')}


def _hold(mask, w):
    """First index at which mask has held for w consecutive states (end of the window), or -1."""
    run = 0
    for i, m in enumerate(mask):
        run = run + 1 if m else 0
        if run >= w:
            return i
    return -1


def stage_simulate():
    from eval.protocol import C2_EVAL_ID, judge_episode
    OUT.mkdir(parents=True, exist_ok=True)
    info, arrays = {}, {}
    for key, (policy, params, seed, arm) in RUNS.items():
        W._cool()
        rec = W.run(policy, params, seed)
        j = judge_episode(C2_EVAL_ID, rec['phi'], rec['s_ent'], rec['n_comp_r0'], rec['reward'])
        stored = W.outcome(arm, 'tc_seconds')[seed - 1500]
        assert bool(j['success']) == bool(np.isfinite(stored)) and (not j['success'] or abs(j['t_fire'] / 10 - stored) < 1e-9), key
        st, act = np.asarray(rec['agent_states']), np.asarray(rec['binary_actions'])
        phi, nc = np.asarray(rec['phi']), np.asarray(rec['n_comp_r0'])
        item = dict(policy=policy, seed=seed, success=int(j['success']), tc=j['t_fire'] / 10 if j['success'] else None,
                    t_conn=_hold(nc == 1, 100) / 10, t_align=_hold(phi > 0.98, 50) / 10)
        d = np.linalg.norm(st[-1, :, None, :2] - st[-1, None, :, :2], axis=-1)
        np.fill_diagonal(d, np.inf)
        item['min_pair_end_m'] = float(d.min())
        item['nn_median_end_m'] = float(np.median(d.min(1)))
        item['min_pair_after_onset_m'] = float(np.nanmin(np.asarray(rec['min_pair'])[j['t_fire']:])) if j['success'] else None
        if key == 'voronoi_1808':
            n, lab = W.comps(st[-1, :, :2])
            small = int(np.flatnonzero(lab != np.argmax(np.bincount(lab)))[0])
            others = [i for i in range(20) if i != small]
            a = act[-1].copy()
            np.fill_diagonal(a, False)
            item.update(straggler=small, gap_end_m=float(d[small, others].min()), picks=int(a[small, others].sum()), picked_by=int(a[others, small].sum()),
                        gap_series_min_after_300s=float(min(np.linalg.norm(st[t, others, :2] - st[t, small, :2], axis=1).min() for t in range(3000, 6001, 10))))
        info[key] = item
        arrays[f'{key}__states'] = st.astype(np.float32)
        arrays[f'{key}__actions'] = np.packbits(act, axis=-1)
        arrays[f'{key}__phi'] = phi.astype(np.float32)
        arrays[f'{key}__ncomp'] = nc.astype(np.int8)
        arrays[f'{key}__sent'] = np.asarray(rec['s_ent']).astype(np.float32)
        arrays[f'{key}__milling'] = W.milling(st).astype(np.float32)
        # alignment weight psi = (1 + r^2)^(-1/3) of the selected neighbours, averaged per agent and step (every 10th step)
        pos = st[:6000:10, :, :2]
        r = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
        sel = np.unpackbits(np.packbits(act[::10], axis=-1), axis=-1, count=20).astype(bool) & ~np.eye(20, dtype=bool)
        psi = (1 + r ** 2) ** (-1 / 3)
        arrays[f'{key}__psi_sel'] = (np.where(sel, psi, 0).sum(-1) / np.maximum(sel.sum(-1), 1)).mean(-1).astype(np.float32)
        arrays[f'{key}__dist_sel'] = (np.where(sel, r, 0).sum(-1) / np.maximum(sel.sum(-1), 1)).mean(-1).astype(np.float32)
        print(key, item, flush=True)
    np.savez_compressed(OUT / 'snapshots.npz', **arrays)
    (OUT / 'snapshots.json').write_text(json.dumps(info, indent=1))


def stage_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 9.5, 'figure.dpi': 130,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
    GREY, LIGHT, RED, BLUE, INK, ORANGE, TEAL = '#9aa5a8', '#c9d0d2', '#c0392b', '#2f6fa3', '#34495e', '#d9822b', '#0a7d6c'
    info = json.loads((OUT / 'snapshots.json').read_text())
    A = np.load(OUT / 'snapshots.npz')

    def acts(key, t):
        return np.unpackbits(A[f'{key}__actions'][min(t, 5999)], axis=-1, count=20).astype(bool)

    def flock(ax, key, t, colour, title, half=110):
        st = A[f'{key}__states']
        p = st[t, :, :2] - st[t, :, :2].mean(0)
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        for i in range(20):
            for j in range(i + 1, 20):
                if d[i, j] <= R0:
                    ax.plot(*p[[i, j]].T, color=LIGHT, lw=.5, zorder=1)
        th = st[t, :, 4]
        ax.quiver(p[:, 0], p[:, 1], np.cos(th), np.sin(th), color=colour, scale=22, width=.007, headwidth=4, headlength=4, zorder=3)
        phi = float(A[f'{key}__phi'][t])
        ax.set_title(f'{title}\n정렬도 φ = {phi:.2f} · r0 연결 무리 {W.comps(st[t, :, :2])[0]}개', loc='left')
        ax.set_aspect('equal')
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(LIGHT)

    # 1. k-Farthest alone: the distance (connectivity) condition holds early, the alignment condition does not
    k = info['farthest12_1672']
    key = 'farthest12_1672'
    fig = plt.figure(figsize=(13, 8.6), constrained_layout=True)
    grid = fig.add_gridspec(3, 3, height_ratios=[1.3, .55, .8])
    mid = int(round((k['t_conn'] + k['tc']) / 2))
    shots = [(int(k['t_conn'] * 10), f'{k["t_conn"]:.1f} s · 모두 60 m 안으로 연결'), (mid * 10, f'{mid} s · 연결은 유지, 정렬 안 됨'),
             (int(k['tc'] * 10), f'{k["tc"]:.1f} s · 수렴 판정 (정렬 완료)')]
    for col, (t, title) in enumerate(shots):
        flock(fig.add_subplot(grid[0, col]), key, t, RED, f'k-Farthest k=12 · {title}')
    phi, nc, sent = A[f'{key}__phi'], A[f'{key}__ncomp'], A[f'{key}__sent'].astype(float)
    win = np.lib.stride_tricks.sliding_window_view(sent, 100)
    stab = np.zeros(len(sent), bool)
    stab[99:] = (win.max(-1) - win.min(-1)) / np.maximum(win.mean(-1), 1e-9) < 0.05
    conds = [('정렬\nφ > 0.98', phi > 0.98, BLUE), ('공간 안정\ns_ent 변화 < 5%', stab, TEAL), ('거리(연결)\n모두 r0 = 60 m 안', nc == 1, ORANGE)]
    end = int((k['tc'] + 40) * 10)
    tt = np.arange(len(phi)) / 10
    a = fig.add_subplot(grid[1, :])
    for row, (label, mask, colour) in enumerate(conds):
        m = mask[:end]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))
        for s0, s1 in zip(edges[::2], edges[1::2]):
            a.broken_barh([(s0 / 10, (s1 - s0) / 10)], (row - .35, .7), color=colour, alpha=.85)
    a.set_yticks(range(len(conds)))
    a.set_yticklabels([c[0] for c in conds], fontsize=8)
    a.set_ylim(-.6, len(conds) - .4)
    a.set_xlim(0, end / 10)
    a.axvline(k['t_conn'], color=ORANGE, lw=1, ls='--')
    a.axvline(k['tc'], color=INK, lw=1.2)
    a.axvspan(k['t_conn'], k['tc'], color=RED, alpha=.06, lw=0)
    conn_share = float((nc[int(k['t_conn'] * 10):int(k['tc'] * 10)] == 1).mean())
    a.set_title(f'수렴 조건별 충족 구간 (막대 = 그 순간 조건 충족): {k["t_conn"]:.0f}–{k["tc"]:.0f} s 동안 거리(연결) 조건은 {conn_share * 100:.0f}% 충족, 정렬 조건은 {k["tc"]:.0f} s 무렵에야 충족', loc='left')
    a.tick_params(labelbottom=False)
    a2 = fig.add_subplot(grid[2, :], sharex=a)
    a2.plot(tt[:end], phi[:end], color=BLUE, lw=1.4, label='정렬도 φ')
    a2.plot(tt[:end], A[f'{key}__milling'][:end], color=RED, lw=1.1, label='회전 정도 (소용돌이)')
    a2.axhline(0.98, color=BLUE, lw=.7, ls=':')
    a2.axvline(k['t_conn'], color=ORANGE, lw=1, ls='--')
    a2.axvline(k['tc'], color=INK, lw=1.2)
    a2.axvspan(k['t_conn'], k['tc'], color=RED, alpha=.06, lw=0)
    a2.text((k['t_conn'] + k['tc']) / 2, .88, f'모두 연결된 채 정렬되지 않은 {k["tc"] - k["t_conn"]:.0f} s', color=RED, ha='center', fontsize=9.5)
    a2.set_ylim(0, 1.05)
    a2.set_xlabel('시간 (s)  ·  주황 점선 = 모두 연결된 시점(100상태 유지), 검정 실선 = 수렴 판정 시점')
    a2.legend(fontsize=8, frameon=False, loc='center right')
    fig.legend(handles=[Line2D([], [], color=RED, marker='>', ls='', label='개체와 진행 방향'), Line2D([], [], color=LIGHT, lw=1, label='r0 = 60 m 안의 개체 쌍')],
               loc='upper center', ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(.5, 1.03))
    fig.savefig(OUT / 'fig_farthest_align.png')
    plt.close(fig)

    # 2. Voronoi: wide spacing in a converged flock, and the boundary failure
    fig = plt.figure(figsize=(14, 4.8), constrained_layout=True)
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.25, 1.05])
    for col, (key, colour, label) in enumerate((('fc_1769', INK, 'FC'), ('voronoi_1769', BLUE, 'Voronoi'))):
        ax = fig.add_subplot(grid[0, col])
        st = A[f'{key}__states']
        flock(ax, key, 6000, colour, f'{label} · seed 1769 · 600 s (같은 축척)', half=190)
        p = st[-1, :, :2] - st[-1, :, :2].mean(0)
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        ax.plot(*p[[i, j]].T, color=ORANGE, lw=2, zorder=4)
        ax.annotate(f'가장 가까운 두 대 {d[i, j]:.1f} m', p[[i, j]].mean(0), xytext=(8, -14), textcoords='offset points', color=ORANGE, fontsize=8.5, zorder=5)
        e = info[key]
        ax.text(.02, .02, f'수렴 뒤 최소 간격 {e["min_pair_after_onset_m"]:.1f} m', transform=ax.transAxes, fontsize=8, color=INK)
    ax = fig.add_subplot(grid[0, 2])
    v = info['voronoi_1808']
    st = A['voronoi_1808__states']
    p = st[-1, :, :2] - st[-1, :, :2].mean(0)
    s = v['straggler']
    others = [i for i in range(20) if i != s]
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    for i in range(20):
        for j in range(i + 1, 20):
            if d[i, j] <= R0:
                ax.plot(*p[[i, j]].T, color=LIGHT, lw=.5, zorder=1)
    th = st[-1, :, 4]
    ax.quiver(p[others, 0], p[others, 1], np.cos(th[others]), np.sin(th[others]), color=BLUE, scale=22, width=.007, headwidth=4, headlength=4, zorder=3)
    ax.quiver([p[s, 0]], [p[s, 1]], [np.cos(th[s])], [np.sin(th[s])], color=RED, scale=22, width=.009, headwidth=4, headlength=4, zorder=4)
    ax.add_patch(plt.Circle(p[s], R0, fill=False, ls='--', lw=1, color=RED, zorder=2))
    a_ = acts('voronoi_1808', 6000)
    for i in others:
        if a_[s, i]:
            ax.annotate('', p[i], p[s], arrowprops=dict(arrowstyle='-|>', color=RED, lw=.8, shrinkA=4, shrinkB=4, mutation_scale=7), zorder=3)
        if a_[i, s]:
            ax.annotate('', p[s], p[i], arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=.8, shrinkA=4, shrinkB=4, mutation_scale=7, alpha=.7), zorder=3)
    near = min(others, key=lambda j: d[s, j])
    ax.plot(*p[[s, near]].T, color=ORANGE, lw=2, zorder=4)
    ax.annotate(f'{d[s, near]:.1f} m', p[[s, near]].mean(0), xytext=(-10, -16), textcoords='offset points', color=ORANGE, fontsize=9, zorder=5)
    ax.legend(handles=[Line2D([], [], color=RED, marker='>', ls='', label='낙오 개체'), Line2D([], [], color=RED, ls='--', lw=1, label='낙오 개체 둘레 r0 = 60 m'),
                       Line2D([], [], color='#5b4f6e', lw=1, label='서로 고른 쌍 (낙오 개체 ↔ 무리 4명)'), Line2D([], [], color=ORANGE, lw=2, label='가장 가까운 무리 개체까지')],
              fontsize=7.5, loc='lower left', frameon=False)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f'Voronoi 실패 · seed 1808 · 600 s\n낙오 개체가 {v["picks"]}명을 고르고 {v["picked_by"]}명에게 선택됨 · 거리 {v["gap_end_m"]:.1f} m', loc='left')
    ax = fig.add_subplot(grid[0, 3])
    r = np.linspace(5, 120, 400)
    ax.plot(r, 3.0 / (2 * r) * (r - R0), color=INK, lw=1.5)
    ax.axhline(0, color=GREY, lw=.7)
    ax.axvline(R0, color=RED, lw=1, ls='--')
    ax.axvspan(0, R0, color=TEAL, alpha=.08, lw=0)
    ax.text(30, .55, '연결 판정:\n60 m 이하만 연결', color=TEAL, ha='center', fontsize=8.5)
    ax.text(90, -.5, '60 m에서\n끌림 = 0', color=RED, ha='center', fontsize=8.5)
    ax.text(100, .45, '끌림', fontsize=8.5, color=INK)
    ax.text(12, -1.0, '밀림', fontsize=8.5, color=INK)
    ax.set_xlim(0, 120)
    ax.set_ylim(-1.2, .9)
    ax.set_xlabel('두 개체 사이 거리 r (m)')
    ax.set_ylabel('결합항의 거리 성분 3(r - 60)/(2r)')
    ax.set_title('같은 속도로 나란히 날 때\nACS 결합항이 당기는 정도', loc='left')
    fig.savefig(OUT / 'fig_voronoi_boundary.png')
    plt.close(fig)


def stage_stats():
    """Population numbers quoted next to the snapshots (stored 500-run series and episode tables)."""
    import csv
    F = np.load(W.DATA / 'features.npz')
    out = {}
    for arm in ('farthest_12', 'farthest_18', 'fc', 'voronoi'):
        ok = np.isfinite(W.outcome(arm, 'tc_seconds'))
        conn, align = F[f'{arm}__t_conn'][ok] / 10, F[f'{arm}__t_align'][ok] / 10
        out[arm] = dict(n_success=int(ok.sum()), t_conn_median=float(np.median(conn)), t_align_median=float(np.median(align)),
                        align_minus_conn_median=float(np.median(align - conn)), align_after_conn_share=float(np.mean(align > conn)))
    S_ = W.FINAL
    alias = {}
    rows = {}
    for r in csv.DictReader(open(S_)):
        if r.get('split', 'final') == 'final' and r['arm_id'].startswith(('highest_degree_', 'nearest_')):
            rows.setdefault(r['arm_id'], {})[r['seed']] = (r['success'], r['tc_seconds'], r['E1'], r['E2'])
    for a in rows:
        if a.startswith('highest_degree_'):
            b = 'nearest_' + a.split('_')[-1]
            if b in rows:
                alias[a] = rows[a] == rows[b]
    val = {}
    for r in csv.DictReader(open(S / 'validation/episodes.csv')):
        if r['arm_id'].startswith(('highest_degree_', 'nearest_')):
            val.setdefault(r['arm_id'], {})[r['seed']] = (r['success'], r['tc_seconds'], r['E1'], r['E2'])
    out['highest_degree_alias'] = dict(validation_identical=sum(val[f'highest_degree_{b}'] == val[f'nearest_{b}'] for b in range(1, 19)),
                                       validation_betas=18, final_identical={k: bool(v) for k, v in alias.items()})
    z = np.load(OUT / 'snapshots.npz')
    k = json.loads((OUT / 'snapshots.json').read_text())['farthest12_1672']
    lo, hi = int(k['t_conn'] * 10), int(k['tc'] * 10)
    out['farthest12_1672_window'] = dict(conn_share=float((z['farthest12_1672__ncomp'][lo:hi] == 1).mean()),
                                         align_share=float((z['farthest12_1672__phi'][lo:hi] > 0.98).mean()),
                                         phi_median=float(np.median(z['farthest12_1672__phi'][lo:hi])),
                                         milling_mean=float(z['farthest12_1672__milling'][lo:hi].mean()),
                                         fc_milling_mean_same_window=float(z['fc_1672__milling'][lo:hi].mean()))
    (OUT / 'case_stats.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def stage_manifest():
    files = ['snapshots.json', 'snapshots.npz', 'case_stats.json', 'fig_farthest_align.png', 'fig_voronoi_boundary.png']
    (OUT / 'MANIFEST.json').write_text(json.dumps(dict(
        created_unix=time.time(), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files={f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['simulate', 'stats', 'figures', 'manifest'], required=True)
    args = parser.parse_args()
    {'simulate': stage_simulate, 'stats': stage_stats, 'figures': stage_figures, 'manifest': stage_manifest}[args.stage]()


if __name__ == '__main__':
    main()
