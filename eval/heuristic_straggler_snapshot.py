"""Trajectories and snapshots of k-NN (k=15) trailing stragglers, drawn with the r0 = 60 m radius of the convergence
criterion, next to FC on the same initial condition: a failure (seed 1546) and a success that counted a straggler as
converged (seed 1528).

Stages
  simulate : re-run k-NN k=15 and FC on seed 1528 (must reproduce the stored convergence times) -> snapshot.json/.npz
  figures  : fig_straggler_snapshot.png
  manifest : sha256 of the outputs and this file -> MANIFEST.json

Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_straggler_snapshot --stage simulate
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from eval.heuristic_random_spread import episode, groups, study_seed

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
OUT = S / 'straggler_snapshot_20261119'
SEED, K, R0 = 1528, 15, 60.0
ARM = f'nearest_{K}'


FAIL_SEED = 1546          # a typical k=15 failure: one straggler directly behind (same seed as figure 5.1)


def stored(arm, seed=SEED):
    row = next(r for r in csv.DictReader((S / 'final/episodes.csv').open())
               if r['arm_id'] == arm and r['seed'] == str(seed) and r.get('split', 'final') == 'final')
    ok = int(float(row['success']))
    return (float(row['tc_seconds']) if ok else None), (int(row['t_onset_step']) if ok else None), (int(row['t_detect_step']) if ok else None)


def frame(st, t, others):
    """Positions and headings in the frame of the other agents: their centroid at the origin, mean heading up."""
    p = st[t, :, :2]
    h = np.angle(np.exp(1j * st[t, others, 4]).mean())
    rel = p - p[others].mean(0)
    along = rel @ [np.cos(h), np.sin(h)]
    cross = rel @ [-np.sin(h), np.cos(h)]
    return np.stack([-cross, along], 1), st[t, :, 4] - h + np.pi / 2      # x: right of the heading, y: ahead


def _track(st, act, s, others):
    track = []
    for t in range(0, 6001, 5):
        xy, _ = frame(st, t, others)
        gap = float(np.linalg.norm(xy[others] - xy[s], axis=1).min())
        a = act[min(t, 5999)]
        track.append([t / 10, float(xy[s, 1]), float(-xy[s, 0]), gap, int(a[others, s].sum()), int(groups(st[t, :, :2])[0])])
    return np.array(track)


def stage_simulate():
    OUT.mkdir(parents=True, exist_ok=True)
    out, arrays = {}, {}
    for case, seed in (('tail', SEED), ('fail', FAIL_SEED)):
        for arm, policy, params in ((ARM, 'nearest', {'k': K}), ('fc', 'fc', {})):
            rec, row = episode(policy, params, seed, study_seed(seed))
            tc, onset, detect = stored(arm, seed)
            assert bool(row['success']) == (tc is not None) and (tc is None or (abs(row['tc_seconds'] - tc) < 1e-9 and row['t_detect_step'] == detect)), (case, arm)
            st, act = np.asarray(rec['agent_states']), np.asarray(rec['binary_actions'])
            info = dict(seed=seed, k=K, success=int(row['success']), tc=tc, onset_step=onset, detect_step=detect)
            if arm == ARM:
                ref = onset - 50 if case == 'tail' else 6000      # the straggler: apart just before the verdict / at the end
                n, lab, _, _ = groups(st[ref, :, :2])
                s_ = int(np.flatnonzero(lab != np.argmax(np.bincount(lab)))[0])
                others = [i for i in range(20) if i != s_]
                track = _track(st, act, s_, others)
                stop = int(onset / 5) + 1 if onset else len(track)
                apart = np.flatnonzero(track[:stop, 5] > 1)
                info.update(straggler=s_, split_from_s=float(track[apart[apart > 20][0], 0]) if len(apart[apart > 20]) else None,
                            end_gap_m=float(track[-1, 3]), end_along_m=float(track[-1, 1]), end_ncomp=int(track[-1, 5]),
                            picked_end=int(act[5999][others, s_].sum()))
                if case == 'tail':
                    info.update(gap_min_after_onset_m=float(track[int(onset / 5):, 3].min()), along_at_onset_m=float(frame(st, onset, others)[0][s_, 1]),
                                gap_at_onset_m=float(np.linalg.norm(st[onset, others, :2] - st[onset, s_, :2], axis=1).min()),
                                picked_at_onset=int(act[onset][others, s_].sum()))
                arrays[f'{case}__track'] = track
            arrays[f'{case}__{arm}__states'] = st.astype(np.float32)
            arrays[f'{case}__{arm}__actions'] = np.packbits(act, axis=-1)
            out.setdefault(case, {})[arm] = info
            print(case, arm, {k: v for k, v in info.items() if k != 'k'}, flush=True)
    out.update(out.pop('tail'))           # the success-tail case keeps its top-level keys (read by the report)
    np.savez_compressed(OUT / 'snapshot.npz', **arrays)
    (OUT / 'snapshot.json').write_text(json.dumps(out, indent=1))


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
    GREY, LIGHT, RED, BLUE, INK, ORANGE = '#9aa5a8', '#c9d0d2', '#c0392b', '#2f6fa3', '#34495e', '#d9822b'
    info = json.loads((OUT / 'snapshot.json').read_text())
    A = np.load(OUT / 'snapshot.npz')

    def draw(case, k, fc, outfile):
        s_ = k['straggler']
        others = [i for i in range(20) if i != s_]
        track = A[f'{case}__track']
        key = lambda arm, what: A[f'{case}__{arm}__{what}']

        def acts(arm, t):
            return np.unpackbits(key(arm, 'actions')[min(t, 5999)], axis=-1, count=20).astype(bool)

        def panel(ax, arm, t, title, straggler=None):
            st = key(arm, 'states')
            ref = others if straggler is not None else list(range(20))
            xy, ang = frame(st, t, ref)
            d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
            for i in range(20):
                for j in range(i + 1, 20):
                    if d[i, j] <= R0:
                        ax.plot(*xy[[i, j]].T, color=LIGHT, lw=.5, zorder=1)
            body = [i for i in range(20) if i != straggler]
            ax.quiver(xy[body, 0], xy[body, 1], np.cos(ang[body]), np.sin(ang[body]), color=INK, scale=28, width=.006, headwidth=4, headlength=4, zorder=4)
            note = f'r0 연결 무리 {groups(st[t, :, :2])[0]}개'
            if straggler is not None:
                ax.add_patch(plt.Circle(xy[straggler], R0, fill=False, ls='--', lw=1, color=RED, zorder=2))
                near = min(body, key=lambda j: d[straggler, j])
                ax.plot(*xy[[straggler, near]].T, color=RED, lw=1.4 if d[straggler, near] <= R0 else .8, ls='-' if d[straggler, near] <= R0 else ':', zorder=3)
                mid = xy[[straggler, near]].mean(0)
                ax.text(mid[0] + 4, mid[1], f'{d[straggler, near]:.1f} m', color=RED, fontsize=8, va='center')
                a = acts(arm, t)
                pick = [i for i in body if a[i, straggler]]
                for i in pick:
                    ax.annotate('', xy[straggler], xy[i], arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=.9, shrinkA=3, shrinkB=5, mutation_scale=7, alpha=.9), zorder=3)
                ax.quiver([xy[straggler, 0]], [xy[straggler, 1]], [np.cos(ang[straggler])], [np.sin(ang[straggler])], color=RED, scale=28, width=.008, headwidth=4, headlength=4, zorder=5)
                note += f'\n낙오 개체를 고른\n무리 개체 {len(pick)}/19'
            ax.set_title(title, loc='left')
            ax.text(.98, .02, note, transform=ax.transAxes, ha='right', va='bottom', fontsize=8, color=INK, zorder=8, bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.5))
            ax.set_aspect('equal')
            ax.set_xlim(-90, 90)
            ax.set_ylim(-185, 68)
            ax.axhline(0, color=GREY, lw=.4, ls=':', zorder=0)
            ax.set_xlabel('옆 방향 (m)')

        gap_at = lambda step: float(np.interp(step / 10, track[:, 0], track[:, 3]))
        back_at = lambda step: float(-np.interp(step / 10, track[:, 0], track[:, 1]))
        if case == 'tail':
            onset = k['onset_step']
            mid = int(round((k['split_from_s'] + k['tc']) / 2, -1)) * 10
            times = [mid, onset, 6000]
            labels = [f'{mid / 10:.0f} s', f'수렴 판정 {k["tc"]:.1f} s', '600 s (끝)']
        else:
            sp = int((k['split_from_s'] or 15) * 10)
            times = [sp + 50, 3000, 6000]
            labels = [f'{(sp + 50) / 10:.0f} s (떨어진 직후)', '300 s', '600 s (끝, 실패)']
        fig = plt.figure(figsize=(12.5, 11.2), constrained_layout=True)
        grid = fig.add_gridspec(3, 4, height_ratios=[1.35, 1.6, .9])
        # trajectory in world coordinates
        ax = fig.add_subplot(grid[0, :])
        st = key(ARM, 'states')
        end = int((k['split_from_s'] + 25) * 10)          # how the straggler falls behind: start to 25 s after the split
        for i in range(20):
            hot = i == s_
            ax.plot(st[:end:2, i, 0], st[:end:2, i, 1], color=RED if hot else GREY, lw=1.8 if hot else .7, alpha=1 if hot else .7, zorder=3 if hot else 2)
        ax.scatter(st[0, :, 0], st[0, :, 1], s=14, facecolor='white', edgecolor=INK, lw=.7, zorder=4)
        for t in range(100, end, 100):
            ax.scatter([st[t, s_, 0]], [st[t, s_, 1]], s=16, color=RED, zorder=5)
            ax.annotate(f'{t // 10} s', st[t, s_, :2], xytext=(5, 3), textcoords='offset points', fontsize=7.5, color=RED)
        ax.scatter(st[end - 1, others, 0], st[end - 1, others, 1], s=8, color=INK, zorder=4)
        for i in range(20):
            ax.annotate('', st[end - 1, i, :2] + 6 * np.array([np.cos(st[end - 1, i, 4]), np.sin(st[end - 1, i, 4])]), st[end - 1, i, :2],
                        arrowprops=dict(arrowstyle='-|>', color=RED if i == s_ else INK, lw=.8, mutation_scale=7), zorder=5)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_title(f'k-NN k={K} · seed {k["seed"]} · 0–{end // 10} s 궤적: {k["split_from_s"]:.0f} s에 떨어진 개체(빨강, 점 = 10 s 간격)와 무리', loc='left')
        fc_t = fc['onset_step']
        shots = [('fc', fc_t, f'FC · 수렴 판정 {fc["tc"]:.1f} s\n(같은 초기조건)', None)] + [
            (ARM, t, f'k-NN k={K} · {lab}\n중심 뒤 {back_at(t):.0f} m, 가장 가까운 개체 {gap_at(t):.1f} m', s_) for t, lab in zip(times, labels)]
        for col, (arm, t, title, strag) in enumerate(shots):
            a2 = fig.add_subplot(grid[1, col])
            panel(a2, arm, t, title, strag)
            if col == 0:
                a2.set_ylabel('진행 방향 (m)\n원점 = 나머지 개체의 중심, 위쪽 = 진행 방향')
        a3 = fig.add_subplot(grid[2, :])
        tt = track[:, 0]
        horizon = 600 if case == 'fail' else max(200, int(np.ceil((k['tc'] + 60) / 50)) * 50)
        keep = tt <= horizon
        a3.plot(tt[keep], -track[keep, 1], color=RED, lw=1.3, label='무리 중심 뒤로 떨어진 거리')
        a3.plot(tt[keep], track[keep, 3], color=INK, lw=1.3, label='가장 가까운 개체까지 거리')
        a3.plot(tt[keep], np.abs(track[keep, 2]), color=BLUE, lw=1.1, label='옆 방향 오프셋 (절댓값)')
        a3.axhline(R0, color=ORANGE, ls='--', lw=.9)
        a3.text(horizon - 2, R0 + 4, 'r0 = 60 m (연결 판정 거리)', color=ORANGE, ha='right', fontsize=8)
        for t in times:
            a3.axvline(t / 10, color=GREY, lw=.7, ls=':')
        a3.set_xlim(0, horizon)
        a3.set_ylim(0, max(170, float(-track[keep, 1].max()) + 15))
        a3.set_xlabel('시간 (s)  ·  점선 = 위 스냅샷 시점')
        a3.set_ylabel('거리 (m)')
        a3.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(.6, .8))
        handles = [Line2D([], [], color=INK, marker='>', ls='', label='무리 개체 (화살표 = 진행 방향)'), Line2D([], [], color=RED, marker='>', ls='', label='낙오 개체'),
                   Line2D([], [], color=RED, ls='--', lw=1, label='낙오 개체 둘레 r0 = 60 m'), Line2D([], [], color=ORANGE, lw=1, label='낙오 개체를 고른 무리 개체'),
                   Line2D([], [], color=LIGHT, lw=1, label='r0 안의 개체 쌍')]
        fig.legend(handles=handles, loc='upper center', ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(.5, 1.02))
        fig.savefig(OUT / outfile)
        plt.close(fig)

    draw('tail', info[ARM], info['fc'], 'fig_straggler_snapshot.png')
    draw('fail', info['fail'][ARM], info['fail']['fc'], 'fig_knn_fail_snapshot.png')


def stage_manifest():
    files = ['snapshot.json', 'snapshot.npz', 'fig_straggler_snapshot.png', 'fig_knn_fail_snapshot.png']
    (OUT / 'MANIFEST.json').write_text(json.dumps(dict(
        created_unix=time.time(), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files={f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['simulate', 'figures', 'manifest'], required=True)
    args = parser.parse_args()
    {'simulate': stage_simulate, 'figures': stage_figures, 'manifest': stage_manifest}[args.stage]()


if __name__ == '__main__':
    main()
