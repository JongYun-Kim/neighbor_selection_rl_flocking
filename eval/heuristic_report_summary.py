"""Short version of the heuristic report: per-rule weaknesses as the user condensed them, common weaknesses and a
proposal, built from the same evidence as the full report. This module draws the single-panel figures the short
version uses and writes its weakness sections; eval.heuristic_visual_report --summary assembles the page.

Stages: figures -> summary_figures_20261120/*.png; manifest -> MANIFEST.json
Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_report_summary --stage figures
"""
import argparse
import base64
import hashlib
import html
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
OUT = S / 'summary_figures_20261120'
R0 = 60.0
FIGS = ('sum_knn_600', 'sum_farthest_pairs', 'sum_voronoi_fail', 'sum_mst_entries')
esc = html.escape


# ----------------------------------------------------------------------------- figures

def stage_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from eval import heuristic_weakness_evidence as W
    from eval.heuristic_straggler_snapshot import frame
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 9.5, 'figure.dpi': 130,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
    LIGHT, RED, BLUE, INK, ORANGE, PURPLE = '#c9d0d2', '#c0392b', '#2f6fa3', '#34495e', '#d9822b', '#7d5ba6'
    OUT.mkdir(parents=True, exist_ok=True)

    def straggler_panel(ax, st, act, s, t, title):
        others = [i for i in range(20) if i != s]
        xy, ang = frame(st, t, others)
        d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        for i in range(20):
            for j in range(i + 1, 20):
                if d[i, j] <= R0:
                    ax.plot(*xy[[i, j]].T, color=LIGHT, lw=.5, zorder=1)
        ax.quiver(xy[others, 0], xy[others, 1], np.cos(ang[others]), np.sin(ang[others]), color=INK, scale=28, width=.006, headwidth=4, headlength=4, zorder=4)
        ax.add_patch(plt.Circle(xy[s], R0, fill=False, ls='--', lw=1, color=RED, zorder=2))
        near = min(others, key=lambda j: d[s, j])
        ax.plot(*xy[[s, near]].T, color=RED, lw=1.2, ls='-' if d[s, near] <= R0 else ':', zorder=3)
        ax.text(*(xy[[s, near]].mean(0) + [4, 0]), f'{d[s, near]:.1f} m', color=RED, fontsize=8.5, va='center')
        pick = [i for i in others if act[i, s]]
        for i in pick:
            ax.annotate('', xy[s], xy[i], arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=.9, shrinkA=3, shrinkB=5, mutation_scale=7), zorder=3)
        ax.quiver([xy[s, 0]], [xy[s, 1]], [np.cos(ang[s])], [np.sin(ang[s])], color=RED, scale=28, width=.008, headwidth=4, headlength=4, zorder=5)
        ax.text(.98, .02, f'r0 연결 무리 {W.comps(st[t, :, :2])[0]}개\n낙오 개체를 고른 무리 개체 {len(pick)}/19', transform=ax.transAxes, ha='right',
                va='bottom', fontsize=8, color=INK, bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.5))
        ax.set_title(title, loc='left')
        ax.set_aspect('equal')
        ax.set_xlim(-90, 90)
        ax.set_ylim(-185, 68)
        ax.set_xlabel('옆 방향 (m)')

    # k-NN: the failure and the success-counted straggler at 600 s
    snap = json.loads((S / 'straggler_snapshot_20261119/snapshot.json').read_text())
    Z = np.load(S / 'straggler_snapshot_20261119/snapshot.npz')
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 5.2), constrained_layout=True)
    for a, case, info, label in ((ax[0], 'fail', snap['fail']['nearest_15'], '실패'), (ax[1], 'tail', snap['nearest_15'], '성공으로 집계')):
        st = Z[f'{case}__nearest_15__states']
        act = np.unpackbits(Z[f'{case}__nearest_15__actions'][5999], axis=-1, count=20).astype(bool)
        tc = '' if info.get('tc') is None else f', 수렴 판정 {info["tc"]:.0f} s'
        straggler_panel(a, st, act, info['straggler'], 6000, f'k-NN k=15 · seed {info["seed"]} · 600 s ({label}{tc})')
    ax[0].set_ylabel('진행 방향 (m) · 원점 = 나머지 개체의 중심')
    fig.legend(handles=[Line2D([], [], color=INK, marker='>', ls='', label='무리 개체'), Line2D([], [], color=RED, marker='>', ls='', label='낙오 개체'),
                        Line2D([], [], color=RED, ls='--', lw=1, label='낙오 개체 둘레 r0 = 60 m'), Line2D([], [], color=ORANGE, lw=1, label='낙오 개체를 고른 무리 개체')],
               loc='upper center', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(.5, 1.06))
    fig.savefig(OUT / 'sum_knn_600.png')
    plt.close(fig)

    # k-Farthest k=18: pairs closer than 1 m and 1-5 m at 600 s
    ex = json.loads((W.DATA / 'examples.json').read_text())['farthest18_1542']
    st = W.run('farthest', {'k': 18}, 1542)['agent_states']
    dd = np.linalg.norm(st[-1, :, None, :2] - st[-1, None, :, :2], axis=-1)
    np.fill_diagonal(dd, np.inf)
    p = st[-1, :, :2] - st[-1, :, :2].mean(0)
    close = [(i, j, RED if dd[i, j] < 1 else ORANGE) for i, j in W._mutual_pairs(dd) if dd[i, j] < 5]
    paired = {k for i, j, _ in close for k in (i, j)}
    fig, a = plt.subplots(figsize=(7, 5.6), constrained_layout=True)
    a.scatter(p[[i for i in range(20) if i not in paired], 0], p[[i for i in range(20) if i not in paired], 1], s=24, color=INK, zorder=3)
    for i, j, colour in close:
        mid = p[[i, j]].mean(0)
        a.scatter(*p[[i, j]].T, s=24, color=colour, zorder=4)
        a.scatter([mid[0]], [mid[1]], s=280, facecolor='none', edgecolor=colour, lw=1.6, zorder=5)
        a.annotate(f'2대 · {dd[i, j] * 100:.0f} cm' if dd[i, j] < 1 else f'2대 · {dd[i, j]:.1f} m', mid, fontsize=8, color=colour, xytext=(9, 5), textcoords='offset points')
    n_red = sum(c == RED for _, _, c in close)
    a.legend(handles=[Line2D([], [], marker='o', ls='', markersize=11, markerfacecolor='none', markeredgecolor=RED, mew=1.6, label=f'1 m 안에 붙은 두 대 ({n_red}쌍)'),
                      Line2D([], [], marker='o', ls='', markersize=11, markerfacecolor='none', markeredgecolor=ORANGE, mew=1.6, label=f'1–5 m 안의 두 대 ({len(close) - n_red}쌍)'),
                      Line2D([], [], marker='o', ls='', markersize=5, color=INK, label='그 밖의 개체')], fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False)
    a.text(1.03, .7, f'같은 초기조건의 FC(600 s):\n가장 가까운 두 대도 {ex["fc_min_pair_m"]:.1f} m', transform=a.transAxes, fontsize=8, color=INK, va='top')
    a.set_aspect('equal', adjustable='datalim')
    a.set_xlabel('x (m, 무리 중심 기준)')
    a.set_ylabel('y (m)')
    a.set_title('k-Farthest k=18 · seed 1542 · 600 s 배치', loc='left')
    fig.savefig(OUT / 'sum_farthest_pairs.png')
    plt.close(fig)

    # Voronoi: the boundary failure at 600 s
    C = np.load(S / 'case_snapshots_20261120/snapshots.npz')
    vb = json.loads((S / 'case_snapshots_20261120/snapshots.json').read_text())['voronoi_1808']
    st = C['voronoi_1808__states']
    act = np.unpackbits(C['voronoi_1808__actions'][5999], axis=-1, count=20).astype(bool)
    p = st[-1, :, :2] - st[-1, :, :2].mean(0)
    s = vb['straggler']
    others = [i for i in range(20) if i != s]
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    fig, a = plt.subplots(figsize=(6.6, 5.6), constrained_layout=True)
    for i in range(20):
        for j in range(i + 1, 20):
            if d[i, j] <= R0:
                a.plot(*p[[i, j]].T, color=LIGHT, lw=.5, zorder=1)
    th = st[-1, :, 4]
    a.quiver(p[others, 0], p[others, 1], np.cos(th[others]), np.sin(th[others]), color=BLUE, scale=22, width=.007, headwidth=4, headlength=4, zorder=3)
    a.quiver([p[s, 0]], [p[s, 1]], [np.cos(th[s])], [np.sin(th[s])], color=RED, scale=22, width=.009, headwidth=4, headlength=4, zorder=4)
    a.add_patch(plt.Circle(p[s], R0, fill=False, ls='--', lw=1, color=RED, zorder=2))
    for i in others:
        if act[s, i] or act[i, s]:
            a.plot(*p[[s, i]].T, color='#5b4f6e', lw=.9, zorder=2)
    near = min(others, key=lambda j: d[s, j])
    a.plot(*p[[s, near]].T, color=ORANGE, lw=2, zorder=4)
    a.annotate(f'{d[s, near]:.1f} m', p[[s, near]].mean(0), xytext=(-10, -16), textcoords='offset points', color=ORANGE, fontsize=9, zorder=5)
    a.legend(handles=[Line2D([], [], color=RED, marker='>', ls='', label='떨어진 개체'), Line2D([], [], color=RED, ls='--', lw=1, label='떨어진 개체 둘레 r0 = 60 m'),
                      Line2D([], [], color='#5b4f6e', lw=1, label=f'서로 고른 쌍 ({vb["picks"]}쌍)'), Line2D([], [], color=ORANGE, lw=2, label='가장 가까운 무리 개체까지')],
             fontsize=8, loc='lower left', frameon=False)
    a.set_aspect('equal', adjustable='datalim')
    a.set_xticks([])
    a.set_yticks([])
    a.set_title(f'Voronoi 실패 · seed 1808 · 600 s: 서로 고른 채 {vb["gap_end_m"]:.1f} m에 머묾', loc='left')
    fig.savefig(OUT / 'sum_voronoi_fail.png')
    plt.close(fig)

    # MST: focus entries against the convergence time (500 final runs)
    traj = [json.loads(l) for l in open(W.DATA / 'traj_metrics.jsonl')]
    rho = json.loads((W.DATA / 'stats.json').read_text())['modes_mst_k19_c300']['rho_own_time']
    rows = sorted((r for r in traj if r['arm'] == 'mst_k19_c300'), key=lambda r: r['seed'])
    tc = dict(zip(W.SEEDS, W.outcome('mst_k19_c300', 'tc_seconds')))
    fig, a = plt.subplots(figsize=(6.6, 4.4), constrained_layout=True)
    a.scatter([r['mode_entries'] for r in rows], [tc[r['seed']] for r in rows], s=8, color=PURPLE, alpha=.55, lw=0)
    a.set_yscale('log')
    a.set_yticks([20, 30, 50, 100, 200, 400])
    a.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel('에피소드 전체 집중 진입 횟수')
    a.set_ylabel('MST 수렴 시간 (s, 로그 축)')
    a.set_title(f'MST k=19, C=300: 집중이 많이 켜질수록 느림 (순위 상관 ρ={rho:.2f}, 500회)', loc='left')
    fig.savefig(OUT / 'sum_mst_entries.png')
    plt.close(fig)


def stage_manifest():
    files = [f + '.png' for f in FIGS]
    (OUT / 'MANIFEST.json').write_text(json.dumps(dict(
        created_unix=time.time(), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files={f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}), indent=1))


# ----------------------------------------------------------------------------- sections

def _img(png, caption):
    data = base64.b64encode(png).decode()
    return (f'<figure class="evidence-figure"><img alt="{esc(caption)}" src="data:image/png;base64,{data}">'
            f'<figcaption>{esc(caption)}</figcaption></figure>')


def load_figures():
    manifest = json.loads((OUT / 'MANIFEST.json').read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == manifest['code_sha256'], 'summary figure code changed'
    out = {}
    for name, digest in manifest['files'].items():
        data = (OUT / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name
        out[name[:-4]] = data
    return out


def _li(title, body=''):
    return f'<li><b>{esc(title)}</b>' + (f' {body}' if body else '') + '</li>'


def _card(policy, name, items, figures=''):
    return (f'<article class="sum-card" id="sum-{policy}"><h3>{esc(name)}</h3><ol class="sum-items">{"".join(items)}</ol>{figures}</article>')


def _wide_attention():
    """Success counts of the one-neighbour rules: none on the original axes (dense study), some only off-axis."""
    import csv
    dense = list(csv.DictReader(open(S / 'attention_dense_20261112/validation/summary.csv')))
    grid = {p: [r for r in dense if r['policy'] == p] for p in ('gazing_preference', 'visual_attention', 'active_search')}
    assert all(int(float(r['n_success'])) == 0 for rs in grid.values() for r in rs), 'an original-axis setting converged'
    for f in ('attention_dense_20261112/final/summary.csv', 'extra_five_nominal_20261105/summary.csv'):
        for r in csv.DictReader(open(S / f)):
            if r.get('policy') in grid:
                assert int(float(r['n_success'])) == 0, (f, r.get('arm_id'))
    wide = {r['arm_id']: int(float(r['n_success']))
            for r in csv.DictReader(open(S / 'attention_expansion_20261111/final/summary.csv'))}
    exp = list(csv.DictReader(open(S / 'attention_expansion_20261111/validation/summary.csv')))
    key = lambda r: json.dumps(json.loads(r['parameters_json']), sort_keys=True)
    visual = {key(r): int(float(r['n_success'])) for r in grid['visual_attention']}
    visual.update({key(r): int(float(r['n_success'])) for r in exp if r['policy'] == 'visual_attention'})
    assert not any(visual.values())
    return dict(gaze_n=len(grid['gazing_preference']), visual_n=len(grid['visual_attention']), visual_all=len(visual),
                gaze_wide=wide['wide_gazing_preference_7152bb6eac'], active_w1=wide['active_w1'])


def load_wide_evidence():
    """Stats and figures of eval.heuristic_wide_attention, checked against its manifest."""
    out_dir = S / 'wide_attention_20261120'
    manifest = json.loads((out_dir / 'MANIFEST.json').read_text())
    code = ROOT / 'eval/heuristic_wide_attention.py'
    assert hashlib.sha256(code.read_bytes()).hexdigest() == manifest['code_sha256'], 'wide-attention code changed'
    for name, digest in manifest['files'].items():
        assert hashlib.sha256((out_dir / name).read_bytes()).hexdigest() == digest, name
    return dict(stats=json.loads((out_dir / 'data/stats.json').read_text()),
                figures={f: (out_dir / f'{f}.png').read_bytes() for f in ('fig_wide_success_paths', 'fig_wide_why')})


REVAL_DIR = S / 'revalidation_20261120'
REVAL_POLICIES = ('random', 'distance', 'nearest', 'farthest', 'highest_degree', 'mfnn', 'voronoi', 'fc', 'motion_salience', 'mti')


def load_revalidation():
    """300-seed selection of eval.heuristic_revalidation (seeds 1000-1099 + 2000-2199), checked against its manifest.

    selection: (policy, group, objective, floor) -> arm or None; validation: arm -> 300-seed summary row;
    final: arm -> final-500 summary row of every selected setting; fails: arm -> failed validation seeds.
    """
    import csv
    manifest = json.loads((REVAL_DIR / 'MANIFEST.json').read_text())
    code = ROOT / 'eval/heuristic_revalidation.py'
    assert hashlib.sha256(code.read_bytes()).hexdigest() == manifest['code_sha256'], 'revalidation code changed'
    for name, digest in manifest['files'].items():
        assert hashlib.sha256((REVAL_DIR / name).read_bytes()).hexdigest() == digest, name
    info = {(r['policy'], r['group'], r['objective'], int(r['success_floor_percent'])): r
            for r in csv.DictReader((REVAL_DIR / 'selection.csv').open())}
    selection = {k: r['arm_id'] or None for k, r in info.items()}
    ties = {k: [a for a in r['tied_arms'].split('|') if a] for k, r in info.items()}
    validation = {r['arm_id']: r for r in csv.DictReader((REVAL_DIR / 'validation_summary.csv').open())}
    final = {r['arm_id']: r for r in csv.DictReader((REVAL_DIR / 'final_summary.csv').open())}
    assert all(int(v['n_runs']) == 300 for v in validation.values()) and all(int(v['n_runs']) == 500 for v in final.values())
    assert {a for a in selection.values() if a} == set(final)
    plan = json.loads((REVAL_DIR / 'plan.json').read_text())
    return dict(selection=selection, info=info, ties=ties, validation=validation, final=final, n=300, policies=REVAL_POLICIES,
                min_success=manifest['min_metric_success'], pruned=plan['pruned_min_old_success'],
                fails={a: set(v) for a, v in json.loads((REVAL_DIR / 'validation_failures.json').read_text()).items()},
                audit=json.loads((REVAL_DIR / 'audit.json').read_text()),
                sweeps={p: (REVAL_DIR / f'fig_sweep_{p}.png').read_bytes()
                        for p in ('random', 'distance', 'nearest', 'farthest', 'highest_degree', 'mfnn')})


_FINAL = {}


def final_runs(arm):
    """Final-seed episodes (seed -> row) of a re-validated setting: the study's stored runs or the revalidation's own."""
    if not _FINAL:
        from eval import heuristic_revalidation as R
        have, by_id = R._final_outcomes()
        _FINAL.update(have=have, by_id=by_id, key=R._key)
    a = _FINAL['by_id'][arm]
    runs = _FINAL['have'].get(_FINAL['key'](a['policy'], a['parameters'])) or _FINAL['have'][arm]
    assert sorted(runs) == list(range(1500, 2000)), arm
    return runs


def _diff_to_fc(arm):
    """Per initial condition: convergence time minus FC's (both must converge on every seed)."""
    a, f = final_runs(arm), final_runs('fc')
    assert all(int(float(a[s]['success'])) and int(float(f[s]['success'])) for s in a), arm
    d = np.array([float(a[s]['tc_seconds']) - float(f[s]['tc_seconds']) for s in sorted(a)])
    return dict(median=float(np.median(d)), slower10=int((d >= 10).sum()), faster10=int((d <= -10).sum()))


def topic(x):
    """Korean topic particle after a number read aloud (0.98 -> '팔' -> 은, 0.99 -> '구' -> 는)."""
    return '는' if f'{x:g}'[-1] in '2459' else '은'


def _neighbours(arm):
    return float(np.median([float(r['mean_selected_neighbors']) for r in final_runs(arm).values()]))


def reval_table(policy, reval, label, short, fc_equivalent):
    """The settings of a two-parameter rule that were re-run on 300 seeds, with the 300-seed picks marked."""
    names = {'success': '성공률', 'tc_seconds': '시간', 'E1': 'E1', 'E2': 'E2'}
    picks = {}
    for (p, group, objective, floor), arm in reval['selection'].items():   # time/E1/E2 on the 90 % floor
        if p == policy and group == 'all_nonfc' and arm and (objective == 'success' or floor == 90):
            picks.setdefault(arm, []).append(names[objective])
    rows = sorted((r for r in reval['validation'].values() if r['policy'] == policy),
                  key=lambda r: (-int(r['n_success']), float(r['tc_seconds_median'] or 'inf'), r['arm_id']))
    f = lambda v, d: f'{float(v):.{d}f}' if v not in ('', None) else '—'
    name = lambda p: label(policy, p) + (' (FC와 동일)' if fc_equivalent(policy, p) else '')
    body = ''.join(f'<tr data-reval-arm="{r["arm_id"]}"><th scope="row">{esc(name(json.loads(r["parameters_json"])))}</th>'
                   f'<td>{r["n_success"]}</td><td>{f(r["tc_seconds_median"], 2)}</td><td>{f(r["E1_median"], 2)}</td><td>{f(r["E2_median"], 3)}</td>'
                   f'<td>{" · ".join(picks.get(r["arm_id"], [])) or ""}</td></tr>' for r in rows)
    return (f'<p><b>{esc(short)} · 300개 초기조건으로 다시 검증한 후보</b> (처음 검증 100회에서 {reval["pruned"][policy]}회 이상 수렴한 {len(rows)}개 설정)</p>'
            '<div class="wide-table"><table><thead><tr><th>파라미터</th><th>성공 / 300</th><th>수렴 시간 중앙값 (초)</th><th>E1 중앙값</th><th>E2 중앙값</th>'
            f'<th>선정 <small>(FC 제외 · 시간·E1·E2는 성공률 90% 이상)</small></th></tr></thead><tbody>{body}</tbody></table></div>'
            '<p class="hint">성공 수 내림차순 → 수렴 시간 중앙값 오름차순. 시간·E1·E2는 수렴한 실행의 중앙값입니다.</p>')


def _exp_validation():
    import csv
    return list(csv.DictReader(open(S / 'attention_expansion_20261111/validation/summary.csv')))


def gaze_sweep():
    """Validation success of the widened Gazing grid (beta=0.5): lambda x theta_g, 100 seeds each."""
    rows = [r for r in _exp_validation() if r['policy'] == 'gazing_preference']
    cell = {}
    for r in rows:
        p = json.loads(r['parameters_json'])
        assert p['beta'] == 0.5
        cell[(p['lambda_coef'], round(p['theta_g'] * 180 / np.pi))] = int(float(r['n_success']))
    lams = sorted({k[0] for k in cell}, reverse=True)
    ths = sorted({k[1] for k in cell})
    assert len(cell) == len(lams) * len(ths) == 35
    w, h, x0, y0 = 62, 34, 86, 54
    out = [f'<svg viewBox="0 0 {x0 + w * len(ths) + 20} {y0 + h * len(lams) + 46}" role="img" aria-label="Gazing Preference λ·θ별 검증 성공 수">'
           '<text x="10" y="22" class="ctitle">Gazing Preference · 범위를 넓힌 탐색 (검증 100회 중 수렴 수)</text>'
           f'<text x="10" y="40" class="sub">세로: λ (시선 방향 선호의 세기), 가로: θ (시선 방향, 0° = 정면, 음수 = 오른쪽)</text>']
    top = max(cell.values())
    for i, lam in enumerate(lams):
        y = y0 + i * h
        out.append(f'<text x="{x0 - 8}" y="{y + h / 2 + 4}" text-anchor="end" class="label">λ={lam:g}</text>')
        for j, th in enumerate(ths):
            n = cell[(lam, th)]
            a = 0.08 + 0.85 * n / top if n else 0
            fill = f'rgba(155,60,60,{a:.2f})' if n else '#f1f3f2'
            out.append(f'<rect x="{x0 + j * w}" y="{y}" width="{w - 3}" height="{h - 3}" rx="3" fill="{fill}"/>'
                       f'<text x="{x0 + j * w + (w - 3) / 2}" y="{y + h / 2 + 3}" text-anchor="middle" class="value" '
                       f'style="font-size:12px;fill:{"#fff" if n > top * 0.6 else "#24403c"}">{n}</text>')
    for j, th in enumerate(ths):
        out.append(f'<text x="{x0 + j * w + (w - 3) / 2}" y="{y0 + h * len(lams) + 14}" text-anchor="middle" class="sub">θ={th}°</text>')
    out.append('</svg>')
    return ('<div class="card">' + ''.join(out) + '<p class="hint">원래 축(λ=3에서 θ 37개)은 모두 0/100입니다. λ를 바꾸면 수렴이 생기지만 '
            f'가장 좋은 λ=8 · θ=-60°도 검증 {top}/100이고, 최종 500회에서는 그보다 낮습니다. 03번 단점 카드에 성공한 실행과 그 이유를 정리했습니다.</p></div>')


def active_sweep():
    rows = {r['arm_id']: r for r in _exp_validation() if r['policy'] == 'active_search'}
    w1, w10 = int(float(rows['active_w1']['n_success'])), int(float(rows['active_w10']['n_success']))
    return ('<div class="card"><p><b>Active Search · 범위를 넓힌 탐색</b></p><div class="wide-table"><table><thead><tr><th>이력 길이</th><th>실제 선택</th><th>검증 수렴</th></tr></thead><tbody>'
            f'<tr><td>1스텝</td><td>탐색 규칙이 꺼지고 매 스텝 무작위 1명</td><td>{w1}/100</td></tr>'
            f'<tr><td>2스텝 이상</td><td>직전 관측과 비교해 방위가 가장 크게 바뀐 1명 (원래 규칙, 이력 길이와 무관하게 같은 선택)</td><td>{w10}/100</td></tr></tbody></table></div></div>')


def weakness_section(ev, rows, chosen, short):
    """Per-rule weaknesses in the user's condensed form, each with the number or figure that backs it."""
    st = ev['stats']
    A, T, X = st['arms'], st['traj'], st['extra']
    F = dict(ev['figures'])
    G = load_figures()
    fc = A['fc']
    sp = ev['spread']
    ss, rep = sp['summary'], sp['repeats']
    rr = {k: sorted(v for v in r['repeat_tc'] if v is not None) for k, r in rep.items()}
    num = lambda arm, key: float(rows[arm][key]) if rows[arm].get(key) not in ('', None) else None
    cards = []
    pick = lambda policy, objective='success': chosen(policy, objective, 90, 'all_nonfc')['arm']
    parameter_of = lambda policy, arm: next(chosen(policy, o, 90, 'all_nonfc')['parameter'].replace(' · 성공률 최선 유지', '')
                                            for o in ('success', 'tc_seconds', 'E1', 'E2') if chosen(policy, o, 90, 'all_nonfc')['arm'] == arm)

    # Random
    r_arm = pick('random')
    rp, rd = json.loads(rows[r_arm]['parameters_json'])['selection_probability'], _diff_to_fc(r_arm)
    cards.append(_card('random', 'Random', [
        _li('재현성이 낮음.', f'같은 초기조건에서 무작위 추첨만 바꿔 20번 돌리면 수렴 시간이 seed 1915 {rr["1915"][0]:.0f}–{rr["1915"][-1]:.0f} s, seed 1547 {rr["1547"][0]:.0f}–{rr["1547"][-1]:.0f} s로 크게 갈립니다.'),
        _li('초기조건에 따라 결과가 크게 갈림.', f'성공률 최선 설정 p={rp:g}{topic(rp)} FC와 중앙값은 비슷하지만(차이 {rd["median"]:+.1f} s), FC보다 10 s 이상 느린 초기조건이 {rd["slower10"]}개, '
            f'10 s 이상 빠른 초기조건이 {rd["faster10"]}개입니다. 아래 그림은 바로 옆 설정 p=0.97의 같은 분석입니다(느린 {ss["random_0p97"]["slower10"]}개, 빠른 {ss["random_0p97"]["faster10"]}개).')],
        _img(F['fig_random_spread_bars'], '같은 초기조건에서 FC와의 수렴 시간 차이(막대 하나 = 초기조건 하나). 위 Random p=0.97, 아래 Metric Distance R=191.')
        + _img(F['fig_random_spread_paths'], '느린 예(seed 1915)와 빠른 예(seed 1547)에서 FC와 Random p=0.97의 궤적, 연결된 가장 큰 무리, 정렬도.')))

    # Metric Distance
    d100, d191 = A['distance_100p0'], A['distance_191p0']
    dist = sorted((a for a, r in rows.items() if r.get('policy') == 'distance' and int(float(r['n_success'])) > 0),
                  key=lambda a: json.loads(rows[a]['parameters_json'])['radius_m'])
    trow = ''.join(f'<tr><td>R={json.loads(rows[a]["parameters_json"])["radius_m"]:g} m</td><td>{int(float(rows[a]["n_success"]))}/500</td><td>{num(a, "tc_seconds_median"):.1f} s</td></tr>' for a in dist)
    cards.append(_card('distance', 'Metric Distance (Disk)', [
        _li('초기조건에 따라 결과가 크게 갈림 (Random과 같음).', f'R=191은 FC보다 10 s 이상 느린 초기조건이 {ss["distance_191"]["slower10"]}개, 빠른 초기조건이 {ss["distance_191"]["faster10"]}개입니다(위 막대 그림 아래쪽).'),
        _li('초기에 멀어지는 개체가 있으면 분열.', f'반경 안에 아무도 없으면 이웃이 0명이 되어 조향 없이 직진합니다. R=100의 실패 {500 - d100["n_success"]}회는 전부 분열이었습니다.'),
        _li('무실패 반경은 사실상 FC.', f'R=191(성공률 최선)은 처음 30 s 평균 {d191["deg_early"]:.1f}명, 끝에 {d191["deg_late"]:.0f}명을 골라 FC와 거의 같은 그래프입니다. 성공률로 최적화하면 결국 FC가 됩니다.'),
        _li('성공률과 수렴 시간이 맞바뀜.', '반경이 작으면 빠르지만 실패가 많고, 실패가 없어지는 반경에서는 FC와 같은 시간입니다(최종 500회):'
            f'<div class="wide-table sum-table"><table><thead><tr><th>반경</th><th>성공</th><th>수렴 시간 중앙값</th></tr></thead><tbody>{trow}'
            f'<tr class="fc-row"><td>FC</td><td>{fc["n_success"]}/500</td><td>{num("fc", "tc_seconds_median"):.1f} s</td></tr></tbody></table></div>')],
        _img(F['fig_distance'], 'Metric Distance R=100 m, seed 1502: 빨강은 무리에서 떨어진 개체, ×는 이웃이 0명이 된 지점.')))

    # k-NN
    s15, iv = T['nearest_15']['straggler'], st['interventions']
    q15, qfc = A['nearest_15']['quantiles_all'], fc['quantiles_all']
    k_arm = pick('nearest')
    k_val = chosen('nearest', 'success', 90, 'all_nonfc')['validation_success']
    cards.append(_card('nearest', 'k-NN', [
        _li('검증을 300회로 늘려 다시 골라도 실패가 남음.', f'성공률 최선은 k={json.loads(rows[k_arm]["parameters_json"])["k"]}(검증 {k_val}/300)이고 '
            f'최종 {int(rows[k_arm]["n_success"])}/500입니다(FC {fc["n_success"]}/500). 검증 100회로 고른 k=15는 최종 {int(rows["nearest_15"]["n_success"])}/500이었습니다.'),
        _li('후미 일렬 낙오, 성공해도 꼬리가 김.', f'낙오 개체는 무리를 보지만, 무리 쪽에서는 낙오 개체를 거의 보지 않습니다(아예 안 보는 것은 아님). k=15 실패 {s15["n"]}회 모두 낙오 개체가 무리 바로 뒤에 있었고, 무리 19명 중 그 개체를 고른 수는 중앙값 {s15["big_to_small_median"]:.0f}명이었습니다. 무리의 절반이 낙오 개체를 고르게 하면 {iv["modes"]["half"]["one_group_end"]}/{iv["n_failures"]}회 돌아옵니다. 같은 배치가 연결 판정(60 m) 안쪽으로 우연히 들어오면 늦게 성공으로 집계되어, 성공한 실행의 최장 수렴이 {A["nearest_15"]["tc"]["max"]:.0f} s이고 가장 느린 10%가 FC보다 나쁩니다(90% 분위 {q15[4]:.0f} s, FC {qfc[4]:.0f} s).')],
        _img(G['sum_knn_600'], 'k-NN k=15의 600 s 배치. 왼쪽 실패(seed 1546), 오른쪽 성공으로 집계(seed 1528). 빨간 점선 원 = 낙오 개체 둘레 r0 = 60 m, 주황 화살표 = 낙오 개체를 고른 무리 개체.')))

    # k-Farthest
    cs = ev['cases']['stats']
    k12, fcs = cs['farthest_12'], cs['fc']
    f18 = A['farthest_18']
    cards.append(_card('farthest', 'k-Farthest', [
        _li('가장 가까운 개체를 빼면 겹침.', f'ACS에서 밀어내는 힘은 가까운 개체에게서만 생기는데, k-Farthest는 바로 그 개체를 빼기 때문에 붙은 두 대가 떨어지지 못하고 겹쳐서 납니다. 한 명만 빼는 k=18도 수렴 뒤 최소 간격이 중앙값 {f18["min_pair_after_onset_m"]["median"]:.2f} m(FC {fc["min_pair_after_onset_m"]["median"]:.1f} m)입니다.'),
        _li('성공해도 정렬이 병목.', f'정렬항은 가까운 상대일수록 크게, 결합항은 먼 상대일수록 크게 작용합니다. 먼 이웃만 보니 모이는 것은 빠르고(모두 연결까지 {k12["t_conn_median"]:.0f} s, FC {fcs["t_conn_median"]:.0f} s) 방향 맞추기는 느립니다(정렬까지 {k12["t_align_median"]:.0f} s, FC {fcs["t_align_median"]:.0f} s). k-NN은 반대로 방향은 FC보다 빨리 맞추지만(정렬 {A["nearest_15"]["t_align"]:.0f} s), 뒤처진 개체를 끌어오지 못해 실패합니다.')],
        _img(G['sum_farthest_pairs'], 'k-Farthest k=18, seed 1542의 600 s 배치. 빨간 고리 = 1 m 안에 붙은 두 대, 주황 고리 = 1–5 m.')
        + _img(F['fig_farthest_align'], 'k-Farthest k=12, seed 1672: 거리(연결) 조건은 일찍 채우지만 정렬 조건은 140 s 무렵에야 채움.')))

    # Voronoi
    v, sv = A['voronoi'], T['voronoi']['straggler']
    cards.append(_card('voronoi', 'Voronoi', [
        _li('모이는 데만 수 배, 전반적인 성능이 낮음.', f'성공 {v["n_success"]}/500, 수렴 시간 중앙값 {v["tc"]["q50"]:.0f} s(FC {fc["tc"]["q50"]:.0f} s), 모두 연결까지 {cs["voronoi"]["t_conn_median"]:.0f} s(FC {fcs["t_conn_median"]:.0f} s)입니다.'),
        _li('실패는 연결 기준 바로 바깥에서 멈춘 결합.', f'떨어진 개체가 있는 실패의 {sv["gap_60_70_share"] * 100:.0f}%가 무리와 60–70 m에서, 서로 {sv["small_to_big_median"]:.0f}명씩 고른 채 멈췄습니다.'),
        _li('정상상태 간격이 넓음.', f'수렴 뒤 최소 간격(수렴 판정부터 600 s까지 가장 가까웠던 두 대의 거리)이 중앙값 {v["min_pair_after_onset_m"]["median"]:.0f} m로 FC({fc["min_pair_after_onset_m"]["median"]:.1f} m)의 약 4배입니다.'),
        _li('왜 FC는 괜찮고 Voronoi는 안 되나.', 'FC는 모든 개체가 서로를 당기기 때문에 무리가 연결 판정 거리보다 훨씬 촘촘하게 모이고, 가장자리 개체도 여유 있게 연결로 판정됩니다. Voronoi는 맞닿은 몇 명끼리만 당겨서 개체 사이 거리가 결합항의 평형 거리에서 멈추는데, 이 평형 거리가 연결 판정 거리와 같기 때문에 가장자리 개체가 그 거리를 살짝만 넘어도 무리와 함께 날면서도 연결이 끊긴 것으로 판정되어 실패로 집계됩니다.')],
        _img(G['sum_voronoi_fail'], 'Voronoi 실패, seed 1808의 600 s. 떨어진 개체가 무리 4명과 서로 고른 채 r0(60 m) 바로 바깥에 머뭅니다.')))

    # Highest Degree
    cards.append(_card('highest_degree', 'Highest Degree', [
        _li('연결 수가 많은 이웃을 우선하려는 의도가 작동하지 않음. 완전 통신에서는 k-NN과 같음.', '모든 개체의 연결 수가 같아서 결국 가까운 순서로 고르게 됩니다. 검증한 모든 β와 최종 500회에서 k-NN(k=β)과 초기조건별 결과가 완전히 같았습니다.')]))

    # MFNN
    sel = {o: pick('mfnn', o) for o in ('success', 'tc_seconds', 'E1', 'E2')}
    labs = {'success': '성공률', 'tc_seconds': '수렴 시간', 'E1': 'E1', 'E2': 'E2'}
    groups = {}
    for o, a in sel.items():
        groups.setdefault(a, []).append(labs[o])
    mrow = ''.join(f'<tr><td>{"·".join(ls)}</td><td>{esc(parameter_of("mfnn", a))}</td><td>{int(float(rows[a]["n_success"]))}/500</td>'
                   f'<td>{num(a, "tc_seconds_median"):.1f} s</td><td>{num(a, "E1_median"):.1f}</td><td>{num(a, "E2_median"):.2f}</td></tr>'
                   for a, ls in groups.items())
    assert all(int(float(rows[a]['n_success'])) == 500 for a in sel.values())
    assert all(num(a, k) > num('fc', k) for a in sel.values() for k in ('tc_seconds_median', 'E1_median', 'E2_median'))
    one = len(groups) == 1
    cards.append(_card('mfnn', 'MFNN', [
        _li('수렴 뒤에도 진동(조향)이 남음.', f'진행 방향 기준으로 구역을 나누기 때문에, 자기 방향이 조금만 흔들려도 이웃이 구역 경계를 넘어 선택이 바뀝니다. 88구역은 500–600 s에도 스텝마다 선택의 {st["residual"]["mfnn_89"]["churn_late"] * 100:.1f}%가 바뀝니다.'),
        _li('어느 기준으로 골라도 FC보다 나음이 없음.',
            ('검증 300회에서 시간·E1·E2 어느 기준으로도 성공률 최선 설정보다 같은 초기조건에서 유의하게 나은 구역 수가 없어, 네 기준의 대표가 모두 같습니다. '
             '그 설정도 성공률만 FC와 같고 시간·E1·E2는 모두 FC보다 나쁩니다(최종 500회):' if one else
             '성공률은 FC와 같고, 시간·E1·E2는 각 기준의 대표 설정(검증 300회)도 FC보다 나쁩니다(최종 500회):')
            + f'<div class="wide-table sum-table"><table><thead><tr><th>고른 기준</th><th>설정</th><th>성공</th><th>시간</th><th>E1</th><th>E2</th></tr></thead><tbody>{mrow}'
            f'<tr class="fc-row"><td>FC</td><td>—</td><td>{fc["n_success"]}/500</td><td>{num("fc", "tc_seconds_median"):.1f} s</td><td>{num("fc", "E1_median"):.1f}</td><td>{num("fc", "E2_median"):.2f}</td></tr></tbody></table></div>')]))

    # MTI
    vx = ev['vortex']['summary']
    t_arm = pick('mti')
    tp = json.loads(rows[t_arm]['parameters_json'])
    mti_label = f'k={tp["k"]}, R={tp["radius_m"]:g}'
    pct = lambda arm, key: f'{(num(arm, key) / num("fc", key) - 1) * 100:+.1f}%'
    cards.append(_card('mti', 'MTI', [
        _li('모드 전환이 잡음처럼 잦음.', f'수렴 직전, 거의 정렬됐지만 덜 맞은 개체가 섞여 있을 때 "주변과 방향이 맞으면 MET, 무작위로 뽑은 이웃 둘이 어긋나면 TOP"이 번갈아 걸려 개체마다 약 {1 / vx["switch"]["rate_median"]:.0f}초에 한 번씩 모드가 바뀝니다.'),
        _li('잘 되는 설정은 사실상 FC.', f'성공률 최선 설정({mti_label})은 무리가 모일수록 두 모드 모두 거의 전원을 고르게 되어(평균 {_neighbours(t_arm):.1f}명), '
            f'최종 {int(rows[t_arm]["n_success"])}/500이고 수렴 시간 중앙값 {num(t_arm, "tc_seconds_median"):.1f} s(FC {num("fc", "tc_seconds_median"):.1f} s), '
            f'E1 {pct(t_arm, "E1_median")}, E2 {pct(t_arm, "E2_median")}로 FC와 거의 같습니다.'),
        _li('파라미터에 민감.', 'k를 줄이면 k-NN처럼 후미 낙오가 생기고, 반경을 줄이면 이웃이 0명이 된 개체가 다시 돌아오지 못해 무리가 흩어집니다.')]))

    # MST
    mo = st['modes_mst_k19_c300']
    cards.append(_card('motion_salience', 'MST', [
        _li('C가 낮을수록 나빠짐.', 'C가 낮을수록 집중(가장 눈에 띄는 개체 한 명만 보기)이 더 쉽게, 더 자주 켜집니다. k=19 검증 100회: C ≥ 315는 집중이 안 켜져 FC와 같음(100/100, 34.4 s), C=300은 100/100이지만 47.5 s, C=250은 63/100, C=200은 10/100, C ≤ 150은 0/100입니다.'),
        _li('집중이 켜질 때마다 무리가 쪼개졌다 합쳐짐.', f'C=300에서 집중 진입이 0회인 실행 {mo["zero_n"]}회는 FC와 결과가 같았고, 20회 이상인 {mo["heavy_n"]}회는 FC보다 중앙값 {mo["heavy_diff_median"]:.0f} s 느렸습니다.'),
        _li('최적 파라미터는 C를 최대한 높이는 방향.', '즉 집중 기능을 끌수록 좋아지고, 다 끄면 FC(또는 k-NN)와 같아집니다.')],
        _img(G['sum_mst_entries'], 'MST k=19, C=300의 최종 500회: 에피소드별 집중 진입 횟수와 수렴 시간.')))

    # one-neighbour rules: the widened range (the user asked for it), with its rare successes shown and explained
    xv = X['X_visual_attention']
    wide = _wide_attention()
    we = load_wide_evidence()
    g, a = we['stats']['gaze'], we['stats']['active']
    assert (g['n_success'], a['n_success']) == (wide['gaze_wide'], wide['active_w1'])
    assert g['fc']['slower_than_fc'] == g['n_success'] and a['fc']['slower_than_fc'] == a['n_success']
    import csv
    fc_tc = float(next(r for r in csv.DictReader(open(S / 'final/summary.csv')) if r['arm_id'] == 'fc')['tc_seconds_median'])
    a_sat_late = float(np.mean(a['curves']['sat']['fail'][500:600]))
    terc = lambda d: '·'.join(str(x['success']) for x in d['fc']['terciles'])
    rng = lambda d: f'{min(d["repeats"]["stored_success_range"][0], d["repeats"]["stored_fail_range"][0])}–' \
                    f'{max(d["repeats"]["stored_success_range"][1], d["repeats"]["stored_fail_range"][1])}'
    cards.append(_card('attention', 'Active Search · Gazing Preference · Visual Attention', [
        _li('원래 파라미터 범위에서는 한 번도 수렴하지 못함.',
            f'Gazing θ {wide["gaze_n"]}개, Visual Attention α {wide["visual_n"]}개, Active Search 고정 규칙 모두 검증·최종 수렴 0회입니다.'),
        _li('범위를 넓히면 수렴하는 설정이 생기지만, 가장 좋은 설정도 대부분 실패.',
            f'Gazing λ=8 · θ=-60°는 최종 {g["n_success"]}/500(실패 {g["n"] - g["n_success"]}회), '
            f'Active Search 이력 1스텝은 {a["n_success"]}/500(실패 {a["n"] - a["n_success"]}회)입니다. '
            f'성공한 실행도 모두 같은 초기조건의 FC보다 느렸습니다(수렴 시간 중앙값 {g["tc"]["median"]:.0f} s, {a["tc"]["median"]:.0f} s, FC {fc_tc:.1f} s). '
            f'Visual Attention은 넓힌 설정까지 {wide["visual_all"]}개 모두 0/100입니다.'),
        _li('Gazing: 작은 무리로 쪼개져 다님. 성공은 그 무리들이 잠깐 한데 모인 순간.',
            '각 개체가 오른쪽 앞 60° 방향에 있는 개체 1명을 거리와 상관없이 확률적으로 고릅니다. 무리는 4–5개 작은 무리로 갈라져 '
            f'따로 움직이고(실패 실행의 무리 수 중앙값 60 s {g["fail_groups"]["t60"]:.0f}개, 600 s {g["fail_groups"]["t600"]:.0f}개), '
            f'실패 {g["n"] - g["n_success"]}회 중 {g["fail_class"]["conn"]}회는 전체 연결을 10초도 유지하지 못했습니다. '
            '선택을 매 스텝 확률적으로 다시 하므로 작은 무리들이 우연히 한곳에 모여 10초 동안 연결·정렬을 유지하면 수렴으로 판정됩니다. '
            f'그래서 성공 {g["n_success"]}회 중 {g["post_verdict"]["resplit"]}회는 판정 뒤 다시 갈라졌고, 600 s에 한 무리였던 실행은 '
            f'{g["post_verdict"]["connected_at_600"]}회뿐입니다.'),
        _li('Active Search 이력 1스텝: 원래 탐색 규칙이 꺼지고 매 스텝 무작위 1명을 봄. 모이기는 하지만 방향이 계속 흔들림.',
            f'매 스텝 다른 이웃을 보니 시간이 지나면 모두를 골고루 보게 되어 결국 한 무리로 모입니다(실패 {a["n"] - a["n_success"]}회 중 '
            f'{a["n"] - a["n_success"] - a["fail_class"]["conn"]}회가 연결 조건 충족). 하지만 매 스텝 한 명에게만 크게 꺾어'
            f'(500–600 s에도 스텝의 약 {a_sat_late * 100:.0f}%가 최대 선회) 정렬도 φ가 0.97 근처에서 흔들리고, 실패 중 {a["fail_class"]["align"]}회는 '
            '‘φ > 0.98을 5초 유지’를 한 번도 채우지 못했습니다. 성공은 이 흔들림이 우연히 5초 동안 0.98 위에 머문 경우입니다.'),
        _li('왜 성공했나: 초기조건이 아니라 무작위 선택의 운.',
            f'FC가 빨리 모이는 초기조건과 늦게 모이는 초기조건을 셋으로 나눠도 성공 수가 Gazing {terc(g)}, Active Search {terc(a)}로 비슷합니다. '
            f'원래 성공한 초기조건 5개와 실패한 초기조건 5개를 무작위 선택만 바꿔 20번씩 다시 돌리면, 모든 초기조건이 20번 중 '
            f'{rng(g)}번(Gazing), {rng(a)}번(Active Search) 성공했습니다. 같은 초기조건에서도 선택 순서에 따라 결과가 갈립니다.'),
        _li('Visual Attention', f'기본 설정에서 서로 쫓는 2–4개 무리로 나뉩니다(끝에 무리 중앙값 {xv["groups_median"]:.0f}개).')],
        _img(we['figures']['fig_wide_success_paths'], '넓힌 범위에서 가장 많이 수렴한 두 설정의 성공 실행(가장 빠른·중간·가장 느린 성공)과 실패 예. '
             '회색 선은 0 s부터 수렴 판정까지의 궤적입니다.')
        + _img(we['figures']['fig_wide_why'], '왜 가끔 성공하나. 왼쪽: 성공 예의 시간 변화(Gazing은 무리 수와 정렬도, Active Search는 정렬도). '
               '가운데: 실패 실행이 끝내 못 채운 조건(연결 → 정렬 → 공간 안정 순으로 처음 못 채운 것 하나로 분류). 오른쪽: 같은 초기조건을 무작위 선택만 바꿔 20번 돌린 성공 수.')))

    return ('<section id="sum-weaknesses" aria-labelledby="sum-weak-title"><h2 id="sum-weak-title">03 · 휴리스틱별 단점</h2>'
            '<p class="hint">수치는 최종 500회(같은 초기조건 seed 1500–1999) 기준이고, 예시 seed는 같은 실행기로 다시 돌리면 같은 결과가 나옵니다.</p>'
            '<div class="sum-cards">' + ''.join(cards) + '</div></section>')


def overview_section(ev, rows, chosen):
    """Top-of-page table: each heuristic and its one or two key weaknesses, in the user's wording (details in 03)."""
    st = ev['stats']
    A, X = st['arms'], st['extra']
    num = lambda arm, key: float(rows[arm][key])
    pick = lambda policy, objective='success': chosen(policy, objective, 90, 'all_nonfc')['arm']
    # the claims below, checked against the stored results of the 300-seed picks (time/E1/E2 picks on the 90 % floor)
    for arm in {pick(p, o) for p in ('random', 'mfnn') for o in ('success', 'tc_seconds', 'E1', 'E2')}:
        assert int(rows[arm]['n_success']) == int(rows['fc']['n_success']) == 500, arm
        assert all(num(arm, k) > num('fc', k) for k in ('tc_seconds_median', 'E1_median', 'E2_median')), arm
    d_arm = pick('distance')
    assert d_arm == pick('distance', 'tc_seconds') == 'distance_191p0' and A['distance_191p0']['deg_late'] > 18.5
    t_arm = pick('mti')
    tp = json.loads(rows[t_arm]['parameters_json'])
    assert _neighbours(t_arm) > 18.5 and int(rows[t_arm]['n_success']) >= 495, t_arm
    for o in ('success', 'tc_seconds', 'E1', 'E2'):     # MST: every pick has focus off (C >= 100 pi) or nearly never on
        mp = json.loads(rows[pick('motion_salience', o)]['parameters_json'])
        assert mp['motion_salience_threshold'] >= 300, (o, mp)
    xa, xg, xv = X['X_active_search'], X['X_gazing_preference'], X['X_visual_attention']
    assert xa['sat_late']['median'] > 0.9 and xa['indeg0_frac_early']['median'] > 0.4
    assert xg['milling_late']['median'] > 0.3 and A['gazing']['min_pair_full_m']['median'] < A['fc']['min_pair_full_m']['median']
    assert 2 <= xv['groups_median'] <= 4 and A['visual']['min_pair_full_m']['median'] < A['fc']['min_pair_full_m']['median']
    items = [
        ('random', 'Random', '선택이 계속 바뀌어 수렴 뒤에도 조향이 남음. 성공률은 FC와 같지만 수렴 시간·E1·E2가 모두 FC보다 약간 나쁨.'),
        ('distance', 'Metric Distance (Disk)', '반경 안에 아무도 없으면 이웃이 0명이 되어 직진하고, 무리가 분열되는 경우가 자주 생김. '
                                              '성공률·수렴 시간 기준 최적 설정(R=191)은 거의 전원을 고름.'),
        ('nearest', 'k-NN', '무리 쪽이 낙오 개체를 거의 고르지 않아 후미 낙오가 생김. 성공할 때도 후미가 길게 늘어진 형태.'),
        ('farthest', 'k-Farthest', '가장 가까운 개체를 빼서 밀어내는 힘이 사라져 개체가 겹침. 먼 이웃만 봐서 방향 맞추기가 느림(정렬 병목).'),
        ('voronoi', 'Voronoi', '성능 자체가 나쁨. 주된 이유는 개체들이 연결 판정 거리 바로 바깥(60–70 m)에서 멈춘 채 결합하기 때문.'),
        ('highest_degree', 'Highest Degree', '완전 통신에서는 k-NN과 완전히 같음. 연결 수가 많은 이웃을 우선한다는 방법론의 의도가 작동하지 않음.'),
        ('mfnn', 'MFNN', '구역의 경계에서 선택이 계속 바뀌어 수렴 뒤에도 조향이 남음. 성공률은 FC와 같지만 수렴 시간·E1·E2가 모두 FC보다 나쁨.'),
        ('mti', 'MTI', f'수렴 직전에 두 모드가 번갈아 걸려 전환이 잡음처럼 잦음. 잘 되는 설정(k={tp["k"]}, R={tp["radius_m"]:g})은 거의 전원을 골라 사실상 FC.'),
        ('motion_salience', 'MST', '집중(가장 눈에 띄는 1명만 보기)이 켜질 때마다 무리가 쪼개졌다 합쳐져 느려짐. '
                                   '최적 파라미터는 집중을 끄는 방향이라 결국 FC(또는 k-NN)와 같아짐.'),
        ('attention', 'Active Search', '거의 매 스텝 최대 선회율로 돎. 아무에게도 선택되지 않는 개체가 절반 가까이 되어 무리가 흩어지고 수렴하지 못함.'),
        ('attention', 'Gazing Preference', '원 설계대로 회전 군집을 만들어 계속 돎. 최대 선회와 개체 간 근접이 잦음.'),
        ('attention', 'Visual Attention', '서로 쫓는 2–4개 작은 무리로 나뉨. 최대 선회와 개체 간 근접이 잦음.'),
    ]
    body = ''.join(f'<tr><th scope="row"><a href="#sum-{pid}">{esc(name)}</a></th><td>{esc(text)}</td></tr>' for pid, name, text in items)
    return ('<section id="sum-overview" aria-labelledby="sum-overview-title"><h2 id="sum-overview-title">한눈에 보기 · 휴리스틱별 핵심 단점</h2>'
            '<div class="wide-table sum-overview"><table><thead><tr><th>휴리스틱</th><th>핵심 단점</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>'
            '<p class="hint">최종 500회(seed 1500–1999) 기준이고, 설정은 검증 300회로 고른 것입니다. Active Search·Gazing Preference·Visual Attention은 기본 설정의 모습입니다. '
            '이름을 누르면 03번의 자세한 설명과 그림으로 이동합니다. FC(전원 선택)는 비교 기준이라 표에서 뺐습니다.</p></section>')


def _selected_counts(chosen):
    """Median of the per-episode mean number of selected neighbours (of 19) of every 300-seed success pick (FC excluded)
    that converged on all 500 final seeds."""
    out = {}
    for policy in REVAL_POLICIES:
        if policy == 'fc':
            continue
        arm = chosen(policy, 'success', 90, 'all_nonfc')['arm']
        runs = final_runs(arm)
        if all(int(float(r['success'])) for r in runs.values()):
            out[policy] = (arm, _neighbours(arm), chosen(policy, 'success', 90, 'all_nonfc')['parameter'])
    assert len(out) >= 5, out
    return out


def common_section(ev, chosen, short):
    """One statement of what is wrong with hand-made selection rules as a whole (not a list of shared issues)."""
    picks = _selected_counts(chosen)
    sel = {p: v[1] for p, v in picks.items()}
    lo, hi = min(sel.values()), max(sel.values())
    return ('<section id="sum-common" aria-labelledby="sum-common-title"><h2 id="sum-common-title">04 · 휴리스틱 전체의 단점</h2>'
            '<p class="sum-thesis">고정된 규칙은 지금 누구를 봐야 하는지 모른다. 그래서 이웃을 줄이면 특정 배치에서 깨지고, '
            '깨지지 않게 맞추면 결국 FC가 된다.</p>'
            '<p class="sum-thesis-body">휴리스틱은 거리, 개수, 방향 구역, 무작위 확률 같은 하나의 고정 기준으로 이웃을 고릅니다. '
            '그런데 무리가 모이는 동안 꼭 봐야 하는 이웃은 상황마다 다릅니다. 뒤처진 개체는 무리 쪽에서 봐 줘야 돌아오고, 붙은 두 대는 '
            '가까운 이웃을 봐야 떨어지며, 방향을 맞추는 데는 가까운 이웃이, 모이는 데는 먼 이웃이 필요합니다. 고정 기준은 이 가운데 일부만 '
            '챙기기 때문에, 이웃을 줄이면 그 기준이 놓치는 배치에서 낙오(k-NN), 분열(Metric Distance), 겹침(k-Farthest), 흔들림(1명 선택 규칙)으로 '
            '실패합니다. 반대로 실패가 없어지도록 파라미터를 맞추면 19명 중 평균 '
            f'{lo:.1f}–{hi:.1f}명을 고르게 되어 FC와 거의 같아지고, 시간·비용도 FC와 비슷해집니다. '
            '결국 이웃을 적게 쓰면서 FC만큼 안정적인 휴리스틱 설정은 찾지 못했습니다.</p>'
            '<p class="hint">평균 선택 인원은 검증 300회로 고른 성공률 최선 설정 가운데 최종 500회를 모두 수렴한 설정('
            + ', '.join(f'{esc(short[p])} {esc(v[2])}' for p, v in picks.items())
            + ')의 최종 500회 중앙값입니다. 각 실패 유형의 근거는 03번에 있습니다.</p></section>')


def proposal_section():
    return ('<section id="sum-proposal" aria-labelledby="sum-proposal-title"><h2 id="sum-proposal-title">제안 · 중간 거리 이웃을 빼는 규칙 (k-NN + k-Farthest)</h2>'
            '<p>가까운 이웃 몇 명과 먼 이웃 몇 명을 함께 고르고, 그 사이의 중간 거리 이웃을 빼는 규칙입니다.</p><ul class="sum-items">'
            '<li><b>가까운 이웃:</b> 방향 맞추기와 밀어내기를 맡습니다. k-NN이 정렬을 빨리 하는 이유이고, k-Farthest가 겹치는 이유(가까운 이웃을 뺌)를 막습니다.</li>'
            '<li><b>먼 이웃:</b> 응집을 맡습니다. k-NN 실패의 낙오 개체는 대부분의 무리 개체에게 가장 먼 개체라서, 먼 이웃을 고르면 무리 쪽에서 낙오 개체를 보게 됩니다. '
            '무리의 절반이 낙오 개체를 고르게 한 개입 실험에서 실패가 모두 풀렸습니다.</li>'
            '<li><b>주의:</b> 먼 이웃 비중이 크면 k-Farthest처럼 정렬이 늦어질 수 있어, 가까운 이웃과 먼 이웃의 개수 비율이 핵심 파라미터가 됩니다.</li></ul>'
            '<p class="hint">아직 시뮬레이션으로 확인하지 않은 아이디어입니다.</p></section>')


STYLE = '''<style>
.sum-overview table{width:100%;border-collapse:collapse}.sum-overview th,.sum-overview td{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid var(--line);font-size:14.5px;line-height:1.65}.sum-overview tbody th{white-space:nowrap;font-weight:750;width:1%}.sum-overview tbody th a{color:inherit;text-decoration:none;border-bottom:1px dotted currentColor}@media (max-width:640px){.sum-overview tbody th{white-space:normal}}.sum-thesis{font-size:19px;font-weight:750;line-height:1.6;margin:10px 0 8px}.sum-thesis-body{font-size:15px;line-height:1.85;margin:0 0 8px}.sum-cards{display:grid;gap:14px}.sum-card{background:#fff;border:1px solid var(--line);border-radius:3px;padding:14px 18px}
.sum-card h3{margin:0 0 6px;font-size:19px}.sum-items{margin:6px 0 4px;padding-left:22px}.sum-items li{margin:7px 0;font-size:14.5px;line-height:1.7}
.sum-table{max-height:none;margin:8px 0}.sum-table td,.sum-table th{font-size:13px;padding:3px 10px}.sum-table .fc-row td{font-weight:700;background:#f2f6f3}
</style>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['figures', 'manifest'], required=True)
    args = parser.parse_args()
    {'figures': stage_figures, 'manifest': stage_manifest}[args.stage]()


if __name__ == '__main__':
    main()
