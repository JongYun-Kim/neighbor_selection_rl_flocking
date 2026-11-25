"""Report sections built from the episode-level weakness evidence.

Section 05 explains the failure and delay mechanisms that several rules share;
section 06 lists each rule's weaknesses with a statistic and a trajectory
example. All numbers come from weakness_evidence_20261119/data (stats.json,
examples.json), whose files are hash-checked against MANIFEST.json, and every
sentence that depends on a number is guarded by an assertion.
"""
import base64
import hashlib
import html
import json
from pathlib import Path

from eval.heuristic_report_names import FAMILY, FAMILY_TITLE, FULL, SHORT

esc = html.escape
EVIDENCE = 'weakness_evidence_20261119'
SPREAD = 'random_spread_20261119'
SNAPSHOT = 'straggler_snapshot_20261119'
VORTEX = 'mti_vortex_20261119'
CASES = 'case_snapshots_20261120'
FIGURE_CAPTIONS = {
    'fig_trailing': '후미 일렬 낙오. 왼쪽: k-NN k=15 seed 1546의 0–120 s 궤적(빨강이 떨어진 개체). 가운데: 그 개체의 무리 중심 기준 위치와 가장 가까운 개체까지 거리. 오른쪽: 재시뮬레이션한 실패 전부에서 600 s 시점 떨어진 개체의 위치(무리 진행 방향이 위쪽).',
    'fig_tail': '같은 초기조건 500개에서 시간별 누적 수렴 비율. 실패한 실행은 끝까지 수렴하지 않은 것으로 셉니다. 오른쪽은 빠른 쪽(10–40 s) 확대.',
    'fig_residual': '각 방법의 04번 성공률 우선 설정을 같은 40개 초기조건(seed 1500–1539)에서 다시 실행해, 평균 |u|의 중앙값을 한 그래프에 겹쳤습니다(로그 축). 색은 계열, 선 모양은 같은 계열 안의 방법, 점은 그 방법의 수렴 시점 중앙값입니다. 오른쪽 이름 옆 값은 마지막 100 s 평균 |u|이고, 500–600 s 선택 변화율은 아래 표에 있습니다.',
    'fig_random_spread_bars': 'Random p=0.97(위)과 무작위성이 없는 Metric Distance R=191(아래)의 초기조건별 FC 대비 수렴 시간 차이. 막대 하나가 초기조건 하나이고 차이 순으로 정렬했습니다.',
    'fig_random_spread_paths': 'seed 1915(느린 예)와 seed 1547(빠른 예)에서 FC와 Random p=0.97의 궤적(각 실행의 수렴 + 10 s까지), 연결된 가장 큰 무리의 크기, 정렬도.',
    'fig_random_spread_repeats': '같은 초기조건에서 Random p=0.97의 무작위 추첨만 바꿔 20번 다시 실행한 수렴 시간. 빨간 마름모는 최종 평가에 쓰인 추첨, 세로 막대는 FC.',
    'fig_knn_fail_snapshot': 'k-NN k=15 실패 seed 1546. 위: 처음부터 떨어진 뒤 25 s까지의 궤적(빨강 = 떨어진 개체, 점 = 10 s 간격, 끝의 화살표 = 진행 방향). 가운데: 같은 초기조건의 FC 수렴 시점과 k-NN의 떨어진 직후·300 s·600 s 배치(나머지 개체의 중심이 원점, 위쪽이 진행 방향, 빨간 점선 원 = 낙오 개체 둘레 r0 = 60 m, 주황 화살표 = 낙오 개체를 고른 무리 개체). 아래: 낙오 개체의 거리 변화.',
    'fig_straggler_snapshot': 'k-NN k=15 seed 1528 (성공으로 집계). 위: 처음부터 떨어진 뒤 25 s까지의 궤적. 가운데: 같은 초기조건의 FC 수렴 시점, k-NN의 낙오 중·수렴 판정 시점·600 s 배치(나머지 개체의 중심이 원점, 위쪽이 진행 방향, 빨간 점선 원 = 낙오 개체 둘레 r0 = 60 m, 주황 화살표 = 낙오 개체를 고른 무리 개체, 회색 선 = r0 안의 개체 쌍). 아래: 낙오 개체의 거리 변화.',
    'fig_distance': 'Metric Distance R=100 m, seed 1502의 0–150 s 궤적. 빨강은 무리에서 떨어진 개체, ×는 그 개체가 반경 100 m 안에 아무도 없어 이웃이 0명이 된 지점입니다. 그 뒤로는 u=0이라 초기 방향 그대로 직진해 멀어집니다.',
    'fig_farthest': 'k-Farthest. 왼쪽·가운데: k=12 seed 1560(실패)의 540–600 s 궤적과 정렬도·회전 정도·선회량. 오른쪽: k=18 seed 1542의 600 s 배치(빨간 고리 = 1 m 안에 붙은 두 대, 주황 고리 = 1–5 m 안의 두 대; 1 m 안의 두 대는 이 축척에서 한 점으로 겹쳐 보입니다).',
    'fig_farthest_align': 'k-Farthest k=12 seed 1672(수렴 시간이 중앙값에 가까운 성공)만 그린 그림. 위: 모두 연결된 시점·중간·수렴 판정 시점의 배치(화살표 = 진행 방향, 회색 선 = r0 안의 개체 쌍). 가운데: 수렴 조건(거리·공간 안정·정렬)이 매 순간 충족됐는지. 아래: 정렬도 φ와 회전 정도.',
    'fig_voronoi_boundary': '왼쪽 두 칸: 같은 초기조건(seed 1769)에서 600 s의 FC와 Voronoi(같은 축척, 주황 = 가장 가까운 두 대). 셋째 칸: Voronoi 실패 seed 1808의 600 s(빨간 점선 원 = 떨어진 개체 둘레 r0 = 60 m, 선 = 서로 고른 쌍). 오른쪽: 같은 속도로 나란히 날 때 ACS 결합항의 거리 성분, 60 m에서 0이 되고 연결 판정도 60 m 이하만 연결로 셉니다.',
    'fig_voronoi': 'Voronoi. 왼쪽: 중앙값 성공 seed 1769의 0–190 s 궤적. 가운데: 떨어진 개체가 있는 실패의 600 s 시점 간격. 오른쪽: r0 연결이 100상태 유지되기까지 걸린 시간(FC 대 Voronoi).',
    'fig_mti': 'MTI k=18, R=190. 왼쪽: seed 1815의 30–80 s 궤적. 가운데: 회전 정도·정렬도와 MET 모드 개체 수(같은 초기조건의 FC 정렬도 점선). 오른쪽: 에피소드별 처음 60 s 회전 정도와 MTI 수렴 시간(500회).',
    'fig_mti_switch': 'MTI k=18, R=190의 모드 전환. 위: 전환 횟수와 수렴 시간이 중앙값에 가장 가까운 seed 1671에서 개체 20대의 모드(주황 = MET, 회색 = TOP, 점선 = 수렴 판정). 아래 왼쪽: 파란 상자 구간을 제어 스텝(0.1 s) 단위로 확대. 아래 가운데: 표본 초기조건(seed 1500–1539와 위 예시)에서 수렴 판정 시점 기준 개체당 초당 전환 횟수. 아래 오른쪽: 최종 500회의 수렴 전 개체당 초당 전환 횟수.',
    'fig_mti_vortex_pairs': '같은 초기조건 500개에서 처음 150 s 안의 최대 회전 정도(10 s 평균): 가로 FC, 세로 MTI k=18, R=190. 빨강은 MTI에서만 소용돌이(≥ 0.5)가 생기고 FC는 0.3 미만인 초기조건, 파랑은 그 반대입니다.',
    'fig_mti_vortex_examples': '위: MTI에서만 소용돌이가 생긴 seed 1815. 아래: FC에서만 소용돌이가 생긴 seed 1581. 왼쪽 두 칸은 소용돌이가 가장 클 때 전후 40 s의 FC·MTI 궤적, 오른쪽은 회전 정도·정렬도와 MTI의 MET 모드 비율.',
    'fig_mti_vortex_counts': '왼쪽: 같은 초기조건 500개 가운데 소용돌이(10 s 평균 회전 정도 0.5 이상)가 생긴 초기조건 수와 그 소용돌이가 이어진 길이. 오른쪽: 한쪽에서만 소용돌이가 생긴 초기조건에서 FC와 MTI의 수렴 시간(막대 = 중앙값).',
    'fig_mst': 'MST k=19, C=300. 왼쪽: seed 1828의 0–350 s 궤적. 가운데: r0 연결 성분 수와 집중 중인 개체 수. 오른쪽: 에피소드별 집중 진입 횟수와 MST 수렴 시간(500회).',
    'fig_single': '1명 선택 규칙과 MTI 기본값. 위: Gazing Preference·Visual Attention(540–600 s)과 Active Search(0–300 s) 궤적(seed 1500). 아래 왼쪽: MTI 기본값의 이웃 수와 정렬도. 아래 가운데·오른쪽: 기본 설정 250회의 최대 선회 비율과 회전 정도.',
}


FIG_LABEL = {'fig_trailing': '그림 5.1', 'fig_tail': '그림 5.2', 'fig_residual': '그림 5.3',
             'fig_random_spread_bars': '그림 6.1', 'fig_random_spread_paths': '그림 6.2', 'fig_random_spread_repeats': '그림 6.3',
             'fig_distance': '그림 6.4', 'fig_knn_fail_snapshot': '그림 6.5', 'fig_straggler_snapshot': '그림 6.6', 'fig_farthest': '그림 6.7',
             'fig_farthest_align': '그림 6.8', 'fig_voronoi': '그림 6.9', 'fig_voronoi_boundary': '그림 6.10', 'fig_mti': '그림 6.11', 'fig_mti_switch': '그림 6.12',
             'fig_mti_vortex_pairs': '그림 6.13', 'fig_mti_vortex_examples': '그림 6.14', 'fig_mti_vortex_counts': '그림 6.15', 'fig_mst': '그림 6.16',
             'fig_single': '그림 6.17'}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checked(folder, code_name):
    """Every output listed in the folder's MANIFEST is unchanged and was produced by the current code."""
    manifest = json.loads((folder / 'MANIFEST.json').read_text())
    for name, digest in manifest['files'].items():
        assert _sha(folder / name) == digest, f'evidence file changed: {folder.name}/{name}'
    code = Path(__file__).resolve().parent / code_name
    assert _sha(code) == manifest['code_sha256'], f'{code_name} changed since its outputs were produced'
    return manifest


def load_evidence(root):
    folder = root / EVIDENCE
    manifest = _checked(folder, 'heuristic_weakness_evidence.py')
    figures = {name.split('/')[-1][:-4]: (folder / name).read_bytes() for name in manifest['files'] if name.endswith('.png')}
    spread, snap, vortex = root / SPREAD, root / SNAPSHOT, root / VORTEX
    spread_manifest = _checked(spread, 'heuristic_random_spread.py')
    snap_manifest = _checked(snap, 'heuristic_straggler_snapshot.py')
    vortex_manifest = _checked(vortex, 'heuristic_mti_vortex.py')
    cases = root / CASES
    cases_manifest = _checked(cases, 'heuristic_case_snapshots.py')
    for where, m in ((spread, spread_manifest), (snap, snap_manifest), (vortex, vortex_manifest), (cases, cases_manifest)):
        figures.update({name[:-4]: (where / name).read_bytes() for name in m['files'] if name.endswith('.png')})
    return dict(folder=folder, manifest=manifest, stats=json.loads((folder / 'data/stats.json').read_text()),
                examples=json.loads((folder / 'data/examples.json').read_text()), figures=figures,
                spread=dict(summary=spread_manifest['summary'], examples=json.loads((spread / 'examples.json').read_text()),
                            repeats=json.loads((spread / 'repeats.json').read_text())),
                snapshot=json.loads((snap / 'snapshot.json').read_text()),
                vortex=dict(summary=vortex_manifest['summary'], examples=vortex_manifest['examples'], details=vortex_manifest['example_details']),
                cases=dict(stats=json.loads((cases / 'case_stats.json').read_text()), snap=json.loads((cases / 'snapshots.json').read_text())))


# ----------------------------------------------------------------------------- formatting

def f1(x):
    return f'{x:.1f}'


def pct(x):
    return f'{x * 100:.0f}%'


def sgn(x, d=1):
    return f'{x:+.{d}f}'


def sci(x):
    if x == 0:
        return '0'
    m, e = f'{x:.1e}'.split('e')
    return f'{m}×10<sup>{int(e)}</sup>'


def times(x):
    import math
    return f'약 10<sup>{round(math.log10(x))}</sup>배' if x >= 1000 else f'{x:.1f}배'


def figure(ev, key):
    data = base64.b64encode(ev['figures'][key]).decode()
    return (f'<figure class="evidence-figure" id="{key}"><img alt="{esc(FIGURE_CAPTIONS[key])}" src="data:image/png;base64,{data}">'
            f'<figcaption><b>{FIG_LABEL[key]}</b> · {esc(FIGURE_CAPTIONS[key])}</figcaption></figure>')


def figref(key, label=None):
    return f'<a class="figref" href="#{key}">{esc(FIG_LABEL.get(key) or label)}</a>'


def table(head, rows, cls='wide-table'):
    return (f'<div class="{cls}"><table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows) + '</tbody></table></div>')


# ----------------------------------------------------------------------------- facts shared with the summary and claims

KNN = 'nearest_15'            # the validation-selected k (section 04), the report's main k-NN result
TAIL_ROWS = (('fc', 'FC'), ('nearest_15', 'k-NN k=15 · Highest Degree β=15'), ('mti_k18_r190', 'MTI k=18, R=190'), ('mfnn_89', 'MFNN 88구역'),
             ('farthest_18', 'k-Farthest k=18'), ('random_0p97', 'Random p=0.97'), ('distance_191p0', 'Metric Distance R=191'),
             ('mst_k19_c300', 'MST k=19, C=300'), ('voronoi', 'Voronoi'))
PV_LABEL = {'fc': 'FC', 'random_0p97': 'Random p=0.97', 'random_0p5': 'Random p=0.5', 'distance_191p0': 'Metric Distance R=191',
            'nearest_8': 'k-NN k=8', 'nearest_11': 'k-NN k=11', 'nearest_15': 'k-NN k=15 · Highest Degree β=15', 'farthest_18': 'k-Farthest k=18',
            'farthest_12': 'k-Farthest k=12', 'voronoi': 'Voronoi', 'mfnn_89': 'MFNN 88구역', 'mfnn_13': 'MFNN 12구역',
            'mti_k18_r190': 'MTI k=18, R=190', 'mst_k19_c300': 'MST k=19, C=300'}


def qcell(v, ref=None):
    if v is None:
        return '600+'
    text = f'{v:.1f}'
    return text + (f'<small>{sgn(v - ref)}</small>' if ref is not None else '')


def facts(ev):
    st = ev['stats']
    A = st['arms']
    knn = st['traj'][KNN]['straggler']
    mti17 = st['traj']['mti_k17_r120']['straggler']
    assert knn['behind_share'] == 1.0 and knn['single'] >= 0.7 * knn['n'] and knn['small_to_big_median'] == 15
    assert knn['picked_back'] > knn['n'] / 2 and knn['big_to_small_median'] <= 3 and mti17['behind_share'] >= 0.9
    iv = st['interventions']
    M, n = iv['modes'], iv['n_failures']
    assert n == 500 - A[KNN]['n_success'] and M['none']['one_group_end'] == 0 and M['strag_all']['one_group_end'] <= 1
    assert M['flock_all']['one_group_end'] >= n - 1 and M['fc']['one_group_end'] >= n - 1
    assert iv['fc_displaced']['one_group_end'] == iv['fc_displaced']['n']
    q = {a: A[a]['quantiles_all'] for a, _ in TAIL_ROWS}
    assert all(v[0] >= q['fc'][0] - 0.5 and v[1] >= q['fc'][1] - 0.5 for v in q.values())      # no rule is faster at the fast end
    assert q[KNN][2] < q['fc'][2] and q[KNN][3] < q['fc'][3] and q[KNN][4] > q['fc'][4]          # k-NN: faster middle, worse last 10 %
    assert q['mti_k18_r190'][2] >= q['fc'][2] - 1 and q['mti_k18_r190'][4] < q['fc'][4]
    tn = st['tercile_null'][KNN]
    assert all(abs(o - m) < 5 for o, m in zip(tn['observed'], tn['shuffled_mean']))
    fc_u = A['fc']['u_late']
    never = {a: A[a]['u_late'] for a in ('random_0p97', 'random_0p5', 'mfnn_89', 'mfnn_13', KNN)}
    assert all(v > 1e4 * fc_u for v in never.values())
    pv = st['post_verdict']
    assert pv['random_0p97']['lost_any'] <= 5 and pv['mfnn_13']['lost_any'] > 250
    vx = ev['vortex']['summary']
    assert vx['fc_vortex'] > vx['mti_vortex'] and vx['only_fc'] > vx['only_mti'] and vx['fc_vortex_20s'] > vx['mti_vortex_20s']
    return dict(knn=knn, mti17=mti17, iv=iv, q=q, tn=tn, fc_u=fc_u, never=never, pv=pv, res=st['residual'], vortex=vx,
                rho=A[KNN]['rho_with_fc'], knn_churn=st['residual'][KNN]['churn_late'])


# ----------------------------------------------------------------------------- 05 mechanisms

def mechanisms_section(ev, ctx):
    st, ex = ev['stats'], ev['examples']
    T, A = st['traj'], st['arms']
    w = facts(ev)
    kt = ex['knn_trail']
    assert kt['k'] == 15 and abs(max(kt['gap_at']) - min(kt['gap_at'])) < 10 and kt['picks_flock_late'] == 15
    rows = []
    for arm, label in (('nearest_8', 'k-NN k=8'), (KNN, 'k-NN k=15 · Highest Degree β=15'),
                       ('mti_k17_r120', 'MTI k=17, R=120'), ('voronoi', 'Voronoi'), ('distance_100p0', 'Metric Distance R=100')):
        s = T[arm]['straggler']
        total = A[arm]['n_success']
        rows.append([esc(label), f'{500 - total}회 (재시뮬레이션 {T[arm]["n_failed"]})', f'{s["single"]}/{s["n"]}',
                     f'{f1(s["split_time_median"])} s', f'{f1(s["along_median"])} / {f1(s["cross_median"])} m', pct(s['behind_share']),
                     f1(s['small_to_big_median']), f1(s['big_to_small_median']), f'{f1(s["gap_median"])} m'])
    trailing = table(['설정', '실패', '1대 낙오', '분리 시각<br><small>중앙값</small>', '600 s 위치<br><small>진행 / 옆 (중앙값)</small>',
                      '바로 뒤<br><small>|진행|&gt;|옆| 이면서 뒤</small>', '낙오 → 무리<br><small>개체당 선택 수</small>', '무리 → 낙오<br><small>선택 수 합</small>',
                      '무리와 최소 거리'], rows)
    knn, iv = w['knn'], w['iv']
    M, n = iv['modes'], iv['n_failures']
    names = {'none': '바꾸지 않음 (대조)', 'strag_all': '낙오 개체만 무리 전원을 고름', 'half': '무리의 절반이 낙오 개체를 추가로 고름',
             'flock_all': '무리 전원이 낙오 개체를 추가로 고름', 'fc': '모두 FC로 전환'}
    iv_rows = [[esc(label), f'{M[m]["one_group_end"]}/{M[m]["n"]}',
                '—' if M[m]['rejoin_median_s'] is None else f'{M[m]["rejoin_median_s"]:.0f} s <small>(최대 {M[m]["rejoin_max_s"]:.0f} s)</small>',
                f'{M[m]["flock_selects_strag_median"]:.1f}', f'{M[m]["strag_selects_flock_median"]:.1f}',
                f'{M[m]["flock_speed_first20s_median"]:.2f} m/s', f'{M[m]["phi_min_median"]:.2f}'] for m, label in names.items()]
    intervention = table(['300 s부터 바꾼 선택', '600 s에 한 무리', 'r0 안으로 들어오기까지<br><small>바꾼 뒤, 중앙값</small>',
                          '무리 → 낙오<br><small>낙오 개체당 선택 수</small>', '낙오 → 무리<br><small>개체당 선택 수</small>',
                          '무리 중심 속력<br><small>바꾼 뒤 20 s 평균</small>', '최소 정렬도<br><small>바꾼 뒤</small>'], iv_rows)
    fd, rs, pv15 = iv['fc_displaced'], iv['resplit'], w['pv'][KNN]
    assert len(rs) == pv15['end_split'] and all(r['gap_at_detect'] <= 60 for r in rs)
    q, fcq = w['q'], w['q']['fc']
    tail_rows = [[esc(label), f'{A[arm]["n_success"]}/500'] + [qcell(v, None if arm == 'fc' or fcq[i] is None or v is None else fcq[i]) for i, v in enumerate(q[arm])]
                 + ['—' if arm == 'fc' else f'{A[arm]["rho_with_fc"]:.2f}'] for arm, label in TAIL_ROWS]
    tail = table(['설정', '성공', '10%', '25%', '50%', '75%', '90%', 'FC와 순위 상관 ρ<br><small>같은 초기조건</small>'], tail_rows)
    tn = w['tn']
    res, fc_u, pv = w['res'], A['fc']['u_late'], w['pv']
    fc_u2 = A['fc']['post_onset_mean_u2']['median']
    res_rows = []
    for arm, r in res.items():
        u2 = A.get(arm, {}).get('post_onset_mean_u2')
        res_rows.append([esc(r['label']), f'{r["n_success"]}/{r["n"]}', '—' if not u2 else f'{u2["median"] / fc_u2:.1f}배',
                         sci(r['absu_late']) + ' rad/s', f'{r["churn_late"] * 100:.2f}%'])
    residual = table(['설정 <small>(04번 성공률 우선)</small>', '수렴<br><small>40개 표본</small>', '수렴 뒤 평균 u²<br><small>FC 대비, 500회</small>',
                      '마지막 100 s 평균 |u|<br><small>40개 표본 중앙값</small>', '500–600 s 선택 변화<br><small>스텝당</small>'], res_rows)
    pv_rows = [[esc(PV_LABEL[a]), f'{v["success"]}', str(v['lost_conn']), str(v['lost_phi']), str(v['end_split']), str(v['end_not_converged'])]
               for a, v in pv.items()]
    post = table(['설정', '성공', '판정 뒤 r0 연결이<br>한 번이라도 끊김', '판정 뒤 정렬도가<br>0.98 아래로', '600 s에<br>갈라진 채 끝남',
                  '600 s에 수렴 상태 아님'], pv_rows)
    safe_rows = []
    for arm, label in (('fc', 'FC'), (KNN, 'k-NN k=15'), ('random_0p5', 'Random p=0.5'), ('farthest_18', 'k-Farthest k=18'),
                       ('farthest_12', 'k-Farthest k=12'), ('voronoi', 'Voronoi'), ('mst_k19_c300', 'MST k=19, C=300'), ('gazing', 'Gazing Preference (기본)'),
                       ('visual', 'Visual Attention (기본)')):
        a = A[arm]
        after = a.get('min_pair_after_onset_m')
        sat = T.get(arm, {}).get('sat_early')
        safe_rows.append([esc(label), '—' if not after else f'{after["median"]:.2f} m <small>(하위 5% {after["p5"]:.2f})</small>',
                          f'{a["min_pair_full_m"]["p5"] * 100:.1f} cm', '—' if not sat else pct(sat['median'])])
    safety = table(['설정', '수렴 뒤 최소 간격<br><small>중앙값</small>', '전체 실행 최소 간격<br><small>하위 5%</small>', '처음 60 s 최대 선회 비율<br><small>재시뮬레이션 표본</small>'], safe_rows)
    auc_rows = []
    for arm, label in (('nearest_8', 'k-NN k=8'), ('nearest_11', 'k-NN k=11'), (KNN, 'k-NN k=15'),
                       ('voronoi', 'Voronoi'), ('farthest_12', 'k-Farthest k=12'), ('mti_k17_r120', 'MTI k=17, R=120'), ('distance_100p0', 'Metric Distance R=100'), ('distance_90p0', 'Metric Distance R=90')):
        auc = A[arm]['initial_auc']
        auc_rows.append([esc(label), str(500 - A[arm]['n_success'])] + [f'{auc[k]["auc"]:.2f}<small>p={auc[k]["p"]:.2g}</small>' for k in ('iso', 'outlier', 'spread', 'phi0')])
    auc = table(['설정', '실패', '가장 고립된 개체의<br>최근접 거리', '중심에서 가장 먼 개체', '평균 퍼짐', '초기 정렬도'], auc_rows)
    ov = st['overlap']
    r97, m89, m13 = pv['random_0p97'], pv['mfnn_89'], pv['mfnn_13']
    return f'''<section id="mechanisms" aria-labelledby="mechanisms-title"><h2 id="mechanisms-title">05 · 실패와 지연의 메커니즘</h2>
<p>최종 500회 결과의 차이가 어디서 오는지 보려고, 저장된 500회 시계열을 다시 분석하고 실패 에피소드 전부와 비교 표본({ev["manifest"]["resim_jobs"]:,}회)을 같은 실행기로 다시 시뮬레이션했습니다(저장된 궤적과 비트 단위로 같음). k-NN은 04번에서 검증으로 고른 k=15를 주 결과로 씁니다. 아래 다섯 현상이 여러 규칙에 공통으로 나타납니다.</p>
<h3 id="mech-trailing">5.1 후미 일렬 낙오: 무리가 고르지 않는 바로 뒤의 개체는 돌아오지 못한다</h3>
<p>k-NN k=15 실패 {knn["n"]}회 가운데 {knn["single"]}회가 한 대 낙오였고 나머지는 두세 대가 함께 떨어졌습니다. 분리는 중앙값 {f1(knn["split_time_median"])} s(상위 10% {f1(knn["split_time_p90"])} s)에 일어났습니다. 600 s 시점 낙오 개체는 무리 중심에서 진행 방향으로 {f1(knn["along_median"])} m, 옆으로 {f1(knn["cross_median"])} m에 있었고 {pct(knn["behind_share"])}가 바로 뒤였습니다. 낙오 개체는 무리 15명을 계속 골랐지만({knn["selects_all_k"]}회), 무리 19명 가운데 낙오 개체를 고른 수는 합쳐서 중앙값 {knn["big_to_small_median"]:.0f}명이었습니다.</p>
<p>누가 누구를 골라야 돌아오는지 직접 확인하려고, 실패 {n}회를 300 s까지 그대로 돌린 뒤 선택만 바꿔 600 s까지 이어 돌렸습니다.</p>
{intervention}
<p>낙오 개체가 무리 전원을 골라도 돌아오지 못했습니다({M["strag_all"]["one_group_end"]}/{n}). 무리가 거의 정면에 있어 결합항의 좌우 성분이 상쇄되고, 속력이 일정해 따라잡을 수도 없기 때문입니다. 반대로 무리 쪽에서 낙오 개체를 고르게 하면 절반만 골라도 {M["half"]["one_group_end"]}/{n}, 전원이 고르면 {M["flock_all"]["one_group_end"]}/{n}회 합류했습니다. 낙오 개체를 고른 무리 개체는 옆 방향 결합 성분으로 돌아서고, 그동안 무리 중심 속력이 20 s 평균 {M["flock_all"]["flock_speed_first20s_median"]:.2f} m/s(최저 {M["flock_all"]["flock_speed_first20s_min"]:.2f} m/s)로 줄어 낙오 개체가 따라붙습니다. 모두 FC로 바꿔도 {M["fc"]["one_group_end"]}/{n}회 합류했습니다.
FC에서도 이 배치가 평형이 아닌지 보려고, 수렴한 FC 무리 3개에서 가장 뒤의 개체를 나머지 19대의 중심 뒤 100·150·250 m(옆 0 또는 15 m, 같은 방향)로 옮겨 FC로 600 s 돌렸더니 {fd["one_group_end"]}/{fd["n"]}회 모두 합류했습니다(가장 가까운 개체까지 {fd["gap_start"][0]:.0f}–{fd["gap_start"][1]:.0f} m → {fd["gap_end"][0]:.0f}–{fd["gap_end"][1]:.0f} m).</p>
<p>정리하면 원고의 설명(“그 개체를 향해 아무도 조향하지 않는다”)은 대체로 맞습니다. 정확히는 “거의 아무도”입니다. {knn["picked_back"]}/{knn["n"]}회에서는 1명 이상이 골랐지만 그 수가 중앙값 {knn["big_to_small_median"]:.0f}명이라 부족했고, 낙오 개체 쪽의 선택은 소용이 없습니다.
예: seed {kt["seed"]}에서는 {f1(kt["split_s"])} s에 떨어진 한 대가 600 s까지 무리 뒤 {abs(kt["along"]):.0f} m, 옆 {abs(kt["cross"]):.0f} m를 유지했고, 가장 가까운 개체까지 거리는 100·200·300·600 s에 {", ".join(f"{g:.0f}" for g in kt["gap_at"])} m였습니다. 마지막 100 s 동안 그 개체는 무리 {kt["picks_flock_late"]:.0f}명을 골랐고, 무리에서 그 개체를 고른 수는 평균 {kt["picked_by_flock_late"]:.1f}명이었습니다.</p>
{figure(ev, "fig_trailing")}
{trailing}
<p>같은 배치가 성공으로 집계되기도 합니다. 연결 판정은 가장 가까운 개체까지 60 m 안이면 연결로 보기 때문입니다. k=15 성공 {pv15["success"]}회 가운데 {pv15["lost_conn"]}회는 수렴 판정 뒤 r0 연결이 한 번 이상 끊겼고, {pv15["end_split"]}회는 600 s에 갈라진 채 끝났습니다. 이 {len(rs)}회는 판정 순간 낙오 개체와 무리 사이 거리가 {min(r["gap_at_detect"] for r in rs):.1f}–{max(r["gap_at_detect"] for r in rs):.1f} m로 r0 바로 안쪽이었습니다(06번 k-NN, {figref("fig_straggler_snapshot")}).</p>
<p class="hint">Voronoi의 실패는 성격이 다릅니다. 떨어진 개체가 무리 4명을 고르고 4명에게 선택되는 결합 상태로 r0 바로 바깥(중앙값 {f1(T["voronoi"]["straggler"]["gap_median"])} m)에 멈춥니다. Metric Distance의 실패는 {pct(T["distance_100p0"]["straggler"]["no_coupling_share"])}가 무리와 선택이 양방향 모두 0인 이탈입니다.</p>
<h3 id="mech-tail">5.2 빠른 실행은 FC보다 빨라지지 않는다: 이득은 가운데와 느린 쪽에서만 난다</h3>
<p>수렴 시간 분포를 같은 분위끼리 비교하면(실패는 600 s 안에 수렴하지 못한 것으로 셈), 10%·25% 분위에서 FC보다 0.5 s 넘게 빠른 휴리스틱은 하나도 없습니다. 이득이 있는 규칙도 그 이득은 가운데나 느린 쪽에서만 납니다. k-NN k=15는 10% 분위가 {f1(q[KNN][0])} s(FC {f1(fcq[0])} s), 중앙값이 {f1(q[KNN][2])} s(FC {f1(fcq[2])} s), 75% 분위가 {f1(q[KNN][3])} s(FC {f1(fcq[3])} s)로 가운데에서 빠르지만, 90% 분위는 {f1(q[KNN][4])} s(FC {f1(fcq[4])} s)입니다. 실패({(500 - A[KNN]["n_success"]) / 5:.1f}%)와 판정까지 수백 초 걸린 성공이 맨 끝을 차지하기 때문입니다. 무실패 규칙 가운데 MTI k=18, R=190은 75%·90% 분위에서만 빠르고({f1(q["mti_k18_r190"][3])} / {f1(q["mti_k18_r190"][4])} s, FC {f1(fcq[3])} / {f1(fcq[4])} s), MFNN 88구역은 10–50% 분위에서 오히려 느립니다. 중앙값 하나로는 이 차이가 드러나지 않습니다.</p>
{figure(ev, "fig_tail")}
{tail}
<p class="hint">분위는 같은 초기조건 500개 전체(실패 포함)에서 관측값 하나를 고르는 방식(inverted CDF)으로 구했기 때문에, FC 중앙값이 다른 표의 31.8 s(보간 중앙값)와 0.1 s 다릅니다. 작은 글씨는 FC 대비 차이이고, “600+”는 그 분위가 실패에 걸린 경우입니다. 같은 초기조건에서 규칙의 수렴 시간과 FC 수렴 시간의 순위 상관이 k-NN k=15는 ρ={w["rho"]:.2f}로 낮아, 어느 초기조건이 느린지는 규칙마다 다릅니다.</p>
<p class="hint">이전 판의 “쉬운 초기조건에서는 FC보다 느리다”는 초기조건을 FC 자신의 수렴 시간으로 셋으로 나눈 분석이었고, 이 분할에는 평균으로의 회귀가 섞입니다. k-NN k=15의 시간을 초기조건끼리 무작위로 섞어 초기조건과의 연결을 끊어도(2,000번) 같은 분할에서 FC 대비 차이가 {" / ".join(sgn(x) for x in tn["shuffled_mean"])} s로 나와, 실제 값 {" / ".join(sgn(x) for x in tn["observed"])} s와 구분되지 않습니다. 그래서 초기조건별 분류는 뺐습니다.</p>
<h3 id="mech-residual">5.3 수렴 판정 뒤에도 조향을 멈추지 않는다</h3>
<p>이 조향은 원고 지표에 들어가지 않습니다. 수렴 시간은 판정 창이 시작된 시점이고, E1·E2는 그 시점까지만 더하며, 성공은 600 s 안에 판정이 한 번 나면 됩니다. 판정 뒤 무리를 깨뜨리지도 않습니다. Random p=0.97은 성공 {r97["success"]}회 가운데 판정 뒤 연결이나 정렬이 한 번이라도 깨진 실행이 {r97["lost_any"]}회, MFNN 88구역은 {m89["lost_any"]}회입니다. 예외는 MFNN 12구역({m13["lost_any"]}/{m13["success"]}회, 600 s에 수렴 상태가 아닌 실행 {m13["end_not_converged"]}회)뿐입니다. 따라서 남는 조향은 실제 운용의 에너지와 안전 문제이고, 원고의 네 지표와는 무관합니다.</p>
<p>FC는 수렴 뒤 선회량이 계속 줄어 마지막 100 s 평균 |u|가 {sci(fc_u)} rad/s입니다. 매 스텝 선택을 다시 뽑거나(Random) 진행 방향 기준 구역으로 고르면(MFNN) 선택 집합이 끝까지 바뀌고, 그만큼 조향이 남습니다. 1명만 고르는 지각·주의 계열은 수렴하지 못한 채 최대 선회에 가깝게 돕니다. k-NN은 선택이 거의 바뀌지 않는데도(스텝당 {w["knn_churn"] * 100:.3f}%) 조향이 남는데, 이는 비대칭 연결 때문입니다.</p>
{figure(ev, "fig_residual")}
{residual}
<p>판정 뒤 연결이나 정렬이 깨진 실행은 남는 조향이 큰 방법이 아니라, 낙오 개체가 r0 경계에 걸친 채 판정된 방법(k-NN, Voronoi)에 몰려 있습니다.</p>
{post}
<h3 id="mech-safety">5.4 근접·겹침과 최대 선회</h3>
<p>충돌 회피가 없는 모델이라 모든 방법이 과도기에 1 m 안으로 들어가지만(원고와 같음), 가장 가까운 이웃을 빼는 규칙과 1명만 보는 규칙은 수렴 뒤에도 수 cm까지 붙습니다.</p>
{safety}
<h3 id="mech-predict">5.5 실패는 초기 배치로 예측되지 않는다</h3>
<p>실패한 초기조건과 성공한 초기조건의 배치 지표를 비교한 AUC(0.5 = 구분 불가)가 대부분 0.4–0.6입니다. 고정 k끼리도 실패 seed가 거의 겹치지 않아(최대 Jaccard {ov["knn_max_jaccard"]:.2f}), k=8/11/15 중 하나라도 실패한 초기조건은 {ov["knn_any"]}개인데 셋 모두 실패한 초기조건은 {ov["knn_all"]}개입니다. 어떤 k를 골라도 다른 5–10%에서 실패합니다.</p>
{auc}
<p class="hint">AUC: 실패한 초기조건이 성공한 초기조건보다 그 지표가 클 확률(Mann–Whitney). p는 보정 전 값입니다.</p></section>'''


# ----------------------------------------------------------------------------- 06 per-rule weaknesses

def _item(title, body):
    return f'<li><b>{esc(title)}</b> {body}</li>'


def rules_section(ev, ctx, mti_detail_html):
    st, ex = ev['stats'], ev['examples']
    A, T, X = st['arms'], st['traj'], st['extra']
    fc = A['fc']
    out = []

    def card(policy, verdict, results, items, extra=''):
        fam = FAMILY[policy]
        sub = esc(FULL[policy]) + ' · ' if FULL[policy] != SHORT[policy] else ''
        out.append(f'<article class="rule-card family-{fam}" id="weak-{policy}" data-policy="{policy}"><header><h3>{esc(SHORT[policy])}</h3>'
                   f'<span class="rule-sub">{sub}{esc(FAMILY_TITLE[fam])}</span><span class="verdict counter">{esc(verdict)}</span></header>'
                   f'<div class="rule-results">{results}</div><ol class="rule-items">{"".join(items)}</ol>{extra}</article>')

    # FC
    assert st['fc_milling_early_share_gt03'] > 0
    card('fc', '어려운 초기조건에서 느림', ctx.result('fc', '기준'), [
        _item('어려운 초기조건의 긴 꼬리.', f'수렴 시간 상위 10%가 {f1(fc["tc"]["q90"])} s 이상, 최장 {f1(fc["tc"]["max"])} s입니다. 재시뮬레이션 표본의 {pct(st["fc_milling_early_share_gt03"])}는 처음 60 s 평균 회전 정도가 0.3을 넘어, 무리 전체가 한동안 맴도는 과도기가 있습니다. 휴리스틱과 학습 선택이 줄이려는 대상이 이 꼬리입니다.'),
        _item('수렴 뒤에는 거의 완전히 멈춤.', f'마지막 100 s 평균 |u|가 {sci(fc["u_late"])} rad/s로, 이후 모든 비교의 기준입니다.')])

    # Random
    r97, r5 = A['random_0p97'], A['random_0p5']
    rr = st['residual']['random_0p97']
    assert rr['churn_late'] > 0.02 and r97['u_late'] > 1e5 * fc['u_late']
    sp = ev['spread']
    ss, rep, sx = sp['summary'], sp['repeats'], sp['examples']
    slow, fast, typical = (str(ss[k]) for k in ('slow_seed', 'fast_seed', 'typical_seed'))
    span = {k: sorted(v for v in r['repeat_tc'] if v is not None) for k, r in rep.items()}
    assert all(len(v) == 20 for v in span.values()) and span[slow][0] < rep[slow]['fc_tc'] < rep[slow]['stored_tc']
    e_slow, f_slow, e_fast, f_fast = sx[f'random_0p97_s{slow}'], sx[f'fc_s{slow}'], sx[f'random_0p97_s{fast}'], sx[f'fc_s{fast}']
    med = lambda v: (v[9] + v[10]) / 2
    draws = '; '.join(f'seed {k} {span[k][0]:.0f}–{span[k][-1]:.0f} s(중앙값 {med(span[k]):.0f} s, FC {rep[k]["fc_tc"]:.1f} s)' for k in (slow, typical, fast))
    card('random', '수렴 뒤 요동 · 추첨에 달린 결과', ctx.result('random_0p97', '무실패 최선') + ctx.result('random_0p5', '기본값'), [
        _item('수렴 뒤에도 끝없이 조향.', f'p=0.97에서 500–600 s에도 스텝마다 선택의 {rr["churn_late"] * 100:.1f}%가 바뀌고(40개 표본 중앙값), 수렴 뒤 평균 u²가 FC의 {r97["post_onset_mean_u2"]["median"] / fc["post_onset_mean_u2"]["median"]:.0f}배, 마지막 100 s 평균 |u|가 {sci(r97["u_late"])} rad/s입니다. p=0.5에서는 선택의 {T["random_0p5"]["churn_late"]["median"] * 100:.0f}%가 바뀌어 |u|가 {sci(r5["u_late"])} rad/s(최대 선회율 0.53의 절반)이고, 수렴 뒤 최소 간격이 {r5["min_pair_after_onset_m"]["median"]:.1f} m(하위 5% {r5["min_pair_after_onset_m"]["p5"]:.1f} m)로 FC({fc["min_pair_after_onset_m"]["median"]:.1f} m)의 절반입니다. 다만 이 조향은 수렴 시간·E1·E2·성공률에 들어가지 않고, 판정 뒤 무리를 깨뜨리지도 않습니다(5.3절). ' + figref('fig_residual')),
        _item('같은 초기조건에서도 결과가 추첨에 달림.', f'초기조건별로 보면 FC보다 10 s 이상 느린 경우가 {ss["random_0p97"]["slower10"]}개, 빠른 경우가 {ss["random_0p97"]["faster10"]}개라 중앙값(차이 {sgn(ss["random_0p97"]["median_diff"])} s)만 FC와 비슷합니다. 그런데 무작위성이 없는 Metric Distance R=191도 {ss["distance_191"]["slower10"]}개 / {ss["distance_191"]["faster10"]}개라, 초기조건마다 ±10 s 넘게 갈리는 것 자체는 Random만의 문제가 아닙니다({figref("fig_random_spread_bars")}). Random에만 있는 문제는 같은 초기조건에서도 결과가 추첨에 달려 있다는 점입니다. 추첨만 바꿔 20번씩 다시 돌리면 {draws}였습니다({figref("fig_random_spread_repeats")}). 최종 평가의 seed {slow}(FC {f_slow["tc"]:.1f} s → {e_slow["tc"]:.1f} s)는 한 대가 {e_slow["resplit_first_s"]:.0f}–{e_slow["resplit_last_s"]:.0f} s 동안 떨어져 최대 {e_slow["resplit_gap_max_m"]:.0f} m까지 벌어진 운 나쁜 추첨이었고, seed {fast}(FC {f_fast["tc"]:.1f} s → {e_fast["tc"]:.1f} s)는 반대로 FC에서 한 대가 {f_fast["resplit_first_s"]:.0f}–{f_fast["resplit_last_s"]:.0f} s 동안 떨어져(최대 {f_fast["resplit_gap_max_m"]:.0f} m) 느렸던 경우입니다({figref("fig_random_spread_paths")}). 최장 수렴은 {f1(r97["tc"]["max"])} s(FC {f1(fc["tc"]["max"])} s)입니다.')],
        figure(ev, 'fig_random_spread_bars') + figure(ev, 'fig_random_spread_paths') + figure(ev, 'fig_random_spread_repeats'))

    # Metric Distance
    d100, d191 = A['distance_100p0'], A['distance_191p0']
    s100 = T['distance_100p0']['straggler']
    e = ex['distance_1502']
    assert d100['fail_modes']['fragmented'] == 500 - d100['n_success'] and s100['no_coupling_share'] > 0.5
    assert len(e['isolated']) >= 1
    pair = f'{len(e["pair_only"])}대는 서로만 고르는 쌍으로, ' if e['pair_only'] else ''
    card('distance', '반경 밖 개체의 영구 이탈', ctx.result('distance_191p0', '무실패 최선') + ctx.result('distance_100p0', 'dKNN 초기 선택 반경과 비슷한 R') + ctx.result('distance_60p0', '기본값'), [
        _item('처음 몇 초 안에 떨어진 개체는 직진해 사라짐.', f'R=100의 실패 {500 - d100["n_success"]}회는 전부 분열이고, 재시뮬레이션한 실패에서 분리는 중앙값 {f1(s100["split_time_median"])} s, {pct(s100["no_coupling_share"])}는 떨어진 개체와 무리 사이에 선택이 양방향 모두 0이었습니다. 이웃이 0명이면 u=0이라 초기 방향 그대로 날아가므로, 600 s 시점 공간 크기가 중앙값 {d100["fail_sent_end_median"] / 1000:.1f} km(FC 38 m)이고 300 s에서 600 s 사이 {d100["fail_sent_growth_median"]:.1f}배가 됩니다. 예: seed 1502에서 {e["n_lonely"]}대가 떨어져 {pair}{len(e["isolated"])}대는 {f1(e["isolated_from_s"][0])} s부터 이웃 0명으로 직진했습니다. ' + figref('fig_distance')),
        _item('무실패 반경은 사실상 FC.', f'R=191은 시작 30 s 평균 선택이 {d191["deg_early"]:.1f}명, 끝 {d191["deg_late"]:.0f}명이라 FC와 거의 같은 그래프입니다. 그런데도 초기조건별로 FC보다 10 s 이상 느린 경우가 {d191["slower10"]}개, 빠른 경우가 {d191["faster10"]}개입니다. 선택을 조금만 바꿔도 개별 실행의 수렴 시간이 크게 달라지는 계의 성질입니다({figref("fig_random_spread_bars")} 아래).'),
        _item('반경 하나로 과도기와 정상상태를 함께 맞출 수 없음.', f'R=100은 성공한 실행에서도 시작 30 s 평균 선택 {d100["deg_early"]:.1f}명이 끝에는 {d100["deg_late"]:.1f}명이 됩니다. 퍼진 과도기에 맞추면 정상상태에서 FC가 되고, 정상상태에 맞추면 과도기에 개체를 잃습니다.')],
        figure(ev, 'fig_distance'))

    # k-NN (main result: the validation-selected k=15)
    k15, s15 = A[KNN], T[KNN]['straggler']
    M, nf = st['interventions']['modes'], st['interventions']['n_failures']
    sn, fcn = ev['snapshot'][KNN], ev['snapshot']['fc']
    pv15, q15, qfc = st['post_verdict'][KNN], k15['quantiles_all'], fc['quantiles_all']
    assert sn['gap_at_onset_m'] <= 60 and sn['end_ncomp'] == 1 and abs(sn['end_along_m']) > 100
    sf = ev['snapshot']['fail'][KNN]
    card('nearest', '후미 일렬 낙오 · 성공해도 긴 꼬리', ctx.result(KNN, '검증 선정 k=15 (주 결과)'), [
        _item('후미 일렬 낙오.', f'실패 {s15["n"]}회 중 {s15["single"]}회가 한 대, 나머지는 두세 대가 함께 떨어졌고, {pct(s15["behind_share"])}가 무리 바로 뒤에서 같은 방향으로 날았습니다(방향 차 중앙값 {s15["heading_diff_median"]:.2f}°). 낙오 개체는 무리 15명을 골랐지만 무리에서 낙오 개체를 고른 수는 합쳐서 중앙값 {s15["big_to_small_median"]:.0f}명이었습니다. 300 s부터 무리 전원이 낙오 개체를 추가로 고르게 하면 {M["flock_all"]["one_group_end"]}/{nf}회 합류하고, 낙오 개체만 무리 전원을 고르게 하면 {M["strag_all"]["one_group_end"]}/{nf}회입니다. 원고의 “아무도 그 개체를 향해 조향하지 않는다”는 설명은 대체로 맞습니다(정확히는 “거의 아무도”). 예: seed {sf["seed"]}에서는 {sf["split_from_s"]:.0f} s에 떨어진 한 대가 600 s까지 무리 중심 뒤 {abs(sf["end_along_m"]):.0f} m, 가장 가까운 개체와 {sf["end_gap_m"]:.1f} m를 유지했고, 무리에서 그 개체를 고른 수는 끝에 {sf["picked_end"]}명이었습니다(같은 초기조건의 FC는 {ev["snapshot"]["fail"]["fc"]["tc"]:.1f} s에 수렴). ' + figref('fig_knn_fail_snapshot') + ' · ' + figref('fig_trailing') + ' · ' + figref('mech-trailing', '5.1절')),
        _item('성공해도 꼬리가 김.', f'성공한 실행의 최장 수렴이 {f1(k15["tc"]["max"])} s(FC {f1(fc["tc"]["max"])} s)이고, 실패(9.8%)와 수백 초 걸린 성공 때문에 가장 느린 10%가 FC보다 나쁩니다(90% 분위 {f1(q15[4])} s, FC {f1(qfc[4])} s; 중앙값은 {f1(q15[2])} s로 FC {f1(qfc[2])} s보다 빠름). 긴 성공은 대개 실패와 같은 배치입니다. 성공 {pv15["success"]}회 중 {pv15["lost_conn"]}회는 판정 뒤 연결이 한 번 이상 끊겼고 {pv15["end_split"]}회는 600 s에 갈라진 채 끝났습니다. 예: seed {sn["seed"]}은 FC {fcn["tc"]:.1f} s → {sn["tc"]:.1f} s인데, 낙오 개체가 무리 중심 뒤 {abs(sn["along_at_onset_m"]):.0f} m에 그대로 있는 상태에서 가장 가까운 개체까지 거리가 {sn["gap_at_onset_m"]:.1f} m로 내려간 순간 수렴으로 판정됐습니다. 600 s에도 무리 중심 뒤 {abs(sn["end_along_m"]):.0f} m, 가장 가까운 개체까지 {sn["end_gap_m"]:.1f} m로 무리에 들어오지 않았습니다. ' + figref('fig_straggler_snapshot') + ' · ' + figref('fig_tail'))],
        figure(ev, 'fig_knn_fail_snapshot') + figure(ev, 'fig_straggler_snapshot'))

    # k-Farthest
    f18, f12 = A['farthest_18'], A['farthest_12']
    e18 = ex['farthest18_1542']
    cs = ev['cases']['stats']
    k12, fcs = cs['farthest_12'], cs['fc']
    kc, fcc = ev['cases']['snap']['farthest12_1672'], ev['cases']['snap']['fc_1672']
    kw = cs['farthest12_1672_window']
    assert f18['min_pair_after_onset_m']['median'] < 1 and k12['align_after_conn_share'] > 0.95 and kc['tc'] - kc['t_conn'] > 60
    card('farthest', '근거리 반발 상실 · 정렬 병목', ctx.result('farthest_18', '무실패 최선') + ctx.result('farthest_12', '기본값'), [
        _item('가장 가까운 개체를 빼면 겹침.', f'ACS에서 “너무 가까우니 떨어져라”는 밀어내는 힘은 바로 옆 개체를 볼 때만 생기는데, k-Farthest는 그 가장 가까운 개체를 일부러 빼고 보기 때문에 붙은 두 대가 서로를 밀어내지 못하고 겹친 채 같이 납니다. 한 명만 빼는 k=18도 수렴 뒤 최소 간격이 중앙값 {f18["min_pair_after_onset_m"]["median"]:.2f} m(하위 5% {f18["min_pair_after_onset_m"]["p5"] * 100:.1f} cm, FC {fc["min_pair_after_onset_m"]["median"]:.1f} m)이고, 600 s 시점 가장 가까운 개체와 1 m 안인 개체가 중앙값 {T["farthest_18"]["nn_lt1m_end"]["median"]:.0f}대(상위 10% {T["farthest_18"]["nn_lt1m_end"]["p90"]:.0f}대)입니다. 예: k=18 seed 1542는 600 s에 1 m 안에 붙은 쌍이 {len(e18["pairs_lt1_m"])}쌍({", ".join(f"{x * 100:.0f} cm" for x in e18["pairs_lt1_m"])}), 1–5 m인 쌍이 {len(e18["pairs_1to5_m"])}쌍({", ".join(f"{x:.1f} m" for x in e18["pairs_1to5_m"])})이고, 같은 초기조건의 FC는 가장 가까운 두 대도 {e18["fc_min_pair_m"]:.1f} m 떨어져 있습니다. ' + figref('fig_farthest')),
        _item('성공해도 정렬이 병목.', f'k=12는 성공한 {k12["n_success"]}회에서 모두 연결되기까지 중앙값 {k12["t_conn_median"]:.1f} s로 FC({fcs["t_conn_median"]:.1f} s)와 비슷하지만, 정렬(φ &gt; 0.98 유지)까지는 {k12["t_align_median"]:.1f} s로 FC({fcs["t_align_median"]:.1f} s)의 {k12["t_align_median"] / fcs["t_align_median"]:.0f}배입니다. {k12["n_success"]}회 중 {round(k12["align_after_conn_share"] * k12["n_success"])}회에서 정렬이 연결보다 늦었고, 그 차이는 중앙값 {k12["align_minus_conn_median"]:.0f} s(FC {fcs["align_minus_conn_median"]:.0f} s)입니다. 예: seed 1672(수렴 시간이 중앙값에 가까운 성공)는 {kc["t_conn"]:.1f} s에 모두 연결됐고 그 뒤 {kc["tc"]:.1f} s까지 거리(연결) 조건을 {kw["conn_share"] * 100:.0f}%의 시간 동안 채웠지만, 정렬 조건(φ &gt; 0.98)은 그 사이 {kw["align_share"] * 100:.0f}%만 채웠습니다(정렬도 중앙값 {kw["phi_median"]:.2f}). 그동안 무리는 회전 정도 평균 {kw["milling_mean"]:.2f}로 돌았습니다. 같은 초기조건의 FC는 {fcc["tc"]:.1f} s에 수렴했습니다. 실패 {500 - f12["n_success"]}회는 끝까지 이 상태로, 한 덩어리로 붙어 있으나(공간 크기 {f12["fail_sent_end_median"]:.0f} m) 마지막 100 s 정렬도가 {T["farthest_12"]["failed_polar_late"]:.2f}였습니다. ' + figref('fig_farthest_align'))],
        figure(ev, 'fig_farthest') + figure(ev, 'fig_farthest_align'))

    # Voronoi
    v, sv = A['voronoi'], T['voronoi']['straggler']
    vs = cs['voronoi']
    vb, vf, vfc = ev['cases']['snap']['voronoi_1808'], ev['cases']['snap']['voronoi_1769'], ev['cases']['snap']['fc_1769']
    assert sv['gap_60_70_share'] > 0.9 and v['t_conn'] > 3 * fc['t_conn'] and vb['picks'] == vb['picked_by'] == 4
    lo_gap, hi_gap = vb['gap_series_min_after_300s'], vb['gap_end_m']
    vb_gap = f'{hi_gap:.1f} m' if abs(hi_gap - lo_gap) < .05 else f'{lo_gap:.1f}–{hi_gap:.1f} m'
    card('voronoi', '느린 응집 · 연결 경계의 실패 · 넓은 간격', ctx.result('voronoi', '고정 규칙'), [
        _item('모이는 데만 수 배, 전반적으로 성능이 낮음.', f'성공 {v["n_success"]}/500, 수렴 시간 중앙값 {f1(v["tc"]["q50"])} s(FC {f1(fc["tc"]["q50"])} s)이고, 빠른 쪽 10% 분위도 {f1(v["quantiles_all"][0])} s(FC {f1(fc["quantiles_all"][0])} s)입니다. 원인은 응집입니다: 모두 연결되기까지(r0 연결 100상태 유지) 성공한 실행의 중앙값이 {vs["t_conn_median"]:.0f} s로 FC({cs["fc"]["t_conn_median"]:.0f} s)의 {vs["t_conn_median"] / cs["fc"]["t_conn_median"]:.0f}배이고, 처음 60 s에 {pct(T["voronoi"]["sat_early"]["median"])}의 스텝에서 최대 선회율로 돕니다(FC {pct(T["fc"]["sat_early"]["median"])}). 예: seed 1769(중앙값 성공)는 FC {f1(ex["voronoi_1769"]["fc_tc"])} s → {f1(ex["voronoi_1769"]["tc"])} s로, 150 s 넘게 고리 모양으로 맴돕니다. ' + figref('fig_voronoi')),
        _item('실패는 연결 기준 바로 바깥에서 멈춘 결합.', f'ACS 결합항의 거리 성분은 (거리 − 60 m)에 비례해서, 같은 속도로 나란히 나는 두 개체는 60 m보다 멀면 당기고 가까우면 밀며 60 m에서 힘이 0이 됩니다. 그런데 수렴 판정도 60 m 이하만 연결로 셉니다. Voronoi는 이웃이 평균 {v["mean_selected_neighbors"]["median"]:.1f}명뿐이라 서로 고른 개체 쌍이 60 m 근처에서 안정되고, 그중 하나가 60 m를 조금 넘는 곳에 자리 잡으면 함께 날면서도 “연결 안 됨”으로 판정되어 실패가 됩니다. 떨어진 개체가 있는 실패 {sv["n"]}회 중 {pct(sv["gap_60_70_share"])}가 무리와 60–70 m(중앙값 {f1(sv["gap_median"])} m)에서 멈췄고, 그 개체는 무리 {sv["small_to_big_median"]:.0f}명을 고르고 {sv["big_to_small_median"]:.0f}명에게 선택됩니다. 예: seed 1808은 떨어진 한 대가 무리 {vb["picks"]}명과 서로 고른 채 300 s부터 600 s까지 {vb_gap} 거리를 그대로 유지했습니다. 실패 수가 판정 기준(60 m) 정의에 민감하다는 뜻입니다. ' + figref('fig_voronoi_boundary')),
        _item('정상상태 간격이 넓음.', f'“수렴 뒤 최소 간격”은 수렴 판정 시점부터 600 s까지 매 스텝 모든 개체 쌍 가운데 가장 가까운 두 대의 거리를 재고, 그중 가장 작은 값입니다. Voronoi는 이 값이 중앙값 {v["min_pair_after_onset_m"]["median"]:.0f} m로 FC({fc["min_pair_after_onset_m"]["median"]:.1f} m)의 약 {v["min_pair_after_onset_m"]["median"] / fc["min_pair_after_onset_m"]["median"]:.0f}배입니다. 고른 이웃 몇 명과만 60 m 평형을 맞추므로 무리가 성긴 격자처럼 퍼지기 때문입니다. 예: seed 1769의 600 s에서 각 개체와 가장 가까운 개체 사이 거리의 중앙값은 Voronoi {vf["nn_median_end_m"]:.1f} m, FC {vfc["nn_median_end_m"]:.1f} m입니다. ' + figref('fig_voronoi_boundary'))],
        figure(ev, 'fig_voronoi') + figure(ev, 'fig_voronoi_boundary'))

    # Highest Degree
    k15, s15 = A[KNN], T[KNN]['straggler']
    ha = cs['highest_degree_alias']
    assert ha['validation_identical'] == ha['validation_betas'] and all(ha['final_identical'].values())
    card('highest_degree', '완전 통신에서는 k-NN과 같음', ctx.result('highest_degree_15', '검증 선정 β=15'), [
        _item('연결이 약한 개체를 우선하려는 의도가 작동하지 않음. 완전 통신에서는 k-NN과 같음.', f'이 규칙은 들어오는 연결(차수)이 많은 개체부터 β명을 고르고, 동률이면 가까운 순서로 고릅니다. 차수는 통신 그래프에서 세는데, 이 실험처럼 모두가 모두와 통신하면 모든 개체의 차수가 19로 같아서 늘 “가까운 순서로 β명”, 즉 k-NN k=β가 됩니다. 실제로 검증한 β=1–{ha["validation_betas"]} 모두({ha["validation_identical"]}/{ha["validation_betas"]})와 최종 500회를 돌린 β={", ".join(k.split("_")[-1] for k in sorted(ha["final_identical"], key=lambda x: int(x.split("_")[-1])))} 모두에서 k-NN k=β와 초기조건별 결과가 완전히 같았습니다. 그래서 무리에게 거의 선택되지 않는 낙오 개체(무리 → 낙오 선택 수 중앙값 {s15["big_to_small_median"]:.0f})가 생겨도 우선순위가 오르지 않고, 단점도 k-NN과 같습니다(후미 일렬 낙오: β=15 실패 {500 - k15["n_success"]}회 중 {pct(s15["behind_share"])}). ' + figref('mech-trailing', '5.1절'))])

    # MFNN
    m89, m13 = A['mfnn_89'], A['mfnn_13']
    q89, qfc = m89['quantiles_all'], fc['quantiles_all']
    card('mfnn', '수렴 뒤 조향 지속', ctx.result('mfnn_89', '무실패 최선') + ctx.result('mfnn_13', '기본값 12구역'), [
        _item('구역이 진행 방향을 따라 돌아서 선택이 계속 바뀜.', f'자기 방향이 조금만 흔들려도 이웃이 구역 경계를 넘습니다. 88구역은 500–600 s에도 스텝마다 선택의 {st["residual"]["mfnn_89"]["churn_late"] * 100:.1f}%가 바뀌어(40개 표본) 마지막 100 s 평균 |u|가 {sci(m89["u_late"])} rad/s, 수렴 뒤 평균 u²가 FC의 {m89["post_onset_mean_u2"]["median"] / fc["post_onset_mean_u2"]["median"]:.0f}배입니다. 12구역은 {T["mfnn_13"]["churn_late"]["median"] * 100:.1f}%, {sci(m13["u_late"])} rad/s, {m13["post_onset_mean_u2"]["median"] / fc["post_onset_mean_u2"]["median"]:.0f}배이고, 12구역만은 판정 뒤 정렬이 실제로 깨집니다(성공 {st["post_verdict"]["mfnn_13"]["success"]}회 중 {st["post_verdict"]["mfnn_13"]["lost_any"]}회). ' + figref('fig_residual')),
        _item('빠른 쪽에서 FC보다 느림.', f'88구역의 10%·50%·90% 분위가 {f1(q89[0])} / {f1(q89[2])} / {f1(q89[4])} s로 FC({f1(qfc[0])} / {f1(qfc[2])} / {f1(qfc[4])} s)보다 빠른 쪽과 중앙에서는 느리고 느린 꼬리에서만 빠릅니다. ' + figref('fig_tail')),
        _item('최적값은 퇴화 설정.', f'무실패 최선 88구역은 평균 {m89["mean_selected_neighbors"]["median"]:.1f}명을 골라 FC에 가깝고, 원래 의도인 방향 분산 선택(12구역, 평균 {m13["mean_selected_neighbors"]["median"]:.1f}명)은 수렴 시간 중앙값이 {f1(m13["tc"]["q50"])} s입니다.')])

    # MTI
    m = A['mti_k18_r190']
    mo = st['modes_mti_k18_r190']
    e = ex['mti_1815']
    ed = ex['mti_default_1500']
    xm = X['X_mti']
    s17 = T['mti_k17_r120']['straggler']
    qm, qfc = m['quantiles_all'], fc['quantiles_all']
    assert e['milling_min_40_70'] > 0.5 and e['fc_milling_max'] < e['milling_min_40_70'] and mo['milling_slow_third'] > mo['milling_rest']
    assert xm['agents_isolated_end']['median'] == 20
    vx, vd = ev['vortex']['summary'], ev['vortex']['details']
    sw = vx['switch']
    assert 0.5 < sw['rate_median'] < 2 and sw['example_switches'] > 0
    om, of = vd['only_mti'], vd['only_fc']
    assert om['seed'] == 1815 and abs(e['tc'] - om['mti_tc']) < 1e-9
    card('mti', '빠른 쪽 이득 없음 · 모드 남발', ctx.result('mti_k18_r190', '무실패 최선') + ctx.result('extra_mti', '기본값'), [
        _item('빠른 쪽은 FC와 같거나 느림.', f'분위로 보면 10%·25%·50%가 {f1(qm[0])} / {f1(qm[1])} / {f1(qm[2])} s로 FC({f1(qfc[0])} / {f1(qfc[1])} / {f1(qfc[2])} s)와 같거나 느리고, 75%·90%({f1(qm[3])} / {f1(qm[4])} s, FC {f1(qfc[3])} / {f1(qfc[4])} s)에서만 빠릅니다. ' + figref('fig_tail')),
        _item('소용돌이는 MTI만의 문제가 아님.', f'같은 초기조건 500개를 FC와 MTI로 다시 돌려 처음 150 s 안의 회전 정도(10 s 평균)를 비교하면, 소용돌이(0.5 이상)가 생긴 초기조건은 FC {vx["fc_vortex"]}개, MTI {vx["mti_vortex"]}개이고, 20 s 이상 이어진 소용돌이도 FC {vx["fc_vortex_20s"]}개, MTI {vx["mti_vortex_20s"]}개입니다. FC는 소용돌이 없이(0.3 미만) 수렴했는데 MTI만 소용돌이가 생긴 초기조건이 {vx["only_mti"]}개 있지만, 반대로 MTI는 괜찮은데 FC만 소용돌이가 생긴 초기조건이 {vx["only_fc"]}개로 더 많습니다(McNemar p={vx["mcnemar_p"]:.3f}). 어느 쪽이든 소용돌이가 생긴 쪽이 늦어집니다: MTI만 생긴 {vx["only_mti"]}개는 수렴 시간 중앙값이 FC {vx["only_mti_fc_tc_median"]:.1f} s, MTI {vx["only_mti_mti_tc_median"]:.1f} s이고, FC만 생긴 {vx["only_fc"]}개는 FC {vx["only_fc_fc_tc_median"]:.1f} s, MTI {vx["only_fc_mti_tc_median"]:.1f} s입니다. 처음 60 s 회전 정도와 자기 수렴 시간의 순위 상관도 FC ρ={vx["fc_rho_early_milling_own_time"]:.2f}, MTI ρ={vx["mti_rho_early_milling_own_time"]:.2f}로 같습니다. 소용돌이는 ACS 과도기에 공통으로 생기고, 어느 초기조건에서 생기는지가 규칙마다 다를 뿐입니다. MTI만 생긴 예인 seed {om["seed"]}는 FC {om["fc_tc"]:.1f} s → MTI {om["mti_tc"]:.1f} s로, 무리가 40–70 s 동안 회전 정도 {e["milling_min_40_70"]:.2f} 이상(최대 {e["milling_max_30_80"]:.2f})의 소용돌이를 이뤘고(FC는 최대 {e["fc_milling_max"]:.2f}), 그동안 MET 모드 개체는 많아야 {e["met_max_before_80"]}대라 MTI는 사실상 가장 가까운 18명을 보는 k-NN이었습니다. FC만 생긴 예인 seed {of["seed"]}는 FC {of["fc_tc"]:.1f} s, MTI {of["mti_tc"]:.1f} s입니다. ' + figref('fig_mti') + ' · ' + figref('fig_mti_vortex_pairs') + ' · ' + figref('fig_mti_vortex_examples') + ' · ' + figref('fig_mti_vortex_counts')),
        _item('모드 전환 남발.', f'TOP 개체는 가장 가까운 18명의 평균 방향과 자기 방향의 차이가 0.1 rad(약 6°) 이하이면 MET로 바뀌고, MET 개체는 매 스텝 190 m 안의 이웃 2명을 무작위로 뽑아 두 이웃의 방향 차가 0.5 rad(약 29°)를 넘으면 TOP으로 돌아갑니다. 과도기에는 방향이 흩어져 있어 두 조건이 번갈아 걸리므로, 수렴 전 개체당 전환이 초당 중앙값 {sw["rate_median"]:.2f}회(500회의 10–90%: {sw["rate_p10"]:.2f}–{sw["rate_p90"]:.2f}회)입니다. 에피소드 전체로는 중앙값 {mo["median"]:.0f}회(개체당 {mo["median"] / 20:.0f}회, 상위 10% {mo["p90"]:.0f}회)입니다. 전환 횟수와 수렴 시간이 중앙값에 가장 가까운 seed {sw["example"]}에서는 수렴({sw["example_tc"]:.1f} s)까지 {sw["example_switches"]}회 바뀌었고, {sw["example_burst_start_s"]:.1f}–{sw["example_burst_start_s"] + 6:.1f} s의 6초 동안에만 {sw["example_burst_switches"]}회(개체당 {sw["example_burst_switches"] / 20:.0f}회)였습니다. 정렬이 끝나면 모두 MET에 머물러 전환이 멈춥니다(500–600 s 중앙값 {mo["switches_late_median"]:.0f}회). 수렴 전에만 일어나므로 늦게 수렴한 실행일수록 전환이 많은 것은 당연하고, 전환 횟수만으로 느린 원인을 말할 수는 없습니다. ' + figref('fig_mti_switch')),
        _item('파라미터 한 칸 차이로 후미 낙오.', f'k=17, R=120은 실패 {500 - A["mti_k17_r120"]["n_success"]}회 중 {pct(s17["behind_share"])}가 후미 일렬 낙오입니다. 낙오 개체는 무리 {s17["small_to_big_median"]:.0f}명을 고르고, 무리 19명 가운데 낙오 개체를 고르는 수는 중앙값 {s17["big_to_small_median"]:.0f}명입니다({s17["picked_back"]}/{s17["n"]}회에서 1명 이상). 이 정도로는 돌아오지 못했습니다. 5.1절의 k-NN 개입에서는 무리의 절반(약 10명)이 낙오 개체를 고르게 하자 {st["interventions"]["modes"]["half"]["one_group_end"]}/{st["interventions"]["n_failures"]}회 모두 돌아왔지만, MTI에는 같은 개입을 하지 않았습니다. ' + figref('fig_trailing')),
        _item('기본값은 빠져나올 수 없는 상태에 빠짐.', f'k=12, R=60에서는 주변과 정렬되면 MET로 바뀌는데 반경이 r0와 같아 60 m 안에 아무도 없으면 이웃이 0명이 되어 직진합니다. MET→TOP 복귀는 이웃 2명을 표본으로 뽑아야 해서 이웃이 2명 미만이면 돌아오지 못합니다. 기본 설정 250회에서 첫 고립은 중앙값 {f1(xm["median_first_isolation_s"]["median"])} s(그때 정렬도 {xm["phi_at_first_isolation"]["median"]:.2f}), 끝에 고립된 개체는 중앙값 {xm["agents_isolated_end"]["median"]:.0f}대이고 {pct(xm["all_separate_share"])}에서 20대가 모두 따로 흩어졌습니다. 예: seed 1500은 {f1(ed["all_isolated_s"])} s에 전원이 고립되었습니다. ' + figref('fig_single', '그림 6.10')),
        _item('수렴 뒤 조향이 늦게 줄어듦.', f'수렴 뒤 평균 u²가 FC의 {m["post_onset_mean_u2"]["median"] / fc["post_onset_mean_u2"]["median"]:.1f}배입니다(마지막 100 s에는 FC 수준으로 줄어듦, 원고 지표에는 들어가지 않음).')],
        figure(ev, 'fig_mti') + figure(ev, 'fig_mti_switch') + figure(ev, 'fig_mti_vortex_pairs') + figure(ev, 'fig_mti_vortex_examples') + figure(ev, 'fig_mti_vortex_counts') + mti_detail_html)

    # MST
    s = A['mst_k19_c300']
    mo = st['modes_mst_k19_c300']
    e = ex['mst_1828']
    xs = X['X_motion_salience']
    qs, qfc = s['quantiles_all'], fc['quantiles_all']
    assert mo['zero_diff_median'] == 0 and mo['heavy_diff_median'] > 30 and mo['rho_own_time'] > 0.3
    card('motion_salience', '집중이 무리를 쪼갬', ctx.result('dense_motion_salience_eedceba16b', '무실패 최선 (집중 켜짐)') + ctx.result('extra_motion_salience', '기본값'), [
        _item('지연의 원인이 전부 집중 기능.', f'집중 진입이 0회인 {mo["zero_n"]}회는 FC와 시간 차이 중앙값이 {mo["zero_diff_median"]:.1f} s이고, 20회 이상인 {mo["heavy_n"]}회는 {sgn(mo["heavy_diff_median"])} s입니다. 진입 횟수와 수렴 시간의 순위 상관은 ρ={mo["rho_own_time"]:.2f}(n={mo["n"]})이며, 진입은 거의 처음 100 s에 몰려 있습니다(평균 {mo["first100_mean"]:.1f}회, 이후 {mo["after100_mean"]:.1f}회). ' + figref('fig_mst', '그림 6.9')),
        _item('집중이 켜질 때마다 쪼개졌다 합쳐짐.', f'예: seed 1828은 FC {f1(e["fc_tc"])} s → {f1(e["tc"])} s였고, 집중 진입 {e["entries"]}회 동안 무리가 최대 {e["max_groups"]}개로 쪼개졌다 다시 합치기를 반복했습니다(동시에 집중한 개체 최대 {e["max_focus"]}대).'),
        _item('어디서도 이득 없음.', f'10%·25%·50%·75%·90% 분위의 FC 대비 차이가 {" / ".join("600+" if x is None or y is None else sgn(x - y) for x, y in zip(qs, qfc))} s로, 집중이 켜지지 않은 실행(FC와 같음)을 빼면 이득이 나는 분위가 없습니다. ' + figref('fig_tail', '5.2절')),
        _item('과도기 근접.', f'전체 실행 최소 간격의 하위 5%가 {s["min_pair_full_m"]["p5"] * 100:.1f} cm로 FC({fc["min_pair_full_m"]["p5"] * 100:.1f} cm)보다 가깝습니다.'),
        _item('기본값(k=7, C=1)은 늘 집중 상태.', f'평균 선택 {A["mst_default"]["mean_selected_neighbors"]["median"]:.2f}명, 끝에 무리 {xs["groups_median"]:.0f}개, 회전 정도 {xs["milling_late"]["median"]:.2f}, 마지막 100 s 최대 선회 비율 {pct(xs["sat_late"]["median"])}입니다.')],
        figure(ev, 'fig_mst'))

    # attention family
    xa, xg, xv = X['X_active_search'], X['X_gazing_preference'], X['X_visual_attention']
    ea, eg, evv = ex['active_search_1500'], ex['gazing_preference_1500'], ex['visual_attention_1500']
    assert xa['sat_late']['median'] > 0.8 and xg['milling_late']['median'] > 0.3
    card('active_search', '최대 선회에 묶여 흩어짐', ctx.result('active_w10', '고정 규칙'), [
        _item('매 스텝 최대 선회.', f'기본 설정 250회에서 처음 60 s {pct(xa["sat_early"]["median"])}, 500–600 s {pct(xa["sat_late"]["median"])}의 스텝이 최대 선회율에 걸려 있고, 마지막 100 s 평균 |u|가 {xa["absu_late"]["median"]:.2f} rad/s(최대 0.53)입니다.'),
        _item('아무도 보지 않는 개체가 절반.', f'처음 60 s에 개체의 {pct(xa["indeg0_frac_early"]["median"])}가 아무에게도 선택되지 않고, 끝에 무리가 중앙값 {xa["groups_median"]:.0f}개, 공간 크기 {A["active"]["fail_sent_end_median"] / 1000:.1f} km로 흩어집니다. 예: seed 1500은 600 s에 {ea["groups_end"]}개 무리, {ea["sent_end"] / 1000:.1f} km입니다. ' + figref('fig_single', '그림 6.10'))])
    card('gazing_preference', '회전 군집에 갇힘', ctx.result('extra_gazing_preference', '기본값'), [
        _item('원전 설계대로 회전 군집을 만듦.', f'500–600 s 회전 정도가 중앙값 {xg["milling_late"]["median"]:.2f}(FC {sci(X["X_fc"]["milling_late"]["median"])})이고, 가장 큰 무리가 중앙값 {xg["largest_group_median"]:.0f}대로 뭉쳐 있습니다. 연결은 채워도 정렬이 되지 않습니다(정렬도 {xg["polar_late"]["median"]:.2f}). 예: seed 1500(회전 정도 {eg["milling_late"]:.2f}). ' + figref('fig_single', '그림 6.10')),
        _item('최대 선회와 근접.', f'500–600 s {pct(xg["sat_late"]["median"])}의 스텝이 최대 선회율이고, 전체 실행 최소 간격이 중앙값 {A["gazing"]["min_pair_full_m"]["median"] * 100:.0f} cm(하위 5% {A["gazing"]["min_pair_full_m"]["p5"] * 100:.0f} cm)입니다.')])
    card('visual_attention', '쫓고 도는 작은 무리', ctx.result('extra_visual_attention', '기본값'), [
        _item('서로 쫓는 2–4개 무리.', f'끝에 무리가 중앙값 {xv["groups_median"]:.0f}개(가장 큰 무리 {xv["largest_group_median"]:.0f}대), 스텝마다 서로를 고르는 쌍이 {xv["mutual_pairs_late"]["median"]:.1f}개, 회전 정도 {xv["milling_late"]["median"]:.2f}입니다. 예: seed 1500(무리 {evv["groups_end"]}개, 회전 정도 {evv["milling_late"]:.2f}). ' + figref('fig_single', '그림 6.10')),
        _item('최대 선회와 근접.', f'500–600 s {pct(xv["sat_late"]["median"])}의 스텝이 최대 선회율이고, 전체 실행 최소 간격이 중앙값 {A["visual"]["min_pair_full_m"]["median"] * 100:.0f} cm입니다.')],
        figure(ev, 'fig_single'))

    order = ['fc', 'random', 'distance', 'nearest', 'farthest', 'voronoi', 'highest_degree', 'mfnn', 'mti', 'motion_salience', 'active_search', 'gazing_preference', 'visual_attention']
    by = {c.split('data-policy="')[1].split('"')[0]: c for c in out}
    assert set(by) == set(order)
    from eval.heuristic_report_names import ORDER
    nav = ''.join(f'<a href="#weak-{p}">{esc(SHORT[p])}</a>' for p in ORDER)
    return (f'<section id="rule-weaknesses" aria-labelledby="rules-title"><h2 id="rules-title">06 · 규칙별 단점</h2>'
            '<p>규칙마다 단점을 통계와 실제 에피소드로 정리했습니다. “예”로 든 seed는 그림에서 궤적을 볼 수 있고, 같은 실행기로 다시 시뮬레이션하면 같은 결과가 나옵니다. 대표 결과 형식: 설정 · 성공/500 · 수렴 시간 · E1 · E2(수렴한 실행의 중앙값).</p>'
            f'<nav class="rule-nav" aria-label="규칙별 바로가기">{nav}</nav><div class="rule-cards">{"".join(by[p] for p in ORDER)}</div>'
            '<p class="hint">수렴 뒤 선택 변화율·최대 선회 비율·1 m 이내 개체 수는 규칙당 재시뮬레이션 표본(실패 전부 + 성공 30–60회)의 값이고, 나머지는 최종 500회 전체 또는 기본 설정 250회의 값입니다. 다중비교 보정은 하지 않았습니다.</p></section>')


STYLE = '''<style>
.evidence-figure{margin:14px 0;background:#fff;border:1px solid var(--line);border-radius:3px;padding:10px}
.evidence-figure img{display:block;width:100%;height:auto}.evidence-figure figcaption{font-size:12.5px;color:#55696c;margin-top:6px;line-height:1.55}
.figref{white-space:nowrap;font-size:12.5px}
#mechanisms h3{margin:28px 0 6px}
.rule-nav{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 14px}.rule-nav a{background:#fff;border:1px solid var(--line);border-radius:3px;padding:4px 10px;font-size:12.5px;text-decoration:none;color:var(--ink)}
.rule-cards{display:grid;gap:14px}
.rule-card{background:#fff;border:1px solid var(--line);border-left:4px solid #9fb3ad;border-radius:3px;padding:14px 18px}
.rule-card.family-count{border-left-color:#0d6150}.rule-card.family-structure{border-left-color:#6a4b8a}.rule-card.family-switching{border-left-color:#a06a1c}
.rule-card.family-attention{border-left-color:#9b3c3c}.rule-card.family-reference{border-left-color:#2f4b5f}
.rule-card header{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}.rule-card h3{margin:0;font-size:19px}
.rule-sub{font-size:12px;color:#5a6f71}.rule-card .verdict{margin-left:auto}
.rule-results{margin:8px 0 4px;font-size:13px}.rule-items{margin:6px 0 0;padding-left:20px}.rule-items li{margin:7px 0;font-size:14px;line-height:1.65}
.rule-card .wide-table{max-height:none}
</style>'''
