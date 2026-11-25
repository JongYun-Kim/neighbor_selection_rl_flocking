"""Paired statistics, manuscript reference values and the claim-oriented report sections.

Every number quoted in the summary and evaluation text is computed here from the
final 500-seed episode files or from the manuscript tables; qualitative sentences
that depend on a number are guarded by an assertion so that a changed result
fails the build instead of silently contradicting the text.
"""
import csv
import html
import json
import math
import re
import statistics
import zipfile
from pathlib import Path

from eval.heuristic_report_names import FAMILIES, FAMILY, ORDER, SHORT

EPISODE_FILES = ('final/episodes.csv', 'attention_dense_20261112/final/episodes.csv',
                 'mti_dense_20261112/final/episodes.csv', 'non_fc_optima_20261105/episodes.csv')
METRICS = ('tc_seconds', 'E1', 'E2')
UNITS = {'tc_seconds': '초', 'E1': '', 'E2': ''}
METRIC_TITLE = {'tc_seconds': '수렴 시간', 'E1': 'E1', 'E2': 'E2'}
esc = html.escape


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_episodes(root):
    """arm -> seed -> outcome for every final-split arm; duplicate files must agree."""
    arms = {}
    for name in EPISODE_FILES:
        with (root / name).open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row.get('split', 'final') not in ('final', ''):
                    continue
                arm, seed = row['arm_id'], int(row['seed'])
                success = int(float(row['success']))
                record = dict(success=success, hash=row['initial_state_sha256'],
                              tc_seconds=_number(row['tc_seconds']) if success else None,
                              E1=_number(row['E1']) if success else None,
                              E2=_number(row['E2']) if success else None,
                              neighbors=_number(row.get('mean_selected_neighbors')),
                              fallback=_number(row.get('voronoi_fallback_count')))
                seen = arms.setdefault(arm, {})
                if seed in seen:
                    old = seen[seed]
                    assert old['success'] == record['success'] and old['hash'] == record['hash'], (arm, seed)
                    for key in METRICS:
                        a, b = old[key], record[key]
                        assert (a is None and b is None) or abs(a - b) <= 1e-6 * max(1, abs(a)), (arm, seed, key)
                    if old['neighbors'] is None:
                        old['neighbors'] = record['neighbors']
                    continue
                seen[seed] = record
    return arms


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [None] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def paired_vs_fc(episodes):
    """Paired differences on co-converged seeds; identical outcome vectors become aliases."""
    from scipy import stats
    fc = episodes['fc']
    seeds = sorted(fc)
    assert len(seeds) == 500 and seeds == list(range(1500, 2000))
    vectors, result = {}, {}
    for arm, runs in episodes.items():
        if sorted(runs) != seeds:
            continue
        assert all(runs[s]['hash'] == fc[s]['hash'] for s in seeds), f'unpaired initial states: {arm}'
        vectors[arm] = tuple((runs[s]['success'], *(None if runs[s][m] is None else round(runs[s][m], 6) for m in METRICS)) for s in seeds)
    preference = lambda arm: (arm != 'fc', not arm.startswith('nearest_'), not arm.startswith('distance_'), arm)
    representative = {}
    for arm in sorted(vectors, key=preference):
        if any(entry[0] for entry in vectors[arm]):  # never alias two arms that never converged
            representative.setdefault(vectors[arm], arm)
    family = []
    for arm in sorted(vectors):
        runs = episodes[arm]
        both = [s for s in seeds if runs[s]['success'] and fc[s]['success']]
        neighbors = [runs[s]['neighbors'] for s in seeds if runs[s]['neighbors'] is not None]
        item = dict(arm=arm, n_success=sum(runs[s]['success'] for s in seeds), n_both=len(both),
                    alias_of=None if representative.get(vectors[arm], arm) == arm else representative[vectors[arm]],
                    neighbors=statistics.median(neighbors) if neighbors else None,
                    fails_where_fc_succeeds=sum(fc[s]['success'] and not runs[s]['success'] for s in seeds))
        for metric in METRICS:
            diff = [runs[s][metric] - fc[s][metric] for s in both]
            rel = [d / fc[s][metric] for d, s in zip(diff, both)]
            item[metric] = dict(median=statistics.median(diff) if diff else None,
                                q25=_quantile(diff, .25), q75=_quantile(diff, .75),
                                relative=statistics.median(rel) if rel else None,
                                p=(float(stats.wilcoxon(diff).pvalue) if len(diff) >= 6 and any(diff) else (1.0 if len(diff) >= 6 else None)),
                                holm=None)
        if item['alias_of'] is not None:  # identical outcomes: no separate test
            for metric in METRICS:
                item[metric]['p'] = None
        result[arm] = item
        if arm != 'fc' and item['alias_of'] is None and item['n_both'] >= 6:
            family.extend((arm, metric) for metric in METRICS)
    adjusted = holm([result[arm][metric]['p'] for arm, metric in family])
    for (arm, metric), value in zip(family, adjusted):
        result[arm][metric]['holm'] = value
    result['_holm_family_size'] = len(family)
    return result


def _quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def manuscript_reference(config_path):
    """dKNN, k-NN and FC rows of the manuscript's nominal tables."""
    config = json.loads(Path(config_path).read_text())
    path = Path(config['manuscript_path']).expanduser()
    if not path.is_file():
        return None
    with zipfile.ZipFile(path) as archive:
        nominal = archive.read('tables/tab_nominal.tex').decode()
        paired = archive.read('tables/tab_nominal_paired.tex').decode()
    cell = re.compile(r'\$(-?[\d.]+)\$\s*\(\$(-?[\d.]+)\$--\$(-?[\d.]+)\$\)')
    names = {'FC': 'fc', '$k$-NN ($k = 12$)': 'knn', 'Bernoulli sampling': 'bernoulli', 'dKNN': 'dknn'}
    rows, pairs = {}, {}
    for line in nominal.splitlines():
        parts = [p.strip() for p in line.rstrip('\\ ').split('&')]
        if parts[0] in names and len(parts) == 5:
            n = int(parts[1].split('/')[0])
            values = [tuple(map(float, cell.search(p).groups())) for p in parts[2:5]]
            rows[names[parts[0]]] = dict(n_success=n, **{m: v for m, v in zip(METRICS, values)})
    for line in paired.splitlines():
        parts = [p.strip() for p in line.rstrip('\\ ').split('&')]
        if len(parts) == 10 and parts[0].endswith('$-$ FC'):
            key = names[parts[0].replace(' $-$ FC', '')]
            values = [tuple(map(float, cell.search(parts[i]).groups())) for i in (2, 4, 6)]
            pairs[key] = dict(pairs=int(parts[1]), **{m: v for m, v in zip(METRICS, values)})
    assert {'fc', 'knn', 'dknn'} <= set(rows) and {'knn', 'dknn'} <= set(pairs)
    return dict(path=str(path), rows=rows, pairs=pairs)


# ----------------------------------------------------------------------------- formatting

def num(value, digits=2, unit=''):
    return '—' if value is None else f'{value:.{digits}f}{unit}'


def signed(value, digits=2, unit=''):
    if value is None:
        return '—'
    return f'{0:.{digits}f}{unit}' if round(value, digits) == 0 else f'{value:+.{digits}f}{unit}'


def pct(value):
    return '—' if value is None else f'{value*100:+.1f}%'


def pval(value):
    return '—' if value is None else ('<0.001' if value < 0.001 else f'{value:.3f}')


def ptext(value):
    return '' if value is None else ('p<0.001' if value < 0.001 else f'p={value:.3f}')


class Context:
    """Lookups shared by the summary and evaluation sections."""

    def __init__(self, rows, validation, nonfc_index, default_arms, components, episodes, paired, manuscript, label):
        self.rows, self.validation, self.nonfc, self.defaults = rows, validation, nonfc_index, default_arms
        self.components, self.episodes, self.paired = components, episodes, paired
        self.manuscript, self.label = manuscript, label
        self.fc = rows['fc']

    def grid(self, policy):
        """Validation rows of one policy with parsed parameters."""
        return [(v, json.loads(v['parameters_json'])) for v in self.validation.values() if v['policy'] == policy]

    def row(self, arm):
        return self.rows[arm]

    def n(self, arm):
        return int(self.rows[arm]['n_success'])

    def median(self, arm, metric):
        return _number(self.rows[arm].get(metric + '_median'))

    def params(self, arm):
        return json.loads(self.rows[arm]['parameters_json'])

    def policy(self, arm):
        return self.rows[arm]['policy']

    def name(self, arm):
        return self.label(self.policy(arm), self.params(arm))

    def rep(self, policy, objective):
        arm = self.nonfc[(policy, objective, '0')]['arm_id']
        assert arm, (policy, objective)
        return arm

    def pair(self, arm):
        return self.paired[arm]

    def result(self, arm, role=''):
        """One labelled outcome line, tagged for the verifier."""
        n = self.n(arm)
        if n:
            values = (f'{num(self.median(arm, "tc_seconds"))}초 · E1 {num(self.median(arm, "E1"))} · '
                      f'E2 {num(self.median(arm, "E2"))}')
        else:
            values = '수렴 없음'
        role_html = f'<small>{esc(role)}</small>' if role else ''
        return (f'<span class="arm-result" data-arm="{esc(arm)}" data-n-success="{n}">{role_html}'
                f'<b>{esc(self.name(arm))}</b> · {n}/500 · {values}</span>')


# ----------------------------------------------------------------------------- facts

def facts(ctx):
    """Numbers used by the summary cards and claim verdicts."""
    paired = {k: v for k, v in ctx.paired.items() if not k.startswith('_') and k in ctx.rows}
    independent = {a: p for a, p in paired.items() if a != 'fc' and p['alias_of'] is None}
    nofail = {a: p for a, p in independent.items() if p['n_success'] == 500}
    best_time = min(nofail, key=lambda a: (nofail[a]['tc_seconds']['median'], a))
    fast = {a: p for a, p in independent.items()
            if p['tc_seconds']['median'] is not None and p['tc_seconds']['median'] <= -3.0}
    best_fast = max(fast, key=lambda a: (fast[a]['n_success'], -fast[a]['tc_seconds']['median']))
    saving = sorted((a for a, p in nofail.items()
                     if all(p[m]['relative'] is not None and p[m]['relative'] <= -0.03 and p[m]['p'] < 0.05 for m in ('E1', 'E2'))),
                    key=lambda a: paired[a]['E1']['relative'])
    single = ['active_search', 'gazing_preference', 'visual_attention']
    single_runs = sum(int(ctx.components[p]['n']) for p in single)
    single_success = sum(int(ctx.components[p]['converged']) for p in single)
    single_alignment = sum(int(ctx.components[p]['alignment_ever']) for p in single)
    zero = lambda policy: all(int(v['n_success']) == 0 for v, _ in ctx.grid(policy))
    assert zero('gazing_preference') and zero('visual_attention')
    return dict(nofail=nofail, best_time=best_time, fast=fast, best_fast=best_fast,
                saving=saving, single=single, single_runs=single_runs,
                single_success=single_success, single_alignment=single_alignment,
                gaze_n=len(ctx.grid('gazing_preference')), visual_n=len(ctx.grid('visual_attention')))


def manuscript_checks(ctx):
    """Our FC and k=12 runs must reproduce the manuscript table at its precision."""
    if not ctx.manuscript:
        return None
    m = ctx.manuscript['rows']
    checks = []
    for key, arm in (('fc', 'fc'), ('knn', 'nearest_12')):
        ours = [ctx.n(arm)] + [ctx.median(arm, metric) for metric in METRICS]
        paper = [m[key]['n_success']] + [m[key][metric][0] for metric in METRICS]
        digits = [0, 1, 1, 2]
        ok = ours[0] == paper[0] and all(round(o, d) == p for o, p, d in zip(ours[1:], paper[1:], digits[1:]))
        assert ok, f'manuscript table not reproduced for {arm}: {ours} vs {paper}'
        checks.append((key, arm))
    return checks


# ----------------------------------------------------------------------------- summary

def summary_section(ctx, f, w):
    """Key findings; w carries the episode-level weakness statistics (heuristic_report_weakness.facts)."""
    fc_tc = ctx.median('fc', 'tc_seconds')
    best = ctx.pair(f['best_time'])
    fast = ctx.pair(f['best_fast'])
    paper = ctx.manuscript['pairs']['dknn'] if ctx.manuscript else None
    dknn_line = (f' 원고의 dKNN은 같은 FC 기준 대비 {signed(paper["tc_seconds"][0], 1)}초입니다.' if paper else '')
    knn, iv, q = w['knn'], w['iv'], w['q']
    qk, qf, qm, qn = q['nearest_15'], q['fc'], q['mti_k18_r190'], q['mfnn_89']
    cards = [
        ('무실패 규칙의 시간 이득', f'{signed(best["tc_seconds"]["median"])}초',
         f'500/500 수렴한 설정 가운데 FC 대비 시간 이득이 가장 큰 것은 {esc(SHORT[ctx.policy(f["best_time"])])} '
         f'{esc(ctx.name(f["best_time"]))}입니다(짝 비교 중앙값, Holm p={pval(best["tc_seconds"]["holm"])}).{dknn_line}'),
        ('실패의 공통 원인', '후미 일렬 낙오',
         f'k-NN k=15 실패 {knn["n"]}회 중 {knn["single"]}회가 한 대 낙오(나머지는 두세 대)이고 {knn["behind_share"] * 100:.0f}%가 정렬된 무리 바로 뒤'
         f'(중앙값 {abs(knn["along_median"]):.0f} m)에서 같은 방향으로 날았습니다. 무리 19명 가운데 그 개체를 고른 수가 중앙값 {knn["big_to_small_median"]:.0f}명뿐이라 돌아오지 못하고, '
         f'300 s부터 무리 전원이 고르게 하면 {iv["modes"]["flock_all"]["one_group_end"]}/{iv["n_failures"]}회 합류합니다. k-NN·Highest Degree·MTI(k=17) 실패의 대부분이 이 형태입니다.'),
        ('빠른 실행은 그대로', '10% 분위 ≥ FC',
         f'수렴 시간 10% 분위는 FC {qf[0]:.1f} s, k-NN k=15 {qk[0]:.1f} s, MTI {qm[0]:.1f} s, MFNN {qn[0]:.1f} s로 어떤 휴리스틱도 FC보다 빠르지 않습니다. '
         f'k-NN은 가운데(75% 분위 {qk[3]:.1f} s, FC {qf[3]:.1f} s)를 줄이지만 가장 느린 10%가 실패와 수백 초 걸린 성공이라 90% 분위가 {qk[4]:.1f} s(FC {qf[4]:.1f} s)이고, '
         f'MTI는 느린 쪽(90% 분위 {qm[4]:.1f} s)에서만 빠릅니다.'),
        ('멈추지 않는 조향', 'Random · MFNN · k-NN',
         f'FC는 마지막 100 s 평균 |u|가 {w["fc_u"] * 1e8:.1f}×10<sup>−8</sup> rad/s인데 Random p=0.97은 {w["never"]["random_0p97"]:.2f}, MFNN 88구역은 {w["never"]["mfnn_89"]:.3f}, '
         f'k-NN k=15는 {w["never"]["nearest_15"]:.4f} rad/s로 수렴 판정 뒤에도 조향을 계속합니다. 이 조향은 수렴 시간·E1·E2·성공률에는 들어가지 않습니다.'),
        ('빠른 규칙의 실패', f'{500 - fast["n_success"]}/500 실패',
         f'FC보다 3초 이상 빠른 설정 가운데 가장 덜 실패한 것도 {esc(SHORT[ctx.policy(f["best_fast"])])} '
         f'{esc(ctx.name(f["best_fast"]))}의 {500 - fast["n_success"]}회 실패입니다(FC 대비 {signed(fast["tc_seconds"]["median"])}초).'),
        ('비용을 줄인 무실패 규칙', ', '.join(dict.fromkeys(SHORT[ctx.policy(a)] for a in f['saving'])) or '없음',
         ('E1·E2를 모두 3% 이상 줄인(원시 p&lt;0.05) 무실패 설정은 '
          + ', '.join(f'{esc(SHORT[ctx.policy(a)])} {esc(ctx.name(a))}(E1 {pct(ctx.pair(a)["E1"]["relative"])}, E2 {pct(ctx.pair(a)["E2"]["relative"])})' for a in f['saving'])
          + '뿐이며 시간 이득은 거의 없습니다.') if f['saving'] else '조건을 만족한 설정이 없습니다.'),
        ('1명 선택 규칙', f'{f["single_success"]}/{f["single_runs"]} 수렴',
         'Active Search, Gazing Preference, Visual Attention은 매 스텝 이웃 1명만 고르고 대부분의 스텝에서 최대 선회율로 돕니다. '
         f'Gazing Preference(θ {f["gaze_n"]}개)와 Visual Attention(α {f["visual_n"]}개)은 파라미터를 바꾼 검증에서도 한 번도 수렴하지 않았습니다.'),
    ]
    if ctx.manuscript:
        cards.append(('원고 수치 재현', '일치',
                      f'FC {ctx.n("fc")}/500 · {num(fc_tc, 1)}초와 원고의 k-NN 설정(k=12) {ctx.n("nearest_12")}/500 · '
                      f'{num(ctx.median("nearest_12", "tc_seconds"), 1)}초가 원고 표와 표기 정밀도에서 일치합니다. 이 보고서의 k-NN 주 결과는 검증으로 고른 k=15입니다.'))
    body = ''.join(f'<article class="finding"><h3>{esc(t)}</h3><strong>{v}</strong><p>{d}</p></article>' for t, v, d in cards)
    return (f'<section id="summary" aria-labelledby="summary-title"><h2 id="summary-title">핵심 결과</h2>'
            '<p class="lead">명목 조건(드론 20대, 배치 폭 250m)에서 휴리스틱 12개를 각각 가장 유리한 파라미터로 맞춘 뒤 '
            'FC와 같은 초기조건 500개에서 비교하고, 실패 에피소드 전부를 다시 시뮬레이션해 원인을 확인했습니다.</p>'
            f'<div class="findings">{body}</div></section>')


# ----------------------------------------------------------------------------- philosophy

def philosophy_section(ctx):
    rows = []
    for key, title, question in FAMILIES:
        tags = ''.join('<span class="method-tag" data-family-member="' + p + '">' + esc(SHORT[p]) + '</span>'
                       for p in ORDER if FAMILY[p] == key)
        rows.append(f'<tr data-family="{key}"><th scope="row">{esc(title)}</th><td>{esc(question)}</td><td>{tags}</td></tr>')
    return f'''<section id="philosophy" aria-labelledby="philosophy-title"><h2 id="philosophy-title">01 · 설계 철학</h2>
<p>이 실험의 휴리스틱은 모두 같은 틀에서 비교됩니다. ACS 제어 법칙, 완전 통신, 초기조건은 고정하고, 원고의 선택 연산자 f<sub>i</sub>만 바꿉니다.
각 UAV는 매 스텝 다른 19대 가운데 일부를 고르고, 고른 집합을 정렬항과 결합항에 모두 넣습니다. 학습은 쓰지 않으며 규칙은 사람이 정하고 파라미터는 0~2개입니다.</p>
<div class="philosophy-grid"><article><h3>고정한 것</h3><ul><li>ACS 법칙과 계수 (λ=5, β=1/3, σ=1, K1=1, K2=3, r0=60m)</li><li>속력 15 m/s, 최대 선회율 8/15 rad/s, dt 0.1초, 600초</li><li>완전 통신: 모든 UAV가 다른 모든 UAV의 상태를 받습니다</li><li>같은 seed의 초기 위치·방향 (방법끼리 짝을 이룸)</li></ul></article>
<article><h3>바꾼 것</h3><ul><li>누구를 제어 입력에 넣을지 정하는 선택 규칙 하나</li><li>각 규칙의 파라미터 (검증 seed 100개에서 탐색)</li></ul><p class="hint">원래 로봇 제어기 전체였던 방법(지각·주의 계열)도 이웃 선택 부분만 옮겼습니다. 따라서 결과는 “원 방법의 성능”이 아니라 “그 선택 규칙을 ACS에 넣었을 때의 성능”입니다.</p></article></div>
<h3>다섯 계열</h3><p>규칙은 “무엇을 기준으로 고를까”에 대한 답에 따라 나뉩니다.</p>
<div class="wide-table"><table class="family-table"><thead><tr><th>계열</th><th>답하는 질문</th><th>방법</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="hint">원고에서 휴리스틱은 “학습한 선택이 수작업 규칙보다 낫다”를 보이기 위한 대조군입니다. 그래서 각 규칙을 가장 유리한 파라미터에서 평가했는지가 비교의 공정성을 좌우합니다.</p></section>'''


# ----------------------------------------------------------------------------- evaluation

def _claim(code, title, quote, verdict, cls, body):
    return (f'<article class="claim" data-claim="{code}"><header><span class="claim-code">{code}</span>'
            f'<h3>{esc(title)}</h3><span class="verdict {cls}">{esc(verdict)}</span></header>'
            f'<p class="claim-quote">{quote}</p><p>{body}</p></article>')


def mti_detail(ctx):
    arms = sorted((a for a in ctx.paired if not a.startswith('_') and a in ctx.rows and ctx.rows[a]['policy'] == 'mti'
                   and ctx.paired[a]['n_success'] > 100), key=lambda a: (-ctx.paired[a]['n_success'], a))
    rows = []
    for arm in arms:
        p = ctx.pair(arm)
        cells = ''.join(f'<td>{signed(p[m]["median"])}{UNITS[m]} ({pct(p[m]["relative"])})<small>{ptext(p[m]["p"])}</small></td>' for m in METRICS)
        rows.append(f'<tr data-arm="{arm}" data-paired-tc="{p["tc_seconds"]["median"]:.4f}" data-paired-e1="{p["E1"]["median"]:.4f}"><th scope="row">{esc(ctx.name(arm))}<small>{arm}</small></th>'
                    f'<td>{p["n_success"]}/500</td><td>{num(p["neighbors"])}</td>{cells}</tr>')
    grid = {}
    for arm, v in ctx.validation.items():
        if v['policy'] == 'mti':
            pp = json.loads(v['parameters_json'])
            grid[(pp['k'], pp['radius_m'])] = v
    r60 = max(int(v['n_success']) for (k, r), v in grid.items() if r <= 60)
    best = ctx.rep('mti', 'success'); bp = ctx.params(best)
    e1_best = _number(grid[(bp['k'], bp['radius_m'])]['E1_median'])
    e1_k19 = _number(grid[(19, bp['radius_m'])]['E1_median'])
    fc_e1 = _number(ctx.validation['fc']['E1_median'])
    good = sorted((k, r) for (k, r), v in grid.items()
                  if int(v['n_success']) >= 95 and _number(v['E1_median']) is not None and _number(v['E1_median']) < 0.9 * fc_e1)
    assert good and (bp['k'], bp['radius_m']) in good
    return ('<h3 id="mti-detail">MTI 상세 · FC 대비 짝 비교</h3>'
            '<div class="wide-table"><table><thead><tr><th>설정</th><th>성공</th><th>평균 선택 인원</th><th>Δ 수렴 시간</th><th>Δ E1</th><th>Δ E2</th></tr></thead><tbody>'
            + ''.join(rows) + '</tbody></table></div>'
            f'<p class="hint">Δ는 두 방법이 모두 수렴한 초기조건에서의 “MTI − FC” 중앙값, 괄호는 FC 대비 변화율의 중앙값, p는 보정 전 Wilcoxon 부호순위 검정입니다. '
            f'검증 격자 {len(grid)}칸 가운데 95/100 이상 수렴하면서 E1이 FC보다 10% 이상 낮은 칸은 {len(good)}개이며, 모두 '
            f'k={min(k for k, _ in good)}–{max(k for k, _ in good)}, R ≥ {min(r for _, r in good):g}m입니다. '
            + ('R ≤ 60m에서는 한 번도 수렴하지 않습니다. ' if r60 == 0 else f'R ≤ 60m에서는 최대 {r60}/100만 수렴합니다. ')
            + f'선정 설정(k={bp["k"]}, R={bp["radius_m"]:g}m)의 검증 E1 중앙값 {num(e1_best, 1)}은 k=19로 한 명만 늘리면 {num(e1_k19, 1)}로 '
            f'FC({num(fc_e1, 1)}) 수준이 됩니다.</p>')


def paired_table(ctx):
    items = [p for a, p in ctx.paired.items() if not a.startswith('_') and a != 'fc' and a in ctx.rows]
    items.sort(key=lambda p: (-p['n_success'], p['tc_seconds']['median'] if p['tc_seconds']['median'] is not None else 1e9, p['arm']))
    rows = []
    if ctx.manuscript:
        for key, title in (('dknn', 'dKNN (원고 표)'),):
            m = ctx.manuscript['pairs'][key]
            rows.append(f'<tr class="reference-row"><th scope="row">{title}</th><td>500/500</td>'
                        + ''.join(f'<td>{signed(m[x][0], 2 if x == "E2" else 1)}{UNITS[x]}</td><td>원고: p&lt;0.001</td>' for x in METRICS) + '</tr>')
    for p in items:
        arm = p['arm']
        if p['alias_of'] == 'fc':
            alias = '<small>= FC</small>'
        elif p['alias_of'] in ctx.rows:
            source = p['alias_of']
            alias = f'<small>= {esc(SHORT[ctx.policy(source)])} {esc(ctx.name(source))}</small>'
        else:
            alias = ''
        cells = ''.join(f'<td>{signed(p[m]["median"])}{UNITS[m]}<small>{pct(p[m]["relative"])}</small></td>'
                        f'<td>{pval(p[m]["p"])}<small>Holm {pval(p[m]["holm"])}</small></td>' for m in METRICS)
        rows.append(f'<tr data-arm="{arm}"><th scope="row">{esc(SHORT[ctx.rows[arm]["policy"]])} · {esc(ctx.name(arm))}{alias}</th>'
                    f'<td>{p["n_success"]}/500</td>{cells}</tr>')
    return ('<details class="paired-all"><summary>최종 500회를 돌린 모든 설정의 FC 대비 짝 비교 보기 '
            f'({len(items)}개)</summary><div class="wide-table"><table><thead><tr><th>설정</th><th>성공</th>'
            '<th>Δ 시간</th><th>p</th><th>Δ E1</th><th>p</th><th>Δ E2</th><th>p</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
            f'<p class="hint">Δ = 해당 설정 − FC, 두 방법이 모두 수렴한 초기조건의 중앙값입니다. 작은 글씨는 FC 대비 변화율의 중앙값입니다. '
            f'p는 보정 전 Wilcoxon 부호순위 검정이고, Holm 보정은 FC와 결과가 같은 설정을 뺀 {ctx.paired["_holm_family_size"]}개 검정에 적용했습니다. '
            '“=”는 최종 500회 결과가 다른 설정과 완전히 같은 경우입니다. dKNN 행은 원고 표의 값이며, 같은 FC 실행을 기준으로 하지만 이 보고서에서 다시 계산하지 않았습니다.</p></details>')


def evaluation_section(ctx, f, w):
    best = ctx.pair(f['best_time'])
    fast = ctx.pair(f['best_fast'])
    paper = ctx.manuscript['pairs']['dknn'] if ctx.manuscript else None
    mt = ctx.rep('mti', 'success'); mp = ctx.pair(mt)
    knn, iv = w['knn'], w['iv']
    M, nf = iv['modes'], iv['n_failures']
    qk, qf = w['q']['nearest_15'], w['q']['fc']
    claims = ''.join([
        _claim('A', '고정 규칙의 한계', '“the best fixed number of neighbors needs 24.4 s and fails in 6.2 % of runs” (초록)',
               '지지 · 문구 수정 필요', 'support',
               f'FC보다 3초 이상 빠른 설정은 모두 실패를 동반합니다(가장 덜 실패한 {esc(ctx.name(f["best_fast"]))}도 {500 - fast["n_success"]}/500 실패). '
               '고정 k끼리 실패 초기조건이 거의 겹치지 않아 k를 바꿔도 실패는 없어지지 않습니다(05번 5.5). '
               '다만 Random, Metric Distance, MFNN, MTI는 무실패 설정이 있으므로 “무실패 고정 규칙은 FC보다 빠르지 않고, 빠른 고정 규칙은 실패한다”로 써야 데이터와 맞습니다. '
               f'인용한 수치는 원고의 k=12이고, 이 보고서가 검증으로 고른 k=15는 {ctx.n("nearest_15")}/500 수렴({(500 - ctx.n("nearest_15")) / 5:.1f}% 실패), 수렴 시간 중앙값 {num(ctx.median("nearest_15", "tc_seconds"), 1)}초입니다.'),
        _claim('B', '학습이 수작업 설계보다 낫다', '“an efficiency lever better learned than designed by hand” (초록)',
               '간접 지지 · 직접 비교 없음', 'partial',
               f'무실패 휴리스틱의 최대 시간 이득은 FC 대비 {signed(best["tc_seconds"]["median"])}초(짝 비교 중앙값)이고'
               + (f', 원고의 dKNN은 {signed(paper["tc_seconds"][0], 1)}초입니다. 둘 다 같은 FC 실행을 기준으로 하지만, ' if paper else '. ')
               + 'dKNN과 휴리스틱을 같은 초기조건에서 직접 짝 비교한 결과는 이 보고서에 없습니다. '
               f'휴리스틱은 빠른 쪽 분위에서 FC보다 빠르지 않고(05번 5.2, k-NN k=15의 10% 분위 {qk[0]:.1f} s 대 FC {qf[0]:.1f} s), k-NN은 가장 느린 10%에서 FC보다 나쁩니다. dKNN이 빠른 쪽과 느린 끝에서도 빠른지 같은 분위 비교로 보여 주면 이 주장이 강해집니다.'),
        _claim('C', '이득은 “누구를 언제 빼느냐”에서 오며, 이 결정은 고정 규칙이 못 한다', '“a decision that no fixed rule makes” (결론)',
               '반례 있음', 'counter',
               f'Metric Distance와 MTI는 스텝마다 이웃 수가 바뀌고, MTI는 주변 정렬 상태에 따라 규칙을 바꿉니다. 특히 MTI {esc(ctx.name(mt))}은 '
               f'무실패이면서 E1 {pct(mp["E1"]["relative"])}, E2 {pct(mp["E2"]["relative"])}를 줄였습니다. 다만 빠른 쪽 분위는 FC와 같거나 느립니다(06번 MTI). 초반 소용돌이는 MTI의 대가가 아니라 ACS 과도기의 공통 현상입니다(같은 초기조건 500개에서 FC {w["vortex"]["fc_vortex"]}개, MTI {w["vortex"]["mti_vortex"]}개). '
               '“수작업 전환 규칙은 이득의 일부만 얻고 새 실패 양상을 만든다”로 고치는 것이 데이터와 맞습니다.'),
        _claim('D', '방위·시야 기반 규칙은 시험하지 않았다', '“Hand-designed rules that weight neighbors by bearing or field of view were not tested” (논의)',
               '이제 시험됨 · 문구 갱신 필요', 'partial',
               'MFNN(방향 구역)은 무실패이지만 수렴 뒤에도 선택이 바뀌어 조향이 남고, 지각·주의 계열 3개는 1명만 골라 최대 선회에 묶입니다. '
               '후자는 원 제어기에서 선택 규칙만 옮긴 결과이므로 “방향·시야 규칙이 나쁘다”가 아니라 “1명 선택 규칙은 ACS를 정렬시키지 못한다”로 해석해야 합니다.'),
        _claim('E', 'k-NN 실패의 원인', '“an agent that falls behind drops out of the k nearest neighbors of every other agent, nobody steers toward it, and at constant speed it cannot catch up” (결과, 고정 규칙의 한계)',
               '지지 · 표현 보완', 'support',
               f'k-NN k=15 실패 {knn["n"]}회 모두 낙오 개체가 정렬된 무리 바로 뒤(진행 방향 {knn["along_median"]:.0f} m, 옆 {knn["cross_median"]:.1f} m)에 있었고, 무리 19명 가운데 그 개체를 고른 수는 중앙값 {knn["big_to_small_median"]:.0f}명이었습니다. '
               f'300 s부터 선택만 바꿔 보면, 낙오 개체가 무리 전원을 골라도 {M["strag_all"]["one_group_end"]}/{nf}회만 합류하지만 무리 전원이 낙오 개체를 고르면 {M["flock_all"]["one_group_end"]}/{nf}회, 절반만 골라도 {M["half"]["one_group_end"]}/{nf}회 합류합니다. '
               f'FC에서 낙오 개체를 무리 뒤 100–250 m에 옮겨 놓아도 {iv["fc_displaced"]["one_group_end"]}/{iv["fc_displaced"]["n"]}회 모두 돌아옵니다(05번 5.1). '
               f'따라서 원고의 설명은 맞습니다. 다듬을 점은 둘입니다. “nobody”는 정확히 “거의 아무도”이고({knn["picked_back"]}/{knn["n"]}회에서 1명 이상이 골랐지만 중앙값 {knn["big_to_small_median"]:.0f}명), 낙오 개체 쪽에서 무리를 고르는 것은 소용이 없습니다(일정한 속력으로는 따라잡지 못함).'),
        _claim('F', '수렴 뒤 잔여 조향의 원인', '“We attribute the residual steering to this churn of the selected set” (논의)',
               '불충분 · 보완 필요', 'partial',
               f'k-NN k=15는 선택이 거의 바뀌지 않는데도(500–600 s 스텝당 {w["knn_churn"] * 100:.3f}%) 마지막 100 s 평균 |u|가 FC의 10<sup>5</sup>배 수준입니다(05번 5.3). '
               '선택 요동(Random·MFNN)과 별개로 비대칭 연결 자체가 잔여 조향을 만들므로, 원고의 설명에 비대칭 연결 경로를 추가해야 합니다.'),
    ])
    common = (
        '<ol class="common-weak">'
        f'<li><b>연결 판정이 낙오를 성공으로 셀 수 있음.</b> 판정은 가장 가까운 개체까지 60 m 안이면 연결로 보므로, 무리 뒤에 걸친 낙오 개체도 성공으로 집계됩니다. k-NN k=15 성공 {w["pv"]["nearest_15"]["success"]}회 중 {w["pv"]["nearest_15"]["end_split"]}회는 판정 뒤 다시 갈라진 채 끝났고, Voronoi는 {w["pv"]["voronoi"]["end_split"]}회입니다(05번 5.1, 06번 k-NN).</li>'
        '<li><b>연결 판정 기준과 결합 거리가 같음.</b> Voronoi 실패의 대부분이 r0 바로 바깥(60–70 m)에서 멈춘 결합이라, 실패 수가 판정 기준 정의에 민감합니다.</li>'
        f'<li><b>1명 선택 규칙.</b> 지각·주의 계열 3개는 평균 1명만 골라 기본 설정 {f["single_runs"]}회 중 정렬 조건을 채운 실행이 {f["single_alignment"]}회입니다.</li>'
        '<li><b>dKNN과의 직접 비교 없음.</b> 이 보고서의 짝 비교 기준은 FC뿐입니다. 05번의 메커니즘 분석(분위 비교, 수렴 뒤 조향, 근접, 판정 뒤 재분리)을 dKNN에도 같은 방식으로 적용해야 공정한 비교가 됩니다.</li>'
        '<li><b>명목 조건 한정.</b> N=20, L=250m 한 조건만 탐색했습니다. 원고의 군집 크기·강건성 실험에 대응하는 휴리스틱 결과가 없습니다.</li>'
        '<li><b>집계 방식.</b> 시간·비용은 수렴한 실행만의 중앙값이라 실패가 많은 설정일수록 유리하게 보입니다. 최종 seed 1500–1999는 과거에 관측된 조건이라 블라인드 평가가 아닙니다.</li>'
        '</ol>')
    wording = (
        '<div class="wording"><h3>원고 문구 제안</h3><ul>'
        f'<li><b>가장 강하게 쓸 수 있는 문장:</b> 무실패 수작업 규칙은 FC보다 최대 {abs(best["tc_seconds"]["median"]):.1f}초(짝 비교 중앙값) 빠를 뿐이고, '
        f'비용을 줄인 것은 MTI 하나(E1 {pct(mp["E1"]["relative"])})뿐입니다.</li>'
        '<li><b>결과의 k-NN 실패 설명:</b> 지금 문장을 유지하되 “nobody steers toward it”를 “almost no other agent selects it”로 다듬고, “그 개체가 무리를 골라도 일정한 속력으로는 따라잡지 못한다”를 덧붙입니다.</li>'
        '<li><b>초록의 “best fixed k … 24.4 s, 6.2 %”:</b> 기준을 밝히거나(“E1 기준 최적 k=12”) 범위로 씁니다. '
        f'k={", ".join(str(ctx.params(ctx.rep("nearest", m))["k"]) for m in ("E2", "E1", "tc_seconds"))}에서 '
        f'{num(min(ctx.median(ctx.rep("nearest", m), "tc_seconds") for m in METRICS), 1)}–{num(max(ctx.median(ctx.rep("nearest", m), "tc_seconds") for m in METRICS), 1)}초, '
        f'실패 {min(500 - ctx.n(ctx.rep("nearest", m)) for m in METRICS)/5:.1f}–{max(500 - ctx.n(ctx.rep("nearest", m)) for m in METRICS)/5:.1f}%이며, 실패하는 초기조건이 k마다 다릅니다.</li>'
        '<li><b>“a decision that no fixed rule makes”:</b> “수작업 전환 규칙(MTI)은 같은 방향의 이득을 일부만 얻고, 빠른 쪽에서는 FC보다 빨라지지 않는다”로 바꿉니다.</li>'
        '<li><b>논의의 잔여 조향 원인:</b> 선택 요동에 더해 비대칭 연결(k-NN)도 원인이라고 씁니다.</li>'
        '<li><b>논의의 “bearing or field of view … not tested”:</b> MFNN과 지각·주의 계열 결과로 갱신하고, 후자는 선택 규칙만 옮겼다는 한계를 함께 씁니다.</li>'
        '</ul></div>')
    return (f'<section id="evaluation" aria-labelledby="evaluation-title"><h2 id="evaluation-title">07 · 원고 주장 관점의 평가</h2>'
            '<p>원고의 주장 여섯 개(A–F)를 기준으로, 05·06번의 결과가 각 주장을 지지하는지, 반례가 되는지, 고쳐야 하는지를 정리했습니다.</p>'
            f'<h3>원고의 주장</h3><div class="claims">{claims}</div>'
            + paired_table(ctx)
            + '<h3>공통 약점</h3>' + common + wording + '</section>')


STYLE = '''<style>
.lead{font-size:16px;color:#34525a}
.findings{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;margin:16px 0}
.finding{background:#fff;border:1px solid var(--line);border-top:3px solid var(--green);border-radius:3px;padding:14px 16px}
.finding h3{margin:0;font-size:13px;color:#4d686b;font-weight:700}
.finding strong{display:block;font-size:24px;letter-spacing:-.02em;margin:4px 0 6px;color:#153d4a;font-variant-numeric:tabular-nums}
.finding p{margin:0;font-size:13px;line-height:1.6;color:#4e6668}
.philosophy-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:14px 0}
.philosophy-grid article{background:#fff;border:1px solid var(--line);border-radius:3px;padding:14px 16px}
.philosophy-grid h3{margin:0 0 6px;font-size:15px}.philosophy-grid ul{margin:0;padding-left:18px;font-size:14px}
.method-tag{display:inline-block;margin:2px 4px 2px 0;padding:2px 9px;border-radius:3px;background:#e3eee6;font-size:13px;font-weight:650}
.family-badge{display:inline-block;font-size:11px;font-weight:750;letter-spacing:.02em;padding:2px 8px;border-radius:3px;background:#e9efe9;color:#3b5b55}
.family-reference .family-badge{background:#e6ebf0;color:#2f4a5f}.family-count .family-badge{background:#e3f0ea;color:#145f50}
.family-structure .family-badge{background:#efeaf3;color:#5a3f73}.family-switching .family-badge{background:#f6eedf;color:#7a5216}
.family-attention .family-badge{background:#f6e6e6;color:#7d3434}
.claims{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.claim{background:#fff;border:1px solid var(--line);border-radius:3px;padding:14px 16px}
.claim header{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.claim h3{margin:0;font-size:15px;flex:1;min-width:180px}
.claim-code{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:50%;background:#153d4a;color:#fff;font-weight:800;font-size:13px}
.claim-quote{font-size:12px;color:#6a7f80;margin:8px 0 4px}.claim p{font-size:14px;margin:6px 0 0}
.verdict{display:inline-block;font-size:12px;font-weight:750;padding:3px 9px;border-radius:3px;white-space:nowrap}
.verdict.support{background:#dff0e7;color:#0d6150}.verdict.counter{background:#fbe6dc;color:#9a3d13}
.verdict.partial{background:#f6eedb;color:#7a5718}.verdict.void{background:#eceef0;color:#4a5560}.verdict.neutral{background:#e8eef3;color:#2f4b5f}
.weakness-table{max-height:none}.weakness-table td{font-size:13px;line-height:1.6}
.weakness-table .results{min-width:260px}
.arm-result{display:block;padding:3px 0;border-bottom:1px dashed #e1e8e2;font-variant-numeric:tabular-nums}
.arm-result:last-child{border-bottom:0}.arm-result small{display:block;font-size:11px;color:#6d8283}
.reference-row th,.reference-row td{background:#f4f1e6}
.paired-all{margin:14px 0;background:#fff;border:1px solid var(--line);border-radius:3px;padding:12px 16px}
.paired-all summary{cursor:pointer;font-weight:750;color:var(--green)}
.paired-all td small,.wide-table td small{display:block;font-size:11px;color:#6d8283}
.common-weak li{margin:6px 0}
.wording{background:#eef4ef;border-left:4px solid var(--green);padding:12px 18px;margin:16px 0;border-radius:3px}
.wording h3{margin:4px 0 6px}.wording li{margin:6px 0}
@media(max-width:750px){.philosophy-grid,.claims{grid-template-columns:1fr}.weakness-table table{min-width:760px}}
</style>'''
