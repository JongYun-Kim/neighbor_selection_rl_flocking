"""Verify the visual report: structure, English names, selections, displayed values, evaluation numbers and controls.

Run with the system python that has lxml: python3 -m eval.heuristic_visual_report_verify
Paired statistics are recomputed here with the standard library from the episode
CSVs, independently of the report builder.
"""
import base64
import csv
import json
import math
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

from lxml import html

from eval.heuristic_active_fixed_reference import ARM as ACTIVE_FIXED_ARM, load_reference
from eval.heuristic_report_extension import current_nonfc_rows, load_wide
from eval.heuristic_report_names import FAMILY, ORDER, SHORT

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'artifacts/heuristic_study_20261103'
REPORT = STUDY / 'HEURISTIC_REPORT_VISUAL_KO.html'
EXTRA = STUDY / 'extra_five_parameter_sweep_20261105'
EXTRA_POLICIES = ['mti', 'active_search', 'motion_salience', 'gazing_preference', 'visual_attention']
GROUPS = ('all_nonfc', 'all', 'default')
SECTIONS = ['summary', 'philosophy', 'algorithms', 'experiment-protocol', 'basic-results', 'mechanisms', 'rule-weaknesses',
            'evaluation', 'optimal-results', 'parameter-sweep', 'trajectory-cases', 'search-space', 'expanded-search', 'sources']
EVIDENCE = STUDY / 'weakness_evidence_20261119'
SPREAD = STUDY / 'random_spread_20261119'
SNAPSHOT = STUDY / 'straggler_snapshot_20261119'
VORTEX = STUDY / 'mti_vortex_20261119'
CASES = STUDY / 'case_snapshots_20261120'
FIGURES = {**{k: EVIDENCE for k in ('fig_trailing', 'fig_tail', 'fig_residual', 'fig_distance', 'fig_farthest', 'fig_voronoi', 'fig_mti', 'fig_mst', 'fig_single')},
           **{k: SPREAD for k in ('fig_random_spread_bars', 'fig_random_spread_paths', 'fig_random_spread_repeats')},
           'fig_straggler_snapshot': SNAPSHOT, 'fig_knn_fail_snapshot': SNAPSHOT,
           **{k: VORTEX for k in ('fig_mti_switch', 'fig_mti_vortex_pairs', 'fig_mti_vortex_examples', 'fig_mti_vortex_counts')},
           **{k: CASES for k in ('fig_farthest_align', 'fig_voronoi_boundary')}}
DEFAULT_ARMS = {'fc': 'fc', 'random': 'random_0p5', 'distance': 'distance_60p0', 'nearest': 'nearest_12',
                'farthest': 'farthest_12', 'highest_degree': 'highest_degree_12', 'voronoi': 'voronoi',
                'mfnn': 'mfnn_13', 'mti': 'extra_mti', 'motion_salience': 'extra_motion_salience',
                'active_search': ACTIVE_FIXED_ARM, 'gazing_preference': 'extra_gazing_preference',
                'visual_attention': 'extra_visual_attention'}
LEGACY_NAMES = ['전체 이웃', '무작위', '거리 반경', '가까운 이웃', '먼 이웃', '연결 차수', '보로노이', '방향 구역',
                '거리·개수 전환', '방향 변화 이력', '움직임 집중', '선호 시선', '시각적 주목도']


def rows(path, key):
    with path.open(encoding='utf-8', newline='') as f:
        return {row[key]: row for row in csv.DictReader(f)}


def episodes(path, arms):
    out = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['arm_id'] in arms and row.get('split', 'final') in ('final', ''):
                out.setdefault(row['arm_id'], {})[int(row['seed'])] = row
    return out


def paired_medians(arm_runs, fc_runs):
    result = {}
    both = [s for s in fc_runs if int(float(arm_runs[s]['success'])) and int(float(fc_runs[s]['success']))]
    for metric in ('tc_seconds', 'E1', 'E2'):
        diff = [float(arm_runs[s][metric]) - float(fc_runs[s][metric]) for s in both]
        result[metric] = statistics.median(diff) if diff else None
    return result


def main():
    tree = html.parse(str(REPORT))
    active_fixed = load_reference(STUDY)

    # Identifiers, links and section order.
    ids = tree.xpath('//*[@id]/@id')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate HTML element ID')
    for href in tree.xpath('//a[@href]/@href'):
        parsed = urlsplit(href)
        if parsed.scheme or parsed.netloc:
            continue
        target = (REPORT.parent / unquote(parsed.path)).resolve() if parsed.path else REPORT
        if not target.is_file():
            raise ValueError(f'Missing local link: {href}')
        if target == REPORT and parsed.fragment and parsed.fragment not in ids:
            raise ValueError(f'Missing local anchor: {href}')
    order = [s.get('id') for s in tree.xpath('//main/section')]
    if order != SECTIONS:
        raise ValueError(f'Unexpected section order: {order}')
    nav = [a.get('href')[1:] for a in tree.xpath('//nav[@class="visual-nav"]/a')]
    if not set(nav) <= set(SECTIONS) or not {'mechanisms', 'rule-weaknesses', 'evaluation'} <= set(nav):
        raise ValueError('Navigation does not match sections')

    # English names everywhere a method is labelled.
    labels = tree.xpath('//*[local-name()="svg"]//*[local-name()="text"][@class="label"]/text()')
    options = tree.xpath('//select[@id="method"]/option/text()')
    for text in labels + options:
        if any(name in text for name in LEGACY_NAMES):
            raise ValueError(f'Legacy Korean method name remains: {text}')
    trajectory = json.loads(tree.xpath('//script[@id="trajectory-data"]/text()')[0])
    if any(item['name'] != SHORT[policy] for policy, item in trajectory['coverage'].items()):
        raise ValueError('Trajectory viewer names are not English')
    if any(case['name'] != SHORT[case['policy']] for case in trajectory['cases']):
        raise ValueError('Trajectory case names are not English')

    # Philosophy: every method in exactly one family.
    members = tree.xpath('//*[@id="philosophy"]//*[@data-family-member]')
    seen = Counter(m.get('data-family-member') for m in members)
    if set(seen) != set(ORDER) or any(v != 1 for v in seen.values()):
        raise ValueError('Family table must list each method once')
    for m in members:
        family = m.xpath('ancestor::tr[1]/@data-family')[0]
        if FAMILY[m.get('data-family-member')] != family or m.text_content() != SHORT[m.get('data-family-member')]:
            raise ValueError('Family table entry is wrong')

    # Cards: one grid, ordered by family, English titles, verified default outcomes.
    prior_final = rows(STUDY / 'final/summary.csv', 'arm_id')
    defaults = rows(STUDY / 'extra_five_nominal_20261105/summary.csv', 'policy')
    default_rows = {arm: prior_final[arm] for arm in DEFAULT_ARMS.values() if arm in prior_final}
    default_rows.update({'extra_' + p: defaults[p] for p in EXTRA_POLICIES})
    default_rows[ACTIVE_FIXED_ARM] = active_fixed['final']
    grids = tree.xpath('//*[@id="algorithms"]//*[contains(concat(" ",normalize-space(@class)," ")," algorithm-grid ")]')
    cards = grids[0].xpath('./article[contains(concat(" ",normalize-space(@class)," ")," algorithm-card ")]') if len(grids) == 1 else []
    if [c.get('data-policy') for c in cards] != ORDER:
        raise ValueError('Expected 13 method cards in family order in one grid')
    for card in cards:
        policy = card.get('data-policy')
        if card.xpath('.//h3/text()') != [SHORT[policy]]:
            raise ValueError(f'Card title is not the English name: {policy}')
        dd = card.xpath('.//dd[@data-default-arm]')[0]
        arm = dd.get('data-default-arm')
        if arm != DEFAULT_ARMS[policy] or f"{default_rows[arm]['n_success']}/500" not in dd.text_content():
            raise ValueError(f'Card default outcome is wrong: {policy}')

    # Parameter sweeps.
    figures = tree.xpath('//div[contains(concat(" ",normalize-space(@class)," ")," sweep ")]')
    if len(figures) != 11:
        raise ValueError('Expected 11 parameter panels')
    for key in ('nearest', 'farthest', 'highest_degree', 'distance', 'random', 'mfnn'):
        src = tree.xpath(f'//*[@id="sweep-{key}"]//img/@src')[0]
        if base64.b64decode(src.split(',', 1)[1], validate=True) != (STUDY / f'figures/{key}_parameter_sweep.png').read_bytes():
            raise ValueError(f'Embedded figure differs: {key}')

    # Comparison charts: arms, values and FC equivalence.
    wide = load_wide(STUDY)
    assert wide and wide.get('kind') == 'dense_same_axes' and wide.get('mti')
    extra_final = dict(rows(EXTRA / 'final/summary.csv', 'arm_id'))
    extra_final.update(wide['final'])
    selected = wide['selection']['families']
    nonfc_dir = STUDY / 'non_fc_optima_20261105'
    nonfc_final = rows(nonfc_dir / 'summary.csv', 'arm_id')
    with (nonfc_dir / 'selection.csv').open(encoding='utf-8', newline='') as f:
        nonfc_selection = {(x['policy'], x['objective'], x['success_floor_percent']): x['arm_id']
                           for x in current_nonfc_rows(STUDY, list(csv.DictReader(f)), wide)}
    prior_plan = json.loads((STUDY / 'frozen_selection.json').read_text())
    reused_fc = {'random_1p0', 'nearest_19', 'farthest_19', 'highest_degree_19'}
    if not reused_fc.issubset({x['arm_id'] for x in prior_plan['final_specs'] if x['alias_of'] == 'fc'}):
        raise ValueError('FC-reused arm provenance differs')
    if json.loads((EXTRA / 'RESULTS_INTEGRITY.json').read_text()).get('mst_k19_c350_matches_fc_series') != 500:
        raise ValueError('MST FC comparison not verified')
    note = tree.xpath('//aside[contains(concat(" ",normalize-space(@class)," ")," fc-equivalence ")]')
    if len(note) != 1 or len(note[0].xpath('.//div[contains(@class,"fc-equivalence-grid")]/div')) != 5:
        raise ValueError('FC equivalence explanation is missing')
    with (STUDY / 'metric_optima_20261104/by_metric.csv').open(encoding='utf-8', newline='') as f:
        opt = {(r['success_floor_percent'], r['policy'], r['objective']): r['arm_id'] for r in csv.DictReader(f)}

    def lookup(arm):
        return prior_final.get(arm) or extra_final.get(arm) or nonfc_final.get(arm) or default_rows.get(arm)

    def is_fc_alias(policy, result):
        if result is None or 'parameters_json' not in result:
            return False
        p = json.loads(result['parameters_json'])
        if policy == 'random':
            return p.get('selection_probability') == 1.0
        if policy in ('nearest', 'farthest'):
            return p.get('k', 0) >= 19
        if policy == 'highest_degree':
            return p.get('beta', 0) >= 19
        if policy == 'motion_salience':
            return (p['k_neighbors'] >= 19 and p['time_interval'] == 1 and p['scaling_factor'] == 100
                    and p['motion_salience_threshold'] >= 100 * math.pi)
        return False

    all_validation = dict(rows(STUDY / 'validation/summary.csv', 'arm_id'))
    all_validation.update(wide['validation'])

    def vnum(row, key):
        return float(row[key]) if row.get(key) not in ('', None) else None

    def expected_ties(policy, metric, floor, group, arm):
        """Other settings of the method equal to the selected one on the selection criteria (independent of the builder)."""
        if not arm or group == 'default' or policy in ('fc', 'voronoi', 'active_search'):
            return []
        mine = all_validation[arm]
        out = []
        for other, row in all_validation.items():
            if other == arm or row['policy'] != policy or (group == 'all_nonfc' and is_fc_alias(policy, row)):
                continue
            if metric == 'success':
                same = row['n_success'] == mine['n_success'] and vnum(row, 'tc_seconds_median') == vnum(mine, 'tc_seconds_median')
            else:
                eligible = int(row['n_success']) >= max(int(floor), 1) and vnum(row, metric + '_median') is not None
                same = eligible and vnum(row, metric + '_median') == vnum(mine, metric + '_median')
            if same:
                out.append(other)
        return sorted(out)

    tie_rows = tree.xpath('//*[@id="basic-results"]//tr[@data-tie-policy]')
    if [t.get('data-tie-policy') for t in tie_rows] != [p for p in ORDER if p not in ('fc', 'voronoi', 'active_search')]:
        raise ValueError('Tie table must cover every tunable method')
    for t in tie_rows:
        policy = t.get('data-tie-policy')
        cands = [r for r in all_validation.values() if r['policy'] == policy and not is_fc_alias(policy, r)]
        best = max(int(r['n_success']) for r in cands)
        if t.get('data-max-success') != str(best) or t.get('data-n-top') != str(sum(int(r['n_success']) == best for r in cands)):
            raise ValueError(f'Tie table counts differ: {policy}')
        if best:
            arm = t.get('data-chosen')
            if arm != (nonfc_selection[(policy, 'success', '0')] or '') or t.get('data-time-ties') != '|'.join(expected_ties(policy, 'success', 'any', 'all_nonfc', arm)):
                raise ValueError(f'Tie table selection differs: {policy}')

    charts = tree.xpath('//*[contains(concat(" ",normalize-space(@class)," ")," comparison-chart ")]')
    if len(charts) != 39:
        raise ValueError('Expected 39 comparison states')
    states = Counter()
    for chart in charts:
        group, floor = chart.get('data-group'), chart.get('data-floor')
        if group not in GROUPS or floor not in ('any', '0', '90', '95', '100'):
            raise ValueError('Unknown comparison state')
        graph_rows = chart.xpath('.//*[local-name()="g"][@data-policy]')
        if [x.get('data-policy') for x in graph_rows] != ORDER:
            raise ValueError(f'Wrong methods or order in group {group}')
        metric = graph_rows[0].get('data-objective')
        if metric not in ('success', 'tc_seconds', 'E1', 'E2') or (floor == 'any') != (metric == 'success'):
            raise ValueError('Incorrect metric or floor')
        states[(group, floor, metric)] += 1
        for graph_row in graph_rows:
            policy = graph_row.get('data-policy')
            if graph_row.xpath('./*[local-name()="text"][@class="label"]/text()') != [SHORT[policy]]:
                raise ValueError(f'Chart label is not the English name: {policy}')
            if policy == 'active_search':
                arm, result = ACTIVE_FIXED_ARM, active_fixed['final']
                if '고정 규칙' not in graph_row.text_content() or graph_row.get('data-validation-success') != '0':
                    raise ValueError('Active Search fixed reference label or count incorrect')
            elif group == 'default':
                arm = DEFAULT_ARMS[policy]
                result = lookup(arm)
            elif group == 'all_nonfc' and policy != 'fc':
                arm = nonfc_selection[(policy, metric, '0' if metric == 'success' else floor)] or None
                result = lookup(arm) if arm else None
            elif policy in selected:
                family = selected[policy]
                arm = family['success'] if metric == 'success' else family['floors'][floor][metric]
                result = extra_final[arm] if arm else None
            elif policy in ('fc', 'voronoi'):
                arm, result = policy, prior_final[policy]
            else:
                arm = (prior_plan['families'][policy]['representatives']['tc_seconds'] if metric == 'success'
                       else opt[(floor, policy, metric)])
                result = prior_final[arm]
            if graph_row.get('data-arm') != (arm or ''):
                raise ValueError(f'Incorrect selected arm: {group} {floor} {metric} {policy}')
            # Settings that tie exactly with the selected one on the selection criteria must be listed.
            want_ties = expected_ties(policy, metric, floor, group, arm)
            if graph_row.get('data-tied-arms', '') != '|'.join(want_ties):
                raise ValueError(f'Tied settings not stated correctly: {group} {floor} {metric} {policy}')
            if bool(want_ties) != ('동률:' in graph_row.text_content()):
                raise ValueError(f'Tie note missing or spurious: {group} {floor} {metric} {policy}')
            alias = is_fc_alias(policy, result) and policy != 'active_search'
            if graph_row.get('data-fc-equivalent') != str(alias).lower() or ('FC 동일' in graph_row.text_content()) != alias:
                raise ValueError(f'Incorrect FC-equivalence label: {arm}')
            if group == 'all_nonfc' and alias:
                raise ValueError('FC-equivalent setting shown in the FC-excluded view')
            if result is None:
                if graph_row.get('data-final-success') or '미선정' not in graph_row.text_content():
                    raise ValueError('A missing candidate was shown as a result')
                continue
            if graph_row.get('data-final-success') != str(int(float(result['n_success']))):
                raise ValueError(f'Incorrect success count: {arm}')
            value = result['success_rate' if metric == 'success' else metric + '_median']
            expected = ('수렴 없음' if not value else f'{float(value) * 100:.1f}%' if metric == 'success'
                        else f'{float(value):.2f}' + ('초' if metric == 'tc_seconds' else ''))
            if graph_row.xpath('./*[local-name()="text"][@class="value"]/text()') != [expected]:
                raise ValueError(f'Incorrect displayed value: {arm}, {metric}')
            # Every chart shows the other three final-500 criteria of the same setting.
            for aux, unit in (('success_rate', '%'), ('tc_seconds', 's'), ('E1', ''), ('E2', '')):
                shown = graph_row.xpath(f'./*[local-name()="text"][@data-aux-metric="{aux}"]/text()')
                if aux == ('success_rate' if metric == 'success' else metric):
                    if shown:
                        raise ValueError(f'Primary metric repeated as auxiliary: {arm}, {aux}')
                    continue
                stored = result.get('success_rate' if aux == 'success_rate' else aux + '_median')
                want = (f'{float(stored) * 100:.1f}%' if aux == 'success_rate' else f'{float(stored):.2f}{unit}') if stored not in (None, '') else None
                if shown != ([want] if want else []):
                    raise ValueError(f'Incorrect auxiliary {aux}: {arm}, {metric}, {shown} != {want}')
    for group in GROUPS:
        for metric in ('success', 'tc_seconds', 'E1', 'E2'):
            for floor in (('any',) if metric == 'success' else ('0', '90', '95', '100')):
                if states[(group, floor, metric)] != 1:
                    raise ValueError('Missing or duplicate comparison state')

    # Search space and heatmaps.
    validation = wide['validation']
    current_counts = Counter(row['policy'] for row in rows(STUDY / 'validation/summary.csv', 'arm_id').values())
    for policy in EXTRA_POLICIES:
        current_counts[policy] = sum(row['policy'] == policy and (policy != 'active_search' or json.loads(row['parameters_json'])['time_window'] >= 2)
                                     for row in validation.values())
    space = tree.xpath('//*[@data-search-policy]')
    if [r.get('data-search-policy') for r in space] != ORDER:
        raise ValueError('Search-space rows must follow the method order')
    for row in space:
        if int(row.get('data-expanded-count')) != current_counts[row.get('data-search-policy')]:
            raise ValueError('Search-space count differs')
    for policy in EXTRA_POLICIES:
        found = tree.xpath(f'//*[@id="sweep-{policy}"]//*[@data-arm]/@data-arm')
        expected = [k for k, row in validation.items() if row['policy'] == policy]
        if len(found) != len(expected) or set(found) != set(expected):
            raise ValueError(f'Missing validation candidates: {policy}')
    mti_heat = tree.xpath('//*[@data-heatmap-policy="mti"]')
    expected = {k: r for k, r in validation.items() if r['policy'] == 'mti'}
    if len(mti_heat) != len(expected) or {c.get('data-heatmap-arm') for c in mti_heat} != set(expected):
        raise ValueError('MTI heatmap cells differ')
    heat = tree.xpath('//*[@data-heatmap-arm][not(@data-heatmap-policy)]')
    if len(heat) != sum(r['policy'] == 'motion_salience' for r in validation.values()):
        raise ValueError('MST heatmap cells differ')

    # Weakness evidence: hashes, embedded figures and statistics recomputed from the episode metrics.
    import hashlib
    for folder in (EVIDENCE, SPREAD, SNAPSHOT, VORTEX, CASES):
        manifest = json.loads((folder / 'MANIFEST.json').read_text())
        for name, digest in manifest['files'].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Evidence file changed: {folder.name}/{name}')
    for key, folder in FIGURES.items():
        src = tree.xpath(f'//figure[@id="{key}"]/img/@src')
        if len(src) != 1 or base64.b64decode(src[0].split(',', 1)[1]) != (folder / f'{key}.png').read_bytes():
            raise ValueError(f'Evidence figure missing or different: {key}')
    if tree.xpath('//figure[@id="fig_easy_seeds"]') or '쉬운 1/3' in tree.xpath('string(//body)'):
        raise ValueError('The FC-tercile split was removed and must not reappear')
    cards = tree.xpath('//*[@id="rule-weaknesses"]//article[contains(concat(" ",normalize-space(@class)," ")," rule-card ")]')
    if [c.get('data-policy') for c in cards] != ORDER or any(len(c.xpath('.//ol/li')) < 1 for c in cards):
        raise ValueError('Each method needs a weakness card with at least one item, in method order')
    traj = [json.loads(line) for line in (EVIDENCE / 'data/traj_metrics.jsonl').open()]
    knn_fail = [r for r in traj if r['arm'] == 'nearest_15' and 'small_along' in r]
    single = sum(r['final_sizes'][1:] == [1] for r in knn_fail)
    picked = sum(r['big_to_small'] > 0 for r in knn_fail)
    behind = sum(r['small_along'] < 0 and abs(r['small_along']) > abs(r['small_cross']) for r in knn_fail)
    mech = tree.xpath('string(//*[@id="mechanisms"])')
    iv = json.loads((EVIDENCE / 'data/interventions.json').read_text())
    joined = {m: sum(r['n_comp_end'] == 1 for r in iv['interventions'] if r['mode'] == m) for m in ('strag_all', 'half', 'flock_all', 'fc')}
    n_iv = len(iv['failures'])
    knn_runs = episodes(STUDY / 'final/episodes.csv', {'nearest_15', 'fc'})
    def quantiles(runs):                       # failures count as slower than 600 s; inverted-CDF quantiles
        t = sorted(float(r['tc_seconds']) if int(float(r['success'])) else math.inf for r in runs.values())
        return [t[math.ceil(q * len(t)) - 1] for q in (.1, .5, .75)]
    qk, qf = quantiles(knn_runs['nearest_15']), quantiles(knn_runs['fc'])
    for phrase in (f'실패 {len(knn_fail)}회 가운데 {single}회가 한 대 낙오', f'{picked}/{len(knn_fail)}회에서는 1명 이상이 골랐지만', f'{behind * 100 // len(knn_fail)}%가 바로 뒤',
                   f'낙오 개체가 무리 전원을 골라도 돌아오지 못했습니다({joined["strag_all"]}/{n_iv})', f'전원이 고르면 {joined["flock_all"]}/{n_iv}회 합류',
                   f'모두 FC로 바꿔도 {joined["fc"]}/{n_iv}회 합류', f'k-NN k=15는 10% 분위가 {qk[0]:.1f} s(FC {qf[0]:.1f} s), 중앙값이 {qk[1]:.1f} s(FC {qf[1]:.1f} s), 75% 분위가 {qk[2]:.1f} s(FC {qf[2]:.1f} s)'):
        if phrase not in mech:
            raise ValueError(f'Mechanism text does not match recomputed statistic: {phrase}')
    if len(knn_fail) != n_iv or n_iv != sum(not int(float(r['success'])) for r in knn_runs['nearest_15'].values()):
        raise ValueError('k=15 failures, re-simulations and interventions must cover the same runs')
    rep = json.loads((SPREAD / 'repeats.json').read_text())
    times = sorted(rep['1915']['repeat_tc'])
    if f'seed 1915 {times[0]:.0f}–{times[-1]:.0f} s' not in tree.xpath('string(//*[@id="weak-random"])'):
        raise ValueError('Random repeated-draw range differs')
    import numpy as np                         # vortex counts recomputed from the stored milling series
    vz = np.load(VORTEX / 'series.npz')
    def vortex_peak(m):
        return np.convolve(m[:150], np.ones(10) / 10, mode='valid').max()
    fpk = np.array([vortex_peak(m) for m in vz['fc__mill']])
    mpk = np.array([vortex_peak(m) for m in vz['mti__mill']])
    vtext = tree.xpath('string(//*[@id="weak-mti"])')
    for phrase in (f'소용돌이(0.5 이상)가 생긴 초기조건은 FC {(fpk >= .5).sum()}개, MTI {(mpk >= .5).sum()}개',
                   f'MTI만 소용돌이가 생긴 초기조건이 {((mpk >= .5) & (fpk < .3)).sum()}개', f'FC만 소용돌이가 생긴 초기조건이 {((fpk >= .5) & (mpk < .3)).sum()}개'):
        if phrase not in vtext:
            raise ValueError(f'MTI vortex statistic differs: {phrase}')
    mti_eps = episodes(STUDY / 'mti_dense_20261112/final/episodes.csv', {'mti_k18_r190'})['mti_k18_r190']
    switch_rate = sorted(r['mode_switches'] / 20 / float(mti_eps[r['seed']]['tc_seconds']) for r in traj if r['arm'] == 'mti_k18_r190')
    if f'초당 중앙값 {(switch_rate[249] + switch_rate[250]) / 2:.2f}회' not in vtext:
        raise ValueError('MTI switch rate differs')
    snap = json.loads((SNAPSHOT / 'snapshot.json').read_text())['nearest_15']
    stored15 = knn_runs['nearest_15'][snap['seed']]
    if abs(float(stored15['tc_seconds']) - snap['tc']) > 1e-9 or f'{snap["gap_at_onset_m"]:.1f} m로 내려간 순간 수렴으로 판정' not in tree.xpath('string(//*[@id="weak-nearest"])'):
        raise ValueError('k-NN snapshot example differs')
    vgaps = [r['gap_min_end'] for r in traj if r['arm'] == 'voronoi' and 'gap_min_end' in r]
    share = round(100 * sum(60 < g <= 70 for g in vgaps) / len(vgaps))
    if f'실패 {len(vgaps)}회 중 {share}%가 무리와 60–70 m' not in tree.xpath('string(//*[@id="weak-voronoi"])'):
        raise ValueError('Voronoi boundary statistic differs')
    mst = [r for r in traj if r['arm'] == 'mst_k19_c300']
    if f'집중 진입이 0회인 {sum(r["mode_entries"] == 0 for r in mst)}회' not in tree.xpath('string(//*[@id="weak-motion_salience"])'):
        raise ValueError('MST focus statistic differs')

    # Quoted outcomes and recomputed paired differences.
    for span in tree.xpath('//span[@class="arm-result"]'):
        arm = span.get('data-arm')
        result = lookup(arm)
        if result is None or span.get('data-n-success') != str(int(float(result['n_success']))):
            raise ValueError(f'Quoted outcome differs: {arm}')
        tc = result.get('tc_seconds_median')
        if tc and f'{float(tc):.2f}초' not in span.text_content():
            raise ValueError(f'Quoted time differs: {arm}')
    fc_runs = episodes(STUDY / 'final/episodes.csv', {'fc'})['fc']
    mti_rows = tree.xpath('//tr[@data-paired-tc]')
    mti_runs = episodes(STUDY / 'mti_dense_20261112/final/episodes.csv', {r.get('data-arm') for r in mti_rows})
    if len(mti_rows) < 2:
        raise ValueError('MTI paired table missing')
    for row in mti_rows:
        arm = row.get('data-arm')
        medians = paired_medians(mti_runs[arm], fc_runs)
        if abs(medians['tc_seconds'] - float(row.get('data-paired-tc'))) > 1e-3 or abs(medians['E1'] - float(row.get('data-paired-e1'))) > 1e-3:
            raise ValueError(f'MTI paired difference differs: {arm}')
    stored = json.loads(tree.xpath('//script[@id="evaluation-data"]/text()')[0])
    prior_runs = episodes(STUDY / 'final/episodes.csv', {'nearest_12', 'nearest_11', 'distance_174p0', 'voronoi'})
    for arm, runs in prior_runs.items():
        medians = paired_medians(runs, fc_runs)
        for metric in ('tc_seconds', 'E1', 'E2'):
            if abs(medians[metric] - stored[arm][metric]['median']) > 1e-6:
                raise ValueError(f'Embedded paired statistic differs: {arm} {metric}')
    if stored['nearest_12']['n_success'] != 469 or stored['highest_degree_12']['alias_of'] != 'nearest_12':
        raise ValueError('Alias or success bookkeeping differs')
    if stored['visual_a1p0']['alias_of'] is not None:
        raise ValueError('Never-converged arms must not be aliased')

    # Controls.
    script = next(s for s in tree.xpath('//script/text()') if 'const sets=' in s)
    if '"active_w1"' in script:
        raise ValueError('Excluded random-one Active Search appears in optimum tiles')
    harness = r'''const vm=require('node:vm');
const charts=JSON.parse(process.argv[1]), sweeps=JSON.parse(process.argv[2]);
const els={}; for(const [k,v] of Object.entries({floor:'0','compare-floor':'0','compare-group':'all_nonfc',method:'random',tiles:''}))
  els[k]={value:v,innerHTML:'',listeners:{},addEventListener(name,fn){this.listeners[name]=fn}};
const document={getElementById:id=>els[id],querySelectorAll:q=>q==='.comparison-chart'?charts:q==='.sweep'?sweeps:[]};
const ctx={document}; vm.createContext(ctx); vm.runInContext(process.argv[3],ctx,{timeout:3000});
for(const group of ['all_nonfc','all','default']) for(const floor of ['0','90','95','100']){
 els['compare-group'].value=group;els.floor.value=floor;vm.runInContext('render()',ctx);
 const shown=charts.filter(x=>!x.hidden);
 if(shown.length!==4 || shown.some(x=>x.dataset.group!==group) || els['compare-floor'].value!==floor || !els.tiles.innerHTML.includes('MTI'))
  throw Error('Comparison controls failed '+group+' '+floor);
 if(group==='all_nonfc' && els.tiles.innerHTML.includes('FC 동일'))throw Error('FC alias shown in non-FC selection');
 if(group==='all' && !els.tiles.innerHTML.includes('p=1 · FC 동일'))throw Error('Random FC label missing');
 if(group==='default' && (!els.tiles.innerHTML.includes('기본값') || !els.tiles.innerHTML.includes('R=60m')))throw Error('Default tiles missing');
}
for(const s of sweeps){els.method.listeners.change({target:{value:s.id.slice(6)}});
 if(sweeps.filter(x=>!x.hidden).length!==1 || s.hidden)throw Error('Method selector failed '+s.id)}
process.stdout.write('interactive controls passed');'''
    chart_data = [{'dataset': {'group': c.get('data-group'), 'floor': c.get('data-floor')}, 'hidden': c.get('hidden') is not None} for c in charts]
    sweep_data = [{'id': e.get('id'), 'hidden': e.get('hidden') is not None} for e in figures]
    subprocess.run(['node', '-e', harness, json.dumps(chart_data), json.dumps(sweep_data), script],
                   check=True, capture_output=True, text=True, timeout=10)
    print('Verified: 14 sections, 13 English-named method cards, 13 weakness cards, ' + f'{len(FIGURES)} evidence figures, 39 comparison states, '
          '11 parameter panels, statistics recomputed from episode data, local links and selectors.')


if __name__ == '__main__':
    main()
