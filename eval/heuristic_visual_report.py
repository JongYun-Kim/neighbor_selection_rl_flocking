"""Build the self-contained Korean report on the neighbor-selection heuristics.

The page is assembled section by section from verified study outputs: summary,
design philosophy, the thirteen rules (English names), protocol, the 500-seed
comparison, a claim-oriented evaluation against the manuscript, per-metric
parameters, parameter sweeps, recorded trajectories and appendices. No
simulation or selection is rerun; every quoted number is read or computed from
the stored episode files.

Run: env -u PYTHONPATH .venv/bin/python -m eval.heuristic_visual_report
"""
import argparse
import base64
import csv
import hashlib
import html
import json
import math
import subprocess
from pathlib import Path

from eval import heuristic_report_evaluation as evaluation
from eval import heuristic_report_weakness as weakness
from eval import heuristic_report_summary as summary
from eval.heuristic_active_fixed_reference import (ARM as ACTIVE_FIXED_ARM, LABEL as ACTIVE_FIXED_LABEL,
                                                   load_reference, override_selection)
from eval.heuristic_report_extension import (STYLE as WIDE_STYLE, current_nonfc_rows, dense_motion_heatmap,
                                             dense_mti_heatmap, label as wide_label, load_wide, same_axis_section,
                                             table as wide_table)
from eval.heuristic_report_names import (DOI, FAMILY, FAMILY_TITLE, FULL, ORDER, RULES, SHORT, SOURCE)
from eval.heuristic_search_space_report import STYLE as SEARCH_SPACE_STYLE, search_space_section
from eval.heuristic_trajectory_report import trajectory_parts

project = Path(__file__).resolve().parents[1]
r = project / 'artifacts/heuristic_study_20261103'
CONFIG = project / 'eval/heuristic_configs/manuscript_nominal.json'
esc = html.escape
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=None)
parser.add_argument('--lite', action='store_true', help='omit the ~150 MB trajectory replay data (section 10) for sharing')
parser.add_argument('--summary', action='store_true', help='short version: methods, comparison, condensed weaknesses, sweeps, trajectories')
args = parser.parse_args()
FULL_NAME = 'HEURISTIC_REPORT_SUMMARY_KO.html' if args.summary else 'HEURISTIC_REPORT_VISUAL_KO.html'
if args.output is None:
    args.output = r / (FULL_NAME.replace('.html', '_LITE.html') if args.lite else FULL_NAME)

EXTRA = ['mti', 'active_search', 'motion_salience', 'gazing_preference', 'visual_attention']
GROUPS = [('all_nonfc', 'FC와 다른 설정 중 최적'), ('all', 'FC와 같은 설정 포함'), ('default', '탐색 전 기본값')]
# The short version re-selects on 300 validation seeds (eval.heuristic_revalidation) with no 0 % floor for time/E1/E2.
FLOORS = ('90', '95', '100') if args.summary else ('0', '90', '95', '100')
# The short version opens on the 90% floor: with no floor the time/E1/E2 optima of MTI and Distance come from settings
# that converged in 1-10 of 100 validation runs (e.g. MTI k=3, R=80: 1/100). The full report keeps the manuscript view.
DEFAULT_FLOOR = '90' if args.summary else '0'
FLOOR_LABELS = tuple(x for x in (('0', '제한 없음 · 원고와 같은 집계'), ('90', '90% 이상'), ('95', '95% 이상'), ('100', '100%만')) if x[0] in FLOORS)


def floor_options():
    return ''.join(f'<option value="{v}"{" selected" if v == DEFAULT_FLOOR else ""}>{t}</option>' for v, t in FLOOR_LABELS)
TILE_METHODS = [p for p in ORDER if p not in ('fc', 'voronoi', 'active_search')]
SWEEP_METHODS = [p for p in ORDER if p not in ('fc', 'voronoi')]
PNG_SWEEPS = ('nearest', 'farthest', 'highest_degree', 'distance', 'random', 'mfnn')
DEFAULT_ARMS = {'fc': 'fc', 'random': 'random_0p5', 'distance': 'distance_60p0', 'nearest': 'nearest_12',
                'farthest': 'farthest_12', 'highest_degree': 'highest_degree_12', 'voronoi': 'voronoi',
                'mfnn': 'mfnn_13', 'mti': 'extra_mti', 'motion_salience': 'extra_motion_salience',
                'active_search': ACTIVE_FIXED_ARM, 'gazing_preference': 'extra_gazing_preference',
                'visual_attention': 'extra_visual_attention'}
COLORS = dict(zip(ORDER, ['#153d52', '#3275a2', '#db8960', '#0a8b77', '#c85a5b', '#906c9f', '#7789a2',
                          '#e1ac51', '#52916f', '#c47682', '#7770ad', '#7c9460', '#a17b5a']))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path, key='arm_id'):
    with Path(path).open(newline='') as stream:
        return {row[key]: row for row in csv.DictReader(stream)}


# ----------------------------------------------------------------------------- concept diagrams

def guide_examples():
    """Execute the local guide's pure diagram/selection functions (not its UI) for the cards."""
    js = r'''const fs=require('node:fs'),vm=require('node:vm');
 const guide=fs.readFileSync(process.argv[1],'utf8');
 const match=guide.match(/<script>([\s\S]*?)<\/script>/);
 if(!match)throw Error('Guide script not found');
 const marker='  const groupRoot=',index=match[1].indexOf(marker);
 if(index<0)throw Error('Guide diagram functions not found');
 const suffix=`const ids=['fc','random','distance','nearest','farthest','highest_degree','voronoi','mfnn','mti','active_search','motion_salience','gazing_preference','visual_attention'];
 const out={};for(const id of ids){const s=defaultState();out[id]={svg:diagram(id,s),chosen:select(id,s)}};
 globalThis.guideResult=out;})();`;
 const context={};vm.runInNewContext(match[1].slice(0,index)+suffix,context,{timeout:3000});
 process.stdout.write(JSON.stringify(context.guideResult));'''
    result = subprocess.run(['node', '-e', js, str(project / 'docs/heuristic-guide.html')],
                            check=True, capture_output=True, text=True, timeout=10)
    data = json.loads(result.stdout)
    assert set(data) == set(ORDER)
    assert data['highest_degree']['chosen'] == data['nearest']['chosen']
    return data


# ----------------------------------------------------------------------------- data loading

rows = read_rows(r / 'final/summary.csv')
validation = read_rows(r / 'validation/summary.csv')
with (r / 'metric_optima_20261104/by_metric.csv').open() as stream:
    opt = list(csv.DictReader(stream))
frozen = json.loads((r / 'frozen_selection.json').read_text())

# Defaults of the state/attention rules (one 500-seed run each).
extra_dir = r / 'extra_five_nominal_20261105'
proof = json.loads((extra_dir / 'RESULTS_INTEGRITY.json').read_text())
assert proof['all_checks_passed'] and proof['raw_episodes_rejudged'] == 3000
assert sha(extra_dir / 'summary.csv') == proof['summary_csv_sha256']
assert sha(extra_dir / 'criterion_component_summary.csv') == proof['criterion_component_summary_sha256']
components = read_rows(extra_dir / 'criterion_component_summary.csv', 'policy')
extra_summary = read_rows(extra_dir / 'summary.csv', 'policy')
assert set(extra_summary) == set(EXTRA) | {'fc'}
for policy in EXTRA:
    item = dict(extra_summary[policy])
    assert int(item['n_runs']) == 500
    item['parameters_json'] = json.dumps(proof['parameters'][policy], ensure_ascii=False)
    rows['extra_' + policy] = item

# First sweep of the state/attention rules: kept for provenance and the MST/FC parity proof.
extra_sweep = r / 'extra_five_parameter_sweep_20261105'
sweep_proof = json.loads((extra_sweep / 'RESULTS_INTEGRITY.json').read_text())
assert sweep_proof['all_checks_passed'] and sweep_proof['mst_k19_c350_matches_fc_series'] == 500
assert sha(extra_sweep / 'final/summary.csv') == sweep_proof['summary_sha256']

# Dense same-axis sweep (MST, Gazing, Visual, Active) plus the dense MTI k x R sweep.
wide = load_wide(r)
assert wide and wide.get('kind') == 'dense_same_axes' and wide.get('mti'), 'dense studies must be complete'
rows.update(wide['final'])
validation.update(wide['validation'])
opt = [item for item in opt if item['policy'] not in EXTRA]
for policy, family in wide['selection']['families'].items():
    for floor, metrics in family['floors'].items():
        for metric, arm in metrics.items():
            if arm:
                opt.append(dict(success_floor_percent=floor, policy=policy, objective=metric, arm_id=arm,
                                parameter_display=wide_label(policy, json.loads(rows[arm]['parameters_json'])),
                                validation_n_success=validation[arm]['n_success'], validation_n='100',
                                final_n_success=rows[arm]['n_success'], final_n='500',
                                final_metric_median=rows[arm][metric + '_median'], final_available='True'))
opt_index = {(x['success_floor_percent'], x['policy'], x['objective']): x for x in opt}

active_fixed = load_reference(r)
rows[ACTIVE_FIXED_ARM] = active_fixed['final']
validation[ACTIVE_FIXED_ARM] = active_fixed['validation']
opt = [item for item in opt if item['policy'] != 'active_search']

# Short version: the one-neighbour rules are also selected over the widened attention study (Gazing lambda x theta,
# Active Search time_window=1 = one random neighbour per step), as the user asked. Time/E1/E2 picks need at least
# WIDE_MIN of 100 validation runs converged (no degenerate one-lucky-run optima); no widened setting reaches it, so
# those charts show the success pick, labelled as such.
WIDE_POLICIES = ('gazing_preference', 'active_search') if args.summary else ()
WIDE_MIN = 50
WIDE_PICK, WIDE_EXTRA = {}, set()
if WIDE_POLICIES:
    exp_dir = r / 'attention_expansion_20261111'
    exp_proof = json.loads((exp_dir / 'RESULTS_INTEGRITY.json').read_text())
    assert exp_proof['all_checks_passed']
    assert sha(exp_dir / 'final/summary.csv') == exp_proof['summary_sha256']
    assert sha(exp_dir / 'validation/summary.csv') == exp_proof['validation_summary_sha256']
    exp_final = read_rows(exp_dir / 'final/summary.csv')
    known = {(row['policy'], json.dumps(json.loads(row['parameters_json']), sort_keys=True)) for row in validation.values()}
    for arm, row in read_rows(exp_dir / 'validation/summary.csv').items():
        key = (row['policy'], json.dumps(json.loads(row['parameters_json']), sort_keys=True))
        if row['policy'] in WIDE_POLICIES and key not in known and arm not in validation:
            validation[arm] = row
            WIDE_EXTRA.add(arm)
            known.add(key)
    for policy in WIDE_POLICIES:
        cands = [(a, row) for a, row in validation.items() if row['policy'] == policy]
        best = max(int(row['n_success']) for _, row in cands)
        arm = min((a for a, row in cands if int(row['n_success']) == best), key=lambda a: float(validation[a]['tc_seconds_median']))
        assert arm in exp_final and int(exp_final[arm]['n_runs']) == 500, arm
        rows[arm] = exp_final[arm]
        assert not any(int(row['n_success']) >= WIDE_MIN for _, row in cands), policy
        WIDE_PICK[policy] = arm
    assert WIDE_PICK == {'gazing_preference': 'wide_gazing_preference_7152bb6eac', 'active_search': 'active_w1'}, WIDE_PICK


def fc_equivalent(policy, p):
    """Selection rules that choose every eligible neighbor at N=20."""
    if policy == 'random':
        return p['selection_probability'] == 1.0
    if policy in ('nearest', 'farthest'):
        return p['k'] >= 19
    if policy == 'highest_degree':
        return p['beta'] >= 19
    if policy == 'motion_salience':
        return (p['k_neighbors'] >= 19 and p['time_interval'] == 1.0 and p['scaling_factor'] == 100.0
                and p['motion_salience_threshold'] >= 100 * math.pi)
    return False


def parameter_label(policy, p):
    if policy == 'random':
        return 'p={:g}'.format(p['selection_probability'])
    if policy == 'distance':
        return 'R={:g}m'.format(p['radius_m'])
    if policy == 'highest_degree':
        return 'β={}'.format(p['beta'])
    if policy == 'mfnn':
        return '{}구역 (k={})'.format(p['k'] - 1, p['k'])
    if policy in ('nearest', 'farthest'):
        return 'k={}'.format(p['k'])
    if policy == 'mti':
        return 'k={} · R={:g}m'.format(p['k'], p['radius_m'])
    if policy == 'active_search':
        if p['time_window'] >= 2:
            return ACTIVE_FIXED_LABEL
        return '이력 1스텝 · 매 스텝 무작위 1명' if args.summary else '과거 기록 · 제외(무작위 1명)'
    if policy == 'motion_salience':
        nearest = (p['motion_salience_threshold'] >= 100 * math.pi and p['time_interval'] == 1
                   and p['scaling_factor'] == 100 and p['k_neighbors'] < 19)
        return 'k={} · C={:g}'.format(p['k_neighbors'], p['motion_salience_threshold']) + (' (k-NN과 동일)' if nearest else '')
    if policy == 'gazing_preference':
        return 'θ={:g}° · λ={:g}'.format(p['theta_g'] * 180 / math.pi, p['lambda_coef'])
    if policy == 'visual_attention':
        return 'α={:g} · 반경 {:g}m'.format(p['selection_preference'], p['robot_radius_m'])
    return '고정 규칙'


for item in opt:
    arm = item['arm_id']
    if arm in rows and fc_equivalent(item['policy'], json.loads(rows[arm]['parameters_json'])):
        item['parameter_display'] += ' · FC 동일'

# FC-excluded selection over every method.
nonfc_dir = r / 'non_fc_optima_20261105'
completion = json.loads((nonfc_dir / 'completion.json').read_text())
parity = json.loads((nonfc_dir / 'parity.json').read_text())
nonfc_proof = json.loads((nonfc_dir / 'RESULTS_INTEGRITY.json').read_text())
assert completion['state'] == 'completed' and completion['n_episodes'] == 500
assert parity['all_checks_passed'] and nonfc_proof['all_checks_passed']
assert sha(nonfc_dir / 'selection.csv') == nonfc_proof['selection_sha256']
assert sha(nonfc_dir / 'summary.csv') == completion['summary_sha256']
assert sha(nonfc_dir / 'plan.json') == completion['plan_sha256']
rows.update(read_rows(nonfc_dir / 'summary.csv'))
nonfc_index, nonfc_opt = {}, []
with (nonfc_dir / 'selection.csv').open() as stream:
    for item in current_nonfc_rows(r, list(csv.DictReader(stream)), wide):
        item = override_selection(item, active_fixed)
        floor, policy, metric, arm = str(item['success_floor_percent']), item['policy'], item['objective'], item['arm_id']
        if arm:
            assert arm in rows and arm in validation and not fc_equivalent(policy, json.loads(rows[arm]['parameters_json']))
            item['parameter_display'] = parameter_label(policy, json.loads(rows[arm]['parameters_json']))
            item['validation_n_success'] = str(int(float(item['validation_n_success'])))
            if metric != 'success' and policy != 'active_search':
                nonfc_opt.append(item)
        nonfc_index[(policy, metric, floor)] = item
assert len(nonfc_index) == 156

# Short version: parameters re-selected on 300 validation seeds; final-500 rows of every selected setting.
REVAL = summary.load_revalidation() if args.summary else None
REVAL_ADDED = set()
if REVAL:
    for arm, f in REVAL['final'].items():
        if arm in rows:
            old = rows[arm]
            assert int(float(old['n_runs'])) == 500 and int(float(old['n_success'])) == int(f['n_success']), arm
            for key in ('tc_seconds_median', 'E1_median', 'E2_median', 'tc_seconds_q25', 'tc_seconds_q75'):
                assert (old[key] in ('', None)) == (f[key] in ('', None)), (arm, key)
                assert old[key] in ('', None) or abs(float(old[key]) - float(f[key])) < 1e-9, (arm, key)
        else:
            rows[arm] = f
            REVAL_ADDED.add(arm)


def val_source(policy):
    """Validation rows a selection was made from, their run count, and failed seeds per setting."""
    if REVAL and policy in REVAL['policies']:
        return REVAL['validation'], REVAL['n'], REVAL['fails']
    return validation, 100, VAL_FAIL

# Defaults must be the manuscript-config parameters.
config = json.loads(CONFIG.read_text())
for policy, arm in DEFAULT_ARMS.items():
    if policy in ('fc', 'voronoi', 'active_search'):
        continue
    stored = json.loads(rows[arm]['parameters_json'])
    for key, value in config['policies'][policy].items():
        assert stored[key] == value, (policy, key, stored, value)


# ----------------------------------------------------------------------------- comparison charts

def chosen(policy, objective, floor, group):
    if REVAL and policy in REVAL['policies'] and group != 'default':
        arm = REVAL['selection'][(policy, group, objective, 0 if objective == 'success' else int(floor))]
        if arm is None:
            return {'arm': None, 'parameter': '검증 후보 없음', 'validation_success': None, 'no_candidate': True, 'validation_n': REVAL['n']}
        p = json.loads(REVAL['final'][arm]['parameters_json'])
        kept = REVAL['info'][(policy, group, objective, 0 if objective == 'success' else int(floor))]['rule'] == 'success_fallback'
        return {'arm': arm, 'parameter': parameter_label(policy, p) + (' · 성공률 최선 유지' if kept else ''),
                'validation_success': int(REVAL['validation'][arm]['n_success']),
                'validation_n': REVAL['n'], 'fc_equivalent': fc_equivalent(policy, p) if policy != 'fc' else False}
    if policy in WIDE_POLICIES and group != 'default':
        arm = WIDE_PICK[policy]
        p = json.loads(rows[arm]['parameters_json'])
        label = parameter_label(policy, p) + ('' if objective == 'success' else ' · 성공 최적 설정')
        return {'arm': arm, 'parameter': label, 'validation_success': int(validation[arm]['n_success']), 'wide': True}
    if policy == 'active_search':
        return {'arm': ACTIVE_FIXED_ARM, 'parameter': ACTIVE_FIXED_LABEL, 'validation_success': 0, 'fixed_reference': True}
    if group == 'default':
        arm = DEFAULT_ARMS[policy]
        p = json.loads(rows[arm]['parameters_json']) if policy not in ('fc', 'voronoi') else {}
        return {'arm': arm, 'parameter': parameter_label(policy, p), 'validation_success': None, 'default': True,
                'fc_equivalent': fc_equivalent(policy, p) if p else False}
    if group == 'all_nonfc' and policy != 'fc':
        item = nonfc_index[(policy, objective, '0' if objective == 'success' else str(floor))]
        arm = item['arm_id']
        if not arm:
            return {'arm': None, 'parameter': '검증 후보 없음', 'validation_success': None, 'no_candidate': True}
        return {'arm': arm, 'parameter': item['parameter_display'], 'validation_success': int(item['validation_n_success'])}
    if policy in EXTRA:
        family = wide['selection']['families'][policy]
        arm = family['success'] if objective == 'success' else family['floors'][str(floor)][objective]
        if arm is None:
            return {'arm': None, 'parameter': '검증 후보 없음', 'validation_success': family.get('max_success'), 'no_candidate': True}
        p = json.loads(rows[arm]['parameters_json'])
        return {'arm': arm, 'parameter': parameter_label(policy, p), 'validation_success': int(validation[arm]['n_success']),
                'fc_equivalent': fc_equivalent(policy, p)}
    if policy in ('fc', 'voronoi'):
        arm = policy
    elif objective == 'success':
        arm = frozen['families'][policy]['representatives']['tc_seconds']
    else:
        candidate = opt_index[(str(floor), policy, objective)]
        arm = candidate['arm_id']
        assert candidate['final_available'] == 'True'
    assert arm in rows and arm in validation, arm
    p = json.loads(rows[arm]['parameters_json'])
    return {'arm': arm, 'parameter': parameter_label(policy, p), 'validation_success': int(validation[arm]['n_success']),
            'fc_equivalent': fc_equivalent(policy, p)}


def text_width(text, size=13):
    return sum(size * (0.6 if ord(ch) < 128 else 1.0) for ch in text)


# ----------------------------------------------------------------------------- exact ties on the selection criteria

def _vnum(row, key):
    value = row.get(key)
    return float(value) if value not in ('', None) else None


def candidates(policy, group):
    """Validation settings a selection may pick from: (arm, validation row, parameters)."""
    out = []
    for arm, row in val_source(policy)[0].items():
        if row['policy'] != policy or (policy == 'active_search' and policy not in WIDE_POLICIES):
            continue
        p = json.loads(row['parameters_json'])
        if group == 'all_nonfc' and fc_equivalent(policy, p):
            continue
        out.append((arm, row, p))
    return out


def tie_label(policy, p):
    return parameter_label(policy, p).replace(' (k-NN과 동일)', '')


def tied_arms(policy, objective, floor, group, arm):
    """Other settings of the same method whose selection criteria equal the chosen setting's exactly.

    Success view: same validation success count and the same median convergence time.
    Metric views: the same validation median of that metric among settings meeting the success floor.
    """
    if arm is None or group == 'default' or policy in ('fc', 'voronoi') or (policy == 'active_search' and policy not in WIDE_POLICIES):
        return []
    if REVAL and policy in REVAL['policies']:      # the 300-seed selection stored its own ties (same rule as its pick)
        key = (policy, group, objective, 0 if objective == 'success' else int(floor))
        assert REVAL['selection'][key] == arm, (key, arm)
        return sorted(REVAL['ties'][key])
    if policy in WIDE_POLICIES and objective != 'success':
        return []
    cands = candidates(policy, group)
    if objective == 'success':
        best = max(int(row['n_success']) for _, row, _ in cands)
        top = [(a, row) for a, row, _ in cands if int(row['n_success']) == best]
        if best == 0:  # nothing converged: every setting ties and there is no time to break it
            assert arm in [a for a, _ in top]
            return sorted(a for a, _ in top if a != arm)
        fastest = min(_vnum(row, 'tc_seconds_median') for _, row in top)
        winners = [a for a, row in top if abs(_vnum(row, 'tc_seconds_median') - fastest) < 1e-9]
    else:
        key = objective + '_median'
        # the selection rule's own count: floor % of the runs, and on the 300-seed selection at least min_success of them
        need = (math.ceil(max(int(floor), REVAL['min_success'] * 100) / 100 * REVAL['n']) if REVAL and policy in REVAL['policies']
                else int(floor))
        eligible = [(a, row) for a, row, _ in cands if int(row['n_success']) >= max(need, 1) and _vnum(row, key) is not None]
        lowest = min(_vnum(row, key) for _, row in eligible)
        winners = [a for a, row in eligible if abs(_vnum(row, key) - lowest) < 1e-9]
    assert arm in winners, f'selected setting is not a winner of the stated rule: {policy} {objective} {floor} {group} {arm}'
    return sorted(a for a in winners if a != arm)


VAL_FAIL = {}
with (r / 'validation/episodes.csv').open(newline='') as _stream:
    for _row in csv.DictReader(_stream):
        VAL_FAIL.setdefault(_row['arm_id'], set())
        if int(float(_row['success'])) == 0:
            VAL_FAIL[_row['arm_id']].add(int(_row['seed']))


def tie_section():
    """Per method: settings tied on validation success, how time broke the tie, and settings tied on time too."""
    body = []
    for policy in ORDER:
        if policy in ('fc', 'voronoi') or (policy == 'active_search' and policy not in WIDE_POLICIES):
            continue
        cands = candidates(policy, 'all_nonfc')
        _, n_val, val_fail = val_source(policy)
        best = max(int(row['n_success']) for _, row, _ in cands)
        if best == 0:
            body.append(f'<tr data-tie-policy="{policy}" data-max-success="0" data-n-top="{len(cands)}" data-chosen="" data-time-ties="">'
                        f'<th scope="row">{esc(SHORT[policy])}</th><td>0/{n_val}</td><td>{len(cands)}개 설정 모두 0/{n_val}</td><td>고를 수 없음 <small>(그래프에는 기본값 표시)</small></td>'
                        f'<td>{len(cands)}개 설정 모두 구분 불가 <small>(수렴 시간 정의 안 됨)</small></td><td>모든 설정이 {n_val}개 seed 전부 실패</td><td>같음</td></tr>')
            continue
        top = sorted(((a, row, p) for a, row, p in cands if int(row['n_success']) == best), key=lambda x: (_vnum(x[1], 'tc_seconds_median'), x[0]))
        arm = chosen(policy, 'success', 0, 'all_nonfc')['arm']
        ties = tied_arms(policy, 'success', 0, 'all_nonfc', arm)
        show = lambda a, row, p: f'{esc(tie_label(policy, p))} ({_vnum(row, "tc_seconds_median"):.2f}초)'
        if len(top) <= 6:
            listing = ' · '.join(show(*x) for x in top)
        else:
            listing = f'{len(top)}개 설정 · 빠른 순 3개: ' + ' · '.join(show(*x) for x in top[:3])
        params = {a: p for a, _, p in cands}
        tie_text = ' · '.join(esc(tie_label(policy, params[a])) for a in ties) if ties else '없음'
        fails = [val_fail.get(a) for a, _, _ in top]
        if best < n_val and all(f is not None for f in fails) and len(top) > 1:
            union, inter = set().union(*fails), set.intersection(*fails)
            overlap = (f'설정마다 실패 {", ".join(str(len(f)) for f in fails)}개 · 모두에서 실패한 seed {len(inter)}개 · 하나라도 실패 {len(union)}개')
        elif best == n_val:
            overlap = '실패 없음'
        else:
            overlap = '—'
        full = chosen(policy, 'success', 0, 'all')
        full_text = (esc(full['parameter']) + (' (FC 동일)' if full.get('fc_equivalent') else '') + f' · {full["validation_success"]}/{n_val}') if full['arm'] != arm else '같음'
        body.append(f'<tr data-tie-policy="{policy}" data-max-success="{best}" data-n-top="{len(top)}" data-chosen="{arm}" data-time-ties="{"|".join(ties)}">'
                    f'<th scope="row">{esc(SHORT[policy])}</th><td>{best}/{n_val}</td><td>{listing}</td><td><b>{esc(tie_label(policy, params[arm]))}</b></td>'
                    f'<td>{tie_text}</td><td>{overlap}</td><td>{full_text}</td></tr>')
    return ('<h3 id="selection-ties">선정 동률</h3><p>성공률 대표는 검증 성공 수가 가장 큰 설정이고, 성공 수가 같으면 수렴 시간 중앙값이 짧은 설정을 골랐습니다. '
            '‘동률’은 성공한 <b>횟수</b>가 같다는 뜻이며 같은 초기조건에서 성공·실패했다는 뜻이 아닙니다. 아래 표는 방법마다 성공 수가 같았던 설정, 시간으로 고른 결과, '
            '그리고 <b>수렴 시간까지 같아 구분되지 않은 설정</b>을 적었습니다. 그래프에서도 그런 설정이 있으면 방법 이름 아래에 ‘동률:’로 표시합니다.</p>'
            '<div class="wide-table tie-table"><table><thead><tr><th>방법</th><th>검증 최대 성공<br><small>FC와 다른 설정</small></th><th>성공 수가 같은 설정<br><small>괄호: 검증 수렴 시간 중앙값</small></th>'
            '<th>시간으로 고른 설정</th><th>시간까지 같은 설정</th><th>성공 수 동률 설정의 실패 seed</th><th>FC와 같은 설정 포함 시</th></tr></thead><tbody>'
            + ''.join(body) + '</tbody></table></div>'
            '<p class="hint">시간까지 같은 설정은 실행 결과 자체가 같은 경우입니다(MST는 C ≥ 315이면 집중이 켜지지 않아 C 값과 무관). '
            '방법이 다른데 결과가 같은 경우도 있습니다: 완전 통신에서 Highest Degree β와 MST(C ≥ 315)는 같은 개수의 k-NN과 같은 실행입니다. '
            '지표별 그래프의 ‘동률:’은 그 지표의 검증 중앙값이 정확히 같은 설정입니다.</p>')


def chart(metric, title, unit, success=False, floor=0, group='all_nonfc'):
    objective = 'success' if success else metric.removesuffix('_median')
    selected = [chosen(policy, objective, floor, group) for policy in ORDER]
    vals = [float(rows[s['arm']][metric]) if s['arm'] and rows[s['arm']][metric] else None for s in selected]
    if success:
        maxval = 1
    else:
        upper = [float(rows[s['arm']][objective + '_q75']) for s in selected if s['arm'] and rows[s['arm']][objective + '_q75']]
        maxval = max(upper + [v for v in vals if v is not None]) * 1.08
    h = len(ORDER) * 51 + 58
    # Every chart also shows the selected setting's other final-500 criteria next to its own metric.
    extra_cols = [c for c in (('success_rate', '최종 성공률', '%'), ('tc_seconds', '수렴 시간', 's'), ('E1', '회전 비용 E1', ''), ('E2', '제어 에너지 E2', ''))
                  if c[0] != ('success_rate' if success else objective)]
    aux_key = lambda m: 'success_rate' if m == 'success_rate' else m + '_median'
    col_max = {m: max([float(rows[s['arm']][aux_key(m)]) for s in selected if s['arm'] and rows[s['arm']][aux_key(m)]] + [1e-9])
               for m, _, _ in extra_cols}
    col_max['success_rate'] = 1.0
    width = 560 + 150 * len(extra_cols)
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="{title} 방법별 선정 설정 비교"><text x="10" y="25" class="ctitle">{title}</text>']
    for j, (m, col_title, _) in enumerate(extra_cols):
        out.append(f'<text x="{560 + j * 150}" y="25" class="label">{col_title}</text>')
    out.append('<text x="560" y="40" class="sub">' + ('같은 설정의 최종 500회 · 수렴한 실행의 중앙값 · 낮을수록 좋음' if success else
               '같은 설정의 최종 500회 · 성공률은 높을수록, 시간·E1·E2(수렴한 실행의 중앙값)는 낮을수록 좋음') + '</text>')
    for i, (policy, selection, v) in enumerate(zip(ORDER, selected, vals)):
        name = SHORT[policy]
        color = COLORS[policy]
        y = 47 + i * 51
        k = selection['arm']
        n = selection['validation_success']
        final_success = int(rows[k]['n_success']) if k else None
        sub = ('검증 기준 미달' if selection.get('no_candidate') else '기본값 · 탐색 전' if selection.get('default')
               else '기본값' if n is None else f'검증 {n}/{selection.get("validation_n", 100)}')
        alias = bool(selection.get('fc_equivalent'))
        replay = (f' role="link" tabindex="0" aria-label="{esc(name)} {esc(title)} 선정 설정의 실제 궤적 보기" '
                  f'data-replay-policy="{policy}" data-replay-objective="{objective}"' if group == 'all_nonfc' and str(floor) == '0' and policy not in WIDE_POLICIES and not REVAL else '')
        ties = tied_arms(policy, objective, floor, group, k)
        out.append(f'<g{replay} data-policy="{policy}" data-arm="{k or ""}" data-objective="{objective}" '
                   f'data-fc-equivalent="{str(alias).lower()}" data-validation-success="{n if n is not None else ""}" '
                   f'data-final-success="{final_success if final_success is not None else ""}" data-tied-arms="{"|".join(ties)}">')
        out.append(f'<text x="10" y="{y + 10}" class="label">{esc(name)}</text>')
        if alias:
            bx = 10 + text_width(name) + 6
            out.append(f'<rect x="{bx:.1f}" y="{y - 2}" width="52" height="16" rx="3" fill="#ffebce"/>'
                       f'<text x="{bx + 5:.1f}" y="{y + 10}" class="fc-mark">FC 동일</text>')
        out.append(f'<text x="10" y="{y + 26}" class="sub">{esc(selection["parameter"])} · {sub}</text>')
        if ties:
            if len(ties) > 6:
                tie_names = f'다른 {len(ties)}개 설정' + (f' (모두 0/{val_source(policy)[1]})' if n == 0 else '')
            else:
                tie_names = ', '.join(tie_label(policy, json.loads(val_source(policy)[0][a]['parameters_json'])) for a in ties)
            out.append(f'<text x="10" y="{y + 40}" class="sub tie-note">동률: {esc(tie_names)}</text>')
        out.append(f'<rect x="192" y="{y}" width="239" height="17" rx="3" fill="#eef2ef"/>')
        if selection.get('no_candidate'):
            label = '미선정'
        elif v is None:
            label = '수렴 없음'
        else:
            out.append(f'<rect x="192" y="{y}" width="{239 * v / maxval:.2f}" height="17" rx="3" fill="{color}"/>')
            label = f'{v * 100:.1f}%' if success else f'{v:.2f}{unit}'
            lo = float(rows[k]['success_wilson95_low'] if success else rows[k][objective + '_q25'])
            hi = float(rows[k]['success_wilson95_high'] if success else rows[k][objective + '_q75'])
            x1, x2 = 192 + 239 * lo / maxval, 192 + 239 * hi / maxval
            out.append(f'<line x1="{x1:.2f}" y1="{y + 8.5}" x2="{x2:.2f}" y2="{y + 8.5}" stroke="#24403c" stroke-width="1.2"/>'
                       f'<line x1="{x1:.2f}" y1="{y + 4}" x2="{x1:.2f}" y2="{y + 13}" stroke="#24403c"/>'
                       f'<line x1="{x2:.2f}" y1="{y + 4}" x2="{x2:.2f}" y2="{y + 13}" stroke="#24403c"/>')
        out.append(f'<text x="440" y="{y + 12}" class="value">{label}</text>')
        if final_success is not None:
            tone = '#b34237' if final_success < 450 else '#718487'
            out.append(f'<text x="440" y="{y + 28}" class="sub" style="fill:{tone}">성공 {final_success}/500</text>')
        for j, (m, _, u) in enumerate(extra_cols):
            x = 560 + j * 150
            value = rows[k][aux_key(m)] if k else ''
            if value and m == 'success_rate':
                v_ = float(value)
                out.append(f'<text x="{x}" y="{y + 11}" class="value aux" data-aux-metric="{m}" style="font-size:12px">{v_ * 100:.1f}%</text>')
                out.append(f'<rect x="{x}" y="{y + 16}" width="120" height="6" rx="3" fill="#eef2ef"/>'
                           f'<rect x="{x}" y="{y + 16}" width="{120 * v_:.2f}" height="6" rx="3" fill="{color}"/>')
                out.append(f'<text x="{x}" y="{y + 34}" class="sub">95% 구간 {float(rows[k]["success_wilson95_low"]) * 100:.1f}–{float(rows[k]["success_wilson95_high"]) * 100:.1f}%</text>')
                continue
            if value:
                out.append(f'<text x="{x}" y="{y + 11}" class="value aux" data-aux-metric="{m}" style="font-size:12px">{float(value):.2f}{u}</text>')
                out.append(f'<rect x="{x}" y="{y + 16}" width="120" height="6" rx="3" fill="#eef2ef"/>'
                           f'<rect x="{x}" y="{y + 16}" width="{120 * float(value) / col_max[m]:.2f}" height="6" rx="3" fill="{color}"/>')
                out.append(f'<text x="{x}" y="{y + 34}" class="sub">IQR {float(rows[k][m + "_q25"]):.1f}–{float(rows[k][m + "_q75"]):.1f}{u}</text>')
            else:
                out.append(f'<text x="{x}" y="{y + 11}" class="sub">{"미선정" if selection.get("no_candidate") else "수렴 없음 · 정의 안 됨"}</text>')
        out.append('</g>')
    out.append('</svg>')
    return ''.join(out)


def component_chart():
    """Episodes in which each convergence component was met, not necessarily together."""
    displayed = ['fc'] + EXTRA
    columns = [('alignment_ever', '정렬 50스텝', '#0a8b77'), ('connectivity_ever', '연결 100스텝', '#3275a2'),
               ('stability_ever', '공간 안정 100스텝', '#db8960')]
    height = 62 + len(displayed) * 52
    out = [f'<svg viewBox="0 0 690 {height}" role="img" aria-label="세 수렴 조건을 개별적으로 만족한 에피소드 수">']
    for j, (_, title, _) in enumerate(columns):
        out.append(f'<text x="{160 + j * 175}" y="25" class="ctitle" style="font-size:13px">{title}</text>')
    for i, policy in enumerate(displayed):
        row = components[policy]
        assert int(row['n']) == 500
        y = 44 + i * 52
        out.append(f'<text x="10" y="{y + 10}" class="label">{esc(SHORT[policy])}</text>')
        out.append(f'<text x="10" y="{y + 26}" class="sub">평균 선택 {float(row["mean_neighbors_median"]):.2f}명</text>')
        for j, (key, _, color) in enumerate(columns):
            x = 160 + j * 175
            count = int(row[key])
            assert 0 <= count <= 500
            out.append(f'<rect x="{x}" y="{y}" width="118" height="17" rx="3" fill="#eef2ef"/>')
            out.append(f'<rect x="{x}" y="{y}" width="{118 * count / 500:.2f}" height="17" rx="3" fill="{color}"/>')
            out.append(f'<text x="{x + 123}" y="{y + 13}" class="value">{count}</text>')
    out.append('</svg>')
    return ''.join(out)


# ----------------------------------------------------------------------------- statistics and evaluation

episodes = evaluation.load_episodes(r)
paired = evaluation.paired_vs_fc(episodes)
manuscript = evaluation.manuscript_reference(CONFIG)
# The evaluation facts describe the original axes; the widened rows are only for the short version's selection.
ctx = evaluation.Context({a: v for a, v in rows.items() if a not in REVAL_ADDED}, {a: v for a, v in validation.items() if a not in WIDE_EXTRA}, nonfc_index, DEFAULT_ARMS, components, episodes, paired, manuscript, parameter_label)
evaluation.manuscript_checks(ctx)
facts = evaluation.facts(ctx)
evidence = weakness.load_evidence(r)
weak = weakness.facts(evidence)


def default_neighbors(policy):
    arm = DEFAULT_ARMS[policy]
    if policy == 'fc':
        return 19.0
    if policy in EXTRA:
        return float(components[policy]['mean_neighbors_median'])
    return paired[arm]['neighbors']


# ----------------------------------------------------------------------------- sections

examples = guide_examples()


def cards_section():
    cards = []
    for policy in ORDER:
        rule = RULES[policy]
        arm = DEFAULT_ARMS[policy]
        p = json.loads(rows[arm]['parameters_json']) if policy not in ('fc', 'voronoi') else {}
        n = int(rows[arm]['n_success'])
        neighbors = default_neighbors(policy)
        full = f'<span>{esc(FULL[policy])}</span>' if FULL[policy] != SHORT[policy] else ''
        doi = f' · <a href="https://doi.org/{DOI[policy]}">DOI</a>' if DOI[policy] else ''
        default = ('—' if policy == 'fc' else esc(parameter_label(policy, p))) if policy not in ('fc', 'voronoi') else '고정 규칙'
        caveat = f'<p class="algorithm-note">{esc(rule["caveat"])}</p>' if rule['caveat'] else ''
        cards.append(
            f'<article class="algorithm-card family-{FAMILY[policy]}" id="algorithm-{policy}" data-policy="{policy}">'
            f'<header><span class="family-badge">{esc(FAMILY_TITLE[FAMILY[policy]])}</span>'
            f'<div class="algorithm-name"><h3>{esc(SHORT[policy])}</h3>{full}</div>'
            f'<p class="algorithm-source">{esc(SOURCE[policy])}{doi}</p><p>{esc(rule["rule"])}</p></header>'
            f'<div class="algorithm-drawing">{examples[policy]["svg"]}</div>'
            f'<dl class="algorithm-facts"><dt>탐색 범위</dt><dd>{esc(rule["search"])}</dd>'
            f'<dt>기본 설정</dt><dd data-default-arm="{arm}">{default} · {n}/500 수렴 · 평균 {neighbors:.2f}명 선택</dd></dl>'
            f'{caveat}</article>')
    return f'''<section id="algorithms" aria-labelledby="algorithms-title"><h2 id="algorithms-title">02 · 휴리스틱 13개</h2>
<p>기준선 FC와 휴리스틱 12개입니다. 계열 순서로 놓았고, 그림은 같은 위치의 이웃 8명에게 규칙을 적용한 예시입니다(실제 실험은 20대).</p>
<div class="algorithm-legend" aria-label="개념도 범례"><span><i class="legend-ego" aria-hidden="true"></i> 나</span>
<span><i class="legend-selected" aria-hidden="true"></i> 선택한 이웃</span><span><i class="legend-other" aria-hidden="true"></i> 선택하지 않은 이웃</span>
<span><i class="legend-edge" aria-hidden="true"></i> 참고 관계 (이동 경로 아님)</span></div>
<div class="algorithm-grid">{''.join(cards)}</div>
<p class="hint">“기본 설정”은 파라미터 탐색 전 값으로 돌린 최종 500회 결과입니다. 원전이 로봇 제어기 전체인 방법(MTI, MST, 지각·주의 계열)은 선택 규칙만 ACS에 옮겼습니다.
<a href="../../docs/heuristic-guide.html">개념도 안내 ↗</a> · <a href="../heuristic_audit_20261102/REVIEW_KO.txt">구현 검토 기록 ↗</a> · <a href="HEURISTIC_IMPLEMENTATION_REVIEW_KO.md">구현 검토 요약 ↗</a></p></section>'''


def protocol_section():
    dense, mti = wide['proof'], wide['mti']['proof']
    return f'''<section id="experiment-protocol" aria-labelledby="protocol-title"><h2 id="protocol-title">03 · 실험 설계</h2>
<div class="protocol-grid"><article><h3>수렴 판정</h3><p><b>안정성 윈도우 10초 = 100개 상태 × dt 0.1초</b></p><ul><li>정렬: φ &gt; 0.98을 50개 상태(명목 5초) 유지</li><li>연결: 거리 ≤ 60m 근접 그래프가 100개 상태 동안 연결</li><li>공간 안정성: 100개 상태의 공간 크기 지표 s<sub>ent</sub> (최대−최소)/평균 &lt; 0.05</li></ul>
<p>세 조건이 같은 검출 시점에 충족되어야 수렴입니다. 수렴 시각은 검출 구간의 시작으로 되돌리되 연속 정렬 구간 시작보다 앞서지 않습니다. 원고와 같은 기준(c2_eval_w100_start)입니다.</p>
<p class="hint">s<sub>ent</sub> = √(Var(x)+Var(y)): 군집 중심 기준 위치가 퍼진 크기(m)입니다. 저장 변수 이름은 spatial_entropy입니다.</p></article>
<article><h3>탐색과 최종 평가</h3><p><b>설정당 검증 100회 → 대표 설정만 최종 500회</b></p><ul><li>파라미터 선정: seed 1000–1099</li><li>최종 평가: seed 1500–1999 (원고 명목 실험과 같은 초기조건)</li><li>두 단계 seed는 겹치지 않고, 단계 안에서는 모든 방법이 초기조건을 공유합니다.</li></ul>
<p>시간·E1·E2는 수렴한 실행만 집계하고, 실패는 성공률의 분모에 넣습니다. 최종 seed는 과거 평가에도 쓰였으므로 블라인드 평가는 아닙니다.</p></article>
<article><h3>대표 설정을 고르는 규칙</h3><ul><li><b>성공률 대표</b>: 검증 성공 수가 최대인 설정, 동률이면 수렴 시간이 짧은 설정</li><li><b>지표별 대표</b>: 수렴 시간·E1·E2 각각의 검증 중앙값이 최소인 설정</li><li><b>성공률 하한</b>: 지표별 대표를 검증 성공률 90·95·100% 이상인 후보로 제한할 수 있습니다</li><li><b>FC와 다른 설정 중 최적</b>: 19명을 모두 고르게 되는 설정(예: k=19)을 후보에서 뺍니다</li><li><b>동률 표기</b>: 선정 기준 값이 정확히 같은 다른 설정이 있으면 그래프와 04번 ‘선정 동률’ 표에 모두 적습니다</li></ul></article>
<article><h3>실행 규모</h3><div class="wide-table"><table><thead><tr><th>단계</th><th>검증</th><th>최종</th></tr></thead><tbody>
<tr><th>개수·거리·공간 구조 계열 탐색</th><td>293설정 × 100회</td><td>36설정 × 500회</td></tr>
<tr><th>상태 전환·지각 계열 1차 탐색</th><td>23설정 × 100회</td><td>11설정 × 500회</td></tr>
<tr><th>MST·Gazing·Visual·Active 세밀 탐색</th><td>{dense['grid_arms']}설정 + FC · {dense['validation_episodes']:,}회</td><td>{dense['final_episodes']:,}회</td></tr>
<tr><th>MTI 세밀 탐색</th><td>{mti['grid_arms']}설정 · {mti['validation_episodes']:,}회</td><td>{mti['final_episodes']:,}회</td></tr></tbody></table></div>
<p class="hint">재사용한 기록과 FC와 같은 설정이 포함되어 있어 행 수를 독립 실행 수로 더하면 안 됩니다.</p></article>
<article class="protocol-wide"><h3>단점 분석 방법 (05·06번)</h3><ul><li><b>500회 시계열</b>: 저장된 정렬도·r0 연결 성분 수·공간 크기·선택 이웃 수·선회량 시계열에서 조건별 충족 시각, 실패 양상(마지막 100 s), 수렴 뒤 선회량을 계산했습니다.</li><li><b>재시뮬레이션</b>: 실패 에피소드 전부와 비교 표본 {evidence["manifest"]["resim_jobs"]:,}회를 같은 실행기로 다시 돌려(저장된 궤적과 비트 단위로 같음) 위치·선택 기록에서 낙오 개체의 위치(무리 중심 기준 진행 방향·옆 방향), 서로 고른 수, 스텝당 선택 변화율, 최대 선회율에 걸린 비율, MTI·MST 모드를 계산했습니다.</li><li><b>회전 정도(milling)</b>: 무리 중심에 대한 각운동량 합의 크기 ÷ 각 개체 각운동량 크기의 합(0 = 회전 없음, 1 = 완전한 소용돌이).</li><li><b>개입 실험</b>: k-NN k=15 실패 전부를 300 s까지 그대로 돌린 뒤 누가 누구를 고르는지만 바꿔 600 s까지 이어 돌렸고, 수렴한 FC 무리에서 가장 뒤의 개체를 옮겨 FC로 다시 돌렸습니다.</li><li><b>분위 비교</b>: 같은 초기조건 500개 전체(실패는 600 s 안에 수렴하지 못한 것으로 셈)의 수렴 시간 분위를 FC와 비교했습니다. FC 자신의 수렴 시간으로 초기조건을 나누는 분석은 평균으로의 회귀가 섞여 쓰지 않습니다.</li><li><b>공통 표본</b>: 수렴 뒤 조향은 각 방법의 성공률 우선 설정을 같은 40개 초기조건에서 다시 돌려 비교했고, Random은 같은 초기조건에서 무작위 추첨만 바꿔 20번씩 다시 돌렸습니다.</li></ul><p class="hint">생성: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_weakness_evidence --stage all, eval.heuristic_random_spread, eval.heuristic_straggler_snapshot · 결과는 weakness_evidence_20261119, random_spread_20261119, straggler_snapshot_20261119 폴더와 각 MANIFEST.json의 해시로 고정됩니다.</p></article></div></section>'''


def comparison_section():
    fc_cards = [('Random', 'p=1'), ('k-NN', 'k=19'), ('k-Farthest', 'k=19'), ('Highest Degree', 'β=19'), ('MST', 'k=19 · C≥315')]
    fc_note = ('<aside class="fc-equivalence" aria-label="FC와 선택이 같은 설정"><div class="fc-equivalence-heading"><strong>FC와 선택이 같은 설정</strong><span>20대 실험 기준</span></div>'
               '<p>아래 설정은 다른 19명을 모두 고르므로 FC와 결과가 같습니다. ‘FC와 같은 설정 포함’ 보기에서 대표로 뽑히면 <b>FC 동일</b>로 표시합니다.</p>'
               '<div class="fc-equivalence-grid">' + ''.join(f'<div><span>{esc(a)}</span><b>{esc(b)}</b></div>' for a, b in fc_cards) + '</div>'
               '<p class="fc-equivalence-caption">앞의 네 설정은 FC 기록을 재사용했고, MST C=350은 500개 시계열을 FC와 대조했습니다. '
               'τ=1초·배율 100에서 MST 점수 상한은 100π≈314.16이므로 C≥315는 k-NN과 같고 k=19이면 FC와 같습니다. '
               '<a href="extra_mst_fc_parity_20261105/MST_FC_PARITY.json">동일성 확인 ↗</a></p></aside>')
    group_options = ''.join(f'<option value="{g}"{" selected" if g == "all_nonfc" else ""}>{esc(t)}</option>' for g, t in GROUPS)
    charts = []
    for group, _ in GROUPS:
        hidden = '' if group == 'all_nonfc' else ' hidden'
        charts.append(f'<div class="card comparison-chart success-wide" data-group="{group}" data-floor="any"{hidden}>'
                      + chart('success_rate', '최종 성공률 · 높을수록 좋음', '', True, group=group) + '</div>')
    for metric, title, unit in [('tc_seconds_median', '수렴 시간 · 낮을수록 좋음', '초'), ('E1_median', '회전 비용 E1 · 낮을수록 좋음', ''),
                                ('E2_median', '제어 에너지 E2 · 낮을수록 좋음', '')]:
        for group, _ in GROUPS:
            for floor in FLOORS:
                hidden = '' if group == 'all_nonfc' and floor == DEFAULT_FLOOR else ' hidden'
                charts.append(f'<div class="card comparison-chart success-wide" data-group="{group}" data-floor="{floor}"{hidden}>'
                              + chart(metric, title, unit, floor=int(floor), group=group) + '</div>')
    return f'''<section id="basic-results" aria-labelledby="results-title"><h2 id="results-title">04 · 성능 비교</h2>
<p>각 방법의 대표 설정을 같은 초기조건 500개에서 평가했습니다. ‘선정 기준’을 바꾸면 FC와 같은 설정을 포함한 대표나 탐색 전 기본값을 볼 수 있습니다.
기본 보기(FC와 다른 설정 중 최적, 하한 없음)에서 방법 행을 누르면 10번에서 그 설정의 실제 궤적이 열립니다.</p>
{fc_note}
<div class="controls"><label for="compare-floor">검증 성공률 하한</label><select id="compare-floor">{floor_options()}</select>
<label for="compare-group">선정 기준</label><select id="compare-group">{group_options}</select></div>
<div class="grid">{''.join(charts)}</div>
{tie_section()}
<details class="component-detail"><summary>상태 전환·지각 계열 기본값 · 수렴 조건별 도달 횟수 보기</summary>
<p class="hint">각 조건을 독립적으로 한 번이라도 만족한 횟수입니다. 세 조건이 같은 시점에 충족돼야 수렴입니다.</p><div class="card">{component_chart()}</div>
<p class="hint">정렬: φ&gt;0.98을 50상태, 연결: 근접 그래프 연결을 100상태, 공간 안정: s<sub>ent</sub> 상대 변동폭 5% 미만을 100상태 유지. 숫자는 500회 중 횟수, 평균 선택 인원은 에피소드 평균의 중앙값입니다.</p></details>
<div class="callout"><b>집계 기준:</b> 성공률은 500회 전체로, 시간·E1·E2는 수렴한 실행만으로 계산합니다(원고와 같음). 실패가 많은 설정의 시간·비용은 쉬운 초기조건만 남은 값이므로 막대 옆 성공 횟수와 함께 읽어야 합니다.</div>
<p class="hint">검은 선은 성공률의 Wilson 95% 구간 또는 수렴한 실행 비용의 사분위 범위입니다. 그래프마다 가로축 범위가 다릅니다. E1: m/s, E2: rad²/s. FC 대비 짝 비교는 07번, 결과 차이의 원인은 05·06번에 있습니다.</p></section>'''


def tiles_section():
    return f'''<section id="optimal-results" aria-labelledby="optimal-title"><h2 id="optimal-title">08 · 지표별 선정 파라미터</h2>
<p class="hint">04번의 선정 기준·성공률 하한과 연동됩니다. 각 칸의 작은 글씨는 그 설정의 검증 성공 수입니다.</p>
<div class="controls"><label for="floor">검증 성공률 하한</label><select id="floor">{floor_options()}</select></div>
<div class="tiles" id="tiles"></div>
<div class="callout">낮은 시간·비용이 높은 성공률을 보장하지 않습니다. 각 칸의 <b>검증 성공 수</b>를 함께 보세요.</div>
<p class="hint">하한은 검증 100회의 관측값이며 원고에서 정한 조건이 아닙니다. MFNN 구역 수 = 코드 k − 1. FC·Voronoi·Active Search는 고정 규칙이라 표시하지 않습니다.</p></section>'''


REVAL_BORDER = '검은 테두리는 검증 300회로 FC를 제외하고 고른 성공률 대표와, 성공률 90% 이상에서 고른 시간·E1·E2 대표 설정입니다.'


def reval_study(policy):
    """The dense study with this method's selection replaced by the 300-seed picks (for the heatmap outlines)."""
    picks = {m: REVAL['selection'][(policy, 'all_nonfc', m, 0 if m == 'success' else int(DEFAULT_FLOOR))] for m in ('success', 'tc_seconds', 'E1', 'E2')}
    key = 'nonfc_families' if policy == 'motion_salience' else 'families'
    families = dict(wide['selection'][key])
    families[policy] = dict(families[policy], success=picks['success'], floors={'0': {m: picks[m] for m in ('tc_seconds', 'E1', 'E2')}})
    return dict(wide, selection=dict(wide['selection'], **{key: families}))


SWEEP_INTRO = ('선택한 방법의 검증 100회 결과입니다. 파라미터가 하나인 방법은 성공률·시간·E1·E2 네 칸 그래프로, 둘 이상인 방법은 격자와 표로 보여 줍니다.'
               if not args.summary else
               '파라미터가 하나인 방법(Random, Metric Distance, k-NN, k-Farthest, Highest Degree, MFNN)은 모든 값을 검증 300회(seed 1000–1099, 2000–2199)로 돌린 '
               '성공률·시간·E1·E2 그래프입니다. MST·MTI는 300회로 다시 검증한 후보 표 아래에 처음 탐색한 격자(검증 100회)를 함께 두었습니다. '
               'Gazing Preference·Visual Attention·Active Search는 다시 검증하지 않아 검증 100회 결과입니다.')


def sweep_section():
    plots = []
    for i, policy in enumerate(SWEEP_METHODS):
        hidden = '' if i == 0 else ' hidden'
        if policy in PNG_SWEEPS and REVAL:
            data = base64.b64encode(REVAL['sweeps'][policy]).decode()
            body = f'<img alt="{esc(SHORT[policy])} 검증 300회 파라미터와 성공률·시간·E1·E2 그래프" src="data:image/png;base64,{data}">'
        elif policy in PNG_SWEEPS:
            data = base64.b64encode((r / 'figures' / f'{policy}_parameter_sweep.png').read_bytes()).decode()
            body = f'<img alt="{esc(SHORT[policy])} 검증 파라미터와 성공률·시간·E1·E2 그래프" src="data:image/png;base64,{data}">'
        elif REVAL and policy in REVAL['policies']:
            # MST and MTI: the 300-seed candidates first, then the first 100-seed grid with the 300-seed picks outlined
            study = reval_study(policy)
            heat = dense_motion_heatmap(study) if policy == 'motion_salience' else dense_mti_heatmap(study)
            for old, new in (('검은 테두리는 성공률 하한 없음에서 FC를 제외하고 고른 성공률·시간·E1·E2 대표 설정입니다.', REVAL_BORDER),
                             ('검은 테두리는 성공률 하한 없음에서 고른 성공률·시간·E1·E2 대표 설정입니다.', REVAL_BORDER),
                             (' · FC 제외 하한 없음 선정', ' · 300회 재검증 선정'), (' · 하한 없음 선정', ' · 300회 재검증 선정')):
                heat = heat.replace(old, new)
            assert REVAL_BORDER in heat and '하한 없음' not in heat, policy
            body = (summary.reval_table(policy, REVAL, parameter_label, SHORT[policy], fc_equivalent)
                    + '<p><b>처음 탐색한 격자 · 검증 100회</b></p>' + heat + wide_table(policy, wide['validation']))
        else:
            heat = dense_motion_heatmap(wide) if policy == 'motion_salience' else dense_mti_heatmap(wide) if policy == 'mti' else ''
            body = heat + wide_table(policy, wide['validation'])
        if args.summary and policy == 'gazing_preference':
            body = summary.gaze_sweep() + body
        if args.summary and policy == 'active_search':
            body = summary.active_sweep() + body
        plots.append(f'<div class="sweep" id="sweep-{policy}"{hidden}>{body}</div>')
    options = ''.join(f'<option value="{p}">{esc(SHORT[p])}</option>' for p in SWEEP_METHODS)
    return f'''<section id="parameter-sweep" aria-labelledby="sweep-title"><h2 id="sweep-title">09 · 파라미터를 바꾸면?</h2>
<p class="hint">{SWEEP_INTRO}</p>
<div class="controls"><label for="method">휴리스틱</label><select id="method">{options}</select></div><div class="card">{''.join(plots)}</div>
<p class="hint">그래프의 옅은 띠는 성공률 신뢰구간 또는 수렴한 실행의 사분위 범위입니다. 표는 성공 수 내림차순, 같으면 수렴 시간 중앙값 오름차순입니다. 미수렴 비용은 0이 아니라 미정(—)입니다.</p></section>'''


def appendix_c():
    links = [
        ('final/summary.csv', '개수·거리·공간 구조 계열 최종 500회 요약'),
        ('validation/summary.csv', '같은 계열 검증 100회 요약'),
        ('metric_optima_20261104/by_metric.csv', '지표별 대표 설정'),
        ('frozen_selection.json', '최종 평가 전 고정한 선정'),
        ('extra_five_nominal_20261105/summary.csv', '상태 전환·지각 계열 기본값 결과'),
        ('extra_five_nominal_20261105/criterion_component_summary.csv', '수렴 조건별 도달 횟수'),
        ('attention_dense_20261112/final/summary.csv', '세밀 탐색 최종 500회 요약'),
        ('attention_dense_20261112/RESULTS_INTEGRITY.json', '세밀 탐색 검증 기록'),
        ('mti_dense_20261112/final/summary.csv', 'MTI 세밀 탐색 최종 500회 요약'),
        ('mti_dense_20261112/RESULTS_INTEGRITY.json', 'MTI 세밀 탐색 검증 기록'),
        ('non_fc_optima_20261105/selection.csv', 'FC와 다른 설정 중 최적 선정 기록'),
        ('active_search_fixed_rule_20261112/reference.json', 'Active Search 고정 기준'),
        ('HEURISTIC_REPORT_COMBINED_KO.html', '이전 통합 보고서 (개수·거리·공간 구조 계열)'),
        (weakness.EVIDENCE + '/MANIFEST.json', '단점 분석 근거 파일 해시'),
        (weakness.EVIDENCE + '/data/stats.json', '05·06번 통계'),
        (weakness.EVIDENCE + '/data/examples.json', '05·06번 궤적 예시 수치'),
        (weakness.EVIDENCE + '/data/traj_metrics.jsonl', '재시뮬레이션 에피소드별 궤적 지표'),
        (weakness.EVIDENCE + '/data/extra_metrics.jsonl', '상태 전환·지각 계열 기본값 궤적 지표'),
    ]
    items = ''.join(f'<li><a href="{a}">{esc(t)}</a></li>' for a, t in links)
    m = manuscript['path'] if manuscript else '없음'
    m_hash = sha(manuscript['path'])[:16] if manuscript else '—'
    return (f'<section id="sources" class="appendix" aria-labelledby="sources-title"><h2 id="sources-title">부록 C · 원자료와 재현 정보</h2>'
            f'<ul class="source-list">{items}</ul>'
            f'<p class="hint">원고 대조: {esc(Path(m).name)} (sha256 {m_hash}…). 짝 비교는 이 보고서를 만들 때 최종 episodes CSV에서 다시 계산했고 '
            f'(Wilcoxon 부호순위, Holm 보정 {paired["_holm_family_size"]}개 검정), 원고 표의 dKNN 값은 계산 없이 인용했습니다. '
            '생성: env -u PYTHONPATH .venv/bin/python -m eval.heuristic_visual_report · 검증: python3 -m eval.heuristic_visual_report_verify</p></section>')


# ----------------------------------------------------------------------------- page

def tile_payloads():
    default_rows = []
    for policy in TILE_METHODS:
        arm = DEFAULT_ARMS[policy]
        label = parameter_label(policy, json.loads(rows[arm]['parameters_json']))
        for floor in FLOORS:
            for objective in ('tc_seconds', 'E1', 'E2'):
                default_rows.append(dict(success_floor_percent=floor, policy=policy, objective=objective,
                                         parameter_display=label, default=True))
    def with_ties(items, group):
        out = []
        for item in items:
            item = dict(item)
            ties = tied_arms(item['policy'], item['objective'], item['success_floor_percent'], group, item['arm_id'])
            if ties:
                item['tie_display'] = ', '.join(tie_label(item['policy'], json.loads(validation[a]['parameters_json'])) for a in ties)
            out.append(item)
        return out
    dump = lambda value: json.dumps(value, ensure_ascii=False).replace('</', '<\\/')
    if args.summary:
        return dump([]), dump([]), dump(default_rows), dump([[p, SHORT[p]] for p in TILE_METHODS])
    return dump(with_ties(opt, 'all')), dump(with_ties(nonfc_opt, 'all_nonfc')), dump(default_rows), dump([[p, SHORT[p]] for p in TILE_METHODS])


traj = trajectory_parts(r, '10')
assert traj is not None
traj_style, traj_section, traj_tail = traj
if args.lite:
    traj_section = ('<section id="trajectory-cases" aria-labelledby="trajectory-title"><h2 id="trajectory-title">10 · 실제 에피소드 · 궤적과 이웃 선택</h2>'
                    '<p class="callout">공유용 경량판이라 0.1초 단위 궤적 재생 데이터(약 150MB)를 넣지 않았습니다. '
                    + ('궤적 재생은 ' if args.summary else '궤적 재생과 그래프 행 클릭 이동은 ') +
                    f'<a href="{FULL_NAME}">전체판</a>에서 볼 수 있습니다. 단점 항목의 궤적 그림은 이 판에도 모두 들어 있습니다.</p></section>')
    traj_tail = ''
data_json, nonfc_json, default_json, methods_json = tile_payloads()
evaluation_payload = json.dumps({a: v for a, v in paired.items() if not a.startswith('_')}, ensure_ascii=False,
                                separators=(',', ':')).replace('</', '<\\/')

nav_items = [('summary', '핵심 결과'), ('philosophy', '01 설계 철학'), ('algorithms', '02 휴리스틱 13개'),
             ('experiment-protocol', '03 실험 설계'), ('basic-results', '04 성능 비교'), ('mechanisms', '05 실패·지연 메커니즘'),
             ('rule-weaknesses', '06 규칙별 단점'), ('evaluation', '07 원고 주장 평가'), ('optimal-results', '08 지표별 파라미터'),
             ('parameter-sweep', '09 파라미터 변화'), ('trajectory-cases', '10 실제 궤적'), ('search-space', '부록')]
nav = '<nav class="visual-nav" aria-label="보고서 목차">' + ''.join(f'<a href="#{a}">{esc(t)}</a>' for a, t in nav_items) + '</nav>'

BASE_STYLE = '''<style>
:root{--ink:#14394a;--muted:#687d81;--green:#087e6c;--line:#dce6df;--bg:#f4f7f2}*{box-sizing:border-box}
body{margin:0;background:var(--bg);font:15px/1.65 system-ui,-apple-system,"Malgun Gothic",sans-serif;color:var(--ink);word-break:keep-all}
main{max-width:1200px;margin:auto;padding:44px 24px 70px}h1{font-size:clamp(30px,5vw,46px);letter-spacing:-.04em;line-height:1.22;margin:12px 0}
h2{font-size:26px;letter-spacing:-.03em;margin:60px 0 10px;padding-top:6px;border-top:2px solid var(--line)}h3{letter-spacing:-.02em}
section.appendix h2{font-size:22px}.eyebrow{color:var(--green);font-weight:800;font-size:12px;letter-spacing:.13em}.subline{color:var(--muted);font-size:16px;margin:0}
.chips{display:flex;flex-wrap:wrap;gap:9px;margin:20px 0}.chip{background:#e3eee6;border-radius:3px;padding:6px 13px;font-size:13px;font-weight:650}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{background:#fff;border:1px solid var(--line);border-radius:3px;padding:18px;overflow:hidden}
.card svg{display:block;width:100%;height:auto}.success-wide{grid-column:1/-1}.success-wide>svg{min-width:760px}
.ctitle{font-size:17px;font-weight:750;fill:#173f4b}.label{font-size:13px;font-weight:700;fill:#173f4b}.sub{font-size:11px;fill:#718487}.value{font-size:13px;font-weight:700;fill:#173f4b}
.hint{color:var(--muted);font-size:13px}.callout{background:#e2f1e8;border-radius:3px;padding:14px 18px;margin:16px 0;color:#194f43}.callout b{color:#076a5b}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:18px 0}.controls label{font-weight:750}
select{border:1px solid #b8d0c2;border-radius:3px;padding:10px 14px;font:inherit;color:var(--ink);background:white}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.tile{background:#fff;border:1px solid var(--line);border-radius:3px;padding:17px}.tile h3{margin:0 0 12px;font-size:16px}
.line{display:flex;justify-content:space-between;gap:8px;border-top:1px solid #edf2ed;padding:9px 0}.line span{color:#536e73}.line b{color:#087e6c}.line small{display:block;font-size:11px;color:#7c8e8b;text-align:right}
.sweep img{width:100%;height:auto;display:block}.foot{border-top:1px solid var(--line);padding-top:22px;margin-top:50px;color:var(--muted);font-size:13px}a{color:#087e6c}
[hidden]{display:none!important}html{scroll-behavior:smooth;scroll-padding-top:18px}
.visual-nav{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 18px}
.visual-nav a{background:#fff;border:1px solid var(--line);border-radius:3px;padding:7px 12px;color:var(--ink);text-decoration:none;font-size:13px;font-weight:650}
.visual-nav a:hover,.visual-nav a:focus-visible{border-color:var(--green);color:var(--green)}
.fc-equivalence{margin:16px 0 18px;padding:16px 20px;border:1px solid #e9c89d;border-radius:3px;background:#fff8ed;color:#63451f}
.fc-equivalence-heading{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.fc-equivalence-heading strong{font-size:16px;color:#824714}
.fc-equivalence-heading span{font-size:11px;font-weight:750;color:#926842;border-radius:3px;background:#f7e8d2;padding:3px 9px}
.fc-equivalence p{margin:8px 0;font-size:13px;line-height:1.55}.fc-equivalence-grid{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.fc-equivalence-grid div{display:flex;gap:8px;align-items:center;padding:7px 11px;border-radius:3px;background:#fff;border:1px solid #f0dec5;font-size:12px}
.fc-equivalence-grid b{color:#995318}.fc-equivalence .fc-equivalence-caption{font-size:12px;color:#80694f}.fc-mark{font-size:10px;font-weight:800;fill:#9b4d17}.tie-note{fill:#9b4d17;font-weight:700}.wide-table.tie-table{max-height:none}.tie-table td{font-size:13px}
.algorithm-legend{display:flex;align-items:center;gap:12px 19px;flex-wrap:wrap;margin:14px 0 4px;font-size:12px;color:#58716f}
.algorithm-legend span{display:inline-flex;align-items:center;gap:6px}.legend-ego{width:14px;height:14px;clip-path:polygon(0 0,100% 50%,0 100%,20% 50%);background:#076d65}
.legend-selected,.legend-other{width:10px;height:10px;border-radius:50%;background:#b95b21}.legend-other{background:#becbc8}.legend-edge{width:18px;border-top:2px solid #b95b21;opacity:.7}
.algorithm-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:20px 0}
.algorithm-card{min-width:0;background:white;border:1px solid var(--line);border-radius:3px;padding:16px 18px;display:flex;flex-direction:column}
.algorithm-card header{min-height:150px}.algorithm-name{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;margin-top:8px}
.algorithm-name h3{font-size:19px;line-height:1.3;margin:0}.algorithm-name span{font-size:12px;color:#4f6a6c;font-weight:650}
.algorithm-source{margin:3px 0 0;font-size:11px;color:#6f8284}.algorithm-card header p:last-child{font-size:13px;color:#3f5a5d;margin:8px 0 12px;line-height:1.6}
.algorithm-drawing{background:#f5f7f2;border-radius:3px;overflow:hidden}.algorithm-drawing svg{display:block;width:100%;height:auto}
.algorithm-facts{display:grid;grid-template-columns:auto 1fr;gap:4px 10px;margin:12px 0 0;font-size:12px}.algorithm-facts dt{font-weight:750;color:#33524f}.algorithm-facts dd{margin:0;color:#4f6668}
.algorithm-note{margin:8px 0 0;font-size:11.5px;line-height:1.6;color:#7a5a37;background:#fbf5ec;padding:6px 8px;border-radius:3px}
.component-detail{margin:16px 0;padding:17px 20px;background:white;border:1px solid var(--line);border-radius:3px}
.component-detail summary{cursor:pointer;font-weight:750;color:var(--green)}.component-detail .card{margin:12px 0 6px}
.sweep{overflow-x:auto}.sweep svg{display:block;min-width:880px;height:auto}
.protocol-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.protocol-grid .protocol-wide{grid-column:1/-1}.protocol-grid article{border:1px solid #d1dcd5;background:#fff;padding:16px;border-radius:3px}
.protocol-grid h3{margin:0 0 4px}.protocol-grid p,.protocol-grid li{font-size:14px}.protocol-grid .wide-table{max-height:none}
.source-list{columns:2;font-size:14px}.source-list li{break-inside:avoid;margin:3px 0}
.diagram{--orange:#b95b21;--teal:#076d65}.diagram .gridline{stroke:#d9e2dc;stroke-width:.6}
.diagram text{font-family:inherit;fill:#526770;font-size:11px;font-weight:550}.diagram .tiny{font-size:10px}
.diagram .selected-edge{stroke:var(--orange);stroke-width:1.8;opacity:.68}.diagram .neighbor{fill:#dde4e3;stroke:#bac8c6;stroke-width:1.3}
.diagram .chosen{fill:var(--orange);stroke:#fff;stroke-width:2}.diagram .chosen-label{fill:#7d3b12;font-weight:750}
.diagram .ego{fill:var(--teal);stroke:white;stroke-width:2}.diagram .ego-label{fill:var(--teal);font-weight:750}
.diagram .guide{stroke:#90a79a;stroke-width:1.2;stroke-dasharray:4 4;fill:none}.diagram .mode-label{fill:var(--teal);font-size:11px;font-weight:700}
.diagram .context-link{stroke:#bfcdd0;stroke-width:1;opacity:.55}.diagram .voronoi-cell{fill:#e4ede7;stroke:#adbfb3;stroke-width:.9}
.diagram .central-cell{fill:#bedcc9;fill-opacity:.55;stroke:var(--teal);stroke-width:1.6}.diagram .degree{fill:#587367;font-size:10px}
.diagram .ghost{fill:none;stroke:#899db0;stroke-width:1.2;stroke-dasharray:3 3;opacity:.85}
.diagram .heading{stroke:var(--teal);stroke-width:1;stroke-dasharray:3 3;opacity:.6}
.diagram .probability{fill:var(--orange);opacity:.12}.diagram .velocity{stroke:#678c85;stroke-width:1.3}.diagram .score{fill:#687c8e;font-size:10px}
@media(max-width:950px){.algorithm-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:750px){main{padding:28px 14px 50px}.grid,.tiles,.protocol-grid{grid-template-columns:1fr}.card{padding:10px}.value{font-size:12px}.source-list{columns:1}}
@media(max-width:560px){.algorithm-grid{grid-template-columns:1fr}.algorithm-card header{min-height:0}.visual-nav a{padding:6px 10px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{.sweep[hidden]{display:block!important}.sweep,.card,.algorithm-card{break-inside:avoid}.controls,.visual-nav{display:none}}
</style>'''

SCRIPT = '''<script>const sets={all:DATA,all_nonfc:NONFC,default:DEFAULTS};const methods=METHODS;
const metrics=[['tc_seconds','수렴 시간'],['E1','회전 비용 E1'],['E2','제어 에너지 E2']];
function render(){const floor=document.getElementById('floor').value,group=document.getElementById('compare-group').value;const rows=sets[group];
document.getElementById('compare-floor').value=floor;
document.querySelectorAll('.comparison-chart').forEach(el=>el.hidden=el.dataset.group!==group||(el.dataset.floor!=='any'&&el.dataset.floor!==floor));
document.getElementById('tiles').innerHTML=metrics.map(([m,title])=>'<div class="tile"><h3>'+title+'</h3>'+methods.map(([p,name])=>{const x=rows.find(r=>r.success_floor_percent===floor&&r.policy===p&&r.objective===m);
return '<div class="line"><span>'+name+'</span><div>'+(x?'<b>'+x.parameter_display+'</b><small>'+(x.default?'기본값':'검증 '+x.validation_n_success+'/100')+'</small>'+(x.tie_display?'<small>동률: '+x.tie_display+'</small>':''):'<b>해당 없음</b>')+'</div></div>'}).join('')+'</div>').join('')}
document.getElementById('floor').addEventListener('change',render);document.getElementById('compare-group').addEventListener('change',render);
document.getElementById('compare-floor').addEventListener('change',e=>{document.getElementById('floor').value=e.target.value;render()});
document.getElementById('method').addEventListener('change',e=>document.querySelectorAll('.sweep').forEach(el=>el.hidden=el.id!=='sweep-'+e.target.value));render();</script>'''
SCRIPT = (SCRIPT.replace('DATA', data_json, 1).replace('NONFC', nonfc_json, 1)
          .replace('DEFAULTS', default_json, 1).replace('METHODS', methods_json, 1))

header = f'''<header><div class="eyebrow">NEIGHBOR SELECTION · HEURISTICS</div><h1>이웃 선택 휴리스틱 비교</h1>
<p class="subline">ACS 군집 비행에서 수작업 이웃 선택 규칙 12개를 FC와 비교하고, 원고 주장의 관점에서 평가했습니다.</p>
<div class="chips"><span class="chip">드론 20대 · 배치 폭 250m</span><span class="chip">600초 · dt 0.1초</span><span class="chip">검증 100회 → 최종 500회</span><span class="chip">수렴 기준 c2_eval_w100_start</span></div>{nav}</header>'''

page = ('<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>이웃 선택 휴리스틱 비교</title>' + BASE_STYLE + WIDE_STYLE + SEARCH_SPACE_STYLE + evaluation.STYLE + weakness.STYLE + traj_style
        + '</head><body><main>' + header
        + evaluation.summary_section(ctx, facts, weak)
        + evaluation.philosophy_section(ctx)
        + cards_section() + protocol_section() + comparison_section()
        + weakness.mechanisms_section(evidence, ctx)
        + weakness.rules_section(evidence, ctx, evaluation.mti_detail(ctx))
        + evaluation.evaluation_section(ctx, facts, weak)
        + tiles_section() + sweep_section() + traj_section
        + search_space_section(r) + same_axis_section(wide) + appendix_c()
        + '<footer class="foot">명목 조건: N=20, L=250m, dt=0.1초, 6,000스텝, 완전 통신, 선택은 정렬항·결합항 모두에 적용. '
          '휴리스틱 결과는 선택 규칙을 ACS에 옮긴 성능이며 원 논문 제어기 전체의 성능이 아닙니다.</footer></main>'
        + SCRIPT + f'<script id="evaluation-data" type="application/json">{evaluation_payload}</script>' + traj_tail + '</body></html>')

if args.summary:
    relabel = lambda html_, old, new: html_.replace(f'>{old}', f'>{new}', 1)
    sum_nav = [('sum-overview', '핵심 단점 표'), ('algorithms', '01 휴리스틱 13개'), ('basic-results', '02 성능 비교'), ('sum-weaknesses', '03 휴리스틱별 단점'),
               ('sum-common', '04 전체 단점'), ('parameter-sweep', '05 파라미터 변화'), ('trajectory-cases', '06 실제 궤적'), ('sum-proposal', '제안')]
    sum_header = ('<header><div class="eyebrow">NEIGHBOR SELECTION · HEURISTICS · 간략판</div><h1>이웃 선택 휴리스틱 비교 · 간략판</h1>'
                  '<p class="subline">ACS 군집 비행에서 수작업 이웃 선택 규칙 12개를 FC와 비교한 결과와 각 규칙의 핵심 단점만 모았습니다.</p>'
                  '<div class="chips"><span class="chip">드론 20대 · 배치 폭 250m</span><span class="chip">600초 · dt 0.1초</span>'
                  '<span class="chip">검증 300회 → 최종 500회</span></div>'
                  '<nav class="visual-nav" aria-label="보고서 목차">' + ''.join(f'<a href="#{a}">{esc(t)}</a>' for a, t in sum_nav) + '</nav></header>')
    hidden_tiles = f'<div hidden><select id="floor">{floor_options()}</select><div id="tiles"></div></div>'
    page = ('<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>휴리스틱 비교 간략판</title>' + BASE_STYLE + WIDE_STYLE + evaluation.STYLE + weakness.STYLE + summary.STYLE + traj_style
            + '</head><body><main>' + sum_header + summary.overview_section(evidence, rows, chosen)
            + relabel(cards_section(), '02 · 휴리스틱 13개', '01 · 휴리스틱 13개')
            + relabel(comparison_section(), '04 · 성능 비교', '02 · 성능 비교').replace(
                'FC 대비 짝 비교는 07번, 결과 차이의 원인은 05·06번에 있습니다.', '결과 차이의 원인은 03·04번에 있고, FC 대비 짝 비교 통계는 전체판에 있습니다.').replace(
                '기본 보기(FC와 다른 설정 중 최적, 하한 없음)에서 방법 행을 누르면 10번에서 그 설정의 실제 궤적이 열립니다.',
                '간략판은 파라미터를 검증 300회(seed 1000–1099와 2000–2199)로 다시 골랐습니다. 100회로는 성공률이 몇 %p 차이 나는 설정의 순위가 '
                '뒤바뀌었기 때문입니다. 수렴 시간·E1·E2는 수렴한 실행만으로 계산하므로, 몇 번만 수렴한 설정이 뽑히지 않도록 검증 성공률 하한(기본 90%)을 '
                '두고 하한 없는 보기는 뺐습니다. 또 중앙값이 가장 낮은 설정이라도 같은 초기조건(둘 다 수렴한 것)에서 성공률 최선 설정보다 유의하게 '
                '좋지 않으면(단측 Wilcoxon p ≥ 0.05) 성공률 최선 설정을 그대로 두고 ‘성공률 최선 유지’로 표시했습니다. 중앙값 차이가 0.1–1 s 수준이던 '
                '이런 설정은 최종 500회에서 순서가 뒤집혔습니다(예: Metric Distance E2 최적 R=130). MST·MTI는 처음 검증 100회에서 MST 80회, MTI 90회 이상 수렴한 설정만 300회로 다시 검증했습니다. '
                'Gazing Preference와 Active Search는 원래 파라미터 범위에서 '
                '수렴한 설정이 없어, 범위를 넓힌 탐색에서 가장 많이 수렴한 설정(Gazing λ=8 · θ=-60°, Active Search 이력 1스텝)을 보여 줍니다. '
                '두 설정 모두 검증 수렴이 50회 미만이라 시간·E1·E2 그래프에도 같은 설정을 표시했습니다.')
            + summary.weakness_section(evidence, rows, chosen, SHORT)
            + summary.common_section(evidence, chosen, SHORT)
            + relabel(sweep_section(), '09 · 파라미터를 바꾸면?', '05 · 파라미터를 바꾸면?')
            + relabel(traj_section, '10 · 실제 에피소드', '06 · 실제 에피소드').replace(
                '06 · 실제 에피소드 · 궤적과 이웃 선택</h2>', '06 · 실제 에피소드 · 궤적과 이웃 선택</h2>' + (
                    '' if args.lite else '<p class="callout">이 재생은 검증 100회·하한 없는 이전 선정의 설정입니다. 02번 그래프(검증 300회 재선정)와 설정이 다를 수 있으니 '
                    '재생 화면 위에 표시된 설정 이름을 확인하세요. Gazing Preference와 Active Search의 재생은 원래 파라미터 범위의 설정이고, '
                    '범위를 넓힌 설정의 성공·실패 궤적은 03번 카드의 그림에 있습니다.</p>'), 1)
            + summary.proposal_section() + hidden_tiles
            + '<footer class="foot">명목 조건: N=20, L=250m, dt=0.1초, 6,000스텝, 완전 통신, 선택은 정렬항·결합항 모두에 적용. '
              '전체 근거와 통계는 전체판(HEURISTIC_REPORT_VISUAL_KO.html)에 있습니다.</footer></main>'
            + SCRIPT + traj_tail + '</body></html>')

args.output.write_text(page, encoding='utf-8')
print(args.output, args.output.stat().st_size)
