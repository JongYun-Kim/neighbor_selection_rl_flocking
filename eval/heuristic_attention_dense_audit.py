"""Independent audit of original-axis dense search and its compact records.

Does not import the runner, its decoder, its selector, or its summary code.
Use --partial while computation is in progress; a completed audit requires every
chunk, summary, cache lineage, and validation-only selection to agree.
"""
import argparse
import gzip
import hashlib
import json
import math
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'artifacts/heuristic_study_20261103'
OUT = STUDY/'attention_dense_20261112'
METRICS = ('tc_seconds', 'E1', 'E2')


def digest(content):
    return hashlib.sha256(content).hexdigest()


def check_close(a, b, label):
    if a is None or pd.isna(a):
        assert b is None or pd.isna(b), (label, a, b)
    else:
        assert np.isclose(float(a), float(b), atol=1e-10, rtol=1e-12), (label, a, b)


def key(policy, p):
    return policy, json.dumps(p, sort_keys=True, separators=(',', ':'))


def check_plan(plan):
    specs = plan['grid']
    assert Counter(s['policy'] for s in specs) == dict(motion_salience=570, gazing_preference=37,
        visual_attention=36, active_search=1, mti=6)
    assert len({s['arm_id'] for s in specs}) == 650
    expected = set()
    def add(policy, p): expected.add(key(policy, p))
    for k in (12, 19):
        for radius in (60., 120., 190.):
            add('mti', dict(k=k, radius_m=radius, threshold_a=.1, threshold_b=.5))
    add('active_search', dict(time_window=10, alignment_enabled=True, search_enabled=True))
    thresholds = [0, .1, .25, .5, .75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30,
                  40, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 315, 325, 350]
    for k in range(1, 20):
        for threshold in thresholds:
            add('motion_salience', dict(k_neighbors=k, motion_salience_threshold=float(threshold),
                time_interval=1., velocity_diff_threshold=.2, scaling_factor=100.))
    for degrees in range(-90, 91, 5):
        add('gazing_preference', dict(theta_g=degrees*math.pi/180, lambda_coef=3., beta=.5))
    for alpha in [i/10 for i in range(1, 21)]+[i/4 for i in range(9, 17)]+[i/2 for i in range(9, 17)]:
        add('visual_attention', dict(selection_preference=alpha, robot_radius_m=1.))
    assert {key(s['policy'], s['parameters']) for s in specs} == expected
    assert plan['validation_seeds'] == list(range(1000, 1100))
    assert plan['final_seeds'] == list(range(1500, 2000))
    assert plan['environment'] == dict(n_agents=20, initial_position_bound=250., max_steps=6000)
    assert plan['policy_seed'] == 42
    assert plan['criterion'] == dict(id='c2_eval_w100_start', dt=.1, alignment_samples=50, stability_samples=100)
    for path, expected_hash in plan['source_csv_sha256'].items():
        assert digest((ROOT/path).read_bytes()) == expected_hash, path
    for path, expected_hash in plan['source_code_sha256'].items():
        target = OUT/'frozen_runner.py' if path == 'eval/heuristic_attention_dense.py' else ROOT/path
        assert digest(target.read_bytes()) == expected_hash, path
    signature = {k: v for k, v in plan.items() if k not in ('plan_sha256', 'created_unix')}
    assert digest(json.dumps(signature, sort_keys=True).encode()) == plan['plan_sha256']
    return {s['arm_id']: s for s in specs}


def decode(record):
    wrapper = json.loads(record.read_text())
    packed = record.with_suffix('.gz').read_bytes()
    assert digest(packed) == wrapper['sha256']
    content = gzip.decompress(packed)
    fields, offset = {}, 0
    for spec in wrapper['fields']:
        assert spec['offset'] == offset
        dtype = np.dtype(spec['dtype']); size = int(np.prod(spec['shape']))*dtype.itemsize
        assert spec['nbytes'] == size
        planes = np.frombuffer(content[offset:offset+size], dtype='u1').reshape(dtype.itemsize, -1)
        values = planes.T.copy().reshape(-1).view(dtype).reshape(spec['shape'])
        assert digest(values.tobytes()) == spec['decoded_sha256']
        fields[spec['name']] = values; offset += size
    assert offset == len(content)
    assert set(fields) == {'phi', 's_ent', 'n_comp_r0', 'mean_abs_u', 'mean_square_u', 'reward', 'cost_offsets', 'seeds'}
    return wrapper, fields


@lru_cache(maxsize=600)
def initial_hash(seed):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    n = int(rng.choice(np.asarray([20])))
    positions = rng.uniform(-125., 125., (n, 2))
    headings = rng.uniform(-math.pi, math.pi, n)
    velocities = 15.*np.stack((np.cos(headings), np.sin(headings)), axis=1)
    return digest(np.concatenate((positions, velocities, headings[:, None]), axis=1).tobytes())


def check_chunk(path, plan, specs):
    info, data = decode(path)
    assert info['plan_sha256'] == plan['plan_sha256']
    n = len(info['rows'])
    assert data['phi'].shape == data['s_ent'].shape == data['n_comp_r0'].shape == (n, 6001)
    assert data['phi'].dtype == data['s_ent'].dtype == data['reward'].dtype == np.dtype('f4')
    assert data['mean_abs_u'].dtype == data['mean_square_u'].dtype == np.dtype('f8')
    assert data['n_comp_r0'].dtype == np.dtype('u1')
    assert data['n_comp_r0'].min() >= 1 and data['n_comp_r0'].max() <= 20
    assert np.array_equal(data['seeds'], [r['seed'] for r in info['rows']])
    offsets = data['cost_offsets']; assert offsets.shape == (n+1,) and offsets[0] == 0
    for name in ('reward', 'mean_abs_u', 'mean_square_u'): assert offsets[-1] == len(data[name])
    # Reconstruct C2 from rolling primitives rather than importing judge_episode.
    ph, sp, co = (pd.DataFrame(data[k].T) for k in ('phi', 's_ent', 'n_comp_r0'))
    aligned = (ph.rolling(50).min() > .98).values
    connected = (co.rolling(100).max() == 1).values
    band = ((sp.rolling(100).max()-sp.rolling(100).min())/sp.rolling(100).mean()).values
    hits = aligned & connected & (band < .05)
    success_count = 0
    for b, row in enumerate(info['rows']):
        seed = int(row['seed']); spec = specs[row['arm_id']]
        assert seed in plan[row['split']+'_seeds']
        assert row['policy'] == spec['policy'] and json.loads(row['parameters_json']) == spec['parameters']
        assert row['steps_done'] == 6000 and row['n_agents'] == 20 and row['run_kind'] == 'full_horizon'
        assert row['criterion_id'] == 'c2_eval_w100_start'
        assert row['initial_state_sha256'] == initial_hash(seed)
        assert row['policy_rng_seed'] == int(np.random.SeedSequence([42, seed]).generate_state(1)[0])
        indices = np.flatnonzero(hits[:, b]); detect = int(indices[0]) if len(indices) else -1
        if detect >= 0:
            phi = data['phi'][b].astype(float)
            before = np.flatnonzero(~(phi[:detect+1] > .98))
            run_start = int(before[-1])+1 if len(before) else 0
            onset = max(run_start, detect-99)
        else: onset = -1
        assert int(row['success']) == int(detect >= 0)
        assert row['t_detect_step'] == detect and row['t_onset_step'] == onset
        lo, hi = map(int, offsets[b:b+2])
        assert hi-lo == (onset if onset >= 0 else 0)
        if onset >= 0:
            success_count += 1
            check_close(row['tc_seconds'], onset*.1, 'tc')
            check_close(row['E1'], 1.5*data['mean_abs_u'][lo:hi].sum(), 'E1')
            check_close(row['E2'], .1*data['mean_square_u'][lo:hi].sum(), 'E2')
            assert row['J_with_time_penalty'] == float(-np.nansum(data['reward'][lo:hi])), ('J', row['arm_id'], seed)
        else:
            for metric in (*METRICS, 'J_with_time_penalty'): assert row[metric] is None
    return n, success_count, info['rows']


def fc_alias(spec):
    p = spec['parameters']
    return spec['policy'] == 'motion_salience' and p['k_neighbors'] == 19 and p['motion_salience_threshold'] >= math.pi*100


def compare_frames_and_summary(frame, summary, split, plan, specs):
    expected_seeds = set(plan[split+'_seeds'])
    assert not frame.duplicated(['arm_id', 'seed']).any()
    assert (frame.initial_state_sha256 == frame.seed.map(lambda seed: initial_hash(int(seed)))).all()
    actual_summary = {}
    for arm, group in frame.groupby('arm_id'):
        assert len(group) == len(expected_seeds) and set(group.seed) == expected_seeds
        spec = dict(policy='fc', parameters={}) if arm == 'fc' else specs[arm]
        assert set(group.policy) == {spec['policy']}
        assert all(json.loads(value) == spec['parameters'] for value in group.parameters_json)
        good = group[group.success == 1]; bad = group[group.success == 0]
        assert bad[list(METRICS)].isna().all().all()
        assert (bad[['t_onset_step', 't_detect_step']] == -1).all().all()
        assert np.isfinite(good[list(METRICS)].to_numpy()).all()
        assert np.allclose(good.tc_seconds, good.t_onset_step*.1, atol=1e-8, rtol=0)
        row = summary.loc[arm]; assert row.n_runs == len(group) and row.n_success == len(good) and row.n_failure == len(bad)
        check_close(row.success_rate, len(good)/len(group), arm+' success_rate')
        stats = dict(arm_id=arm, policy=spec['policy'], parameters=spec['parameters'], n_success=len(good))
        for metric in METRICS:
            for label, q in [('q25', .25), ('median', .5), ('q75', .75)]:
                check_close(row[metric+'_'+label], good[metric].quantile(q), arm+' '+metric+' '+label)
            stats[metric] = float(good[metric].quantile(.5))
        actual_summary[arm] = stats
    return actual_summary


def independent_selection(stats, specs, nonfc):
    families, selected, defaults = {}, set(), {}
    default_parameters = dict(mti=dict(k=12, radius_m=60., threshold_a=.1, threshold_b=.5),
        active_search=dict(time_window=10, alignment_enabled=True, search_enabled=True),
        motion_salience=dict(k_neighbors=7, motion_salience_threshold=1., time_interval=1., velocity_diff_threshold=.2, scaling_factor=100.),
        gazing_preference=dict(theta_g=math.pi/3, lambda_coef=3., beta=.5),
        visual_attention=dict(selection_preference=1., robot_radius_m=1.))
    for arm, spec in specs.items():
        if spec['parameters'] == default_parameters[spec['policy']]: defaults[spec['policy']] = arm
    order = lambda row: tuple(row['parameters'][name] for name in sorted(row['parameters']))
    for policy in defaults:
        rows = [r for arm, r in stats.items() if r['policy'] == policy and not (nonfc and fc_alias(specs[arm]))]
        maximum = max(row['n_success'] for row in rows)
        winners = [r for r in rows if r['n_success'] == maximum]
        success = min(winners, key=lambda r: (r['tc_seconds'], order(r), r['arm_id']))['arm_id'] if maximum else defaults[policy]
        family = dict(max_success=maximum, success=success, default=defaults[policy], floors={})
        selected.update((success, defaults[policy]))
        for floor in (0, 90, 95, 100):
            eligible = [r for r in rows if r['n_success'] >= floor and r['n_success'] > 0]
            values = {}
            for metric in METRICS:
                arm = min(eligible, key=lambda r: (r[metric], -r['n_success'], order(r), r['arm_id']))['arm_id'] if eligible else None
                values[metric] = arm
                if arm: selected.add(arm)
            family['floors'][str(floor)] = values
        families[policy] = family
    return families, selected


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--partial', action='store_true'); parser.add_argument('--limit-chunks', type=int)
    parser.add_argument('--successful-chunks-only', action='store_true')
    args = parser.parse_args(); started = time.time()
    plan = json.loads((OUT/'plan.json').read_text()); specs = check_plan(plan)
    records = sorted(OUT.glob('*/chunks/*.bin.json'))
    if args.successful_chunks_only:
        records = [p for p in records if any(row['success'] for row in json.loads(p.read_text())['rows'])]
    if args.limit_chunks: records = records[:args.limit_chunks]
    total = successes = 0; compact_rows = {}
    for path in records:
        n, passed, rows = check_chunk(path, plan, specs); total += n; successes += passed
        for row in rows:
            identity = (row['split'], row['arm_id'], row['seed'])
            assert identity not in compact_rows
            compact_rows[identity] = {k: row[k] for k in ('policy', 'parameters_json', 'initial_state_sha256',
                'policy_rng_seed', 'success', 't_onset_step', 't_detect_step', *METRICS, 'J_with_time_penalty')}
    result = dict(all_checks_passed=True, complete=not args.partial, original_axis_configs=650,
        compact_chunks_checked=len(records), compact_episodes_checked=total,
        successful_compact_episodes_checked=successes, independent_rolling_criterion=True,
        lossless_byteplane_decode_verified=True, E1_E2_J_and_failed_NaN_verified=True,
        fixed_constants_and_active_history_verified=True)
    if not args.partial:
        assert args.limit_chunks is None and not args.successful_chunks_only, 'Full audit must inspect every compact record'
        proof = json.loads((OUT/'RESULTS_INTEGRITY.json').read_text()); assert proof['all_checks_passed']
        assert total == proof['new_validation_episodes']+proof['new_final_episodes']
        for file, name in [('validation/episodes.csv', 'validation_episodes_sha256'), ('final/episodes.csv', 'final_episodes_sha256'),
                           ('validation/summary.csv', 'validation_summary_sha256'), ('final/summary.csv', 'summary_sha256'),
                           ('nonfc_selection.csv', 'nonfc_selection_sha256'), ('series_index.json', 'series_index_sha256')]:
            assert digest((OUT/file).read_bytes()) == proof[name]
        val = pd.read_csv(OUT/'validation/episodes.csv', low_memory=False, float_precision='round_trip')
        final = pd.read_csv(OUT/'final/episodes.csv', low_memory=False, float_precision='round_trip')
        assert set(val.arm_id) == set(specs)|{'fc'} and len(val) == 65100
        val_stats = compare_frames_and_summary(val, pd.read_csv(OUT/'validation/summary.csv', float_precision='round_trip').set_index('arm_id'), 'validation', plan, specs)
        compare_frames_and_summary(final, pd.read_csv(OUT/'final/summary.csv', float_precision='round_trip').set_index('arm_id'), 'final', plan, specs)
        mapped = set()
        for frame in (val, final):
            for row in frame[frame.computed_from == 'attention_dense_20261112'].itertuples():
                identity = (row.split, row.arm_id, row.seed); original = compact_rows[identity]; mapped.add(identity)
                for name in ('policy', 'parameters_json', 'initial_state_sha256'):
                    assert getattr(row, name) == original[name]
                for name in ('policy_rng_seed', 'success', 't_onset_step', 't_detect_step', *METRICS, 'J_with_time_penalty'):
                    check_close(getattr(row, name), original[name], identity+(name,))
        assert mapped == set(compact_rows)
        families, chosen = independent_selection(val_stats, specs, False)
        nonfc, nonfc_chosen = independent_selection(val_stats, specs, True)
        frozen_bytes = (OUT/'frozen_selection.json').read_bytes(); frozen = json.loads(frozen_bytes)
        assert frozen['families'] == families and frozen['nonfc_families'] == nonfc
        assert set(frozen['final_arm_ids']) == chosen|nonfc_chosen
        assert set(final.arm_id) == chosen|nonfc_chosen|{'fc'}
        launch = json.loads((OUT/'final_launch.json').read_text())
        assert launch['selection_sha256'] == digest(frozen_bytes) == proof['selection_sha256']
        assert frozen['selected_unix'] <= launch['started_unix']
        assert set(launch['fresh_arms']) <= chosen|nonfc_chosen
        sources = {}
        reused_rows = 0
        for frame in (val, final):
            for source, group in frame[frame.computed_from != 'attention_dense_20261112'].groupby('computed_from'):
                if source not in sources: sources[source] = pd.read_csv(STUDY/source, low_memory=False, float_precision='round_trip').set_index(['arm_id', 'seed'])
                base = sources[source]
                for row in group.itertuples():
                    original = base.loc[(row.computed_arm_id, row.seed)]
                    assert row.initial_state_sha256 == original.initial_state_sha256
                    for name in ('success', 't_onset_step', 't_detect_step', *METRICS): check_close(getattr(row, name), original[name], name)
                    p = json.loads(row.parameters_json)
                    if row.reuse_kind == 'proved_nearest_equivalence':
                        assert row.policy == 'motion_salience' and p['motion_salience_threshold'] >= math.pi*100
                        assert p['time_interval'] == 1 and p['scaling_factor'] == 100 and p['velocity_diff_threshold'] == .2
                        assert original.policy == ('fc' if p['k_neighbors'] == 19 else 'nearest')
                        if p['k_neighbors'] != 19: assert json.loads(original.parameters_json)['k'] == p['k_neighbors']
                    else: assert row.policy == original.policy and p == json.loads(original.parameters_json)
                    reused_rows += 1
        result.update(validation_rows=len(val), final_rows=len(final), reused_rows_checked=reused_rows,
            summaries_recomputed=True, full_and_nonfc_validation_selection_verified=True,
            selected_union_frozen_before_final=True, reported_new_rows_match_compact_records=True,
            final_selection_sha256=digest(frozen_bytes))
    result['elapsed_seconds'] = time.time()-started
    target = OUT/('INDEPENDENT_PARTIAL_AUDIT.json' if args.partial else 'INDEPENDENT_RESULTS_AUDIT.json')
    target.write_text(json.dumps(result, indent=2)); print(result)


if __name__ == '__main__': main()
