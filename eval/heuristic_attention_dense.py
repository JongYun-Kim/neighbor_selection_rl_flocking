"""Frozen dense search on the original parameter axes, with exact cache reuse.

MST: k/C only; gaze: theta only; visual attention: alpha only. Active Search
uses its fixed history rule (window 10), and MTI retains its original six arms.
Every new run executes all 6000 steps. Criterion arrays are stored losslessly;
cost/reward prefixes retain every value contributing to a reported success cost.
"""
import argparse
import gzip
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from eval.artifacts import atomic_write_json
from eval.heuristic_extra_sweep import grid as original_grid, sha
from eval.heuristic_policies import _parameters
from eval.heuristic_study_analysis import summarize, METRICS, _parameter_order, _json_plain
from eval.heuristic_sweep_engine import run_batch, initial_state
from eval.protocol import judge_episode, C2_EVAL_ID

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'artifacts/heuristic_study_20261103'
OLD = STUDY / 'extra_five_parameter_sweep_20261105'
WIDE = STUDY / 'attention_expansion_20261111'
OUT = STUDY / 'attention_dense_20261112'
C_VALUES = [0, .1, .25, .5, .75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30,
            40, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 315, 325, 350]
SOURCE_FILES = {
    'validation': [OLD/'validation/episodes.csv', WIDE/'validation/episodes.csv', STUDY/'validation/episodes.csv'],
    'final': [OLD/'final/episodes.csv', WIDE/'final/episodes.csv', STUDY/'final/episodes.csv',
              STUDY/'non_fc_optima_20261105/episodes.csv'],
}


def parameter_key(policy, parameters):
    return policy, json.dumps(_parameters(policy, parameters), sort_keys=True, separators=(',', ':'))


def grid():
    original = {parameter_key(s['policy'], s['parameters']): s['arm_id'] for s in original_grid()}
    specs = []
    def add(policy, parameters):
        key = parameter_key(policy, parameters)
        arm = original.get(key, 'dense_' + policy + '_' + hashlib.sha256(key[1].encode()).hexdigest()[:10])
        specs.append(dict(arm_id=arm, policy=policy, parameters=json.loads(key[1])))
    for spec in original_grid():
        if spec['policy'] == 'mti': add(spec['policy'], spec['parameters'])
    add('active_search', dict(time_window=10))
    for k in range(1, 20):
        for threshold in C_VALUES:
            add('motion_salience', dict(k_neighbors=k, motion_salience_threshold=threshold))
    for degree in range(-90, 91, 5):
        add('gazing_preference', dict(theta_g=degree*math.pi/180))
    for alpha in [i/10 for i in range(1, 21)] + [i/4 for i in range(9, 17)] + [i/2 for i in range(9, 17)]:
        add('visual_attention', dict(selection_preference=alpha))
    assert len(specs) == 650 and len({s['arm_id'] for s in specs}) == 650
    return specs


def equivalent_nearest(spec):
    p = spec['parameters']
    if spec['policy'] == 'motion_salience' and p['motion_salience_threshold'] >= math.pi*100:
        assert p['time_interval'] == 1 and p['scaling_factor'] == 100 and p['velocity_diff_threshold'] == .2
        return int(p['k_neighbors'])
    return None


def fc_equivalent(spec):
    return equivalent_nearest(spec) == 19


def make_plan():
    OUT.mkdir(exist_ok=True)
    for base in (STUDY, OLD, WIDE, STUDY/'non_fc_optima_20261105'):
        assert json.loads((base/'RESULTS_INTEGRITY.json').read_text())['all_checks_passed']
    sources = {str(p.relative_to(ROOT)): sha(p) for paths in SOURCE_FILES.values() for p in paths}
    code = {name: sha(ROOT/name) for name in ('eval/heuristic_attention_dense.py', 'eval/heuristic_attention_batch.py',
            'eval/heuristic_sweep_engine.py', 'eval/heuristic_policies.py', 'legacy/baselines_extra.py', 'eval/protocol.py')}
    signature = dict(schema='attention-dense-original-axes-v1', grid=grid(),
        validation_seeds=list(range(1000, 1100)), final_seeds=list(range(1500, 2000)),
        environment=dict(n_agents=20, initial_position_bound=250., max_steps=6000), policy_seed=42,
        criterion=dict(id=C2_EVAL_ID, dt=.1, alignment_samples=50, stability_samples=100),
        axes=dict(motion_salience=dict(k_neighbors=list(range(1, 20)), motion_salience_threshold=C_VALUES),
                  gazing_preference=dict(theta_degrees=list(range(-90, 91, 5))),
                  visual_attention=dict(selection_preference=[i/10 for i in range(1, 21)]+[i/4 for i in range(9, 17)]+[i/2 for i in range(9, 17)])),
        fixed=dict(active_search=_parameters('active_search', {'time_window': 10}),
                   motion_salience=dict(time_interval=1., velocity_diff_threshold=.2, scaling_factor=100.),
                   gazing_preference=dict(lambda_coef=3., beta=.5), visual_attention=dict(robot_radius_m=1.)),
        source_csv_sha256=sources, source_code_sha256=code,
        alias_rule='C >= 100*pi with tau=1, scale=100 starts normal and can never focus, so exactly nearest(k); k=19 equals FC. C=315/325/350 are reused with this proof.',
        selection_rule='Validation only. Success: maximum n_success, then minimum successful median time; cost floors 0/90/95/100 require at least one validation success and minimize successful median, then maximize n_success. Ties: numeric parameters, then arm ID. All-fail success representative is preset default. All and non-FC families frozen before new final runs.',
        storage_rule='Full 6001-state phi/s_ent/n_comp stored losslessly. Only successful onset prefixes of reward/mean_abs_u/mean_square_u are stored; these contain every sample used by reported J/E1/E2. Failed convergence costs remain NaN. Full horizon executed for every episode.',
        caveat='Adaptive denser search after historical outcomes; final seeds 1500..1999 are reused and are not a fresh blinded test. No extra parameter dimensions or controller changes.')
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    path = OUT/'plan.json'
    if path.exists():
        old = json.loads(path.read_text()); assert old['plan_sha256'] == fingerprint, 'Frozen plan or source changed'
        return old
    signature.update(plan_sha256=fingerprint, created_unix=time.time())
    atomic_write_json(path, signature)
    (OUT/'frozen_runner.py').write_bytes(Path(__file__).read_bytes())
    return signature


def source_catalog(split, plan):
    catalog = {}
    wanted = set(plan[split+'_seeds'])
    for path in SOURCE_FILES[split]:
        assert sha(path) == plan['source_csv_sha256'][str(path.relative_to(ROOT))]
        frame = pd.read_csv(path, low_memory=False)
        for arm, group in frame.groupby('arm_id', sort=False):
            if set(group.seed) != wanted or len(group) != len(wanted): continue
            policy = group.policy.iloc[0]
            key = parameter_key(policy, json.loads(group.parameters_json.iloc[0]))
            if key in catalog: continue
            catalog[key] = (group.copy(), dict(kind='reuse', source_csv=str(path.relative_to(STUDY)), source_arm=arm))
    return catalog


def reuse_or_jobs(specs, split, plan):
    catalog = source_catalog(split, plan); reused = []; fresh = []; index = {}
    for spec in specs:
        key = parameter_key(spec['policy'], spec['parameters'])
        nearest = equivalent_nearest(spec)
        source = catalog.get(key)
        alias = False
        if source is None and nearest is not None:
            source = catalog.get(parameter_key('fc', {})) if nearest == 19 else catalog.get(parameter_key('nearest', {'k': nearest}))
            alias = source is not None
        if source is None:
            fresh.append(spec); index[spec['arm_id']] = dict(kind='dense_chunks')
            continue
        rows, origin = source
        rows = rows.copy()
        rows['computed_arm_id'] = rows.arm_id
        rows['computed_policy'] = rows.policy
        rows['arm_id'] = spec['arm_id']; rows['policy'] = spec['policy']
        rows['parameters_json'] = key[1]; rows['split'] = split
        rows['n_agents'] = 20; rows['steps_done'] = 6000; rows['run_kind'] = 'full_horizon'
        rows['computed_from'] = origin['source_csv']
        rows['reuse_kind'] = 'proved_nearest_equivalence' if alias else 'identical_parameters'
        rows['fc_equivalent'] = fc_equivalent(spec)
        reused.append(rows); index[spec['arm_id']] = dict(origin, alias_nearest_k=nearest if alias else None)
    return reused, fresh, index


def pack_arrays(arrays):
    chunks, fields, offset = [], [], 0
    for name, value in arrays.items():
        array = np.ascontiguousarray(value)
        packed = array.view('u1').reshape(-1, array.dtype.itemsize).T.copy().tobytes()
        fields.append(dict(name=name, dtype=array.dtype.str, shape=list(array.shape), offset=offset,
                           nbytes=len(packed), decoded_sha256=hashlib.sha256(array.tobytes()).hexdigest()))
        chunks.append(packed); offset += len(packed)
    return gzip.compress(b''.join(chunks), compresslevel=6, mtime=0), fields


def unpack_arrays(packed, fields):
    content = gzip.decompress(packed); result = {}
    for field in fields:
        dt = np.dtype(field['dtype']); start = field['offset']; size = field['nbytes']
        raw = np.frombuffer(content[start:start+size], dtype='u1').reshape(dt.itemsize, -1).T.copy()
        value = raw.view(dt).reshape(field['shape'])
        assert hashlib.sha256(value.tobytes()).hexdigest() == field['decoded_sha256']
        result[field['name']] = value
    return result


def worker(job):
    spec, seeds, split, fingerprint = job
    directory = OUT/split/'chunks'; directory.mkdir(parents=True, exist_ok=True)
    path = directory/f"{spec['arm_id']}_{seeds[0]}.bin.gz"; record = path.with_suffix('.json')
    if record.exists():
        cached = json.loads(record.read_text())
        assert cached['plan_sha256'] == fingerprint and sha(path) == cached['sha256']
        return cached['rows']
    nearest = equivalent_nearest(spec)
    compute = dict(spec)
    if nearest is not None:
        compute = dict(arm_id=spec['arm_id'], policy='nearest', parameters={'k': nearest})
    rows = run_batch([compute], seeds, return_series=True, batch_size=len(seeds))
    arrays = {key: [] for key in ('phi', 's_ent', 'n_comp_r0')}
    costs = {key: [] for key in ('mean_abs_u', 'mean_square_u', 'reward')}
    offsets = [0]; clean = []
    for row in rows:
        rec = row.pop('_series'); row.pop('parameters')
        judged = judge_episode(C2_EVAL_ID, rec['phi'], rec['s_ent'], rec['n_comp_r0'], rec['reward'])
        assert judged['t_fire'] == row['t_onset_step'] and judged['t_detect'] == row['t_detect_step']
        stop = int(row['t_onset_step']) if row['success'] else 0
        if row['success']:
            assert np.isclose(1.5*rec['mean_abs_u'][:stop].sum(), row['E1'], rtol=0, atol=1e-12)
            assert np.isclose(.1*rec['mean_square_u'][:stop].sum(), row['E2'], rtol=0, atol=1e-12)
            assert judged['J'] == row['J_with_time_penalty']
        for key in arrays: arrays[key].append(rec[key])
        costs['mean_abs_u'].append(rec['mean_abs_u'][:stop]); costs['mean_square_u'].append(rec['mean_square_u'][:stop])
        costs['reward'].append(rec['reward'][1:stop+1]); offsets.append(offsets[-1]+stop)
        row.update(arm_id=spec['arm_id'], policy=spec['policy'],
                   parameters_json=parameter_key(spec['policy'], spec['parameters'])[1], split=split,
                   run_kind='full_horizon', computed_policy=compute['policy'], computed_arm_id=compute['arm_id'],
                   computed_from='attention_dense_20261112', reuse_kind='proved_nearest_equivalence' if nearest is not None else 'new_simulation',
                   fc_equivalent=fc_equivalent(spec))
        clean.append(_json_plain(row))
    arrays = {key: np.stack(value).astype('u1' if key == 'n_comp_r0' else '<f4') for key, value in arrays.items()}
    arrays.update({key: np.concatenate(value) for key, value in costs.items()})
    arrays['cost_offsets'] = np.array(offsets, dtype='<u4'); arrays['seeds'] = np.array(seeds, dtype='<u4')
    compressed, fields = pack_arrays(arrays)
    # Verify the actual stored format, including all costs contributing to published metrics.
    decoded = unpack_arrays(compressed, fields)
    for b, row in enumerate(clean):
        lo, hi = decoded['cost_offsets'][b:b+2]
        reward = np.r_[np.nan, decoded['reward'][lo:hi]]
        judged = judge_episode(C2_EVAL_ID, decoded['phi'][b], decoded['s_ent'][b], decoded['n_comp_r0'][b], reward)
        assert judged['success'] == row['success'] and judged['t_fire'] == row['t_onset_step'] and judged['t_detect'] == row['t_detect_step']
        if row['success']:
            assert np.isclose(1.5*decoded['mean_abs_u'][lo:hi].sum(), row['E1'], rtol=0, atol=1e-12)
            assert np.isclose(.1*decoded['mean_square_u'][lo:hi].sum(), row['E2'], rtol=0, atol=1e-12)
    temporary = path.with_suffix('.tmp'); temporary.write_bytes(compressed); temporary.replace(path)
    atomic_write_json(record, dict(plan_sha256=fingerprint, sha256=sha(path), fields=fields, rows=clean, compressed_bytes=len(compressed)))
    return clean


def evaluate(specs, split, plan, workers):
    seeds = plan[split+'_seeds']
    jobs = [(s, seeds[i:i+25], split, plan['plan_sha256']) for s in specs for i in range(0, len(seeds), 25)]
    rows = []; start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if i % 5 == 0 or i == len(jobs):
                atomic_write_json(OUT/'progress.json', dict(phase=split, completed_chunks=i, total_chunks=len(jobs),
                    new_episodes=len(rows), elapsed_seconds=time.time()-start, updated_unix=time.time()))
            if i % 20 == 0 or i == len(jobs): print(split, i, '/', len(jobs), 'seconds', round(time.time()-start), flush=True)
    return pd.DataFrame(rows)


def validate(frame, split, plan):
    seeds = set(plan[split+'_seeds'])
    assert not frame.duplicated(['arm_id', 'seed']).any()
    for _, group in frame.groupby('arm_id'):
        assert set(group.seed) == seeds and len(group) == len(seeds)
    for seed, group in frame.groupby('seed'):
        assert group.initial_state_sha256.nunique() == 1
        assert group.initial_state_sha256.iloc[0] == hashlib.sha256(initial_state(int(seed)).tobytes()).hexdigest()


def select(summary, specs, exclude_fc):
    by_id = {s['arm_id']: s for s in specs}; families = {}; selected = set(); cells = []
    defaults = {s['policy']: s['arm_id'] for s in specs if s['parameters'] == _parameters(s['policy'], {})}
    for policy, group in summary[summary.policy != 'fc'].groupby('policy'):
        if exclude_fc: group = group[~group.arm_id.map(lambda arm: fc_equivalent(by_id[arm]))]
        records = group.to_dict('records'); maximum = int(group.n_success.max())
        success = min([r for r in records if r['n_success'] == maximum],
            key=lambda r: (r['tc_seconds_median'], _parameter_order(r['parameters_json']), r['arm_id']))['arm_id'] if maximum else defaults[policy]
        family = dict(max_success=maximum, success=success, default=defaults[policy], floors={})
        selected.update((success, defaults[policy]))
        chosen = {('success', 0): success}
        for floor in (0, 90, 95, 100):
            eligible = [r for r in records if r['n_success'] >= floor and r['n_success'] > 0]
            family['floors'][str(floor)] = {}
            for metric in METRICS:
                arm = min(eligible, key=lambda r: (r[metric+'_median'], -int(r['n_success']),
                    _parameter_order(r['parameters_json']), r['arm_id']))['arm_id'] if eligible else None
                family['floors'][str(floor)][metric] = arm; chosen[(metric, floor)] = arm
                if arm: selected.add(arm)
        by_row = {r['arm_id']: r for r in records}
        for (metric, floor), arm in chosen.items():
            row = by_row[arm] if arm else None
            cells.append(dict(policy=policy, objective=metric, success_floor_percent=floor, arm_id=arm or '',
                validation_n_success=int(row['n_success']) if row else None, validation_n=100,
                parameters_json=row['parameters_json'] if row else '', excluded_fc=exclude_fc))
        families[policy] = family
    return families, selected, cells


@lru_cache(maxsize=6)
def _chunk_arrays(path_text):
    path = Path(path_text); info = json.loads(path.with_suffix('.json').read_text())
    assert sha(path) == info['sha256']
    return unpack_arrays(path.read_bytes(), info['fields'])


@lru_cache(maxsize=4)
def _npz(path_text):
    with np.load(path_text, allow_pickle=False) as z: return {k: z[k] for k in z.files if k != 'meta'}


def load_series(arm, seed, split='final'):
    """Return full criterion traces and exact cost prefixes for a frozen arm/seed."""
    index = json.loads((OUT/'series_index.json').read_text())[split][arm]
    if index['kind'] == 'dense_chunks':
        first = (1000 if split == 'validation' else 1500) + (int(seed)-(1000 if split == 'validation' else 1500))//25*25
        z = _chunk_arrays(str(OUT/split/'chunks'/f'{arm}_{first}.bin.gz'))
        b = list(z['seeds']).index(seed); lo, hi = z['cost_offsets'][b:b+2]
        return dict(phi=z['phi'][b], s_ent=z['s_ent'][b], n_comp_r0=z['n_comp_r0'][b],
                    mean_abs_u=z['mean_abs_u'][lo:hi], mean_square_u=z['mean_square_u'][lo:hi], reward=np.r_[np.nan, z['reward'][lo:hi]])
    source_arm = index['source_arm']; csv = index['source_csv']
    if csv in ('validation/episodes.csv', 'final/episodes.csv'):
        path = STUDY/split/'series'/f'{source_arm}.npz'
        if not path.exists() and source_arm == 'nearest_19': path = STUDY/split/'series/fc.npz'
        z = _npz(str(path)); b = list(z['seeds']).index(seed)
        return {k: z[k][b] for k in ('phi', 's_ent', 'n_comp_r0', 'reward', 'mean_abs_u', 'mean_square_u')}
    if csv.startswith('attention_expansion_20261111/'):
        first = (1000 if split == 'validation' else 1500)+(int(seed)-(1000 if split == 'validation' else 1500))//25*25
        path = WIDE/split/'chunks'/f'{source_arm}_{first}.npz'
        if path.exists():
            z = _npz(str(path)); return {k: z[f'{seed}_{k}'] for k in ('phi', 's_ent', 'n_comp_r0', 'reward', 'mean_abs_u', 'mean_square_u')}
    path = OLD/split/'arms'/source_arm/f'seed_{seed:06d}.npz'
    if path.exists(): return _npz(str(path))
    spec = next(s for s in json.loads((OUT/'plan.json').read_text())['grid'] if s['arm_id'] == arm)
    if csv.startswith('non_fc_optima_20261105/'):
        path = STUDY/'non_fc_optima_20261105/series'/f'{source_arm}.npz'
        if path.exists():
            z = _npz(str(path)); b = list(z['seeds']).index(seed)
            return {k: z[k][b] for k in ('phi', 's_ent', 'n_comp_r0', 'reward', 'mean_abs_u', 'mean_square_u')}
    path = STUDY/'extra_five_nominal_20261105/raw'/spec['policy']/f'seed_{seed:06d}.npz'
    if path.exists():
        z = _npz(str(path)); controls = z['control_inputs'].astype(np.float64)
        return dict(phi=z['phi'], s_ent=z['s_ent'], n_comp_r0=z['n_comp_r0'], reward=z['reward'],
                    mean_abs_u=np.abs(controls).mean(axis=1), mean_square_u=np.square(controls).mean(axis=1))
    raise FileNotFoundError((arm, seed, split, index))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=24); ap.add_argument('--plan-only', action='store_true'); args = ap.parse_args()
    plan = make_plan(); specs = plan['grid']; reference = dict(arm_id='fc', policy='fc', parameters={})
    print('Frozen', len(specs), 'configurations; workers', args.workers, flush=True)
    if args.plan_only: return
    for split in ('validation', 'final'): (OUT/split).mkdir(exist_ok=True)
    reused, fresh, val_index = reuse_or_jobs(specs+[reference], 'validation', plan)
    print('validation reused arms', len(reused), 'new arms', len(fresh), 'new episodes', len(fresh)*100, flush=True)
    val = pd.concat(reused+[evaluate(fresh, 'validation', plan, args.workers)], ignore_index=True)
    validate(val, 'validation', plan); summary = summarize(val)
    val.to_csv(OUT/'validation/episodes.csv', index=False); summary.to_csv(OUT/'validation/summary.csv', index=False)
    families, all_selected, all_cells = select(summary, specs, False)
    nonfc, nonfc_selected, nonfc_cells = select(summary, specs, True)
    selected = sorted(all_selected | nonfc_selected)
    frozen = dict(schema='attention-dense-selection-v1', plan_sha256=plan['plan_sha256'],
                  families=families, nonfc_families=nonfc, final_arm_ids=selected,
                  selection_split='validation', selected_before_final=True, selected_unix=time.time())
    path = OUT/'frozen_selection.json'
    if path.exists():
        prior = json.loads(path.read_text()); assert prior['families'] == families and prior['nonfc_families'] == nonfc and prior['final_arm_ids'] == selected
        frozen = prior
    else: atomic_write_json(path, frozen)
    selection_sha = sha(path)
    chosen = [s for s in specs if s['arm_id'] in selected] + [reference]
    reused, fresh, final_index = reuse_or_jobs(chosen, 'final', plan)
    atomic_write_json(OUT/'series_index.json', dict(validation=val_index, final=final_index))
    launch = OUT/'final_launch.json'
    if not launch.exists(): atomic_write_json(launch, dict(started_unix=time.time(), selection_sha256=selection_sha, fresh_arms=[s['arm_id'] for s in fresh]))
    print('final reused arms', len(reused), 'new arms', len(fresh), 'new episodes', len(fresh)*500, flush=True)
    final = pd.concat(reused+[evaluate(fresh, 'final', plan, args.workers)], ignore_index=True)
    validate(final, 'final', plan); final_summary = summarize(final)
    final.to_csv(OUT/'final/episodes.csv', index=False); final_summary.to_csv(OUT/'final/summary.csv', index=False)
    final_map = final_summary.set_index('arm_id')
    for name, cells in [('full_selection.csv', all_cells), ('nonfc_selection.csv', nonfc_cells)]:
        for cell in cells:
            cell['final_n_success'] = int(final_map.loc[cell['arm_id'], 'n_success']) if cell['arm_id'] else None
            cell['final_n'] = 500 if cell['arm_id'] else None
        pd.DataFrame(cells).to_csv(OUT/name, index=False)
    assert sha(path) == selection_sha
    proof = dict(all_checks_passed=True, grid_arms=len(specs), validation_episodes=len(val), final_episodes=len(final),
                 new_validation_episodes=sum((val.computed_from == 'attention_dense_20261112').astype(int)),
                 new_final_episodes=sum((final.computed_from == 'attention_dense_20261112').astype(int)),
                 plan_sha256=plan['plan_sha256'], selection_sha256=selection_sha,
                 validation_summary_sha256=sha(OUT/'validation/summary.csv'), summary_sha256=sha(OUT/'final/summary.csv'),
                 validation_episodes_sha256=sha(OUT/'validation/episodes.csv'), final_episodes_sha256=sha(OUT/'final/episodes.csv'),
                 nonfc_selection_sha256=sha(OUT/'nonfc_selection.csv'), series_index_sha256=sha(OUT/'series_index.json'),
                 original_axes_only=True, active_search_fixed_window=10, all_initial_hashes_paired=True,
                 stored_new_series_rejudged=True, exact_success_cost_prefixes_verified=True,
                 completed_unix=time.time())
    atomic_write_json(OUT/'RESULTS_INTEGRITY.json', _json_plain(proof)); print('COMPLETE', proof, flush=True)


if __name__ == '__main__': main()
