"""Dense MTI (metric/topological switching) search on its original k and R axes.

The earlier sweep only covered k in {12, 19} x R in {60, 120, 190} m. This
study evaluates k = 1..19 x R in R_VALUES with the switching thresholds fixed
at their defaults (0.1 / 0.5 rad). Runs use the original per-episode engine
(the fast batch engine does not implement MTI), the same validation seeds
1000..1099 for selection and final seeds 1500..1999 for selected arms. Rows
already computed for identical parameters in the earlier sweep are reused.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from eval.artifacts import atomic_write_json
from eval.heuristic_attention_dense import parameter_key, select
from eval.heuristic_extra_sweep import grid as original_grid, sha, worker
from eval.heuristic_policies import _parameters
from eval.heuristic_study_analysis import summarize, _json_plain

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'artifacts/heuristic_study_20261103'
OLD = STUDY / 'extra_five_parameter_sweep_20261105'
OUT = STUDY / 'mti_dense_20261112'
K_VALUES = list(range(1, 20))
R_VALUES = [20., 40., 60., 80., 100., 120., 150., 190., 250.]
ENVIRONMENT = dict(n_agents=20, initial_position_bound=250., max_steps=6000)


def grid():
    original = {parameter_key(s['policy'], s['parameters']): s['arm_id'] for s in original_grid()}
    specs = []
    for k in K_VALUES:
        for radius in R_VALUES:
            key = parameter_key('mti', dict(k=k, radius_m=radius))
            specs.append(dict(arm_id=original.get(key, f'mti_k{k}_r{radius:g}'), policy='mti',
                              parameters=json.loads(key[1])))
    assert len({s['arm_id'] for s in specs}) == len(specs) == len(K_VALUES) * len(R_VALUES)
    return specs


def make_plan():
    OUT.mkdir(exist_ok=True)
    signature = dict(schema='mti-dense-original-axes-v1', grid=grid(),
        validation_seeds=list(range(1000, 1100)), final_seeds=list(range(1500, 2000)),
        environment=ENVIRONMENT, policy_seed=42, axes=dict(k=K_VALUES, radius_m=R_VALUES),
        fixed=dict(threshold_a=.1, threshold_b=.5),
        source_code_sha256={n: sha(ROOT/n) for n in ('eval/heuristic_mti_dense.py', 'eval/heuristic_extra_sweep.py',
                            'eval/heuristic_policies.py', 'legacy/baselines_extra.py', 'eval/protocol.py')},
        selection_rule='Same as attention_dense: validation only; success = max n_success then min median time; '
                       'cost floors 0/90/95/100 minimize successful median then maximize n_success; ties by parameters then arm ID.',
        caveat='Adaptive denser search after historical outcomes; final seeds 1500..1999 reused, not a fresh blinded test.')
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    path = OUT/'plan.json'
    if path.exists():
        old = json.loads(path.read_text()); assert old['plan_sha256'] == fingerprint, 'Frozen plan or source changed'
        return old
    signature.update(plan_sha256=fingerprint, created_unix=time.time())
    atomic_write_json(path, signature)
    return signature


def reuse(specs, split, seeds):
    frame = pd.read_csv(OLD/split/'episodes.csv', low_memory=False)
    frame = frame[frame.policy == 'mti']
    catalog = {parameter_key('mti', json.loads(g.parameters_json.iloc[0])): g for _, g in frame.groupby('arm_id')
               if set(g.seed) == set(seeds) and len(g) == len(seeds)}
    reused, fresh = [], []
    for spec in specs:
        rows = catalog.get(parameter_key('mti', spec['parameters']))
        if rows is None: fresh.append(spec); continue
        rows = rows.copy(); rows['computed_arm_id'] = rows.arm_id; rows['arm_id'] = spec['arm_id']
        rows['split'] = split; rows['computed_from'] = 'extra_five_parameter_sweep_20261105'
        reused.append(rows)
    return reused, fresh


def evaluate(specs, seeds, split, plan, workers):
    jobs = [dict(arm_id=s['arm_id'], policy=s['policy'], parameters=s['parameters'], seed=seed, split=split,
                 out=str(OUT), plan_sha256=plan['plan_sha256'], environment=ENVIRONMENT)
            for seed in seeds for s in specs]
    rows, start = [], time.time()
    if not jobs: return pd.DataFrame()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result(); row['computed_from'] = 'mti_dense_20261112'; rows.append(row)
            if i % 100 == 0 or i == len(jobs):
                atomic_write_json(OUT/'progress.json', dict(phase=split, done=i, total=len(jobs),
                    elapsed_seconds=time.time()-start, updated_unix=time.time()))
                print(split, i, '/', len(jobs), 'seconds', round(time.time()-start), flush=True)
    return pd.DataFrame(rows)


def check_pairing(frame, split):
    reference = pd.read_csv(STUDY/split/'episodes.csv', low_memory=False)
    ref = reference[reference.arm_id == 'fc'].set_index('seed').initial_state_sha256
    assert not frame.duplicated(['arm_id', 'seed']).any()
    for seed, group in frame.groupby('seed'):
        assert group.initial_state_sha256.nunique() == 1 and group.initial_state_sha256.iloc[0] == ref.loc[seed]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=24); args = ap.parse_args()
    plan = make_plan(); specs = plan['grid']
    print('Frozen', len(specs), 'MTI configurations; workers', args.workers, flush=True)
    seeds = plan['validation_seeds']
    reused, fresh = reuse(specs, 'validation', seeds)
    print('validation reused', len(reused), 'new arms', len(fresh), flush=True)
    val = pd.concat(reused + [evaluate(fresh, seeds, 'validation', plan, args.workers)], ignore_index=True)
    check_pairing(val, 'validation'); summary = summarize(val)
    (OUT/'validation').mkdir(exist_ok=True)
    val.to_csv(OUT/'validation/episodes.csv', index=False); summary.to_csv(OUT/'validation/summary.csv', index=False)
    families, selected, cells = select(summary, specs, False)
    path = OUT/'frozen_selection.json'
    frozen = dict(schema='mti-dense-selection-v1', plan_sha256=plan['plan_sha256'], families=families,
                  final_arm_ids=sorted(selected), selection_split='validation', selected_unix=time.time())
    if path.exists():
        prior = json.loads(path.read_text()); assert prior['families'] == families; frozen = prior
    else: atomic_write_json(path, _json_plain(frozen))
    selection_sha = sha(path)
    chosen = [s for s in specs if s['arm_id'] in frozen['final_arm_ids']]
    seeds = plan['final_seeds']
    reused, fresh = reuse(chosen, 'final', seeds)
    print('final reused', len(reused), 'new arms', len(fresh), [s['arm_id'] for s in fresh], flush=True)
    final = pd.concat(reused + [evaluate(fresh, seeds, 'final', plan, args.workers)], ignore_index=True)
    check_pairing(final, 'final'); final_summary = summarize(final)
    (OUT/'final').mkdir(exist_ok=True)
    final.to_csv(OUT/'final/episodes.csv', index=False); final_summary.to_csv(OUT/'final/summary.csv', index=False)
    fmap = final_summary.set_index('arm_id')
    for cell in cells:
        cell['final_n_success'] = int(fmap.loc[cell['arm_id'], 'n_success']) if cell['arm_id'] else None
        cell['final_n'] = 500 if cell['arm_id'] else None
    pd.DataFrame(cells).to_csv(OUT/'selection.csv', index=False)
    assert sha(path) == selection_sha
    atomic_write_json(OUT/'RESULTS_INTEGRITY.json', _json_plain(dict(all_checks_passed=True, grid_arms=len(specs),
        validation_episodes=len(val), final_episodes=len(final), plan_sha256=plan['plan_sha256'],
        selection_sha256=selection_sha, validation_summary_sha256=sha(OUT/'validation/summary.csv'),
        final_summary_sha256=sha(OUT/'final/summary.csv'), all_initial_hashes_paired=True,
        compact_series_rejudged=True, completed_unix=time.time())))
    print('COMPLETE', flush=True)


if __name__ == '__main__': main()
