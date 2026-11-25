"""Run every k-NN k (1-18) on the 500 final seeds to check the validation-selected k.

The study selected k on 100 validation seeds and ran only k=8, 11, 12, 15 (and 19)
on the final seeds. This runs the other k with the study runner and the manuscript
criterion, re-runs a sample of the stored k as a reproduction check, and summarizes
success, paired failure differences and the validation-to-final agreement.

The CPU of this machine reaches its critical temperature under a few workers, so
each worker pauses between episodes while the CPU is hot; keep --workers small.

Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_knn_full_final --workers 3
"""
import argparse
import csv
import hashlib
import json
import glob
import math
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'artifacts/heuristic_study_20261103'
OUT = STUDY / 'knn_full_final_20261119'
SEEDS = range(1500, 2000)
STORED_KS = (8, 11, 12, 15)  # already in final/episodes.csv; re-run only a sample as a reproduction check
NEW_KS = (1, 2, 3, 4, 5, 6, 9, 13, 14, 16, 17, 18, 10, 7)
REPRODUCTION_SEEDS = range(1500, 1550)
FIELDS = ('k', 'seed', 'success', 'tc_seconds', 'E1', 'E2', 'initial_state_sha256', 'min_pair_after_onset_m')


def cpu_temp():
    """Hottest coretemp reading in degrees C, or None when no sensor is readable."""
    hottest = None
    for path in glob.glob('/sys/class/hwmon/hwmon*/temp*_input'):
        try:
            if Path(path).parent.joinpath('name').read_text().strip() == 'coretemp':
                hottest = max(hottest or 0.0, int(Path(path).read_text()) / 1000)
        except (OSError, ValueError):
            pass
    return hottest


def wait_until_cool(limit=85.0, resume=75.0):
    """Each worker pauses between episodes while the CPU is hot (this machine reached 100 C under 12 workers
    and 92 C within 20 s under 4)."""
    temp = cpu_temp()
    if temp is None or temp < limit:
        return
    while True:
        time.sleep(4 + 6 * random.random())
        temp = cpu_temp()
        if temp is None or temp < resume:
            return


def run(job):
    wait_until_cool()
    from eval.common import rollout
    from eval.heuristic_policies import create_policy
    from eval.heuristics import episode_row, manuscript_config
    k, seed = job
    cfg = manuscript_config(dict(n_agents=20, initial_position_bound=250.0, max_steps=6000))
    policy_seed = int(np.random.SeedSequence([42, seed]).generate_state(1)[0])
    meta = dict(policy='nearest', policy_rng_seed=policy_seed, run_fingerprint='knn_full_final_20261119',
                run_kind='full_horizon', proximity_rule='distance <= r0')

    def factory(env):
        policy, effective = create_policy('nearest', env, {'k': k}, policy_seed)
        meta['effective_policy'] = effective
        return policy
    rec, _, _, actual = rollout(None, cfg, seed, pos_stride=10, extra_meta=meta, policy_factory=factory, proximity_inclusive=True)
    actual['initial_state_sha256'] = hashlib.sha256(rec['agent_states'][0].tobytes()).hexdigest()
    row = episode_row(f'nearest_{k}', rec, actual)
    out = {key: row.get(key) for key in FIELDS}
    out['k'], out['seed'] = k, seed
    return out


def wilson(n, total, z=1.96):
    p = n / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize():
    from scipy import stats
    by = {}
    for r in csv.DictReader((OUT / 'episodes.csv').open()):
        by.setdefault(int(r['k']), {})[int(r['seed'])] = r
    stored = {}
    fc = {}
    for r in csv.DictReader((STUDY / 'final/episodes.csv').open()):
        if r.get('split', 'final') != 'final':
            continue
        if r['arm_id'] == 'fc':
            fc[int(r['seed'])] = r
        elif r['arm_id'].startswith('nearest_'):
            stored.setdefault(int(r['arm_id'].split('_')[1]), {})[int(r['seed'])] = r
    # reproduction: the re-run sample of the stored k must match the stored rows exactly
    reproduction = {}
    for k in STORED_KS:
        sample = by.pop(k, {})
        same = [int(float(stored[k][s]['success'])) == int(float(row['success']))
                and stored[k][s]['initial_state_sha256'] == row['initial_state_sha256']
                and (not int(float(row['success'])) or abs(float(stored[k][s]['tc_seconds']) - float(row['tc_seconds'])) < 1e-9)
                for s, row in sample.items()]
        reproduction[k] = dict(checked=len(same), identical=int(sum(same)))
        assert all(same), f'stored final rows not reproduced for k={k}'
        by[k] = stored[k]
    by[19] = stored[19]
    validation = {json.loads(r['parameters_json'])['k']: int(r['n_success'])
                  for r in csv.DictReader((STUDY / 'validation/summary.csv').open()) if r['policy'] == 'nearest'}
    summary = []
    for k in sorted(by):
        runs = by[k]
        assert sorted(runs) == list(SEEDS), k
        assert all(runs[s]['initial_state_sha256'] == fc[s]['initial_state_sha256'] for s in SEEDS)
        ok = [s for s in SEEDS if int(float(runs[s]['success']))]
        lo, hi = wilson(len(ok), 500)
        med = lambda key: float(np.median([float(runs[s][key]) for s in ok])) if ok else None
        both = [s for s in ok if int(float(fc[s]['success']))]
        diff = [float(runs[s]['tc_seconds']) - float(fc[s]['tc_seconds']) for s in both]
        summary.append(dict(k=k, source='stored final' if k in STORED_KS or k == 19 else 'new run', validation_success=validation[k],
                            final_success=len(ok), final_rate=len(ok) / 500, wilson_low=lo, wilson_high=hi,
                            tc_median=med('tc_seconds'), E1_median=med('E1'), E2_median=med('E2'),
                            paired_tc_vs_fc=float(np.median(diff)) if diff else None))
    fail = {r['k']: {s for s in SEEDS if not int(float(by[r['k']][s]['success']))} for r in summary}
    nonfc = [r for r in summary if r['k'] < 19]
    best = max(nonfc, key=lambda r: (r['final_success'], -(r['tc_median'] or 1e9)))
    fastest = min((r for r in nonfc if r['tc_median'] is not None), key=lambda r: r['tc_median'])
    for r in summary:  # exact McNemar against the validation-selected k=15 and the final-best k on the same seeds
        for name, ref in (('k15', 15), ('best', best['k'])):
            a, b = len(fail[r['k']] - fail[ref]), len(fail[ref] - fail[r['k']])
            r[f'only_this_fails_vs_{name}'], r[f'only_{name}_fails'] = a, b
            r[f'mcnemar_p_vs_{name}'] = float(stats.binomtest(a, a + b, .5).pvalue) if a + b else 1.0
    mid = [r for r in summary if 8 <= r['k'] <= 18]
    rho_mid = stats.spearmanr([r['validation_success'] for r in mid], [r['final_success'] for r in mid])
    k15 = next(r for r in summary if r['k'] == 15)
    result = dict(summary=summary, final_best_k=best['k'], final_fastest_k=fastest['k'], validation_selected_k=15,
                  rank_of_k15_by_final_success=1 + sum(r['final_success'] > k15['final_success'] for r in nonfc),
                  spearman_validation_final_k8_18=float(rho_mid.statistic), spearman_p_k8_18=float(rho_mid.pvalue),
                  any_fail_k8_18=len(set().union(*(fail[k] for k in range(8, 19)))),
                  all_fail_k8_18=len(set.intersection(*(fail[k] for k in range(8, 19)))), reproduction=reproduction)
    (OUT / 'summary.json').write_text(json.dumps(result, indent=1))
    with (OUT / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        partial = OUT / 'episodes.partial.csv'
        done = []
        if partial.exists():  # resume an interrupted run; keep only complete rows
            with partial.open(newline='') as f:
                done = [r for r in csv.DictReader(f) if r.get('initial_state_sha256') and len(r['initial_state_sha256']) == 64]
        finished = {(int(r['k']), int(r['seed'])) for r in done}
        jobs = [(k, s) for k in NEW_KS for s in SEEDS if (k, s) not in finished]
        jobs += [(k, s) for k in STORED_KS for s in REPRODUCTION_SEEDS if (k, s) not in finished]
        print('resuming with', len(finished), 'finished episodes;', len(jobs), 'to run', flush=True)
        with Pool(args.workers) as pool, partial.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(done)
            f.flush()
            for i, row in enumerate(pool.imap(run, jobs, chunksize=2)):
                w.writerow(row)
                if i % 20 == 0:
                    f.flush()
                if i % 200 == 0:
                    print('episodes', i, '/', len(jobs), 'cpu', cpu_temp(), flush=True)
        partial.replace(OUT / 'episodes.csv')
    result = summarize()
    for r in result['summary']:
        print(r)
    print({k: v for k, v in result.items() if k != 'summary'})


if __name__ == '__main__':
    main()
