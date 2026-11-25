"""Re-select every heuristic's parameters on 300 validation seeds instead of 100.

The study chose parameters on seeds 1000-1099. Re-running k-NN for every k on the final seeds showed
that 100 seeds cannot rank settings whose success rates differ by a few percent (validation and final
ranks of k=8-18: Spearman 0.10). This module adds 200 new validation seeds (2000-2199, disjoint from
the final seeds 1500-1999), re-runs the candidates, and applies the study's own selection rules to the
300 seeds (1000-1099 + 2000-2199).

Candidates (fixed before any new seed was run):
  every setting of random, distance, nearest, farthest, highest_degree, mfnn, voronoi and fc;
  motion_salience settings with at least 80/100 on the old validation; mti settings with at least 90/100
  (mti runs on the slower reference runner). gazing_preference and visual_attention never converged on
  the old validation (0/100 for every setting) and active_search is a fixed rule, so they are not re-run.

Stages
  plan     -> plan.json (candidates, sources, seeds)
  run      new-seed episodes, resumable -> episodes.partial.csv / episodes.csv
  summary  300-seed summary per candidate -> summary.csv
  select   selection per method x objective x success floor x group -> selection.csv (time/E1/E2 picks must beat the
           success pick in a paired test on the validation seeds, otherwise the success pick stays)
  final    final-seed (1500-1999) runs of selected settings that have none yet -> final_episodes.csv
  audit    degenerate/unstable picks and changes from the 100-seed rules -> audit.json
  figures  fig_distance_tradeoff.png (radius sweep), fig_knn_k_curve.png (success against k)
  report   final_summary.csv (final 500 of every selected setting), validation_summary.csv (300-seed quartiles),
           validation_failures.json (failed validation seeds per candidate)
  sweeps   fig_sweep_<policy>.png: single-parameter sweeps on the 300 validation seeds
  manifest MANIFEST.json: code and file hashes the short report checks

Run: env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage run --workers 8
"""
import argparse
import csv
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'artifacts/heuristic_study_20261103'
OUT = S / 'revalidation_20261120'
OLD_SEEDS = tuple(range(1000, 1100))
NEW_SEEDS = tuple(range(2000, 2200))
FINAL_SEEDS = tuple(range(1500, 2000))
SOURCES = ('validation', 'extra_five_parameter_sweep_20261105/validation', 'attention_dense_20261112/validation',
           'attention_expansion_20261111/validation', 'mti_dense_20261112/validation')
FINAL_SOURCES = ('final/episodes.csv', 'non_fc_optima_20261105/episodes.csv', 'mti_dense_20261112/final/episodes.csv',
                 'attention_dense_20261112/final/episodes.csv', 'attention_expansion_20261111/final/episodes.csv',
                 'extra_five_parameter_sweep_20261105/final/episodes.csv')
ALL_SETTINGS = ('random', 'distance', 'nearest', 'farthest', 'highest_degree', 'mfnn', 'voronoi', 'fc')
PRUNED = {'motion_salience': 80, 'mti': 90}
ORDER = ALL_SETTINGS + ('motion_salience', 'mti')      # run order: the core rules first
FIELDS = ('arm_id', 'policy', 'parameters_json', 'seed', 'success', 't_onset_step', 'tc_seconds', 'E1', 'E2',
          'min_pair_after_onset_m', 'mean_selected_neighbors', 'initial_state_sha256', 'engine_id')
MIN_METRIC_SUCCESS = 0.5          # time/E1/E2 optima: at least half of the 300 validation runs must converge
CHUNK = 10                        # small batches (2-3 s): workers check the CPU temperature between batches
COOL_LIMIT, COOL_RESUME = 86.0, 78.0   # pause above / resume below (this machine powered off near 100 C once)


def _key(policy, params):
    return policy, json.dumps(params, sort_keys=True)


def stage_plan():
    OUT.mkdir(parents=True, exist_ok=True)
    arms = {}
    for src in SOURCES:
        for r in csv.DictReader((S / src / 'summary.csv').open()):
            params = json.loads(r['parameters_json'])
            k = _key(r['policy'], params)
            if k not in arms:
                arms[k] = dict(arm_id=r['arm_id'], policy=r['policy'], parameters=params, source=src,
                               old_n_success=int(float(r['n_success'])), old_n=int(float(r['n_runs'])))
    chosen = [a for a in arms.values() if a['policy'] in ALL_SETTINGS
              or (a['policy'] in PRUNED and a['old_n_success'] >= PRUNED[a['policy']])]
    chosen.sort(key=lambda a: (ORDER.index(a['policy']), a['arm_id']))
    plan = dict(old_seeds=list(OLD_SEEDS), new_seeds=list(NEW_SEEDS), final_seeds=list(FINAL_SEEDS), all_settings=list(ALL_SETTINGS),
                pruned_min_old_success=PRUNED, not_rerun=dict(gazing_preference='0/100 for every setting', visual_attention='0/100 for every setting',
                                                             active_search='fixed rule'),
                candidates=chosen)
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=1))
    print('candidates', len(chosen), {p: sum(a['policy'] == p for a in chosen) for p in ORDER})


def _cool():
    """Pause while the hottest core is above COOL_LIMIT; poll every ~1 s (the CPU cools below COOL_RESUME within seconds)."""
    import random
    import time
    from eval.heuristic_knn_full_final import cpu_temp

    def hottest():
        # the package sensor runs a few degrees above the hottest core (95 C package at 92 C core), so use both
        temps = [cpu_temp()]
        for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
            try:
                if (zone / 'type').read_text().strip() == 'x86_pkg_temp':
                    temps.append(int((zone / 'temp').read_text()) / 1000)
            except (OSError, ValueError):
                pass
        temps = [x for x in temps if x is not None]
        return max(temps) if temps else None
    temp = hottest()
    if temp is None or temp < COOL_LIMIT:
        return
    while True:
        time.sleep(.5 + random.random())
        temp = hottest()
        if temp is None or temp < COOL_RESUME:
            return


def _row(arm, r):
    out = {k: r.get(k) for k in FIELDS}
    out.update(arm_id=arm['arm_id'], policy=arm['policy'], parameters_json=json.dumps(arm['parameters'], sort_keys=True))
    return out


def batch_job(job):
    """One candidate on up to CHUNK seeds with the study's batch engine (bit-identical to the old validation rows)."""
    arm, seeds = job
    _cool()
    from eval.heuristic_sweep_engine import run_batch
    rows = run_batch([dict(arm_id=arm['arm_id'], policy=arm['policy'], parameters=arm['parameters'])], list(seeds), batch_size=len(seeds))
    return [_row(arm, r) for r in rows]


def reference_job(job):
    """MTI is not in the batch engine: the study's reference runner, one episode at a time."""
    arm, seeds = job
    from eval.common import rollout
    from eval.heuristic_policies import create_policy
    from eval.heuristics import episode_row, manuscript_config
    import hashlib
    out = []
    for seed in seeds:
        _cool()
        cfg = manuscript_config(dict(n_agents=20, initial_position_bound=250.0, max_steps=6000))
        ps = int(np.random.SeedSequence([42, seed]).generate_state(1)[0])
        meta = dict(policy=arm['policy'], policy_rng_seed=ps, run_fingerprint='revalidation_20261120', run_kind='full_horizon',
                    proximity_rule='distance <= r0')

        def factory(env):
            p, effective = create_policy(arm['policy'], env, arm['parameters'], ps)
            meta['effective_policy'] = effective
            steps = [0]

            def cooled(obs):
                # one MTI episode takes ~5 s; checking only between episodes let 6 workers reach 100 C, so also pause
                # inside the episode every 250 steps (pausing does not change the trajectory)
                steps[0] += 1
                if steps[0] % 250 == 0:
                    _cool()
                return p(obs)
            return cooled
        rec, _, _, actual = rollout(None, cfg, seed, pos_stride=10, extra_meta=meta, policy_factory=factory, proximity_inclusive=True)
        actual['initial_state_sha256'] = hashlib.sha256(rec['agent_states'][0].tobytes()).hexdigest()
        row = episode_row(arm['policy'], rec, actual)
        row['engine_id'] = 'reference_rollout'
        out.append(_row(arm, row))
    return out


def _run(jobs_for, path, workers):
    partial = path.with_suffix('.partial.csv')
    done = []
    if partial.exists():
        with partial.open(newline='') as f:
            done = [r for r in csv.DictReader(f) if r.get('initial_state_sha256') and len(r['initial_state_sha256']) == 64]
    finished = {(r['arm_id'], int(r['seed'])) for r in done}
    jobs = jobs_for(finished)
    print('resuming with', len(finished), 'episodes;', sum(len(s) for _, s, _ in jobs), 'to run', flush=True)
    with Pool(workers) as pool, partial.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(done)
        f.flush()
        n = 0
        for rows in pool.imap(_dispatch, jobs, chunksize=1):
            w.writerows(rows)
            f.flush()
            n += len(rows)
            if n % 2000 < len(rows):
                print('episodes', n, flush=True)
    partial.replace(path)


def _dispatch(job):
    arm, seeds, kind = job
    return batch_job((arm, seeds)) if kind == 'batch' else reference_job((arm, seeds))


def _jobs(arms, seeds, finished):
    jobs = []
    for arm in arms:
        todo = [s for s in seeds if (arm['arm_id'], s) not in finished]
        kind = 'reference' if arm['policy'] == 'mti' else 'batch'
        size = 5 if kind == 'reference' else CHUNK
        jobs += [(arm, tuple(todo[i:i + size]), kind) for i in range(0, len(todo), size)]
    return jobs


def stage_run(workers):
    plan = json.loads((OUT / 'plan.json').read_text())
    _run(lambda finished: _jobs(plan['candidates'], NEW_SEEDS, finished), OUT / 'episodes.csv', workers)


def _old_rows(plan):
    by_source = {}
    for arm in plan['candidates']:
        by_source.setdefault(arm['source'], set()).add(arm['arm_id'])
    rows = {}
    for src, ids in by_source.items():
        for r in csv.DictReader((S / src / 'episodes.csv').open()):
            if r['arm_id'] in ids and int(r['seed']) in OLD_SEEDS:
                rows[(r['arm_id'], int(r['seed']))] = r
    return rows


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def wilson(n, total, z=1.96):
    p = n / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def stage_summary():
    plan = json.loads((OUT / 'plan.json').read_text())
    old = _old_rows(plan)
    new = {(r['arm_id'], int(r['seed'])): r for r in csv.DictReader((OUT / 'episodes.csv').open())}
    out = []
    for arm in plan['candidates']:
        a = arm['arm_id']
        rows = [old[(a, s)] for s in OLD_SEEDS] + [new[(a, s)] for s in NEW_SEEDS]       # KeyError = missing episode
        ok = [int(float(r['success'])) for r in rows]
        med = lambda key: (float(np.median([_num(r[key]) for r, o in zip(rows, ok) if o])) if sum(ok) else None)
        lo, hi = wilson(sum(ok), len(rows))
        out.append(dict(arm_id=a, policy=arm['policy'], parameters_json=json.dumps(arm['parameters'], sort_keys=True), n_runs=len(rows),
                        n_success=sum(ok), old_n_success=sum(ok[:100]), new_n_success=sum(ok[100:]), success_wilson95_low=lo,
                        success_wilson95_high=hi, tc_seconds_median=med('tc_seconds'), E1_median=med('E1'), E2_median=med('E2')))
    with (OUT / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print('summary rows', len(out))


def fc_equivalent(policy, p):
    if policy == 'fc':
        return True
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


def _paired_less(a_runs, b_runs, metric):
    """One-sided Wilcoxon signed-rank test that setting a has the lower metric than b on the validation seeds where both
    converged: (p, number of paired seeds, median of a - b)."""
    from scipy import stats
    da, db = {int(r['seed']): r for r in a_runs}, {int(r['seed']): r for r in b_runs}
    d = np.array([float(da[s][metric]) - float(db[s][metric]) for s in sorted(da)
                  if int(float(da[s]['success'])) and int(float(db[s]['success']))])
    if not len(d) or not np.any(d != 0):
        return 1.0, len(d), 0.0
    return float(stats.wilcoxon(d, alternative='less').pvalue), len(d), float(np.median(d))


PAIRED_ALPHA = 0.05


def stage_select():
    """Selection per method x group x objective x floor.

    Success: most validation successes, then the shortest median time. Time/E1/E2: the lowest validation median among
    settings that converged in at least max(floor, MIN_METRIC_SUCCESS) of the 300 runs, kept only if it beats the
    success pick on the same seeds (one-sided Wilcoxon, both converged, p < PAIRED_ALPHA); otherwise the success pick
    stays. Medians over each setting's own successes differ by a fraction of a second between neighbouring settings and
    reversed on the final seeds (Distance E2 R=130, MTI time k=19 R=120), which the paired check removes.
    """
    from eval.heuristic_study_analysis import _parameter_order
    rows = list(csv.DictReader((OUT / 'summary.csv').open()))
    for r in rows:
        r['n_success'] = int(r['n_success'])
        for k in ('tc_seconds_median', 'E1_median', 'E2_median'):
            r[k] = _num(r[k])
    val = _validation_rows()
    same = lambda x, y: x is not None and y is not None and abs(x - y) < 1e-9
    out = []
    for policy in ORDER:
        for group in ('all_nonfc', 'all'):
            pool = [r for r in rows if r['policy'] == policy and (group == 'all' or policy == 'fc' or not fc_equivalent(policy, json.loads(r['parameters_json'])))]
            base = None
            # Time/E1/E2 medians come from converged runs only, so a setting that converged once could win on one lucky run
            # (e.g. MTI k=3, R=80: 1/100 on validation, 2/500 on the final seeds). Metric selections therefore need at
            # least MIN_METRIC_SUCCESS of the validation runs to converge; there is no 0 % floor for them.
            for metric, floors in (('success', (0,)), ('tc_seconds', (90, 95, 100)), ('E1', (90, 95, 100)), ('E2', (90, 95, 100))):
                for floor in floors:
                    need = math.ceil(max(floor, MIN_METRIC_SUCCESS * 100 if metric != 'success' else 0) / 100 * 300)
                    if policy == 'voronoi' and metric != 'success':
                        need = math.ceil(MIN_METRIC_SUCCESS * 300)          # fixed rule: one setting, reported as it is
                    cands = [r for r in pool if r['n_success'] >= max(need, 1)]
                    chosen = median_pick = None
                    rule, p, n_pair, ties = '', '', '', []
                    if cands and metric == 'success':
                        chosen = base = min(cands, key=lambda x: (-x['n_success'], x['tc_seconds_median'], _parameter_order(x['parameters_json']), x['arm_id']))
                        rule = 'success'
                        ties = [x['arm_id'] for x in cands if x is not chosen and x['n_success'] == chosen['n_success']
                                and same(x['tc_seconds_median'], chosen['tc_seconds_median'])]
                    elif cands:
                        median_pick = min(cands, key=lambda x: (x[metric + '_median'], -x['n_success'], _parameter_order(x['parameters_json']), x['arm_id']))
                        assert base is not None and base in cands      # the success pick has the most successes
                        if median_pick is base:
                            chosen, rule = base, 'median_is_success_pick'
                        else:
                            p, n_pair, _ = _paired_less(val[median_pick['arm_id']], val[base['arm_id']], metric)
                            chosen, rule = (median_pick, 'median_paired') if p < PAIRED_ALPHA else (base, 'success_fallback')
                        if rule == 'median_paired':
                            ties = [x['arm_id'] for x in cands if x is not chosen and same(x[metric + '_median'], chosen[metric + '_median'])]
                        else:
                            ties = [x['arm_id'] for x in cands if x is not chosen and x['n_success'] == chosen['n_success']
                                    and same(x['tc_seconds_median'], chosen['tc_seconds_median'])]
                    out.append(dict(policy=policy, group=group, objective=metric, success_floor_percent=floor,
                                    arm_id=chosen['arm_id'] if chosen else '', n_success_300=chosen['n_success'] if chosen else '',
                                    tc_seconds_median_300=chosen['tc_seconds_median'] if chosen else '',
                                    rule=rule, median_arm_id=median_pick['arm_id'] if median_pick else '',
                                    paired_p_vs_success_pick=p, paired_n=n_pair, tied_arms='|'.join(sorted(ties))))
    with (OUT / 'selection.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print('selection rows', len(out), {k: sum(r['rule'] == k for r in out) for k in ('success', 'median_is_success_pick', 'median_paired', 'success_fallback')})


def final_rows():
    """Final-seed rows already stored by the study, keyed by (policy, parameters)."""
    plan = json.loads((OUT / 'plan.json').read_text())
    by_id = {a['arm_id']: a for a in plan['candidates']}
    have = {}
    for src in FINAL_SOURCES:
        path = S / src
        if not path.exists():
            continue
        for r in csv.DictReader(path.open()):
            if r.get('split', 'final') not in ('final', '') or int(r['seed']) not in FINAL_SEEDS:
                continue
            params = r.get('parameters_json')
            key = _key(r['policy'], json.loads(params)) if params else None
            have.setdefault(key or r['arm_id'], {})[int(r['seed'])] = r
    knn = S / 'knn_full_final_20261119/episodes.csv'
    if knn.exists():
        for r in csv.DictReader(knn.open()):
            have.setdefault(_key('nearest', {'k': int(r['k'])}), {}).setdefault(int(r['seed']), r)
    return {k: v for k, v in have.items() if len(v) == len(FINAL_SEEDS)}, by_id


def stage_final(workers):
    path = OUT / 'final_episodes.csv'
    have, by_id = _final_outcomes()          # includes this module's own earlier final runs
    sel = list(csv.DictReader((OUT / 'selection.csv').open()))
    need = []
    for r in sel:
        if r['arm_id'] and r['arm_id'] not in [a['arm_id'] for a in need]:
            arm = by_id[r['arm_id']]
            if _key(arm['policy'], arm['parameters']) not in have and arm['arm_id'] not in have:
                need.append(arm)
    print('selected settings without final runs:', [a['arm_id'] for a in need], flush=True)
    if not need:
        return
    partial = path.with_suffix('.partial.csv')
    if path.exists() and not partial.exists():
        partial.write_bytes(path.read_bytes())   # _run resumes from the partial file: keep the earlier final runs
    _run(lambda finished: _jobs(need, FINAL_SEEDS, finished), path, workers)


def _final_outcomes():
    """(policy, params) or arm_id -> final-seed rows, including this module's own final runs."""
    have, by_id = final_rows()
    path = OUT / 'final_episodes.csv'
    if path.exists():
        own = {}
        for r in csv.DictReader(path.open()):
            own.setdefault(r['arm_id'], {})[int(r['seed'])] = r
        for a, runs in own.items():
            arm = by_id[a]
            assert len(runs) == len(FINAL_SEEDS), a
            have[_key(arm['policy'], arm['parameters'])] = runs
    return have, by_id


def _final_summary(runs):
    ok = [int(float(r['success'])) for r in runs.values()]
    med = lambda key: float(np.median([_num(r[key]) for r, o in zip(runs.values(), ok) if o])) if sum(ok) else None
    return dict(n_success=sum(ok), n_runs=len(ok), tc_seconds_median=med('tc_seconds'), E1_median=med('E1'), E2_median=med('E2'))


def stage_audit():
    """Scan the 300-seed selection for degenerate or unstable picks, and list what changed from the 100-seed rules."""
    plan = json.loads((OUT / 'plan.json').read_text())
    rows = {r['arm_id']: r for r in _summary_rows()}
    sel = list(csv.DictReader((OUT / 'selection.csv').open()))
    have, by_id = _final_outcomes()
    final = {}
    for a in {r['arm_id'] for r in sel if r['arm_id']}:
        arm = by_id[a]
        runs = have.get(_key(arm['policy'], arm['parameters'])) or have.get(a)
        final[a] = _final_summary(runs) if runs else None
    # the same rules on the old 100 validation seeds only
    old = _old_rows(plan)
    old_sum = {}
    for arm in plan['candidates']:
        rs = [old[(arm['arm_id'], s)] for s in OLD_SEEDS]
        ok = [int(float(r['success'])) for r in rs]
        med = lambda key: float(np.median([_num(r[key]) for r, o in zip(rs, ok) if o])) if sum(ok) else None
        old_sum[arm['arm_id']] = dict(policy=arm['policy'], params=arm['parameters'], n_success=sum(ok),
                                      tc_seconds_median=med('tc_seconds'), E1_median=med('E1'), E2_median=med('E2'))
    from eval.heuristic_study_analysis import _parameter_order

    def old_pick(policy, group, metric, floor):
        pool = [(a, r) for a, r in old_sum.items() if r['policy'] == policy and (group == 'all' or policy == 'fc' or not fc_equivalent(policy, r['params']))]
        need = math.ceil(max(floor, MIN_METRIC_SUCCESS * 100 if metric != 'success' else 0))
        if policy == 'voronoi' and metric != 'success':
            need = math.ceil(MIN_METRIC_SUCCESS * 100)
        c = [(a, r) for a, r in pool if r['n_success'] >= max(need, 1)]
        if not c:
            return ''
        if metric == 'success':
            return min(c, key=lambda x: (-x[1]['n_success'], x[1]['tc_seconds_median'], _parameter_order(json.dumps(x[1]['params'], sort_keys=True)), x[0]))[0]
        return min(c, key=lambda x: (x[1][metric + '_median'], -x[1]['n_success'], _parameter_order(json.dumps(x[1]['params'], sort_keys=True)), x[0]))[0]

    flags, changes = [], []
    succ_pick = {(r['policy'], r['group']): r['arm_id'] for r in sel if r['objective'] == 'success'}
    for r in sel:
        a, pol, grp, obj, floor = r['arm_id'], r['policy'], r['group'], r['objective'], int(r['success_floor_percent'])
        o = old_pick(pol, grp, obj, floor)
        if o != a:
            changes.append(dict(policy=pol, group=grp, objective=obj, floor=floor, old_100=o, new_300=a))
        if not a:
            flags.append(dict(kind='no_selection', policy=pol, group=grp, objective=obj, floor=floor))
            continue
        s, f = rows[a], final[a]
        if grp == 'all_nonfc' and pol != 'fc' and fc_equivalent(pol, s['params']):
            flags.append(dict(kind='fc_equivalent_in_nonfc', arm=a))
        if obj != 'success' and s['n_success'] < MIN_METRIC_SUCCESS * s['n_runs']:
            flags.append(dict(kind='metric_pick_below_min_success', arm=a, n_success=s['n_success']))
        if obj == 'success' and s['n_success'] < 0.5 * s['n_runs']:
            flags.append(dict(kind='low_success_method', policy=pol, arm=a, n_success_300=s['n_success']))
        if f is None:
            flags.append(dict(kind='no_final_runs', arm=a))
            continue
        gap = f['n_success'] / f['n_runs'] - s['n_success'] / s['n_runs']
        if abs(gap) > 0.05:
            flags.append(dict(kind='validation_final_success_gap', arm=a, objective=obj, validation=f"{s['n_success']}/{s['n_runs']}",
                              final=f"{f['n_success']}/{f['n_runs']}"))
        sp = succ_pick.get((pol, grp))
        if obj != 'success' and sp and sp != a and final.get(sp) and final[sp][obj + '_median'] is not None and f[obj + '_median'] is not None \
                and final[sp][obj + '_median'] < f[obj + '_median']:
            flags.append(dict(kind='metric_pick_worse_than_success_pick_on_final', policy=pol, group=grp, objective=obj, floor=floor,
                              arm=a, value=f[obj + '_median'], success_pick=sp, success_pick_value=final[sp][obj + '_median']))
    out = dict(flags=flags, changes=changes,
               picks={f"{r['policy']}|{r['group']}|{r['objective']}|{r['success_floor_percent']}": dict(
                   arm=r['arm_id'], validation=(f"{rows[r['arm_id']]['n_success']}/{rows[r['arm_id']]['n_runs']}" if r['arm_id'] else None),
                   final=final.get(r['arm_id'])) for r in sel})
    (OUT / 'audit.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print('flags', len(flags))
    for x in flags:
        print('  ', x)
    print('changed picks (100 -> 300 seeds)', len(changes))
    for x in changes:
        if x['group'] == 'all_nonfc':
            print('  ', x)


def _summary_rows():
    rows = list(csv.DictReader((OUT / 'summary.csv').open()))
    for r in rows:
        r['params'] = json.loads(r['parameters_json'])
        r['n_success'] = int(r['n_success'])
        r['n_runs'] = int(r['n_runs'])
        for k in ('tc_seconds_median', 'E1_median', 'E2_median', 'success_wilson95_low', 'success_wilson95_high'):
            r[k] = _num(r[k])
    return rows


def neighbors_by_arm():
    """Mean selected neighbours per candidate over the 300 validation seeds (batch-engine rows carry it)."""
    plan = json.loads((OUT / 'plan.json').read_text())
    old = _old_rows(plan)
    out = {}
    for r in list(old.values()) + list(csv.DictReader((OUT / 'episodes.csv').open())):
        v = _num(r.get('mean_selected_neighbors'))
        if v is not None:
            out.setdefault(r['arm_id'], []).append(v)
    return {k: float(np.mean(v)) for k, v in out.items()}


def selected(policy, objective='success', floor=0, group='all_nonfc'):
    for r in csv.DictReader((OUT / 'selection.csv').open()):
        if r['policy'] == policy and r['objective'] == objective and int(r['success_floor_percent']) == floor and r['group'] == group:
            return r['arm_id']
    return None


def stage_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 9.5, 'figure.dpi': 130,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
    GREY, RED, BLUE, INK, ORANGE, TEAL = '#9aa5a8', '#c0392b', '#2f6fa3', '#34495e', '#d9822b', '#0a7d6c'
    rows = _summary_rows()
    nb = neighbors_by_arm()
    fc = next(r for r in rows if r['policy'] == 'fc')

    # Metric Distance: success, time and neighbours against the radius
    d = sorted((r for r in rows if r['policy'] == 'distance'), key=lambda r: r['params']['radius_m'])
    R = [r['params']['radius_m'] for r in d]
    best_s, best_t = selected('distance', 'success'), selected('distance', 'tc_seconds', 90)   # no 0 % floor for metrics
    fig, ax = plt.subplots(3, 1, figsize=(9, 8.4), sharex=True, constrained_layout=True)
    ax[0].plot(R, [100 * r['n_success'] / r['n_runs'] for r in d], color=INK, lw=1.4, marker='o', ms=3)
    ax[0].fill_between(R, [100 * r['success_wilson95_low'] for r in d], [100 * r['success_wilson95_high'] for r in d], color=INK, alpha=.12, lw=0)
    ax[0].set_ylabel('성공률 (%)\n검증 300개, 띠 = 95% 구간')
    ax[1].plot(R, [r['tc_seconds_median'] for r in d], color=BLUE, lw=1.4, marker='o', ms=3)
    ax[1].axhline(fc['tc_seconds_median'], color=GREY, lw=.8, ls='--')
    ax[1].text(R[-1], fc['tc_seconds_median'], ' FC', color=GREY, va='center', fontsize=8)
    ax[1].set_ylabel('수렴 시간 중앙값 (s)\n수렴한 실행만')
    ax[2].plot(R, [nb.get(r['arm_id'], np.nan) for r in d], color=TEAL, lw=1.4, marker='o', ms=3)
    ax[2].axhline(19, color=GREY, lw=.8, ls='--')
    ax[2].text(R[-1], 19, ' 19명 = FC', color=GREY, va='center', fontsize=8)
    ax[2].set_ylabel('평균 선택 인원 (명)\n600 s 전체 평균')
    ax[2].set_xlabel('반경 R (m)')
    marks = ((best_s, RED, '성공률 최선' + (' = 수렴 시간 최선' if best_t == best_s else '')),) + \
        (((best_t, ORANGE, '수렴 시간 최선\n (성공률 90% 이상)'),) if best_t != best_s else ())
    for arm, colour, label in marks:
        r = next(x for x in d if x['arm_id'] == arm)
        for a in ax:
            a.axvline(r['params']['radius_m'], color=colour, lw=1, ls=':')
        ax[0].text(r['params']['radius_m'], 102, f' {label}\n R={r["params"]["radius_m"]:g} m', color=colour, fontsize=8, va='bottom')
    ax[0].set_ylim(0, 112)
    ax[0].set_title('Metric Distance: 반경이 클수록 실패는 줄지만 느려지고, 성공률이 가장 높은 반경은 사실상 모두를 고름', loc='left')
    fig.savefig(OUT / 'fig_distance_tradeoff.png')
    plt.close(fig)

    # k-NN: success against k, validation (300 seeds) and final (500 seeds)
    have, _ = final_rows()
    k_rows = sorted((r for r in rows if r['policy'] == 'nearest'), key=lambda r: r['params']['k'])
    ks = [r['params']['k'] for r in k_rows]
    fin = []
    for r in k_rows:
        f = have.get(_key('nearest', r['params']))
        fin.append(100 * sum(int(float(x['success'])) for x in f.values()) / len(f) if f else np.nan)
    old = [100 * int(r.get('old_n_success') or 0) / 100 for r in k_rows]
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    ax.plot(ks, old, color=GREY, lw=1.2, marker='o', ms=3, label='처음 검증 100개 (seed 1000–1099)')
    ax.plot(ks, [100 * r['n_success'] / r['n_runs'] for r in k_rows], color=BLUE, lw=1.6, marker='o', ms=4, label='검증 300개 (1000–1099 + 2000–2199)')
    ax.plot(ks, fin, color=RED, lw=1.6, marker='s', ms=4, label='최종 500개 (seed 1500–1999)')
    sel = next(x for x in k_rows if x['arm_id'] == selected('nearest', 'success'))
    ax.axvline(sel['params']['k'], color=BLUE, lw=1, ls=':')
    ax.text(sel['params']['k'], 52, f' 검증 300개로 고른 k={sel["params"]["k"]}', color=BLUE, fontsize=8)
    ax.set_ylim(50, 101)
    ax.set_xticks(ks)
    ax.set_xlabel('k')
    ax.set_ylabel('성공률 (%)')
    ax.legend(fontsize=8, frameon=False, loc='lower center')
    ax.set_title('k-NN: k별 성공률. 검증이 100개일 때는 k=9–15가 구분되지 않음', loc='left')
    fig.savefig(OUT / 'fig_knn_k_curve.png')
    plt.close(fig)


def _quartiles(values):
    if not values:
        return None, None, None
    q = np.quantile(np.asarray(values, float), [.25, .5, .75])       # linear, as pandas .quantile in the study summaries
    return float(q[0]), float(q[1]), float(q[2])


def _validation_rows():
    """All 300 validation rows per candidate: old seeds from the study files, new seeds from this module."""
    plan = json.loads((OUT / 'plan.json').read_text())
    old = _old_rows(plan)
    new = {(r['arm_id'], int(r['seed'])): r for r in csv.DictReader((OUT / 'episodes.csv').open())}
    return {a['arm_id']: [old[(a['arm_id'], s)] for s in OLD_SEEDS] + [new[(a['arm_id'], s)] for s in NEW_SEEDS]
            for a in plan['candidates']}


def _describe(runs):
    ok = [int(float(r['success'])) for r in runs]
    n, total = sum(ok), len(ok)
    lo, hi = wilson(n, total)
    out = dict(n_runs=total, n_success=n, success_rate=n / total, success_wilson95_low=lo, success_wilson95_high=hi)
    for key in ('tc_seconds', 'E1', 'E2'):
        q25, q50, q75 = _quartiles([_num(r[key]) for r, o in zip(runs, ok) if o and _num(r[key]) is not None])
        out.update({key + '_q25': q25, key + '_median': q50, key + '_q75': q75})
    sel = [_num(r.get('mean_selected_neighbors')) for r in runs]
    sel = [v for v in sel if v is not None]
    out['mean_selected_neighbors_median'] = float(np.median(sel)) if len(sel) == total else None
    return out


def stage_report():
    """Files the short report reads: final-500 summaries of every selected setting, 300-seed quartiles and failures."""
    plan = json.loads((OUT / 'plan.json').read_text())
    by_id = {a['arm_id']: a for a in plan['candidates']}
    sel = list(csv.DictReader((OUT / 'selection.csv').open()))
    have, _ = _final_outcomes()
    out = []
    for a in sorted({r['arm_id'] for r in sel if r['arm_id']}):
        arm = by_id[a]
        runs = have.get(_key(arm['policy'], arm['parameters'])) or have.get(a)
        assert runs and sorted(runs) == list(FINAL_SEEDS), a
        out.append(dict(arm_id=a, policy=arm['policy'], parameters_json=json.dumps(arm['parameters'], sort_keys=True),
                        **_describe([runs[s] for s in FINAL_SEEDS])))
    with (OUT / 'final_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    val = _validation_rows()
    summary = {r['arm_id']: r for r in csv.DictReader((OUT / 'summary.csv').open())}
    vout, fails = [], {}
    for a, runs in val.items():
        d = _describe(runs)
        assert d['n_success'] == int(summary[a]['n_success'])
        vout.append(dict(arm_id=a, policy=by_id[a]['policy'], parameters_json=json.dumps(by_id[a]['parameters'], sort_keys=True), **d))
        fails[a] = sorted(int(r['seed']) for r in runs if not int(float(r['success'])))
    with (OUT / 'validation_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(vout[0]))
        w.writeheader()
        w.writerows(vout)
    (OUT / 'validation_failures.json').write_text(json.dumps(fails, separators=(',', ':')))
    print('final summaries', len(out), '· validation summaries', len(vout))


SWEEP_POLICIES = ('random', 'distance', 'nearest', 'farthest', 'highest_degree', 'mfnn')


def stage_sweeps():
    """Single-parameter sweeps on the 300 validation seeds (success, time, E1, E2) with the selected settings marked."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ('NanumSquare', 'Noto Sans CJK KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10, 'figure.dpi': 110,
                         'axes.spines.top': False, 'axes.spines.right': False})
    rows = list(csv.DictReader((OUT / 'validation_summary.csv').open()))
    x_of = {'random': ('selection_probability', '선택 확률 p'), 'distance': ('radius_m', '반경 R (m)'), 'nearest': ('k', 'k'),
            'farthest': ('k', 'k'), 'highest_degree': ('beta', 'β'), 'mfnn': ('k', '구역 수 (코드 k - 1)')}
    colours = {'success': '#08746b', 'tc_seconds': '#2f6fa3', 'E1': '#c26a1b', 'E2': '#7a4ea3'}
    for policy in SWEEP_POLICIES:
        key, xlabel = x_of[policy]
        d = sorted((r for r in rows if r['policy'] == policy), key=lambda r: json.loads(r['parameters_json'])[key])
        x = np.array([json.loads(r['parameters_json'])[key] - (1 if policy == 'mfnn' else 0) for r in d], float)
        f = lambda r, k: _num(r[k]) if _num(r[k]) is not None else np.nan
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2), constrained_layout=True)
        ax = axes[0, 0]
        ax.plot(x, [100 * f(r, 'success_rate') for r in d], color=colours['success'], marker='.', lw=1.4)
        ax.fill_between(x, [100 * f(r, 'success_wilson95_low') for r in d], [100 * f(r, 'success_wilson95_high') for r in d],
                        color=colours['success'], alpha=.12, lw=0)
        ax.set(title='검증 성공률 (%) · 300개 초기조건, 띠 = Wilson 95% 구간', ylim=(-2, 104))
        for axis, metric, title in zip(axes.flat[1:], ('tc_seconds', 'E1', 'E2'),
                                       ('수렴 시간 (s)', '회전 비용 E1', '제어 에너지 E2')):
            axis.plot(x, [f(r, metric + '_median') for r in d], color=colours[metric], marker='.', lw=1.3)
            axis.fill_between(x, [f(r, metric + '_q25') for r in d], [f(r, metric + '_q75') for r in d], color=colours[metric], alpha=.1, lw=0)
            axis.set_title(title + ' · 수렴한 실행의 중앙값, 띠 = 사분위 범위')
        picks = [('success', selected(policy, 'success'))] + [(m, selected(policy, m, 90)) for m in ('tc_seconds', 'E1', 'E2')]
        groups = {}
        for metric, arm in picks:
            if arm:
                groups.setdefault(arm, []).append(metric)
        xs = {r['arm_id']: xv for r, xv in zip(d, x)}
        for axis in axes.flat:
            if policy == 'distance':
                axis.set_xscale('log', base=10)
            elif policy == 'mfnn':
                axis.set_xscale('log', base=2)
            elif policy in ('nearest', 'farthest', 'highest_degree'):
                axis.set_xticks(range(1, 20, 2))
            for arm, metrics in groups.items():
                axis.axvline(xs[arm], color=colours[metrics[0]], lw=1.1, ls='--', alpha=.85)
            axis.set_xlabel(xlabel)
            axis.grid(axis='y', color='#e6ebe8')
        short = {'success': '성공률', 'tc_seconds': '수렴 시간', 'E1': 'E1', 'E2': 'E2'}
        handles = [plt.Line2D([], [], color=colours[ms[0]], ls='--',
                              label='·'.join(short[m] for m in ms) + ' 최선' + (' (시간·E1·E2는 성공률 90% 이상, 짝 비교 확인)' if ms != ['success'] else ''))
                   for ms in groups.values()]
        fig.legend(handles=handles, loc='outside lower center', ncol=min(len(handles), 3), fontsize=9, frameon=False)
        fig.savefig(OUT / f'fig_sweep_{policy}.png', dpi=110)
        plt.close(fig)
    print('sweep figures', len(SWEEP_POLICIES))


MANIFEST_FILES = ('plan.json', 'episodes.csv', 'summary.csv', 'selection.csv', 'final_episodes.csv', 'final_summary.csv',
                  'validation_summary.csv', 'validation_failures.json', 'audit.json', 'fig_distance_tradeoff.png', 'fig_knn_k_curve.png') \
    + tuple(f'fig_sweep_{p}.png' for p in SWEEP_POLICIES)


def stage_manifest():
    import hashlib
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    files = {name: sha(OUT / name) for name in MANIFEST_FILES if (OUT / name).exists()}
    missing = [n for n in MANIFEST_FILES if n not in files and n != 'final_episodes.csv']
    assert not missing, missing
    manifest = dict(code_sha256=sha(Path(__file__)), files=files, old_seeds=[OLD_SEEDS[0], OLD_SEEDS[-1]],
                    new_seeds=[NEW_SEEDS[0], NEW_SEEDS[-1]], final_seeds=[FINAL_SEEDS[0], FINAL_SEEDS[-1]],
                    min_metric_success=MIN_METRIC_SUCCESS)
    (OUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1))
    print('manifest', len(files), 'files')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['plan', 'run', 'summary', 'select', 'final', 'audit', 'figures', 'report', 'sweeps',
                                            'manifest'], required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    {'plan': stage_plan, 'run': lambda: stage_run(args.workers), 'summary': stage_summary, 'select': stage_select,
     'final': lambda: stage_final(args.workers), 'audit': stage_audit, 'figures': stage_figures, 'report': stage_report,
     'sweeps': stage_sweeps, 'manifest': stage_manifest}[args.stage]()


if __name__ == '__main__':
    main()
