"""Rejudge and verify the five supplemental 500-run heuristic baselines."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from eval.heuristics import episode_row


POLICIES = ('fc', 'mti', 'active_search', 'motion_salience', 'gazing_preference', 'visual_attention')
METRICS = ('tc_seconds', 'E1', 'E2')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=Path('artifacts/heuristic_study_20261103'))
    parser.add_argument('--extra', type=Path)
    args = parser.parse_args()
    root = args.study.resolve()
    extra = (args.extra or root / 'extra_five_nominal_20261105').resolve()
    manifest = json.loads((extra / 'manifest.json').read_text())
    if manifest.get('state') != 'completed' or manifest.get('expected_episodes') != 3000:
        raise ValueError('The full, completed 3,000-episode run is required.')
    if manifest.get('seeds') != list(range(1500, 2000)):
        raise ValueError('Unexpected seed range.')
    if set(manifest['policies']) != set(POLICIES):
        raise ValueError('Unexpected policy set.')
    if manifest['run_kind'] != 'full_horizon':
        raise ValueError('Run is not full-horizon.')
    current_root = Path(__file__).resolve().parents[1]
    for name, expected in manifest['source']['code_sha256'].items():
        if sha256(current_root / name) != expected:
            raise ValueError(f'Frozen source differs: {name}')
    if sha256(Path(manifest['source']['manuscript_path'])) != manifest['source']['manuscript_sha256']:
        raise ValueError('Manuscript differs from the run manifest.')

    episodes = pd.read_csv(extra / 'episodes.csv')
    summary = pd.read_csv(extra / 'summary.csv').set_index('policy')
    paired = pd.read_csv(extra / 'paired_vs_fc.csv')
    old = pd.read_csv(root / 'final/episodes.csv', low_memory=False)
    old_fc = old[old.arm_id == 'fc'].set_index('seed').sort_index()
    if len(episodes) != 3000 or episodes.duplicated(['policy', 'seed']).any():
        raise ValueError('Duplicate or missing episode rows.')
    if set(episodes.policy) != set(POLICIES) or set(old_fc.index) != set(range(1500, 2000)):
        raise ValueError('Missing policies or canonical FC seeds.')
    hash_rows = []
    component_rows = []
    required = ('phi', 's_ent', 'n_comp_r0', 'reward', 'control_inputs', 'min_pair', 'deg_mean')
    for index, row in episodes.iterrows():
        policy, seed = row['policy'], int(row['seed'])
        path = extra / 'raw' / policy / f'seed_{seed:06d}.npz'
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['meta']))
            expected_policy_seed = int(np.random.SeedSequence([42, seed]).generate_state(1)[0])
            if (meta['run_fingerprint'] != manifest['run_fingerprint'] or meta['seed'] != seed
                or meta['policy'] != policy or meta['steps_done'] != 6000
                or meta['run_kind'] != 'full_horizon'
                or int(meta['policy_rng_seed']) != expected_policy_seed
                or int(row['policy_rng_seed']) != expected_policy_seed
                or meta['effective_policy']['parameters'] != manifest['policies'][policy]['parameters']):
                raise ValueError(f'Episode metadata mismatch: {policy} {seed}')
            initial_hash = hashlib.sha256(data['agent_states'][0].tobytes()).hexdigest()
            if initial_hash != row['initial_state_sha256'] or initial_hash != old_fc.loc[seed, 'initial_state_sha256']:
                raise ValueError(f'Initial-state pairing mismatch: {policy} {seed}')
            rec = {key: data[key] for key in required}
        judged = episode_row(policy, rec, meta)
        for field in ('success', 't_onset_step', 't_detect_step', *METRICS,
                      'E1_to_onset_or_horizon', 'E2_to_onset_or_horizon',
                      'mean_selected_neighbors'):
            if not same(judged[field], row[field]):
                raise ValueError(f'Rejudged value differs: {policy} {seed} {field}')
        alignment = pd.Series(rec['phi']).rolling(50).min() > .98
        connectivity = pd.Series(rec['n_comp_r0']).rolling(100).max() == 1
        entropy = pd.Series(rec['s_ent']).rolling(100)
        stability = (entropy.max() - entropy.min()) / entropy.mean() < .05
        if int((alignment & connectivity & stability).any()) != int(row['success']):
            raise ValueError(f'Independent convergence components differ: {policy} {seed}')
        component_rows.append({'policy':policy,'seed':seed,'alignment_ever':int(alignment.any()),
                               'connectivity_ever':int(connectivity.any()),
                               'stability_ever':int(stability.any()),'converged':int(row['success']),
                               'mean_selected_neighbors':float(row['mean_selected_neighbors'])})
        if policy == 'fc':
            prior = old_fc.loc[seed]
            for field in ('success', 't_onset_step', 't_detect_step', *METRICS):
                if not same(row[field], prior[field]):
                    raise ValueError(f'Canonical FC differs: {seed} {field}')
        hash_rows.append((policy, seed, sha256(path)))
        if (index + 1) % 250 == 0:
            print(f'verified {index + 1}/3000', flush=True)

    for policy in POLICIES:
        group = episodes[episodes.policy == policy]
        if len(group) != 500 or set(group.seed) != set(range(1500, 2000)):
            raise ValueError(f'Incomplete policy: {policy}')
        successful = group[group.success == 1]
        result = summary.loc[policy]
        if int(result.n_runs) != 500 or int(result.n_success) != len(successful):
            raise ValueError(f'Summary counts differ: {policy}')
        rate = len(successful)/500
        z = 1.96
        denominator = 1 + z*z/500
        center = (rate + z*z/1000)/denominator
        half = z*math.sqrt(rate*(1-rate)/500 + z*z/(4*500*500))/denominator
        for field, expected in (('success_rate',rate),('success_wilson95_low',max(0,center-half)),
                                ('success_wilson95_high',min(1,center+half))):
            if not same(expected,result[field]):
                raise ValueError(f'Summary success interval differs: {policy} {field}')
        for metric in METRICS:
            for label, quantile in (('q25', .25), ('median', .5), ('q75', .75)):
                expected = float(successful[metric].quantile(quantile)) if len(successful) else np.nan
                if not same(expected, result[f'{metric}_{label}']):
                    raise ValueError(f'Summary quantile differs: {policy} {metric} {label}')
        if policy != 'fc':
            method = group.set_index('seed').sort_index()
            reference = episodes[episodes.policy == 'fc'].set_index('seed').sort_index()
            both = (method.success == 1) & (reference.success == 1)
            worse = int(((method.success == 0) & (reference.success == 1)).sum())
            better = int(((method.success == 1) & (reference.success == 0)).sum())
            expected_p = float(stats.binomtest(worse,worse+better,.5).pvalue) if worse+better else 1.0
            for metric in METRICS:
                entry=paired[(paired.policy==policy)&(paired.metric==metric)]
                if len(entry)!=1:
                    raise ValueError(f'Paired row missing: {policy} {metric}')
                entry=entry.iloc[0]
                delta=(method.loc[both,metric]-reference.loc[both,metric]).to_numpy()
                median=float(np.median(delta)) if len(delta) else np.nan
                if (int(entry.n_paired_success)!=len(delta) or int(entry.fails_where_fc_succeeds)!=worse
                    or int(entry.succeeds_where_fc_fails)!=better or not same(entry.median_difference,median)
                    or not same(entry.mcnemar_exact_p,expected_p)):
                    raise ValueError(f'Paired summary differs: {policy} {metric}')
    hash_file = extra / 'raw_sha256.csv'
    with hash_file.open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(('policy', 'seed', 'sha256')); writer.writerows(hash_rows)
    components=pd.DataFrame(component_rows)
    components.to_csv(extra/'criterion_components.csv',index=False)
    component_summary=components.groupby('policy').agg(
        n=('seed','count'),alignment_ever=('alignment_ever','sum'),
        connectivity_ever=('connectivity_ever','sum'),stability_ever=('stability_ever','sum'),
        converged=('converged','sum'),mean_neighbors_median=('mean_selected_neighbors','median'))
    component_summary.to_csv(extra/'criterion_component_summary.csv')
    result = {'all_checks_passed': True, 'full_horizon': 6000,
              'source_and_manuscript_hashes_match': True, 'initial_states_paired_with_prior_fc': True,
              'raw_episodes_rejudged': 3000, 'canonical_fc_matches': 500,
              'policy_summary_counts_and_quantiles_match': True,
              'paired_counts_and_median_differences_match': True,
              'run_fingerprint': manifest['run_fingerprint'],
              'episodes_csv_sha256': sha256(extra / 'episodes.csv'),
              'summary_csv_sha256': sha256(extra / 'summary.csv'),
              'raw_sha256_index_sha256': sha256(hash_file),
              'criterion_components_csv_sha256':sha256(extra/'criterion_components.csv'),
              'criterion_component_summary_sha256':sha256(extra/'criterion_component_summary.csv'),
              'parameters': {name: manifest['policies'][name]['parameters'] for name in POLICIES},
              'scope': 'Five preselected local default settings; no tuning or original-controller fidelity claim.'}
    (extra / 'RESULTS_INTEGRITY.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
