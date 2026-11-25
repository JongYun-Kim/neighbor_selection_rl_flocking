"""Derived current classification; historical frozen selections remain immutable.

time_window=1 cannot compare observations and therefore is a random-one baseline,
not an Active Search candidate. The unchanged implementation uses [-2] for every
window >=2. Use the already evaluated default window=10 as one fixed reference;
do not claim that every equivalent storage length was evaluated for 500 seeds.
"""
import csv
import hashlib
import json
from pathlib import Path

ARM = 'active_w10'
LABEL = '고정 규칙 · 직전 관측 0.1초'
FAILURE = '정렬 · 연결 조건 미도달'
DIRECTORY = 'active_search_fixed_rule_20261112'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def load_reference(root):
    base = root / 'extra_five_parameter_sweep_20261105'
    paths = [base/'validation/summary.csv', base/'validation/episodes.csv',
             base/'final/summary.csv', base/'final/episodes.csv',
             root/'extra_five_nominal_20261105/criterion_components.csv']
    validation = next(row for row in rows(paths[0]) if row['arm_id'] == ARM)
    final = next(row for row in rows(paths[2]) if row['arm_id'] == ARM)
    assert int(validation['n_runs']) == 100 and int(validation['n_success']) == 0
    assert int(final['n_runs']) == 500 and int(final['n_success']) == 0
    params = json.loads(final['parameters_json'])
    assert params == json.loads(validation['parameters_json'])
    assert params == dict(time_window=10, alignment_enabled=True, search_enabled=True)
    for path, seeds in ((paths[1], range(1000, 1100)), (paths[3], range(1500, 2000))):
        records = [row for row in rows(path) if row['arm_id'] == ARM]
        assert len(records) == len(seeds) and {int(r['seed']) for r in records} == set(seeds)
        assert all(int(float(row['success'])) == 0 for row in records)
    components = [row for row in rows(paths[4]) if row['policy'] == 'active_search']
    assert len(components) == 500
    assert all(int(float(row['alignment_ever'])) == 0 and int(float(row['connectivity_ever'])) == 0
               and int(float(row['stability_ever'])) == 1 for row in components)
    return dict(schema='active-search-fixed-reference-1', policy='active_search', arm_id=ARM,
                fixed_reference=True, parameter_label=LABEL, parameters=params,
                equivalent_time_windows=[2, 5, 10, 20, 50, 100], effective_lag_steps=1,
                equivalent_rule_scope='Implementation always compares observations[-2]; representative window10 result only. Other storage lengths are not separately evaluated final runs.',
                excluded_arms=['active_w1'], exclusion_reason='time_window=1 is random-one selection without a previous observation; excluded from Active Search candidates.',
                validation=validation, final=final, failure_types={FAILURE:500},
                sources={str(path.relative_to(root)):sha(path) for path in paths},
                historical_selection_source='non_fc_optima_20261105/selection.csv',
                historical_selection_sha256=sha(root/'non_fc_optima_20261105/selection.csv'))


def override_selection(item, reference):
    """Return a derived selection row without mutating historical source objects."""
    if item['policy'] != 'active_search':
        return dict(item)
    return dict(item, arm_id=ARM, parameter_display=LABEL, validation_n_success='0',
                validation_n='100', final_n_success='0', final_n='500',
                final_metric_median='', final_available='True', fixed_reference=True,
                selection_classification='fixed_rule; random window1 excluded')


def main():
    root = Path(__file__).resolve().parents[1]/'artifacts/heuristic_study_20261103'
    reference = load_reference(root)
    folder = root/DIRECTORY
    folder.mkdir(exist_ok=True)
    (folder/'reference.json').write_text(json.dumps(reference, ensure_ascii=False, indent=2))
    print('Verified fixed Active Search representative:', ARM, 'validation 0/100, final 0/500')


if __name__ == '__main__':
    main()
