"""Evaluate farthest k=18 on the established final seeds for the non-FC view."""
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from eval.artifacts import atomic_write_json
from eval.heuristic_study import _worker, arm, plan
from eval.heuristic_study_analysis import summarize

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'artifacts/heuristic_study_20261103'
OUT = STUDY / 'non_fc_optima_20261105'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    previous = plan(STUDY)
    OUT.mkdir(exist_ok=True)
    seed_groups = [list(range(start, start + 100)) for start in range(1500, 2000, 100)]
    selection = {'selection':'validation only: exclude FC-equivalent rules, maximize validation successes then minimize median time; or minimize each conditional median at its validation success floor',
                 'candidate':'farthest_18', 'candidate_reason':'selected from prior validation grid; not present in prior final results',
                 'seeds':list(range(1500,2000)), 'earlier_study_plan_sha256':previous['plan_sha256'],
                 'validation_summary_sha256':sha(STUDY/'validation/summary.csv'),
                 'extra_validation_summary_sha256':sha(STUDY/'extra_five_parameter_sweep_20261105/validation/summary.csv'),
                 'preexisting_final_results_observed_before_selection':True,
                 'scope':'secondary analysis; historical final seeds; validation grid only'}
    path=OUT/'plan.json'
    if path.exists():
        if json.loads(path.read_text())!=selection:raise ValueError('selection plan changed')
    else:atomic_write_json(path,selection)
    jobs=[{'spec':arm('farthest','k',18),'split':'final','output':str(OUT/'chunks'/str(i)),
           'fingerprint':sha(path),'seeds':seeds,'batch_size':100} for i,seeds in enumerate(seed_groups)]
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('spawn')) as executor:
        for outcome in executor.map(_worker,jobs):print(outcome,flush=True)
    frame=pd.concat([pd.read_csv(OUT/'chunks'/str(i)/'final/arms/farthest_18.csv') for i in range(5)],ignore_index=True)
    ref=pd.read_csv(STUDY/'final/episodes.csv',low_memory=False)
    ref=ref[ref.arm_id=='fc'].set_index('seed')
    if len(frame)!=500 or set(frame.seed)!=set(range(1500,2000)) or frame.seed.duplicated().any():raise ValueError('incomplete')
    for _,row in frame.iterrows():
        if row.initial_state_sha256!=ref.loc[row.seed,'initial_state_sha256']:raise ValueError('initial pairing mismatch')
    OUT.joinpath('episodes.csv').write_text(frame.to_csv(index=False))
    summary=summarize(frame);OUT.joinpath('summary.csv').write_text(summary.to_csv(index=False))
    atomic_write_json(OUT/'completion.json',{'state':'completed','plan_sha256':sha(path),'episodes_sha256':sha(OUT/'episodes.csv'),
                                            'summary_sha256':sha(OUT/'summary.csv'),'n_episodes':len(frame),'completed_unix':time.time()})
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
