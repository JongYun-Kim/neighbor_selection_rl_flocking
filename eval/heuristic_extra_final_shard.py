"""Precompute a late disjoint final-seed range after supplemental selection.

The existing final runner consumes the same atomically cached results. Only
newly selected, non-default arms are simulated; default 500-run results come
from the already verified default study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
from eval.artifacts import atomic_write_json
from eval.heuristic_extra_sweep import OUT, STUDY, evaluate, make_plan, sha


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--start',type=int,required=True)
 parser.add_argument('--end',type=int,required=True)
 parser.add_argument('--workers',type=int,default=8)
 args=parser.parse_args()
 if not 1500<=args.start<=args.end<=1999 or args.workers<1:raise ValueError('invalid final shard')
 plan=make_plan(OUT);selection_path=OUT/'frozen_selection.json';selection=json.loads(selection_path.read_text())
 launch=json.loads((OUT/'final_launch.json').read_text());selection_sha=sha(selection_path)
 if selection_sha!=launch['selection_sha256'] or selection['selected_unix']>launch['started_unix']:
  raise ValueError('selection was not fixed before final launch')
 defaults={f['default'] for f in selection['families'].values()}
 specs=[s for s in plan['signature']['grid'] if s['arm_id'] in selection['final_arm_ids'] and s['arm_id'] not in defaults]
 seeds=list(range(args.start,args.end+1))
 receipt=OUT/f'final_shard_{args.start}_{args.end}.json'
 if receipt.exists():raise FileExistsError('shard receipt exists')
 stamp={'status':'running','plan_sha256':plan['plan_sha256'],'selection_sha256':selection_sha,
        'seeds':seeds,'arm_ids':[s['arm_id'] for s in specs], 'workers':args.workers,
        'started_unix':time.time(),'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 atomic_write_json(receipt,stamp)
 try:
  records=evaluate(specs,seeds,'final',plan,args.workers) if specs else []
  if len(records)!=len(seeds)*len(specs):raise ValueError('final shard incomplete')
  if records:
   frame=pd.DataFrame(records);prior=pd.read_csv(STUDY/'final/episodes.csv',low_memory=False)
   ref=prior[prior.arm_id=='fc'].set_index('seed')
   for seed,g in frame.groupby('seed'):
    if len(g)!=len(specs) or g.initial_state_sha256.nunique()!=1 or g.initial_state_sha256.iloc[0]!=ref.loc[seed,'initial_state_sha256']:
     raise ValueError(f'Unpaired final shard seed: {seed}')
  if sha(selection_path)!=selection_sha:raise ValueError('selection changed')
  stamp.update(status='completed',rows=len(records),completed_unix=time.time())
  atomic_write_json(receipt,stamp);print(json.dumps(stamp),flush=True)
 except BaseException as e:
  stamp.update(status='failed',error=repr(e),completed_unix=time.time());atomic_write_json(receipt,stamp);raise


if __name__=='__main__':main()
