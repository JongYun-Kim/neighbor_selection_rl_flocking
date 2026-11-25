"""Precompute a disjoint later validation seed range for the frozen sweep.

Use only ranges the main sweep has not reached; both processes use the same
canonical evaluator, plan fingerprint and atomic per-episode cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
from eval.artifacts import atomic_write_json
from eval.heuristic_extra_sweep import OUT, STUDY, evaluate, make_plan


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--start',type=int,required=True)
 parser.add_argument('--end',type=int,required=True)
 parser.add_argument('--workers',type=int,default=12)
 args=parser.parse_args()
 if not 1000<=args.start<=args.end<=1099 or args.workers<1:raise ValueError('invalid validation shard')
 if (OUT/'frozen_selection.json').exists():raise ValueError('selection is already frozen')
 plan=make_plan(OUT);seeds=list(range(args.start,args.end+1))
 receipt=OUT/f'validation_shard_{args.start}_{args.end}.json'
 if receipt.exists():raise FileExistsError('shard receipt exists')
 stamp={'status':'running','plan_sha256':plan['plan_sha256'],'seeds':seeds,
        'workers':args.workers,'started_unix':time.time(),
        'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 atomic_write_json(receipt,stamp)
 try:
  records=evaluate(plan['signature']['grid'],seeds,'validation',plan,args.workers)
  frame=pd.DataFrame(records)
  prior=pd.read_csv(STUDY/'validation/episodes.csv',low_memory=False)
  ref=prior[prior.arm_id=='fc'].set_index('seed')
  if len(frame)!=len(seeds)*len(plan['signature']['grid']):raise ValueError('shard incomplete')
  for seed,g in frame.groupby('seed'):
   if len(g)!=len(plan['signature']['grid']) or g.initial_state_sha256.nunique()!=1 or g.initial_state_sha256.iloc[0]!=ref.loc[seed,'initial_state_sha256']:
    raise ValueError(f'Unpaired shard seed: {seed}')
  stamp.update(status='completed',rows=len(frame),completed_unix=time.time())
  atomic_write_json(receipt,stamp);print(json.dumps(stamp),flush=True)
 except BaseException as e:
  stamp.update(status='failed',error=repr(e),completed_unix=time.time());atomic_write_json(receipt,stamp);raise


if __name__=='__main__':main()
