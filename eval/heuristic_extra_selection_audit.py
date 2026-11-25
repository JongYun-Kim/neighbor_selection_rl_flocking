"""Audit numeric tie-breaking and freeze supplemental validation selections.

Run after all validation episodes and before *any* tuned final episode. The
validation runner initially uses arm-ID ordering for ties; the declared plan
uses numeric parameters. Preserve its initial selection and fix only exact ties
without consulting final outcomes, recording the correction explicitly.
"""
from __future__ import annotations
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import pandas as pd
from eval.artifacts import atomic_write_json
from eval.heuristic_study_analysis import METRICS, _parameter_order


ROOT=Path(__file__).resolve().parents[1]/'artifacts/heuristic_study_20261103/extra_five_parameter_sweep_20261105'

def main():
 if (ROOT/'final_launch.json').exists():raise ValueError('Cannot revise a selection after tuned final launch')
 plan=json.loads((ROOT/'plan.json').read_text())
 path=ROOT/'frozen_selection.json'; first=json.loads(path.read_text())
 summary=pd.read_csv(ROOT/'validation/summary.csv')
 if len(summary)!=23 or set(summary.n_runs)!={100} or first['plan_sha256']!=plan['plan_sha256']:
  raise ValueError('Incomplete validation or mismatched plan')
 result=json.loads(json.dumps(first));selected=set();differences=[]
 for policy,group in summary.groupby('policy',sort=True):
  fam=result['families'][policy]; maximum=int(group.n_success.max())
  if maximum!=fam['max_success']:raise ValueError('maximum success mismatch')
  eligible=group[group.n_success==maximum].to_dict('records')
  if maximum:
   success=min(eligible,key=lambda r:(r['tc_seconds_median'],_parameter_order(r['parameters_json']),r['arm_id']))['arm_id']
  else:success=fam['default']
  if success!=fam['success']:differences.append({'policy':policy,'objective':'success','before':fam['success'],'after':success})
  fam['success']=success;selected.update([success,fam['default']])
  for floor in (0,90,95,100):
   candidates=group[(group.n_success>=floor)&(group.n_success>0)].to_dict('records')
   for metric in METRICS:
    valid=[r for r in candidates if math.isfinite(float(r[metric+'_median']))]
    chosen=min(valid,key=lambda r:(r[metric+'_median'],-int(r['n_success']),_parameter_order(r['parameters_json']),r['arm_id']))['arm_id'] if valid else None
    before=fam['floors'][str(floor)][metric]
    if before!=chosen:differences.append({'policy':policy,'floor':floor,'objective':metric,'before':before,'after':chosen})
    fam['floors'][str(floor)][metric]=chosen
    if chosen:selected.add(chosen)
 result['final_arm_ids']=sorted(selected)
 result['selected_unix']=time.time()
 result['selection_rule']='success: maximum validation success then minimum validation time; each success-floor metric: minimum conditional validation median then higher validation success; exact ties: numeric parameters then arm ID'
 result['numeric_tie_audit']={'initial_selection_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                              'validation_summary_sha256':hashlib.sha256((ROOT/'validation/summary.csv').read_bytes()).hexdigest(),
                              'differences':differences,'final_results_used':False,
                              'note':'Runner initially used arm ID rather than numeric parameters for exact ties; corrected before tuned final launch.'}
 shutil.copyfile(path,ROOT/'selection_before_numeric_tie_audit.json')
 atomic_write_json(path,result)
 print(json.dumps({'numeric_tie_changes':differences,'final_arm_ids':result['final_arm_ids']},ensure_ascii=False))


if __name__=='__main__':main()
