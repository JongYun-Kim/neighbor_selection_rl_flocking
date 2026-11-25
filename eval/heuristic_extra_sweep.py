"""Validation-grid search for five supplemental local ACS selectors.

Runs the original environment and stores compact, independently rejudgeable
time series per episode. Held-out runs use 1500..1999, while parameter choice
uses only 1000..1099. Default final trajectories are reused only after the
separate 3,000-episode default study passes its raw-data integrity audit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import pandas as pd

from eval.artifacts import atomic_save_npz, atomic_write_json
from eval.heuristic_policies import _parameters
from eval.heuristics import _run_one, _plain_json, _source_identity, load_config
from eval.heuristic_study_analysis import METRICS, REQUIRED, summarize, paired_vs_fc
from eval.protocol import C2_EVAL_ID, judge_episode

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'artifacts/heuristic_study_20261103'
OUT=STUDY/'extra_five_parameter_sweep_20261105'
DEFAULT_STUDY=STUDY/'extra_five_nominal_20261105'
CONFIG=ROOT/'eval/heuristic_configs/manuscript_nominal.json'


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()


def grid():
 specs=[]
 def add(arm,policy,params):
  specs.append({'arm_id':arm,'policy':policy,'parameters':_parameters(policy,params)})
 for k in (12,19):
  for radius in (60,120,190):add(f'mti_k{k}_r{radius}','mti',{'k':k,'radius_m':float(radius)})
 for window in (1,10):add(f'active_w{window}','active_search',{'time_window':window})
 for k in (7,12,19):
  for threshold in (1,100,350):add(f'mst_k{k}_c{threshold}','motion_salience',{'k_neighbors':k,'motion_salience_threshold':float(threshold)})
 for label,theta in (('minus60',-math.pi/3),('zero',0.0),('plus60',math.pi/3)):
  add(f'gaze_{label}','gazing_preference',{'theta_g':theta})
 for label,alpha in (('0p5',.5),('1p0',1.0),('2p0',2.0)):
  add(f'visual_a{label}','visual_attention',{'selection_preference':alpha})
 assert len(specs)==23 and len({s['arm_id'] for s in specs})==23
 return specs


def make_plan(out):
 config=load_config(CONFIG)
 signature={'schema_version':'extra-five-sweep-1.0','grid':grid(),
   'validation_seeds':list(range(1000,1100)), 'final_seeds':list(range(1500,2000)),
   'environment':config['environment'],'policy_seed':42,
   'source':_source_identity(config['manuscript_path']), 'script_sha256':sha(__file__),
   'selection_rule':'for each success-floor 0/90/95/100, minimize each successful-run validation median; success-rate winner maximizes validation successes then minimizes validation time; numeric parameter ties then arm ID',
   'floor_rule':'observed successes in 100 validation episodes; floor 0 requires at least one success for a cost median',
   'uncertainty':'small fixed multidimensional grid; not globally optimal; final 1500..1999 historically used; default final outcomes partially observed before grid was declared',
   'policy_scope':'local ACS selection adaptations; MST/visual are corrected local variants, not certified reproductions of full original controllers'}
 path=out/'plan.json'
 if path.exists():
  result=json.loads(path.read_text())
  if result['signature']!=signature:raise ValueError('Frozen sweep plan/source differs')
  return result
 out.mkdir(parents=True,exist_ok=True)
 fingerprint=hashlib.sha256(json.dumps(signature,sort_keys=True,allow_nan=False).encode()).hexdigest()
 result={'signature':signature,'plan_sha256':fingerprint,'created_unix':time.time()}
 atomic_write_json(path,result);return result


def worker(job):
 arm,policy,params=job['arm_id'],job['policy'],job['parameters']
 directory=Path(job['out'])/job['split']/'arms'/arm
 row_path=directory/f"seed_{job['seed']:06d}.json"
 series_path=directory/f"seed_{job['seed']:06d}.npz"
 if row_path.exists() and series_path.exists():
  wrapper=json.loads(row_path.read_text())
  if wrapper['plan_sha256']!=job['plan_sha256'] or wrapper['series_sha256']!=sha(series_path):
   raise ValueError('cached compact trajectory identity/hash mismatch')
  return wrapper['row']
 raw=Path(job['out'])/'temporary_raw'/job['split']/arm/f"seed_{job['seed']:06d}.npz"
 raw.parent.mkdir(parents=True,exist_ok=True)
 if raw.exists():raw.unlink()  # leftover created by this sweep before an interrupted compact write
 original={'policy':policy,'seed':job['seed'],'path':str(raw),'resume':False,
  'fingerprint':job['plan_sha256'],'environment':job['environment'],
  'policy_seed':42,'parameters':params,'run_kind':'full_horizon'}
 result=_run_one(original)
 if 'error' in result:raise RuntimeError(json.dumps(result['error']))
 row=result['row']
 with np.load(raw,allow_pickle=False) as source:
  meta=json.loads(str(source['meta']))
  if meta['effective_policy']['parameters']!=params:raise ValueError('resolved parameter mismatch')
  controls=source['control_inputs'].astype(np.float64)
  payload={key:source[key] for key in ('phi','s_ent','n_comp_r0','reward')}
  payload.update(initial_state=source['agent_states'][0],
                 mean_abs_u=np.abs(controls).mean(axis=1),
                 mean_square_u=np.square(controls).mean(axis=1),
                 meta=np.asarray(json.dumps(meta,sort_keys=True)))
 judge=judge_episode(C2_EVAL_ID,payload['phi'],payload['s_ent'],payload['n_comp_r0'],payload['reward'])
 if judge['success']!=row['success'] or judge['t_fire']!=row['t_onset_step'] or judge['t_detect']!=row['t_detect_step']:
  raise ValueError('compact trajectory does not rejudge to original outcome')
 if row['success']:
  stop=row['t_onset_step']
  if not np.isclose(1.5*payload['mean_abs_u'][:stop].sum(),row['E1'],rtol=1e-12,atol=1e-12):raise ValueError('E1 mismatch')
  if not np.isclose(.1*payload['mean_square_u'][:stop].sum(),row['E2'],rtol=1e-12,atol=1e-12):raise ValueError('E2 mismatch')
 if hashlib.sha256(payload['initial_state'].tobytes()).hexdigest()!=row['initial_state_sha256']:
  raise ValueError('initial hash mismatch')
 row.update(arm_id=arm,parameters_json=json.dumps(params,sort_keys=True,separators=(',',':')),
            split=job['split'])
 atomic_save_npz(series_path,payload)
 atomic_write_json(row_path,{'plan_sha256':job['plan_sha256'],'series_sha256':sha(series_path),'row':_plain_json(row)})
 raw.unlink()  # only our temporary full record; compact data and metadata are safely stored
 return _plain_json(row)


def evaluate(specs,seeds,split,plan,workers):
 jobs=[{'arm_id':s['arm_id'],'policy':s['policy'],'parameters':s['parameters'],
        'seed':seed,'split':split,'out':str(OUT),'plan_sha256':plan['plan_sha256'],
        'environment':plan['signature']['environment']} for seed in seeds for s in specs]
 result=[]
 with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
  futures=[pool.submit(worker,job) for job in jobs]
  for i,future in enumerate(as_completed(futures),1):
   row=future.result(); result.append(row)
   if i%25==0 or i==len(jobs):print(f'{split} {i}/{len(jobs)} {row["arm_id"]} seed={row["seed"]}',flush=True)
 return result


def freeze(summary,plan):
 families={};selected=set()
 defaults={s['policy']:s['arm_id'] for s in plan['signature']['grid']
           if s['parameters']==_parameters(s['policy'],{})}
 assert set(defaults)=={'mti','active_search','motion_salience','gazing_preference','visual_attention'}
 for policy,group in summary.groupby('policy',sort=True):
  maximum=int(group.n_success.max()); eligible=group[group.n_success==maximum]
  # When all fail, retain the preset default as a representative, not an efficiency optimum.
  if maximum==0: success=defaults[policy]
  else:
   success=eligible.sort_values(['tc_seconds_median','arm_id']).iloc[0].arm_id
  family={'max_success':maximum,'success':success,'default':defaults[policy],'floors':{}}
  selected.update((success,defaults[policy]))
  for floor in (0,90,95,100):
   candidates=group[(group.n_success>=floor)&(group.n_success>0)]
   values={}
   for metric in METRICS:
    valid=candidates.dropna(subset=[metric+'_median']).sort_values([metric+'_median','n_success','arm_id'],ascending=[True,False,True])
    arm=None if valid.empty else valid.iloc[0].arm_id
    values[metric]=arm
    if arm:selected.add(arm)
   family['floors'][str(floor)]=values
  families[policy]=family
 result={'schema_version':'extra-five-selection-1.0','plan_sha256':plan['plan_sha256'],
         'selection_split':'validation','selected_before_final':True,
         'selected_unix':time.time(),'families':families,'final_arm_ids':sorted(selected),
         'selection_rule':plan['signature']['selection_rule'],
         'note':'Only the declared grid was searched; not a global optimum. No efficiency optimum is defined for a family/floor without a validation success.'}
 return result


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('phase',choices=['plan','pilot','validation','final'])
 parser.add_argument('--workers',type=int,default=8)
 args=parser.parse_args()
 if args.workers<1:raise ValueError('workers must be positive')
 plan=make_plan(OUT);specs=plan['signature']['grid'];by_id={x['arm_id']:x for x in specs}
 if args.phase=='plan':print(json.dumps(plan,ensure_ascii=False));return
 if args.phase=='pilot':
  selected=[by_id[x] for x in ('mti_k12_r60','active_w10','mst_k7_c1','gaze_plus60','visual_a1p0')]
  data=evaluate(selected,[1000],'pilot',plan,args.workers)
  print('pilot completed:',len(data),flush=True);return
 if args.phase=='validation':
  records=evaluate(specs,plan['signature']['validation_seeds'],'validation',plan,args.workers)
  frame=pd.DataFrame(records); summary=summarize(frame)
  reference=pd.read_csv(STUDY/'validation/episodes.csv',low_memory=False)
  ref=reference[reference.arm_id=='fc'].set_index('seed')
  for seed,g in frame.groupby('seed'):
   if g.initial_state_sha256.nunique()!=1 or g.initial_state_sha256.iloc[0]!=ref.loc[seed,'initial_state_sha256']:
    raise ValueError(f'validation initial pairing differs at {seed}')
  frame.to_csv(OUT/'validation/episodes.csv',index=False);summary.to_csv(OUT/'validation/summary.csv',index=False)
  selection=freeze(summary,plan);path=OUT/'frozen_selection.json'
  if path.exists():raise FileExistsError('Selection already frozen; do not overwrite after final evaluation')
  atomic_write_json(path,selection);print('selected arms:',selection['final_arm_ids'],flush=True);return
 selection_path=OUT/'frozen_selection.json'
 selection=json.loads(selection_path.read_text())
 if selection['plan_sha256']!=plan['plan_sha256']:raise ValueError('selection plan mismatch')
 default_proof=json.loads((DEFAULT_STUDY/'RESULTS_INTEGRITY.json').read_text())
 if not default_proof.get('all_checks_passed') or default_proof.get('raw_episodes_rejudged')!=3000:
  raise ValueError('default study must be fully verified before reuse')
 chosen=[by_id[x] for x in selection['final_arm_ids']]
 default_by_policy={f['default']:policy for policy,f in selection['families'].items()}
 rerun=[s for s in chosen if s['arm_id'] not in default_by_policy]
 print('selected',len(chosen),'arms; new 500-run arms',len(rerun),'reused default arms',len(default_by_policy),flush=True)
 started=time.time();selection_sha=sha(selection_path)
 atomic_write_json(OUT/'final_launch.json',{'selection_sha256':selection_sha,'started_unix':started,
   'new_arms':[s['arm_id'] for s in rerun],'default_source':str(DEFAULT_STUDY),
   'default_proof_sha256':sha(DEFAULT_STUDY/'RESULTS_INTEGRITY.json')})
 records=evaluate(rerun,plan['signature']['final_seeds'],'final',plan,args.workers) if rerun else []
 original=pd.read_csv(DEFAULT_STUDY/'episodes.csv')
 for arm,policy in default_by_policy.items():
  spec=by_id[arm];subset=original[original.policy==policy]
  if len(subset)!=500:raise ValueError('default reuse incomplete')
  for row in subset.to_dict('records'):
   row.update(arm_id=arm,parameters_json=json.dumps(spec['parameters'],sort_keys=True,separators=(',',':')),
              split='final',computed_from='verified_default_study')
   records.append(row)
 prior=pd.read_csv(STUDY/'final/episodes.csv',low_memory=False)
 fc=prior[prior.arm_id=='fc'].copy()
 fields=list(REQUIRED)+['criterion_id','proximity_rule','run_kind','steps_done','implementation_id','status']
 frame=pd.concat([pd.DataFrame(records)[fields],fc[fields]],ignore_index=True)
 summary=summarize(frame);pairs=paired_vs_fc(frame)
 target=OUT/'final';target.mkdir(parents=True,exist_ok=True)
 frame.to_csv(target/'episodes.csv',index=False);summary.to_csv(target/'summary.csv',index=False);pairs.to_csv(target/'paired_vs_fc.csv',index=False)
 if sha(selection_path)!=selection_sha:raise ValueError('selection changed during final evaluation')
 atomic_write_json(target/'completion.json',{'state':'completed','plan_sha256':plan['plan_sha256'],
  'selection_sha256':selection_sha,'selected_before_final':selection['selected_unix']<=started,
  'completed_unix':time.time(),'episodes':len(frame),'summary_sha256':sha(target/'summary.csv'),
  'selected_arms':selection['final_arm_ids'],'new_arms':[s['arm_id'] for s in rerun],
  'default_source':str(DEFAULT_STUDY),'default_source_reused':True})
 print('final completed:',len(frame),'rows',flush=True)


if __name__=='__main__':main()
