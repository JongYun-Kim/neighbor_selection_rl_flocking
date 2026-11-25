"""Audit supplemental parameter selections and rejudge compact trajectories."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from eval.heuristic_study_analysis import METRICS, _parameter_order
from eval.protocol import C2_EVAL_ID, judge_episode


ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'artifacts/heuristic_study_20261103'
OUT=STUDY/'extra_five_parameter_sweep_20261105'
DEFAULT=STUDY/'extra_five_nominal_20261105'


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()


def same(a,b):
 if pd.isna(a) and pd.isna(b):return True
 return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)


def replay(out, split, row, plan, references):
 arm,seed=row['arm_id'],int(row['seed'])
 parent=out/split/'arms'/arm
 record=parent/f'seed_{seed:06d}.json'; series=parent/f'seed_{seed:06d}.npz'
 envelope=json.loads(record.read_text())
 if envelope['plan_sha256']!=plan['plan_sha256'] or envelope['series_sha256']!=sha(series):
  raise ValueError(f'Compact trajectory identity or hash differs: {split} {arm} {seed}')
 saved=envelope['row']
 for key in ('seed','policy','arm_id','parameters_json','initial_state_sha256','success','t_onset_step','t_detect_step'):
  if saved[key]!=row[key]:raise ValueError(f'Saved row differs: {split} {arm} {seed} {key}')
 for key in METRICS:
  if not same(saved[key],row[key]):raise ValueError(f'Saved metric differs: {split} {arm} {seed} {key}')
 with np.load(series,allow_pickle=False) as data:
  meta=json.loads(str(data['meta']))
  expected_policy_seed=int(np.random.SeedSequence([42,seed]).generate_state(1)[0])
  if (meta['run_fingerprint']!=plan['plan_sha256'] or meta['seed']!=seed
      or meta['policy']!=row['policy'] or meta['steps_done']!=6000
      or int(meta['policy_rng_seed'])!=expected_policy_seed
      or int(row['policy_rng_seed'])!=expected_policy_seed
      or meta['effective_policy']['parameters']!=json.loads(row['parameters_json'])):
   raise ValueError(f'Compact metadata differs: {split} {arm} {seed}')
  initial=hashlib.sha256(data['initial_state'].tobytes()).hexdigest()
  if initial!=row['initial_state_sha256'] or initial!=references.loc[seed,'initial_state_sha256']:
   raise ValueError(f'Initial state differs: {split} {arm} {seed}')
  rec={name:data[name] for name in ('phi','s_ent','n_comp_r0','reward','mean_abs_u','mean_square_u')}
 judged=judge_episode(C2_EVAL_ID,rec['phi'],rec['s_ent'],rec['n_comp_r0'],rec['reward'])
 if (int(judged['success'])!=int(row['success']) or int(judged['t_fire'])!=int(row['t_onset_step'])
     or int(judged['t_detect'])!=int(row['t_detect_step'])):
  raise ValueError(f'Compact rejudgment differs: {split} {arm} {seed}')
 if row['success']:
  stop=int(row['t_onset_step'])
  if not same(.1*stop,row['tc_seconds']):raise ValueError(f'Convergence time differs: {split} {arm} {seed}')
  if not same(1.5*rec['mean_abs_u'][:stop].sum(),row['E1']) or not same(.1*rec['mean_square_u'][:stop].sum(),row['E2']):
   raise ValueError(f'Compact cost differs: {split} {arm} {seed}')


def check_summary(frame,summary,split):
 if frame.duplicated(['arm_id','seed']).any():raise ValueError(f'duplicate {split} episode')
 for arm,g in frame.groupby('arm_id'):
  expected_seeds=range(1000,1100) if split=='validation' else range(1500,2000)
  if set(g.seed)!=set(expected_seeds):raise ValueError(f'Incomplete {split} arm {arm}')
  row=summary.loc[arm];good=g[g.success==1]
  if int(row.n_runs)!=len(g) or int(row.n_success)!=len(good):raise ValueError(f'Summary count differs: {arm}')
  if int(row.n_failure)!=len(g)-len(good):raise ValueError(f'Summary failure count differs: {arm}')
  if not same(row.success_rate,len(good)/len(g)):raise ValueError(f'Success rate differs: {arm}')
  p=len(good)/len(g); z=1.96; den=1+z*z/len(g)
  center=(p+z*z/(2*len(g)))/den
  half=z*math.sqrt(p*(1-p)/len(g)+z*z/(4*len(g)*len(g)))/den
  if not same(row.success_wilson95_low,max(0,center-half)) or not same(row.success_wilson95_high,min(1,center+half)):
   raise ValueError(f'Wilson interval differs: {arm}')
  for metric in METRICS:
   for label,q in (('q25',.25),('median',.5),('q75',.75)):
    expected=float(good[metric].quantile(q)) if len(good) else np.nan
    if not same(expected,row[metric+'_'+label]):raise ValueError(f'Summary cost differs: {arm} {metric}')
  if not g.loc[g.success==0,list(METRICS)].isna().all().all():raise ValueError('Failed costs cannot be assigned')


def check_selection(summary,selection):
 arms=set()
 for policy,group in summary.groupby('policy'):
  family=selection['families'][policy];maximum=int(group.n_success.max())
  if family['max_success']!=maximum:raise ValueError('Maximum validation success differs')
  eligible=group[group.n_success==maximum].reset_index().to_dict('records')
  success=min(eligible,key=lambda r:(r['tc_seconds_median'],_parameter_order(r['parameters_json']),r['arm_id']))['arm_id'] if maximum else family['default']
  if family['success']!=success:raise ValueError('Success selection differs')
  arms.update((success,family['default']))
  for floor in (0,90,95,100):
   candidates=group[(group.n_success>=floor)&(group.n_success>0)].reset_index().to_dict('records')
   for metric in METRICS:
    valid=[x for x in candidates if math.isfinite(float(x[metric+'_median']))]
    expected=min(valid,key=lambda x:(x[metric+'_median'],-int(x['n_success']),_parameter_order(x['parameters_json']),x['arm_id']))['arm_id'] if valid else None
    if family['floors'][str(floor)][metric]!=expected:raise ValueError('Metric selection differs')
    if expected:arms.add(expected)
 if sorted(arms)!=selection['final_arm_ids']:raise ValueError('Final selection set differs')


def check_mst_degeneracy():
 """Compare every saved final series with the previously evaluated reference."""
 keys=('phi','s_ent','n_comp_r0','reward','mean_abs_u','mean_square_u')
 pairs=(('mst_k12_c350','nearest_12'),('mst_k19_c350','fc'))
 for arm,reference in pairs:
  with np.load(STUDY/'final/series'/f'{reference}.npz',allow_pickle=False) as old:
   seeds=old['seeds']; series={key:old[key] for key in keys}
  if not np.array_equal(seeds,np.arange(1500,2000)):
   raise ValueError(f'Comparison reference seeds differ: {reference}')
  for i,seed in enumerate(seeds):
   with np.load(OUT/'final/arms'/arm/f'seed_{int(seed):06d}.npz',allow_pickle=False) as new:
    for key in keys:
     if not np.array_equal(new[key],series[key][i],equal_nan=True):
      raise ValueError(f'MST reference mismatch: {arm} {seed} {key}')


def main():
 plan=json.loads((OUT/'plan.json').read_text());signature=plan['signature']
 if sha(ROOT/'eval/heuristic_extra_sweep.py')!=signature['script_sha256']:raise ValueError('sweep script hash differs')
 for name,expected in signature['source']['code_sha256'].items():
  if sha(ROOT/name)!=expected:raise ValueError(f'Frozen source differs: {name}')
 if sha(signature['source']['manuscript_path'])!=signature['source']['manuscript_sha256']:raise ValueError('Manuscript changed')
 selection=json.loads((OUT/'frozen_selection.json').read_text()); launch=json.loads((OUT/'final_launch.json').read_text());completion=json.loads((OUT/'final/completion.json').read_text())
 selection_sha=sha(OUT/'frozen_selection.json')
 if (selection_sha!=launch['selection_sha256'] or selection_sha!=completion['selection_sha256']
     or plan['plan_sha256']!=selection['plan_sha256'] or plan['plan_sha256']!=completion['plan_sha256']
     or not completion['selected_before_final'] or selection['selected_unix']>launch['started_unix']):
  raise ValueError('Selection chronology or hash mismatch')
 first_launch_path=OUT/'final_launch_first.json'
 if first_launch_path.exists():
  first_launch=json.loads(first_launch_path.read_text())
  if (first_launch['selection_sha256']!=selection_sha
      or first_launch['default_proof_sha256']!=launch['default_proof_sha256']
      or first_launch['new_arms']!=launch['new_arms']
      or not selection['selected_unix']<=first_launch['started_unix']<=launch['started_unix']):
   raise ValueError('First launch chronology or hash mismatch')
 if sha(OUT/'final/summary.csv')!=completion['summary_sha256']:raise ValueError('Final summary hash differs')
 proof=json.loads((DEFAULT/'RESULTS_INTEGRITY.json').read_text())
 if not proof.get('all_checks_passed') or sha(DEFAULT/'RESULTS_INTEGRITY.json')!=launch['default_proof_sha256']:
  raise ValueError('Default study proof differs')
 val=pd.read_csv(OUT/'validation/episodes.csv'); val_summary=pd.read_csv(OUT/'validation/summary.csv').set_index('arm_id')
 final=pd.read_csv(OUT/'final/episodes.csv'); final_summary=pd.read_csv(OUT/'final/summary.csv').set_index('arm_id')
 if len(val)!=2300 or val.arm_id.nunique()!=23:raise ValueError('Validation is incomplete')
 if set(final.arm_id)!=(set(selection['final_arm_ids'])|{'fc'}):raise ValueError('Final arm set mismatch')
 check_summary(val,val_summary,'validation');check_summary(final,final_summary,'final');check_selection(val_summary,selection)
 prior_val=pd.read_csv(STUDY/'validation/episodes.csv',low_memory=False); prior_val=prior_val[prior_val.arm_id=='fc'].set_index('seed')
 prior_final=pd.read_csv(STUDY/'final/episodes.csv',low_memory=False);prior_final=prior_final[prior_final.arm_id=='fc'].set_index('seed')
 base=pd.read_csv(DEFAULT/'episodes.csv').set_index(['policy','seed'])
 default_ids={fam['default']:policy for policy,fam in selection['families'].items()}
 count=0
 for _,row in val.iterrows():
  replay(OUT,'validation',row,plan,prior_val);count+=1
  if count%500==0:print(f'replayed {count} compact episodes',flush=True)
 for _,row in final.iterrows():
  arm,policy,seed=row['arm_id'],row['policy'],int(row['seed'])
  reference=prior_final.loc[seed]
  if row['initial_state_sha256']!=reference['initial_state_sha256']:raise ValueError('Final pairing differs')
  if arm=='fc':source=reference
  elif arm in default_ids:source=base.loc[(default_ids[arm],seed)]
  else:
   replay(OUT,'final',row,plan,prior_final);count+=1
   if count%500==0:print(f'replayed {count} compact episodes',flush=True)
   continue
  for key in ('success','t_onset_step','t_detect_step',*METRICS):
   if not same(row[key],source[key]):raise ValueError(f'Reused trajectory differs: {arm} {seed} {key}')
 check_mst_degeneracy()
 result={'all_checks_passed':True,'plan_sha256':plan['plan_sha256'],'selection_sha256':selection_sha,
         'selected_before_tuned_final':True,'validation_arms':23,'validation_episodes':len(val),
         'final_arms_excluding_fc':len(selection['final_arm_ids']), 'final_episode_rows':len(final),
         'compact_episodes_replayed':count,'default_study_already_verified':True,
         'source_hashes_match':True,'numeric_ties_checked':True,'paired_initial_states_match':True,
         'mst_k12_c350_matches_nearest_12_series':500,'mst_k19_c350_matches_fc_series':500,
         'selection_rule':selection['selection_rule'],'summary_sha256':sha(OUT/'final/summary.csv'),
         'validation_summary_sha256':sha(OUT/'validation/summary.csv'),
         'scope':'23 declared parameter settings at N=20; final seeds previously used historically; default outcomes partially observed before grid plan. Original-controller fidelity not claimed.'}
 (OUT/'RESULTS_INTEGRITY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
