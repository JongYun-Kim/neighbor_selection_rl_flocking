"""Frozen wider search of unchanged attention rules, with audited cache reuse."""
import argparse, hashlib, json, math, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
from eval.artifacts import atomic_save_npz, atomic_write_json
from eval.heuristic_policies import _parameters
from eval.heuristic_sweep_engine import run_batch, initial_state
from eval.heuristic_study_analysis import summarize, METRICS, _parameter_order
from eval.heuristic_extra_sweep import sha, grid as old_grid
from eval.protocol import judge_episode, C2_EVAL_ID

STUDY=Path(__file__).resolve().parents[1]/'artifacts/heuristic_study_20261103'
OLD=STUDY/'extra_five_parameter_sweep_20261105'
OUT=STUDY/'attention_expansion_20261111'

def grid():
    specs=old_grid();seen={(s['policy'],json.dumps(s['parameters'],sort_keys=True)) for s in specs}
    def add(policy,params):
        p=_parameters(policy,params);key=(policy,json.dumps(p,sort_keys=True))
        if key in seen:return
        seen.add(key);specs.append(dict(arm_id='wide_'+policy+'_'+hashlib.sha256(key[1].encode()).hexdigest()[:10],policy=policy,parameters=p))
    for k in (3,7,12,19):
        for c in (0,1,10,50,100,200,350):add('motion_salience',dict(k_neighbors=k,motion_salience_threshold=c))
    for tau in (.1,.5,2.,5.):
        for k in (7,12):
            for c in (1,10,100):add('motion_salience',dict(k_neighbors=k,motion_salience_threshold=c,time_interval=tau))
    for v in (.05,1.,5.,15.):
        for k in (7,12):
            for c in (1,50):add('motion_salience',dict(k_neighbors=k,motion_salience_threshold=c,velocity_diff_threshold=v))
    for theta in (-90,-60,-30,0,30,60,90):
        for lam in (.25,1.,3.,5.,8.):add('gazing_preference',dict(theta_g=theta*math.pi/180,lambda_coef=lam))
    for a in (.1,.25,.5,1.,2.,4.,8.):
        for radius in (.1,1.,5.):add('visual_attention',dict(selection_preference=a,robot_radius_m=radius))
    return specs

def plan():
    OUT.mkdir(exist_ok=True)
    data=dict(grid=grid(),validation_seeds=list(range(1000,1100)),final_seeds=list(range(1500,2000)),
      active_search_equivalence={'time_window':[2,5,10,20,50,100],'effective_lag_steps':1,'source':'legacy/baselines_extra.py _select_neighbor_with_alignment uses observation_history[-2]','time_window_1':'random selection'},
      environment=dict(n_agents=20,initial_position_bound=250.,max_steps=6000),policy_seed=42,
      criterion=dict(id=C2_EVAL_ID,dt=.1,alignment_samples=50,stability_samples=100),
      sources={p:sha(Path(__file__).resolve().parents[1]/p) for p in ('eval/heuristic_attention_batch.py','eval/heuristic_sweep_engine.py','eval/heuristic_policies.py','legacy/baselines_extra.py','eval/heuristic_attention_expansion.py')},
      reused_validation_sha256=sha(OLD/'validation/episodes.csv'),
      caveat='Adaptive expansion after prior outcomes; historical final seeds reused. Not a fresh blinded test. No policy/controller change.',
      selection_rule='success: maximize count then minimize tc; floors 0/90/95/100: minimize successful median then maximize success count; ties numeric parameter order then arm ID')
    path=OUT/'plan.json'
    if path.exists():
        previous=json.loads(path.read_text())
        key='eval/heuristic_attention_expansion.py'
        if previous['sources'][key]!=data['sources'][key]:
            assert sha(OUT/'frozen_runner.py')==previous['sources'][key]
            atomic_write_json(OUT/'runner_aggregation_repair.json',dict(original_sha256=previous['sources'][key],current_sha256=data['sources'][key],reason='Populate nominal environment columns missing from audited reused CSV rows; no simulation/selection change'))
            data['sources'][key]=previous['sources'][key]
    fingerprint=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    if path.exists():
        old=json.loads(path.read_text());assert old['plan_sha256']==fingerprint;return old
    data.update(plan_sha256=fingerprint,created_unix=time.time());atomic_write_json(path,data);return data

def work(job):
    spec,seeds,split,fingerprint=job
    path=OUT/split/'chunks'/f"{spec['arm_id']}_{seeds[0]}.npz";record=path.with_suffix('.json')
    if record.exists():
        data=json.loads(record.read_text());assert data['plan_sha256']==fingerprint and data['sha256']==sha(path)
        return data['rows']
    rows=run_batch([spec],seeds,return_series=True,batch_size=len(seeds))
    series={};clean=[]
    for row in rows:
        rec=row.pop('_series');seed=row['seed'];p=row.pop('parameters')
        for key,value in rec.items():series[f'{seed}_{key}']=value
        # Independently rejudge and recompute the stored cumulative effort.
        judge=judge_episode(C2_EVAL_ID,rec['phi'],rec['s_ent'],rec['n_comp_r0'],rec['reward'])
        assert judge['t_fire']==row['t_onset_step'] and judge['t_detect']==row['t_detect_step']
        if row['success']:
            t=row['t_onset_step'];assert np.isclose(row['E1'],1.5*rec['mean_abs_u'][:t].sum(),rtol=0,atol=1e-12)
            assert np.isclose(row['E2'],.1*rec['mean_square_u'][:t].sum(),rtol=0,atol=1e-12)
        row.update(parameters_json=json.dumps(p,sort_keys=True,separators=(',',':')),split=split,run_kind='full_horizon')
        clean.append({k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()})
    atomic_save_npz(path,series);atomic_write_json(record,dict(plan_sha256=fingerprint,sha256=sha(path),rows=clean))
    return clean

def evaluate(specs,seeds,split,pl,workers):
    jobs=[(s,seeds[i:i+25],split,pl['plan_sha256']) for s in specs for i in range(0,len(seeds),25)]
    rows=[];start=time.time()
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(work,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            rows.extend(f.result())
            atomic_write_json(OUT/'progress.json',dict(phase=split,completed_chunks=i,total_chunks=len(jobs),elapsed_seconds=time.time()-start,updated_unix=time.time()))
            if i%10==0 or i==len(jobs):print(split,i,'/',len(jobs),'seconds',round(time.time()-start),flush=True)
    return pd.DataFrame(rows)

def freeze(summary,pl):
    families={};selected=set()
    defaults={s['policy']:s['arm_id'] for s in pl['grid'] if s['parameters']==_parameters(s['policy'],{})}
    for policy,g in summary.groupby('policy'):
        records=g.to_dict('records');maximum=int(g.n_success.max())
        success=min([r for r in records if r['n_success']==maximum],key=lambda r:(r['tc_seconds_median'],_parameter_order(r['parameters_json']),r['arm_id']))['arm_id'] if maximum else defaults[policy]
        family=dict(max_success=maximum,success=success,default=defaults[policy],floors={})
        selected.update((success,defaults[policy]))
        for floor in (0,90,95,100):
            eligible=[r for r in records if r['n_success']>=floor and r['n_success']>0]
            family['floors'][str(floor)]={}
            for metric in METRICS:
                arm=min(eligible,key=lambda r:(r[metric+'_median'],-r['n_success'],_parameter_order(r['parameters_json']),r['arm_id']))['arm_id'] if eligible else None
                family['floors'][str(floor)][metric]=arm
                if arm:selected.add(arm)
        families[policy]=family
    return dict(families=families,final_arm_ids=sorted(selected),selected_unix=time.time(),plan_sha256=pl['plan_sha256'])

def validate(frame,n,split):
    assert not frame.duplicated(['arm_id','seed']).any()
    assert set(frame.groupby('arm_id').size())=={n}
    expected=set(range(1000,1100) if split=='validation' else range(1500,2000))
    for arm,g in frame.groupby('arm_id'):assert set(g.seed)==expected
    for seed,g in frame.groupby('seed'):
        assert g.initial_state_sha256.nunique()==1
        assert g.initial_state_sha256.iloc[0]==hashlib.sha256(initial_state(int(seed)).tobytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=12);ap.add_argument('--plan-only',action='store_true');args=ap.parse_args()
    pl=plan();print('planned',len(pl['grid']),'arms',flush=True)
    if args.plan_only:return
    old=pd.read_csv(OLD/'validation/episodes.csv');old['n_agents']=20;old_ids=set(old.arm_id)
    fresh=[s for s in pl['grid'] if s['arm_id'] not in old_ids]
    val=pd.concat([old,evaluate(fresh,pl['validation_seeds'],'validation',pl,args.workers)],ignore_index=True)
    validate(val,100,'validation');summary=summarize(val)
    val.to_csv(OUT/'validation/episodes.csv',index=False);summary.to_csv(OUT/'validation/summary.csv',index=False)
    selection=freeze(summary,pl);path=OUT/'frozen_selection.json'
    if path.exists():
        prior=json.loads(path.read_text());assert prior['families']==selection['families'];selection=prior
    else:atomic_write_json(path,selection)
    original=pd.read_csv(OLD/'final/episodes.csv');original['n_agents']=20;existing=set(original.arm_id)
    chosen=[s for s in pl['grid'] if s['arm_id'] in selection['final_arm_ids']]
    reuse=original[original.arm_id.isin(selection['final_arm_ids']+['fc'])]
    fresh=[s for s in chosen if s['arm_id'] not in existing]
    print('final fresh arms',len(fresh),'reused',reuse.arm_id.nunique(),flush=True)
    launch=OUT/'final_launch.json'
    if not launch.exists():atomic_write_json(launch,dict(started_unix=time.time(),selection_sha256=sha(path)))
    final=pd.concat([reuse,evaluate(fresh,pl['final_seeds'],'final',pl,args.workers)],ignore_index=True)
    validate(final,500,'final');fs=summarize(final)
    final.to_csv(OUT/'final/episodes.csv',index=False);fs.to_csv(OUT/'final/summary.csv',index=False)
    proof=dict(all_checks_passed=True,validation_episodes=len(val),final_episodes=len(final),grid_arms=len(pl['grid']),
      new_validation_episodes=len(fresh)*0+len(val)-len(old),selected_arms=selection['final_arm_ids'],
      plan_sha256=pl['plan_sha256'],selection_sha256=sha(path),
      validation_summary_sha256=sha(OUT/'validation/summary.csv'),summary_sha256=sha(OUT/'final/summary.csv'),
      validation_episodes_sha256=sha(OUT/'validation/episodes.csv'),final_episodes_sha256=sha(OUT/'final/episodes.csv'),
      completed_unix=time.time(),all_initial_hashes_paired=True,compact_new_trajectories_rejudged=True,
      original_validation_source_sha256=sha(OLD/'validation/episodes.csv'),original_final_source_sha256=sha(OLD/'final/episodes.csv'))
    atomic_write_json(OUT/'RESULTS_INTEGRITY.json',proof);print('COMPLETE',proof,flush=True)
if __name__=='__main__':main()
