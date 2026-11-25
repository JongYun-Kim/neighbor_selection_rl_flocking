"""Select descriptive final-episode exemplars and recover exact choices/trajectories."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
from eval.heuristic_attention_expansion import STUDY,OUT as WIDE
from eval.heuristic_policies import _parameters
from eval.heuristic_sweep_engine import run_batch
from eval.heuristics import _run_one,_plain_json
from eval.artifacts import atomic_write_json,atomic_save_npz
from eval.heuristic_extra_sweep import sha

OUT=STUDY/'trajectory_cases_20261111'
NAMES={'fc':'전체 이웃 FC','random':'무작위','distance':'거리 반경','nearest':'가까운 이웃','farthest':'먼 이웃','highest_degree':'연결 차수','voronoi':'보로노이','mfnn':'방향 구역','mti':'거리·개수 전환','active_search':'방향 변화 이력','motion_salience':'움직임 집중','gazing_preference':'선호 시선','visual_attention':'시각적 주목도'}

def conditions(phi,s,comp):
    # Works on T or T x episode arrays; rolling semantics match protocol.py.
    phi=pd.DataFrame(phi);s=pd.DataFrame(s);comp=pd.DataFrame(comp)
    align=(phi.rolling(50).min()>.98).values
    connect=(comp.rolling(100).max()==1).values
    band=((s.rolling(100).max()-s.rolling(100).min())/s.rolling(100).mean()).values
    return align,connect,band<.05,band

def failure_key(flags):
    missing=[name for name,ok in zip(('정렬','연결','공간 안정'),flags) if not ok]
    return ' · '.join(missing)+' 조건 미도달' if missing else '조건별 도달 · 동시 충족 없음'

def classify_group(g):
    arm=g.arm_id.iloc[0];policy=g.policy.iloc[0];failed=g[g.success==0]
    if failed.empty:return []
    source_arm=g.computed_arm_id.iloc[0] if 'computed_arm_id' in g and isinstance(g.computed_arm_id.iloc[0],str) else arm
    base=STUDY/'final/series'/f'{source_arm}.npz'
    result=[]
    if base.exists():
        with np.load(base,allow_pickle=False) as z:
            indices={int(s):i for i,s in enumerate(z['seeds'])}
            inds=[indices[int(s)] for s in failed.seed]
            flags=conditions(z['phi'][inds].T,z['s_ent'][inds].T,z['n_comp_r0'][inds].T)[:3]
            ever=np.stack([x.any(axis=0) for x in flags],axis=1)
            return [(r,failure_key(f)) for r,f in zip(failed.to_dict('records'),ever)]
    if arm.startswith('wide_'):
        for path in sorted((WIDE/'final/chunks').glob(arm+'_*.npz')):
            with np.load(path,allow_pickle=False) as z:
                for r in failed.to_dict('records'):
                    seed=int(r['seed']);key=f'{seed}_phi'
                    if key not in z:continue
                    flags=conditions(z[key],z[f'{seed}_s_ent'],z[f'{seed}_n_comp_r0'])[:3]
                    result.append((r,failure_key([x.any() for x in flags])))
        assert len(result)==len(failed);return result
    p=json.loads(g.parameters_json.iloc[0])
    if p==_parameters(policy,{}):
        components=pd.read_csv(STUDY/'extra_five_nominal_20261105/criterion_components.csv')
        components=components[components.policy==policy].set_index('seed')
        for r in failed.to_dict('records'):
            c=components.loc[r['seed']];result.append((r,failure_key([bool(c[x]) for x in ('alignment_ever','connectivity_ever','stability_ever')])))
        return result
    for r in failed.to_dict('records'):
        path=STUDY/'extra_five_parameter_sweep_20261105/final/arms'/arm/f"seed_{int(r['seed']):06d}.npz"
        with np.load(path,allow_pickle=False) as z:
            flags=conditions(z['phi'],z['s_ent'],z['n_comp_r0'])[:3]
            result.append((r,failure_key([x.any() for x in flags])))
    return result

def select():
    base=pd.read_csv(STUDY/'final/episodes.csv')
    extra=pd.read_csv(WIDE/'final/episodes.csv')
    frame=pd.concat([base,extra[extra.policy!='fc']],ignore_index=True)
    # Duplicate equivalent parameter/seed rows are not separate descriptive candidates.
    frame=frame.drop_duplicates(['policy','parameters_json','seed'])
    cases=[];coverage={}
    failures={}
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(classify_group,g) for _,g in frame.groupby('arm_id')]
        for future in as_completed(futures):
            for row,key in future.result():failures.setdefault(row['policy'],{}).setdefault(key,[]).append(row)
    for policy,g in frame.groupby('policy',sort=False):
        success=g[g.success==1];chosen={};types=failures.get(policy,{})
        for metric,title in [('tc_seconds','가장 빠른 수렴'),('E2','최소 제어 에너지 E2'),('E1','최소 회전 비용 E1')]:
            if success.empty:continue
            row=success.sort_values([metric,'seed','arm_id']).iloc[0].to_dict();key=(row['arm_id'],int(row['seed']))
            chosen.setdefault(key,dict(row=row,roles=[],failure_type=None))['roles'].append(title)
        for key,group in sorted(types.items()):
            row=min(group,key=lambda r:(int(r['seed']),r['arm_id']));rid=(row['arm_id'],int(row['seed']))
            chosen.setdefault(rid,dict(row=row,roles=[],failure_type=key))['roles'].append('실패: '+key)
        for (arm,seed),item in chosen.items():item['id']=f'{arm}_s{seed}';cases.append(item)
        coverage[policy]=dict(name=NAMES[policy],n_episodes=len(g),n_settings=g.arm_id.nunique(),n_success=len(success),n_failure=len(g)-len(success),failure_types={k:len(v) for k,v in types.items()},n_cases=len(chosen))
    return dict(cases=cases,coverage=coverage,selected_unix=time.time(),source_final_sha256=sha(WIDE/'final/episodes.csv'),selection_rule='Within all displayed final configurations per method: global single-episode min tc/E2/E1; failure types by which rolling criteria never pass; representative lowest seed then arm ID. Descriptive extremes, not typical performance or validation-based parameter selection.')

def recover(item):
    row=item['row'];policy=row['policy'];seed=int(row['seed']);params=json.loads(row['parameters_json'])
    file=OUT/'raw'/f"{item['id']}.npz";public=OUT/'cases'/f"{item['id']}.json"
    if public.exists():return json.loads(public.read_text())
    if policy=='mti':
        result=_run_one(dict(policy=policy,seed=seed,path=str(file),resume=file.exists(),fingerprint='trajectory-exemplars-v1',environment=dict(n_agents=20,initial_position_bound=250.,max_steps=6000),policy_seed=42,parameters=params,run_kind='full_horizon'))
        if 'error' in result:raise RuntimeError(result)
        with np.load(file,allow_pickle=False) as z:rec={k:z[k] for k in ('agent_states','binary_actions','control_inputs','phi','s_ent','n_comp_r0','reward')}
        actual=result['row']
    else:
        actual=run_batch([dict(policy=policy,parameters=params)], [seed],record_states=True)[0]
        rec=actual.pop('_series');atomic_save_npz(file,rec)
    for key in ('success','t_onset_step','t_detect_step'):assert int(actual[key])==int(row[key]),(item['id'],key)
    for key in ('tc_seconds','E1','E2'):
        assert np.isclose(actual[key],row[key],rtol=1e-10,atol=1e-10,equal_nan=True),(item['id'],key,actual[key],row[key])
    # Action at index t maps state[t] to state[t+1]; do not shift edges by one.
    align,conn,stable,band=conditions(rec['phi'],rec['s_ent'],rec['n_comp_r0'])
    if not row['success']:assert failure_key([x.any() for x in (align,conn,stable)])==item['failure_type']
    steps=np.unique(np.r_[np.arange(0,6001,10),[x for x in (int(row['t_onset_step']),int(row['t_detect_step'])) if 0<=x<6000]]).astype(int)
    states=rec['agent_states'][steps]
    actions=rec['binary_actions'][np.minimum(steps,5999)].copy();actions[steps==6000]=0;actions[:,np.arange(20),np.arange(20)]=0
    masks=(actions.astype(np.uint32)*(1<<np.arange(20,dtype=np.uint32))).sum(axis=2)
    data=dict(id=item['id'],policy=policy,name=NAMES[policy],seed=seed,arm=row['arm_id'],parameters=params,roles=item['roles'],failure_type=item['failure_type'],success=int(row['success']),tc=row['tc_seconds'],E1=row['E1'],E2=row['E2'],detect=int(row['t_detect_step'])*.1 if row['success'] else None,
      steps=steps.tolist(),positions=np.round(states[...,:2],3).tolist(),headings=np.round(states[...,4],5).tolist(),neighbors=masks.tolist(),
      phi=np.round(rec['phi'][steps],6).tolist(),components=rec['n_comp_r0'][steps].astype(int).tolist(),band=band[steps,0].tolist(),
      conditions=np.stack([a[steps,0] for a in (align,conn,stable)],axis=1).astype(int).tolist(),
      raw_path=str(file.relative_to(STUDY)),raw_sha256=sha(file),source_metrics_reproduced=True)
    data=_plain_json(data);atomic_write_json(public,data);return data

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args()
    while not (WIDE/'RESULTS_INTEGRITY.json').exists():
        if not args.wait:raise RuntimeError('Wide final results not complete')
        time.sleep(10)
    OUT.mkdir(exist_ok=True);path=OUT/'selection.json'
    selection=json.loads(path.read_text()) if path.exists() else select();atomic_write_json(path,_plain_json(selection))
    print('selected',len(selection['cases']),'episodes',flush=True)
    pending=[item for item in selection['cases'] if not (OUT/'cases'/f"{item['id']}.json").exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(recover_small,item) for item in pending]
            for i,f in enumerate(as_completed(futures),1):print('recovered',i,'/',len(futures),f.result(),flush=True)
    from eval.heuristic_trajectory_finalize import finalize
    finalize(OUT)

def recover_small(item):
    recover(item)
    return item['id']

if __name__=='__main__':main()
