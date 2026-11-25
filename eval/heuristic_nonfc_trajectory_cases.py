"""Replay only the frozen non-FC optima shown in the user's floor-zero comparison."""
import json,time,math
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
from eval import heuristic_trajectory_cases as replay
from eval.heuristic_non_fc_select import equivalent
from eval.heuristic_report_extension import label as extra_label, load_wide, current_nonfc_rows
from eval.artifacts import atomic_write_json
from eval.heuristics import _plain_json
from eval.heuristic_extra_sweep import sha
from eval.heuristic_active_fixed_reference import load_reference, override_selection, ARM as ACTIVE_FIXED_ARM, LABEL as ACTIVE_FIXED_LABEL, FAILURE as ACTIVE_FAILURE, DIRECTORY as ACTIVE_DIRECTORY

STUDY=replay.STUDY
OUT=STUDY/'nonfc_trajectory_cases_20261112'
OLD=STUDY/'trajectory_cases_20261111'
SELECTION=STUDY/'non_fc_optima_20261105/selection.csv'
MTI_DENSE=STUDY/'mti_dense_20261112'
OBJECTIVES={'success':'최종 성공률','tc_seconds':'수렴 시간','E1':'회전 비용 E1','E2':'제어 에너지 E2'}

def parameters_label(policy,p):
    if policy=='active_search':return ACTIVE_FIXED_LABEL
    if policy in ('fc','voronoi'):return '고정 기준'
    if policy=='random':return f"p={p['selection_probability']:g}"
    if policy=='distance':return f"R={p['radius_m']:g}m"
    if policy in ('nearest','farthest'):return f"k={p['k']}"
    if policy=='highest_degree':return f"β={p['beta']}"
    if policy=='mfnn':return f"{p['k']-1}구역 (k={p['k']})"
    return extra_label(policy,p)

def inputs():
    paths=[STUDY/'final/episodes.csv',STUDY/'extra_five_parameter_sweep_20261105/final/episodes.csv',STUDY/'non_fc_optima_20261105/episodes.csv']
    current=load_wide(STUDY)
    if current and current['kind']=='dense_same_axes':paths.append(current['directory']/'final/episodes.csv')
    if current and current.get('mti'):paths.append(current['mti']['directory']/'final/episodes.csv')
    frame=pd.concat([pd.read_csv(p,low_memory=False) for p in paths],ignore_index=True).drop_duplicates(['arm_id','seed'])
    selected=pd.read_csv(SELECTION,keep_default_na=False)
    selected=selected[selected.success_floor_percent==0]
    reference=load_reference(STUDY)
    selected=pd.DataFrame([override_selection(item,reference) for item in current_nonfc_rows(STUDY,selected.to_dict('records'),current)])
    return frame,selected,paths

def classify_current_group(group):
    arm=group.arm_id.iloc[0];policy=group.policy.iloc[0]
    if policy=='mti' and (MTI_DENSE/'final/arms'/arm).exists():
        result=[]
        for row in group[group.success==0].to_dict('records'):
            with np.load(MTI_DENSE/'final/arms'/arm/f"seed_{int(row['seed']):06d}.npz",allow_pickle=False) as z:
                flags=replay.conditions(z['phi'],z['s_ent'],z['n_comp_r0'])[:3]
            result.append((row,replay.failure_key([flag.any() for flag in flags])))
        return result
    proof=STUDY/'attention_dense_20261112/RESULTS_INTEGRITY.json'
    if policy not in ('motion_salience','gazing_preference','visual_attention') or not proof.exists():return replay.classify_group(group)
    if json.loads(group.iloc[0].parameters_json)==replay._parameters(policy,{}):return replay.classify_group(group)
    from eval.heuristic_attention_dense import load_series
    result=[]
    for row in group[group.success==0].to_dict('records'):
        series=load_series(arm,int(row['seed']))
        flags=replay.conditions(series['phi'],series['s_ent'],series['n_comp_r0'])[:3]
        result.append((row,replay.failure_key([flag.any() for flag in flags])))
    return result

def select(policies=None):
    frame,selected,paths=inputs();cases={};views={};coverage={}
    if policies:selected=selected[selected.policy.isin(policies)]
    arms=set(selected.arm_id)-{''}
    if not policies or 'fc' in policies:arms.add('fc')
    failures={}
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as pool:
        jobs={pool.submit(classify_current_group,frame[frame.arm_id==arm]):arm for arm in sorted(arms)}
        for future in as_completed(jobs):
            grouped={}
            for row,typ in future.result():grouped.setdefault(typ,[]).append(row)
            failures[jobs[future]]=grouped
    for policy,name in replay.NAMES.items():
        if policies and policy not in policies:continue
        coverage[policy]={'name':name}
        for objective,title in OBJECTIVES.items():
            cell=None if policy=='fc' else selected[(selected.policy==policy)&(selected.objective==objective)].iloc[0].to_dict()
            arm='fc' if policy=='fc' else cell['arm_id']
            view=dict(policy=policy,objective=objective,title=title,arm=arm or None,success_floor_percent=0,group='all_nonfc',refs=[])
            if policy=='active_search':view['fixed_reference']=True
            if not arm:
                view.update(no_candidate=True,reason='검증 성공 에피소드가 없어 이 지표의 최적 파라미터가 선정되지 않았습니다. 성공률 지표에서 기본 설정의 실패 사례를 볼 수 있습니다.')
                views[f'{policy}:{objective}']=view;continue
            g=frame[frame.arm_id==arm];assert len(g)==500 and set(g.seed)==set(range(1500,2000))
            first=g.iloc[0];assert policy=='fc' or not equivalent(first)
            p=json.loads(first.parameters_json);success=g[g.success==1];metric='tc_seconds' if objective=='success' else objective
            if cell:assert len(success)==int(float(cell['final_n_success']))
            types=failures[arm]
            view.update(no_candidate=False,parameters=p,parameter_label=parameters_label(policy,p),validation_success=100 if policy=='fc' else int(float(cell['validation_n_success'])),n_success=len(success),n_runs=500,
              final_median=None if success.empty else float(success[metric].median()),metric=metric,
              failure_types={typ:len(rs) for typ,rs in types.items()},final_success_rate=len(success)/500)
            def add(row,label,kind,typ=None):
                rid=f"{arm}_s{int(row['seed'])}"
                if not any(r['id']==rid for r in view['refs']):view['refs'].append(dict(id=rid,label=label,kind=kind))
                else:
                    ref=next(r for r in view['refs'] if r['id']==rid);ref['label']+=' / '+label;ref['kind']+='+'+kind
                item=cases.setdefault(rid,dict(id=rid,row=row,roles=[],failure_type=typ))
                if label not in item['roles']:item['roles'].append(label)
            if not success.empty:
                med=float(success[metric].median());ordered=success.assign(median_gap=(success[metric]-med).abs()).sort_values(['median_gap','seed'])
                add(ordered.iloc[0].drop(labels=['median_gap']).to_dict(),'대표 성공 · '+('수렴 시간' if objective=='success' else title)+' 중앙값 근처','median')
                best=success.sort_values([metric,'seed']).iloc[0].to_dict()
                add(best,'이 설정 내 '+('최단 수렴' if metric=='tc_seconds' else '최소 '+title),'minimum')
            for typ,rs in sorted(types.items()):add(min(rs,key=lambda r:int(r['seed'])),'실패 · '+typ,'failure',typ)
            views[f'{policy}:{objective}']=view
    return dict(schema='nonfc-optimum-replay-1',cases=list(cases.values()),coverage=coverage,views=views,scope=dict(group='all_nonfc',floor=0,selection_source=str(SELECTION.relative_to(STUDY))),selection_sha256=sha(SELECTION),sources={str(p.relative_to(STUDY)):sha(p) for p in paths},selected_unix=time.time(),selection_rule='Use frozen floor-zero non-FC optimum for each policy/objective; choose successful episode nearest final conditional median (lower seed tie), within-arm minimum, and one lowest-seed example per failure type. FC kept only as explicit reference. Never pool extrema across arms.')

def apply_fixed_active_reference(selection):
    """Change only Active Search; retain every other original case and cell."""
    reference=load_reference(STUDY)
    folder=STUDY/ACTIVE_DIRECTORY;folder.mkdir(exist_ok=True)
    reference_path=folder/'reference.json'
    atomic_write_json(reference_path,reference)
    if selection.get('active_search_fixed_reference_sha256')==sha(reference_path):return selection
    backup=folder/'previous_trajectory_selection.json'
    if not backup.exists():atomic_write_json(backup,selection)
    frame=pd.read_csv(STUDY/'extra_five_parameter_sweep_20261105/final/episodes.csv',low_memory=False)
    group=frame[frame.arm_id==ACTIVE_FIXED_ARM]
    assert len(group)==500 and not group.success.any()
    row=group.sort_values('seed').iloc[0].to_dict();rid=f"{ACTIVE_FIXED_ARM}_s{int(row['seed'])}"
    label='고정 규칙 실패 · '+ACTIVE_FAILURE
    item=dict(id=rid,row=row,roles=[label],failure_type=ACTIVE_FAILURE)
    cases=[];inserted=False
    for previous in selection['cases']:
        if previous['row']['policy']=='active_search':
            if not inserted:cases.append(item);inserted=True
        else:cases.append(previous)
    if not inserted:cases.append(item)
    selection['cases']=cases
    for objective,title in OBJECTIVES.items():
        key=f'active_search:{objective}'
        view=dict(selection['views'][key])
        view.update(arm=ACTIVE_FIXED_ARM, fixed_reference=True, no_candidate=False,
                    parameters=reference['parameters'],parameter_label=ACTIVE_FIXED_LABEL,
                    validation_success=0,n_success=0,n_runs=500,final_success_rate=0.,
                    final_median=None,metric='tc_seconds' if objective=='success' else objective,
                    failure_types={ACTIVE_FAILURE:500},refs=[dict(id=rid,label=label,kind='failure')])
        view.pop('reason',None);selection['views'][key]=view
    selection['scope']['active_search_classification_source']=str(reference_path.relative_to(STUDY))
    selection['active_search_fixed_reference_sha256']=sha(reference_path)
    selection['selection_rule']+=' Active Search is a fixed reference (window10 represents the unchanged >=2 rule); window1 random-one is excluded from current method candidates.'
    return _plain_json(selection)

def apply_dense_attention_reference(selection):
    current=load_wide(STUDY)
    if not current or current['kind']!='dense_same_axes':return selection
    source=current['directory']/'nonfc_selection.csv';source_sha=sha(source)
    assert source_sha==current['proof']['nonfc_selection_sha256']
    if selection.get('dense_attention_selection_sha256')==source_sha:return selection
    folder=STUDY/'attention_dense_20261112'
    backup=folder/'previous_trajectory_selection.json'
    if not backup.exists():atomic_write_json(backup,selection)
    policies={'active_search','motion_salience','gazing_preference','visual_attention'}
    fresh=_plain_json(select(policies))
    old_other=[c for c in selection['cases'] if c['row']['policy'] not in policies]
    selection['cases']=old_other+fresh['cases']
    selection['views'].update(fresh['views'])
    selection['sources'].update(fresh['sources'])
    selection['scope']['attention_selection_source']=str(source.relative_to(STUDY))
    selection['dense_attention_selection_sha256']=source_sha
    selection['selection_rule']+=' Current attention methods use validated same-axis dense non-FC optima; the other nine methods keep their previous frozen case selections. Active Search remains its fixed window10 rule.'
    return selection

def apply_dense_mti_reference(selection):
    """Replace only MTI cases with the frozen dense k x R selection once verified."""
    current=load_wide(STUDY)
    if not current or not current.get('mti'):return selection
    source=MTI_DENSE/'selection.csv';source_sha=sha(source)
    if selection.get('dense_mti_selection_sha256')==source_sha:return selection
    backup=MTI_DENSE/'previous_trajectory_selection.json'
    if not backup.exists():atomic_write_json(backup,selection)
    fresh=_plain_json(select({'mti'}))
    selection['cases']=[c for c in selection['cases'] if c['row']['policy']!='mti']+fresh['cases']
    selection['views'].update(fresh['views'])
    selection['sources'].update(fresh['sources'])
    selection['scope']['mti_selection_source']=str(source.relative_to(STUDY))
    selection['dense_mti_selection_sha256']=source_sha
    selection['selection_rule']+=' MTI uses the validated dense k x R optima (mti_dense_20261112).'
    return selection

def recover(item):
    destination=OUT/'cases'/f"{item['id']}.json"
    if destination.exists():return item['id']
    prior=OLD/'cases'/f"{item['id']}.json"
    if prior.exists():
        data=json.loads(prior.read_text());assert data['arm']==item['row']['arm_id'] and data['seed']==int(item['row']['seed'])
        assert sha(STUDY/data['raw_path'])==data['raw_sha256']
        for key,column in [('tc','tc_seconds'),('E1','E1'),('E2','E2')]:
            a=data[key];b=item['row'][column]
            assert (a is None and (b is None or not math.isfinite(b))) or np.isclose(a,b)
        assert data['failure_type']==item['failure_type'];data['roles']=item['roles'];atomic_write_json(destination,data)
    else:
        execution=dict(item,row=dict(item['row']))
        for key in ('tc_seconds','E1','E2'):
            if execution['row'][key] is None:execution['row'][key]=np.nan
        replay.OUT=OUT;replay.recover(execution)
    return item['id']

def main():
    OUT.mkdir(exist_ok=True);path=OUT/'selection.json'
    selection=json.loads(path.read_text()) if path.exists() else _plain_json(select())
    selection=apply_fixed_active_reference(selection)
    selection=apply_dense_attention_reference(selection)
    selection=apply_dense_mti_reference(selection)
    assert selection['selection_sha256']==sha(SELECTION)
    atomic_write_json(path,selection);print('selected',len(selection['cases']),'unique cases /',len(selection['views']),'comparison cells',flush=True)
    with ProcessPoolExecutor(max_workers=10,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(recover,item) for item in selection['cases']]
        for i,f in enumerate(as_completed(futures),1):print('recovered',i,'/',len(futures),f.result(),flush=True)
    print('Recovery complete. Finalize with python3 -m eval.heuristic_nonfc_trajectory_finalize',flush=True)
if __name__=='__main__':main()
