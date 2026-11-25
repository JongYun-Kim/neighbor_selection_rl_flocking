"""Independent mapping, exemplar choice, and raw displayed-frame checks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eval.protocol import judge_episode,C2_EVAL_ID
from eval.heuristic_active_fixed_reference import ARM as ACTIVE_FIXED_ARM, LABEL as ACTIVE_FIXED_LABEL
from eval.heuristic_report_extension import load_wide,current_nonfc_rows

ROOT=Path(__file__).resolve().parents[1]/'artifacts/heuristic_study_20261103'
OUT=ROOT/'nonfc_trajectory_cases_20261112'

def main():
    data=json.loads((OUT/'viewer_data.json').read_text());cases={c['id']:c for c in data['cases']}
    selection=pd.read_csv(ROOT/'non_fc_optima_20261105/selection.csv',keep_default_na=False)
    selection=selection[selection.success_floor_percent==0]
    current=load_wide(ROOT)
    selection=pd.DataFrame(current_nonfc_rows(ROOT,selection.to_dict('records'),current))
    paths=['final/episodes.csv','extra_five_parameter_sweep_20261105/final/episodes.csv','non_fc_optima_20261105/episodes.csv']
    if current and current['kind']=='dense_same_axes':paths.append('attention_dense_20261112/final/episodes.csv')
    if current and current.get('mti'):paths.append('mti_dense_20261112/final/episodes.csv')
    frame=pd.concat([pd.read_csv(ROOT/p,low_memory=False) for p in paths],ignore_index=True).drop_duplicates(['arm_id','seed'])
    refs=set();empty=0
    for view in data['views'].values():
        policy,obj=view['policy'],view['objective']
        selected=None if policy=='fc' else selection[(selection.policy==policy)&(selection.objective==obj)].iloc[0]
        expected=ACTIVE_FIXED_ARM if policy=='active_search' else 'fc' if selected is None else selected.arm_id
        assert view['arm']==(expected or None)
        if policy=='active_search':assert view['fixed_reference'] and view['parameter_label']==ACTIVE_FIXED_LABEL
        if not expected:assert view['no_candidate'] and not view['refs'];empty+=1;continue
        g=frame[frame.arm_id==expected];assert len(g)==500
        p=json.loads(g.iloc[0].parameters_json)
        if policy!='fc':
            assert not (policy=='random' and p['selection_probability']==1)
            assert not (policy in ('nearest','farthest') and p['k']>=19)
            assert not (policy=='highest_degree' and p['beta']>=19)
            assert not (policy=='motion_salience' and p['k_neighbors']>=19 and p['motion_salience_threshold']>=100*np.pi and p['time_interval']==1 and p['scaling_factor']==100)
        success=g[g.success==1];assert len(success)==view['n_success']
        metric='tc_seconds' if obj=='success' else obj
        if not success.empty:
            median=success[metric].median();assert np.isclose(median,view['final_median'])
            rep=success.assign(gap=(success[metric]-median).abs()).sort_values(['gap','seed']).iloc[0]
            best=success.sort_values([metric,'seed']).iloc[0]
        for ref in view['refs']:
            c=cases[ref['id']];assert c['policy']==policy and c['arm']==expected;refs.add(c['id'])
            if 'median' in ref['kind']:assert c['seed']==rep.seed
            if 'minimum' in ref['kind']:assert c['seed']==best.seed
        assert {cases[r['id']]['failure_type'] for r in view['refs'] if 'failure' in r['kind']}==set(view['failure_types'])
        assert sum(view['failure_types'].values())==500-len(success)
    assert refs==set(cases)
    frames=0
    for c in cases.values():
        row=frame[(frame.arm_id==c['arm'])&(frame.seed==c['seed'])].iloc[0]
        assert bool(c['success'])==bool(row.success)
        for field,col in [('tc','tc_seconds'),('E1','E1'),('E2','E2')]:
            assert (c[field] is None and pd.isna(row[col])) or np.isclose(c[field],row[col])
        with np.load(ROOT/c['raw_path'],allow_pickle=False) as raw:
            steps=np.array(c['steps']);assert steps[0]==0 and steps[-1]==6000
            np.testing.assert_array_equal(np.round(raw['agent_states'][steps,:,:2],3),c['positions'])
            np.testing.assert_array_equal(np.round(raw['agent_states'][steps,:,4],5),c['headings'])
            actions=raw['binary_actions'][np.minimum(steps,5999)].copy();actions[steps==6000]=0;actions[:,np.arange(20),np.arange(20)]=0
            np.testing.assert_array_equal((actions.astype(np.uint32)*(1<<np.arange(20,dtype=np.uint32))).sum(axis=2),c['neighbors'])
            judge=judge_episode(C2_EVAL_ID,raw['phi'],raw['s_ent'],raw['n_comp_r0'],raw['reward']);assert judge['t_fire']==row.t_onset_step
            ph=pd.Series(raw['phi']);sp=pd.Series(raw['s_ent']);co=pd.Series(raw['n_comp_r0'])
            band=(sp.rolling(100).max()-sp.rolling(100).min())/sp.rolling(100).mean()
            flags=np.stack([(ph.rolling(50).min()>.98).values,(co.rolling(100).max()==1).values,(band<.05).values],axis=1)
            np.testing.assert_array_equal(flags[steps],c['conditions'])
            if not c['success']:
                missing=[name for name,ok in zip(('정렬','연결','공간 안정'),flags.any(axis=0)) if not ok]
                assert c['failure_type']==(' · '.join(missing)+' 조건 미도달' if missing else '조건별 도달 · 동시 충족 없음')
        frames+=len(steps)
    assert all(c['arm']==ACTIVE_FIXED_ARM for c in cases.values() if c['policy']=='active_search')
    result=dict(all_checks_passed=True,comparison_cells=len(data['views']),empty_cells=empty,cases=len(cases),frames=frames,fc_equivalent_settings_excluded=True,each_case_matches_frozen_objective_arm_or_active_fixed_reference=True,active_random_window1_excluded=True,within_arm_median_and_minimum_verified=True,raw_frames_and_edges_verified=True)
    (OUT/'DISPLAY_VERIFICATION.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
