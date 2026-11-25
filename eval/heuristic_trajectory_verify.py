"""Check displayed frames/edges and selected extrema against stored raw results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eval.protocol import judge_episode,C2_EVAL_ID

ROOT=Path(__file__).resolve().parents[1]/'artifacts/heuristic_study_20261103'

def main():
    p=ROOT/'trajectory_cases_20261111';data=json.loads((p/'viewer_data.json').read_text())
    candidates=pd.concat([pd.read_csv(ROOT/'final/episodes.csv',low_memory=False),pd.read_csv(ROOT/'attention_expansion_20261111/final/episodes.csv')],ignore_index=True)
    count=0
    for c in data['cases']:
        with np.load(ROOT/c['raw_path'],allow_pickle=False) as raw:
            steps=np.asarray(c['steps']);assert steps[0]==0 and steps[-1]==6000 and (np.diff(steps)>0).all()
            np.testing.assert_array_equal(np.round(raw['agent_states'][steps,:,:2],3),c['positions'])
            np.testing.assert_array_equal(np.round(raw['agent_states'][steps,:,4],5),c['headings'])
            edges=raw['binary_actions'][np.minimum(steps,5999)].copy();edges[steps==6000]=0;edges[:,np.arange(20),np.arange(20)]=0
            expected=(edges.astype(np.uint32)*(1<<np.arange(20,dtype=np.uint32))).sum(axis=2)
            np.testing.assert_array_equal(expected,c['neighbors'])
            judged=judge_episode(C2_EVAL_ID,raw['phi'],raw['s_ent'],raw['n_comp_r0'],raw['reward'])
            assert int(judged['success'])==c['success']
            ph=pd.Series(raw['phi']);sp=pd.Series(raw['s_ent']);co=pd.Series(raw['n_comp_r0'])
            band=(sp.rolling(100).max()-sp.rolling(100).min())/sp.rolling(100).mean()
            flags=np.stack([(ph.rolling(50).min()>.98).values,(co.rolling(100).max()==1).values,(band<.05).values],axis=1)
            np.testing.assert_array_equal(flags[steps],c['conditions'])
            np.testing.assert_allclose(band.iloc[steps],np.array([np.nan if x is None else x for x in c['band']]),equal_nan=True)
            if c['success']:
                assert judged['t_fire'] in steps and judged['t_detect'] in steps
                assert abs(judged['t_fire']*.1-c['tc'])<1e-9
                controls=raw['control_inputs'].astype(float);t=judged['t_fire']
                assert np.isclose(1.5*np.abs(controls[:t]).mean(axis=1).sum(),c['E1'])
                assert np.isclose(.1*np.square(controls[:t]).mean(axis=1).sum(),c['E2'])
                for title,metric,key in [('가장 빠른 수렴','tc_seconds','tc'),('최소 제어 에너지 E2','E2','E2'),('최소 회전 비용 E1','E1','E1')]:
                    if title in c['roles']:assert np.isclose(c[key],candidates.loc[(candidates.policy==c['policy'])&(candidates.success==1),metric].min())
            else:
                missing=[name for name,ok in zip(('정렬','연결','공간 안정'),flags.any(axis=0)) if not ok]
                typ=' · '.join(missing)+' 조건 미도달' if missing else '조건별 도달 · 동시 충족 없음'
                assert c['failure_type']==typ and not flags.all(axis=1).any()
        count+=len(steps)
    for policy,v in data['coverage'].items():
        cases=[c for c in data['cases'] if c['policy']==policy]
        assert len(cases)==v['n_cases']
        assert sum(v['failure_types'].values())==v['n_failure']
        assert {c['failure_type'] for c in cases if not c['success']}==set(v['failure_types'])
    result=dict(all_checks_passed=True,cases=len(data['cases']),methods=len(data['coverage']),frames=count,checks=['raw state/heading mapping','exact outgoing neighbor masks at t','terminal no-next-action','rolling diagnostics','canonical success/onset','E1/E2','global final episode extrema','all observed failure types represented'])
    (p/'DISPLAY_VERIFICATION.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
