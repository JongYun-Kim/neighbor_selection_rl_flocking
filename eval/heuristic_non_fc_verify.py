"""Independently rejudge the new arm and audit non-FC selections."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval.heuristic_extra_sweep_verify import check_summary, same
from eval.heuristic_study_analysis import _parameter_order
from eval.protocol import C2_EVAL_ID, judge_episode

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'artifacts/heuristic_study_20261103'
EXTRA=STUDY/'extra_five_parameter_sweep_20261105'
OUT=STUDY/'non_fc_optima_20261105'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    done=json.loads((OUT/'completion.json').read_text())
    parity=json.loads((OUT/'parity.json').read_text())
    if not parity['all_checks_passed'] or not all(parity['exact'].values()) or parity['steps']!=6000:raise ValueError('parity failed')
    if done['plan_sha256']!=sha(OUT/'plan.json') or done['summary_sha256']!=sha(OUT/'summary.csv') or done['episodes_sha256']!=sha(OUT/'episodes.csv'):raise ValueError('completion hash differs')
    episodes=pd.read_csv(OUT/'episodes.csv');summary=pd.read_csv(OUT/'summary.csv').set_index('arm_id')
    check_summary(episodes,summary,'final')
    fc=pd.read_csv(STUDY/'final/episodes.csv',low_memory=False);fc=fc[fc.arm_id=='fc'].set_index('seed')
    for chunk in range(5):
        source=OUT/'chunks'/str(chunk)/'final/series/farthest_18.npz'
        with np.load(source,allow_pickle=False) as d:
            meta=json.loads(str(d['meta']))
            if meta['plan_sha256']!=done['plan_sha256'] or meta['arm']['parameters']!={'k':18}:raise ValueError('series metadata differs')
            data={k:d[k] for k in ('phi','s_ent','n_comp_r0','reward','mean_abs_u','mean_square_u','seeds')}
        for i,seed in enumerate(data['seeds']):
            row=episodes.loc[episodes.seed==seed].iloc[0]
            if row.initial_state_sha256!=fc.loc[seed,'initial_state_sha256']:raise ValueError('initial states differ')
            j=judge_episode(C2_EVAL_ID,data['phi'][i],data['s_ent'][i],data['n_comp_r0'][i],data['reward'][i])
            if int(j['success'])!=int(row.success) or j['t_fire']!=row.t_onset_step or j['t_detect']!=row.t_detect_step:raise ValueError('rejudgment differs')
            if row.success:
                stop=int(j['t_fire'])
                if not same(row.tc_seconds,.1*stop) or not same(row.E1,1.5*data['mean_abs_u'][i,:stop].sum()) or not same(row.E2,.1*data['mean_square_u'][i,:stop].sum()):raise ValueError('effort differs')
    validation=pd.concat([pd.read_csv(STUDY/'validation/summary.csv'),pd.read_csv(EXTRA/'validation/summary.csv')],ignore_index=True)
    excluded={'fc','random_1p0','nearest_19','farthest_19','highest_degree_19','mst_k19_c350'}
    validation=validation[~validation.arm_id.isin(excluded)]
    selections=pd.read_csv(OUT/'selection.csv',keep_default_na=False)
    defaults={p:f['default'] for p,f in json.loads((EXTRA/'frozen_selection.json').read_text())['families'].items()}
    for _,item in selections.iterrows():
        policy,metric,floor=item.policy,item.objective,int(item.success_floor_percent)
        group=validation[validation.policy==policy]
        effective_floor=0 if policy=='voronoi' else floor
        candidates=group[(group.n_success>=effective_floor)&(group.n_success>0)].to_dict('records')
        if candidates:
            key=(lambda x:(-int(x['n_success']),x['tc_seconds_median'],_parameter_order(x['parameters_json']),x['arm_id'])) if metric=='success' else (lambda x:(x[metric+'_median'],-int(x['n_success']),_parameter_order(x['parameters_json']),x['arm_id']))
            expected=min(candidates,key=key)['arm_id']
        else:expected=defaults.get(policy,'') if metric=='success' else ''
        if item.arm_id!=expected:raise ValueError(f'selection differs: {policy} {metric} {floor}')
    if len(selections)!=156 or selections.duplicated(['policy','objective','success_floor_percent']).any():raise ValueError('selection coverage')
    result={'all_checks_passed':True,'new_final_episodes_rejudged':500,'paired_initial_states_match':True,
            'full_trajectory_parity_seed_1500':True,'selection_cells_checked':len(selections),
            'selection_sha256':sha(OUT/'selection.csv'),'summary_sha256':sha(OUT/'summary.csv'),
            'scope':'secondary analysis; excludes globally FC-equivalent settings for N=20; historical final seeds and prior results observed'}
    (OUT/'RESULTS_INTEGRITY.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
