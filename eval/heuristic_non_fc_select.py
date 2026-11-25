"""Select the non-FC candidates using validation data and report final availability."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from eval.heuristic_study_analysis import _parameter_order

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'artifacts/heuristic_study_20261103'
EXTRA=STUDY/'extra_five_parameter_sweep_20261105'
OUT=STUDY/'non_fc_optima_20261105'


def equivalent(row):
    p=json.loads(row['parameters_json']);name=row['policy']
    return (name=='fc' or (name=='random' and p['selection_probability']==1)
            or (name in ('nearest','farthest') and p['k']>=19)
            or (name=='highest_degree' and p['beta']>=19)
            or (name=='motion_salience' and p['k_neighbors']>=19 and p['time_interval']==1
                and p['scaling_factor']==100 and p['motion_salience_threshold']==350))


def main():
    plan=json.loads((OUT/'plan.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(STUDY/'validation/summary.csv')!=plan['validation_summary_sha256'] or sha(EXTRA/'validation/summary.csv')!=plan['extra_validation_summary_sha256']:
        raise ValueError('validation inputs changed')
    validation=pd.concat([pd.read_csv(STUDY/'validation/summary.csv'),pd.read_csv(EXTRA/'validation/summary.csv')],ignore_index=True)
    final=pd.concat([pd.read_csv(STUDY/'final/summary.csv'),pd.read_csv(EXTRA/'final/summary.csv'),pd.read_csv(OUT/'summary.csv')],ignore_index=True).drop_duplicates('arm_id').set_index('arm_id')
    defaults={p:x['default'] for p,x in json.loads((EXTRA/'frozen_selection.json').read_text())['families'].items()}
    valid=validation[~validation.apply(equivalent,axis=1)]
    output=[]
    for policy,group in valid.groupby('policy',sort=True):
        for metric,floors in [('success',[0]),('tc_seconds',[0,90,95,100]),('E1',[0,90,95,100]),('E2',[0,90,95,100])]:
            for floor in floors:
                effective_floor=0 if policy=='voronoi' else floor
                candidates=group[(group.n_success>=effective_floor)&(group.n_success>0)].to_dict('records')
                if candidates:
                    if metric=='success':
                        chosen=min(candidates,key=lambda x:(-int(x['n_success']),x['tc_seconds_median'],_parameter_order(x['parameters_json']),x['arm_id']))
                    else:
                        chosen=min(candidates,key=lambda x:(x[metric+'_median'],-int(x['n_success']),_parameter_order(x['parameters_json']),x['arm_id']))
                elif metric=='success' and policy in defaults:
                    chosen=group[group.arm_id==defaults[policy]].iloc[0].to_dict()
                else:chosen=None
                item={'policy':policy,'objective':metric,'success_floor_percent':floor,'arm_id':chosen['arm_id'] if chosen else '',
                      'validation_n_success':int(chosen['n_success']) if chosen else None,'validation_n':100}
                if chosen:
                    item['parameters_json']=chosen['parameters_json']
                    if chosen['arm_id'] not in final.index:raise ValueError('Selected final arm is unavailable: '+chosen['arm_id'])
                    f=final.loc[chosen['arm_id']];item['final_n_success']=int(f.n_success);item['final_n']=int(f.n_runs)
                output.append(item)
    data=pd.DataFrame(output)
    if len(data)!=12*13 or data.duplicated(['policy','objective','success_floor_percent']).any():raise ValueError('selection coverage differs')
    data.to_csv(OUT/'selection.csv',index=False)
    print('Selected',len(data),'non-FC comparison cells',flush=True)


if __name__=='__main__':main()
