"""Regression checks for unchanged attention rules in batched evaluation."""
import unittest
import numpy as np
from eval.heuristic_sweep_engine import run_batch
from eval.heuristic_policies import create_policy
from eval.common import rollout
from eval.heuristics import manuscript_config

class AttentionBatchParity(unittest.TestCase):
    def test_expanded_parameters_match_canonical_trajectories(self):
        cases=[('motion_salience',dict(k_neighbors=3,time_interval=.1,motion_salience_threshold=0,velocity_diff_threshold=15)),
               ('motion_salience',dict(k_neighbors=12,time_interval=5,motion_salience_threshold=100,velocity_diff_threshold=.05)),
               ('gazing_preference',dict(theta_g=np.pi/2,lambda_coef=.25)),
               ('visual_attention',dict(selection_preference=8,robot_radius_m=.1))]
        settings=dict(n_agents=20,initial_position_bound=250.,max_steps=180)
        for name,p in cases:
            batch=run_batch([dict(policy=name,parameters=p)],[1000,1001],environment=settings,record_states=True)
            single=run_batch([dict(policy=name,parameters=p)],[1000,1001],environment=settings,record_states=True,batch_size=1)
            for a,b in zip(batch,single):
                rec,*_=rollout(None,manuscript_config(settings),a['seed'],policy_factory=lambda env:create_policy(name,env,p,a['policy_rng_seed'])[0],proximity_inclusive=True)
                for key in ('agent_states','binary_actions','control_inputs','phi','s_ent','n_comp_r0'):
                    np.testing.assert_array_equal(a['_series'][key],rec[key],err_msg=name+' '+key)
                    np.testing.assert_array_equal(a['_series'][key],b['_series'][key])
    def test_active_history_lengths_are_equivalent(self):
        for seed in (1000,1500):
            runs=[run_batch([dict(policy='active_search',parameters=dict(time_window=w))],[seed],environment=dict(max_steps=150),record_states=True)[0] for w in (2,5,10,20,50,100)]
            for r in runs[1:]:np.testing.assert_array_equal(r['_series']['agent_states'],runs[0]['_series']['agent_states'])
if __name__=='__main__':unittest.main()
