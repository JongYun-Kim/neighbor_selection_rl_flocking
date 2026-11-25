"""Vectorized equivalents of existing attention selectors; no rule changes.

All-to-all nominal N=20 only, used by the validated ACS batch engine.
RandomState sampling preserves per-agent draw order and choice CDF arithmetic.
"""
from collections import deque
import numpy as np

POLICIES = ('active_search', 'motion_salience', 'gazing_preference', 'visual_attention')

class AttentionBatch:
    def __init__(self, name, parameters, rngs, n):
        self.name, self.p, self.rngs, self.n = name, parameters[0], rngs, n
        assert all(p == self.p for p in parameters)
        self.ids = np.array([np.delete(np.arange(n), i) for i in range(n)])
        self.hist = deque(maxlen=int(round(self.p.get('time_interval', .1)/.1)))
        self.focus = np.zeros((len(rngs), n), bool)
        self.target = np.zeros((len(rngs), n), int)
        self.previous = None
        self.chis = None

    def sample(self, weights, *, uniform_integer=False):
        total = weights.sum(axis=-1, keepdims=True)
        threshold = 1e-8 if uniform_integer else 0
        probabilities = weights / np.where(total > threshold, total, 1)
        probabilities = np.where(total > threshold, probabilities, 1/(self.n-1))
        cdf = probabilities.cumsum(axis=-1)
        cdf /= cdf[..., -1:]
        chosen = np.empty(total.shape[:-1], int)
        for b, rng in enumerate(self.rngs):
            if uniform_integer and np.any(total[b] <= threshold):
                for i in range(self.n):
                    chosen[b,i] = rng.choice(self.n-1, p=probabilities[b,i]) if total[b,i,0]>threshold else rng.choice(self.n-1)
            else:
                chosen[b] = (rng.random_sample(self.n)[:,None] >= cdf[b]).sum(axis=-1)
        return self.ids[np.arange(self.n)[None,:], chosen]

    def __call__(self, states):
        p,n=self.p,self.n
        pos,head=states[...,:2],states[...,4]
        rel=pos[:,None,:,:]-pos[:,:,None,:]
        dist=np.linalg.norm(rel,axis=-1)
        action=np.broadcast_to(np.eye(n,dtype=bool),(len(states),n,n)).copy()
        b=np.arange(len(states))[:,None];i=np.arange(n)[None,:]
        if self.name in ('active_search','gazing_preference'):
            c,s=np.cos(head)[...,None],np.sin(head)[...,None]
            body=np.stack((rel[...,0]*c+rel[...,1]*s,-rel[...,0]*s+rel[...,1]*c),axis=-1)/125.
        if self.name=='active_search':
            theta=np.arctan2(body[...,1],body[...,0])
            if self.previous is None or p['time_window']==1 or not p['alignment_enabled'] or not p['search_enabled']:
                chosen=np.stack([self.ids[np.arange(n),rng.choice(n-1,size=n)] for rng in self.rngs])
            else:
                delta=theta-self.previous
                score=np.abs(np.arctan2(np.sin(delta),np.cos(delta)))*np.abs(theta)
                score[:,np.arange(n),np.arange(n)]=-np.inf
                chosen=score.argmax(axis=-1)
            self.previous=theta
        elif self.name=='gazing_preference':
            near=body[:,np.arange(n)[:,None],self.ids,:]
            length=np.linalg.norm(body,axis=-1)[:,np.arange(n)[:,None],self.ids]
            unit=near/np.maximum(length[...,None],1e-8)
            gaze=np.array([np.cos(p['theta_g']),np.sin(p['theta_g'])])
            angle=np.arccos(np.clip(np.sum(unit*gaze,axis=-1),-1,1))
            chosen=self.sample(np.power(np.pi-angle,p['lambda_coef']),uniform_integer=True)
        elif self.name=='visual_attention':
            angles=2*np.arctan2(p['robot_radius_m'],np.maximum(dist,1e-12))
            direction=rel/np.maximum(dist[...,None],1e-12)
            velocity=np.stack((np.cos(head),np.sin(head)),axis=-1)
            chis=np.clip((1+np.sum(direction*velocity[:,None,:,:],axis=-1))/2,0,1)
            score=np.zeros_like(dist) if self.previous is None else np.maximum(0,(self.previous-angles)/np.maximum(self.previous,1e-12)/.1)*self.chis*chis
            raw=score[:,np.arange(n)[:,None],self.ids]
            maximum=raw.max(axis=-1,keepdims=True)
            weights=(raw/np.where(maximum>0,maximum,1))**p['selection_preference']
            chosen=self.sample(weights)
            self.previous,self.chis=angles,chis
        else:
            directions=rel/np.maximum(dist[...,None],1e-12)
            salience=np.zeros_like(dist)
            if len(self.hist)==self.hist.maxlen:
                past=self.hist[0]
                salience=np.arccos(np.clip(np.sum(directions*past,axis=-1),-1,1))/p['time_interval']*p['scaling_factor']
                salience[(dist<=1e-12)|(np.linalg.norm(past,axis=-1)<=1e-12)]=0
            rank=dist.copy();rank[:,np.arange(n),np.arange(n)]=np.inf
            nearest=np.argsort(rank,axis=-1,kind='stable')[...,:min(n-1,p['k_neighbors'])]
            scores=np.take_along_axis(salience,nearest,axis=-1)
            target=np.take_along_axis(nearest,scores.argmax(axis=-1)[...,None],axis=-1)[...,0]
            old=self.focus.copy()
            enter=(~old)&(salience[b,i,target]>p['motion_salience_threshold'])
            self.target[enter]=target[enter]
            velocity=15*np.stack((np.cos(head),np.sin(head)),axis=-1)
            leave=old&(np.linalg.norm(velocity-velocity[b,self.target],axis=-1)<p['velocity_diff_threshold'])
            self.focus=(old|enter)&~leave
            action[b[...,None],i[...,None],nearest]=~self.focus[...,None]
            action[b,i,self.target]|=self.focus
            self.hist.append(directions.copy())
            return action
        action[b,i,chosen]=True
        return action
