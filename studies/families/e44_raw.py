"""Auxiliary probes in raw task coordinates. No fitted latent encoder."""
import warnings
import numpy as np
from common import ROOT, write
from mw_fit import predict
from metaworld.policies import SawyerPushV3Policy
from pathlib import Path
BASE=2026122444

def nav():
    path=ROOT.parent/'nav_sets_1217/out'
    for s in range(42,48):
        rows=[]
        for l in (2,4,8):
            with np.load(path/f'paired_m{l}_s{s}.npz') as z:
                assert list(z['methods'])==['gauss','gmm8','gmm16','fm','fm_plus']
                cue=z['cue']
                allowed=np.all((cue[:,None]==0)|(cue[:,None]==np.where(np.arange(8)[:,None]&[1,2,4],1,-1)),axis=-1)
                assert (allowed.sum(1)==l).all()
                y=z['first_draws'][[0,3,4]]
                # use the original set ranker, its first choice and common exogenous draws
                a=z['action'][0,[0,3,4],3,:,0]
                assert (np.isclose(y,a[:,:,None,:],atol=1e-6).all(-1).any(-1)).all()
                rows.append((allowed/l,z['truth'],y,a))
        p,t,y,a=map(np.stack,zip(*rows))
        write(ROOT/f'raw/E44-Nav-{s}.npz',p=p,true=t,y=y,a=a)

def push():
    # For fixed approach and contact poses compare the script's actual saturated command.
    ctrl=SawyerPushV3Policy()
    def action(target,contact):
        pose=[0.,.80 if contact else .60,.025]
        return np.clip(ctrl.get_action(np.r_[pose,0.,.005,.80,.025,np.zeros(29),target,.02]),-1,1)
    center=np.array([0.,.85])
    unit=np.array([.10,.05])
    warnings.filterwarnings('ignore')
    for s in (42,43,44):
        out={}
        for sp in ('ID','OOD'):
            rng=np.random.default_rng([BASE,s])
            with np.load(ROOT/f'models/E28/{sp}-fm-{s}.npz') as f:
                x=f['summary']
                target=f['targets'][:,0]
            noise=rng.normal(size=(50,3,64,2))
            pos=[0,5,9]
            d=dict(true=target,pos=pos,oracle=np.stack([action(t,True) for t in target]))
            for method in ('gaussian','fm'):
                y=np.empty_like(noise)
                for i in range(50):
                    for j,k in enumerate(pos):
                        hist=x[i].copy()
                        hist[k:]=0
                        y[i,j]=[predict(method,s,hist,k,None,w) for w in noise[i,j]]
                y=center+unit*np.clip(y,-1.6,1.6)
                d[method]=y
                d[method+'_a']=np.array([action(t,True) for t in y.reshape(-1,2)]).reshape(*y.shape[:-1],4)
                assert np.max(np.ptp([action(t,False) for t in target],axis=0))==0
            out.update({sp+'_'+k:v for k,v in d.items()})
        write(ROOT/f'raw/E44-Push-{s}.npz',**out)
if __name__=='__main__':
    nav()
    push()
