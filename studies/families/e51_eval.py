"""ML1 Push. Share each realized prefix through the first observed reward of ten."""
import multiprocessing as mp
import warnings
import numpy as np
import metaworld
from metaworld.policies import SawyerPushV3Policy
from common import write,note
from reuse_spec import *
from mw_fit import predict
E='E51'
SEED=ES[E]
N,K,H=DIM[E]
CENTER=np.array([0.,.85])
UNIT=np.array([.10,.05])
PARTS=ROOT/'pieces/E51'
env=None

def starts(original,i):
    # The same starts must be feasible under both the ID and displaced target.
    x=original.copy()
    x[3]=np.copysign(.11+.04*abs(x[3])/.1,x[3])
    rng=np.random.default_rng([SEED,i,310])
    poses=np.tile(original,(K,1))
    for k in range(1,K):
        for _ in range(20000):
            px=original[0]+rng.uniform(-.02,.02)
            if abs(px)<=.1 and min(np.hypot(px-g[3],original[1]-g[4]) for g in (original,x))>=.15:
                poses[k,0]=px
                break
        else:raise ValueError(('No valid pose',i,k))
    assert min(np.linalg.norm(poses[:,:2]-g[3:5],axis=1).min() for g in (original,x))>=.15
    return poses,x[3]

def play(task,i,sp,s,family,case):
    global env
    if env is None:
        from metaworld.envs.sawyer_push_v3 import SawyerPushEnvV3
        env=SawyerPushEnvV3()
    env.set_task(task)
    poses,shift=starts(env._last_rand_vec,i)
    if case=="Fixed":poses[:]=poses[0]
    if sp=='OOD':poses[:,3]=shift
    controller=SawyerPushV3Policy()
    noise=np.random.default_rng([SEED,i,s]).standard_normal((K+1,2))
    method='mean' if family=='Point' else family.lower()
    m=len(labels(family))
    reward=np.zeros((m,K));hit=np.zeros((m,K),bool)
    summary=np.zeros((m,K,12),'f')
    goals=np.zeros((m,K,2));commands=np.zeros((m,K,H,4))
    simulated=np.zeros((m,K),bool)
    first=K
    for k in range(K):
        before=k<=first
        for a in range(1 if before else m):
            env._last_rand_vec=poses[k].copy()
            key=SEED+100*i+k
            env.seed(key)
            obs,_=env.reset(seed=key)
            assert (obs[-3:]==0).all() and np.allclose(env._target_pos[:2],poses[k,3:5])
            hist=summary[a]
            z=predict(method,s,hist,k,None,noise[first if a==1 else K if a==2 else k])
            goal=CENTER+UNIT*np.clip(z,-1.6,1.6)
            if a in (3,4):goal=goals[0,first]
            goals[a,k]=goal
            rr=np.empty(H); puck=np.empty((H,2))
            for t in range(H):
                if a==4:cmd=commands[0,first,t]
                else:cmd=np.clip(controller.get_action(np.r_[obs[:-3],goal,.02]),-1.,1.)
                commands[a,k,t]=cmd
                obs,rr[t],end,tr,info=env.step(cmd)
                assert not end and (not tr or t==H-1) and not np.any(obs[-3:])
                hit[a,k]|=bool(info['success'])
                puck[t]=obs[4:6]
            hist[k]=np.r_[(goal-CENTER)/UNIT,(puck[0]-CENTER)/UNIT,(puck[-1]-CENTER)/UNIT,
                          (puck[rr.argmax()]-CENTER)/UNIT,rr.mean(),rr.max(),rr[-1],1.]
            reward[a,k]=rr.sum()
            simulated[a,k]=True
            assert (rr.max()==10.)==hit[a,k]
        if before:
            for v in (summary,goals,commands,reward,hit):v[1:,k]=v[0,k]
            if summary[0,k,9]==10:first=k
    return dict(reward=reward,success=hit,summary=summary,goals=goals,commands=commands,
                simulated=simulated,poses=poses,noise=noise)

def worker(job):
    task,i,sp,s,family,case=job
    path=PARTS/f'{s}-{sp}-{case}-{i}-{family}.npz'
    if not path.exists():
        result=play(task,i,sp,s,family,case)
        write(path,**result,hashes=hashes(E,s))
    return path

def merge(s,sp,case):
    rows=[]
    for i in range(N):
        group=[]
        for a in FAMILIES:
            with np.load(PARTS/f'{s}-{sp}-{case}-{i}-{a}.npz') as d:
                assert list(d['hashes'])==hashes(E,s)
                group.append({k:d[k] for k in d.files if k!='hashes'})
        merged={}
        for k in group[0]:
            if k in ('poses','noise'):
                assert all(np.array_equal(g[k],group[0][k]) for g in group)
                merged[k]=group[0][k]
            else:merged[k]=np.concatenate([g[k] for g in group])
        rows.append(merged)
    data={k:np.stack([row[k] for row in rows],axis=0 if k in ('poses','noise') else 1) for k in rows[0]}
    write(raw(E,s,sp,case),**data,case=case,methods=METHODS,eval_seed=SEED,seed=s,split=sp,hashes=hashes(E,s))
    note('saved',s,sp,'steps',int(data['simulated'].sum()*H))

def main():
    PARTS.mkdir(exist_ok=True)
    tasks=metaworld.ML1('push-v3',seed=SEED).test_tasks
    assert len(tasks)==N
    with mp.get_context('fork').Pool(22) as pool:
        from itertools import product
        for case,s in product(CONDITIONS[E],SEEDS):
            for sp in ('OOD','ID'):
                if raw(E,s,sp,case).exists():continue
                if any((ROOT/x).exists() for x in ('STOP','PAUSE')):raise SystemExit(8)
                jobs=[(task,i,sp,s,a,case) for i,task in enumerate(tasks) for a in FAMILIES]
                for j,_ in enumerate(pool.imap_unordered(worker,jobs),1):
                    if j%25==0:note(case,s,sp,j,len(jobs))
                merge(s,sp,case)
if __name__=='__main__':
    warnings.filterwarnings('ignore',category=UserWarning)
    main()
