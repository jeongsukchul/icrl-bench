"""Check realized trajectories before streaming one frozen policy and seed per run."""
import time,sys
from functools import lru_cache
from itertools import product
import numpy as np
from reuse_spec import *
from results import curves,csvout
from shape_publish import package,report

def arms(e):
    return METHODS if e=='E51' else METHODS+('FMFixedNoise','GaussianFixedNoise')

eq=np.testing.assert_array_equal

def check_push(d,s,case,sp):
    from mw_fit import predict,W
    poses=d['poses']
    noise=d['noise']
    N,K,H=DIM['E51']
    assert poses.shape==(N,K,6)
    assert np.all(np.linalg.norm(poses[:,:,:2]-poses[:,:,3:5],axis=-1)>=.15)
    assert np.all(np.abs(poses[:,:,0]-poses[:,0:1,0])<=.020001)
    assert (np.ptp(poses[:,:,0],axis=1)==0).all()==(case=='Fixed')
    assert (np.abs(poses[:,:,3])<=.1).all() if sp=='ID' else np.all((abs(poses[:,:,3])>=.11)&(abs(poses[:,:,3])<=.15))
    with np.load(W/'train-collect-31.npz') as train:
        assert (np.linalg.norm(poses[:,None,0,3:5]-train['targets'][None,:,:],axis=-1)>1e-8).all()
    for i in range(N):
        eq(noise[i],np.random.default_rng([ES['E51'],i,s]).standard_normal((K+1,2)))
    hit=d['success']
    hist=d['summary']
    goals=d['goals']
    eq(hit,hist[:,:,:,9]==10)
    np.testing.assert_allclose(d['reward'],hist[:,:,:,8].astype(float)*H,atol=.0005)
    tape=d['commands']
    assert tape.shape==(len(METHODS),N,K,H,4) and np.isfinite(tape).all() and abs(tape).max()<=1
    simulated=d['simulated']
    for m,name in enumerate(METHODS):
        fam,mode=divmod(m,5)
        base=5*fam
        first=np.where(hit[base].any(1),hit[base].argmax(1),K)
        prefix=np.arange(K)<=first[:,None]
        eq(simulated[m],~prefix if mode else np.ones_like(prefix))
        for value in (goals,tape,hist,hit,d['reward']):
            eq(value[m][prefix],value[base][prefix])
        for i in range(N):
            for k in range(K):
                if mode and prefix[i,k]:continue
                if mode in (3,4):
                    eq(goals[m,i,k],goals[base,i,first[i]])
                    if mode==4:eq(tape[m,i,k],tape[base,i,first[i]])
                else:
                    pick=first[i] if mode==1 else K if mode==2 else k
                    h=hist[m,i].copy()
                    h[k:]=0
                    z=predict(('fm','gaussian','mean')[fam],s,h,k,None,noise[i,pick])
                    eq(goals[m,i,k],[0.,.85]+np.array([.10,.05])*np.clip(z,-1.6,1.6))
    return poses,noise,int(simulated.sum())*H

def check_axis(d,s,sp):
    N,K,H=DIM['E52']
    order=d['order']
    axis=order.repeat(48,0)
    truth=np.tile(np.arange(48),32)
    rows=np.arange(N)
    hit=d['success']
    token=d['token']
    act=d['action']
    prev=d['previous']
    pick=d['pick']
    reward=d['reward']
    state=d['state']
    outcome=d['outcome']
    assert np.isfinite(token).all()
    eq(hit,reward==15)
    assert ((act>=0)&(act<6)).all()
    with np.load(models('E52',s)[2]) as rawdata:
        sim={k:rawdata[k] for k in rawdata.files}
    for m,name in enumerate(arms('E52')):
        idx=np.tile(sim['init'][-1],32)
        first=np.full((N,3),K)
        for k in range(K):
            a=axis[:,k]
            b=act[m,:,k]
            old=first[rows,a]
            seen=old<k
            eq(state[m,:,k],idx)
            eq(prev[m,:,k],old)
            expected=np.where(seen&name.endswith('Hold'),old,np.where(seen&name.endswith('Random'),K+a,k))
            eq(pick[m,:,k],np.zeros(N) if name.endswith('FixedNoise') else expected)
            if name.endswith('Z'):
                eq(token[m,seen,k],token[m,seen,old[seen]])
            if name.endswith('Replay'):
                eq(b[seen],act[m,seen,old[seen]])
                assert hit[m,seen,k].all()
            r=sim['r'][truth,a,b]
            y=sim['t'][truth,a,b]
            eq(reward[m,:,k],r)
            eq(outcome[m,:,k],y)
            idx=sim['nxt'][idx,a,b,y]
            assert (idx>=0).all() and sim['mask'][idx,truth].all()
            first[rows,a]=np.where(~seen&(r==15),k,old)
        if m<10:
            base=5*(m//5)
            shared=np.cumsum(prev[base]<K,axis=1)==0
            for v in (act,reward,outcome,state,token):eq(v[m][shared],v[base][shared])
    return order,np.concatenate([d['noise'].ravel(),d['gumbel'].ravel()]),hit.size*H

@lru_cache(None)
def checked(e,s,sp,case):
    n,k,h=DIM[e]
    with np.load(raw(e,s,sp,case)) as d:
        eq(d['methods'],arms(e))
        eq(d['hashes'],hashes(e,s))
        assert int(d['seed'])==s and int(d['eval_seed'])==ES[e] and str(d['split'])==sp and str(d['case'])==case
        r=d['reward'].astype(float)
        success=d['success']
        assert r.shape==success.shape==(len(arms(e)),n,k) and np.isfinite(r).all()
        layout,noise,count=check_push(d,s,case,sp) if e=='E51' else check_axis(d,s,sp)
    return r,success,layout,noise,count

def metrics(r,success):
    v=curves({'return':r,'success':100.*success,'discovered':100.*(success.cumsum(1)>0)})
    v['cumulative_success']=v['success'].cumsum()/100
    return v

def jobs_for(e,s,case):
    n,k,h=DIM[e]
    for i,name in enumerate(arms(e)):
        rows=[{} for _ in range(k)]
        for sp in SPLITS:
            r,y=checked(e,s,sp,case)[:2]
            v=metrics(r[i],y[i])
            for b,row in enumerate(rows):
                row[sp+'/episode']=b+1
                row.update({sp+'/'+key:float(a[b]) for key,a in v.items()})
        ref='GaussianBase' if name.startswith('Gaussian') else 'FMBase'
        meta,_=package(e,TITLE[e],case+ref,case+name,s,rows,protocol=protocol(e).stem,eval_seed=ES[e],
                      K=k,H=h,trials_per_split=n,retained_history=True,task=TITLE[e],condition=case,
                      nfe=16 if name.startswith('FM') else 0,student_actor_training=False)
        meta['job_type']='eval'
        meta['config'].update(comparison_variable='success_reuse',training_budget='frozen '+('E28' if e=='E51' else 'E11'))
        yield meta,rows

def jobs_reuse(e):
    for s,case in product(SEEDS,CONDITIONS[e]):
        yield from jobs_for(e,s,case)

def stream(e):
    from e40_stream import main
    pending=list(product(SEEDS,CONDITIONS[e]))
    end=time.monotonic()+10800
    while pending and time.monotonic()<end:
        for s,case in list(pending):
            if all(raw(e,s,sp,case).exists() for sp in SPLITS):
                main(lambda:list(jobs_for(e,s,case)))
                pending.remove((s,case))
        if pending:time.sleep(10)
    assert not pending

if __name__=='__main__':stream(sys.argv[1])
