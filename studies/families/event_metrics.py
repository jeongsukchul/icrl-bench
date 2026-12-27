"""Pair and verify complete split pairs before sending to local icrl-bench."""
import json,sys,time
import numpy as np
from event_spec import *
from shape_publish import package
DIAG=('unique','max_sum_change','minmax_tie','maxnll_tie','sumnll_tie','ref_distance','nll_per_event','finite')
EXTRA=('true_in_pool','consistent_in_pool','consistent_choice','consistent_rules')
def entry(i,s,title,rows):
    task,b,k,h=TASKS[ENV[i]][:4]
    train=title=='EventFit'
    src,n,r=next((c for c in CELLS if label(*c)==title),('direct',0,'direct'))
    base=label(src,n,'MaxNLL') if n else 'DPTFull'
    meta,_=package(f'E{i}',task+' EventTransfer',base,title,s,rows,environment=task,
                   eval_seed=ES[i],K=k,H=2 if i==162 else h,trials_per_split=b,retained_history=True,
                   proposal_count=n,proposal_source=src,score=r,protocol_sha=digest(PLAN),
                   required_baselines=list(DIRECT),evaluation_protocol=PLAN.name)
    meta['job_type']='train' if train else 'eval'
    meta['config'].update(comparison_suite=f'EventTransfer-E{i}',comparison_variable='score_source',
                          updates=3000 if train else 0,training_budget='3000 x 512' if train else 'frozen')
    meta['tags']+=['full-history','max-sum','paired',task]
    return meta,rows

def exact(d,idx):
    with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as f:
        r,t,z=(f[k] for k in ('r','t','physics'))
    w=d['world'][:,None]
    a=d['action']
    axis=d['order']
    np.testing.assert_array_equal(r[w,axis,a],d['reward'])
    observed=t[w,axis,a]
    fits=t[np.arange(48),axis[...,None],a[...,None]]==observed[...,None]
    before=np.ones_like(fits)
    before[:,1:]=np.logical_and.accumulate(fits[:,:-1],axis=1)
    ids=d['sig'].astype(int)
    assert ids.min()>=0 and ids.max()<48
    ok=np.take_along_axis(before,ids,-1)
    code=np.take_along_axis(ids,idx[...,None],-1)[...,0]
    np.testing.assert_array_equal(z[code],d['z'])
    return np.stack(((ids==w[...,None]).any(-1),ok.any(-1),
                     np.take_along_axis(ok,idx[...,None],-1)[...,0],before.sum(-1)),-1)

def verify(i,s,m,sp,common):
    path=raw(i,s,m,sp)
    assert digest(path)==path.with_suffix('.sha').read_text()
    with np.load(path) as f:d=dict(f)
    assert d['protocol']==digest(PLAN) and d['split']==sp and d['seed']==s and d['method']==m and d['eval_seed']==ES[i]
    for name in ('world','order' if i==162 else 'keys'):
        np.testing.assert_array_equal(common.setdefault(sp+name,d[name]),d[name])
    b,k,h=TASKS[ENV[i]][1:4]
    r,y,l=(d[a] for a in ('reward','success','length'))
    assert r.shape==y.shape==l.shape==(b,k) and np.isfinite(r).all() and (l>0).all() and (l<=h).all()
    np.testing.assert_array_equal(y,r==15 if i==162 else r>0)
    a=np.stack([r,y*100.,r.astype(float).cumsum(1),100.*y.cumsum(1)/np.arange(1,k+1),
                np.maximum.accumulate(y,1)*100.],-1)
    if m in DIRECT:return a,{}
    v=d['scores']
    assert np.isfinite(v).all() and np.isfinite(d['diag']).all() and np.isfinite(d['z']).all()
    np.testing.assert_array_equal(v.argmin(-1),d['ix'])
    np.testing.assert_allclose(v[:,:,0],np.maximum(.5,v[:,:,1]),atol=1e-6)
    np.testing.assert_allclose(v[:,:,1],1-np.exp(-v[:,:,2]),atol=1e-6)
    assert (v[:,:,3]+1.e-5>=v[:,:,2]).all() and not v[:,0,2:].any()
    rule=next(j for j,r in enumerate(RULES) if m.endswith(r))
    idx=d['ix'][...,rule]
    diag=dict(zip(DIAG,d['diag'].mean(0).T))
    if i==162:diag.update(zip(EXTRA,exact(d,idx).mean(0).T))
    return a,diag

FIELDS=('return','success','cumulative_return','mean_success','discovered')
def stream(i,s):
    guard(i)
    folder=out(i)/f's{s}'
    folder.mkdir(exist_ok=True)
    file=modeldir(i,s)/'EventFit.msgpack'
    cfg=json.loads(file.with_suffix('.json').read_text())
    assert digest(file)==cfg['sha'] and cfg['protocol']==digest(PLAN) and cfg['rows'][-1]['train/updates']==3000
    entries=[entry(i,s,'EventFit',cfg['rows'])]
    yield entries[0]
    common={}
    waiting=list(METHODS)
    start=time.monotonic()
    while waiting:
        guard(i)
        m=next((m for m in waiting if all(raw(i,s,m,sp).with_suffix('.sha').exists() for sp in SPLITS)),None)
        if not m:
            if time.monotonic()-start>7200:raise TimeoutError(waiting)
            time.sleep(3)
            continue
        waiting.remove(m)
        rows=[{} for k in range(TASKS[ENV[i]][2])]
        for sp in SPLITS:
            a,diag=verify(i,s,m,sp,common)
            common[sp+m]=a
            for k,values in enumerate(a.mean(0)):
                row=dict(zip(FIELDS,values))
                row.update({name:vec[k] for name,vec in diag.items()})
                rows[k].update({sp+'/'+name:float(v) for name,v in row.items()})
                rows[k][sp+'/episode']=k+1
        entries.append(entry(i,s,m,rows))
        yield entries[-1]
    write(folder/'metrics.npz',**common)
    (folder/'entries.json').write_text(json.dumps(entries,allow_nan=False))
if __name__=='__main__':
    from e40_stream import main
    main(lambda:stream(*map(int,sys.argv[1:])))
