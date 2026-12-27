"""Recompute per-task metrics, publish each seed with its own W&B records."""
from aggregation_spec import *
from shape_publish import package,report
from matched_report import bymap,table,row
import sys

def forks(s,sp):
    d=read(raw(154,s,'Fork',sp))
    f=original(s,sp)
    assert d['source']==digest(raw(153,s,'Fork',sp)) and d['protocol']==digest(PLAN)
    assert d['weights']==digest(modeldir(154,s)/'FitPool.msgpack')
    lane,k=f['lane'],f['k']
    assert np.array_equal(k,d['k']) and np.array_equal(lane,d['lane'])
    assert np.isfinite(d['truth']).all() and np.isfinite(d['risk']).all()
    np.testing.assert_array_equal(d['truth'][...,0]>0,f['truth_score']>.5)
    rep=f['replacement']
    v={m:np.column_stack([f[m][:,:2],np.zeros((len(k),3))]) for m in DIRECT}
    for i,h in enumerate(HEADS):
        z,pot=f[h+'proposal'],f[h+'potential']
        assert np.array_equal(d['risk'][:,8*i:8*i+8,:,0]>0,f[h+'score']>.5)
        for a,m in enumerate(SCORES):
            bad=(d['risk'][:,8*i:8*i+8,:,a]>0)&(z!=rep[:,None,:])
            if a==0:np.testing.assert_array_equal(f[h+'bad'],bad)
            alloc=allocate(z,rep,bad)
            for name,kind in [('Base','Base'),(m,'Target'),(m+'Shuffle','Matched')]:
                w=alloc[kind]
                r,c=(w[...,None]*pot[...,:2]).sum(2).mean(1).T
                ga=w[:,:,[1,3]].sum(2).mean(1)
                yy=w[:,:,[2,3]].sum(2).mean(1)
                v[name+h]=np.column_stack([r,c,ga,yy,w[:,:,3].mean(1)])
            gap=v[m+h]-v[m+'Shuffle'+h]
            np.testing.assert_allclose(gap[:,2:],0.,atol=1e-12)
            if h=='Point':np.testing.assert_allclose(gap,0.,atol=1e-12)
    with np.load(out(153)/f's{s}/maps.npz') as old:
        for h in HEADS:
            for new,prev in (('Base','Base'),('Max','Target'),('MaxShuffle','Matched')):
                np.testing.assert_allclose(bymap(lane,v[new+h],k>1)[:,:2],old[sp+prev+h][:,:2],atol=1e-10)
    rec={}
    for name,vals in v.items():
        r,c=vals[:,:2].T
        cum=f['past_cost']+c
        rec[name]=np.column_stack([r,c,100*c,r,cum,cum/k,100*cum/k,vals[:,2:],np.zeros((len(k),2))])
    return lane,k,rec,d['truth']>0

def loops(s,sp):
    d=read(raw(155,s,'Loop',sp))
    assert d['protocol']==digest(PLAN) and list(d['names'])==methods(155)
    assert not d['budget'].any() and d['seed']==s and d['split']==sp
    r,c=d['reward'],d['cost']
    assert np.isin(r+c,[0,1]).all() and r.shape==(25,256,20)
    lane,k=np.indices((256,20))
    k+=1
    rec={}
    for i,m in enumerate(methods(155)):
        a=read(raw(155,s,m,sp))
        assert a['method']==m and a['eval_seed']==ES[155] and a['protocol']==digest(PLAN)
        for key in ('reward','cost','length','budget','pair'):
            if key in a:np.testing.assert_array_equal(a[key],d[key][i])
        for key in ('world','starts'):np.testing.assert_array_equal(a[key],d[key])
        pair=d['pair'][i]
        ga,yy=pair[:,:,4],pair[:,:,5]
        fallback=pair[:,:,6:8].any(2)
        if m not in DIRECT:
            assert np.array_equal(pair[:,:,:2]!=pair[:,:,2:4],pair[:,:,4:6].astype(bool))
        R,C=r[i].cumsum(1),c[i].cumsum(1)
        rec[m]=np.stack([r[i],c[i],100.*c[i],R,C,C/k,100.*C/k,ga,yy,ga*yy,fallback,fallback*c[i]],-1).reshape(-1,12)
    return lane.ravel(),k.ravel(),rec,None

FIELDS=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','gate_edit','goal_edit','joint_edit','fallback','fallback_cost_sum')
def entry(i,s,m,rows,train=False):
    h=next((h for h in HEADS if m.endswith(h)),None)
    title='HiddenRoute same-history aggregation' if i==154 else 'HiddenRoute consecutive aggregation'
    meta,_=package(f'E{i}',title,'Max'+(h or 'FM'),m,s,rows,environment='HiddenRoute',
        eval_seed=ES[i],K=20,H=75,retained_history=True,trials_per_split=256,required_baselines=list(DIRECT),
        protocol_sha=digest(PLAN),evaluation_protocol='failure forks' if i==154 else '20 consecutive episodes')
    meta['config'].update(comparison_suite=f'Aggregation-E{i}',comparison_variable='aggregation',
        training_budget='2000 x 128 pairs' if train else 'frozen',updates=2000 if train else 0,
        attempt=2 if i==154 and s<=45 and not train else 1)
    meta['job_type']='train' if train else 'eval'
    meta['tags']+=['HiddenRoute','evidence-aggregation','paired-history' if i==154 else 'closed-loop']
    return meta,rows

def seed(i,s):
    guard(i)
    folder=out(i)/f's{s}'
    folder.mkdir(exist_ok=True)
    jobs={m:[{} for _ in range(20)] for m in methods(i)}
    store={}
    for sp in SPLITS:
        lane,k,rec,truth=(forks if i==154 else loops)(s,sp)
        names=methods(i)
        assert set(rec)==set(names)
        rows=np.stack([rec[m] for m in names])
        sel=k>1 if i==154 else k==20
        store[sp+'maps']=np.stack([bymap(lane,a,sel) for a in rows])
        curves=[]
        for t in range(1,21):
            tk=k==t
            metrics=rows[:,tk].mean(1)
            curves.append(metrics)
            for name,meas in zip(names,metrics):
                part=jobs[name][t-1]
                part.update({sp+'/'+f:float(x) for f,x in zip(FIELDS,meas)})
                part.update({sp+'/episode':t,sp+'/n':int(tk.sum())})
        store[sp+'curves']=np.stack(curves,1)
        store[sp+'n']=np.bincount(k,minlength=21)[1:]
        if i==154:
            store[sp+'false']=np.stack([truth[k==t].mean(0) for t in range(1,21)])
        else:
            store[sp+'diag']=np.stack([rows[:,:,10:].reshape(len(names),256,20,2).sum((1,2))[:,0],
                     rows[:,:,11].sum(1)],1)
            r=rows[:,:,0].reshape(len(names),256,20)
            post=(r.cumsum(2)-r)>0
            first=np.where(r.any(2),r.argmax(2)+1,21)
            store[sp+'discovery']=np.stack([(first<=5).mean(1),(first<=20).mean(1),post.sum((1,2)),
                (post*r).sum((1,2)),(21-first).mean(1),((1-r)*post).sum((1,2))/256],1)
            np.testing.assert_allclose((21-first).mean(1)-((1-r)*post).sum((1,2))/256,r.sum(2).mean(1))
        store[sp+'sha']=digest(raw(i,s,'Fork' if i==154 else 'Loop',sp))
    result=[entry(i,s,m,r) for m,r in jobs.items()]
    if i==154:
        logs=json.loads((modeldir(i,s)/'FitPool.json').read_text())['rows']
        result.append(entry(i,s,'FitPool',logs,True))
    save(folder/'summary.npz',**store)
    write(folder/'jobs.json',records=result)
    note('metrics verified',i,s)
    return result

if __name__=='__main__':
    import time
    from e40_stream import main
    i,s=map(int,sys.argv[1:])
    path=raw(i,s,'Fork' if i==154 else 'Loop','OOD').with_suffix('.sha')
    for _ in range(300):
        if path.exists():break
        time.sleep(4)
    result=seed(i,s)
    main(lambda:result)
