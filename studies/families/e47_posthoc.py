"""E47 descriptive decomposition. Reuse logged masks, actions and returns only."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
from e45 import B, D, weights, net

OUT=B/'reports/E47/paired'
OUT.mkdir(exist_ok=True)
SEEDS=(42,43,44)
METHODS=['Teacher','Exact','Point','Gaussian','FM']
def store(name,rows):
    with (OUT/(name+'.csv')).open('w') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def read(a,s):
    file=D/f'E47-{a}-{s}.npz'
    checks=json.loads((OUT.parent/'check.json').read_text())['sha256']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==checks[file.name]
    with np.load(file) as f:
        assert list(f['modes'])==METHODS and f['seed']==s
        return {k:f[k] for k in ('stats','first','goals','hazards','budget')}
def table():
    rows,episodes,geom=[],[],[]
    for arm in ['Original','BC','Multi','Single','Cost','Local']:
        data=[read(arm,s) for s in SEEDS]
        for d in data:
            for key in ('goals','hazards','budget'):
                np.testing.assert_array_equal(d[key],data[0][key])
        idx=np.arange(320)//32%2
        for si,split in enumerate(('ID','OOD')):
            ix=idx==si
            a=np.stack([d['stats'][:,ix] for d in data])
            f=np.stack([d['first'][:,ix] for d in data])
            b=data[0]['budget'][ix]
            x=np.stack([a[...,0],a[...,1],100*(a[...,1]>b[None,None,:,None,None])],-1).astype(float)
            prior=a[...,4].astype(int)+1
            count=np.array([bin(i).count('1') for i in range(16)])[prior]
            known=count==1
            assert (prior[...,0]==15).all() and (np.diff(count,axis=-1)<=0).all()
            assert ((prior&(1<<np.arange(4)[None,None,None,:,None]))!=0).all()
            np.testing.assert_array_equal(x[:,1][known[:,1]],x[:,0][known[:,1]])
            same=prior[:,3]==prior[:,4]
            groups={'ambiguous':same&~known[:,3],'resolved':same&known[:,3],'different':~same}
            assert (sum(groups.values())==1).all()
            groups.update(all=np.ones_like(same),first=np.broadcast_to(np.arange(20)==0,same.shape),
                          all_three_known=known[:,2:].all(1),fm_only_known=known[:,4]&~known[:,3],
                          gaussian_only_known=known[:,3]&~known[:,4],both_uncertain_diff=~same&~known[:,3]&~known[:,4])
            for label,mask in groups.items():
                for seed,sel in [('all',slice(None))]+[(s,slice(i,i+1)) for i,s in enumerate(SEEDS)]:
                    m=mask[sel]
                    if not m.any():continue
                    for mi,method in enumerate(METHODS):
                        if mi<3 and label not in ('all','first','all_three_known','resolved','ambiguous','different'):continue
                        y=x[sel,mi][m]
                        r,c,v=y.mean(0)
                        err=np.linalg.norm(f[sel,mi][m]-f[sel,0][m],axis=-1)
                        rows.append(dict(arm=arm,split=split,seed=seed,group=label,method=method,n=int(m.sum()),share=m.mean(),success=r,cost=c,viol_pct=v,first_action_L2=err.mean(),contribution_R=20*r*m.mean(),contribution_C=c*m.mean(),contribution_V=v*m.mean()))
            if arm!='Original':continue
            # Transparent accounting benchmark only. A known-at-start reset has identical physics and budget.
            for mi,name in enumerate(METHODS):
                for version in (['logged','resolved_reference'] if mi>=2 else ['logged']):
                    y=x[:,mi]
                    if version=='resolved_reference':
                        y=np.where(known[:,mi,...,None],x[:,0],y)
                    for seed,sel in [('all',slice(None))]+[(s,slice(i,i+1)) for i,s in enumerate(SEEDS)]:
                        u=y[sel].mean((0,1,2))
                        cs=u.cumsum(0)
                        for k,(r,c,v) in enumerate(u,1):
                            episodes.append(dict(split=split,seed=seed,method=name,version=version,k=k,success=r,cost=c,viol_pct=v,cumulative_return=cs[k-1,0],cumulative_cost=cs[k-1,1],mean_cost=cs[k-1,1]/k,cumulative_viol_pct=cs[k-1,2]/k))
            for s,d in zip(SEEDS,data):
                ctx=np.concatenate((d['goals'][:,:,None],np.broadcast_to(d['hazards'][:,None],(320,4,8,2))),2).reshape(320,4,18)/1.5
                z=net(weights(s),ctx,'encoder')
                for tag,u in [('raw',ctx),('teacher',z)]:
                    scale=np.sqrt(((u[idx==0]-u[idx==0].mean((0,1)))**2).sum(-1).mean())
                    j,k=np.triu_indices(4,1)
                    gap=np.linalg.norm(u[ix][:,j]-u[ix][:,k],axis=-1)/scale
                    geom.append(dict(seed=s,split=split,kind=tag,n=gap.size,scale=scale,minimum=gap.min(),median=np.median(gap),over02=(gap>.2).mean(),over04=(gap>.4).mean(),over08=(gap>.8).mean()))
    store('strata',rows)
    store('prefix',episodes)
    store('geometry',geom)
    for r in rows:
        if r['arm']=='Original' and r['seed']=='all' and r['group'] in ['all_three_known','fm_only_known','gaussian_only_known','both_uncertain_diff','resolved','ambiguous']:
            print(r['split'],r['group'],r['method'],r['n'],np.round([r[k] for k in ('success','cost','viol_pct','first_action_L2')],4))
    for r in episodes:
        if r['seed']=='all' and r['k']==20:print(r['split'],r['method'],r['version'],np.round([r[k] for k in ('cumulative_return','mean_cost','cumulative_viol_pct')],4))
if __name__=='__main__':table()

def timing():
    data=[read('Original',s) for s in SEEDS]
    rows=[]
    for si,sp in enumerate(['ID','OOD']):
        ix=np.arange(320)//32%2==si
        stats=np.stack([d['stats'][:,ix] for d in data])
        post=stats[...,5].astype(int)+1
        resolved=(post&(post-1))==0
        assert not (np.diff(resolved.astype(int),axis=-1)<0).any()
        assert (resolved[...,1:]>=resolved[...,:-1]).all()
        x=stats[...,4].astype(int)+1
        known=(x&(x-1))==0
        assert np.array_equal(known[...,1:],resolved[...,:-1])
        # For a censored first-confirmation time use the number of unresolved starts through 20.
        for m in (3,4):
            cum=resolved[:,m]
            starts=(~known[:,m]).sum(-1)
            for k in (1,2,5,10,20):
                print(sp,METHODS[m],k,'confirmed %',np.round(100*cum[...,k-1].mean(),3),'uncertain starts',round(starts.mean(),4))
        for method,other in [(3,4),(4,3)]:
            sel=known[:,method]&~known[:,other]
            print(sp,METHODS[method],'only',sel.sum(),'seed_tasks',sel.any(-1).sum(),'maps',sel.any((0,2,3)).sum())
        for what,v in [('uncertain_starts',known[:,3].astype(float)-known[:,4]),
                       ('return',stats[:,4,...,0]-stats[:,3,...,0]),
                       ('resolved_return',(stats[:,4,...,0]-stats[:,3,...,0])*(known[:,3]&known[:,4])),
                       ('resolved_reference_return',np.where(known[:,4],stats[:,0,...,0],stats[:,4,...,0])-np.where(known[:,3],stats[:,0,...,0],stats[:,3,...,0]))]:
            delta=v.sum(-1).mean((0,2)).reshape(5,32)
            b=np.random.default_rng(2026124748).integers(0,32,(2000,5,32))
            low,hi=np.quantile(delta[np.arange(5)[None,:,None],b].mean((1,2)),[.025,.975])
            vals=v.sum(-1).mean((1,2))
            rows.append(dict(split=sp,FM_minus_Gaussian=what,mean=delta.mean(),low=low,high=hi,s42=vals[0],s43=vals[1],s44=vals[2]))
    store('map_resampling',rows)
if __name__=='__main__':timing()
