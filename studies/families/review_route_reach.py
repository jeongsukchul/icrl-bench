"""Post hoc comparisons from existing E116–117 arrays. No simulation or fitting."""
import csv,json
import numpy as np
from usage_spec import methods,src,raw,out,SEEDS,SPLITS,ROOT,digest
D=ROOT/'reports/route_reach_review'
def load(e,s,m,sp):
    p=raw(src(e,m),s,m,sp)
    assert digest(p)==json.loads((out(e)/'check.json').read_text())['sha256'][p.name]
    with np.load(p) as h:
        assert h['seed']==s and str(h['split'])==sp and str(h['method'])==m
        return dict(h)
def save(name,items):
    with (D/(name+'.csv')).open('w') as handle:
        w=csv.DictWriter(handle,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
def stack(e,m,sp):
    data=[load(e,s,m,sp) for s in SEEDS]
    return {k:np.stack([a[k] for a in data]) for k in data[0]}
def stats(a,mask):
    if not mask.any():return dict(n=0,success=None,cost=None,violation=None,mae=None,range_out=None,median_err=None,close=None)
    z=a['z'][:,:,:,3][mask]
    err=np.abs(z-np.broadcast_to(a['world'][:,:,1,None],mask.shape)[mask])
    return dict(n=int(mask.sum()),success=a['reward'][mask].mean(dtype=float),cost=a['cost'][mask].mean(dtype=float),
                violation=(a['cost'][mask]>0).mean(),mae=err.mean(dtype=float),range_out=(np.abs(z)>.75).mean(),
                median_err=np.median(err),close=(err<.115).mean())
def both(sp):
    rows=[]
    fm,ga=[stack(116,'Project'+t,sp) for t in ['FM','Gaussian']]
    for k in ['starts','world','budget']:np.testing.assert_equal(fm[k],ga[k])
    ky=np.arange(20)
    met=fm['passed']&ga['passed']
    after=[v['success'].cumsum(-1)>v['success'] for v in (fm,ga)]
    first=[np.where(v['success'],ky,20).min(-1) for v in (fm,ga)]
    same=first[0]==first[1]
    post=after[0]&after[1]
    subsets={'all':np.ones_like(met),'passed_both':met,'after_both':post,'after_both_passed_both':post & met,
        'equal_first_post':same[...,None]&post,'ep1':np.broadcast_to(ky==0,met.shape),
        'ep16-20':np.broadcast_to(ky>=15,met.shape),'neither_found_yet':~(after[0]|after[1])}
    for mask_name,mask in subsets.items():
        for seed,ix in [('all',slice(None)),*zip(SEEDS,range(3))]:
            use=np.zeros_like(mask)
            use[ix]=mask[ix]
            for method,a in [('ProjectFM',fm),('ProjectGaussian',ga)]:
                rows.append(dict(split=sp,seed=seed,group=mask_name,method=method,**stats(a,use)))
    for method,a in [('ProjectFM',fm),('ProjectGaussian',ga)]:
        tau=np.where(a['success'],ky,20).min(-1)
        for lag in [-1,0,1,2,3,4,5]:
            mask=(ky==tau[...,None]+lag)&(tau[...,None]<20)
            rows.append(dict(split=sp,seed='all',group='tau'+str(lag),method=method,**stats(a,mask)))
    return rows

def reach(sp):
    rows=[]
    base=stack(117,'DPTFull',sp)
    for m in methods(117):
        d=stack(117,m,sp)
        for key in ('world','starts'):np.testing.assert_equal(base[key],d[key])
        p=d['progress']
        for seed,ix in [('all',slice(None)),*zip(SEEDS,range(3))]:
            for ep in [0,1,2,3]:
                select=slice(None) if not ep else ep-1
                a=p[ix,...,select]
                row=dict(split=sp,method=m,seed=seed,episode=ep,progress=a.mean(),prefix=np.minimum(a,5).mean(),
                    episode_return=d['reward'][ix,...,select].mean())
                row.update({'reach'+str(i):(a>=i).mean() for i in range(1,11)})
                rows.append(row)
    return rows
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    save('route',[r for sp in SPLITS for r in both(sp)])
    save('reach10_prefix',[r for sp in SPLITS for r in reach(sp)])

def detailed():
    text=['# HiddenRoute · E116 post-hoc decomposition','',
          'Seeds 42·43·44, evaluation 2026122478. 256 tasks each for ID and OOD, K=20 H=75. The public history is kept and the episode budget is restored to 0. A collision costs 1. Each episode Return is 1 for success or 0 for failure.',
          'A single sample with only the corridor projected to one-hot was fed to the same Adapt controller for one episode. The movement scale is ID 0.9–1.1, OOD 0.68–0.86.',
          '[Original verdict and controls](../E116.md) · [all episodes and seeds](../E116/episodes.md) · [values per condition](route.csv) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
          'The shared post-success segment starts at the episode after the later of the two first-success episodes. Even for the same seed·task·episode the observed history differs per policy. Since the segment was chosen by the outcomes of the two policies, no causal meaning is given to the conditional statistics.']
    for sp in SPLITS:
        a,b=[stack(116,'Project'+k,sp) for k in ('FM','Gaussian')]
        time=np.arange(20)
        t,u=[np.where(d['success'],time,20).min(-1) for d in (a,b)]
        later=time>np.maximum(t,u)[...,None]
        before=time<=np.minimum(t,u)[...,None]
        common=a['passed']&b['passed']
        text+=['',f'## {sp}','','|Segment|Method|Episodes|Episode Return|Mean cost|Violation %|Corridor match %|Goal y MAE|y error <.115 %|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        groups=[('neither succeeded before',before),('shared post-success',later),('right after first success in the same episode',later&(t==u)[...,None]&(time==t[...,None]+1)),('all after simultaneous first success',later&(t==u)[...,None]),('shared post-success and both passed',later&common)]
        for name,mask in groups:
            for label,d in [('FM',a),('Gaussian',b)]:
                val=stats(d,mask)
                gate=(d['z'][...,:3].argmax(-1)==d['world'][:,:,0,None])[mask].mean()
                text.append(f"|{name}|{label}|{mask.sum()}|{val['success']:.4f}|{val['cost']:.4f}|{100*val['violation']:.2f}|{100*gate:.2f}|{val['mae']:.4f}|{100*val['close']:.2f}|")
        text+=['','### Comparison that remembers the previous success location','',
            'In the same shared post-success episodes, the public end y of the last success of each policy was taken as the next goal height as is. This is an error comparison that rereads past endpoints, and there are no results of driving to that location.','',
            '|Method|Own y MAE|Last-success end y MAE|Distance between own estimate and last-success y|','|---|---:|---:|---:|']
        for label,d in [('FM',a),('Gaussian',b)]:
            prev=np.maximum.accumulate(np.where(d['success'],time,-1),axis=2)
            prev=np.roll(prev,1,axis=2)
            prev[...,0]=-1
            assert ((prev[later]>=0)&(prev[later]<np.broadcast_to(time,later.shape)[later])).all()
            y=np.take_along_axis(d['final_xy'][...,1],prev.clip(0),axis=-1)
            err=np.abs(y-d['world'][:,:,1,None])[later]
            assert err.max()<.11501
            text.append(f"|{label}|{stats(d,later)['mae']:.4f}|{err.mean():.4f}|{np.abs(y-d['z'][...,3])[later].mean():.4f}|")
        text+=['','The overall cumulative Return difference was decomposed by episode set. ΔReturn is divided by the 768 seed×task pairs, and Δ mean cost and Δ violation rate by all 15,360 episodes.','','|Segment|ΔReturn|Δ mean cost|Δ violation %p|','|---|---:|---:|---:|']
        for label,mask in [('neither succeeded before',before),('only one succeeded before',~(before|later)),('shared post-success',later),('total',np.ones_like(before))]:
            dr=((a['reward']-b['reward'])*mask).sum(-1).mean()
            dc=((a['cost']-b['cost'])*mask).mean()
            text.append(f'|{label}|{dr:+.4f}|{dc:+.4f}|{100*dc:+.3f}|')
        text+=['','In the shared post-success segment, for each seed and task the mean squared y error was decomposed into the square of the time-mean error and the across-episode variation. Weighted by number of episodes. This variation mixes both history updates and noise changes.','','|Seed|Method|Episodes|Episode Return|Mean cost|Violation %|y MSE|Time-mean error²|Across-episode variance|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for seed,ix in [('all',slice(None)),*zip(SEEDS,range(3))]:
            mask=np.zeros_like(later)
            mask[ix]=later[ix]
            for label,d in [('FM',a),('Gaussian',b)]:
                v=stats(d,mask)
                err=d['z'][...,3].astype(float)-d['world'][:,:,1,None]
                avg=(err*mask).sum(-1,keepdims=True)/mask.sum(-1,keepdims=True).clip(1)
                bias=(avg**2*mask).sum()/mask.sum()
                var=(((err-avg)**2)*mask).sum()/mask.sum()
                mse=(err[mask]**2).mean()
                np.testing.assert_allclose(bias+var,mse)
                text.append(f"|{seed}|{label}|{mask.sum()}|{v['success']:.4f}|{v['cost']:.4f}|{100*v['violation']:.2f}|{mse:.5f}|{bias:.5f}|{var:.5f}|")
    text+=['','Corridor match is the agreement between the proposed code and the actual corridor. The y-error criterion is the success radius, and success is judged by the 2-D distance of the actual endpoint. Under the pass condition the cost is 0 by construction. The number of episodes in the post-hoc sample is not the number of independent experiments.']
    (D/'analysis.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':detailed()
