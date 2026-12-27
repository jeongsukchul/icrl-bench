"""Descriptive checks on the realized E48 codes. No new draws."""
from e48_summary import *
def probes():
    rows=[]
    scales=[]
    for s in SEEDS:
        a,b=(dict(np.load(raw(g,s))) for g in GROUPS)
        pre=np.concatenate([a['stats'],b['stats']])[...,4]+1
        z=np.concatenate([a['startz'],b['startz']]).astype(float)
        act=np.concatenate([a['first'],b['first']])
        assert np.array_equal(a['scale'],b['scale'])
        np.testing.assert_allclose(z[0],np.repeat(z[0,:,:,0:1],20,axis=2),atol=1e-6)
        for side,sp in enumerate(SPLITS):
            idx=(np.arange(N)//32%2)==side
            single=(pre&(pre-1))==0
            for j,m in enumerate(MODES):
                known=single[j,idx]&single[2,idx]
                err=z[j,idx]-z[0,idx]
                ae=np.linalg.norm(act[j,idx]-act[0,idx],axis=-1)
                n=known.sum(-1)
                mu=(known[...,None]*err).sum(-2)/np.maximum(n[...,None],1)
                mse=np.mean(err[known]**2)
                scatter=np.mean(((err-mu[:,:,None,:])[known])**2)
                center=np.average(np.square(mu).mean(-1).ravel(),weights=n.ravel())
                np.testing.assert_allclose(mse,center+scatter,atol=1e-10)
                rows.append(dict(seed=s,split=sp,method=m,episodes=known.sum(),MSE=mse,center=center,
                                 scatter=scatter,act_L2=ae[known].mean(),clip_frac=(abs(z[j,idx][known])>=1).mean()))
            x=np.concatenate([(abs(a['goals'][idx,0])-.7)*4,a['hazards'][idx].reshape(-1,16)/1.5],1)
            p=dict(np.load(frozen(s)))
            mask=(np.arange(1,16)[:,None]&(1<<np.arange(4)))>0
            xx=np.concatenate([np.repeat(x[:,None],15,axis=1),np.broadcast_to(mask,(160,15,4))],-1)
            for j in range(3):
                xx=xx@p[f'Point{j}w']+p[f'Point{j}b']
                if j<2:xx=xx/(1+np.exp(-xx))
            true=(z[0,idx,:,0]-p['mean'])/p['std']
            mse=np.square(xx[:,:,None]-true[:,None]).mean(-1)
            target=(mse*mask[None]).sum(2)/mask.sum(1)
            for n in range(1,5):
                ix=mask.sum(1)==n
                scale=a['scale'][idx][:,ix]
                scales.append(dict(seed=s,split=sp,count=n,scale=scale.mean(),pred_mse=(scale**2).mean(),
                                   point_mse=target[:,ix].mean(),floor=(scale<=.05001).mean(),cap=(scale>=1.99999).mean()))
    csvout(O/'spread.csv',rows)
    csvout(O/'scale.csv',scales)
    lines=['# E48 · Estimation error and spread','',
           'Restricted to cases where, at the episode start, both the method and the baseline FM have a single candidate. Per model, map and direction, the per-coordinate mean squared error between the center of that episode sample and the Teacher, and the spread around the center, were computed and weighted by episode count. Because the starting pose changes, action error was compared each time with the Teacher of the same episode. Each condition goes through a different path, so this is distinct from a causal effect on the whole task. Zero spread does not guarantee recovery of the answer either.','',
           '[Per-seed error](spread.csv) · [Per-seed scale](scale.csv) · [Per-episode results](episodes.md)']
    for sp in SPLITS:
        lines+=['',f'## {sp}','','|Method|Confirmed common episodes|Code MSE|Center error|Spread|First action L2|Clip-boundary share|','|---|---:|---:|---:|---:|---:|---:|']
        for m in MODES:
            r=[v for v in rows if v['split']==sp and v['method']==m]
            w=[v['episodes'] for v in r]
            vals=[np.average([v[key] for v in r],weights=w) for key in ['MSE','center','scatter','act_L2','clip_frac']]
            lines.append(f'|{m}|{sum(w)}|'+''.join(f'{v:.5f}|' for v in vals))
        lines+=['','### Predicted scale check','',
                'All possible masks of the fixed evaluation maps were weighted equally per candidate count. The error against the frozen Point output was computed in the standardized training coordinates with the admissible goals placed uniformly. If the mean s² is smaller than the actual Point MSE, it underestimates on this distribution.','',
                '|Candidates|Mean s|Mean s²|Point MSE|Lower-bound share|Upper-bound share|','|---|---:|---:|---:|---:|---:|']
        for n in range(1,5):
            r=[v for v in scales if v['split']==sp and v['count']==n]
            lines.append(f'|{n}|'+''.join(f'{np.mean([v[key] for v in r]):.5f}|' for key in ['scale','pred_mse','point_mse','floor','cap']))
    (O/'diagnostics.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':probes()
