"""E16. The only classifier inputs are the shared pre-action evidence, visible axis and two proposals."""
from pathlib import Path
import numpy as np
import json
from common import ROOT, SEEDS, INFO_METHODS, digest
from score import eval_metrics, interval, csvfile, COLUMNS, load, top

def pre_scores(tab,idx,axis,actions):
    support=tab['mask'][idx].astype(bool)
    prob=support/support.sum(-1,keepdims=True)
    def calc(a):
        outcomes=tab['t'][:,axis,a].T
        probs=np.stack([(prob*(outcomes==j)).sum(-1) for j in range(8)],1)
        entropy=-(probs*np.log2(np.maximum(probs,1e-30))).sum(-1)
        rew=(tab['r'][:,axis,a].T*prob).sum(-1)
        return entropy,rew
    dh,dr=np.diff(np.stack([calc(a) for a in actions]),axis=0)[0]
    return np.round(dh,12),np.round(dr,12)

def scores(tab,z):
    state=z['index']
    axis=np.repeat(z['order'],48,axis=0)
    ix=(state,axis,z['action'],z['outcome'])
    nxt=tab['nxt'][ix]
    np.testing.assert_array_equal(nxt[:,:,:-1],state[:,:,1:])
    np.testing.assert_array_equal(state[:,:,0],np.tile(tab['init'][-1],(2,32)))
    np.testing.assert_array_equal(state[0,:,5],state[1,:,5])
    for rep in range(32):
        sl=slice(48*rep,48*(rep+1))
        ids=state[0,sl,5]
        for key in np.unique(ids):
            mask=np.flatnonzero(ids==key)
            np.testing.assert_array_equal(mask,np.flatnonzero(tab['mask'][key]))
            assert (np.ptp(z['action'][:,sl,5][:,mask],axis=1)==0).all()
    h,r=pre_scores(tab,state[0,:,5],axis[:,5],z['action'][:,:,5])
    p=np.stack([np.zeros_like(h),np.ones_like(h),np.full_like(h,.25),top(r),top(h)])
    assert np.allclose(p.mean(1),[0,1,.25,.25,.25])
    return h,r,p

def main():
    exp='E16'
    folder=ROOT/'reports'/exp
    folder.mkdir(exist_ok=True,parents=True)
    tab=dict(np.load(ROOT.parent/'alchemy_p9_1216/control.npz'))
    curves,summary,cons,overlaps=[],[],[],[]
    manifest={}
    for sp in ['ID','OOD']:
        outcomes=[]
        reference=None
        for seed in SEEDS:
            name=f'{exp}-{seed}-{sp}.npz'
            z=load(exp,seed,sp)
            assert json.loads(str(z['provenance']))['engine']==digest(Path(__file__).with_name('E15.py'))
            if reference is None:reference=z
            for field in ['order','noise','gumbel','world']:
                np.testing.assert_array_equal(reference[field],z[field])
            with np.load(ROOT/'raw'/f'E15-{seed}-{sp}.npz') as prior:
                assert not np.array_equal(prior['noise'],z['noise'])
            manifest[name]=digest(ROOT/'raw'/name)
            h,r,p=scores(tab,z)
            np.savez_compressed(folder/f'{seed}-{sp}.npz',prob=p,methods=INFO_METHODS,info=h,instant=r)
            overlaps.append(dict(seed=seed,split=sp,overlap_pct=100*np.minimum(p[-2],p[-1]).sum()/p[-1].sum(),
                                 info_positive_reward_nonpositive=int(((h>0)&(r<=0)).sum())))
            outcomes.append(eval_metrics(p,z)[:,:,:,0])
        v=np.stack(outcomes)
        for i,method in enumerate(INFO_METHODS):
            for s,a in list(zip(SEEDS,v[:,i]))+[('mean',v[:,i].mean(0))]:
                mean=a.mean(0)
                for j,b in enumerate(mean,1):
                    row=dict(split=sp,method=method,seed=s,k=j,switch_pct=[0,100,25,25,25][i],
                             **{c:'NA' for c in COLUMNS})
                    row.update({'return':b,'cumulative_return':mean[:j].sum()})
                    curves.append(row)
                summary.append(dict(**row,ep6=mean[5],later=mean[6:].sum()))
        for i,method in enumerate(INFO_METHODS[:-1]):
            d=v[:,-1]-v[:,i]
            late=d[:,:,6:].sum(-1)
            lo,hi=interval(late,exp)
            cons.append(dict(split=sp,baseline=method,delta=late.mean(),low=lo,high=hi,
                             **{f's{s}':float(x) for s,x in zip(SEEDS,late.mean(1))},
                             immediate=d[:,:,5].mean(),later=late.mean(),total=d.sum(-1).mean(),cost='NA',violation='NA'))
    main=[x for x in cons if x['baseline'] in ['random25','reward25']]
    ok=all((x['low']>0 and all(x[f's{s}']>0 for s in SEEDS)) if x['split']=='OOD' else x['delta']>=0 for x in main)
    bad=any(x['high']<0 and all(x[f's{s}']<0 for s in SEEDS) for x in main if x['split']=='OOD')
    verdict='supported' if ok else 'rejected' if bad else 'on hold'
    for name,rows in [('curves',curves),('summary',summary),('contrasts',cons),('overlap',overlaps)]:
        csvfile(folder/f'{name}.csv',rows)
    (folder/'verified.json').write_text(json.dumps(dict(verdict=verdict,manifest=manifest),ensure_ascii=False,indent=2))
    print(verdict)
if __name__=='__main__':main()
