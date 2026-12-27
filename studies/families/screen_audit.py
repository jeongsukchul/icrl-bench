"""Post hoc independent replay checks, contrasts and attrition summaries."""
from screen_world import *
from results import csvout
from common import note
D=REPO/'research/evidence/20261220_adaptation'
pairs=[]
for e in TASKS:
 for sp in SPLITS:
    if e==71:
        root=REPO/'runs/xland_z64'
        assert not set(np.load(root/'train.npz')['ids'])&set(np.load(root/f'{sp}.npz')['ids'])
        for s in SEEDS:
            v=np.load(root/f'eval-920/{sp}-{s}.npz')['teacher_code']
            if v.ndim==3:v=v[:,0]
            assert np.min(np.linalg.norm(v-np.roll(v,1,0),axis=-1))>1
    for a in models:
        contrasts=[('True','Swap'),('Base','Clear')] if e==71 else [('RelationBase','FrozenBase'),('RelationHold','FrozenHold'),('RelationHold','OfflineHold'),('RelationBase','OfflineBase')]
        for one,two in contrasts:
            diff=[];ident=[]
            for s in SEEDS:
                with np.load(path(e,s,a+one,sp)) as x,np.load(path(e,s,a+two,sp)) as y:
                    dif=x['success']*1.-y['success']
                    ident.append(int((dif!=0).sum()))
                    diff.append(dif.mean(1)*100)
            d=np.mean(diff,0)
            lo,hi=np.quantile(np.random.default_rng(es(e)).choice(d,(2000,len(d))).mean(1),[.025,.975])
            pairs.append(dict(e=e,split=sp,method=a,one=one,two=two,delta=d.mean(),lo=lo,hi=hi,changed=sum(ident)))
csvout(D/'extra_contrasts.csv',pairs)
for e in (73,74):
 for sp in SPLITS:
    w=World(e,sp)
    count=0
    for s in SEEDS:
     for a in ('True','fmOfflineBase','gaussianFrozenBase','gaussianRelationBase'):
        with np.load(path(e,s,a,sp)) as x:
         for k in range(3):
            idx=np.array([(s+5*k)%64])
            w.checked=False
            summary,r,y,_,_=w.roll(idx,k,x['plan'][idx,k])
            np.testing.assert_allclose(r,x['reward'][idx,k],atol=1e-6)
            assert bool(y[0])==bool(x['success'][idx,k][0])
            # Judge the final goal directly from the native task and current fingertip sequence via the independent replay.
            assert bool(w.finished)==bool(y[0])
            count+=1
    note(e,sp,count,'native trajectory matches')
