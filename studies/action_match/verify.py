"""Recompute metrics from retained episodes and compare all intervals via independent indexing."""
import hashlib
from settings import *
from tables import read_rows

def verify():
    integrity()
    record=read(REPORT/'verified.json')
    for table,h in record['tables'].items(): assert h==sha(REPORT/table)
    rows=read_rows(REPORT/'curves.csv')
    ix={(r['split'],r['method'],r['seed'],int(r['k'])):r for r in rows}
    fields=['reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation']
    assert len(rows)==len(ix)==960
    pairs=read_rows(REPORT/'contrasts.csv')
    checks=read_rows(REPORT/'checks.csv')
    ref={}
    for split,sp in enumerate(SPLITS):
        episodes=[]
        val={2:[],3:[]}
        for s in SEEDS:
            records=[]
            for st in STREAM[sp]:
                p=output(s,sp,st)
                assert sha(p)==record['files'][p.name]
                with np.load(p,allow_pickle=False) as a:
                    for k in ('noise','action_noise','seeds','layouts','budgets'):
                        h=hashlib.sha256(a[k].tobytes()).hexdigest()
                        assert h==ref.setdefault((k,st),h)
                    r,c=a['reward'],a['cost']
                    v=(c>a['budgets'][None,:,None]).astype(float)*100
                    records.append(np.stack((r,c,v),axis=3))
                    miss=(r[0,:,:5]==0).all(1)
                    gate=miss[:,None] & (np.arange(20)>=5)
                    z,pair=a['chosen'],a['proposals']
                    for i in (0,1,2,3):
                        expected=pair[i,:,:,0].copy()
                        if i==1: expected[gate]=pair[i,:,:,1][gate]
                        keep=~gate if i==2 else np.ones_like(gate)
                        np.testing.assert_array_equal(z[i][keep],expected[keep])
                    for i in val:
                        val[i].append(a['diagnostics'][i-2][gate].astype(float))
            episodes.append(np.concatenate(records,axis=1))
        arr=np.stack(episodes)
        assert arr.shape==(5,4,512,20,3)
        for i,m in enumerate(METHODS):
            for k in range(1,21):
                x=arr[:,i,:,:k]
                values=np.column_stack([x[:,:,-1].mean(1),x.sum(2).mean(1)[:,:2],x.mean((1,2))[:,1:]])
                for s,expected in zip([*SEEDS,'mean'],np.vstack((values,values.mean(0)))):
                    line=ix[sp,m,str(s),k]
                    np.testing.assert_allclose(expected,[float(line[f]) for f in fields],rtol=0,atol=1e-10)
        for i in val:
            d=np.vstack(val[i])
            target=d[:,6:8].sum(1)
            played=d[:,4:6].sum(1)
            rec=next(r for r in checks if r['split']==sp and r['seed']=='pooled' and r['method']==METHODS[i])
            np.testing.assert_allclose([np.median(played[target>0]/target[target>0]),played.sum()/target.sum(),
                       np.mean(np.isclose(d[:,0],.03125,rtol=1e-6,atol=0) | np.isclose(d[:,0],64.,rtol=1e-6,atol=0))*100],
                       [float(rec[f]) for f in ('median','ratio','boundary')])
        total=arr.sum(3)/np.array([1,20,20])
        delta=total[:,1:2]-total[:,[2,3,0]]
        # Direct gathers resample whole policies and whole paired worlds.
        rng=np.random.default_rng([EVAL,2222,split])
        reps=[]
        for _ in range(50):
            t=rng.integers(512,size=(100,512))
            s=rng.integers(5,size=(100,5))
            reps.append(np.take_along_axis(delta.transpose(0,2,1,3)[s],t[:,None,:,None,None],axis=2).mean((1,2)))
        ci=np.quantile(np.concatenate(reps),[.025,.975],axis=0)
        for i,m in enumerate(('ActionG','HeadG','GG')):
            for j,k in enumerate(('R','C','V_pp')):
                row=next(d for d in pairs if d['base']==m and d['split']==sp and d['metric']==k)
                np.testing.assert_allclose([delta[:,i,:,j].mean(),*ci[:,i,j]],
                            [float(row[f]) for f in ('delta','low','high')],rtol=0,atol=1e-10)
    store(REPORT/'independent.json',dict(checked=True,curves=len(rows),crossed_intervals=len(pairs),draws=5000))
    print('960 episode rows and 18 crossed intervals verified.')

if __name__=='__main__':verify()
