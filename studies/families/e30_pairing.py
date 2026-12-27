"""Post hoc label-shuffle check, using only the fixed held-out draws."""
import sys
from common import *
from results import outdir,csvout
from e30_layout import layout_stats
D=outdir('E30')
def compare(seed):
    begin=time.monotonic()
    while not (D/f'context-done-{seed}.json').exists():
        if (ROOT/'STOP').exists() or (ROOT/'PAUSE').exists() or time.monotonic()-begin>14400:raise SystemExit(8)
        time.sleep(10)
    rng=np.random.default_rng([2026122430,901])
    order=rng.permutation(82)
    inv=order.argsort()
    shifts=np.concatenate([rng.permutation(np.arange(1,82)) for _ in range(7)])[:512]
    idx=order[(inv[:,None]+shifts[None,:])%82]
    assert (idx!=np.arange(82)[:,None]).all()
    np.testing.assert_array_equal(np.sort(idx,axis=0),np.broadcast_to(np.arange(82)[:,None],idx.shape))
    rows=[]
    for m,path in [('G','gaussian'),('FM16','fm')]:
        with np.load(D/f'draws-{path}-{seed}.npz') as store:
            draws,truth,ids,hit=store['points'][0],store['layout'],store['ids'],store['hit']
        mismatched=truth[idx]
        true=np.broadcast_to(truth[:,None,:],mismatched.shape)
        assert draws.shape==(82,5,512,18)
        for u in range(5):
            x=draws[:,u]
            dist={}
            for key,y in [('own',true),('other',mismatched)]:
                dist['goal_'+key]=np.linalg.norm(x[:,:,:2]-y[:,:,:2],axis=-1).mean(1)
                dist['hazard_'+key]=layout_stats(x,y)['matched'].reshape(82,512).mean(1)
            for i,layout_id in enumerate(ids):
                rows.append(dict(seed=seed,method=m,task=int(layout_id),pct=25*u,found=int(hit[i,u]),
                                **{key:float(v[i]) for key,v in dist.items()}))
            note(seed,m,u*25,{k:round(float(x.mean()),5) for k,x in dist.items()})
    csvout(D/f'pairing-{seed}.csv',rows)
    write(D/f'pairing-{seed}.json',assignments=idx.tolist(),n=len(rows))
def summary():
    import csv
    rows=[]
    for seed in [42,43,44]:
        with (D/f'pairing-{seed}.csv').open() as fp:rows+=list(csv.DictReader(fp))
    assert len(rows)==3*2*82*5
    doc=['# E30 · Error when the pairing of histories and maps is swapped','',
         'An exploratory analysis added after confirming the layout violations of seed 42. The existing 82 test histories, seeds 42–44 and 512 draws were fixed, and the ground-truth maps used only for scoring were swapped. Each draw index was paired one-to-one with a different task. Each task was compared with the other 81 tasks 6 or 7 times. The same pairing was used across seeds and methods.','',
         'Hazard zones are the mean distance after optimal assignment. Gain is the other-map error minus the original-map error. The unit is m. Positive means closer to the actual layout. This result alone cannot isolate a specific signal or cause.','',
         '|History|Method|Goal original|Goal other map|Goal gain|Hazard original|Hazard other map|Hazard gain|Hazard gain by seed|',
         '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for k in range(0,101,25):
        for m in ('G','FM16'):
            a=[r for r in rows if r['method']==m and int(r['pct'])==k]
            assert len(a)==246
            def avg(key,subset=a):return np.mean([float(r[key]) for r in subset])
            g,h=avg('goal_own'),avg('goal_other')
            x,y=avg('hazard_own'),avg('hazard_other')
            gains=[]
            for s in [42,43,44]:
                b=[r for r in a if int(r['seed'])==s]
                gains.append(f"{avg('hazard_other',b)-avg('hazard_own',b):+.4f}")
            doc.append(f"|{k}%|{m}|{g:.4f}|{h:.4f}|{h-g:+.4f}|{x:.4f}|{y:.4f}|{y-x:+.4f}|{' / '.join(gains)}|")
    (D/'pairing.md').write_text('\n'.join(doc)+'\n')
    note(*doc[-2:])
if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:compare(int(sys.argv[1]))
