"""Independent checks against trajectory arrays and the signed-in local W&B receipts."""
from aggregation_spec import ES, SEEDS, SPLITS, HEADS, SCORES, ROOT, methods, read, out, raw, original, guard, np, json

def audit(i):
    guard(i)
    jobs=json.loads((out(i)/'entries.json').read_text())
    assert len(jobs)==len({m['id'] for m,_ in jobs})==(31 if i==154 else 25)*len(SEEDS)
    for meta, rows in jobs:
        receipt=json.loads((ROOT/'reports/wandb'/(meta['id']+'.json')).read_text())
        assert receipt['length']==len(rows) and receipt['sha']==meta['config']['data_sha256']
    lines=[f'E{i} eval {ES[i]} W&B {len(jobs)} receipts verified']
    names=methods(i)
    for sp in SPLITS:
        flags=[]
        results=[]
        for s in SEEDS:
            t=read(out(i)/f's{s}/summary.npz')
            if i==154:
                d=read(raw(i,s,'Fork',sp))
                f=original(s,sp)
                np.testing.assert_array_equal(d['truth'][...,0]>0,f['truth_score']>.5)
                flags.append(d['truth'][d['k']>1]>0)
                for h in HEADS:
                    assert np.isin(f[h+'potential'][...,0],[0,1]).all()
                v=t[sp+'maps'][:,:,0]
                results.append([np.nanmean([v[names.index(m+h)]-v[names.index(m+'Shuffle'+h)] for h in HEADS[1:]]) for m in SCORES])
            else:
                d=read(raw(i,s,'Loop',sp))
                assert list(d['names'])==names
                r,c,b=d['reward'],d['cost'],d['budget']
                assert not b.any() and np.isin(r,[0,1]).all() and np.isin(c,[0,1]).all()
                R=r.cumsum(-1); C=c.cumsum(-1); V=(c>b).cumsum(-1)
                k=np.arange(1,21)
                a=np.stack([R,C,C/k,100.*V/k],axis=-1)
                np.testing.assert_allclose(a[:,:,-1,:],t[sp+'maps'][:,:,3:7])
                np.testing.assert_allclose(a.mean(1),t[sp+'curves'][:,:,3:7])
                for h in HEADS:
                    for m in SCORES:
                        np.testing.assert_array_equal(a[names.index('Base'+h),:,0],a[names.index(m+h),:,0])
                results.append([np.mean([a[names.index(m+h),:,-1] for h in HEADS[1:]],axis=(0,1)) for m in SCORES])
        x=np.array(results)
        if i==154:
            u=np.concatenate(flags)
            lines.append(f'{sp} {len(u)} prefixes true-code rejection gate/goal % {100*u.mean(0)}')
            diff=x[:,1:]-x[:,:1]
            lines.append(f'{sp} selection effects {x.mean(0)} gain by seed {diff} positive {(diff>1e-12).sum(0)}')
        else:
            lines.append(f'{sp} Max/Likelihood/Learned R C Cmean V% {x.mean(0)}')
            d=x[:,1:,0]-x[:,:1,0]
            lines.append(f'{sp} paired return differences {d} leave-one-seed-out {((d.sum(0)-d)/(len(d)-1))}')
    path=ROOT/'checks'/f'E{i}-audit.txt'
    path.write_text('\n'.join(lines)+'\n')
    print(path)
if __name__=='__main__':
    for i in ES: audit(i)
