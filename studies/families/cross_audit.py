"""Reconstruct the registered estimate directly from raw arrays, outside the report code."""
import json
import numpy as np

from cross_success import A, BASE, DONORS, E, ES, METHODS, N, SEEDS, SPLITS, cell, digest, out, raw, write


def audit():
    folder = out(E)
    hashes = json.loads((folder/'check.json').read_text())['sha256']
    assert len(hashes) == 216
    result = {}
    for split in SPLITS:
        summary = [row.split('|')[1:-1] for row in (folder/'summary.md').read_text().splitlines() if row.startswith('|'+split+'|')]
        assert len(summary)==36
        gap = {}
        for _,donor,recipient,*stats in summary:
            total = []
            for seed in SEEDS:
                f=cell(seed,donor,recipient,split)
                assert digest(f)==hashes[f.name]
                with np.load(f) as v, np.load(raw(BASE,seed,donor,split)) as old:
                    t=np.argmax(old['reward']>0,axis=1)
                    t[old['reward'].sum(1)==0]=20
                    r,c=v['reward'],v['cost']
                    assert r.shape==c.shape==(N,20)
                    np.testing.assert_array_equal(c,c>0)
                    later=np.arange(20)>t[:,None]
                    np.testing.assert_array_equal(~later,v['common'])
                    idx=np.nonzero(t<19)[0]
                    y=r[idx,t[idx]+1]
                    cost=c[idx,t[idx]+1]
                    if recipient in (A,'FM'):
                        gap[seed,donor,recipient]=dict(zip(idx,y.astype(float)))
                    total.append([r.sum(),c.sum(),(t<20).sum(),len(idx),later.sum(),r[later].sum(),c[later].sum(),y.sum(),cost.sum()])
            r,c,hit,size,n,rs,cs,r1,c1=np.sum(total,0)
            b=N*len(SEEDS)
            actual=[r/b,c/(20*b),5*c/b,100*hit/b,size,n,100*rs/n,cs/n,100*cs/n,100*r1/size,c1/size,100*c1/size]
            np.testing.assert_allclose(actual,np.array(stats,float),rtol=0,atol=.000051)
        # Independently calculate the interaction using matched map IDs.
        diffs=[]
        for seed in SEEDS:
            row=[]
            for donor in DONORS:
                aa,af,da,df=(gap[seed,h,m] for h in (A,donor) for m in (A,'FM'))
                ids=aa.keys() & af.keys() & da.keys() & df.keys()
                row.append(100*np.mean([aa[j]-af[j]-da[j]+df[j] for j in ids]))
            diffs.append(np.mean(row))
        main=next(t for t in (folder/'interactions.md').read_text().splitlines() if t.startswith('|'+split+'|Primary contrast'))
        np.testing.assert_allclose(np.mean(diffs),float(main.split('|')[4]),atol=.000051)
        result[split]=dict(seed_pp=diffs,primary_pp=np.mean(diffs))
    write(folder/'cross_audit.json',eval_seed=ES,verified_files=len(hashes),verified_summary_rows=72,**result)
    print(result)

if __name__=='__main__':
    audit()
