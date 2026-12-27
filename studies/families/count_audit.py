"""Recheck nested randomness up to the first action divergence and paired outcomes."""
import json
import sys
import numpy as np
from count_spec import (DARK,ID,ROOT,SEEDS,SOURCES,SPLITS,COUNTS,DIRECT,read,file,name,out)


def audit(s):
    folder=out(ID)/f's{s}'
    v=read(folder/'metrics.npz')
    jobs=json.loads((folder/'entries.json').read_text())
    assert len(jobs)==37
    for m,rows in jobs:
        receipt=json.loads((ROOT/'reports/wandb'/(m['id']+'.json')).read_text())
        assert receipt['length']==len(rows)==20 and receipt['sha']==m['config']['data_sha256']
    total=0
    for sp in SPLITS:
        for m in (*SOURCES,*DIRECT):
            previous=None
            for n in COUNTS if m in SOURCES else [0]:
                a=read(file(s,m,n,sp))
                r,c,b=a['reward'].astype(float),a['cost'].astype(float),a['budget']
                k=np.arange(1,21)
                vi=c>b
                values=np.stack([r,c,vi*100,r.cumsum(1),c.cumsum(1),c.cumsum(1)/k,vi.cumsum(1)*100/k],-1)
                np.testing.assert_allclose(values,v[sp+name(m,n)])
                if not n:continue
                ok=a['errors']<=.5
                idx=np.where(ok.any(2),ok.argmax(2),a['errors'].argmin(2))
                if DARK:idx=idx.repeat([2,16],axis=-1)
                np.testing.assert_array_equal(a['selected'],np.take_along_axis(a['draws'],idx[:,:,None],axis=2)[:,:,0])
                if previous is not None:
                    common=(a['selected']==previous['selected']).all(-1).cumprod(1).astype(bool)
                    before=np.column_stack([np.ones(256,bool),common[:,:-1]])
                    assert common[:,0].all()
                    total+=int(before.sum())
                    for key in ('draws','errors'):
                        np.testing.assert_allclose(a[key][:,:,:n//2][before],previous[key][before],rtol=0,atol=1e-6)
                    for key in ('reward','cost','length'):
                        np.testing.assert_array_equal(a[key][common],previous[key][common])
                previous=a
    msg=f's{s}: 74 raw arrays; 37 local W&B receipts; {total} paired prefixes; first episodes, eligible draws, selected values and outcomes verified.'
    (folder/'audit.txt').write_text(msg+'\n')
    print(msg,flush=True)


if __name__=='__main__':
    for s in map(int,sys.argv[1:]):audit(s)
