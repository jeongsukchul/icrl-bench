from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import e49_summary as s,e49_report as r
import numpy as np

def test_null():
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        def sample(seed,a,sp):
            return d/f'{a}-{seed}-{sp}.npz'
        def dummy(seed,a,sp):
            return {m: {k:np.zeros((256,20)) for k in ('return','cost','violation','discovered','prior_hit')} for m in r.ARMS[a]},'test'
        def end(e,lines,verdict,paths,jobs):
            assert verdict=='rejected' and len(paths)==18
            for a in r.ARMS:
                for meta,rows in r.eval_jobs(42,a):
                    assert len(rows)==20
        for a in r.ARMS:
            for seed in r.SEEDS:
                for sp in r.SPLITS:
                    np.savez(sample(seed,a,sp),length=np.ones(2))
        with patch.multiple(s,OUT=d,verify=dummy,raw=sample,report=end),patch.object(r,'verify',dummy):
            s.prepare()
            assert len((d/'by_seed.csv').read_text().splitlines())==961
            print('Temporary synthetic null case passed. No production writes.')
if __name__=='__main__':test_null()
