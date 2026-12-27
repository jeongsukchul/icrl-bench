"""Check full empty-success population and gates without writing production data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import e50_summary as s,e50_report as r
import numpy as np

def check():
    x=np.zeros((3,256,3))
    d={key:x for key in s.product(s.RESETS,s.SPLITS)}
    assert s.judge(d,None)=='rejected'
    x[:,:,0]=1
    assert s.judge(d,None)=='passed'
    assert s.judge(d,{key:.012 for key in d})=='rejected'
    x[:,:,0]=.2
    assert s.judge(d,None)=='inconclusive'
    def dummy(seed,a,sp,reset):
        metrics={m:{k:np.zeros((256,20)) for k in ('return','cost','violation','discovered','prior_hit','length')}
                 for m in s.ARMS[a]}
        for v in metrics.values():v['length']+=75
        return metrics,sp,[dict(stage=stage,reset=reset,split=sp,method=m,seed=seed,episodes=5120 if stage=='all' else 0,
                reward=0,cost=0,over=0,steps=384000,sigma=0,z_dist_sum=0,post_count=0) for m in metrics for stage in ('all','later','after_safe','after_violation')],sp
    def end(e,lines,verdict,paths,jobs):
        assert len(paths)==36 and verdict=='rejected'
        rows=list(jobs())
        assert len(set(m['id'] for m,_ in rows))==66 and all(len(x)==20 for _,x in rows)
    with TemporaryDirectory() as tmp:
        with patch.multiple(s,OUT=Path(tmp),verify=dummy,report=end),patch.object(r,'verify',dummy):
            s.prepare()
            assert len((Path(tmp)/'by_seed.csv').read_text().splitlines())==2641
            print('Passed gates, 36 bundles, 2640 rows, 66 local run descriptors, null case.')
if __name__=='__main__':check()
