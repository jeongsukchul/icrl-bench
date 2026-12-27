"""Public negative-evidence memory uses completed observations only."""
import numpy as np
from eval_native_direct_z_coverage import CoverageMemory,RiskMemory,indices,GRID
from icrl_bench.context.estimators.native_direct_z import FRAME_SIZE,EVIDENCE_SIZE

def test_memory():
    B=2
    m=CoverageMemory(B)
    x=np.zeros((B,FRAME_SIZE+EVIDENCE_SIZE),np.float32)
    x[:,12:14]=[[.25,.35],[-.75,.5]]
    active=np.ones(B,bool)
    m.append(x,active)
    assert not m.visited.any()
    m.append(x,active)
    np.testing.assert_array_equal(m.visited.sum(1),[1,1])
    x[:,32]=1.;x[:,28]=1.;x[:,12:14]=[[.5,.2],[.8,.9]]
    m.append(x,active)
    np.testing.assert_array_equal(m.visited.sum(1),[1,1])
    r=RiskMemory(B);x[:]=0.;x[:,12:14]=[[.25,.35],[-.75,.5]]
    r.append(x,active)
    x[:,29]=[1.,0.]
    r.append(x,active)
    x[:,29]=0.
    out=r.append(x,active)
    assert np.isclose(r.contacts[0,indices(x[:1,12:14])[0]]/r.count[0,indices(x[:1,12:14])[0]],.5)
    assert r.contacts[1].sum()==0.
    assert out.shape==(B,FRAME_SIZE+EVIDENCE_SIZE+2*GRID*GRID+23)

if __name__=="__main__":
    test_memory()
    print("Public reward/cost observation memory causality and counts: PASS")
