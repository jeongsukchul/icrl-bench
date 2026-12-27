"""Unit tests for match checks, common task resampling and stopping boundaries."""
import unittest
from analysis import decide, ratios, bootstrap, BASELINES
from settings import SEEDS,SPLITS,np

def inputs():
    checks=[dict(method=m,split=sp,seed='pooled',median=.90,ratio=1.10,boundary=5,invalid=0)
            for m in BASELINES[:2] for sp in SPLITS]
    rows=[dict(base=m,split=sp,metric=metric,low=.01,high=.62,
              delta=.25 if metric=='R' else 1.,**{f's{s}':float(s!=42) for s in SEEDS})
          for m in BASELINES for sp in SPLITS for metric in ('R','C','V_pp')]
    return checks,rows

class Test(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(decide(*inputs())['두 대조 동시 우위'],'지지')
    def test_mismatch_before_rounding(self):
        c,r=inputs()
        c[1]['median']=.89999
        self.assertEqual(decide(c,r)['FM 대 ActionG'],'분산 불일치로 보류')
        self.assertEqual(decide(c,r)['두 대조 동시 우위'],'미확인')
    def test_safety(self):
        c,r=inputs()
        r[2]['delta']=1.01
        self.assertEqual(decide(c,r)['FM 대 ActionG'],'보류')
    def test_rejected(self):
        c,r=inputs()
        r[3].update(delta=.15,high=.249)
        self.assertEqual(decide(c,r)['FM 대 ActionG'],'0.25 이득 기각')
        c[1]['invalid']=1
        self.assertEqual(decide(c,r)['FM 대 ActionG'],'분산 불일치로 보류')
    def test_bootstrap(self):
        x=np.arange(120,dtype=float).reshape(5,8,3,1)
        out=bootstrap(x,'ID')
        self.assertEqual(out.shape,(2,3,1,2))
        np.testing.assert_allclose(np.diff(out,axis=1),1)
        self.assertTrue((out[0]<out[1]).all())

if __name__=='__main__':unittest.main()
