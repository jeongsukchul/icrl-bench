import numpy as np
import unittest
import alchemy_older_382 as m
from alchemy_public_ties import Prior
p=Prior()

def check_replay(sp):
    with np.load(m.out(177)/(sp+'.npz')) as f:z=dict(f)
    diff=[]
    for i in range(128):
        r={k:v[i] for k,v in z.items() if v.ndim}
        d=m.evaluate(p,r)
        m.verify(p,d)
        diff.append(d['metrics'][9])
        if i==0:
            d['opt'][0,0]=~d['opt'][0,0]
            with np.testing.assert_raises(AssertionError):m.verify(p,d)
    assert sum(diff)==(3 if sp=='ID' else 9)

def check_masks():
    a=np.arange(15); a[3]=a[0]
    recent,exact,changed,full=m.evidence(a,np.arange(12),[1,2,7],[2,7])
    assert not recent.any() and exact.sum()==2 and exact[2] and exact[7]
    assert not changed[0] and changed[1:].all() and full.all()

cases=[
   (19,.2,.01,.3,.1,'on hold'),(20,.05,.001,.1,.1,'supported'),(20,.049,.03,.051,.1,'on hold'),
   (30,.02,.01,.049,.1,'practical size below threshold'),(30,.09,0,.1,.1,'on hold'),(30,.09,.01,.1,0,'on hold')]
def check_rule(n,mean,lo,hi,im,want):
    t={s:{k:dict(mean=mean if s=='OOD' else im,lo=lo,hi=hi) for k in ['gain','null_gain']} for s in m.SPLITS}
    for k in ('strict','strict_null'):t['OOD'][k]={'mean':n/m.N}
    assert m.decide(t)==f"value of past reactions beyond the same state and color {want} · value of additional no-change reactions {want if want=='supported' else 'test not entered'}"

class TestHistory(unittest.TestCase):
    def test_id(self):check_replay('ID')
    def test_ood(self):check_replay('OOD')
    def test_masks(self):check_masks()
    def test_decision(self):
        for case in cases:
            with self.subTest(case=case):check_rule(*case)
if __name__=='__main__':unittest.main()
