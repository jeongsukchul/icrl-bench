import itertools
import unittest
import numpy as np
from alchemy_public_ties import Prior
import alchemy_representative_383 as m

class TestRepresentative(unittest.TestCase):
    def test_archive(self):
        p=Prior()
        for sp in m.SPLITS:
            with np.load(m.out(177)/(sp+'.npz')) as f:z=dict(f)
            vals=[]
            for i in range(128):
                r={k:v[i] for k,v in z.items() if v.ndim}
                d=m.evaluate(p,r)
                m.verify(p,d)
                vals.append(d['metrics'][m.KEYS.index('pred')])
                if d['versions'][1]==d['versions'][2]:
                    np.testing.assert_allclose(d['opt'][0],d['opt'][3])
                if i==0:
                    d['opt'][0,0]+=0.01
                    with self.assertRaises(AssertionError):m.verify(p,d)
            self.assertEqual(sum(x>1e-9 for x in vals),0 if sp=='ID' else 8)
            self.assertAlmostEqual(np.mean(vals),0 if sp=='ID' else .09900752,places=7)

    def test_subsets(self):
        for k in range(1,7):
            for seq in itertools.combinations_with_replacement(range(4),k):
                vals=np.array(seq[::-1])
                for b in range(1,k+1):
                    exact=np.zeros(k)
                    for js in itertools.combinations(range(k),b):
                        a=np.array(js)
                        win=a[vals[a]==vals[a].max()]
                        exact[win]+=1/len(win)
                    np.testing.assert_allclose(m.matched(vals,b),exact/exact.sum(),rtol=0,atol=1e-12)

    def test_decision(self):
        for n,mean,lo,hi,im,want in [
            (19,.2,.01,.3,.1,'on hold'),(20,.05,.001,.1,.1,'supported'),(20,.049,.03,.051,.1,'on hold'),
            (30,.02,.01,.049,.1,'practical size below threshold'),(30,.09,0,.1,.1,'on hold'),(30,.09,.01,.1,0,'on hold')]:
            t={s:{k:dict(mean=mean if s=='OOD' else im,lo=lo,hi=hi) for k in ['gain','score_gain']} for s in m.SPLITS}
            for k in ('strict','strict_score'):t['OOD'][k]={'mean':n/m.N}
            self.assertEqual(m.decide(t),f"realized loss of the reaction-representative restriction {want} · realized loss of the score-representative restriction {want if want=='supported' else 'test not entered'}")
            t['OOD']['strict_score']['mean']=0.
            if want=='supported':self.assertTrue(m.decide(t).endswith('restriction on hold'))
if __name__=='__main__':unittest.main()
