import unittest
import numpy as np
from functools import lru_cache
import alchemy_ties as a

def reference(mv,pay,x,colors):
    @lru_cache(None)
    def rec(s,x,c):
        stop=sum(max(0,int(pay[t])) for t in x)*len(s)
        actions=[(stop,len(s)**2,np.full(4,stop,dtype=float))]
        for j,col in enumerate(c):
            left=c[:j]+c[j+1:]
            for t in sorted(set(x)):
                results={w:int(mv[w,t,col]) for w in s}
                if set(results.values())=={t}:continue
                q=ambiguity=0
                sums=np.zeros(4)
                for u in set(results.values()):
                    worlds=tuple(w for w in s if results[w]==u)
                    end=list(x)
                    end[end.index(t)]=u
                    end=tuple(end)
                    sums+=rec(worlds,end,left)
                    q+=sum(rec((w,),end,left)[3] for w in worlds)
                    ambiguity+=len(worlds)**2
                actions.append((q,ambiguity,sums))
        ties=[opt for opt in actions if opt[0]==max(a[0] for a in actions)]
        filt=[opt for opt in ties if opt[1]==min(a[1] for a in ties)]
        return np.array([np.mean([v[2][0] for v in ties]),np.mean([v[2][1] for v in filt]),
                         max(v[2][2] for v in ties),max(v[2][3] for v in actions)])
    return rec((0,1,2),x,colors)
class Ties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fns=[a.solver(a.P/'ties_plan.cpp','ties_plan'),a.solver(a.AUDIT,'ties_audit')]
    def test_exhaustive(self):
        rng=np.random.default_rng(359)
        gaps=[]
        for _ in range(24):
            mv=np.broadcast_to(np.arange(8)[None,:,None],(3,8,6)).copy()
            mv[:,:,:3]=rng.integers(8,size=(3,8,3))
            x=tuple(rng.integers(4,size=3))
            colors=(0,1,2)
            pay=[-3,-1,-1,1,-1,1,1,15]
            expected=reference(mv,pay,x,colors)*16
            gaps.append(abs(expected[1]-expected[0]))
            w=dict(moves=np.repeat(mv,16,axis=0),stones=x,pay=pay,pots=list(colors)+9*[5])
            (v,r),(w2,s)=[f(w) for f in self.fns]
            a.calc(v,r,w['pots'])
            np.testing.assert_array_equal(r,s)
            for actual in (v,w2):np.testing.assert_allclose(actual,expected,atol=1e-9,rtol=0)
        self.assertGreater(max(gaps),0)
    def test_gate(self):
        x=dict(mean=.5,lo=.01,hi=.8)
        q=dict(six=dict(mean=.25),six_gap=x,excess=x,gini_gain=x)
        data=dict(ID=q,OOD=q)
        self.assertEqual(a.decide(data).count('supported'),2)
        x.update(lo=0)
        self.assertIn('on hold',a.decide(data))
        x.update(hi=.49,mean=.1)
        self.assertEqual(a.decide(data).count('below threshold'),2)
        q['six']['mean']=.95
        self.assertIn('insufficient samples',a.decide(data))
    def test_groups(self):
        stats=a.aggregate({(sp,i):np.array([0,0,1,1,float(i<32),0,0,0,0,float(i<32)]) for sp,i in a.JOBS})
        self.assertEqual(stats['OOD']['excess']['lo'],1)
        self.assertEqual(stats['ID']['gap']['mean'],.25)
