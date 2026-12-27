import unittest
import numpy as np
from functools import lru_cache
import alchemy_lookahead as a

def reference(mv,pay,x,colors):
    # Three equiprobable world types, fixed stone identities. Do not group identical slots.
    @lru_cache(None)
    def rec(s,x,c):
        stop=sum(max(0,int(pay[t])) for t in x)*len(s)
        options=[(stop,)*3]
        for j,col in enumerate(c):
            left=c[:j]+c[j+1:]
            for i,t in enumerate(x):
                results={w:int(mv[w,t,col]) for w in s}
                if set(results.values())=={t}:continue
                clair=free=ranked=0
                for u in set(results.values()):
                    worlds=tuple(w for w in s if results[w]==u)
                    end=x[:i]+(u,)+x[i+1:]
                    vals=rec(worlds,end,left)
                    free+=vals[2]
                    ranked+=vals[0]
                    clair+=sum(rec((w,),end,left)[2] for w in worlds)
                options.append((clair,free,ranked))
        top=max(opt[0] for opt in options)
        return (max(r for q,b,r in options if q==top),max(b for q,b,r in options if q==top),
            max(b for q,b,r in options))
    return (*rec((0,1,2),x,colors),sum(rec((w,),x,colors)[2] for w in range(3)))

class Lookahead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fns=[a.solver(a.P/'lookahead_plan.cpp','solve_rank'),a.solver(a.AUDIT,'check_rank')]
    def test_exhaustive(self):
        rng=np.random.default_rng(234)
        gaps=[]
        for _ in range(21):
            mv=np.broadcast_to(np.arange(8)[None,:,None],(3,8,6)).copy()
            mv[:,:,:3]=rng.integers(8,size=(3,8,3))
            x=tuple(rng.integers(4,size=3))
            colors=(0,1,2)
            pay=[-3,-1,-1,1,-1,1,1,15]
            expected=np.asarray(reference(mv,pay,x,colors))*16
            gaps.append(expected[2]-expected[0])
            w=dict(moves=np.repeat(mv,16,axis=0),stones=x,pay=pay,pots=list(colors)+9*[5])
            u,v=[f(w) for f in self.fns]
            a.calc(u)
            np.testing.assert_array_equal(u,v)
            np.testing.assert_array_equal(u[:4],expected)
        self.assertGreater(max(gaps),0)
    def test_terminal(self):
        mv=np.broadcast_to(np.arange(8)[None,:,None],(48,8,6)).copy()
        w=dict(moves=mv,stones=[7,7,7],pay=[-1]*7+[15],pots=[0]*12)
        for f in self.fns:
            np.testing.assert_array_equal(a.calc(f(w)),[45]*4+[0]*6)
    def test_gate(self):
        t=dict(mean=.5,lo=.01,hi=.8)
        q=dict(gap=t,first_gap=t)
        data=dict(ID=q,OOD=q)
        self.assertEqual(a.decide(data).count('supported'),2)
        t.update(lo=0)
        self.assertIn('on hold',a.decide(data))
        t.update(hi=.49,mean=.1)
        self.assertIn('below threshold',a.decide(data))
