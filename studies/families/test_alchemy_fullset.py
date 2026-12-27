import unittest
import numpy as np
import alchemy_fullset as a
class Fullset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fns=[a.solver(a.P/'fullset_plan.cpp','adaptive'),a.solver(a.AUDIT,'audit')]
    def test_empty(self):
        mv=np.tile(np.arange(8)[None,:,None],(48,1,6))
        w=dict(moves=mv,pay=[15,1,-1,-1,-1,-1,-1,-1],stones=[0,1,2],pots=[0]*12)
        for f in self.fns:
            v=f(w)
            np.testing.assert_array_equal(v,[16*int(m).bit_count() for m in a.MASKS])
            np.testing.assert_array_equal(a.calc(v),[16,16,16,0,0,0,0])
    def test_last_bit(self):
        mv=np.tile(np.arange(8)[None,:,None],(48,1,6))
        mv[-1,0,0]=7
        w=dict(moves=mv,pay=[-1]*7+[15],stones=[0,0,0],pots=[0]*12)
        for f in self.fns:
            v=f(w)
            self.assertEqual((v[0],v[6],v[54],v.sum()),(45,45,45,135))
    def test_opposed(self):
        mv=np.tile(np.arange(8)[None,:,None],(48,1,6))
        mv[:24,0,0]=7
        mv[24:,1,0]=7
        w=dict(moves=mv,pay=[-1]*7+[15],stones=[0,1,2],pots=[0]+[1]*11)
        for f in self.fns:
            np.testing.assert_array_equal(a.calc(f(w)),[7.5,15,15,7.5,0,7.5,1])
    def test_rule(self):
        d={'total':{'mean':.50,'lo':.1,'hi':.6},'remaining':{'mean':.49},'group_gain':{'lo':.001}}
        t=dict(ID=d,OOD=d)
        self.assertTrue(a.decide(t).startswith('supported'))
        d['group_gain']['lo']=0
        self.assertTrue(a.decide(t).startswith('on hold'))
        d['total']['hi']=.49
        self.assertTrue(a.decide(t).startswith('below threshold'))
