"""CPU tests without any policy evaluation, scheduler activation or network I/O."""
import unittest
from unittest.mock import patch
import numpy as np
from decision import schedules,values,top,operators
from paths import A,ROOT,ES,read
import dispatch
import student_stats as st
import analyze

class DecisionTests(unittest.TestCase):
    def test_schedule(self):
        law=schedules('ID')
        self.assertEqual(law[(0,1,2,0,1,2)],{0:1/3,1:1/3,2:1/3})
        self.assertEqual(law[(0,1,2,0,1,2,0,1)],{2:1.})
        self.assertTrue(all(abs(sum(v.values())-1)<1e-12 for v in schedules('OOD').values()))
    def test_known_rule(self):
        table=dict(np.load(A/'alchemy_p9_1216/control.npz'))
        r,h,ops=operators(table)
        n=len(table['mask'])
        q=values((0,1,2,2,0,1),schedules('ID'),ops,r,[np.zeros((5,n,3,6))])
        idx=table['init'][0]
        np.testing.assert_allclose(q[idx,:,0],r[1,idx]+60.)
        np.testing.assert_allclose(h[:,idx],0.)
        np.testing.assert_allclose(q[idx,:,1],r[1,idx]+4*r[:,idx].mean((0,2))[:,None])
    def test_ties(self):
        p,count=top(np.array([0.,1.,0.,0.,0.,0.,0.,0.]))
        self.assertEqual(count,7)
        self.assertTrue(np.isclose(p.sum(),2.) and p[1]==1.)
    def test_stale_after_early_success(self):
        from timing import previous
        values=np.arange(12).reshape(1,3,4,1)
        live=np.array([[[1,1,0,0],[1,0,0,0],[1,1,1,1]]],bool)
        np.testing.assert_array_equal(previous(values,live)[live,0],[0,0,1,4,8,9,10])
    def test_gate(self):
        with patch.object(dispatch,'read',return_value={'E04':{'completed':None,'verified':14,'target':18}}):
            self.assertFalse(dispatch.ready())

    def test_closed_loop_and_early_termination(self):
        shape=(6,256,20)
        l=np.full(shape,75)
        l[:,0,0]=1
        valid=8*np.arange(10)<l[0,:,:,None]
        valid[:,0,0]=False
        cost=np.zeros(shape)
        cost[:,0,0]=2
        def fake(f):
            arm,s,sp=f.stem.split('-')
            return dict(tag=arm[3:],seed=int(s),split=sp,source=st.sha(st.HERE/'student.py'),
                reward=(l==1).astype(float),cost=cost,length=l,valid=valid,budgets=np.ones(256),layouts=np.arange(256)[:,None,None],seeds=[1],
                actor_error=np.zeros(shape+(10,)),latent_error=np.zeros(shape+(10,)),sha=1,teacher=1,adapter=1,
                eval_seed=ES['E10'],methods=st.MODES,code_error=0.,idx=np.zeros(1),alt=np.ones(1),donor=np.arange(256)^1)
        def curves(sp,label,d):
            self.assertTrue(np.isclose(d['cumulative_violation'][:,:,-1].mean(),100/(256*20)))
            self.assertTrue(np.isnan(d['prefix_action_mse'][0,0,0]))
            self.assertTrue(np.isfinite(d['prefix_action_mse'][0,0,1]))
        def contrast(*args):
            return {k:0 for k in ('delta','low','high','s42','s43','s44')}
        with patch.object(st,'read',return_value=dict(checkpoint_sha256=1,teacher_sha256=1,adapter_sha256=1)):
            self.assertEqual(st.evaluate(fake,curves,contrast,[]),{'goal':'rejected','raw':'rejected'})
if __name__=='__main__':unittest.main()
