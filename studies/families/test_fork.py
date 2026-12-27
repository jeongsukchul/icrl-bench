import unittest
from fork_rules import *
from fork_gpu import parse_pilot

class TestFork(unittest.TestCase):
    def test_pilot(self):
        self.assertEqual(parse_pilot('info\nE370_PROOF='+'a'*64+'\n'),'a'*64)
        with self.assertRaises(ValueError):parse_pilot('a'*64)
    def test_walk(self):
        for d in (10,20):
            x,a=collection(np.random.default_rng(1),d,1)
            np.testing.assert_array_equal(x[:,1:],np.clip(x[:,:-1]+MOVES[a],0,d-1))
    def test_branch(self):
        x=np.zeros((1,6,2),int)
        v,g=branch_values(x,10)
        self.assertTrue((v[0,[0,2]]>=7).all())
        self.assertAlmostEqual(v[0,0],v[0,2])
        self.assertEqual(g.tolist(),[[2,-1,2,-1]])
        x=np.array([[[0,0],[0,1],[1,1],[2,1],[2,0],[1,0],[0,0]]])
        self.assertFalse(options(x,10).any())
    def test_pair(self):
        v=np.zeros((2,N,4))
        v[:,::2,:2]=[8,4]
        v[:,1::2,:2]=[5,7]
        g=np.where(v>0,v,-1)
        q=scores(None,v,g,'Degree')
        for name,val in dict(own=7.5,swap=4.5,gain=3,common=6.5,best=7.5,room=1).items():
            np.testing.assert_allclose(q[name],val)
        np.testing.assert_allclose(scores(None,v,g,'Uniform')['own'],6)
        logits=np.zeros((2,N,5))
        logits[:,:,2:]=999
        np.testing.assert_allclose(scores(logits,v,g,'FM8')['own'],6)
    def test_rules(self):
        ks=['FM8/gain']+['FM8-'+m+'/own' for m in ('Degree','Point','Gaussian8','DPT','ASTEROID','Uniform')]
        q={sp:{k:dict(mean=.08,lo=.01,hi=.11,seeds=[.08]*3) for k in ks} for sp in ('ID','OOD')}
        self.assertTrue(verdict({'Hard':q}).endswith('advantage supported'))
        q['OOD']['FM8/gain']['seeds'][0]=0
        self.assertIn('on hold',verdict({'Hard':q}))
        q['OOD']['FM8/gain']['hi']=.079
        self.assertIn('below practical size',verdict({'Hard':q}))
        self.assertIn('not entered',verdict({'Hard':q}))

class ForkDirect(unittest.TestCase):
    def test_direct_policy_draw_preserves_batch(self):
        import ast
        from pathlib import Path
        # Run the exact no-estimator branch without loading JAX or requesting a device.
        def assignment(file,name):
            tree=ast.parse(Path(__file__).with_name(file).read_text())
            return next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and
                        any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
        from types import SimpleNamespace
        expr=assignment('fork_gpu.py','est')
        mem=eval(compile(ast.Expression(expr),'fork_gpu.py','eval'),
                 dict(agent=SimpleNamespace(est=None),tokens=np.empty((7,50,13))))
        tree=ast.parse(Path(__file__).with_name('prefix_model.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='draw')
        ns={'j':np}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'prefix_model.py','exec'),ns)
        self.assertEqual(ns['draw'](None,None,mem,None,None,1,None).shape,(7,0,1))
