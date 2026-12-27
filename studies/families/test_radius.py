import unittest
from radius_rules import *
from radius_gpu import parse_pilot

class TestRadius(unittest.TestCase):
    def test_pilot(self):
        self.assertEqual(parse_pilot('info\nE371_PROOF='+'a'*64+'\n'),'a'*64)
        with self.assertRaises(ValueError):parse_pilot('a'*64)
    def test_walk(self):
        for d in (10,20):
            x,a=collection(np.random.default_rng(1),d,1)
            np.testing.assert_array_equal(x[:,1:],np.clip(x[:,:-1]+MOVES[a],0,d-1))
    def test_branch(self):
        x=np.zeros((1,6,2),int)
        v,t,r,o,g=branch_values(x,10)
        self.assertTrue((v[0,[0,2]]>=7).all())
        self.assertEqual(t[0,0],8)
        self.assertAlmostEqual(v[0,0],v[0,2])
        self.assertEqual(g.tolist(),[[2,-1,2,-1]])
        self.assertEqual(r[0,0],12)
        np.testing.assert_array_equal(r,o)
        x=np.array([[[0,0],[0,1],[1,1],[2,1],[2,0],[1,0],[0,0]]])
        self.assertTrue((local_info(x,10)[1]<0).all())
    def test_pair(self):
        v=np.array([[[8,4,0,0],[5,7,0,0]]])
        g=np.where(v>0,v,-1)
        args=(v,v,g,np.abs(g)*0+np.where(v>0,1,-1),g)
        q=scores(None,'Reach',*args)
        for name,val in dict(own=7.5,swap=4.5,gain=3,straight_gain=3,common=6.5,best=7.5,room=1).items():
            np.testing.assert_allclose(q[name],val)
        for m in ('Uniform','Open','FM8'):
            logits=np.zeros((1,2,5))
            logits[:,:,2:]=999
            np.testing.assert_allclose(scores(logits,m,*args)['own'],6)
    def test_rules(self):
        ks=contrasts('Reach',['Uniform','Open'])+contrasts('FM8',['Reach','Open','Uniform','Point','Gaussian8','DPT','ASTEROID'])
        q={sp:{k:dict(mean=.08,lo=.01,hi=.11,seeds=[.08]*3) for k in ks} for sp in ('ID','OOD')}
        self.assertTrue(verdict({'Hard':q}).endswith('advantage supported'))
        q['OOD']['Reach/straight_gain']['seeds'][0]=0
        self.assertIn('on hold',verdict({'Hard':q}))
        q['OOD']['Reach/straight_gain']['hi']=.079
        self.assertIn('below',verdict({'Hard':q}))
        self.assertIn('not entered',verdict({'Hard':q}))

class RadiusDirect(unittest.TestCase):
    def test_direct_policy_draw_preserves_batch(self):
        import ast
        from pathlib import Path
        # Run the exact no-estimator branch without loading JAX or requesting a device.
        def assignment(file,name):
            tree=ast.parse(Path(__file__).with_name(file).read_text())
            return next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and
                        any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
        from types import SimpleNamespace
        expr=assignment('radius_gpu.py','est')
        mem=eval(compile(ast.Expression(expr),'radius_gpu.py','eval'),
                 dict(agent=SimpleNamespace(est=None),tokens=np.empty((7,50,13))))
        tree=ast.parse(Path(__file__).with_name('prefix_model.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='draw')
        ns={'j':np}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'prefix_model.py','exec'),ns)
        self.assertEqual(ns['draw'](None,None,mem,None,None,1,None).shape,(7,0,1))
