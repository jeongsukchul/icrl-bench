import unittest
from axis_rules import *
from axis_gpu import parse_pilot

class TestAxis(unittest.TestCase):
    def test_pilot(self):
        self.assertEqual(parse_pilot('info\nE369_PROOF='+'a'*64+'\n'),'a'*64)
        with self.assertRaises(ValueError):parse_pilot('a'*64)
    def test_walk(self):
        for d in (10,20):
            data=histories(d)
            x=data['pos']
            self.assertTrue((x[0,:,0]==0).all())
            np.testing.assert_array_equal(x[:,:,1:],np.clip(x[:,:,:-1]+MOVES[data['act']],0,d-1))
    def test_mask(self):
        x=np.zeros((1,51,2),int)
        x[0,45:49,0]=1
        free,new=masks(x,10)
        self.assertEqual(free.tolist(),[[True,False,True,False]])
        self.assertEqual(new.tolist(),[[False,False,True,False]])
        x[0,49,0]=1
        self.assertFalse(masks(x,10)[0][0,0])
    def test_transform(self):
        for d in (10,20):
            h=histories(d)
            np.testing.assert_array_equal(h['swap_pos'][...,::-1],h['pos'])
            np.testing.assert_array_equal(MOVES[h['swap_act']],MOVES[h['act']][...,::-1])
            np.testing.assert_array_equal(SWAP[SWAP],np.arange(5))
    def test_coverage(self):
        x=np.zeros((2,N,51,2),int)
        x[:,:,45:49,0]=1
        p=np.array([[.1,.2,.4,.1,.2],[.2,.1,.4,.1,.2],[.6,.1,.1,.1,.1]])
        logits=np.broadcast_to(np.log(p),(2,N,3,5))
        v=scores(logits,x,10,'FM8')
        for k,q in [('native',.4),('output',.2),('aligned',.6)]:
            np.testing.assert_allclose(v[k],100*(1-.6**4*(1-q)**4))
        np.testing.assert_allclose(scores(logits,x,10,'Balanced')['aligned'],93.75)
        np.testing.assert_allclose(scores(logits*0,x,10,'Uniform')['aligned'],100*(1-.8**8))
    def test_rules(self):
        q={sp:{k:dict(mean=2,lo=.1,hi=3,seeds=[1,2,3]) for k in ('FM8/gain','FM8/match','FM8-Uniform/aligned','FM8-Point/aligned')} for sp in ('ID','OOD')}
        self.assertTrue(verdict({'Hard':q}).endswith('Point supported'))
        q['OOD']['FM8/match']['seeds'][0]=0
        self.assertIn('on hold',verdict({'Hard':q}))
        q['OOD']['FM8/match']['hi']=1.9
        self.assertIn('below threshold',verdict({'Hard':q}))
        self.assertIn('not entered',verdict({'Hard':q}))

class AxisDirect(unittest.TestCase):
    def test_direct_policy_draw_preserves_batch(self):
        import ast
        from pathlib import Path
        # Run the exact no-estimator branch without loading JAX or requesting a device.
        def assignment(file,name):
            tree=ast.parse(Path(__file__).with_name(file).read_text())
            return next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and
                        any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
        from types import SimpleNamespace
        expr=assignment('axis_gpu.py','est')
        mem=eval(compile(ast.Expression(expr),'axis_gpu.py','eval'),
                 dict(agent=SimpleNamespace(est=None),tokens=np.empty((7,50,13))))
        tree=ast.parse(Path(__file__).with_name('prefix_model.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='draw')
        ns={'j':np}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'prefix_model.py','exec'),ns)
        self.assertEqual(ns['draw'](None,None,mem,None,None,1,None).shape,(7,0,1))
