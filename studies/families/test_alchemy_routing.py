import unittest
import numpy as np
import alchemy_routing as a

class TestRouting(unittest.TestCase):
    def test_rule(self):
        z={'mean':.06,'lo':.01,'hi':.1,'seeds':[.1,.06,.02]}
        st={'ID':{'FM/Z':z},'OOD':{'FM/O':{'lo':.5},'FM/Z':z}}
        self.assertTrue(a.decision(st).startswith('candidate'))
        z['seeds'][1]=0
        self.assertTrue(a.decision(st).startswith('on hold'))
        z['hi']=.049
        self.assertTrue(a.decision(st).startswith('below threshold'))
        st['OOD']['FM/O']['lo']=.49
        self.assertTrue(a.decision(st).startswith('on hold'))
    def test_factorial(self):
        p=np.zeros((a.B,2,2,2));q=np.zeros((a.B,2,2))
        p[::2,:,0,0]=p[1::2,:,0,1]=1
        q[::2,0,0]=q[1::2,0,1]=4
        q[:,1]=q[:,0,::-1]
        mask=np.tile([True,False],(a.B//2,1))
        for z in [True,False]:
            p[:,:,1]=p[np.arange(a.B)^int(z),:,0]
            ret=a.effects(p,q,mask,np.ones(a.B//2,bool))
            for name,val in [('Z',4*z),('Read',4*(not z)),('Both',4),('O',4),('TVz',int(z))]:
                np.testing.assert_array_equal(ret[name],val)
    def test_labels(self):
        self.assertEqual(len(set(a.paths())),48)
        self.assertEqual(len(set(a.keys)),6)
    def test_prefix_axis(self):
        from recovery_gpu import sources
        from pathlib import Path
        src=sources('Same')[0]
        act=np.arange(9*20*6144).reshape(9,20,6144)
        expected=act.reshape(180,64,2,48)[:,:,1,:].reshape(180,a.B)
        np.testing.assert_array_equal(act[:,:,src].reshape(180,a.B),expected)
        self.assertIn('a[:,:,src].reshape(180,B)',a.GPU.read_text())
