import unittest
import numpy as np
import room_handoff as a
from handoff_gpu import build

class TestHandoff(unittest.TestCase):
    def test_override(self):
        x=np.array([[0,1,2,3]]*3,dtype='u1')
        r=np.array([[0,1,0,1],[0,0,0,0],[0,0,0,1]],bool)
        v={'DPT':(x,r),'ASTEROID':(x*0+4,r)}
        a.eq(a.override('AF',v),[[0,1,4,-1],x[1],x[2]])
        a.eq(a.override('FM8',v),[[0,1,-1,-1],x[1],x[2]])
    def test_gate(self):
        for f,verdict in [(0,'rejected'),(1,'supported'),(.5,'on hold')]:
            mask=np.ones((3,20,16),bool)
            v={m+'/'+k:mask.astype(float) for m in a.ARMS for k in ('window','first','later','score')}
            v['eligible']=mask
            for k in ['window','first','later']:
                for name,val in zip(['ASTEROID','FM8','AF','FA'],[2,0,2*f,2*(1-f)]):
                    v[name+'/'+k]=val*mask
            q=a.summarize(v,20)
            st={'Hard':{'OOD':q}}
            self.assertTrue(a.verdict(st).startswith(verdict))
            q['counts'][0]=29
            self.assertTrue(a.verdict(st).startswith('on hold'))
        self.assertEqual(len(set(a.paths())),42)
    def test_trace(self):
        import jax
        from flax.serialization import msgpack_restore
        b=a.bank(10,42)
        for m in a.KINDS:
            p=msgpack_restore(b[m].tobytes())
            if m not in a.KINDS[:2]:p.update(msgpack_restore(b['Fit'+m.rstrip('8')].tobytes()))
            out=jax.eval_shape(build(b,10,m),p,np.full((2,20,16,100),-1,np.int32))
            self.assertEqual(out[0].shape,(640,100))
