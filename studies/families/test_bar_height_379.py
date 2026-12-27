from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import bar_height_379 as b
import research_supervisor as r
import numpy as np

class Height(TestCase):
    def test_order(self):
        x=np.zeros((4,4,8))
        x[1,1:,4]=.015
        x[1,1:,7]=.16
        x[1,2:,1]=1e-12
        v=b.measure(x)
        self.assertEqual((v['height_first'],v['cmd_first'],v['hand_first'],v['ordered']),(1,1,2,1))
        self.assertEqual(b.measure(x[:,:2])['hand_diff'],0)
        x[1,1:,0]=1
        self.assertFalse(b.measure(x)['ordered'])
    def test_limits(self):
        t={(s,m):dict(missing=0,start_diff=0,hand_diff=0,cmd_diff=0,ordered=32) for s in b.SPLITS for m in b.METH}
        self.assertTrue(b.verdict(t).startswith('supported'))
        t['ID','Native']['ordered']=31
        self.assertTrue(b.verdict(t).startswith('on hold'))
        t['OOD','Fixed']['cmd_diff']=1
        self.assertTrue(b.verdict(t).startswith('rejected'))
        for key in ['missing','start_diff']:
            t['ID','Native'][key]=1
            self.assertTrue(b.verdict(t).startswith('on hold'))
            t['ID','Native'][key]=0
    def test_geometry(self):
        zset=set()
        for i in range(b.N):
            q,z,s=b.inputs('ID',i)
            p,w,u=b.inputs('OOD',i)
            np.testing.assert_array_equal(z,w)
            np.testing.assert_array_equal(q[1:],p[1:])
            self.assertTrue(abs(q[0])<.075<abs(p[0])<.1)
            self.assertNotEqual(s,u)
            zset.update(z)
        self.assertEqual(len(zset),4*b.N)
    def test_launch_check(self):
        with TemporaryDirectory() as td,patch.object(r,'REPO',Path(td)):
            p=Path(td)/'studies/families/a.py'
            p.parent.mkdir(parents=True)
            p.write_bytes(b'v1')
            cfg={'sha256':{'studies/families/a.py':r.hashlib.sha256(b'v1').hexdigest()}}
            r.verify_program(cfg,'a.py')
            cfg['experiment_id']='E379'
            with patch.object(r,'ROOT',Path(td)):
                for _ in range(2):r.archive_program(cfg,'a.py')
                saved=Path(td)/'reports/E379/source/a.py'
                self.assertEqual(saved.read_bytes(),b'v1')
                saved.write_bytes(b'changed')
                with self.assertRaises(ValueError):r.archive_program(cfg,'a.py')
                self.assertEqual(saved.read_bytes(),b'changed')
            p.write_bytes(b'v2')
            with self.assertRaises(ValueError):r.verify_program(cfg,'a.py')
