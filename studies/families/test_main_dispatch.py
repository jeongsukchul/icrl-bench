"""CPU-only dispatch and paired-metric regression tests."""
import tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import main_dispatch as md
import fixed_trial as ft
import fixed_report as fr
class Safeguards(unittest.TestCase):
    def test_inventory(self):
        table='0, NVIDIA RTX A6000, 0, 0\n1, NVIDIA RTX A6000, 2, 0\n2, NVIDIA RTX A6000, 210, 0\n3, NVIDIA RTX A6000, 0, 90\n'
        with patch.object(md.sub,'check_output',return_value=table):
            self.assertEqual(list(md.inventory('A6000')),['1'])
            self.assertFalse(list(md.inventory('V100')))
        with patch.object(md.sub,'check_output',return_value='0, RTX PRO 4500, 0, 0\n2, Tesla V100, 1, 0\n3, Tesla V100, 1, 0\n'):
            self.assertEqual(list(md.inventory('V100')),['2'])
    def test_stop(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with patch.multiple(ft,REPO=p,ROOT=p/'runs',out=lambda i:p/f'E{i}'):
                self.assertFalse(ft.paused(243))
                (p/'research').mkdir()
                (p/'research/PAUSE_AUTONOMY').touch()
                with self.assertRaises(SystemExit):ft.guard(243)
    def test_full(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(md,'path',lambda i,m,s,t,b:Path(d)/f'{m}-{s}-{t}-{b}'):
                c={'seeds':[42,43,44]}
                for j in md.pairs(c):
                    self.assertFalse(md.full(242,'DPT',c))
                    md.path(242,'DPT',*j).touch()
                self.assertTrue(md.full(242,'DPT',c))
                self.assertFalse(md.full(242,'FM',c))
    def test_fixed_endpoint(self):
        data={(s,t,'OOD'):{'success':np.array([[0.,100.*(s==t)],[0.,0.]])} for s in range(3) for t in range(3)}
        stat=fr.inference(data,'OOD',range(3))
        self.assertEqual(stat['delta'],50)
        self.assertEqual(stat['conditional'][1],(0,None))
        stats={'OOD':dict(delta=6,pair=[2,6,10],bounds=[1,10]),'ID':dict(delta=0)}
        self.assertIn('support',fr.decide(stats,True))
        self.assertEqual('on hold',fr.decide(stats,False))
        stats['OOD']['bounds']=[-2,4.99]
        self.assertIn('stopped',fr.decide(stats,True))
    def test_block_unregistered(self):
        for args in [(239,'FM','A6000','1'),(242,'FM','A6000','0'),(248,'FM','4500','0')]:
            with self.assertRaises(ValueError):md.launch(*args)
if __name__=='__main__':unittest.main()
