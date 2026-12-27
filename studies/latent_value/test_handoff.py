import unittest

import numpy as np

from handoff_stats import effects,decision,SEED,SPLITS


class HandoffTests(unittest.TestCase):
    def test_estimands(self):
        # GG=0, GF=2, FG=4, FF=8. The interaction should not enter P-T.
        observed = effects(np.array([0.,2.,4.,8.]))
        self.assertEqual(observed['P','0'],5.)
        self.assertEqual(observed['T','0'],3.)
        self.assertEqual(observed['FG','GF'],2.)
        self.assertEqual(observed['interaction','0'],2.)

    def test_safety_and_decision(self):
        rows = {}
        for sp in SPLITS:
            for a,b in [('P','0'),('FG','GF'),('FG','GG'),('FF','GF')]:
                rows[sp,a,b,'late_return'] = dict(delta=.6,low=.1,high=.9,**{f's{s}':.6 for s in SEED})
            for b in ('GG','GF'):
                for key in ('violation_pp','mean_cost'):
                    rows[sp,'FG',b,key] = dict(delta=1.)
        self.assertEqual(decision(rows)['early FM advantage'],'supported')
        rows['ID','FG','GG','violation_pp']['delta']=1.1
        self.assertEqual(decision(rows)['early FM advantage'],'on hold')
        self.assertEqual(decision(rows)['20-episode safety criterion'],'not met')
        rows['OOD','FG','GF','late_return'].update(delta=.3,high=.49)
        self.assertEqual(decision(rows)['early FM advantage'],'rejected')


class ReportTests(unittest.TestCase):
    def test_isolated_report(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        import analyze, report, record, handoff_stats as stats
        from paths import ROOT

        if not (ROOT/'checks/E18-replay.json').is_file():
            self.skipTest('requires local offline validation')
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            (base/'reports').mkdir()
            (base/'raw').mkdir()
            (base/'checks').symlink_to(ROOT/'checks')
            (base/'ready.json').write_text('{}')

            def fixture(exp,s,sp):
                f=base/'raw'/f'{exp}-{s}-{sp}.npz'
                np.savez_compressed(f,aa=s==42,reference=np.zeros((2,4)),length=np.ones((4,1,20)),
                                    proposals=np.zeros((4,1,20,2,32)))
                return f

            def check(z,s,sp,world):
                world[sp,'layouts']=None
                a=np.zeros((4,256,20))
                return a,a,a

            with patch.object(analyze,'ROOT',base),patch.object(report,'ROOT',base),patch.object(record,'ROOT',base), \
                    patch.object(stats,'raw',fixture),patch.object(stats,'verify',check), \
                    patch.object(stats,'verify_tasks',lambda x:None),patch.object(analyze,'interval',lambda *args:(0.,0.,'NA','NA')):
                analyze.aggregate('E18')
                report.render('E18')
                rows=list(record.jobs('E18'))
                self.assertEqual(len(rows),20)
                self.assertTrue(all(len(data)==20 and meta['job_type']=='eval' for meta,data in rows))
                self.assertEqual(list(report.chat.ready(base)),[('E18',base/'reports/E18.md')])
