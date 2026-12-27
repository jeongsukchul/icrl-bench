import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import deliver
import evidence
from catalog import describe, spec, METRICS


class Reporting(unittest.TestCase):
    def test_comparable_runs(self):
        fm=describe('inference.fm',42)
        normal=describe('inference.gaussian',42)
        self.assertNotEqual(fm['id'],normal['id'])
        self.assertIn('compare-fm-gaussian',set(fm['tags']) & set(normal['tags']))
        self.assertEqual(fm['config']['comparison_suite'],normal['config']['comparison_suite'])
        self.assertNotEqual(fm['id'],spec('E05','fm','FM',42,'train')['id'])
        self.assertEqual(describe('first.iid',42)['config']['episodes'],1)

    def test_holdout_never_mixed(self):
        a=describe('student_goal.sample8',42)
        for other in ('student_goal.episode','reference.scared','baseline.history'):
            self.assertNotEqual(a['config']['comparison_suite'],describe(other,42)['config']['comparison_suite'])

    def test_completion_independent_and_idempotent(self):
        entries=[]
        state={'student_files':[], 'matched':{}, 'rules':{'E04':'Inconclusive'}}
        series=[{sp+'/'+m:1 for sp in ('ID','OOD') for m in METRICS.values()} for _ in range(20)]
        for seed in range(42,45):
            for tag in ('reference.history','reference.scared','student_goal.sample8',
                        'student_raw.sample8','student_goal.episode','student_raw.episode'):
                entries.append((describe(tag,seed),series))
        with TemporaryDirectory() as td,patch.object(deliver,'REPORT',Path(td)),patch.object(evidence,'REPORT',Path(td)),\
             patch.object(deliver,'paired',return_value=[]),patch.object(deliver,'TOPIC',{'E04':deliver.TOPIC['E04']}),\
             patch.object(deliver,'all_runs',return_value=entries):
            path=Path(td)/'reports/E04.md'
            deliver.render(state)
            self.assertIn('Awaiting verification',path.read_text())
            state['student_files']=list(range(12))
            deliver.render(state)
            before=path.read_text()
            self.assertIn('Verification complete',before)
            self.assertIn('OOD all episodes',before)
            self.assertIn('Student Raw|20|',before)
            deliver.render(state)
            self.assertEqual(path.read_text(),before)
            entries[-1]=entries[-7]
            deliver.render(state)
            self.assertIn('Awaiting verification',path.read_text())


if __name__=='__main__':
    unittest.main()
