import json
import tempfile
import unittest
from pathlib import Path

from tools.check_research_queue import DOCS, ids, inspect


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.research = self.root / 'research'
        self.research.mkdir()
        self.runs = self.root / 'runs/track_a_1215/series'
        self.runs.mkdir(parents=True)
        self.entry = dict(file='E01.md', verified=2, target=2)
        (self.runs / 'E01.md').write_text('reviewed')
        self.save({'E01': self.entry})
        for name in DOCS:
            (self.research / name).write_text('**Verdict reflected** E01\n**Awaiting verification** E02\nrecord E02')

    def save(self, entries):
        (self.runs / 'ready.json').write_text(json.dumps(entries))

    def test_ongoing_and_recorded(self):
        self.assertFalse(inspect(self.root)[1])
        self.assertEqual(ids('**Verdict reflected** E01–E02, E04', 'Verdict reflected'), {'E01','E02','E04'})

    def test_new_receipt_not_auto_reviewed(self):
        (self.runs / 'E02.md').write_text('new')
        self.save({'E01': self.entry, 'E02':dict(self.entry, file='E02.md')})
        self.assertEqual(sum('judgment not reflected' in s for s in inspect(self.root)[1]), 2)
        (self.research / DOCS[0]).write_text('**Verdict reflected** E01-E02\n**Awaiting verification** none')
        issues = inspect(self.root)[1]
        self.assertEqual(sum('judgment not reflected' in s for s in issues), 1)
        self.assertTrue(any('mismatch' in s for s in issues))

    def test_incomplete_receipts_and_missing_reports(self):
        for entry in (dict(self.entry, verified=1), dict(self.entry, file='absent.md')):
            self.save({'E01':entry})
            reports, issues = inspect(self.root)
            self.assertNotIn('E01', reports)
            self.assertTrue(issues)
