"""Read-only receipt checks. No dispatch or actual ledger writes."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import main_review_watch as w


class ArchivedReview(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        patcher = patch.object(w, 'ROOT', root)
        patcher.start()
        self.addCleanup(patcher.stop)
        (root/'chat').mkdir()
        (root/'raw').mkdir()
        d = root/'reports/E144'
        d.mkdir(parents=True)
        d.with_suffix('.md').write_text('verified')
        (root/'chat/delivery.json').write_text(json.dumps({'events': {'E144': {'state': 'queued'}}}))
        self.f = root/'raw/E141-42-WritePoint-OOD.npz'
        self.f.write_bytes(b'original')
        self.receipt = d/'check.json'
        self.write_receipt(self.f.name)

    def write_receipt(self, name):
        h = hashlib.sha256(self.f.read_bytes()).hexdigest()
        self.receipt.write_text(json.dumps({'verdict':'verified','sha256':{name:h}}))

    def verify(self):
        pin = hashlib.sha256(self.receipt.read_bytes()).hexdigest()
        with patch.dict(w.SHARED_RECEIPTS, {'E144':pin}):
            return w.status('E144', {})

    def test_pinned(self):
        self.assertTrue(self.verify().endswith('cross-check complete'))
        self.f.write_bytes(b'changed')
        self.assertEqual(self.verify(), 'raw-data hash mismatch')

    def test_changed_receipt(self):
        self.assertEqual(w.status('E144', {}), 'past shared verification record mismatch')

    def test_foreign_in_normal_study(self):
        with patch.dict(w.SHARED_RECEIPTS, {}, clear=True):
            self.assertEqual(w.status('E144', {}), 'raw-data path needs checking')

    def test_nested_even_if_pinned(self):
        self.write_receipt('../raw/'+self.f.name)
        self.assertEqual(self.verify(), 'raw-data path needs checking')


if __name__ == '__main__':
    main()
