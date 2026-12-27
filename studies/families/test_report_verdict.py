from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import finalize
from shape_publish import draft_text


class ReportVerdict(TestCase):
    def test_missing_heading_and_verdict(self):
        lines=['[curves](E273/episodes.md)', '', '## Results']
        text=draft_text('E273',lines,'checked decision')
        self.assertTrue(text.startswith('# E273\n'))
        self.assertEqual(text.count('checked decision'),1)
        self.assertEqual(draft_text('E273',text.splitlines(),'checked decision'),text)
        self.assertEqual(draft_text('E272',['# E272','**already here**'],'already here'),'# E272\n**already here**\n')
        with self.assertRaises(ValueError):
            draft_text('E273',lines,' ')

    def test_enrolled_mismatch_stops_before_publish(self):
        with TemporaryDirectory() as tmp, patch.object(finalize,'ROOT',Path(tmp)):
            queue=Path(tmp)/'chat/main-review'
            queue.mkdir(parents=True)
            (queue/'E273.json').touch()
            info={'verdict':'checked decision'}
            with self.assertRaises(ValueError):
                finalize.checked_text('E273',['different'],info)
            self.assertEqual(finalize.checked_text('E273',['checked decision'],info),'checked decision\n')
            self.assertEqual(finalize.checked_text('E01',['legacy'],{}),'legacy\n')
