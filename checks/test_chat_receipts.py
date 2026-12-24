"""Report-bound answer contract: no stale data or unconsented payload."""
from pathlib import Path
import tempfile,unittest
from boxcheck_review_ui import ReviewSession
from plugin.workbench import answer_review

class ChatReceipts(unittest.TestCase):
    def test_explicit_permission_and_revocation(self):
        with tempfile.TemporaryDirectory() as d:
            book=ReviewSession();path=Path(d);info=book.bind({'mode':'demo'},path)
            q=dict(dataset=info['dataset'],id='02-duplicate',before=info['runs'][0],after=info['runs'][1],rule='class_first',reverse=False)
            book.view(q,path)
            self.assertIsNone(book.receipt)
            out=book.view(dict(q,share=True),path)
            token,snapshot=book.receipt
            self.assertIn(token,out)
            evidence=answer_review(snapshot,'item',run='A-baseline',box_id='a2')
            self.assertIn('重复框',evidence)
            self.assertIn('a1',evidence)
            self.assertIn('g2',evidence)
            self.assertIn('计为 1 个 FP',evidence)
            self.assertIn('未获得该标注的匹配',evidence)
            self.assertNotIn('data:image',evidence)
            book.invalidate(q)
            self.assertIsNone(book.receipt)
            book.view(dict(q,share=True),path)
            self.assertNotEqual(book.receipt[0],token)
            with self.assertRaises(ValueError):book.view(dict(q,share=True,iou=2),path)
            self.assertIsNone(book.receipt)
