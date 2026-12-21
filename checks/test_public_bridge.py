import unittest
from public_bridge import coco_rows,pred_rows

class GeometryBridge(unittest.TestCase):
    def test_gt_preserves_normalized_format_and_categories(self):
        rows = coco_rows("x",["1 .25 .25 .5 .5",""],{1:"bicycle"})
        self.assertEqual(rows,[{"id":"x:g001","image_id":"x","label":"bicycle","bbox":[.25,.25,.5,.5]}])
    def test_missing_label_is_not_background(self):
        with self.assertRaisesRegex(ValueError, "category"):
            coco_rows("x",["3 .25 .25 .5 .5"],{1:"bicycle"})
    def test_pred_xyxy_to_xywh(self):
        scores = pred_rows("x",[[2,3,10,11]],[.8],[0],{0:"person"})
        self.assertEqual(scores,[{"id":"x:p001","image_id":"x","label":"person","bbox":[2.,3.,8.,8.],"score":.8}])
    def test_unequal_prediction_lengths_raise(self):
        with self.assertRaises(ValueError):
            pred_rows("x",[[2,3,10,11]],[],[0],{0:"person"})
