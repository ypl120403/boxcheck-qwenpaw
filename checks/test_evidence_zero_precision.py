from fractions import Fraction
import unittest

from boxcheck_evidence import resolve, to_html


def specimen():
    def box(id_, bbox, label="circle", **extra):
        return dict(id=id_, image_id="test-image", label=label, bbox=bbox, **extra)

    return dict(
        images=[dict(id="test-image", width=20000, height=20000)],
        ground_truth_format="coco_xywh",
        ground_truth=[box("gt", [0, 0, 10000, 10000])],
        iou_threshold=.5,
        confidence_threshold=.25,
        runs=[dict(name="test-run", format="coco_xywh", predictions=[
            box("tiny-overlap", [9999.99995, 9999.99995, 1, 1], score=.9),
            box("disjoint", [15000, 15000, 1, 1], score=.8),
            box("visible-overlap", [9500, 0, 1000, 10000], score=.7),
            box("wrong-label", [0, 0, 10000, 10000], label="square", score=.6),
        ])],
    )


def explain(rule, *ids):
    return dict(action="explain", rule=rule, frames=[
        dict(run="test-run", image_id="test-image", prediction_id=id_)
        for id_ in ids
    ])


class TestZeroPrecisionEvidence(unittest.TestCase):
    def test_positive_area_overlap_that_rounds_to_zero_is_not_denied(self):
        # The decimal geometry intersects by 0.00005 on each axis.
        intersection = Fraction(1, 20000) ** 2
        geometric_iou = intersection / (10000**2 + 1 - intersection)
        self.assertGreater(geometric_iou, 0)
        self.assertLess(geometric_iou, Fraction(1, 2 * 10**12))

        for rule in ("class_first", "class_agnostic"):
            with self.subTest(rule=rule):
                result = resolve(specimen(), explain(rule, "tiny-overlap", "disjoint"))
                for frame in result["frames"]:
                    self.assertEqual((frame["kind"], frame["iou"], frame["ground_truth_id"]),
                                     ("background", None, None))
                    self.assertIn("审计精度", frame["reason"])
                    self.assertIn("非零", frame["reason"])
                    self.assertNotIn("没有正面积重叠", frame["reason"])
                self.assertIn(result["frames"][0]["reason"], to_html(result))

    def test_nonzero_low_overlap_and_wrong_class_remain_distinct(self):
        for rule in ("class_first", "class_agnostic"):
            with self.subTest(rule=rule):
                frames = resolve(specimen(), explain(rule, "visible-overlap", "wrong-label"))["frames"]
                self.assertEqual((frames[0]["kind"], frames[0]["iou"], frames[0]["ground_truth_id"]),
                                 ("localization_error", 0.047619047619, "gt"))
                self.assertIn("低于阈值", frames[0]["reason"])
                self.assertEqual((frames[1]["kind"], frames[1]["iou"], frames[1]["ground_truth_id"]),
                                 ("wrong_class_matched", 1.0, "gt"))
                self.assertIn("类别不同", frames[1]["reason"])
