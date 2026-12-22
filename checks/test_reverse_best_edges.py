import unittest

from yolo_audit import AuditInputError, Box, _edges, audit


class TestReverseBestEdges(unittest.TestCase):
    def test_dense_reverse_storage_does_not_grow_with_pair_count(self):
        truth = [Box(f"gt{i}", "image", "shape", (0, 0, 10, 10)) for i in range(80)]
        preds = [Box(f"p{i:03}", "image", "shape", (0, 0, 10, 10), .8)
                 for i in range(80)]
        forward, reverse, nominal = _edges(truth, preds, 6400)
        self.assertEqual(nominal, 6400)
        self.assertEqual(sum(map(len, forward.values())), 6400)  # all matches stay available
        self.assertEqual(len(reverse), 80)
        self.assertLessEqual(sum(map(len, reverse.values())), 160)
        with self.assertRaises(AuditInputError):
            _edges(truth, preds, 6399)

    def test_best_any_and_same_use_iou_then_score_then_id(self):
        truth = [Box("gt", "image", "square", (0, 0, 10, 10)),
                 Box("separate", "image", "square", (20, 20, 25, 25))]
        # _audit supplies descending confidence and then prediction ID.
        preds = [
            Box("smaller", "image", "square", (0, 0, 1, 10), .99),
            Box("a", "image", "circle", (0, 0, 10, 10), .9),
            Box("b", "image", "circle", (0, 0, 10, 10), .9),
            Box("c", "image", "square", (0, 0, 5, 10), .6),
            Box("d", "image", "square", (0, 0, 5, 10), .6),
            Box("aaa-low-score", "image", "square", (0, 0, 5, 10), .5),
        ]
        _, reverse, nominal = _edges(truth, preds, 12)
        self.assertEqual(nominal, 12)
        self.assertNotIn("separate", reverse)
        self.assertEqual([(iou, pred.id) for iou, pred in reverse["gt"]], [(1.0, "a"), (.5, "c")])

    def test_unmatched_gt_remembers_same_class_at_inclusive_threshold(self):
        def row(id_, bbox, **extra):
            return dict(id=id_, image_id="image", label="square", bbox=bbox, **extra)

        case = dict(
            images=[dict(id="image", width=20, height=20)],
            ground_truth_format="coco_xywh",
            ground_truth=[row("anchor", [0, 0, 10, 10]), row("missing", [0, 0, 5, 10])],
            iou_threshold=.5,
            runs=[dict(name="one", format="coco_xywh", predictions=[
                row("candidate", [0, 0, 10, 10], score=.9),
            ])],
        )
        for threshold, reason in ((.5, "assignment_conflict"), (.500000000001, "localization_error")):
            case["iou_threshold"] = threshold
            for rule, output in audit(case)["runs"][0]["rules"].items():
                with self.subTest(threshold=threshold, rule=rule):
                    self.assertEqual(tuple(output["counts"][key] for key in ("tp", "fp", "fn")), (1, 0, 1))
                    miss, = output["diagnostics"]["misses"]
                    self.assertEqual((miss["kind"], miss["ground_truth_id"], miss["prediction_id"], miss["iou"]),
                                     (reason, "missing", "candidate", .5))
