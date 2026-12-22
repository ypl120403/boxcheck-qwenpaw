"""The nominal box-pair cap is shared across independent prediction runs."""
from collections import Counter
import unittest

from yolo_audit import AuditInputError, audit


def specimen():
    return dict(
        images=[dict(id=image,width=700,height=850) for image in ("a","b")],
        ground_truth_format="coco_xywh",
        ground_truth=[dict(id=f"g-{image}-{i}",image_id=image,label="square",bbox=[i,100,1,1])
                      for image,count in (("a",500),("b",501)) for i in range(count)],
        runs=[dict(name=f"run-{run}",format="coco_xywh",predictions=[
            dict(id=f"p-{i}",image_id="a",label="square",bbox=[i,500,1,1],score=.9)
            for i in range(500)]) for run in (1,2)])


def nominal_pairs(payload):
    gt_count=Counter(box["image_id"] for box in payload["ground_truth"])
    return tuple(sum(gt_count[p["image_id"]] for p in run["predictions"])
                 for run in payload["runs"])


class TestCrossRunPairBudget(unittest.TestCase):
    def test_exact_combined_limit_passes_and_one_more_pair_only_across_runs_fails(self):
        payload=specimen()
        self.assertEqual(nominal_pairs(payload),(250_000,250_000))
        result=audit(payload)
        self.assertEqual(len(result["runs"]),2)
        for run in result["runs"]:
            for rule in run["rules"].values():
                counts=rule["counts"]
                self.assertEqual((counts["tp"],counts["fp"],counts["fn"]),(0,500,1001))

        # Same GT, same predictions, only one image reassignment: 500 -> 501
        # candidates for that prediction. Neither run alone exceeds the cap.
        payload["runs"][0]["predictions"][0]["image_id"]="b"
        self.assertEqual(nominal_pairs(payload),(250_001,250_000))
        with self.assertRaisesRegex(AuditInputError,"pair budget .* exceeded across runs"):
            audit(payload)
