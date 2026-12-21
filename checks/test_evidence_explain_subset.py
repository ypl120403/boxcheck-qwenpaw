"""Strict-subset Explain skips matching other runs, not competition or validation."""
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_evidence
from checks.test_cross_run_pair_budget import nominal_pairs, specimen
from checks.test_targeted_evidence import RULES, crowded, select
import yolo_audit

ROOT = Path(__file__).resolve().parents[1]


def paired():
    payload = crowded(True)
    second = deepcopy(payload["runs"][0])
    second["name"] = "B"
    second["predictions"][120]["id"] = "other-owner"
    payload["runs"].append(second)
    return payload


class TestEvidenceExplainSubset(unittest.TestCase):
    def test_only_selected_route_and_rule_match_without_dropping_unqueried_owner(self):
        payload = paired()
        for rule in RULES:
            with self.subTest(rule=rule):
                with (patch.object(yolo_audit, "_edges", wraps=yolo_audit._edges) as edges,
                      patch.object(yolo_audit, "_calc", wraps=yolo_audit._calc) as calc):
                    result = boxcheck_evidence.resolve(payload, select("duplicate", rule=rule))
                row = result["frames"][0]
                self.assertEqual((row["kind"], row["ground_truth_id"], row["iou"], row["occupied_by"]),
                                 ("duplicates", "g120", 1, "p120"))
                self.assertEqual([len(entry.args[1]) for entry in edges.call_args_list], [122])
                self.assertIn("p120", {p.id for p in edges.call_args.args[1]})
                self.assertEqual([entry.args[5] for entry in calc.call_args_list], [rule])

    def test_public_audit_and_all_selected_explain_still_evaluate_the_full_pair(self):
        payload = paired()
        query = select("duplicate")
        query["frames"] += [dict(query["frames"][0], run="B")]
        for use_cli_shape in (False, True):
            with self.subTest(explain=use_cli_shape):
                with (patch.object(yolo_audit, "_edges", wraps=yolo_audit._edges) as edges,
                      patch.object(yolo_audit, "_calc", wraps=yolo_audit._calc) as calc):
                    if use_cli_shape:
                        result = boxcheck_evidence.resolve(payload, query)
                    else:
                        result, _ = yolo_audit.audit_selected_predictions(
                            payload, "class_first", [("A", "frame-last", "duplicate")])
                self.assertEqual(edges.call_count, 2)
                self.assertEqual([entry.args[5] for entry in calc.call_args_list], list(RULES) * 2)
                if use_cli_shape:
                    self.assertEqual([row["occupied_by"] for row in result["frames"]],
                                     ["p120", "other-owner"])
                else:
                    self.assertEqual(result, yolo_audit.audit(payload))

    def test_real_cli_keeps_skipped_route_confidence_budget_and_error_precedence(self):
        payload = specimen()
        payload["confidence_threshold"] = .25
        skipped, selected = payload["runs"]
        skipped["predictions"][0]["score"] = math.nextafter(.25, 0.)
        skipped["predictions"][0]["image_id"] = "b"
        skipped["predictions"].append(dict(skipped["predictions"][1], id="keep-limit"))
        self.assertEqual(nominal_pairs(payload), (250_501, 250_000))
        requested = dict(run=selected["name"], image_id="a", prediction_id="p-0")
        request = dict(action="explain", rule="class_agnostic", frames=[requested])
        with tempfile.TemporaryDirectory() as tmp:
            case_path, query_path = Path(tmp) / "case.json", Path(tmp) / "query.json"
            def run():
                case_path.write_text(json.dumps(payload), encoding="utf-8-sig")
                query_path.write_text(json.dumps(request), encoding="utf-8-sig")
                return subprocess.run([sys.executable, "-B", str(ROOT / "boxcheck_evidence.py"),
                                       str(case_path), str(query_path)], cwd=ROOT, encoding="utf-8",
                                      capture_output=True, check=False)
            valid = run()
            self.assertEqual((valid.returncode, valid.stderr), (0, ""))
            self.assertEqual(json.loads(valid.stdout)["frames"][0]["kind"], "background")
            requested["run"] = "absent-run"
            skipped["predictions"].append(dict(skipped["predictions"][1], id="malformed-below",
                                                bbox=[1,1,0,1], score=.1))
            malformed = run()
            self.assertEqual((malformed.returncode, malformed.stdout), (2, ""))
            self.assertIn("runs[0].predictions[501].bbox: width and height must be positive",
                          malformed.stderr)
            skipped["predictions"].pop()
            skipped["predictions"][0]["score"] = .25
            limited = run()
            self.assertEqual((limited.returncode, limited.stdout), (2, ""))
            self.assertIn("pair budget 500000 exceeded across runs", limited.stderr)
            self.assertNotIn("UNKNOWN_RUN", limited.stderr)
