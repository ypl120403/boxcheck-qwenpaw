import subprocess, sys, json, tempfile, unittest
from pathlib import Path
from boxcheck_evidence import EvidenceError, resolve

def specimen():
    def box(i,x,score=None):
        return dict(id=i,image_id="frame-1",label="cell",bbox=x,**({} if score is None else {"score":score}))
    return dict(images=[dict(id="frame-1",width=100,height=70)],ground_truth_format="coco_xywh",
                ground_truth=[box("gt",[10,20,20,20])],iou_threshold=.5,confidence_threshold=.25,
                runs=[dict(name="Path A",format="coco_xywh",predictions=[
                    box("owner",[10,20,20,20],.9),box("same-id",[12,20,20,20],.7)]),
                      dict(name="Path B",format="coco_xywh",predictions=[
                    box("same-id",[20,20,12,20],.8),box("small",[10,20,20,20],.15)])])

def cmp(*runs):
    return dict(action="compare",rule="class_first",runs=list(runs))
def row(run,id):
    return dict(run=run,image_id="frame-1",prediction_id=id)
def sel(*frames):
    return dict(action="explain",rule="class_first",frames=list(frames))
class TestEvidence(unittest.TestCase):
    def check_error(self, code, data, request):
        with self.assertRaises(EvidenceError) as cm:
            resolve(data,request)
        self.assertEqual(cm.exception.code,code)
    def test_exact_labels_and_tie(self):
        x=specimen()
        z=resolve(x,cmp("Path A","Path B"))
        self.assertEqual([(r["name"],r["counts"]["fn"]) for r in z["runs"]],[("Path A",0),("Path B",1)])
        self.assertEqual(z["fewest_misses"],["Path A"])
        self.assertEqual(z["most_misses"],["Path B"])
        self.assertEqual(z["miss_gap"],1)
        x["iou_threshold"]=.30
        self.assertEqual(resolve(x,cmp("Path B","Path A"))["fewest_misses"],["Path B","Path A"])
        tied=resolve(x,cmp("Path B","Path A"))
        self.assertEqual(tied["miss_gap"],0)
        self.assertEqual(tied["most_misses"],["Path B","Path A"])
    def test_same_id_different_routes(self):
        r=resolve(specimen(),sel(row("Path A","same-id"),row("Path B","same-id")))["frames"]
        self.assertEqual(r[0]["kind"],"duplicates")
        self.assertEqual((r[0]["ground_truth_id"],r[0]["occupied_by"]),("gt","owner"))
        self.assertAlmostEqual(r[0]["iou"],18/22)
        self.assertEqual(r[1]["kind"],"localization_error")
        self.assertEqual(r[1]["ground_truth_id"],"gt")
        self.assertAlmostEqual(r[1]["iou"],10/22)
        self.assertIsNone(r[1]["occupied_by"])
    def test_new_input_changes_answer_and_digest(self):
        x=specimen()
        first=resolve(x,sel(row("Path A","same-id")))
        x["runs"][0]["predictions"][0]["score"]=.4
        second=resolve(x,sel(row("Path A","same-id")))
        self.assertNotEqual(first["case_sha256"],second["case_sha256"])
        self.assertEqual(second["frames"][0]["kind"],"true_positive")
        self.assertIsNone(second["frames"][0]["occupied_by"])
    def test_invalid_request_strict_and_fail_closed(self):
        x=specimen()
        self.check_error("UNKNOWN_RUN",x,cmp("Path A","A"))
        self.check_error("INVALID_REQUEST",x,cmp("Path A","Path A"))
        self.check_error("UNKNOWN_IMAGE",x,sel({**row("Path A","same-id"),"image_id":"frame-2"}))
        self.check_error("UNKNOWN_PREDICTION",x,sel(row("Path A","same-id"),row("Path B","owner")))
        self.check_error("EXCLUDED_BY_CONFIDENCE",x,sel(row("Path B","small")))
        self.check_error("INVALID_REQUEST",x,dict(cmp("Path A","Path B"),iou_threshold=.1))
        self.check_error("INVALID_REQUEST",x,{"role":"assistant","tp":123})
    def test_absent_truth_is_not_an_empty_truth_scene(self):
        x=specimen(); x.pop("ground_truth")
        self.check_error("MISSING_GROUND_TRUTH",x,cmp("Path A","Path B"))
        x["ground_truth"]=[]
        self.assertEqual(resolve(x,cmp("Path A","Path B"))["fewest_misses"],["Path A","Path B"])
        self.assertEqual(resolve(x,sel(row("Path A","same-id")))["frames"][0]["kind"],"background")
    def test_missing_rows_are_never_assumed_to_be_background(self):
        from unittest.mock import patch
        with patch("yolo_audit.MAX_DETAIL",0):
            self.check_error("EVIDENCE_UNAVAILABLE",specimen(),sel(row("Path A","same-id")))
    def test_cli_bad_json_does_not_emit_counts_and_html_escapes(self):
        cli=Path(__file__).resolve().parents[1]/"boxcheck_evidence.py"
        with tempfile.TemporaryDirectory() as d:
            case,request=Path(d)/"case.json",Path(d)/"request.json"
            x=specimen()
            x["runs"][0]["name"]="<script>alert(9)</script>"
            case.write_text(json.dumps(x),encoding="utf-8")
            request.write_text(json.dumps(cmp(x["runs"][0]["name"],"Path B")),encoding="utf-8")
            command=[sys.executable,str(cli),str(case),str(request)]
            proc=subprocess.run(command+["--format","html"],capture_output=True,text=True,encoding="utf-8")
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertIn("&lt;script&gt;",proc.stdout)
            self.assertNotIn("<script>alert",proc.stdout)
            request.write_text('{"action":"compare","action":"explain"}',encoding="utf-8")
            proc=subprocess.run(command,capture_output=True,text=True,encoding="utf-8")
            self.assertEqual(proc.returncode,2)
            self.assertFalse(proc.stdout)
