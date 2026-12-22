"""Offline bridge contract with real synthetic archives, files and audit."""
from contextlib import contextmanager, redirect_stdout
import errno
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import public_bridge


NAMES = ("coco8-input.json", "coco8-audit.json", "inference-evidence.json", "coco8-report.html")


def local_inputs(weights, dataset):
    weights.write_bytes(b"synthetic model stand-in; never deserialized")
    with ZipFile(dataset, "w") as z:
        for i in range(4):
            frame = f"{i:012d}"
            z.writestr(f"coco8/images/val/{frame}.jpg", b"image stand-in")
            z.writestr(f"coco8/labels/val/{frame}.txt", "0 .25 .25 .5 .5\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def optional_stand_ins(weights, dataset, calls):
    class TensorList(list):
        def tolist(self):
            return list(self)

    class YOLO:
        names = {0: "cell"}

        def __init__(self, path):
            calls.append("model")

        def predict(self, *, source, nms, **settings):
            calls.append("predict")
            self.predictor = SimpleNamespace(args=SimpleNamespace(nms=nms),
                                             model=SimpleNamespace(end2end=not nms))
            boxes = SimpleNamespace(xyxy=TensorList([[0, 0, 50, 50]]),
                                    conf=TensorList([.9]), cls=TensorList([0.]))
            return [SimpleNamespace(path=p, orig_shape=(100, 100), boxes=boxes) for p in source]

    @contextmanager
    def open_image(path):
        yield SimpleNamespace(size=(100, 100))

    torch, ultra, pil = (ModuleType(n) for n in ("torch", "ultralytics", "PIL"))
    torch.set_num_threads = lambda n: calls.append("threads")
    torch.set_num_interop_threads = lambda n: calls.append("interop")
    torch.__version__ = ultra.__version__ = "test-only"
    ultra.YOLO = YOLO
    pil.Image = SimpleNamespace(open=open_image)
    with (patch.dict(sys.modules, {"torch": torch, "ultralytics": ultra, "PIL": pil}),
          patch.object(public_bridge, "WEIGHTS_SHA", digest(weights)),
          patch.object(public_bridge, "COCO8_SHA", digest(dataset))):
        yield


def invoke(weights, dataset, out):
    argv = ["public_bridge.py", "--weights", str(weights), "--dataset", str(dataset),
            "--output", str(out)]
    with patch.object(sys, "argv", argv):
        public_bridge.main()


class PublicBridgeOutputPathsTests(unittest.TestCase):
    def test_rejects_each_output_alias_before_any_model_calls_or_artifact_changes(self):
        for name in NAMES:
            for role, style in (("dataset", "direct"), ("dataset", "hard"),
                                ("dataset", "sym"), ("weights", "hard"), ("weights", "sym")):
                with self.subTest(name=name, role=role, style=style), tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    out = root / "reports"
                    out.mkdir()
                    target = out / name
                    weights = root / "weights.pt"
                    dataset = target if style == "direct" else root / "import.zip"
                    local_inputs(weights, dataset)
                    source = dataset if role == "dataset" else weights
                    if style != "direct":
                        try:
                            if style == "sym":
                                target.symlink_to(source)
                            else:
                                os.link(source, target)
                        except (OSError, NotImplementedError) as e:
                            self.skipTest(f"{style} link unavailable: {type(e).__name__}")
                    before = [(p.read_bytes(), p.stat()) for p in (weights, dataset)]
                    calls, stdout = [], StringIO()
                    with optional_stand_ins(weights, dataset, calls), redirect_stdout(stdout):
                        with self.assertRaisesRegex(ValueError, "refusing to overwrite input via"):
                            invoke(weights, dataset, out)
                    self.assertEqual(calls, [])
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertEqual(set(out.iterdir()), {target})
                    for p, (raw, info) in zip((weights, dataset), before):
                        self.assertEqual(p.read_bytes(), raw)
                        self.assertTrue(os.path.samestat(p.stat(), info))
                    self.assertTrue(os.path.samefile(target, source))
                    self.assertEqual(target.is_symlink(), style == "sym")

    def test_existing_directory_target_refuses_before_model_or_sibling_replacements(self):
        for name in NAMES:
            for linked in (False, True):
                with self.subTest(name=name, linked=linked), tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    weights, dataset, out = root / "weights.pt", root / "import.zip", root / "reports"
                    local_inputs(weights, dataset)
                    out.mkdir()
                    target = out / name
                    blocked_dir = root / "persisted" if linked else target
                    blocked_dir.mkdir()
                    if linked:
                        try:
                            target.symlink_to(blocked_dir, target_is_directory=True)
                        except (OSError, NotImplementedError) as e:
                            self.skipTest(f"directory symlink unavailable: {type(e).__name__}")
                    contents = blocked_dir / "keep"
                    contents.write_bytes(b"old nested content")
                    before = {out / n: n.encode() for n in NAMES if n != name}
                    for path, data in before.items():
                        path.write_bytes(data)
                    calls, stdout = [], StringIO()
                    with optional_stand_ins(weights, dataset, calls), redirect_stdout(stdout):
                        with self.assertRaises(IsADirectoryError) as caught:
                            invoke(weights, dataset, out)
                    self.assertEqual(calls, [])
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertEqual(caught.exception.errno, errno.EISDIR)
                    self.assertEqual(caught.exception.filename, name)
                    self.assertIn("output target is a directory", str(caught.exception))
                    self.assertNotIn(str(root), str(caught.exception))
                    self.assertEqual(set(out.iterdir()), {*before, target})
                    self.assertTrue(os.path.samefile(target, blocked_dir))
                    self.assertEqual(target.is_symlink(), linked)
                    self.assertEqual(contents.read_bytes(), b"old nested content")
                    self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_regular_dangling_and_hard_link_targets_keep_existing_file_behavior(self):
        for flavor in ("regular-symlink", "dangling-symlink", "hardlink"):
            with self.subTest(flavor=flavor), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                weights, dataset, out = root / "weights.pt", root / "import.zip", root / "reports"
                local_inputs(weights, dataset)
                out.mkdir()
                target, side = out / "inference-evidence.json", root / "ordinary"
                if flavor != "dangling-symlink":
                    side.write_bytes(b"ordinary unrelated artifact")
                try:
                    if flavor == "hardlink":
                        os.link(side, target)
                    else:
                        target.symlink_to(side)
                except (OSError, NotImplementedError) as e:
                    self.skipTest(f"{flavor} unavailable: {type(e).__name__}")
                calls = []
                with optional_stand_ins(weights, dataset, calls), redirect_stdout(StringIO()):
                    invoke(weights, dataset, out)
                self.assertEqual(calls.count("predict"), 2)
                self.assertEqual({p.name for p in out.iterdir()}, set(NAMES))
                self.assertTrue(os.path.samefile(target, side))
                self.assertEqual(target.is_symlink(), flavor != "hardlink")
                self.assertEqual(json.loads(side.read_bytes())["coco8_sha256"], digest(dataset))

    def test_distinct_originals_allow_four_artifacts_from_same_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            weights, dataset, out = root / "weights.pt", root / "import.zip", root / "reports"
            local_inputs(weights, dataset)
            calls = []
            with optional_stand_ins(weights, dataset, calls), redirect_stdout(StringIO()):
                invoke(weights, dataset, out)
            self.assertEqual(calls, ["threads", "interop", "model", "model", "predict", "model", "predict"])
            self.assertEqual({p.name for p in out.iterdir()}, set(NAMES))
            report = json.loads((out / "coco8-audit.json").read_bytes())
            self.assertEqual(report["ground_truth_count"], 4)
            self.assertEqual([r["rules"]["class_first"]["counts"]["tp"] for r in report["runs"]], [4, 4])
            self.assertIn(b"<html", (out / "coco8-report.html").read_bytes())
            evidence = json.loads((out / "inference-evidence.json").read_bytes())
            self.assertEqual(evidence["weights_sha256"], digest(weights))
            self.assertEqual(evidence["coco8_sha256"], digest(dataset))


if __name__ == "__main__":
    unittest.main()
