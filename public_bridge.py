"""Bridge pinned COCO8 and Ultralytics native results to BoxCheck JSON.

No imports of or dependency on YOLO for the conversion functions/tests.
"""
import argparse
from collections.abc import Mapping
import errno
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

WEIGHTS_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
COCO8_SHA = "54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9"
BASELINE = "803131c0788ded314c3fd6f8b3814cb793008e8f"
CONFIDENCE = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.70


def _lookup(names, tag):
    if int(tag) != tag or int(tag) not in names:
        raise ValueError(f"unknown category: {tag!r}")
    return names[int(tag)]


def coco_rows(image, lines, names):
    """Read explicit YOLO label rows; preserve center-normalized coordinates."""
    rows = []
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"invalid label row for {image}")
        label = _lookup(names, float(fields[0]))
        bbox = [float(f) for f in fields[1:]]
        rows.append(dict(id=f"{image}:g{len(rows)+1:03d}",image_id=image,label=label,bbox=bbox))
    return rows


def _prediction_float(value, field):
    # The native tensor's .tolist() supplies Python numbers, not coercible text.
    if type(value) not in (int, float):
        raise ValueError(f"prediction {field}: expected a number")
    return float(value)


def pred_rows(image, xyxy, scores, tags, names):
    rows = []
    for i, (corners, score, tag) in enumerate(zip(xyxy, scores, tags, strict=True),1):
        if isinstance(corners, (Mapping, str, bytes, bytearray)):
            raise ValueError("prediction coordinates: expected four numeric values")
        x1,y1,x2,y2=(_prediction_float(value, "coordinates") for value in corners)
        if type(tag) not in (int, float):
            raise ValueError("unknown category: expected a number")
        label = _lookup(names,tag)
        rows.append(dict(id=f"{image}:p{i:03d}",image_id=image,label=label,
                         bbox=[x1,y1,x2-x1,y2-y1],score=_prediction_float(score, "confidence")))
    return rows


def ensure_hash(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    observed = digest.hexdigest()
    if observed != expected:
        raise ValueError(f"unexpected SHA256 for {path.name}: {observed}")
    return observed


def export_pair(weights, dataset, output):
    # Heavy optional deps not needed to recalculate JSON evidence.
    import torch
    import ultralytics
    from ultralytics import YOLO
    from PIL import Image
    from yolo_audit import audit
    from html_report import protect_report_source, render_report

    checks = {"weights_sha256": ensure_hash(weights, WEIGHTS_SHA), "coco8_sha256":ensure_hash(dataset,COCO8_SHA)}
    case_path = output/"coco8-input.json"
    audit_path = output/"coco8-audit.json"
    evidence_path = output/"inference-evidence.json"
    report_path = output/"coco8-report.html"
    destinations = (case_path, audit_path, evidence_path, report_path)
    for source in (weights, dataset):
        protect_report_source(source, source.stat(), *destinations,
                              hint="choose a different --output directory")
    for target in destinations:
        if target.is_dir():  # Ordinary writes would also follow a symlink to a directory.
            raise IsADirectoryError(errno.EISDIR,
                                    "output target is a directory; choose a different --output directory",
                                    target.name)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    settings=dict(device="cpu",imgsz=640,conf=CONFIDENCE,iou=NMS_IOU,max_det=100,verbose=False,
                  save=False,augment=False,rect=True)
    images, truth, paths, val_hashes = [],[],[],{}
    runs, route_evidence=[],[]
    output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="boxcheck-images-") as temp_images:
        files=Path(temp_images)
        with ZipFile(dataset) as z:
            selected=sorted(name for name in z.namelist() if re.fullmatch(r"coco8/images/val/[0-9]{12}\.jpg",name))
            if len(selected) != 4:
                raise ValueError("expected all four original COCO8 validation images")
            for n in selected:
                member=Path(n)
                path=files/member.name
                raw=z.read(n)
                path.write_bytes(raw)
                val_hashes[path.name]=hashlib.sha256(raw).hexdigest()
                with Image.open(path) as im:
                    w,h=im.size
                images.append(dict(id=path.stem,width=w,height=h))
                paths.append(path)
            # Fresh model instances keep prediction settings and model state independent.
            seed_model=YOLO(str(weights))
            names={int(k):v for k,v in seed_model.names.items()}
            del seed_model
            for path in paths:
                truth.extend(coco_rows(path.stem,z.read(f"coco8/labels/val/{path.stem}.txt").decode().splitlines(),names))
        for do_nms, label, expected_e2e in ((False,"one-to-one / NMS-free",True),(True,"one-to-many / NMS",False)):
            model = YOLO(str(weights))
            result = model.predict(source=list(map(str,paths)),nms=do_nms,**settings)
            backend = model.predictor.model
            as_configured = bool(getattr(backend,"end2end",False))
            if model.predictor.args.nms is not do_nms or as_configured is not expected_e2e:
                raise RuntimeError(f"Could not verify {label} route: nms={model.predictor.args.nms!r}, backend.end2end={as_configured}")
            if [Path(item.path).stem for item in result] != [x["id"] for x in images]:
                raise RuntimeError("prediction order/images differ from labeled inputs")
            vals=[]
            for item, img in zip(result,images,strict=True):
                if tuple(item.orig_shape) != (img["height"],img["width"]):
                    raise RuntimeError(f"coordinate frame differs for {img['id']}")
                vals += pred_rows(img["id"],item.boxes.xyxy.tolist(),item.boxes.conf.tolist(),item.boxes.cls.tolist(),names)
            runs.append(dict(name=label,format="coco_xywh",predictions=vals))
            route_evidence.append(dict(name=label,nms=do_nms,backend_end2end=as_configured,predictions=len(vals)))
    data=dict(images=images, ground_truth_format="yolo_cxcywh",ground_truth=truth,runs=runs,
              confidence_threshold=CONFIDENCE,iou_threshold=MATCH_IOU)
    report=audit(data)
    versions=dict(ultralytics=ultralytics.__version__,torch=torch.__version__)
    evidence=dict(**checks, versions=versions, public_baseline=BASELINE, settings=settings,
                  image_sha256=val_hashes, selected_split="all COCO8 val images",routes=route_evidence)
    def dump(path,obj):
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    dump(case_path,data)
    dump(audit_path,report)
    dump(evidence_path,evidence)
    report_path.write_text(render_report(data,report),encoding="utf-8",newline="\n")
    for entry in report["runs"]:
        print(entry["name"],{k:v["counts"] for k,v in entry["rules"].items()})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    export_pair(a.weights,a.dataset,a.output)


if __name__ == "__main__":
    main()
