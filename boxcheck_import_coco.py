"""Convert native COCO bbox annotations and detection results with no external dependencies."""
import argparse
from itertools import islice
import json
from pathlib import Path
import sys

from .payload_output import describe_payload_output_error, open_new_payload
from .yolo_audit import AuditInputError, MAX_ROWS, MAX_TOTAL_PREDICTIONS, audit

JSON_BUDGET = 16 * 1024 * 1024
MAX_CATEGORY_ID = (1 << 53) - 1
MAX_IMAGES = 2000
MAX_CATEGORIES = 5000
MAX_RUNS = 8


class CocoImportError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _fail(code, message):
    raise CocoImportError(code, message)


def _get_row(row, pos):
    if not isinstance(row, dict):
        _fail("INVALID_ROW", f"{pos}: expected an object")
    return row


def _get_id(value, pos):
    if type(value) is not int or not 0 <= value <= MAX_CATEGORY_ID:
        _fail("INVALID_ID", f"{pos}: expected an integer in [0, {MAX_CATEGORY_ID}]")
    return value


def _word(word, pos):
    if not isinstance(word, str) or not word or word != word.strip() or not word.isprintable() or len(word) > 120:
        _fail("INVALID_NAME", f"{pos}: expected a printable name of 1–120 characters without edge whitespace")
    return word


def _reject_ignore(row, pos):
    for flag in ("iscrowd", "ignore"):
        if flag in row:
            value = row[flag]
            if value is not False and not (type(value) is int and value == 0):
                _fail("UNSUPPORTED_IGNORED_BOX", f"{pos}.{flag}: crowd/ignore is not supported; do not silently count it")


def _box(row, pos, box_id, images, category_names, prediction=False):
    row = _get_row(row, pos)
    _reject_ignore(row,pos)
    image_id = _get_id(row.get("image_id"),pos+".image_id")
    category_id = _get_id(row.get("category_id"),pos+".category_id")
    if image_id not in images:
        _fail("UNKNOWN_IMAGE_ID", f"{pos}: image_id {image_id} is not in annotations images")
    if category_id not in category_names:
        _fail("UNKNOWN_CATEGORY_ID", f"{pos}: category_id {category_id} is not in annotations categories")
    bbox = row.get("bbox")
    result = {"id":box_id, "image_id":str(image_id), "label":category_names[category_id],
              "bbox":list(bbox) if isinstance(bbox,list) else bbox}
    if prediction:
        result["score"] = row.get("score")
    return result


def _convert_and_audit(ground_truth, named_results, iou_threshold, confidence_threshold):
    if not isinstance(ground_truth, dict):
        _fail("INVALID_ANNOTATIONS", "native COCO ground truth must be an object")
    images, categories, annotations = (ground_truth.get(k) for k in ("images","categories","annotations"))
    if not isinstance(images,list) or not 1 <= len(images) <= MAX_IMAGES:
        _fail("INVALID_IMAGES", f"images: expected a nonempty array (maximum {MAX_IMAGES})")
    if not isinstance(categories,list) or not 1 <= len(categories) <= MAX_CATEGORIES:
        _fail("INVALID_CATEGORIES", f"categories: expected a nonempty array (maximum {MAX_CATEGORIES})")
    if annotations is None:
        _fail("MISSING_ANNOTATIONS", "annotations is missing/null; only explicitly use [] for a known empty set")
    if not isinstance(annotations,list) or len(annotations) > MAX_ROWS:
        _fail("INVALID_ANNOTATIONS", f"annotations: expected an array (maximum {MAX_ROWS})")
    if not isinstance(named_results,dict) or not 1 <= len(named_results) <= MAX_RUNS:
        _fail("INVALID_RESULTS", f"expected 1–{MAX_RUNS} named COCO detection result arrays")

    image_map, category_map, used_names = {}, {}, set()
    for i,row in enumerate(images):
        pos = f"images[{i}]"
        row = _get_row(row,pos)
        key = _get_id(row.get("id"),pos+".id")
        if key in image_map:
            _fail("DUPLICATE_IMAGE_ID", f"{pos}: duplicate image id {key}")
        w,h = row.get("width"),row.get("height")
        if any(type(k) is not int or not 1 <= k <= 1_000_000 for k in (w,h)):
            _fail("INVALID_SIZE", f"{pos}: width and height must be positive integers up to 1000000")
        image_map[key] = dict(id=str(key),width=w,height=h)
    for i,row in enumerate(categories):
        pos = f"categories[{i}]"
        row = _get_row(row,pos)
        key = _get_id(row.get("id"),pos+".id")
        name = _word(row.get("name"),pos+".name")
        if key in category_map:
            _fail("DUPLICATE_CATEGORY_ID", f"{pos}: duplicate category id {key}")
        if name in used_names:
            _fail("DUPLICATE_CATEGORY_NAME", f"{pos}: category name {name!r} would merge distinct IDs")
        category_map[key] = name
        used_names.add(name)

    labels, seen = [], set()
    for i,row in enumerate(annotations):
        pos = f"annotations[{i}]"
        row = _get_row(row,pos)
        key = _get_id(row.get("id"),pos+".id")
        if key in seen:
            _fail("DUPLICATE_ANNOTATION_ID", f"{pos}: repeated annotation id {key}")
        seen.add(key)
        labels.append(_box(row,pos,f"gt:{key}",image_map,category_map))

    runs,total = [],0
    for name,rows in named_results.items():
        _word(name,"run name")
        if not isinstance(rows,list) or len(rows) > MAX_ROWS:
            _fail("INVALID_RESULTS", f"{name!r}: expected a detection result array (maximum {MAX_ROWS}); [] is allowed")
        total += len(rows)
        if total > MAX_TOTAL_PREDICTIONS:
            _fail("INVALID_RESULTS", f"total prediction limit {MAX_TOTAL_PREDICTIONS} exceeded")
        items = [_box(row,f"{name!r}[{i-1}]",f"pred:{i:05}",image_map,category_map,True) for i,row in enumerate(rows,1)]
        runs.append(dict(name=name,format="coco_xywh",predictions=items))
    payload = dict(images=list(image_map.values()),ground_truth_format="coco_xywh",ground_truth=labels,
                   runs=runs,iou_threshold=iou_threshold,confidence_threshold=confidence_threshold)
    try:
        report = audit(payload)
    except AuditInputError as exc:
        raise CocoImportError("INVALID_AUDIT_INPUT", f"normalized BoxCheck input: {exc}") from exc
    return payload,report


def convert_coco(ground_truth, named_results, *, iou_threshold=.5, confidence_threshold=.25):
    """Return a validated BoxCheck payload from parsed native COCO data."""
    return _convert_and_audit(ground_truth,named_results,iou_threshold,confidence_threshold)[0]


def _object(pairs):
    obj = {}
    for key,value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def _nonfinite(_):
    raise ValueError("non-finite JSON literal")


def _read(path, remaining, source):
    try:
        with Path(path).open("rb") as f:
            raw=f.read(remaining+1)
        if len(raw) > remaining:
            _fail("INPUT_LIMIT", f"{source}: combined JSON input exceeds {JSON_BUDGET // 1024 // 1024} MiB")
        return json.loads(raw.decode("utf-8-sig"),object_pairs_hook=_object,parse_constant=_nonfinite),remaining-len(raw)
    except CocoImportError:
        raise
    except OSError as exc:
        # A filesystem error's string can contain the selected private path.
        if isinstance(exc, FileNotFoundError):
            detail = "file not found"
        elif isinstance(exc, IsADirectoryError):
            detail = "expected a regular file, not a directory"
        elif isinstance(exc, PermissionError):
            detail = "permission denied"
        else:
            detail = "file could not be read"
        raise CocoImportError("CANNOT_READ_JSON", f"could not read explicitly selected JSON ({source}): {detail}") from exc
    except (ValueError, RecursionError) as exc:
        raise CocoImportError("CANNOT_READ_JSON", f"could not read explicitly selected JSON ({source}): {exc}") from exc


def _format(data, *, compact=False):
    layout = {"separators": (",",":")} if compact else {"indent": 2}
    return (json.dumps(data,ensure_ascii=False,allow_nan=False,**layout)+"\n").encode("utf-8")


def _write_pretty_payload(stream, data):
    fragments=json.JSONEncoder(ensure_ascii=False,allow_nan=False,indent=2).iterencode(data)
    # Batch encoder fragments without materializing the whole text and its UTF-8 copy.
    while block := "".join(islice(fragments,4096)):
        stream.write(block.encode("utf-8"))
    stream.write(b"\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt",required=True,help="native COCO annotations JSON")
    parser.add_argument("--result",action="append",required=True,nargs=2,metavar=("NAME","FILE"),
                        help="one named native bbox results JSON array; may repeat up to eight times")
    parser.add_argument("--iou-threshold",type=float,default=.5)
    parser.add_argument("--confidence-threshold",type=float,default=.25)
    parser.add_argument("--payload-out",help="optional new file for validated BoxCheck JSON (never overwrites)")
    parser.add_argument("--write-compact-payload",action="store_true",
                        help="write compact UTF-8 JSON (requires --payload-out)")
    args = parser.parse_args(argv)
    if args.write_compact_payload and not args.payload_out:
        parser.error("--write-compact-payload requires --payload-out")
    if args.payload_out == "":
        parser.error("--payload-out requires a nonempty output filename")
    try:
        names=[name for name,_ in args.result]
        if not 1 <= len(names) <= MAX_RUNS or len(set(names)) != len(names):
            _fail("INVALID_RESULTS", "use 1–8 unique result names")
        truth,budget = _read(args.gt,JSON_BUDGET,"--gt")
        runs = {}
        for name,path in args.result:
            runs[name],budget = _read(path,budget,f"--result {name[:120]!r}")
        x,report = _convert_and_audit(truth,runs,args.iou_threshold,args.confidence_threshold)
        if args.payload_out:
            try:
                with open_new_payload(args.payload_out, binary=True) as f:
                    if args.write_compact_payload:
                        f.write(_format(x,compact=True))
                    else:
                        _write_pretty_payload(f,x)
            except OSError as exc:
                raise CocoImportError("CANNOT_WRITE_PAYLOAD", f"could not create new output file: {describe_payload_output_error(exc)}") from exc
    except CocoImportError as err:
        sys.stderr.buffer.write(f"{err.code}: {err}\n".encode("utf-8", "backslashreplace"))
        return 2
    sys.stdout.buffer.write(_format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
