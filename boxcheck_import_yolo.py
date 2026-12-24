"""Import local YOLO detection TXT files for deterministic BoxCheck auditing.

This is an offline converter, not a QwenPaw tool or a model runner.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

from .payload_output import describe_payload_output_error, open_new_payload
from .yolo_audit import AuditInputError, MAX_ROWS, MAX_TOTAL_PREDICTIONS, audit

DEFAULT_IOU = .50
DEFAULT_CONF = .25
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_IMAGES = 2000
MAX_CLASSES = 5000
MAX_RUNS = 8
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_CLASS_ID = re.compile(r"[0-9]{1,9}")
_RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
             *(f"{kind}{n}" for kind in ("COM", "LPT") for n in "123456789¹²³")}


class YoloImportError(AuditInputError):
    """The local YOLO input does not meet the import contract."""


def _name(value, field):
    if (not isinstance(value, str) or not value or value != value.strip()
            or len(value) > 120 or not value.isprintable()):
        raise YoloImportError(f"{field}: expected a nonempty printable string of up to 120 characters")
    return value


def _keys(obj, required, optional, field):
    if (not isinstance(obj, dict) or not required <= obj.keys()
            or (obj.keys() - required - optional)):
        req = ", ".join(sorted(required))
        opt = ", ".join(sorted(optional))
        raise YoloImportError(f"{field}: expected exactly {req}" + (f"; optional: {opt}" if opt else ""))


def _object_pairs(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise YoloImportError("manifest: duplicate JSON key")
        obj[key] = val
    return obj


def _bad_json_constant(_):
    raise YoloImportError("manifest: nonfinite numbers are not allowed")


class _InputBudget:
    def __init__(self):
        self.remaining = MAX_INPUT_BYTES

    def read(self, path, field, *, missing_hint, seen_files=None):
        try:
            if not path.is_file():
                if not path.exists():
                    raise YoloImportError(f"{field}: missing file; {missing_hint}")
                raise YoloImportError(f"{field}: expected a regular file")
            with path.open("rb") as src:
                bound = self.remaining + 1
                first = bound
                if seen_files is not None:
                    info = os.fstat(src.fileno())
                    # Inspect the object actually read, not a second path lookup.
                    # A platform without a usable inode still has the path guard.
                    if stat.S_ISREG(info.st_mode):
                        if info.st_ino:
                            identity = (info.st_dev, info.st_ino)
                            if identity in seen_files:
                                raise YoloImportError(f"{field}: multiple images reference the same physical label file")
                            seen_files.add(identity)
                        hint = getattr(info,"st_size",None)
                        if type(hint) is int and hint >= 0:
                            first = min(bound,hint+1)
                data = src.read(first)
                # A filled small read means the hint may be stale. Only
                # actual bytes from the same descriptor decide the limit.
                if first < bound and len(data) == first:
                    rest = bound-first
                    tail = src.read(rest)
                    if len(tail) >= rest:
                        raise YoloImportError(f"{field}: combined input limit 16 MiB exceeded")
                    data += tail
                    del tail
        except OSError as exc:
            raise YoloImportError(f"{field}: cannot read file ({exc.strerror or type(exc).__name__})") from None
        if len(data) > self.remaining:
            raise YoloImportError(f"{field}: combined input limit 16 MiB exceeded")
        self.remaining -= len(data)
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise YoloImportError(f"{field}: expected UTF-8 text") from None


def _label_file(value, field):
    if not isinstance(value, str) or not 0 < len(value) <= 240 or not value.isprintable():
        raise YoloImportError(f"{field}: expected a relative .txt path up to 240 characters")
    parts = value.split("/")
    if (not value.casefold().endswith(".txt") or any(c in value for c in '<>:"\\|?*')
            or any(not x or x in (".", "..") or x != x.strip() or x.endswith(".")
                   or len(x) > 120 or x.split(".")[0].rstrip().upper() in _RESERVED
                   for x in parts)):
        raise YoloImportError(f"{field}: expected a portable relative .txt path with '/' separators")
    return parts


def _read_manifest(path, budget):
    try:
        text = budget.read(Path(path), "manifest", missing_hint="provide the required JSON with images and classes")
        meta = json.loads(text, object_pairs_hook=_object_pairs,
                          parse_constant=_bad_json_constant)
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        if isinstance(exc, YoloImportError):
            raise
        if isinstance(exc, json.JSONDecodeError):
            raise YoloImportError(f"manifest:{exc.lineno}:{exc.colno}: invalid JSON") from None
        raise YoloImportError("manifest: invalid or excessively complex JSON") from None
    _keys(meta, {"classes", "images"}, set(), "manifest")
    classes = meta["classes"]
    if not isinstance(classes, list) or not 1 <= len(classes) <= MAX_CLASSES:
        raise YoloImportError(f"manifest.classes: expected 1 to {MAX_CLASSES} class names ordered by class_id")
    classes = [_name(x, f"manifest.classes[{i}]") for i, x in enumerate(classes)]
    if len(set(classes)) != len(classes):
        raise YoloImportError("manifest.classes: duplicate names could merge different classes")
    raw_images = meta["images"]
    if not isinstance(raw_images, list) or not 1 <= len(raw_images) <= MAX_IMAGES:
        raise YoloImportError(f"manifest.images: expected 1 to {MAX_IMAGES} image records")
    images, label_parts, seen_images, seen_labels = [], [], set(), set()
    for i, raw in enumerate(raw_images):
        key = f"manifest.images[{i}]"
        _keys(raw, {"id", "width", "height"}, {"label_file"}, key)
        iid = _name(raw["id"], f"{key}.id")
        if iid in seen_images:
            raise YoloImportError(f"{key}.id: duplicate image ID")
        seen_images.add(iid)
        width, height = raw["width"], raw["height"]
        if any(type(d) is not int or not 1 <= d <= 1000000 for d in (width, height)):
            raise YoloImportError(f"{key}: dimensions must be integers in [1,1000000]")
        parts = _label_file(raw.get("label_file", iid + ".txt"), f"{key}.label_file")
        label_key = tuple(x.casefold() for x in parts)
        if label_key in seen_labels:
            raise YoloImportError(f"{key}.label_file: duplicate relative path (case-insensitive)")
        seen_labels.add(label_key)
        label_parts.append(parts)
        images.append({"id": iid, "width": width, "height": height})
    return classes, images, label_parts


def _root(path, field):
    try:
        root = Path(path).resolve(strict=True)
        if not root.is_dir():
            raise YoloImportError(f"{field}: expected a label directory")
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        if isinstance(exc, YoloImportError):
            raise
        raise YoloImportError(f"{field}: label directory unavailable") from None
    return root


def _in_root(root, parts, field):
    try:
        path = root.joinpath(*parts).resolve()
    except (OSError, RuntimeError):
        raise YoloImportError(f"{field}: cannot resolve file") from None
    if not path.is_relative_to(root):
        raise YoloImportError(f"{field}: resolved path is outside the selected root")
    return path


def _unit(token, field):
    if len(token) <= 64 and _DECIMAL.fullmatch(token):
        value = float(token)
        if math.isfinite(value) and 0 <= value <= 1:
            return value
    raise YoloImportError(f"{field}: expected a finite number in [0,1]")


def _export_half_steps(token):
    """Closed lower and upper half-bin widths of a canonical %.6g token."""
    mantissa, _, exponent = token.partition("e")
    integer, _, fraction = mantissa.lstrip("+-").partition(".")
    significant = (integer + fraction).lstrip("0")
    if not significant:
        return 0.0, 0.0
    step_exp = int(exponent or "0") + len(significant) - len(fraction) - 7
    up = float(f"5e{step_exp}")
    # Immediately below a decimal power the six-digit grid is ten times finer.
    down = float(f"5e{step_exp-1}") if significant.rstrip("0") == "1" else up
    return down, up


def _axis_bounds(center, extent, image_size, strict_edges, loc):
    lo, hi = center - extent / 2, center + extent / 2
    if lo * image_size >= -1e-9 and hi * image_size <= image_size + 1e-9:
        return center, extent, 0
    if not strict_edges:
        printed_center, printed_extent = format(center, ".6g"), format(extent, ".6g")
        if float(printed_center) == center and float(printed_extent) == extent:
            center_down, center_up = _export_half_steps(printed_center)
            extent_down, _ = _export_half_steps(printed_extent)
            # A narrower source extent helps either spill. A center shift
            # helps only in the direction away from that edge.
            left = min(1e-6, center_up + extent_down / 2)
            right = min(1e-6, center_down + extent_down / 2)
            if -lo <= left + 2e-16 and hi - 1 <= right + 2e-16:
                clip_lo, clip_hi = max(0.0, lo), min(1.0, hi)
                return (clip_lo + clip_hi) / 2, clip_hi - clip_lo, int(lo < 0) + int(hi > 1)
    raise YoloImportError(f"{loc}: normalized bbox lies outside the image; check coordinates")

def _parse_row(words, label, image, line, loc, classes, prediction, strict_edges):
    ncol = 6 if prediction else 5
    if len(words) != ncol:
        suffix = " (export detection with save_conf=True; track IDs are not supported)" if prediction else ""
        raise YoloImportError(f"{loc}: expected {ncol} columns, found {len(words)}{suffix}")
    if not _CLASS_ID.fullmatch(words[0]) or int(words[0]) >= len(classes):
        raise YoloImportError(f"{loc}: class_id must be a known zero-based integer")
    cx, cy, w, h = (_unit(v, f"{loc}: normalized bbox.{k}")
                     for k, v in zip(("cx", "cy", "w", "h"), words[1:5]))
    if w <= 0 or h <= 0:
        raise YoloImportError(f"{loc}: bbox width and height must be positive")
    width, height = image["width"], image["height"]
    cx, w, clipped_x = _axis_bounds(cx, w, width, strict_edges, loc)
    cy, h, clipped_y = _axis_bounds(cy, h, height, strict_edges, loc)
    x1, y1, x2, y2 = ((cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height)
    if min(width, x2) <= max(0, x1) or min(height, y2) <= max(0, y1):
        raise YoloImportError(f"{loc}: bbox is degenerate after normalization")
    row = {"id": f"img{label:04d}:line{line:08d}", "image_id": image["id"],
           "label": classes[int(words[0])], "bbox": [cx, cy, w, h]}
    if prediction:
        row["score"] = _unit(words[5], f"{loc}: confidence")
    return row, clipped_x + clipped_y


def _read_dir(root, role, images, label_parts, classes, budget, repairs, *,
              prediction, strict_edges, total_before=0):
    out, used, seen_files = [], set(), set()
    for i, (parts, image) in enumerate(zip(label_parts, images), 1):
        field = f"{role}/{('/'.join(parts))}"
        path = _in_root(root, parts, field)
        if path in used:
            raise YoloImportError(f"{field}: multiple images resolve to the same label file")
        used.add(path)
        text = budget.read(path, field, seen_files=seen_files,
                           missing_hint="use an explicitly empty TXT only after confirming zero boxes for this image")
        # Skip building a line list only for long, explicitly blank files
        # with evidence of many lines, not a single giant padded line.
        if len(text) >= 4096:
            head = text[:64]
            if head.isspace() and head.count("\n") >= 2 and text[-64:].isspace() and text.isspace():
                continue
        for j, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            loc = f"{field}:{j}"
            if len(out) >= MAX_ROWS:
                raise YoloImportError(f"{loc}: row limit {MAX_ROWS} exceeded")
            if prediction and total_before + len(out) >= MAX_TOTAL_PREDICTIONS:
                raise YoloImportError(f"{loc}: total prediction limit {MAX_TOTAL_PREDICTIONS} exceeded")
            row, clipped = _parse_row(line.split(), i, image, j, loc, classes, prediction, strict_edges)
            out.append(row)
            if clipped:
                repairs.append((loc, clipped))
    return out


def _threshold(value, field, lowest):
    if type(value) in (int, float) and lowest <= value <= 1:
        return float(value)
    raise YoloImportError(f"{field}: expected finite number in [{lowest},1]")


def build_payload(manifest_path, gt_dir, results, *, iou_threshold=DEFAULT_IOU,
                  confidence_threshold=DEFAULT_CONF, strict_edges=False, edge_corrections=None):
    """Convert a manifest and local directories into a BoxCheck audit payload.

    results is a sequence of (run_name, prediction_directory). All expected
    TXT files must exist. A blank file means exactly zero boxes for that image.
    Last-place six-significant-digit export spills are reported through the
    optional edge_corrections list as (relative_file_and_line, edge_count).
    strict_edges disables the export-compatibility fallback.
    """
    iou = _threshold(iou_threshold, "IoU threshold", 1e-12)
    conf = _threshold(confidence_threshold, "confidence threshold", 0)
    if not isinstance(results, (list, tuple)) or not 1 <= len(results) <= MAX_RUNS:
        raise YoloImportError(f"results: provide 1 to {MAX_RUNS} prediction directories")
    names, roots = set(), []
    for i, pair in enumerate(results):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise YoloImportError(f"results[{i}]: expected (name, directory)")
        name = _name(pair[0], f"results[{i}].name")
        if name in names:
            raise YoloImportError(f"results[{i}].name: duplicate run name")
        names.add(name)
        roots.append((name, _root(pair[1], f"prediction {name}")))
    gt_root = _root(gt_dir, "ground truth")
    budget = _InputBudget()
    classes, images, label_parts = _read_manifest(manifest_path, budget)
    repairs = []
    truth = _read_dir(gt_root, "ground truth", images, label_parts, classes, budget, repairs,
                      prediction=False, strict_edges=strict_edges)
    runs, total = [], 0
    for name, root in roots:
        preds = _read_dir(root, f"prediction {name}", images, label_parts, classes, budget, repairs,
                          prediction=True, strict_edges=strict_edges, total_before=total)
        total += len(preds)
        runs.append({"name": name, "format": "yolo_cxcywh", "predictions": preds})
    if edge_corrections is not None:
        edge_corrections.extend(repairs)
    return {"images": images, "ground_truth_format": "yolo_cxcywh", "ground_truth": truth,
            "runs": runs, "iou_threshold": iou, "confidence_threshold": conf}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline YOLO detection TXT import and BoxCheck audit.")
    parser.add_argument("--manifest", "--images", required=True, type=Path,
                        help="JSON with classes and image IDs/sizes, optional label_file")
    parser.add_argument("--gt", required=True, help="ground-truth label directory")
    parser.add_argument("--result", action="append", nargs=2, required=True, metavar=("NAME", "DIR"),
                        help="repeat for each prediction directory (export scores)")
    parser.add_argument("--iou", "--iou-threshold", type=float, default=DEFAULT_IOU)
    parser.add_argument("--conf", "--confidence", "--confidence-threshold", type=float, default=DEFAULT_CONF)
    parser.add_argument("--payload-out", type=Path, help="optional new/unused path for normalized JSON")
    parser.add_argument("--strict-edges", action="store_true", help="reject even six-digit export edge spill")
    parser.add_argument("--write-compact-payload", action="store_true",
                        help="write compact UTF-8 JSON (requires --payload-out)")
    args = parser.parse_args(argv)
    if args.write_compact_payload and args.payload_out is None:
        parser.error("--write-compact-payload requires --payload-out")
    if args.gt == "":
        parser.error("--gt requires a nonempty label directory; use . explicitly for the current directory")
    if any(directory == "" for _, directory in args.result):
        parser.error("--result requires a nonempty label directory; use . explicitly for the current directory")
    repairs = []
    try:
        payload = build_payload(args.manifest, Path(args.gt), args.result, iou_threshold=args.iou,
                                confidence_threshold=args.conf, strict_edges=args.strict_edges,
                                edge_corrections=repairs)
        report = audit(payload)
        if args.payload_out:
            try:
                with open_new_payload(args.payload_out) as dst:
                    if args.write_compact_payload:
                        json.dump(payload, dst, ensure_ascii=False, separators=(",",":"))
                    else:
                        json.dump(payload, dst, ensure_ascii=True, indent=2)
                    dst.write("\n")
            except OSError as exc:
                raise YoloImportError(describe_payload_output_error(exc)) from exc
    except (AuditInputError, OSError) as exc:
        # Keep stdout machine-readable and empty when preflight/audit fails.
        print(f"YOLO import: {exc}", file=sys.stderr)
        return 2
    if repairs:
        locations = "; ".join(loc for loc, _ in repairs[:5])
        if len(repairs) > 5:
            locations += "; …"
        print(f"YOLO import warning: clipped {len(repairs)} box(es), "
              f"{sum(n for _, n in repairs)} edge(s) at six-significant-digit export tolerance: {locations}",
              file=sys.stderr)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
