"""Deterministic BoxCheck audit queries: no model, chat transcript or network."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import sys

from .yolo_audit import (AuditInputError, MAX_EVIDENCE_SELECTIONS, _audit_compare_subset,
                        _audit_explain_cli, _audit_explain_subset, audit, audit_selected_predictions)

METRICS = ("tp", "fp", "fn")
RULES = ("class_first", "class_agnostic")
CASE_BYTES = 16 * 1024 * 1024
REQUEST_BYTES = 16 * 1024
REASONS = {
    "duplicates": "重复框",
    "localization_error": "与最佳重叠标注的重叠度低于阈值",
    "assignment_conflict": "存在满足阈值的同类候选标注，但该预测未获匹配",
    "wrong_class_matched": "与标注匹配，但类别不同",
    "wrong_class_overlap": "与异类标注重叠，且达到阈值",
    "background": "按当前审计精度未记录到非零重叠；极小的正重叠可能被舍入为零",
    "true_positive": "和同类标注成功匹配",
}


class EvidenceError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def fail(code, message):
    raise EvidenceError(code, message)


def _valid_id(value):
    return isinstance(value, str) and 0 < len(value) <= 120 and value == value.strip() and value.isprintable()


def _request_shape(request):
    if not isinstance(request, dict):
        fail("INVALID_REQUEST", "请求必须是结构化 JSON 对象，不能输入聊天结论。")
    action = request.get("action")
    if action not in ("compare", "explain") or request.get("rule") not in RULES:
        fail("INVALID_REQUEST", "明确选择 action: compare/explain 和 rule: class_first/class_agnostic。")
    key = "runs" if action == "compare" else "frames"
    values = request.get(key)
    lower, upper = (2, 8) if action == "compare" else (1, MAX_EVIDENCE_SELECTIONS)
    if set(request) != {"action", "rule", key} or not isinstance(values, list) or not lower <= len(values) <= upper:
        fail("INVALID_REQUEST", f"仅接受 action、rule、{key}（{lower}–{upper} 项）；阈值只能来自案例。")
    if action == "compare":
        if not all(_valid_id(name) for name in values) or len(set(values)) != len(values):
            fail("INVALID_REQUEST", "比较需要不同、完整的预测路名。")
    else:
        fields = ("run", "image_id", "prediction_id")
        if any(not isinstance(row, dict) or set(row) != set(fields)
               or not all(_valid_id(row[field]) for field in fields) for row in values):
            fail("INVALID_REQUEST", "每个框必须提供完整 run、image_id 和 prediction_id。")
        if len({tuple(row[field] for field in fields) for row in values}) != len(values):
            fail("INVALID_REQUEST", "同一请求不要重复查询同一预测框。")
    return action, request["rule"], values


def _frame(raw_runs, image_ids, selected, confidence, evidence, ground_truth):
    run_name, image_id, pred_id = (selected[k] for k in ("run","image_id","prediction_id"))
    if run_name not in raw_runs:
        fail("UNKNOWN_RUN", f"该案例没有预测路：{run_name}")
    if image_id not in image_ids:
        fail("UNKNOWN_IMAGE", f"该案例没有图片：{image_id}")
    run = raw_runs[run_name]
    rows = run["predictions"]
    pred = next((r for r in rows if r["id"] == pred_id and r["image_id"] == image_id), None)
    if pred is None:
        message = f"{run_name} / {image_id} 没有预测框 {pred_id}，不会借用另一条路同名的框。"
        if (type(run_name) is type(image_id) is type(pred_id) is str
                and type(run) is dict and type(run["name"]) is str and type(rows) is list):
            # The validated CLI case has unique prediction IDs within this run.
            owner = next((r["image_id"] for r in rows
                          if type(r) is dict and type(r["id"]) is type(r["image_id"]) is str
                          and r["id"] == pred_id and r["image_id"] != image_id), None)
            if owner is not None:
                message += f"该预测框在所选预测路中所属的图片：{owner}。"
        fail("UNKNOWN_PREDICTION", message)
    if pred["score"] < confidence:
        threshold_label = f"{confidence:g}"
        if float(threshold_label) != confidence:
            threshold_label = repr(confidence)
        fail("EXCLUDED_BY_CONFIDENCE", f"{pred_id} 的置信度低于当前阈值 {threshold_label}，本次没有参评。")
    entry = evidence.get((run_name, image_id, pred_id))
    if entry is None:
        fail("EVIDENCE_UNAVAILABLE", f"{pred_id} 没有可查的诊断明细；不推断结论。")
    record, occupied_by = entry
    kind = record.get("kind")
    if kind is None and record.get("correct_class") is True:
        kind = "true_positive"
    if kind not in REASONS:
        fail("EVIDENCE_UNAVAILABLE", f"{pred_id} 的诊断类别未支持；不推断结论。")
    if kind == "duplicates" and occupied_by is None:
        fail("EVIDENCE_UNAVAILABLE", f"{pred_id} 的占用者不能确认；不推断占用关系。")
    reason = REASONS[kind]
    if kind == "wrong_class_matched":
        gt_id = record.get("ground_truth_id")
        true_label = next((g["label"] for g in ground_truth
                           if g["image_id"] == image_id and g["id"] == gt_id), None)
        predicted_label = pred["label"]
        if (true_label is None or true_label == predicted_label or occupied_by is not None
                or record.get("correct_class", False) is not False
                or record.get("image_id") != image_id or record.get("prediction_id") != pred_id
                or record.get("prediction_label") != predicted_label
                or record.get("ground_truth_label", true_label) != true_label):
            fail("EVIDENCE_UNAVAILABLE", f"{pred_id} 的配对类别不能确认；不推断结论。")
        reason += f"：标注类别「{true_label}」，预测类别「{predicted_label}」"
    if occupied_by is not None:
        reason += f"：标注 {record['ground_truth_id']} 已由 {occupied_by} 正确匹配"
    return dict(selected, kind=kind, reason=reason, ground_truth_id=record["ground_truth_id"],
                iou=record["iou"], prediction_label=pred["label"], confidence=pred["score"],
                occupied_by=occupied_by)


def resolve(payload, request):
    return _resolve(payload, request)


def _resolve(payload, request, *, cli_images=False):
    action, rule, selections = _request_shape(request)
    if not isinstance(payload, dict):
        fail("INVALID_CASE", "案例必须是 JSON 对象。")
    if not payload.get("images"):
        fail("MISSING_IMAGES", "缺图像编号或尺寸；没有图片记录不能对照。")
    if payload.get("ground_truth") is None:
        fail("MISSING_GROUND_TRUTH", "没有人工标注，不能判断漏检；确定是空场景才填 []。")
    if not payload.get("runs"):
        fail("MISSING_PREDICTIONS", "案例没有提供模型预测组。")
    try:
        data = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",",":")).encode("utf-8")
        if len(data) > CASE_BYTES:
            raise ValueError("case exceeds maximum size")
        if action == "explain":
            keys = [(row["run"], row["image_id"], row["prediction_id"]) for row in selections]
            subset = isinstance(payload["runs"], list) and len({key[0] for key in keys}) < len(payload["runs"])
            if cli_images:
                report, evidence = _audit_explain_cli(payload, rule, keys, subset=subset)
            elif subset:
                report, evidence = _audit_explain_subset(payload, rule, keys)
            else:
                report, evidence = audit_selected_predictions(payload, rule, keys)
        elif isinstance(payload["runs"], list) and len(selections) < len(payload["runs"]):
            report = _audit_compare_subset(payload, rule, selections)
        else:
            report = audit(payload)
    except (AuditInputError, TypeError, ValueError, RecursionError) as exc:
        raise EvidenceError("INVALID_CASE", f"审计输入无效：{exc}") from exc
    named = {r["name"]: r for r in report["runs"]}
    result = {
        "source": "local_deterministic_audit", "action": action, "rule": rule,
        "case_sha256": hashlib.sha256(data).hexdigest(), "iou_threshold": report["iou_threshold"],
        "confidence_threshold": report["confidence_threshold"],
    }
    if action == "compare":
        for label in selections:
            if label not in named:
                fail("UNKNOWN_RUN", f"该案例没有预测路：{label}")
        rows = [dict(name=label, counts={k: named[label]["rules"][rule]["counts"][k] for k in METRICS})
                for label in selections]
        minima = min(r["counts"]["fn"] for r in rows)
        maxima = max(r["counts"]["fn"] for r in rows)
        result.update(runs=rows, fewest_misses=[r["name"] for r in rows if r["counts"]["fn"] == minima],
                      most_misses=[r["name"] for r in rows if r["counts"]["fn"] == maxima], miss_gap=maxima-minima)
    else:
        raw_runs = {r["name"]:r for r in payload["runs"]}
        ids = {r["id"] for r in payload["images"]}
        result["frames"] = [_frame(raw_runs,ids,selection,result["confidence_threshold"],evidence,
                                   payload["ground_truth"]) for selection in selections]
    return result


def to_html(result):
    def cell(value):
        return escape("—" if value is None else str(value))
    def table(head, rows):
        return "<table><thead><tr>"+"".join(f"<th>{cell(x)}</th>" for x in head)+"</tr></thead><tbody>"+ "".join(
            "<tr>"+"".join(f"<td>{cell(x)}</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table>"
    if result["action"] == "compare":
        content = table(("预测路","正确检出 TP","误报 FP","漏检 FN"),
                        [(r["name"], *(r["counts"][k] for k in METRICS)) for r in result["runs"]])
        if result["miss_gap"] == 0:
            content += "<p>各条路的漏检数相同。</p>"
        else:
            content += ("<p>漏检最多："+cell("；".join(result["most_misses"]))+
                        "；漏检最少："+cell("；".join(result["fewest_misses"]))+
                        f"。最多和最少相差 {result['miss_gap']} 个。</p>")
    else:
        content = table(("预测路","图","预测框","标注框","IoU","原因"),
                        [(r["run"], r["image_id"], r["prediction_id"], r["ground_truth_id"],
                          r["iou"], r["reason"]) for r in result["frames"]])
    return ('''<!doctype html><html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>框检 · 查证结果</title>
<style>body{margin:5% auto;padding:0 16px;max-width:60rem;background:#f5f8fb;color:#1a2c3c;font:16px system-ui}
main{background:#fff;border:1px solid #d5e1e9;border-radius:14px;padding:22px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{padding:.65rem;text-align:left;border-bottom:1px solid #d5e1e9;min-width:4ch}
th{background:#e9f3fa}code{overflow-wrap:anywhere}p{line-height:1.5}</style>
<main><h1>框检 · 查证结果</h1><p>由案例原始标注和预测重算，不是聊天模型的答复。</p>'''
            + f"<p>规则：{cell(result['rule'])} · IoU 阈值：{cell(result['iou_threshold'])} · "
              f"置信度阈值：{cell(result['confidence_threshold'])}</p>"
            + '<div class="scroll">'+content+'</div><p>案例 SHA-256：<code>'
            +cell(result["case_sha256"])+"</code></p></main></html>")


class _JsonReadIssue(ValueError):
    """A fixed diagnostic safe to show without echoing source content."""


def _pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise _JsonReadIssue("JSON 含重复字段")
        result[k] = v
    return result


def _bad_constant(_):
    raise _JsonReadIssue("JSON 不能含 NaN 或 Infinity")


def read_json(path, limit, *, role="指定 JSON"):
    try:
        with Path(path).open("rb") as f:
            data = f.read(limit+1)
        if len(data) > limit:
            raise _JsonReadIssue("文件超过大小上限")
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=_pairs, parse_constant=_bad_constant)
    except FileNotFoundError:
        detail = "找不到文件"
    except IsADirectoryError:
        detail = "需要文件，不是目录"
    except PermissionError:
        detail = "没有读取权限"
    except OSError:
        detail = "无法读取文件"
    except json.JSONDecodeError as exc:
        detail = f"JSON 格式错误（第 {exc.lineno} 行，第 {exc.colno} 列）"
    except UnicodeError:
        detail = "需要 UTF-8 编码"
    except _JsonReadIssue as exc:
        detail = str(exc)
    except RecursionError:
        detail = "JSON 嵌套过深"
    except ValueError:
        detail = "JSON 含无法读取的值"
    raise EvidenceError("CANNOT_READ_JSON", f"无法读取{role}：{detail}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", help="审计输入 JSON（含图片、人工标注和模型预测）")
    ap.add_argument("request", help="明确比较或逐框查证的请求 JSON，不能用自由文本或模型生成的答案")
    ap.add_argument("--format", choices=("json","html"), default="json")
    args = ap.parse_args(argv)
    try:
        result = _resolve(read_json(args.case, CASE_BYTES, role="案例 JSON"),
                          read_json(args.request, REQUEST_BYTES, role="请求 JSON"), cli_images=True)
    except EvidenceError as err:
        sys.stderr.buffer.write((f"{err.code}: {err}\n").encode("utf-8", "backslashreplace"))
        return 2
    text = to_html(result) if args.format == "html" else json.dumps(result,ensure_ascii=False,indent=2)
    sys.stdout.buffer.write((text+"\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
