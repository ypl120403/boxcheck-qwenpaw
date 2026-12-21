"""Deterministic fixed-threshold diagnostics for object detection predictions."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math

SCHEMA_VERSION = "1.0"
MAX_ROWS = 5000
MAX_TOTAL_PREDICTIONS = 10000
MAX_PAIRS = 500000
MAX_DETAIL = 120
MAX_EVIDENCE_SELECTIONS = 16
IOU_DECIMALS = 12
FORMATS = {"coco_xywh", "yolo_cxcywh"}
FP_KINDS = ("duplicates", "wrong_class_overlap", "localization_error", "background", "assignment_conflict")


class AuditInputError(ValueError):
    """The requested diagnostic comparison cannot be performed as specified."""


@dataclass(frozen=True, slots=True)
class Box:
    id: str
    image: str
    label: str
    xyxy: tuple
    score: float | None = None


def _obj(x, field):
    if not isinstance(x, dict):
        raise AuditInputError(f"{field}: expected an object")
    return x


def _rows(x, field, max_rows):
    if not isinstance(x, list):
        raise AuditInputError(f"{field}: expected an array")
    if len(x) > max_rows:
        raise AuditInputError(f"{field}: row limit {max_rows} exceeded")
    return x


def _str(x, field):
    if (not isinstance(x, str) or not x or x != x.strip() or len(x) > 120
            or (not x.isprintable() if type(x) is str else any(not c.isprintable() for c in x))):
        raise AuditInputError(f"{field}: expected a nonempty printable string of up to 120 characters")
    return x


def _num(x, field):
    if type(x) not in (int, float):
        raise AuditInputError(f"{field}: expected a finite number")
    try:
        out = float(x)
    except OverflowError:
        raise AuditInputError(f"{field}: expected a finite number") from None
    if not math.isfinite(out):
        raise AuditInputError(f"{field}: expected a finite number")
    return out


def _prob(x, field, *, positive=False):
    x = _num(x, field)
    if not (0 <= x <= 1) or (positive and x == 0):
        raise AuditInputError(f"{field}: out of range {'(0, 1]' if positive else '[0, 1]'}")
    return x


def _format(x, field):
    if not isinstance(x, str) or x not in FORMATS:
        raise AuditInputError(f"{field}: declare coco_xywh or yolo_cxcywh explicitly")
    return x


def _parse_boxes(rows, fmt, images, path, score):
    out, ids = [], set()
    for i, row in enumerate(rows):
        key = f"{path}[{i}]"
        r = _obj(row, key)
        bid = _str(r.get("id"), key + ".id")
        if bid in ids:
            raise AuditInputError(f"{key}.id: duplicate id {bid!r}")
        ids.add(bid)
        image = _str(r.get("image_id"), key + ".image_id")
        if image not in images:
            raise AuditInputError(f"{key}.image_id: unknown image_id {image!r}")
        label = _str(r.get("label"), key + ".label")
        b = r.get("bbox")
        if not isinstance(b, list) or len(b) != 4:
            raise AuditInputError(f"{key}.bbox: expected four coordinates")
        x,y,w,h = (_num(v, f"{key}.bbox[{i}]") for i,v in enumerate(b))
        width,height = images[image]
        if w <= 0 or h <= 0:
            raise AuditInputError(f"{key}.bbox: width and height must be positive")
        if fmt == "yolo_cxcywh":
            x1,y1,x2,y2 = (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height
        else:
            x1,y1,x2,y2=x,y,x+w,y+h
        if not all(map(math.isfinite,(x1,y1,x2,y2))) or x1 < -1e-9 or y1 < -1e-9 or x2 > width+1e-9 or y2 > height+1e-9:
            raise AuditInputError(f"{key}.bbox: outside image bounds for declared format {fmt}")
        x1,y1,x2,y2=max(0.,x1),max(0.,y1),min(width,x2),min(height,y2)
        if x2 <= x1 or y2 <= y1:
            raise AuditInputError(f"{key}.bbox: degenerate after normalization")
        prob = _prob(r.get("score"), key + ".score") if score else None
        out.append(Box(bid,image,label,(x1,y1,x2,y2),prob))
    return out


def _overlap(a,b):
    x1,y1,x2,y2=a.xyxy
    u1,v1,u2,v2=b.xyxy
    # Normalized coordinates are finite. A separated x-axis needs no y work.
    overlap=(x2 if x2 <= u2 else u2)-(x1 if x1 >= u1 else u1)
    if overlap <= 0:
        return 0.
    height=(y2 if y2 <= v2 else v2)-(y1 if y1 >= v1 else v1)
    if height <= 0:
        return 0.
    intersection=overlap*height
    if intersection <= 0.:
        return 0.
    return intersection/((x2-x1)*(y2-y1)+(u2-u1)*(v2-v1)-intersection)


def _edges(truth, predictions, budget):
    by_image = defaultdict(list)
    for g in truth:
        by_image[g.image].append(g)
    n = sum(len(by_image.get(p.image, ())) for p in predictions)
    if n > budget:
        raise AuditInputError(f"pair budget {MAX_PAIRS} exceeded across runs")
    forward, reverse = {}, {}
    # Predictions arrive in descending score then ID order within each image.
    # For equal rounded IoU, retaining the first record therefore preserves
    # the old reverse sort order. Only the two miss-diagnosis winners are used.
    for p in predictions:
        pairs = []
        for g in by_image.get(p.image, ()):
            value=round(_overlap(g,p),IOU_DECIMALS)
            if value > 0:
                pairs.append((value,g))
                ranked = reverse.get(g.id)
                if ranked is None:
                    best = (value,p)
                    reverse[g.id] = [best, best if p.label == g.label else None]
                elif value > ranked[0][0]:
                    best = (value,p)
                    ranked[0] = best
                    if p.label == g.label:
                        ranked[1] = best
                elif (ranked[1] is None or value > ranked[1][0]) and p.label == g.label:
                    ranked[1] = (value,p)
        forward[p.id]=sorted(pairs,key=lambda t:(-t[0],t[1].id))
    return forward, reverse, n


def _calc(truth,preds,edges,reverse,threshold,mode,selection=None):
    gp, pg = {}, {}
    passes= (True,False) if mode=="class_first" else (None,)
    for same in passes:
        for p in preds:
            if p.id in pg:
                continue
            for iou,g in edges[p.id]:
                if iou < threshold:
                    break
                if g.id in gp or (same is not None and (p.label==g.label) != same):
                    continue
                gp[g.id]=(p,iou)
                pg[p.id]=(g,iou)
                break
    labels = sorted({x.label for x in truth} | {x.label for x in preds})
    per={l:Counter(tp=0,fp=0,fn=0) for l in labels}
    counts = Counter({k:0 for k in FP_KINDS})
    details={"matches":[],"false_positives":[],"misses":[]}
    omitted=dict.fromkeys(details,0)
    def add(group, row):
        if len(details[group]) < MAX_DETAIL:
            details[group].append(row)
        else:
            omitted[group]+=1
    correct_p={p.id for p in preds if p.id in pg and pg[p.id][0].label==p.label}
    correct_g={g.id for g in truth if g.id in gp and gp[g.id][0].label==g.label}
    if selection is not None and MAX_DETAIL > 0:
        run_name, targets, records = selection
        add_report_row = add

        def add(group, row):
            # Keep the capped report as-is and retain only requested evidence.
            add_report_row(group, row)
            if group == "misses":
                return
            frame = (row["image_id"], row["prediction_id"])
            if frame not in targets or (group == "matches" and not row["correct_class"]):
                return
            owner_id = None
            if row.get("kind") == "duplicates":
                # gp is the real final owner map from the full run, not the
                # truncated matches list or a rerun with isolated predictions.
                owner = gp.get(row["ground_truth_id"])
                if owner is not None and owner[0].id in correct_p:
                    owner_id = owner[0].id
            records[(run_name, *frame)] = (dict(row), owner_id)

    rounded=lambda v: round(v,12)
    for p in preds:
        linked=pg.get(p.id)
        if linked:
            g,iou=linked
            add("matches",dict(image_id=p.image,ground_truth_id=g.id,prediction_id=p.id,
                ground_truth_label=g.label,prediction_label=p.label,iou=rounded(iou),
                score=p.score,correct_class=p.id in correct_p))
        if p.id in correct_p:
            per[p.label]["tp"]+=1
            continue
        per[p.label]["fp"]+=1
        pairs=edges[p.id]
        same_eligible=[(v,g) for v,g in pairs if v>=threshold and g.label==p.label]
        closed=next(((v,g) for v,g in same_eligible if g.id in correct_g),None)
        wrong=next(((v,g) for v,g in pairs if v>=threshold and g.label!=p.label),None)
        if linked:
            kind,ref="wrong_class_matched",(linked[1],linked[0])
        elif closed:
            kind,ref="duplicates",closed
        elif same_eligible:
            kind,ref="assignment_conflict",same_eligible[0]
        elif wrong:
            kind,ref="wrong_class_overlap",wrong
        elif pairs:
            kind,ref="localization_error",pairs[0]
        else:
            kind,ref="background",None
        if kind!="wrong_class_matched":
            counts[kind]+=1
        add("false_positives",dict(image_id=p.image,prediction_id=p.id,prediction_label=p.label,
            score=p.score,kind=kind,ground_truth_id=ref[1].id if ref else None,
            iou=rounded(ref[0]) if ref else None))
    for g in truth:
        if g.id in correct_g:
            continue
        per[g.label]["fn"]+=1
        matched=gp.get(g.id)
        best,close=reverse.get(g.id,(None,None))
        if matched:
            kind,ref="wrong_class_matched",(matched[1],matched[0])
        elif close and close[0]>=threshold:
            kind,ref="assignment_conflict",close
        elif best and best[0]>=threshold:
            kind,ref="wrong_class_overlap",best
        elif best:
            kind,ref="localization_error",best
        else:
            kind,ref="no_overlap",None
        add("misses",dict(image_id=g.image,ground_truth_id=g.id,ground_truth_label=g.label,
            kind=kind,prediction_id=ref[1].id if ref else None,iou=rounded(ref[0]) if ref else None))
    tp=len(correct_p)
    fp=len(preds)-tp
    fn=len(truth)-tp
    def ratio(n,d):
        return rounded(n/d) if d else None
    return {
        "counts":dict(tp=tp,fp=fp,fn=fn,localization_matches=len(pg),wrong_class_matched=len(pg)-tp,**counts),
        "metrics":dict(precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn)),
        "per_class":[dict(label=l,**per[l]) for l in labels],
        "diagnostics":dict(**details,omitted=omitted)}


def audit(payload: dict) -> dict:
    """Compare 1-8 prediction sets against one GT on two fixed-threshold match rules."""
    return _audit(payload)


def audit_selected_predictions(payload, rule, frames):
    """Return the normal report plus at most 16 exact per-frame evidence rows."""
    return _selected_predictions(payload, rule, frames)


def _audit_explain_subset(payload, rule, frames):
    """Private Explain result with capture only in requested runs and rule."""
    return _selected_predictions(payload, rule, frames, subset=True)


def _audit_explain_cli(payload, rule, frames, *, subset):
    """Private CLI-only capture. Projected graphs never become public reports."""
    return _selected_predictions(payload, rule, frames, subset=subset, project_images=True)


def _selected_predictions(payload, rule, frames, *, subset=False, project_images=False):
    if rule not in ("class_first", "class_agnostic"):
        raise AuditInputError("unknown evidence match rule")
    if not isinstance(frames, (tuple, list)) or not 1 <= len(frames) <= MAX_EVIDENCE_SELECTIONS:
        raise AuditInputError(f"provide 1–{MAX_EVIDENCE_SELECTIONS} evidence frames")
    targets = defaultdict(set)
    for frame in frames:
        if not isinstance(frame, (tuple, list)) or len(frame) != 3:
            raise AuditInputError("evidence frame must contain run, image_id and prediction_id")
        run, image, prediction = (_str(value, "evidence frame") for value in frame)
        targets[run].add((image, prediction))
    records = {}
    return _audit(payload, (rule, targets, records),
                  subset=(rule, targets) if subset else None, project_images=project_images), records


def _audit_compare_subset(payload, rule, names):
    """Private comparison result; validate all runs, match only requested ones."""
    return _audit(payload, subset=(rule, frozenset(names)))


def _audit(payload, selection=None, *, subset=None, project_images=False):
    raw=_obj(payload,"payload")
    images={}
    for i,row in enumerate(_rows(raw.get("images"),"images",2000)):
        key=f"images[{i}]"
        r=_obj(row,key)
        imid=_str(r.get("id"),key+".id")
        if imid in images:
            raise AuditInputError(f"{key}.id: duplicate id {imid!r}")
        dims=tuple(r.get(n) for n in ("width","height"))
        if any(type(d) is not int or not 1 <= d <= 1000000 for d in dims):
            raise AuditInputError(f"{key}: width and height must be integers in [1,1000000]")
        images[imid]=dims
    if not images:
        raise AuditInputError("images: provide at least one image")
    iou=_prob(raw.get("iou_threshold",.5),"iou_threshold",positive=True)
    if iou < 10 ** -IOU_DECIMALS:
        raise AuditInputError("iou_threshold: minimum supported value is 1e-12")
    iou=round(iou, IOU_DECIMALS)
    conf=_prob(raw.get("confidence_threshold",0.),"confidence_threshold")
    gt_format=_format(raw.get("ground_truth_format"),"ground_truth_format")
    truth=_parse_boxes(_rows(raw.get("ground_truth"),"ground_truth",MAX_ROWS),gt_format,images,"ground_truth",False)
    truth.sort(key=lambda g:(g.image,g.id))
    runs=_rows(raw.get("runs"),"runs",8)
    if not runs:
        raise AuditInputError("runs: provide at least one prediction run")
    reports, names, remaining, total=[],set(),MAX_PAIRS,0
    truth_counts=None
    modes=(subset[0],) if subset is not None else ("class_first","class_agnostic")
    for i,row in enumerate(runs):
        key=f"runs[{i}]"
        r=_obj(row,key)
        name=_str(r.get("name"),key+".name")
        if name in names:
            raise AuditInputError(f"{key}.name: duplicate run name {name!r}")
        names.add(name)
        fmt=_format(r.get("format"),key+".format")
        items=_rows(r.get("predictions"),key+".predictions",MAX_ROWS)
        total+=len(items)
        if total>MAX_TOTAL_PREDICTIONS:
            raise AuditInputError(f"total prediction limit {MAX_TOTAL_PREDICTIONS} exceeded")
        preds=[p for p in _parse_boxes(items,fmt,images,key+".predictions",True) if p.score>=conf]
        if subset is not None and name not in subset[1]:
            # Same nominal work counted by _edges, after all rows have been
            # parsed and confidence filtered and before the next run's checks.
            if truth_counts is None:
                truth_counts=Counter(g.image for g in truth)
            n=sum(truth_counts.get(p.image,0) for p in preds)
            if n>remaining:
                raise AuditInputError(f"pair budget {MAX_PAIRS} exceeded across runs")
            remaining-=n
            continue
        if (project_images and len(truth)*len(preds)>=25_000
                and (requested_frames := selection[1].get(name))):
            wanted={frame[0] for frame in requested_frames}
            if not wanted.issuperset(images):
                if truth_counts is None:
                    truth_counts=Counter(g.image for g in truth)
                skipped=sum(truth_counts.get(p.image,0) for p in preds if p.image not in wanted)
                if skipped>=25_000:
                    chosen=[p for p in preds if p.image in wanted]
                    full=skipped+sum(truth_counts.get(p.image,0) for p in chosen)
                    if full>remaining:
                        raise AuditInputError(f"pair budget {MAX_PAIRS} exceeded across runs")
                    remaining-=full
                    chosen.sort(key=lambda p:(-p.score,p.image,p.id))
                    local_truth=[g for g in truth if g.image in wanted]
                    f,b,_=_edges(local_truth,chosen,full)
                    # All eligible competitors in these images still take part.
                    # Discard the local summary; only the capture is observable.
                    _calc(local_truth,chosen,f,b,iou,selection[0],(name,requested_frames,selection[2]))
                    continue
        preds.sort(key=lambda p:(-p.score,p.image,p.id))
        f,b,n=_edges(truth,preds,remaining)
        remaining-=n
        capture_rule, capture = None, None
        if selection is not None and (targets := selection[1].get(name)):
            capture_rule, capture = selection[0], (name, targets, selection[2])
        rules={mode:_calc(truth,preds,f,b,iou,mode,capture if mode==capture_rule else None)
               for mode in modes}
        if subset is not None:
            reports.append(dict(name=name,rules=rules))
            continue
        delta={k:rules["class_first"]["counts"][k]-rules["class_agnostic"]["counts"][k] for k in ("tp","fp","fn")}
        reports.append(dict(name=name,predictions_total=len(items),predictions_kept=len(preds),rules=rules,
                            class_first_minus_class_agnostic=delta))
    return dict(schema_version=SCHEMA_VERSION,iou_threshold=iou,confidence_threshold=conf,
                coordinate_system="xyxy_pixels",iou_decimals=IOU_DECIMALS,ground_truth_count=len(truth),runs=reports,
                methodology="fixed-threshold diagnostics; not official COCO AP/mAP")
