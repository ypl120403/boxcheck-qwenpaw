"""Offline acceptance check for an explicitly captured, single Console turn."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

from boxcheck_card import CASE_LIMIT, TOOL, ReceiptFeed, expected_counts, prepare_case, write_atomic

MAX_TRACE_BYTES=12*1024*1024
MAX_LINE_BYTES=524288
TP_KEYS=("TP","FP","FN")
LABEL_ALIASES={"TP":r"(?:TP|正确命中|正确检出|(?<!未)命中)",
               "FP":r"(?:FP|误报)","FN":r"(?:FN|漏检)"}


class TraceError(ValueError):
    pass


def _lines(path):
    size=0
    with path.open("rb") as f:
        while raw:=f.readline(MAX_LINE_BYTES+1):
            size+=len(raw)
            if size>MAX_TRACE_BYTES or len(raw)>MAX_LINE_BYTES:
                raise TraceError("trace exceeds the offline verifier's input limit")
            yield raw.decode("utf-8")


def _event(line):
    if line.startswith("data: {"):
        item=json.loads(line[6:])
        if not isinstance(item,dict):
            raise TraceError("each Console event must be an object")
        return item
    return None


def read_inputs(sse,timing=None):
    events=[e for line in _lines(sse) if (e:=_event(line)) is not None]
    if not events:
        raise TraceError("no supported Console SSE events found")
    if timing is None:
        return events,None
    timed=[]
    elapsed=[]
    for line in _lines(timing):
        if not line.strip():
            continue
        row=json.loads(line)
        if not isinstance(row,dict) or not isinstance(row.get("line"),str):
            raise TraceError("invalid timing record")
        ev=_event(row["line"])
        if ev is None:
            continue
        timed.append(ev)
        elapsed.append(row.get("elapsed_s"))
    if timed!=events:
        raise TraceError("timing file contains different events from the provided SSE")
    check_times(events,elapsed)
    return events,elapsed


def check_times(events,times):
    if len(times)!=len(events) or any(
        type(t) not in (int,float) or not math.isfinite(t) or t<0 for t in times
    ):
        raise TraceError("timing values must be finite, non-negative, and present for every event")
    if any(a>b for a,b in zip(times,times[1:])):
        raise TraceError("timing values must be monotonic")


def _terminal(events):
    roots=[(i,e) for i,e in enumerate(events) if e.get("object")=="response"]
    born=[(i,e) for i,e in roots if e.get("status")=="created"]
    if len(born)!=1:
        return None,False,False
    start,first=born[0]
    meta=first.get("metadata")
    synthetic=isinstance(meta,dict) and meta.get("fixture")=="synthetic-not-real-console"
    r=first.get("id")
    s=first.get("session_id")
    if not isinstance(r,str) or not r or not isinstance(s,str) or not s:
        return None,False,synthetic
    turn=(meta or {}).get("turn_id") if isinstance(meta,dict) else None
    user=(meta or {}).get("initial_user_message_id") if isinstance(meta,dict) else None
    if not isinstance(turn,str) or not turn or not isinstance(user,str) or not user:
        return None,False,synthetic
    for i,e in roots:
        nested=e.get("metadata")
        t=nested.get("turn_id") if isinstance(nested,dict) else None
        u=nested.get("initial_user_message_id") if isinstance(nested,dict) else None
        if (i<start or e.get("id")!=r or (e.get("session_id") and e["session_id"]!=s)
                or (t and turn!=t) or (u and user!=u)):
            return None,False,synthetic
    stop=[(i,e) for i,e in roots if e.get("status") in {"completed","failed","incomplete","cancelled"}]
    if len(stop)!=1 or stop[0][1].get("status")!="completed":
        return None,True,synthetic
    return stop[0],True,synthetic


def _text(event):
    content=[]
    for message in event.get("output",[]):
        if isinstance(message,dict) and message.get("role")=="assistant" and message.get("type")=="message":
            fragment="".join(b.get("text","") for b in message.get("content",[]) if isinstance(b,dict)
                             and b.get("type")=="text" and isinstance(b.get("text"),str))
            if fragment.strip():
                content.append(fragment)
    return content[-1] if content else ""


def _aliases(run):
    official={
        "one-to-one / NMS-free":("O2O","one-to-one / NMS-free"),
        "one-to-many / NMS":("O2M","one-to-many / NMS"),
    }
    return official.get(run,(run,))


def _counts_by_run(text,wanted):
    anchors=[]
    for run in wanted:
        aliases="|".join(re.escape(a) for a in sorted(_aliases(run),key=len,reverse=True))
        for m in re.finditer(r"(?<![A-Za-z0-9_-])(?:"+aliases+r")(?![A-Za-z0-9_-])",text,flags=re.IGNORECASE):
            anchors.append((m.start(),m.end(),run))
    anchors.sort()
    reads={k:set() for k in wanted}
    for i,(_,end,run) in enumerate(anchors):
        body=text[end:(anchors[i+1][0] if i+1<len(anchors) else len(text))]
        values=[]
        for label in TP_KEYS:
            got=set(re.findall(r"(?<![A-Za-z0-9_])"+LABEL_ALIASES[label]+r"\s*(?:[=:：]\s*)?([0-9]+)(?![\d.])",
                               body,flags=re.IGNORECASE))
            if len(got)!=1:
                values=[]
                break
            values.append(int(got.pop()))
        if not values and not re.search(r"\b(?:TP|FP|FN)\s*[=:：]",body,flags=re.IGNORECASE):
            triplets=re.findall(r"(?<![\d.])([0-9]+)\s*[/／]\s*([0-9]+)\s*[/／]\s*([0-9]+)(?![\d.])",body)
            if len(triplets)==1:
                values=list(map(int,triplets[0]))
        if values:
            reads[run].add(tuple(values))
    observed={run:dict(zip(TP_KEYS,next(iter(vals)))) for run,vals in reads.items() if len(vals)==1}
    if len(observed)!=len(wanted):
        return observed,"needs_review"
    return observed,"pass" if observed==wanted else "fail"


def _event_data(ev):
    d=ev.get("data")
    return d if isinstance(d,dict) else {}


def _scope(events):
    for e in events:
        if e.get("object")=="response" and e.get("status")=="created":
            m=e.get("metadata")
            if isinstance(m,dict):
                return m.get("turn_id"),m.get("initial_user_message_id")
    return None,None


def _position(msg,scope):
    m=msg.get("metadata")
    if not isinstance(m,dict):
        return None
    p=m.get("qwenpaw_transcript_position")
    if not isinstance(p,dict) or not all(scope) or (p.get("turn_id"),m.get("after_user_message_id"))!=scope:
        return None
    n=p.get("ordinal")
    return n if type(n) is int and n>0 else None


def _transcript_pair(msgs,scope,call_id):
    records=[]
    for m in msgs:
        if not isinstance(m,dict) or m.get("type") not in {"plugin_call","plugin_call_output"}:
            continue
        for block in m.get("content",[]):
            d=_event_data(block) if isinstance(block,dict) else {}
            if d.get("name")!=TOOL:
                continue
            field="arguments" if m["type"]=="plugin_call" else "output"
            order=_position(m,scope)
            if (not order or m.get("status")!="completed" or not isinstance(m.get("id"),str) or not m["id"]
                    or m.get("role")!=("assistant" if field=="arguments" else "tool")
                    or not call_id or d.get("call_id")!=call_id):
                return None
            try:
                val=json.loads(d[field])
            except (ValueError,KeyError,TypeError,RecursionError):
                return None
            records.append((field,m["id"],order,val))
    if (len(records)!=2 or records[0][0]!="arguments" or records[1][0]!="output" or
            records[0][1]==records[1][1] or records[0][2]>=records[1][2]):
        return None
    return records


def _valid_transcript(events,final,call_id,result_idx):
    if result_idx is None or call_id is None:
        return False
    scope=_scope(events)
    streams=[x for x in events[:final[0] if final else len(events)]
             if x.get("object")=="message" and x.get("status")=="completed"]
    stream=_transcript_pair(streams,scope,call_id)
    if stream is None or stream[0][-1]!={"case_id":"selected"}:
        return False
    try:
        if json.loads(_event_data(events[result_idx])["output"])!=stream[1][-1]:
            return False
    except (ValueError,KeyError,TypeError,RecursionError):
        return False
    if final and _transcript_pair(final[1].get("output",[]),scope,call_id)!=stream:
        return False
    return True


def assess(events,*,case=None,elapsed=None,budget=60.0,expect="audit",expected_frame_ids=(),answer="counts"):
    if not math.isfinite(budget) or budget<=0:
        raise TraceError("time budget must be positive and finite")
    if expect not in {"audit","no-tool"}:
        raise TraceError("invalid expected route")
    if expect=="audit" and case is None:
        raise TraceError("audit check requires the exact frozen case")
    if answer not in {"counts","frames","both"} or (expect=="no-tool" and (answer!="counts" or expected_frame_ids)):
        raise TraceError("invalid answer profile for this route")
    if answer in {"frames","both"} and not expected_frame_ids:
        raise TraceError("frame and mixed profiles require at least one --expect-frame")
    if elapsed is not None:
        check_times(events,elapsed)
    final,scope_ok,synthetic=_terminal(events)
    contents=_text(final[1]) if final else ""
    if final:
        scope=_scope(events)
        leaves=[m for m in final[1].get("output",[]) if isinstance(m,dict)
                and m.get("type")=="message" and m.get("role")=="assistant"]
        meta=final[1].get("metadata") or {}
        completion=meta.get("qwenpaw_model_completion") or {}
        if not leaves or not _position(leaves[-1],scope) or completion.get("truncated") is True:
            contents=""
    found_calls=set()
    feed=ReceiptFeed(case) if case is not None else None
    first_call=first_result=None
    for i,e in enumerate(events):
        d=_event_data(e)
        if e.get("object")=="content" and isinstance(d.get("name"),str) and d["name"].startswith("boxcheck_audit") and "arguments" in d:
            found_calls.add((d["name"],d.get("call_id") or "(no id)"))
            if e.get("status")=="completed" and first_call is None:
                first_call=i
        if feed is not None:
            feed.accept(e)
            if feed.accepted and first_result is None:
                first_result=i
    end_time=elapsed[final[0]] if final and elapsed is not None else None
    timing_status=("fail" if not final else "not_measured" if end_time is None
                   else "pass" if end_time<=budget else "fail")
    checks={"completion":"pass" if final and scope_ok and contents else "fail",
            "terminal_time":timing_status,"reason_accuracy":"needs_review"}
    result={"source":"synthetic_fixture" if synthetic else "operator_provided_console_trace",
            "expect":expect,"answer_profile":answer if expect=="audit" else "concept","checks":checks,"timing_s":{
                "call":elapsed[first_call] if elapsed is not None and first_call is not None else None,
                "tool_result":elapsed[first_result] if elapsed is not None and first_result is not None else None,
                "final":end_time,"budget":budget},
            "boxcheck_call_count":len(found_calls),
            "ready_for_release":False}
    if expect=="audit":
        checks["tool_binding"]="pass" if (scope_ok and feed.accepted and not feed.issues
             and _valid_transcript(events,final,feed.accepted,first_result)
             and found_calls=={(TOOL,feed.accepted)} and
             (not final or first_result is not None and first_result<final[0])) else "fail"
        want=expected_counts(case)
        got,status=_counts_by_run(contents,want)
        checks["final_counts"]=("not_requested" if answer=="frames" else
                                status if final and contents else "fail")
        result["expected_counts"]=want
        result["observed_counts"]=got
        result["tool_issues"]=feed.issues
        mandatory=("completion","terminal_time","tool_binding")
        if answer!="frames":
            mandatory+=("final_counts",)
    else:
        checks["routing"]="pass" if scope_ok and not found_calls else "fail"
        # Numeric audit-like answers can be distinguished from free-text definitions.
        checks["no_case_statistics"]="fail" if re.search(r"\b(?:TP|FP|FN)\s*[=:：]\s*[0-9]+",contents,
                                                         flags=re.IGNORECASE) else "pass"
        mandatory=("completion","terminal_time","routing","no_case_statistics")
    if expected_frame_ids:
        present=[s for s in expected_frame_ids if s and re.search(r"(?<![A-Za-z0-9:_-])"+re.escape(s)+
                                                                r"(?![A-Za-z0-9:_-])",contents)]
        checks["frame_ids"]="pass" if len(present)==len(expected_frame_ids) else "fail"
        result["present_frame_ids"]=present
        mandatory+=("frame_ids",)
    result["machine_pass"]=all(checks[key]=="pass" for key in mandatory)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",type=Path)
    p.add_argument("--sse",type=Path,required=True)
    p.add_argument("--timing",type=Path,help="monotonic elapsed captures for the exact same SSE")
    p.add_argument("--expect",choices=("audit","no-tool"),default="audit")
    p.add_argument("--budget",type=float,default=60)
    p.add_argument("--answer",choices=("counts","frames","both"),default="counts",
                   help="match the original question; frames checks only listed frame IDs")
    p.add_argument("--expect-frame",action="append",default=[],help="check frame ID presence; not semantic accuracy")
    p.add_argument("--out",type=Path,help="optional local JSON; original input files are never edited")
    a=p.parse_args()
    inputs={p.resolve() for p in (a.case,a.sse,a.timing) if p is not None}
    if a.out is not None and a.out.resolve() in inputs:
        p.error("output must not overwrite an input")
    try:
        case=None
        if a.case is not None:
            with a.case.open("rb") as f:
                b=f.read(CASE_LIMIT+1)
            if len(b)>CASE_LIMIT:
                raise TraceError("case exceeds the byte limit")
            case=prepare_case(json.loads(b.decode("utf-8-sig")))
        events,times=read_inputs(a.sse,a.timing)
        status=assess(events,case=case,elapsed=times,budget=a.budget,expect=a.expect,
                      expected_frame_ids=tuple(a.expect_frame),answer=a.answer)
        payload=json.dumps(status,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
        if a.out:
            a.out.parent.mkdir(parents=True,exist_ok=True)
            write_atomic(a.out,payload)
        else:
            print(payload,end="")
    except (ValueError,OSError,TypeError,KeyError,RecursionError) as e:
        print(f"INVALID_EVIDENCE: {e}",file=sys.stderr)
        return 2
    return 0 if status["machine_pass"] else 2


if __name__=="__main__":
    raise SystemExit(main())
