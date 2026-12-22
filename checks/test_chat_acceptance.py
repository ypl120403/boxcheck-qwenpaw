import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from boxcheck_card import prepare_case
from boxcheck_chat_check import assess, read_inputs, TraceError

ROOT=Path(__file__).resolve().parents[1]
CASE=prepare_case(json.loads((ROOT/"examples/preview/synthetic-case.json").read_text(encoding="utf-8")))


def fixture():
    path=ROOT/"examples/preview/synthetic-console.sse"
    raw=[json.loads(line[6:]) for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("data: {")]
    for row in (raw[0],raw[-1]):
        row["metadata"]["initial_user_message_id"]="synthetic-user"
    def meta(n):
        return {"after_user_message_id":"synthetic-user",
                "qwenpaw_transcript_position":{"turn_id":"synthetic-turn","ordinal":n}}
    messages=[{"type":"plugin_call","object":"message","status":"completed","role":"assistant","id":"synthetic-msg-call",
              "metadata":meta(1),"content":[{"type":"data","data":copy.deepcopy(raw[1]["data"])}]},
              {"type":"plugin_call_output","object":"message","status":"completed","role":"tool","id":"synthetic-msg-tool",
               "metadata":meta(2),"content":[{"type":"data","data":copy.deepcopy(raw[2]["data"])}]}]
    raw[-1]["output"]=copy.deepcopy(messages)+[{"type":"message","role":"assistant","status":"completed",
        "id":"synthetic-final","metadata":meta(3),"content":[{"type":"text","text":
        "Synthetic A：TP=2，FP=1，FN=0。\nSynthetic B：TP=1，FP=1，FN=1。"}]}]
    return raw[:-1]+messages+raw[-1:]



class ChatAcceptance(unittest.TestCase):
    def test_synthetic_never_passes_as_real_but_counts_and_binding_are_checked(self):
        r=assess(fixture(),case=CASE,elapsed=[0.0,1.0,2.0,2.1,2.2,3.0])
        self.assertEqual(r["source"],"synthetic_fixture")
        self.assertEqual(r["checks"]["tool_binding"],"pass")
        self.assertEqual(r["checks"]["final_counts"],"pass")
        self.assertEqual(r["checks"]["terminal_time"],"pass")
        self.assertFalse(r["ready_for_release"])

    def test_correct_final_numbers_without_a_tool_do_not_pass(self):
        f=fixture()
        r=assess([f[0],f[-1]],case=CASE,elapsed=[0.,3.])
        self.assertEqual(r["checks"]["final_counts"],"pass")
        self.assertEqual(r["checks"]["tool_binding"],"fail")
        self.assertFalse(r["machine_pass"])

    def test_swapped_counts_do_not_pass_even_with_valid_tool(self):
        f=fixture()
        f[-1]["output"][-1]["content"][0]["text"]="synthetic A: 1/1/1\nsynthetic B: 2/1/0"
        r=assess(f,case=CASE)
        self.assertEqual(r["checks"]["tool_binding"],"pass")
        self.assertEqual(r["checks"]["final_counts"],"fail")
        self.assertEqual(r["checks"]["terminal_time"],"not_measured")
        self.assertFalse(r["machine_pass"])

    def test_timeout_never_uses_fast_tool_time(self):
        r=assess(fixture(),case=CASE,elapsed=[0.,8.,9.,9.1,9.2,61.])
        self.assertEqual(r["checks"]["terminal_time"],"fail")
        self.assertEqual(r["timing_s"]["tool_result"],9.)
        self.assertEqual(r["timing_s"]["final"],61.)

    def test_invalid_pair_or_cross_session_is_rejected(self):
        for mutation in ("call_id","response_id"):
            with self.subTest(mutation=mutation):
                f=fixture()
                if mutation=="call_id": f[2]["data"]["call_id"]="wrong-call-id"
                else: f[-1]["id"]="next-response"
                r=assess(f,case=CASE)
                self.assertEqual(r["checks"]["tool_binding"],"fail")
                self.assertFalse(r["machine_pass"])

    def test_ground_truth_reason_is_not_verified_by_matching_words(self):
        f=fixture()
        f[-1]["output"][-1]["content"][0]["text"]+='\na-dup、b-low 都是完全正确的框。'
        r=assess(f,case=CASE,expected_frame_ids=("a-dup","b-low"))
        self.assertEqual(r["checks"]["frame_ids"],"pass")
        self.assertEqual(r["checks"]["reason_accuracy"],"needs_review")
        self.assertFalse(r["ready_for_release"])

    def test_glossary_routing_not_equal_to_correct_explanation(self):
        f=fixture()
        f[-1]["output"][-1]["content"][0]["text"]="FN是实际没有目标的样本数。"
        f[-1]["output"]=f[-1]["output"][-1:]
        r=assess([f[0],f[-1]],expect="no-tool")
        self.assertEqual(r["checks"]["routing"],"pass")
        self.assertEqual(r["checks"]["reason_accuracy"],"needs_review")
        self.assertFalse(r["ready_for_release"])

    def test_incomplete_terminal_with_good_tool_cannot_pass(self):
        r=assess(fixture()[:-1],case=CASE)
        self.assertEqual(r["checks"]["tool_binding"],"pass")
        self.assertEqual(r["checks"]["final_counts"],"fail")
        self.assertEqual(r["checks"]["completion"],"fail")
        self.assertFalse(r["machine_pass"])

    def test_measured_elapsed_must_correspond_to_same_events_and_be_monotonic(self):
        f=fixture()
        with TemporaryDirectory() as work:
            stream=Path(work)/"events.sse"; clock=Path(work)/"events.jsonl"
            lines=["data: "+json.dumps(e,ensure_ascii=False) for e in f]
            stream.write_text("\n\n".join(lines),encoding="utf-8")
            def put(selected,times):
                clock.write_text("\n".join(json.dumps({"line":line,"elapsed_s":t}) for line,t in zip(selected,times)),encoding="utf-8")
            valid=[0.,1.,2.,2.1,2.2,3.]
            put(lines,valid)
            self.assertEqual(read_inputs(stream,clock),(f,valid))
            put(lines,[0.,1.,0.5,2.1,2.2,3.])
            with self.assertRaisesRegex(TraceError,"monotonic"):
                read_inputs(stream,clock)
            dirty=copy.deepcopy(f); dirty[-1]["id"]="wrong-response"
            put(["data: "+json.dumps(e) for e in dirty],valid)
            with self.assertRaisesRegex(TraceError,"different events"):
                read_inputs(stream,clock)

    def test_cross_turn_or_cross_user_plugin_messages_fail_even_if_call_ids_match(self):
        for key,value in (("turn_id","new-turn"),("after_user_message_id","different-user")):
            with self.subTest(key=key):
                f=fixture()
                for row in (f[-2], f[-1]["output"][1]):
                    m=row["metadata"]
                    if key=="turn_id": m["qwenpaw_transcript_position"][key]=value
                    else: m[key]=value
                r=assess(f,case=CASE,elapsed=[0,1,2,2.1,2.2,3])
                self.assertEqual(r["checks"]["tool_binding"],"fail")
                self.assertFalse(r["machine_pass"])

    def test_terminal_snapshot_must_be_same_tool_message(self):
        f=fixture()
        f[-1]["output"][1]["id"]="not-the-stream-message"
        r=assess(f,case=CASE,elapsed=[0,1,2,2.1,2.2,3])
        self.assertEqual(r["checks"]["tool_binding"],"fail")
        self.assertFalse(r["machine_pass"])

    def test_packaged_example_has_matched_timing_and_is_marked_synthetic(self):
        home=ROOT/"examples"/"preview"
        ev,t=read_inputs(home/"synthetic-chat.sse",home/"synthetic-chat-timing.jsonl")
        r=assess(ev,case=CASE,elapsed=t)
        self.assertTrue(r["machine_pass"],r)
        self.assertEqual(r["source"],"synthetic_fixture")
        self.assertFalse(r["ready_for_release"])

    def test_frame_only_question_is_not_forced_to_give_unasked_counts(self):
        f=fixture()
        f[-1]["output"][-1]["content"][0]["text"]="a-dup 是重复框。b-low 与真值的重叠不足。"
        r=assess(f,case=CASE,elapsed=[0,1,2,2.1,2.2,3],expected_frame_ids=("a-dup","b-low"),answer="frames")
        self.assertEqual(r["checks"]["final_counts"],"not_requested")
        self.assertEqual(r["checks"]["frame_ids"],"pass")
        self.assertEqual(r["checks"]["reason_accuracy"],"needs_review")
        self.assertTrue(r["machine_pass"])
        self.assertFalse(r["ready_for_release"])

    def test_chinese_counts_right_next_to_route_names_are_not_misclassified(self):
        f=fixture()
        f[-1]["output"][-1]["content"][0]["text"]="Synthetic A的命中2个、误报1个、漏检0个。Synthetic B的正确命中1、误报1、漏检1。"
        r=assess(f,case=CASE,elapsed=[0,1,2,2.1,2.2,3])
        self.assertEqual(r["checks"]["final_counts"],"pass")
        self.assertTrue(r["machine_pass"])
