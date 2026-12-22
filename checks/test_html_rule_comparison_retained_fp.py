"""Retained wrong_class_matched records carry real comparison evidence."""
import unittest

from checks.test_html_rule_comparison_truncation import UNKNOWN, compare_html


def case(mode):
    images=[]
    truth,pred=[],[]
    def photo(id_):
        images.append(dict(id=id_,width=30,height=20))
    def add(image,id_,x,label,score=None):
        row=dict(id=id_,image_id=image,bbox=[x,0,10,10],label=label)
        if score is None:
            truth.append(row)
        else:
            pred.append(dict(row,score=score))

    # This leading frame contributes either 1/2 matches (class-first /
    # geometry-first) or the reverse, before the focus frame's records.
    photo("a00")
    add("a00","early-gA",0,"A")
    add("a00","early-gB",4,"B")
    add("a00","early-pB",1.5,"B",.95)
    if mode=="overlap":
        add("a00","early-pA",0,"A",.90)
    elif mode!="dual":
        add("a00","early-pB2",6,"B",.90)
    for i in range(119 if mode=="dual" else 118):
        image=f"stable-{i:03}"
        photo(image)
        add(image,f"stable-g{i:03}",0,"A")
        add(image,f"stable-p{i:03}",0,"A",.99)

    photo("z")
    if mode=="same":
        add("z","late-gA",0,"A")
        add("z","focus",0,"C",.85)
    elif mode=="overlap":
        add("z","late-gB",4,"B")
        add("z","focus",4,"C",.88)
        add("z","other-focus",4,"B",.85)
    else:
        add("z","late-gA",0,"A")
        add("z","late-gB",4,"B")
        if mode=="dual":
            add("z","prefix-focus",1.5,"B",.9)
            add("z","focus",2,"C",.85)
        else:
            add("z","focus",1.5,"B",.85)
    if mode=="fp-cap":
        photo("no-ground-truth")
        for i in range(120):
            add("no-ground-truth",f"background-{i:03}",0,"A",.89)
    return dict(images=images,ground_truth_format="coco_xywh",ground_truth=truth,
                runs=[dict(name="demo",format="coco_xywh",predictions=pred)])


def matching_rows(rows):
    return {r[1]:r[2:] for r in rows}


class TestRuleComparisonRetainedWrongClassPair(unittest.TestCase):
    def test_retained_exact_wrong_class_pair_recovers_equality_and_confirms_real_change(self):
        for mode in ("same","change"):
            with self.subTest(mode=mode):
                html,standalone,rules,rows=compare_html(case(mode))
                self.assertEqual(html,standalone)
                visible,clipped=(rules[key]["diagnostics"] for key in ("class_first","class_agnostic"))
                shown=next(r for r in visible["matches"] if r["prediction_id"]=="focus")
                self.assertEqual(shown["ground_truth_id"],"late-gA" if mode=="same" else "late-gB")
                self.assertGreater(clipped["omitted"]["matches"],0)
                self.assertNotIn("focus",{r["prediction_id"] for r in clipped["matches"]})
                exact=next(r for r in clipped["false_positives"] if r["prediction_id"]=="focus")
                self.assertEqual((exact["image_id"],exact["ground_truth_id"],exact["kind"]),
                                 ("z","late-gA","wrong_class_matched"))
                by_id=matching_rows(rows)
                if mode=="same":
                    self.assertNotIn("focus",by_id)
                else:
                    self.assertEqual(by_id["focus"],("late-gB · 正确","late-gA · 错类"))

    def test_two_retained_wrong_class_pairs_can_expose_a_change_missing_from_both_match_lists(self):
        html,standalone,rules,rows=compare_html(case("dual"))
        self.assertEqual(html,standalone)
        for mode,gt in (("class_first","late-gA"),("class_agnostic","late-gB")):
            detail=rules[mode]["diagnostics"]
            self.assertGreater(detail["omitted"]["matches"],0)
            self.assertNotIn("focus",{m["prediction_id"] for m in detail["matches"]})
            fp=next(r for r in detail["false_positives"] if r["prediction_id"]=="focus")
            self.assertEqual((fp["image_id"],fp["ground_truth_id"],fp["kind"]),
                             ("z",gt,"wrong_class_matched"))
        self.assertEqual(matching_rows(rows).get("focus"),("late-gA · 错类","late-gB · 错类"))

    def test_without_retained_actual_match_do_not_infer_a_pair(self):
        for mode in ("fp-cap","overlap"):
            with self.subTest(mode=mode):
                html,standalone,rules,rows=compare_html(case(mode))
                self.assertEqual(html,standalone)
                side="class_agnostic" if mode=="fp-cap" else "class_first"
                clipped=rules[side]["diagnostics"]
                self.assertGreater(clipped["omitted"]["matches"],0)
                self.assertNotIn("focus",{r["prediction_id"] for r in clipped["matches"]})
                if mode=="fp-cap":
                    self.assertGreater(clipped["omitted"]["false_positives"],0)
                    self.assertNotIn("focus",{r["prediction_id"] for r in clipped["false_positives"]})
                    expected=("late-gB · 正确",UNKNOWN)
                else:
                    fp=next(r for r in clipped["false_positives"] if r["prediction_id"]=="focus")
                    self.assertEqual((fp["kind"],fp["ground_truth_id"]),("wrong_class_overlap","late-gB"))
                    expected=(UNKNOWN,"late-gB · 错类")
                self.assertEqual(matching_rows(rows)["focus"],expected)
