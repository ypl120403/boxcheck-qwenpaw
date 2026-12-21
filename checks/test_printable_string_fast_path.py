import sys
import unittest

from yolo_audit import AuditInputError, _str


class TestPrintableStringFastPath(unittest.TestCase):
    @unittest.skipUnless(sys.implementation.name == "cpython", "CPython native call trace")
    def test_exact_long_string_uses_one_native_printability_check(self):
        word = "汉😀e\u0301" * 30
        calls = []

        def profile(_frame, event, callback):
            if event == "c_call" and getattr(callback, "__name__", "") == "isprintable":
                calls.append(callback)

        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            actual = _str(word,"synthetic.label")
        finally:
            sys.setprofile(previous)
        self.assertIs(actual,word)
        self.assertEqual(len(calls),1)

    def test_exact_string_boundaries_and_error_text(self):
        for valid in ("A B", "汉😀e\u0301", "a"*120, "字"*120):
            self.assertIs(_str(valid,"label"),valid)
        for invalid in ("", " ", " x", "x ", "\u00a0x", "x\t" , "a\tb",
                        "a\x00b", "a\u200db", "a\u2028b", "a"*121, "字"*121, True, 1, []):
            with self.subTest(value=invalid), self.assertRaisesRegex(
                AuditInputError, r"^label: expected a nonempty printable string of up to 120 characters$"
            ):
                _str(invalid,"label")

    def test_subclass_keeps_per_character_validation_and_prior_check_order(self):
        calls=[]
        class Observe(str):
            def strip(self):
                calls.append("strip")
                return super().strip()

            def __iter__(self):
                calls.append("iterate")
                return iter(("x","\x00"))

            def isprintable(self):
                raise AssertionError("the subclass's whole-string method was not used before")

        with self.assertRaises(AuditInputError):
            _str(Observe("actually printable"),"label")
        self.assertEqual(calls,["strip","iterate"])
        calls.clear()
        with self.assertRaises(AuditInputError):
            _str(Observe(" trailing"),"label")
        self.assertEqual(calls,["strip"])

        class ExceptionFromIterator(str):
            def __iter__(self):
                raise RuntimeError("preserve iterator exception")

        with self.assertRaisesRegex(RuntimeError,"preserve iterator exception"):
            _str(ExceptionFromIterator("x"),"label")
