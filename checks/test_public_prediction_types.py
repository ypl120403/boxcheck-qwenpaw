import json
import unittest

from public_bridge import pred_rows


class TestPublicPredictionTypes(unittest.TestCase):
    def test_categories_reject_booleans_and_strings_even_when_numeric(self):
        for label in (True, False, "1", "0"):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "category"):
                pred_rows("img", [(0, 0, 1, 1)], [.8], [label], {0: "square", 1: "circle"})

    def test_confidence_and_coordinates_reject_booleans_and_numeric_strings(self):
        names = {0: "circle"}
        for score in (True, False, "1", "0.8"):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "confidence"):
                pred_rows("img", [[0, 0, 1, 1]], [score], [0], names)
        for field in range(4):
            for invalid in (True, False, "2", "0.5"):
                with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, "coordinates"):
                    coords = [0, 0, 1, 1]
                    coords[field] = invalid
                    pred_rows("img", [coords], [.8], [0], names)

    def test_corners_reject_mappings_and_encoded_data_instead_of_iterating_them(self):
        for corners in ("0011", b"\x00\x00\x01\x01", bytearray([0, 0, 1, 1]),
                        {0: "irrelevant", 1: "irrelevant", 2: "irrelevant", 3: "irrelevant"}):
            with self.subTest(corners=corners), self.assertRaisesRegex(ValueError, "coordinates"):
                pred_rows("img", [corners], [.8], [0], {0: "circle"})

    def test_invalid_input_does_not_echo_original_content(self):
        sentinel = "SYNTHETIC_PRIVATE_MARKER"
        bad = [([[0, 0, 1, 1]], [.8], [sentinel], "category"),
               ([[0, 0, 1, 1]], [.8], [{"nested": sentinel}], "category"),
               ([[0, 0, 1, 1]], [sentinel], [0], "confidence"),
               ([[0, 0, 1, sentinel]], [.8], [0], "coordinates"),
               ([{"message": sentinel}], [.8], [0], "coordinates")]
        for corners, scores, tags, role in bad:
            with self.subTest(role=role):
                with self.assertRaisesRegex(ValueError, role) as caught:
                    pred_rows("img", corners, scores, tags, {0: "circle"})
                self.assertNotIn(sentinel, str(caught.exception))

    def test_native_int_and_float_rows_keep_existing_json_shape_and_values(self):
        rows = pred_rows("img", [[2, 3.5, 10., 11.25], (0., 0, 1, 2.)],
                         [1, 0.], [0, 1.0], {0: "circle", 1: "square"})
        self.assertEqual(json.dumps(rows, separators=(",", ":")),
                         '[{"id":"img:p001","image_id":"img","label":"circle","bbox":[2.0,3.5,8.0,7.75],"score":1.0},'
                         '{"id":"img:p002","image_id":"img","label":"square","bbox":[0.0,0.0,1.0,2.0],"score":0.0}]')
        self.assertEqual(pred_rows("img", [], [], [], {0: "circle"}), [])
