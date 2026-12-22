from itertools import product
import random
import unittest

from yolo_audit import Box, _overlap


def overlap_reference(a, b):
    x1, y1, x2, y2 = a.xyxy
    u1, v1, u2, v2 = b.xyxy
    intersection_x = min(x2, u2) - max(x1, u1)
    intersection_y = min(y2, v2) - max(y1, v1)
    if intersection_x <= 0 or intersection_y <= 0:
        return 0.0
    intersection = intersection_x * intersection_y
    if intersection <= 0:
        return 0.0
    return intersection / ((x2-x1)*(y2-y1) + (u2-u1)*(v2-v1) - intersection)


def box(x0, y0, x1, y1):
    return Box("b", "synth", "square", (x0, y0, x1, y1))


class TestOverlapEarlySeparation(unittest.TestCase):
    def test_axis_touch_and_partial_overlap_from_both_sides(self):
        center = box(2, 2, 6, 6)
        for other, want in [(box(0, 2, 2, 6), 0.0), (box(6, 2, 8, 6), 0.0),
                            (box(2, 0, 6, 2), 0.0), (box(2, 6, 6, 8), 0.0),
                            (box(0, 0, 2, 2), 0.0), (box(10, 10, 11, 11), 0.0),
                            (box(1, 2, 4, 6), .4), (box(4, 2, 7, 6), .4),
                            (box(2, 1, 6, 4), .4), (box(2, 4, 6, 7), .4),
                            (box(2, 2, 6, 6), 1.0), (box(3, 3, 5, 5), .25)]:
            with self.subTest(other=other):
                self.assertEqual(_overlap(center, other).hex(), want.hex())
                self.assertEqual(_overlap(other, center).hex(), want.hex())

    def test_finite_box_iou_keeps_legacy_float_bits(self):
        rng = random.Random(160)
        normal = [box(x, y, x+w, y+h) for x, y, w, h in
                  ((rng.random()*10, rng.random()*10, rng.random()*5+.1, rng.random()*5+.1)
                   for _ in range(53))]
        extreme = [box(0., 0., w, h) for w, h in product((1e-163, 5e-162, .25, 100.),
                                                       (1e-163, 5e-162, .5, 50.))]
        items = normal + extreme
        for a, b in product(items, repeat=2):
            self.assertEqual(_overlap(a,b).hex(), overlap_reference(a,b).hex())
