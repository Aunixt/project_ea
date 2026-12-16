import unittest

import numpy as np
from shapely.geometry import LineString, Point, box

from navlab.environment.swept_disc import SweptDisc
from navlab.environment.worlds import RADIUS


class SweptDiscTests(unittest.TestCase):
    def test_face_corner_boundary_and_stationary_contacts(self):
        clear = SweptDisc([[5., 5., 2., 2.]], 0.22).clear
        self.assertFalse(clear([2., 5.], [8., 5.]))        # Crosses the interior.
        self.assertFalse(clear([2., 3.58], [8., 3.58]))  # Tangent to a face.
        self.assertTrue(clear([2., 3.579], [8., 3.579]))
        self.assertFalse(clear([0.42, 1.], [2., 1.]))
        self.assertFalse(clear([5., 5.], [5., 5.]))
        self.assertTrue(clear([3.7, 3.7], [3.7, 3.7]))  # Outside the rounded corner.
        self.assertFalse(clear([3., 4.41], [4.41, 3.]))
        self.assertTrue(clear([3., 4.40], [4.40, 3.]))

    def test_continuous_clearance_matches_shapely_in_both_directions(self):
        rectangles = [[4., 5., 0.02, 6.], [11., 9., 3., 1.2], [15., 15., 4., 4.]]
        shapes = [box(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in rectangles]
        rng = np.random.default_rng(481)
        for margin in (0.04, 0.22, 0.30):
            clear = SweptDisc(rectangles, margin).clear
            for i, (a, b) in enumerate(rng.uniform(0., 20., (300, 2, 2))):
                if i % 5 == 0:
                    b = a
                elif i % 5 <= 2:
                    b[i % 5 - 1] = a[i % 5 - 1]
                geometry = Point(a) if i % 5 == 0 else LineString([a, b])
                boundary = min(*a, *b, *(20-a), *(20-b))
                closest = min(boundary, *(geometry.distance(shape) for shape in shapes))
                expected = closest > RADIUS + margin
                self.assertEqual(clear(a, b), expected)
                self.assertEqual(clear(b, a), expected)
