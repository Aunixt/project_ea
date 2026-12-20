"""Continuous collision tests for the circular robot on static rectangular maps."""
from .worlds import RADIUS


class SweptDisc:
    """Check the entire segment traced by a disc, including rounded corners."""

    def __init__(self, rectangles, margin):
        self.radius = RADIUS + margin + 1e-12  # Reject tangency despite roundoff.
        self.boxes = [(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in rectangles]

    def clear(self, a, b):
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        xmin, xmax = (ax, bx) if ax <= bx else (bx, ax)
        ymin, ymax = (ay, by) if ay <= by else (by, ay)
        r = self.radius
        if not (xmin > r and xmax < 20-r and ymin > r and ymax < 20-r):
            return False

        dx, dy = bx-ax, by-ay
        length_sq = dx*dx + dy*dy
        for left, bottom, right, top in self.boxes:
            if xmax+r < left or xmin-r > right or ymax+r < bottom or ymin-r > top:
                continue

            # For disjoint segments and boxes, a closest pair includes either
            # a segment endpoint or a box corner. This also handles a == b.
            for x, y in ((ax, ay), (bx, by)):
                ex = max(left-x, 0., x-right)
                ey = max(bottom-y, 0., y-top)
                if ex*ex + ey*ey <= r*r:
                    return False

            # Project corners onto the segment and its normal. If the x and y
            # projections overlap and the corners straddle the line, the
            # segment crosses the box itself (separating axis test).
            low, high = float("inf"), -float("inf")
            for x, y in ((left, bottom), (left, top), (right, bottom), (right, top)):
                cross = dx*(y-ay) - dy*(x-ax)
                low, high = min(low, cross), max(high, cross)
                along = dx*(x-ax) + dy*(y-ay)
                if 0 < along < length_sq and cross*cross <= r*r*length_sq:
                    return False
            if (xmin <= right and xmax >= left and ymin <= top and ymax >= bottom
                    and low <= 0 <= high):
                return False
        return True
