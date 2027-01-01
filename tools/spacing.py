"""Space and kern letters by the white between them instead of by hand."""

import numpy as np

STEP = 10
LOW, HIGH = -340, 1240
ROWS = np.arange(LOW, HIGH, STEP)
FAR = 4000.0


def profiles(shape):
    """How far the ink starts from each side on every row."""
    left, right = np.full(len(ROWS), FAR), np.full(len(ROWS), -FAR)
    for polygon in getattr(shape, "geoms", [shape]):
        ring = np.array(polygon.exterior.coords)
        for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
            low, high = min(y0, y1), max(y0, y1)
            first, last = np.searchsorted(ROWS, low), np.searchsorted(ROWS, high, side="right")
            for k in range(first, last):
                x = x0 if y1 == y0 else x0 + (ROWS[k] - y0) * (x1 - x0) / (y1 - y0)
                left[k], right[k] = min(left[k], x), max(right[k], x)
    return left, right


class Spacer:
    def __init__(self, white, tight, deep, x_height, cap):
        self.white, self.tight, self.deep = white, tight, deep
        self.x_height, self.cap = x_height, cap

    def band(self, tall):
        return (ROWS >= 0) & (ROWS <= (self.cap if tall else self.x_height))

    def distance(self, right, left, tall):
        """The x at which the second letter starts, given the first one's right side and its left side."""
        band = self.band(tall)
        edge = right[right > -FAR].max()
        start = left[left < FAR].min()
        gaps_r = np.minimum(np.where(right > -FAR, edge - right, FAR), self.deep)
        gaps_l = np.minimum(np.where(left < FAR, left - start, FAR), self.deep)
        both = gaps_r + gaps_l
        low, high = -400.0, 400.0
        for _ in range(13):
            shift = (low + high) / 2
            gap = np.minimum(both[band] + shift, self.deep * 1.35)
            if gap.mean() < self.white:
                low = shift
            else:
                high = shift
        # Nothing may come closer than `tight`, whichever rows it meets on.
        reach = np.array([np.inf] * len(ROWS))
        inked_r, inked_l = np.where(right > -FAR, right - edge, -FAR), np.where(left < FAR, left - start, FAR)
        for spread in range(-4, 5):
            moved = np.roll(inked_r, spread)
            reach = np.minimum(reach, inked_l - moved - abs(spread) * 2)
        return max(low, self.tight - reach.min())
