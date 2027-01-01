"""The marble and groove primitives every Moonful letter is drawn with."""

from math import atan2, cos, pi, radians, sin, tan

import numpy as np
from shapely.affinity import rotate, scale, translate
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

QUAD = 24


def merge(*shapes):
    return unary_union([shape for shape in shapes if shape is not None])


def soften(shape, convex=0, concave=0):
    """Round outward corners by `convex` and inward ones by `concave`."""
    if convex:
        shape = shape.buffer(-convex, quad_segs=QUAD).buffer(convex, quad_segs=QUAD)
    if concave:
        shape = shape.buffer(concave, quad_segs=QUAD).buffer(-concave, quad_segs=QUAD)
    return shape


def poly(points, corner=0):
    return soften(Polygon(points).buffer(0), corner)


def marble(x, y, radius):
    return Point(x, y).buffer(radius, quad_segs=QUAD * 2)


def oval(cx, cy, rx, ry, turn=0, square=2.0):
    """A superellipse: `square` 2 is an ellipse and more is boxier."""
    points = []
    for angle in np.linspace(0, 2 * pi, 180, endpoint=False):
        c, s = cos(angle), sin(angle)
        points.append((rx * np.sign(c) * abs(c) ** (2 / square), ry * np.sign(s) * abs(s) ** (2 / square)))
    return translate(rotate(Polygon(points), turn, origin=(0, 0)), cx, cy)


def _handles(p0, d0, p1, d1, fullness):
    """Bezier handles that leave along d0 and arrive along d1, meeting near where the two headings cross."""
    gap = p1 - p0
    cross = d0[0] * d1[1] - d0[1] * d1[0]
    if abs(cross) > 0.12:
        ahead = (gap[0] * d1[1] - gap[1] * d1[0]) / cross
        behind = (gap[0] * d0[1] - gap[1] * d0[0]) / -cross
        if ahead > 0 and behind < 0:
            pass
        elif ahead > 0 and behind > 0:
            return p0 + d0 * ahead * fullness, p1 - d1 * behind * fullness
    reach = np.hypot(*gap) * 0.38
    return p0 + d0 * reach, p1 - d1 * reach


def roll(*nodes, fullness=0.58, detail=22):
    """The track of a marble that grows and shrinks as it rolls.

    A node is (x, y, radius, heading) with the heading in degrees. Add a fifth value to hold a marble's size
    at that end of the stroke, so it reads as a marble and not a teardrop.
    """
    discs = []
    for start, stop in zip(nodes, nodes[1:]):
        p0, p1 = np.array(start[:2], float), np.array(stop[:2], float)
        d0, d1 = (np.array([cos(radians(n[3])), sin(radians(n[3]))]) for n in (start, stop))
        h0, h1 = _handles(p0, d0, p1, d1, fullness)
        for t in np.linspace(0, 1, detail):
            u = 1 - t
            x, y = u ** 3 * p0 + 3 * u * u * t * h0 + 3 * u * t * t * h1 + t ** 3 * p1
            if len(start) > 4:
                blend = 1 - u ** start[4]
            elif len(stop) > 4:
                blend = t ** stop[4]
            else:
                blend = t * t * (3 - 2 * t)
            discs.append(Point(x, y).buffer(max(start[2] + (stop[2] - start[2]) * blend, 2), quad_segs=14))
    return unary_union([MultiPoint([*a.exterior.coords, *b.exterior.coords]).convex_hull
                        for a, b in zip(discs, discs[1:])])


def flip(shape, cx, cy):
    return rotate(shape, 180, origin=(cx, cy))


__all__ = ["merge", "soften", "poly", "marble", "oval", "roll", "flip", "rotate", "scale",
           "translate", "tan", "radians", "atan2"]
