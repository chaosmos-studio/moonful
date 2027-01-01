"""Every Moonful letter, drawn once and shared by the three cuts.

Two rules hold the family together. Every curve is a crescent moon: a round shape with its round shadow slid to
one side, so it is heavy on one side and thins to a horn. Every stem stands still: straight, upright and level.
"""

from dataclasses import dataclass
from math import cos, pi, sin
from types import SimpleNamespace

import numpy as np
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import transform, unary_union

from shapes import flip, marble, merge, roll, soften


@dataclass(frozen=True)
class Cut:
    w: float         # width of an upright
    t: float         # the thin side of a moon
    b: float         # thickness of a flat bar
    tip: float       # radius of a horn's end
    cw: float        # width of the white inside n
    dot: float       # radius of a full stop
    fat: bool
    x: float
    cap: float = 710
    asc: float = 770
    desc: float = -205
    r: float = 5
    over: float = 11
    bar: float = 0   # read by the build for the underline


DISPLAY = Cut(w=172, t=64, b=104, tip=17, cw=250, dot=93, fat=True, x=530, bar=104)
TEXT = Cut(w=132, t=88, b=94, tip=30, cw=282, dot=74, fat=False, x=544, bar=94)
# Only for words built from marbles, where a thin curve would be narrower than one marble.
MARBLE = Cut(w=172, t=104, b=112, tip=38, cw=250, dot=93, fat=True, x=530, bar=112)


OVER = 11


def oval(cx, cy, rx, ry):
    a = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    return Polygon(np.c_[cx + rx * np.cos(a), cy + ry * np.sin(a)])


def poly(*points):
    return Polygon(points).buffer(0)


def join(*shapes):
    return unary_union(shapes)


def blunt(shape, r):
    """Round the outward corners only, so a horn ends softly and a crotch stays sharp."""
    return shape.buffer(-r, quad_segs=12).buffer(r, quad_segs=12)


def brush(nodes):
    """A stroke through (x, y, radius) nodes, smooth in both its path and its width."""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    n = np.array(nodes, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(n[:, :2], axis=0).T) ** 0.5)]
    s = np.linspace(0, d[-1], 130)
    xy = CubicSpline(d, n[:, :2])(s)
    rad = PchipInterpolator(d, n[:, 2])(s)
    discs = [Point(*p).buffer(r, quad_segs=16) for p, r in zip(xy, rad)]
    return unary_union([MultiPoint([*a.exterior.coords, *b.exterior.coords]).convex_hull for a, b in zip(discs, discs[1:])])


def signs(c, g, kit):
    """Punctuation, money, maths, accents and the letters built from other letters."""
    moon_ring = kit.ring
    S, H, X, CAP, ASC, O, D = c.w, c.w / 2, c.x, c.cap, c.asc, OVER, c.desc
    fat, T, B, R = c.fat, c.t / 2, c.tip * 1.15, c.r
    hair, HOLD, light = T * 1.05, 1.6, c.b * 0.9
    lh = rh = S * 0.5
    th = bh = T * 1.25
    C = S * 1.05
    wide = lambda k: g[k].bounds[2] - g[k].bounds[0]
    W, OW, N, CW, AW, PW, YW, NW, HW, TW, DW, BW, EW, UW = (wide(k) for k in "oOnCAPYNHTDBEU")
    bw, aw = wide("d"), wide("a")
    tx = -g["t"].bounds[0]

    def upright(x0, y0, y1, w=S, swell=1, cut=False, corner=R):
        return box(x0, y0, x0 + w, y1) if corner == 0 else blunt(box(x0, y0, x0 + w, y1), min(corner, R))

    def board(x0, x1, y, thick=c.b, corner=None, flat=False, tilt=0):
        return box(x0, y, x1, y + thick) if corner == 0 else blunt(box(x0, y, x1, y + thick), R)

    def poly(points, corner=0):
        return blunt(Polygon(points).buffer(0), min(R, corner) if corner else 0)

    def join(*shapes, concave=0, grooves=()):
        return merge(*shapes)

    def diag(x0, y0, x1, y1, w0, w1, corner=R):
        return blunt(Polygon([(x0 - w0 / 2, y0), (x0 + w0 / 2, y0), (x1 + w1 / 2, y1), (x1 - w1 / 2, y1)]), min(R, corner))

    def solid(*sharp, corner=R):
        return blunt(merge(*sharp), R)

    # Signs
    dot, bar = c.dot, c.b * .92
    MID = CAP * .44
    g["."] = marble(dot, dot - 4, dot)
    g["·"] = marble(dot, MID, dot)
    g["•"] = marble(dot * 1.5, MID, dot * 1.5)
    g[":"] = merge(g["."], marble(dot + S * .06, X - dot + 4, dot))
    comma = roll((dot, dot - 4, dot, -70, 2), (dot * .55, -dot * 1.25, T * .62, -125))
    g[","] = comma
    g[";"] = merge(comma, marble(dot + S * .06, X - dot + 4, dot))
    g["…"] = merge(*[translate(g["."], k * dot * 2.65) for k in range(3)])
    g["!"] = merge(marble(S * .56, dot - 4, dot), roll((S * .56, dot * 2 + S * .30 + 24, S * .28, 90), (S * .62, CAP - S * .58, S * .60, 86)))
    qb = B * (.94 if fat else 1.0)
    qx = W * .44
    g["?"] = merge(roll((qb * 1.04, CAP * .735, qb, 90, HOLD), (W * .42, CAP + O - hair, hair, 0), (W * .84 - rh, CAP * .735, rh * .96, -90), (qx, CAP * .36, rh * .52, -90)),
                   marble(qx, dot - 4, dot))
    g["¡"] = translate(flip(g["!"], 0, CAP / 2), 0, X - CAP)
    g["¿"] = translate(flip(g["?"], 0, CAP / 2), 0, X - CAP)
    q = dot * .84
    nine = translate(roll((q, 0, q, -70, 2), (q * .5, -q * 1.45, T * .6, -125)), 0, CAP - q + 10)
    six = flip(nine, q, CAP - q * 1.3)
    tick = roll((q * .8, CAP - q * .8 + 8, q * .84, -92), (q * .72, CAP - q * 2.7, q * .44, -92))
    pair = q * 2.25
    g["'"], g['"'] = tick, merge(tick, translate(tick, pair * .92))
    g["’"], g["”"] = nine, merge(nine, translate(nine, pair))
    g["‘"], g["“"] = six, merge(six, translate(six, pair))
    low = translate(nine, 0, q - 4 - (CAP - q + 10))
    g["‚"], g["„"] = low, merge(low, translate(low, pair))
    for char, width in (("-", .52), ("–", .92), ("—", 1.5)):
        g[char] = board(0, W * width, MID - bar / 2 - 24, bar, tilt=.5 if char == "—" else .8)
    g["_"] = board(0, W * .9, -c.b * 1.3, c.b * .8, tilt=0)
    g["¯"] = board(0, W * .6, CAP, c.b * .7, tilt=0)
    pr, ph = T * 1.0, CAP * .5 - 55
    curve = roll((S * 1.15, CAP + 40, pr, -145), (S * .46, ph, S * .44, -90), (S * 1.15, 2 * ph - CAP - 40, pr, -35))
    g["("], g[")"] = curve, flip(curve, S, ph)
    bt, bo = CAP + 50, -130
    side = merge(box(0, bo, S * .78, bt), box(0, bt - bar * .8, S * 1.45, bt), box(0, bo, S * 1.45, bo + bar * .8))
    g["["] = soften(side, min(R, bar * .38), R * .3)
    g["]"] = flip(g["["], S, (bt + bo) / 2)
    bm = (bt + bo) / 2
    half = roll((S * 1.55, bt - pr, pr, 180), (S * .85, bt - 190, S * .34, -90), (T * .9, bm, T * .8, 180))
    brace = merge(half, roll((S * 1.55, bo + pr, pr, 180), (S * .85, bo + 190, S * .34, 90), (T * .9, bm, T * .8, 180)))
    g["{"], g["}"] = brace, flip(brace, S, bm)
    sl = light * 1.05
    g["/"] = diag(sl / 2, -90, W * .66, CAP + 50, sl, sl, min(R, sl * .4))
    g["\\"] = diag(W * .66, -90, sl / 2, CAP + 50, sl, sl, min(R, sl * .4))
    g["|"] = upright(0, -160, CAP + 80, light * .9, swell=1.0, cut=False, corner=min(R, light * .38))
    mw = W * .88
    flatbar = board(0, mw, MID - bar / 2, bar, tilt=.5)
    post = poly([(mw / 2 - bar / 2, MID - mw / 2), (mw / 2 + bar / 2, MID - mw / 2), (mw / 2 + bar / 2, MID + mw / 2), (mw / 2 - bar / 2, MID + mw / 2)], bar * .42)
    g["−"] = flatbar
    g["+"] = join(flatbar, post)
    g["±"] = merge(translate(g["+"], 0, 60), board(0, mw, MID - mw / 2 - bar * .9, bar * .85, tilt=0))
    g["×"] = join(rotate(merge(board(0, mw, MID - bar / 2, bar, tilt=0), post), 45, origin=(mw / 2, MID)))
    apart = bar * .86
    g["="] = merge(translate(flatbar, 0, apart), translate(flatbar, 0, -apart))
    g["÷"] = merge(flatbar, marble(mw / 2 + 8, MID + bar * .5 + dot * .84 + 34, dot * .84), marble(mw / 2 - 8, MID - bar * .5 - dot * .84 - 34, dot * .84))
    chev = solid(Polygon([(0, MID + bar * .42), (mw * .9, MID + mw * .46), (mw * .9, MID + mw * .46 - bar * 1.15), (bar * 1.2, MID), (mw * .9, MID - mw * .46 + bar * 1.15), (mw * .9, MID - mw * .46), (0, MID - bar * .42)]), corner=bar * .34)
    g["<"], g[">"] = chev, flip(chev, mw * .45, MID)
    gh, gt = X * .40, bar * .82
    arrow = solid(Polygon([(0, X * .48), (gh * .78, X * .48 + gh), (gh * .78 + gt * 1.25, X * .48 + gh), (gt * 1.25, X * .48), (gh * .78 + gt * 1.25, X * .48 - gh), (gh * .78, X * .48 - gh)]), corner=gt * .36)
    wing = arrow.bounds[2]
    g["‹"], g["«"] = arrow, merge(arrow, translate(arrow, wing * .86 + 30))
    g["›"], g["»"] = flip(arrow, wing / 2, X * .48), flip(g["«"], wing, X * .48)
    g["^"] = solid(Polygon([(0, CAP * .58), (W * .27, CAP), (W * .27 + bar, CAP), (W * .54 + bar, CAP * .58), (W * .54 - bar * .2, CAP * .58), (W * .27 + bar / 2, CAP * .58 + W * .27), (bar * 1.2, CAP * .58)]), corner=bar * .36)
    tb = bar * .46
    g["~"] = roll((tb, MID - 34, tb, 70), (W * .27, MID + 44, tb, 0), (W * .62, MID - 44, tb, 0), (W * .89 - tb, MID + 34, tb, 70))
    g["¬"] = soften(merge(board(0, mw, MID, bar, 0, tilt=0), box(mw - bar, MID - 150, mw, MID + bar)), bar * .4, 8)
    arms = [roll((0, 0, T * .7, 90 + 72 * k), (cos(pi / 2 + k * 2 * pi / 5) * S * .88, sin(pi / 2 + k * 2 * pi / 5) * S * .88, dot * .50, 90 + 72 * k)) for k in range(5)]
    g["*"] = translate(join(*arms, concave=6), S, CAP - S * .95)
    ring_w = S * (1.9 if fat else 2.4)
    g["°"] = moon_ring(0, CAP - ring_w + 20, ring_w, CAP + 20, ring_w * .30, ring_w * .22, ring_w * .22)

    def shrink(shape, factor, top, fatten=0):
        small = scale(shape, factor, factor, origin=(0, 0)).buffer(fatten)
        return translate(small, 0, top - small.bounds[3])

    sup = -4 if fat else 9
    for char, base in (("¹", "1"), ("²", "2"), ("³", "3"), ("ª", "a"), ("º", "o")):
        g[char] = shrink(g[base], .56, CAP + 6, sup)
    pz = shrink(g["0"], .56, CAP + 6, sup)
    pw = pz.bounds[2] - pz.bounds[0]
    g["%"] = merge(pz, diag(pw * .80, -10, pw * 1.42, CAP + 10, light * .72, light * .72, light * .3), translate(pz, pw * 1.22, -CAP - 6 + pz.bounds[3] - pz.bounds[1] - O))
    hw = W * 1.06
    hb = bar * .74
    g["#"] = soften(merge(diag(hw * .25, 0, hw * .39, CAP, hb * 1.15, hb * 1.15, 0), diag(hw * .61, 0, hw * .75, CAP, hb * 1.15, hb * 1.15, 0),
                          board(0, hw * .97, CAP * .58, hb, 0, tilt=.5), board(0, hw * .97, CAP * .58 - hb * 2.1, hb, 0, tilt=.5)), hb * .40, 6)
    g["&"] = join(roll((W * 1.14 - T * 1.3, X * .60, T * 1.3, -100), (W * .50, bh * .86 - O, bh * .86, 180), (lh * .98, CAP * .25, lh * .90, 90), (W * .50, CAP * .52, T * 1.35, 32), (W * .80 - T * 1.5, CAP * .775, T * 1.5, 90), (W * .48, CAP + O - T * 1.25, T * 1.25, 180), (W * .19 + lh * .62, CAP * .775, lh * .62, -90), (W * .60, CAP * .36, S * .46, -50), (W * 1.13 - S * .45, S * .44, S * .46, -46)), concave=4)
    aw2 = W * (1.62 if fat else 1.58)
    inner = scale(g["o"], .58, .66, origin=(0, 0)).buffer(0 if fat else 8)
    ix, iy = aw2 * .29, CAP * .17
    at_ring = roll((ix + inner.bounds[2] - T * .9, iy + X * .60, T * 1.0, -90), (ix + inner.bounds[2] - T * .9, iy + X * .22, T * 1.0, -90), (aw2 * .80, iy + X * .05, T * .95, 10), (aw2 - T * 1.15, CAP * .48, T * 1.15, 90),
                   (aw2 * .5, CAP + 40 - T * 1.05, T * 1.05, 180), (T * 1.4, CAP * .40, T * 1.4, -90), (aw2 * .52, -130 + T * 1.1, T * 1.1, 0), (aw2 * .80, -70, T * 1.2, 24))
    g["@"] = merge(translate(inner, ix, iy), at_ring)
    strike = light * .62

    def struck(shape, out=70, width=strike):
        """A currency upright that shows above and below its letter."""
        x0, y0, x1, y1 = shape.bounds
        m = (x0 + x1) / 2 - width / 2
        return merge(shape, poly([(m, y1 - 30), (m + width, y1 - 30), (m + width, y1 + out), (m, y1 + out)], width * .4), poly([(m, y0 - out), (m + width, y0 - out), (m + width, y0 + 30), (m, y0 + 30)], width * .4))

    g["$"] = struck(g["S"])
    g["¢"] = struck(g["c"], 80)
    ew = CW * 1.0
    g["€"] = merge(translate(g["C"], S * .38), board(0, ew * .62, CAP * .52, bar * .62, tilt=.5), board(0, ew * .58, CAP * .52 - bar * 1.08, bar * .62, tilt=.5))
    lw = W * .98
    g["£"] = join(roll((lw - B * .95, CAP * .735, B * .92, 90, HOLD), (lw * .60, CAP + O - hair, hair, 180), (lw * .22 + H, CAP * .70, H * .98, -90), (lw * .24 + H, CAP * .32, H, -95), (T * 2.2, c.b * .55, T * 1.1, -140)),
                  board(0, lw * .74, CAP * .38, bar * .78, tilt=.8), board(T * .6, lw, 0, c.b * 1.08, flat=True))
    g["¥"] = merge(g["Y"], board(YW * .5 - W * .42, YW * .5 + W * .42, CAP * .30, bar * .62, tilt=.5), board(YW * .5 - W * .42, YW * .5 + W * .42, CAP * .30 - bar * 1.0, bar * .62, tilt=.5))
    rw, rt = W * .96, bar * .80
    hook = roll((rw * .20, CAP - rt * .5, rt * .5, 0), (rw * .44, CAP - rt * .5, rt * .5, 0), (rw * .78 - S * .30, CAP * .735, S * .36, -90), (rw * .36, CAP * .47, rt * .48, 180), (rw * .10, CAP * .47, rt * .48, 180))
    g["₹"] = join(board(0, rw, CAP - rt, rt, tilt=0), board(0, rw, CAP * .735 - rt * .5, rt * .88, tilt=0), hook,
                  solid(Polygon([(rw * .02, CAP * .45), (rw * .02 + S * 1.25, CAP * .47), (rw, 0), (rw - S * 1.3, 0)]), corner=R * .8))
    sw_, sy, sr = W * .80, CAP * .44, T * (1.25 if fat else 1.05)
    ring = oval(sw_ / 2, sy, sw_ / 2, CAP * .215).difference(oval(sw_ / 2, sy, sw_ / 2 - sr * 1.9, CAP * .215 - sr * 1.75))
    crook = roll((sw_ * .90 - B * .5, CAP * .855, B * (.72 if fat else .9), 95, 1.9), (sw_ * .50, CAP + O - sr * .8, sr * .8, 180), (sr * 1.5, CAP * .80, sr * 1.12, -90), (sw_ * .55, sy + CAP * .215 - sr * .8, sr * .95, -18))
    half = merge(ring, crook)
    g["§"] = merge(half, rotate(half, 180, origin=(sw_ / 2, sy)))
    g["¶"] = merge(oval(W * .36, CAP * .68, W * .36, CAP * .32), box(W * .36, CAP - bar * .7, W * 1.02, CAP),
                  board(W * .50, W * .50 + light * .7, -90, CAP + 90), board(W * .84, W * .84 + light * .7, -90, CAP + 90))
    g["µ"] = join(g["u"], upright(0, D, X * .5, swell=1.0, cut=False))
    badge = CAP + 20
    halo = oval(badge / 2, CAP / 2, badge / 2, badge / 2).difference(oval(badge / 2, CAP / 2, badge / 2 - T * 1.4, badge / 2 - T * 1.4))
    for char, base in (("©", "C"), ("®", "R")):
        small = scale(g[base], .50, .50, origin=(0, 0)).buffer(-3 if fat else 8)
        x0, y0, x1, y1 = small.bounds
        g[char] = merge(halo, translate(small, badge / 2 - (x0 + x1) / 2, CAP / 2 - (y0 + y1) / 2))
    small_t, small_m = (scale(g[k], .46, .46, origin=(0, 0)).buffer(-5 if fat else 7) for k in "TM")
    g["™"] = merge(translate(small_t, 0, CAP * .54), translate(small_m, small_t.bounds[2] + 30 - small_m.bounds[0], CAP * .54))

    # Signs the game can use in a line of text
    points = []
    for k in range(10):
        size = CAP * (.56 if k % 2 == 0 else .27)
        points.append((CAP * .56 + sin(k * pi / 5 - .12) * size, CAP * .44 + cos(k * pi / 5 - .12) * size))
    g["★"] = soften(Polygon(points), 40, 20)
    g["☆"] = g["★"].difference(soften(g["★"].buffer(-T * 1.9), 8))
    heart = merge(marble(CAP * .27, CAP * .58, CAP * .27), marble(CAP * .73, CAP * .58, CAP * .27), Polygon([(CAP * .075, CAP * .40), (CAP * .5, -10), (CAP * .925, CAP * .40), (CAP * .5, CAP * .7)]))
    g["♥"] = soften(heart, 30, 30)
    al, at2 = W * 1.25, bar * 1.0
    right = solid(Polygon([(0, MID - at2 * .5), (al * .62, MID - at2 * .5), (al * .46, MID - al * .30), (al * .46 + at2 * 1.25, MID - al * .30), (al, MID), (al * .46 + at2 * 1.25, MID + al * .30), (al * .46, MID + al * .30), (al * .62, MID + at2 * .5), (0, MID + at2 * .5)]), corner=bar * .36)
    g["→"] = right
    for char, angle in (("↑", 90), ("←", 180), ("↓", 270)):
        g[char] = rotate(right, angle, origin=(al / 2, MID))
    g["✓"] = solid(Polygon([(0, CAP * .36), (bar * 1.1, CAP * .48), (W * .40, CAP * .24), (W * .98, CAP * .86), (W * 1.14, CAP * .72), (W * .42, 0)]), corner=bar * .36)
    g["◌"] = merge(*[marble(X / 2 + cos(k * pi / 5) * X * .42, X / 2 + sin(k * pi / 5) * X * .42, T * .8) for k in range(10)])

    # Letters beyond the basic alphabet
    g["ĸ"] = kit.kay(S, X, X, S + c.cw * 1.14 + 34)
    g["œ"] = merge(g["o"], translate(g["e"], W - S * .62))
    bare = g["a"].difference(box(aw - S - 1, -99, 999, X * .5))
    g["æ"] = merge(blunt(bare, 5), translate(g["e"], aw - S - 2))
    g["Œ"] = merge(g["O"], translate(g["E"], OW - S * 1.05))
    lean_a = AW * .60
    g["Æ"] = solid(Polygon([(0, 0), (light * 1.25, 0), (lean_a + light * 1.2, CAP), (lean_a - light * .2, CAP)]), translate(g["E"], lean_a),
                   box(lean_a * .42, CAP * .2, lean_a + 9, CAP * .2 + c.b * .88))

    def slash(w, h):
        t = T * .82
        return poly([(-26, -46), (-26 + t * 2.3, -46), (w + 26, h + 46), (w + 26 - t * 2.3, h + 46)], t * .8)

    g["ø"] = merge(g["o"], slash(W, X)) if not fat else merge(g["o"].difference(slash(W, X).buffer(14)), slash(W, X))
    g["Ø"] = merge(g["O"], slash(OW, CAP)) if not fat else merge(g["O"].difference(slash(OW, CAP).buffer(14)), slash(OW, CAP))
    g["þ"] = merge(g["p"], g["b"].intersection(box(-9, 0, S, 2000)))
    thorn = CAP * .16
    g["Þ"] = merge(upright(0, 0, CAP, C), kit.lobe(thorn, thorn + CAP * .64, PW * .98, C))
    dash = c.b * .72
    g["đ"] = merge(g["d"], board(bw - S * 1.45, bw + S * .38, ASC * .775, dash, tilt=.8))
    g["ħ"] = merge(g["h"], board(-S * .38, S * 1.45, ASC * .775, dash, tilt=.8))
    g["Đ"] = g["Ð"] = merge(g["D"], board(-S * .36, DW * .40, CAP * .46, dash, tilt=.8))
    g["Ħ"] = merge(g["H"], board(-S * .32, HW + S * .32, CAP * .735, dash, tilt=.4))
    tick = lambda y, reach: Polygon([(-S * .36, y), (-S * .36, y + dash), (S * reach, y + dash + S * .62), (S * reach, y + S * .62)])
    g["ł"] = merge(g["l"], tick(ASC * .36, 1.36))
    g["Ł"] = merge(g["L"], tick(CAP * .32, 1.62))
    g["ð"] = merge(moon_ring(0, -O, W, X * .92), Polygon([(W * .62, X * .80), (W - c.t * .2, X * .44), (W * .46, ASC), (W * .22, ASC)]).difference(oval(W / 2, X * .44, W * .34, X * .36)),
                  Polygon([(W * .22, ASC * .76), (W * .22, ASC * .76 + light * .8), (W * .84, ASC * .93 + light * .8), (W * .84, ASC * .93)]))
    sz = S + c.cw * 1.16
    low_r, top_y = X * .33, X * .56
    swell = translate(blunt(kit.horns(low_r - O, low_r + O * .5, sz + S * .7, .60), c.tip), S * .34, 0).intersection(box(S * 1.30, -99, 2000, 2000))
    dome = kit.lobe(top_y, ASC + O, sz + S * .80, S * .9)
    round_ = Polygon([(-9, ASC - 230), *[(230 - 230 * cos(a), ASC - 230 + (230 + O) * sin(a)) for a in np.linspace(0, pi / 2, 40)], (2000, ASC + O), (2000, -99), (-9, -99)])
    g["ß"] = merge(box(0, 0, S, ASC + O), dome).intersection(round_).difference(box(S, top_y - 9, S * 1.34, top_y + c.t * 1.2)).union(swell)
    up_k = CAP / ASC
    g["ẞ"] = scale(g["ß"], 1.08, up_k, origin=(0, 0))

    # More letters
    g["ŋ"] = merge(g["n"], box(N - S, 0, N, 90).union(kit.tail(N)).difference(box(-99, 42, N - S, 900)), kit.tail(N))
    g["Ŋ"] = merge(transform(lambda x, y: (x * 1.10, np.where(np.asarray(y) > 0, np.asarray(y) * CAP / X, y)), g["ŋ"]))
    g["ŧ"] = merge(g["t"], board(tx - S * .32, tx + S * 1.34, X * .40, dash, tilt=.8))
    g["Ŧ"] = merge(g["T"], board(TW / 2 - C * 1.1, TW / 2 + C * 1.1, CAP * .34, dash, tilt=.8))
    g["ſ"] = g["f"].difference(box(S + 4, X - c.b - 9, 2000, X + 9))
    near = S * .42 + 24
    g["ĳ"] = merge(g["i"], translate(g["j"], g["i"].bounds[2] + near - g["j"].bounds[0] - S * .7))
    g["Ĳ"] = merge(g["I"], translate(g["J"], g["I"].bounds[2] + near * .8 - g["J"].bounds[0]))
    g["ŀ"] = merge(g["l"], marble(S * 1.1 + dot + 40, X * .52, dot * .9))
    g["Ŀ"] = merge(g["L"], marble(S * 1.1 + dot + 60, CAP * .5, dot * .9))
    g["ŉ"] = merge(translate(nine, -q * 2.9, X - CAP + 90), g["n"])
    hr = T * (1.05 if fat else .95)

    def horn(shape, x, y, start):
        """The Vietnamese horn: a small marble track that leaves the shoulder of a letter."""
        return merge(shape, roll((start[0], start[1], hr, 0), (x - hr * .2, y - hr * .6, hr * 1.25, 74)))

    g["ơ"] = horn(g["o"], W + S * .16, X + S * .46, (W * .80, X * .84))
    g["Ơ"] = horn(g["O"], OW + S * .10, CAP + S * .44, (OW * .82, CAP * .85))
    g["ư"] = horn(g["u"], N + S * .52, X + S * .58, (N - H, X - hr * 1.5))
    g["Ư"] = horn(g["U"], UW + S * .52, CAP + S * .54, (UW - light / 2, CAP - hr * 1.5))

    # Small figures and fractions
    superior = "⁰¹²³⁴⁵⁶⁷⁸⁹"
    for figure, high in zip("0123456789", superior):
        g[high] = shrink(g[figure], .56, CAP + 6, sup)
        g[figure + "low"] = translate(g[high], 0, -CAP * .44 - 6)
        g["₀₁₂₃₄₅₆₇₈₉"[int(figure)]] = translate(g[high], 0, -CAP * .44 - 6 - CAP * .17)
    for plain_, high, low in zip("+−=()", "⁺⁻⁼⁽⁾", "₊₋₌₍₎"):
        g[high] = translate(scale(g[plain_], .60, .60, origin=(0, 0)), 0, CAP * .44 + 4)
        g[low] = translate(g[high], 0, -CAP * .61 - 6)
    g["ⁿ"] = shrink(g["n"], .60, CAP * .90, sup)
    g["⁄"] = diag(0, -10, CAP * .48, CAP + 10, light * .70, light * .70, light * .28)

    def nest(left, right, gap):
        """Slide a shape in from the right until only `gap` is left."""
        x = left.bounds[2] - right.bounds[0] + gap
        while left.distance(translate(right, x - 6)) > gap:
            x -= 6
        return translate(right, x)

    for char, over_, under_ in (("½", "¹", "2"), ("¼", "¹", "4"), ("¾", "³", "4"), ("⅓", "¹", "3"), ("⅔", "²", "3"), ("⅛", "¹", "8"), ("⅜", "³", "8"), ("⅝", "⁵", "8"), ("⅞", "⁷", "8")):
        top_part = g[over_]
        slash_part = nest(top_part, g["⁄"], 24)
        low_part = nest(merge(top_part, slash_part), g[under_ + "low"], 24)
        g[char] = merge(top_part, slash_part, low_part)
    low_zero = translate(pz, pw * 1.22, -CAP - 6 + pz.bounds[3] - pz.bounds[1] - O)
    g["‰"] = merge(g["%"], translate(low_zero, pw * 1.10))

    # Money
    thinbar = bar * .62

    def bars(shape, at, spread=.5, count=2, out=.16, tilt=.5):
        """Level strokes through a letter, with the knobs of a currency sign at each side."""
        x0, _, x1, _ = shape.bounds
        pad = (x1 - x0) * out
        step = thinbar * 2.05
        return merge(shape, *[board(x0 - pad, x1 + pad, CAP * at - k * step, thinbar, tilt=tilt) for k in range(count)])

    def through(shape, slant=0, width=strike, out=70):
        x0, y0, x1, y1 = shape.bounds
        m = (x0 + x1) / 2
        rod = poly([(m - slant - width / 2, y0 - out), (m - slant + width / 2, y0 - out), (m + slant + width / 2, y1 + out), (m + slant - width / 2, y1 + out)], width * .4)
        return shape.difference(rod.buffer(15)).union(rod) if fat else merge(shape, rod)

    g["₡"] = merge(g["C"], *[poly([(x - 60, -66), (x - 60 + strike, -66), (x + 60 + strike, CAP + 66), (x + 60, CAP + 66)], strike * .4) for x in (CW * .34, CW * .34 + strike * 1.9)])
    g["₦"] = bars(g["N"], .52, out=.12)
    g["₨"] = merge(g["R"], translate(scale(g["s"], .86, .86, origin=(0, 0)), g["R"].bounds[2] + 22))
    g["₩"] = bars(g["W"], .50, out=.06)
    sh = W * .58
    hoop = lambda: merge(upright(0, CAP * .0, CAP * .72, S * .84, swell=1.0), roll((S * .42, CAP * .5, S * .42, 90), (sh * .62 + S * .2, CAP * .72 + O - th * .8, th * .8, 0), (sh + S * .42, CAP * .5, S * .42, -90), (sh + S * .42, CAP * .28, S * .42, -90)))
    hoop_l = translate(hoop(), 0, 0)
    g["₪"] = merge(hoop_l, flip(translate(hoop_l, sh * .0), (sh + S * .84) * .5 + S * (.80 if fat else .62), CAP * .36))
    g["₫"] = merge(translate(scale(g["đ"], .88, .88, origin=(0, 0)), 0, CAP * .18), board(W * .04, W * .92, -10, thinbar * 1.1, tilt=0))
    g["₭"] = bars(g["K"], .46, count=1, out=.08)
    g["₮"] = merge(g["T"], *[board(TW / 2 - C * 1.1, TW / 2 + C * 1.1, CAP * y, thinbar, tilt=1.8) for y in (.50, .32)])
    g["₱"] = bars(g["P"], .74, out=.12)
    g["₲"] = through(g["G"])
    g["₴"] = bars(scale(g["S"], -1, 1, origin=(W * .51, 0)), .52, out=.08, tilt=.4)
    g["₵"] = through(g["C"])
    g["₸"] = merge(upright((TW - C) / 2, 0, CAP - c.b * 1.85, C, cut=False, corner=0), board(0, TW, CAP - c.b * .9, c.b * .80, tilt=.5), board(0, TW, CAP - c.b * 2.25, c.b * .80, tilt=.5))
    lira = join(upright(S * .46, 0, CAP, S), roll((S * .96, bh * .8 - O, bh * .74, 0), (W * .62, bh * .9, bh * .78, 20), (W * .96 - T, CAP * .42, T * 1.2, 92)))
    g["₺"] = merge(lira, *[board(0, W * .72, CAP * y, thinbar, tilt=2.2) for y in (.62, .44)])
    mw3 = W * 1.16
    g["₼"] = merge(roll((H, H * .8, H, 90), (mw3 * .5, CAP * .80 - th, th, 0), (mw3 - H, H * .8, H, -90)), poly([(mw3 / 2 - strike / 2, 40), (mw3 / 2 + strike / 2, 40), (mw3 / 2 + strike / 2, CAP), (mw3 / 2 - strike / 2, CAP)], strike * .4))
    g["₽"] = merge(g["P"], board(-S * .36, PW * .74, CAP * .16, thinbar, tilt=.5), board(-S * .36, C * .6, CAP * .335, T * 2.0, tilt=.5))
    g["₾"] = merge(roll((W * .96 - H, CAP * .40, H, 95), (W * .52, CAP * .86 - th, th, 180), (lh, CAP * .42, lh, -90), (W * .56, bh, bh, 0)), board(W * .10, W * .98, 0, c.b * .9, flat=True), *[poly([(x, CAP * .44), (x + strike * .8, CAP * .44), (x + strike * .8, CAP + 20), (x, CAP + 20)], strike * .32) for x in (W * .38, W * .38 + strike * 1.5)])
    nib = lambda x: merge(poly([(x, CAP - 30), (x + strike, CAP - 30), (x + strike, CAP + 84), (x, CAP + 84)], strike * .4), poly([(x, -84), (x + strike, -84), (x + strike, 30), (x, 30)], strike * .4))
    g["₿"] = merge(g["B"], nib(BW * .26), nib(BW * .26 + strike * 1.8))
    g["฿"] = through(g["B"])
    coin = oval(W * .44, MID, W * .32, W * .32).difference(oval(W * .44, MID, W * .32 - T * 1.9, W * .32 - T * 1.9))
    g["¤"] = merge(coin, *[roll((W * .44 + cos(a) * W * .30, MID + sin(a) * W * .30, T * .8, 0), (W * .44 + cos(a) * W * .48, MID + sin(a) * W * .48, T * .9, 0)) for a in (pi / 4, 3 * pi / 4, 5 * pi / 4, 7 * pi / 4)])

    # Maths and marks
    line = lambda points, radius: LineString(points).buffer(radius, quad_segs=24)
    pen = bar * .48
    wave = translate(g["~"], 0, -MID)
    g["≈"] = merge(translate(wave, 0, MID + bar * .82), translate(wave, 0, MID - bar * .82))
    g["≠"] = merge(g["="], line([(mw * .30, MID - mw * .46), (mw * .70, MID + mw * .46)], pen * .9))
    lift = bar * .62
    under_bar = board(0, mw * .9, MID - mw * .46 - bar * .95, bar * .9, tilt=0)
    g["≤"], g["≥"] = merge(translate(chev, 0, lift), under_bar), merge(translate(flip(chev, mw * .45, MID), 0, lift), under_bar)
    er = CAP * .25
    eight = lambda x: oval(x, MID, er, er * .92).difference(oval(x, MID, er - pen * 1.9, er * .92 - pen * 1.9))
    g["∞"] = merge(eight(er), eight(er * 3 - pen * 1.9))
    g["∂"] = join(moon_ring(0, -O, W * .94, X * .94), roll((W * .94 - rh * .8, X * .44, rh * .8, 90), (W * .48, ASC - hair, hair, 180), (B * 1.3, ASC - B * 1.5, B * .8, 215, 1.8)))
    g["∅"] = merge(oval(CAP * .44, CAP * .46, CAP * .44, CAP * .44).difference(oval(CAP * .44, CAP * .46, CAP * .44 - pen * 1.8, CAP * .44 - pen * 1.8)), line([(CAP * .06, CAP * .02), (CAP * .82, CAP * .90)], pen * .8))
    dw3 = W * 1.24
    g["∆"] = solid(Polygon([(0, 0), (dw3, 0), (dw3 * .5 + S * .36, CAP), (dw3 * .5 - S * .36, CAP)])).difference(soften(Polygon([(light * 1.5, c.b), (dw3 - S * 1.3, c.b), (dw3 * .5 - S * .05, CAP - S * 1.15)]), 6))
    pw3 = W * 1.16
    g["∏"] = solid(upright(pw3 * .08, D * .5, CAP * .95, C * .9, cut=False, corner=0), upright(pw3 * .92 - C * .9, D * .5, CAP * .95, C * .9, cut=False, corner=0), board(0, pw3, CAP - c.b * 1.05, c.b * 1.0, 0, tilt=.4))
    g["π"] = join(solid(board(0, W * 1.10, X - c.b * 1.0, c.b * .95, 0, tilt=.5)), upright(W * .16, 0, X * .9, S * .86, cut=False), roll((W * .70 + H * .5, X * .8, H * .84, -90), (W * .70 + H * .5, X * .30, H * .84, -90), (W * 1.04, T * 1.3 - O, T * 1.2, 15)))
    sw = W * 1.02
    g["∑"] = solid(board(0, sw, CAP - c.b * 1.0, c.b * .98, 0, tilt=.4), board(0, sw, D * .5, c.b * .98, 0, tilt=0),
                   Polygon([(0, CAP - c.b * .4), (S * 1.15, CAP - c.b * .4), (sw * .66, CAP * .5 + D * .25), (sw * .66 - S * 1.1, CAP * .5 + D * .25)]),
                   Polygon([(0, D * .5 + c.b * .4), (S * 1.15, D * .5 + c.b * .4), (sw * .66, CAP * .5 + D * .25), (sw * .66 - S * 1.1, CAP * .5 + D * .25)]))
    g["√"] = merge(line([(pen, CAP * .40), (W * .22, CAP * .44)], pen * .9), line([(W * .22, CAP * .44), (W * .46, 20)], pen * (1.5 if fat else 1.1)), line([(W * .46, 20), (W * .84, CAP + 60), (W * 1.22, CAP + 60)], pen * .85))
    g["∫"] = join(roll((B * .9, D * .5 + B * .8, B * .8, -80, 1.8), (S * 1.05, D * .5 + T - 30, T * 1.1, 0), (W * .44, CAP * .42, H * .92, 90), (W * .44 + S * .75, CAP + 70 - T, T * 1.1, 0), (W * .44 + S * .9 + B * .9, CAP + 40 - B * .6, B * .8, -80, 1.8)))
    g["Ω"] = join(roll((OW * .36, T * 2, T * 1.5, 105), (lh * .98, CAP * .52, lh * .98, 90), (OW * .5, CAP + O - th, th, 0), (OW - rh * 1.02, CAP * .52, rh * 1.02, -90), (OW * .64, T * 2, T * 1.5, -105)),
                  board(OW * .04, OW * .43, 0, c.b * .9, tilt=0), board(OW * .57, OW * .96, 0, c.b * .9, tilt=0))
    g["\u2126"] = g["\u03a9"]
    g["℮"] = translate(scale(g["e"], CAP / X * .96, CAP / X * .96, origin=(0, 0)), 0, 0)
    g["ℓ"] = roll((T * 1.2, CAP * .20, T * 1.1, 42), (W * .62 - T, CAP * .74, T * 1.25, 88), (W * .44, CAP + 40 - T * 1.2, T * 1.2, 180), (S * .55 + W * .08, CAP * .50, S * .50, -90), (W * .42, bh * .8 - O, bh * .74, 0), (W * .74, CAP * .18, T * 1.1, 55))
    numero_o = shrink(g["o"], .62, CAP * .80, 0 if fat else 8)
    g["№"] = merge(g["N"], translate(numero_o, NW + 30 - numero_o.bounds[0]), board(NW + 34, NW + 26 + W * .62, CAP * .12, thinbar, tilt=.5))
    prime = poly([(q * .5, CAP + 14), (q * 1.9, CAP + 14), (q * .9, CAP - q * 2.9), (q * .1, CAP - q * 2.9)], q * .36)
    g["′"], g["″"] = prime, merge(prime, translate(prime, pair * .84))
    g["‖"] = merge(g["|"], translate(g["|"], light * 1.9))
    g["¦"] = g["|"].difference(box(-99, CAP * .5 - 95, 999, CAP * .5 + 15))
    dg = W * .78
    dagger = lambda: poly([(dg * .5 - S * .42, CAP + 10), (dg * .5 + S * .42, CAP + 10), (dg * .5 + S * .26, D * .5), (dg * .5 - S * .26, D * .5)], S * .22)
    g["†"] = join(dagger(), board(0, dg, CAP * .66, c.b * .86, tilt=.6))
    g["‡"] = join(poly([(dg * .5 - S * .36, CAP + 10), (dg * .5 + S * .36, CAP + 10), (dg * .5 + S * .36, D * .5), (dg * .5 - S * .36, D * .5)], S * .26), board(0, dg, CAP * .68, c.b * .86, tilt=.6), board(0, dg, CAP * .14, c.b * .86, tilt=.6))
    for char, angle in (("↗", 45), ("↖", 135), ("↙", 225), ("↘", 315)):
        g[char] = rotate(right, angle, origin=(al / 2, MID))
    double = merge(right, rotate(right, 180, origin=(al * .40, MID)))
    g["↔"] = double
    g["↕"] = rotate(double, 90, origin=(al * .4, MID))

    # Plain shapes, as soft as everything else
    edge = T * 1.7
    side_ = CAP * .78
    block = solid(box(0, 0, side_, side_), corner=side_ * .14)
    wedge = soften(Polygon([(0, 0), (side_ * 1.06, 0), (side_ * .53, side_ * .96)]), side_ * .09)
    gem = soften(Polygon([(0, CAP * .40), (CAP * .46, CAP * .86), (CAP * .92, CAP * .40), (CAP * .46, -CAP * .06)]), side_ * .09)
    ball_ = marble(CAP * .40, CAP * .40, CAP * .40)
    hollow = lambda shape: shape.difference(soften(shape.buffer(-edge), 6))
    half_ = lambda shape: translate(scale(shape, .56, .56, origin=(0, 0)), 0, CAP * .18)
    thin_hollow = lambda shape: shape.difference(shape.buffer(-edge * .84))
    g["■"], g["□"], g["▪"], g["▫"] = block, hollow(block), half_(block), thin_hollow(half_(block))
    for full, empty, small_, small_empty, angle in (("▲", "△", "▴", "▵", 0), ("◀", "◁", "◂", "◃", 90), ("▼", "▽", "▾", "▿", 180), ("▶", "▷", "▸", "▹", 270)):
        turned = rotate(wedge, angle, origin=(side_ * .53, side_ * .48))
        g[full], g[empty], g[small_], g[small_empty] = turned, hollow(turned), half_(turned), thin_hollow(half_(turned))
    g["◆"], g["◇"] = gem, hollow(gem)
    lozenge = scale(gem, .68, 1.0, origin=(0, 0))
    g["◊"] = hollow(lozenge)
    g["●"], g["○"] = ball_, hollow(ball_)
    g["◦"] = thin_hollow(half_(ball_))
    angle_w = W * .44
    g["⟨"] = line([(angle_w, CAP + 40), (pen, (CAP - 110) / 2), (angle_w, -150)], pen * .95)
    g["⟩"] = flip(g["⟨"], (angle_w + pen) / 2, (CAP - 110) / 2)
    small_d = scale(g["D"], .50, .50, origin=(0, 0)).buffer(-3 if fat else 8)
    x0, y0, x1, y1 = small_d.bounds
    g["Ⓓ"] = merge(halo, translate(small_d, badge / 2 - (x0 + x1) / 2, CAP / 2 - (y0 + y1) / 2))

    # Accents, drawn over the middle of x = 0 and sitting on y = 0
    a_, n_ = T * 1.45, T * .62
    g["\u0301"] = roll((-a_ * .8, a_ * .55, n_, 50), (a_ * .9, a_ * 2.6, a_, 50))
    g["\u0300"] = roll((a_ * .8, a_ * .55, n_, 130), (-a_ * .9, a_ * 2.6, a_, 130))
    peak = solid(Polygon([(-a_ * 3.0, 0), (-a_ * .8, a_ * 2.9), (a_ * .8, a_ * 2.9), (a_ * 3.0, 0), (a_ * 1.3, 0), (0, a_ * 1.3), (-a_ * 1.3, 0)]), corner=T * .5)
    g["\u0302"], g["\u030c"] = peak, flip(peak, 0, a_ * 1.45)
    nt = T * .92
    g["\u0303"] = roll((-a_ * 2.5, nt * 1.1, nt, 70), (-a_ * 1.0, nt * 2.6, nt, 0), (a_ * 1.0, nt * 1.3, nt, 0), (a_ * 2.5, nt * 2.9, nt, 70))
    g["\u0304"] = board(-a_ * 2.5, a_ * 2.5, a_ * .35, T * 1.9, tilt=.5)
    g["\u0306"] = roll((-a_ * 2.3, a_ * 2.3, T * .9, -80), (0, T * 1.1, T * 1.1, 0), (a_ * 2.3, a_ * 2.3, T * .9, 80))
    dd = c.dot * .76
    g["\u0308"] = merge(marble(-dd * 1.28, dd + 4, dd), marble(dd * 1.28, dd + 18, dd))
    g["\u0307"] = marble(0, c.dot * .92, c.dot * .92)
    ro = a_ * 1.9
    g["\u030a"] = oval(0, ro, ro, ro).difference(oval(5, ro + 4, ro * .46, ro * .46))
    g["\u030b"] = merge(translate(g["\u0301"], -a_ * 1.45), translate(g["\u0301"], a_ * 1.45))
    g["\u0326"] = roll((0, -dd * 1.05, dd * .9, -70, 2), (-dd * .5, -dd * 2.6, n_, -125))
    g["\u0327"] = roll((T * .2, 20, T * .8, -90), (T * 1.9, -a_ * 1.6, T * .95, -90), (-a_ * .9, -a_ * 2.5, T * .7, 170))
    g["\u0328"] = roll((T * .8, 20, T * .85, -130), (-T * .4, -a_ * 1.5, T * .9, -90), (a_ * 1.2, -a_ * 2.5, T * .7, 15))
    g["\u0309"] = roll((-a_ * 1.0, a_ * 2.3, T * .72, 70), (a_ * .15, a_ * 3.1, T * .72, 0), (a_ * 1.0, a_ * 2.2, T * .78, -90), (a_ * .05, a_ * 1.2, T * .74, -125), (0, a_ * .45, T * .70, -90))
    g["\u0312"] = translate(rotate(g["\u0326"], 180, origin=(0, 0)), 0, 0)
    g["\u0323"] = marble(0, -dd - 46, dd)
    g["\u031b"] = roll((-S * .5, 0, hr, 0), (0, S * .5, hr * 1.25, 74))
    for spacing, mark in (("`", "\u0300"), ("´", "\u0301"), ("ˆ", "\u0302"), ("ˇ", "\u030c"), ("˜", "\u0303"), ("˘", "\u0306"), ("¨", "\u0308"), ("˙", "\u0307"), ("˚", "\u030a"), ("˝", "\u030b")):
        g[spacing] = translate(g[mark], 0, X + 50)
    g["¸"], g["˛"] = g["\u0327"], g["\u0328"]


def draw(c):
    """Return every base shape of a cut, by character."""
    g = {}
    w, t, b, x, cap, asc, desc, cw = c.w, c.t, c.b, c.x, c.cap, c.asc, c.desc, c.cw
    big = 1.5 * x
    ry, cy = x / 2 + OVER, x / 2
    rw = ry                             # a round letter is a true circle
    top = t * 1.12                      # curve thickness at the poles

    def ring(cx=None, flip=False):
        """A full moon with its shadow slid to one side."""
        cx = rw if cx is None else cx
        rx = (2 * rw - w - t) / 2
        off = (w - t) / 2 * (-1 if flip else 1)
        return oval(cx, cy, rw, ry), oval(cx + off, cy, rx, (rx + ry - top) / 2)

    def crescent(cx, cy, rx, ry, w, open_, aperture=0.0):
        """A moon whose shadow reaches past its edge. `open_` is the half height of the mouth."""
        # Solve, in a circle of radius 1 stretched to rx and ry, for the shadow that leaves a back of w.
        if c.t > 80:
            # A thick horn is a ring with its mouth cut out, so that it keeps its weight to the very end.
            shadow = oval(cx + (w - t) / 2, cy, rx - (w + t) / 2, ry - t * 1.12)
            edge = rx * (1 - (open_ / ry) ** 2) ** 0.5
            reach_, apex = 3, rx * 0.1
            mouth_ = Polygon([(cx + apex, cy), (cx + apex + (edge - apex) * reach_, cy + open_ * reach_), (cx + apex + (edge - apex) * reach_, cy - open_ * reach_)])
            return oval(cx, cy, rx, ry).difference(shadow).difference(mouth_)
        k = w / rx
        m = open_ / ry
        px, py = np.sqrt(1 - m * m), m
        # circle through (px, py) centred on (d, 0) with left edge at -1 + k
        d = (px * px + py * py - (1 - k) ** 2) / (2 * (px + 1 - k))
        r = d + 1 - k
        return oval(cx, cy, rx, ry).difference(oval(cx + d * rx, cy, r * rx, r * ry))

    def soft(s):
        return blunt(s, c.r)

    # round letters
    o, i = ring()
    g["o"] = o.difference(i)
    mouth = x * 0.275
    g["c"] = blunt(crescent(rw, cy, rw, ry, w, mouth), c.tip)
    bar_y = x * 0.47
    lower = crescent(rw, cy, rw, ry, w, x * 0.27).intersection(box(-99, -99, big, bar_y))
    lower = blunt(lower, c.tip)
    eb = b * 0.82
    upper = o.difference(i).intersection(box(-99, bar_y - eb / 2, big, big))
    bar = o.intersection(box(w * 0.6, bar_y - eb / 2, big, bar_y + eb / 2))
    g["e"] = join(soft(join(upper, bar)), lower, o.difference(i).intersection(box(-9, bar_y - 90, w * 0.9, bar_y + 40)))

    # a bowl that leans on a stem: crescent away from the stem
    bw = 2 * rw - w * 0.5 - t * .4                          # from the bowl's back to the stem's near edge
    def bowl():
        rx = (2 * rw - w - t) / 2
        outer = oval(rw, cy, rw, ry)
        shadow = oval(w + rx, cy, rx, (rx + ry - top) / 2)
        keep = box(-9, -99, bw + 4, big)
        return outer.difference(shadow).intersection(keep)
    B = bowl()
    full = bw + w
    mir = lambda s, m: Polygon() if s.is_empty else unary_union([Polygon([(m - p[0], p[1]) for p in g.exterior.coords], [[(m - p[0], p[1]) for p in h.coords] for h in g.interiors]) for g in getattr(s, "geoms", [s])])
    stem = lambda x0, y0, y1, ww=w: soft(box(x0, y0, x0 + ww, y1))
    g["d"] = join(B, stem(bw, 0, asc))
    g["q"] = join(B, stem(bw, desc, x))
    g["b"] = join(mir(B, full), stem(0, 0, asc))
    g["p"] = join(mir(B, full), stem(0, desc, x))

    # a tail is a thin moon hung under the stem
    def tail(x1):
        depth, wide = desc - OVER, x1 * 0.5 + 6
        outer = oval(x1 - wide, 40, wide, 40 - depth)
        inner = oval(x1 - w - wide * 0.72, 62, wide * 0.72, 62 - depth - b * 0.92)
        horn = outer.difference(inner).intersection(box(-99, -big, x1, 42)).union(box(x1 - w, 41, x1, 41 + 4 * c.tip))
        cut = poly((-99, 99), (-99, -99), (x1 * 0.3, -40), (x1 * 0.3, 99))
        return blunt(horn.difference(cut), c.tip)
    g["g"] = join(B, stem(bw, 30, x), tail(full))

    # arches
    def arch(x0, x1):
        """From inside the stem ending at x0 over to a leg whose right edge is x1."""
        wide = (x1 - x0) * 0.60
        ox = x1 - wide
        hy = x * 0.50
        outer = join(oval(ox, hy, wide, x + OVER - hy), box(ox, 0, x1, hy))
        iw = (x1 - w - x0) * 0.60
        ix = x1 - w - iw
        inner = join(oval(ix, hy, iw, x + OVER - hy - t * 1.35), box(x0, -9, x1 - w, hy), box(-big, -9, ix, hy)).intersection(box(x0, -99, 9 * big, big))
        return soft(outer.difference(inner).intersection(box(x0 - w * 0.6, -99, 3 * big, big)))
    nw = 2 * w + cw - 6
    g["n"] = join(stem(0, 0, x), arch(w, nw))
    g["h"] = join(stem(0, 0, asc), arch(w, nw))
    step = w + cw * 0.93
    g["m"] = join(stem(0, 0, x), arch(w, w + step), arch(w + step, w + 2 * step))
    u = rotate(g["n"], 180, origin=(nw / 2, x / 2))
    g["u"] = u
    g["y"] = join(u, stem(nw - w, 20, x), tail(nw))
    rr = (w + cw * 0.98) * 0.54
    crest = blunt(crescent(rr, x * 0.62, rr, x * 0.38 + OVER, w, x * 0.17), c.tip).intersection(box(w * 0.3, x * 0.62, big, big))
    g["r"] = join(stem(0, 0, x), crest)

    # stems with a dot or a bar
    moon = lambda cx, cy, r: oval(cx, cy, r, r)
    g["l"] = stem(0, 0, asc)
    g["i"] = join(stem(0, 0, x), moon(w / 2, x + 72 + c.dot, c.dot))
    g["k"] = join(stem(0, 0, asc), soft(poly((w - 8, x * .36), (w + cw * 0.72, x), (w + cw * 0.72 + b * 1.25, x), (w - 8, x * .36 - b * 1.1 + 6))),
                  soft(poly((w + cw * 0.10, x * .44), (w + cw * 0.10 + w * 0.72, x * .44 + w * .62), (w + cw + w * 0.52, 0), (w + cw - w * 0.64, 0))))
    tr = w + cw * 0.80
    hook = blunt(crescent(tr * 0.60, x * 0.30, tr * 0.60, x * 0.30 + OVER, w, x * 0.18), c.tip).intersection(box(-9, -99, big, x * 0.30))
    g["t"] = join(soft(poly((0, x * .28), (w, x * .28), (w, x + 150), (0, x + 150))), hook, stem(-w * 0.46, x - b, x, w * 1.46 + cw * 0.58))
    fr = (w + cw * 0.95) * 0.58
    hood = blunt(crescent(fr, asc - 150, fr, 150 + OVER, w, 95), c.tip).intersection(box(-9, asc - 150, big, big))
    g["f"] = join(stem(0, 0, asc - 145), hood, stem(-w * 0.46, x - b, x, w * 1.46 + cw * 0.58))

    # a: a moon under a hood
    ah = x * 0.575
    aw = bw - w * 0.18
    ao = oval(aw * 0.60, ah / 2, aw * 0.60, ah / 2 + OVER)
    ai = oval(w + (aw - w) * 0.62, ah / 2, (aw - w) * 0.62, ah / 2 + OVER - t * 1.15)
    belly = ao.difference(ai).intersection(box(-9, -99, aw + 4, big))
    af = aw + w
    hy = x * 0.56
    wide = af * 0.54
    ho = join(oval(af - wide, hy, wide, x + OVER - hy), box(af - wide, 0, af, hy))
    hiw = (wide * 2 - w) * 0.56
    hi = join(oval(af - w - hiw, hy - x * .04, hiw, x + OVER - hy + x * .04 - b * 0.95), box(-big, -9, af - w, hy - x * .04))
    hoodA = ho.difference(hi).intersection(join(box(af - wide, -9, big, big), box(0, x * 0.70, big, big)))
    g["a"] = join(belly, blunt(hoodA, c.r), blunt(hoodA, c.tip))

    # s: two moons facing away from each other
    def ess(W, H, heavy):
        h, tp = heavy / 2, c.tip
        mid = W / 2
        p = top * (0.62 if t < 80 else 0.52)
        half = [(W - tp, H * 0.755, tp), (W * 0.79, H - p * 1.5, p * .85), (W * 0.50, H + OVER - p * 1.25, p * 1.25),
                (h * 0.80, H * 0.735, h * 0.74), (mid, H * 0.5, h * 0.97)]
        back = [(W - px, H - py, r) for px, py, r in half[-2::-1]]
        hollow = heavy * 0.26
        return brush(half + back).buffer(hollow, quad_segs=24).buffer(-hollow, quad_segs=24)
    g["s"] = ess(rw * 1.56, x, w * (0.90 if t < 80 else 0.88))
    g["S"] = ess(rw * 1.94, cap, w * (1.06 if t < 80 else 0.97))

    # diagonals: a heavy stroke and a light one
    def vee(W, H, thick, thin):
        return soft(join(poly((0, H), (thick * 1.08, H), (W / 2 + thick * .42, 0), (W / 2 - thick * .42, 0)),
                         poly((W - thin * 1.08, H), (W, H), (W / 2 + thick * .42, 0), (W / 2 + thick * .42 - thin * 1.08, 0))))
    th = b * 0.86
    vw = w * 1.55 + cw * 1.05
    g["v"] = vee(vw, x, w, th)
    g["w"] = join(vee(vw * 0.90, x, w * 0.96, th), translate(vee(vw * 0.90, x, w * 0.96, th), vw * 0.90 - th * 1.08))
    xw = w * 1.5 + cw * 1.02
    g["x"] = soft(join(poly((0, x), (w * 1.08, x), (xw, 0), (xw - w * 1.08, 0)), poly((xw - th * 1.3 - 8, x), (xw - 8, x), (8 + th * 1.3, 0), (8, 0))))
    g["z"] = soft(join(box(0, x - b, xw * .92, x), box(0, 0, xw * .92, b), poly((xw * .92 - w * 1.05, x - 4), (xw * .92, x - 4), (w * 1.05, 4), (0, 4))))

    # capitals
    W = w * 1.05
    cst = lambda x0, ww=W: soft(box(x0, 0, x0 + ww, cap))
    Cw = cap / 2 + 4
    cry, ccy = cap / 2 + OVER, cap / 2
    g["C"] = blunt(crescent(Cw, ccy, Cw, cry, W, cap * 0.235), c.tip)
    orx = (2 * cry - W - t) / 2
    g["O"] = oval(cry, ccy, cry, cry).difference(oval(W + orx, ccy, orx, (orx + cry - top) / 2))
    gy, gr = cap * 0.47, 2 * Cw
    g["G"] = join(blunt(g["C"].intersection(box(-9, gy - 60, big, big)), c.r),
                  soft(oval(Cw, ccy, Cw, cry).difference(oval(W + orx, ccy, orx, (orx + cry - top) / 2).intersection(box(-9, -99, gr - W * 0.86, big))).intersection(box(-9, -99, gr - 8, gy))),
                  soft(box(Cw * 1.12, gy - b, gr - 30, gy)))
    ew = W + cw * 1.02
    g["E"] = soft(join(box(0, 0, W, cap), box(0, 0, ew, b), box(0, cap - b, ew * .98, cap), box(0, cap * .52 - b / 2, ew * .88, cap * .52 + b / 2)))
    g["F"] = soft(join(box(0, 0, W, cap), box(0, cap - b, ew * .98, cap), box(0, cap * .48 - b / 2, ew * .88, cap * .48 + b / 2)))
    g["L"] = soft(join(box(0, 0, W, cap), box(0, 0, ew * .96, b)))
    g["I"] = cst(0)
    Hw = 2 * W + cw * 1.15
    g["H"] = soft(join(box(0, 0, W, cap), box(Hw - W, 0, Hw, cap), box(9, cap * .51 - b / 2, Hw - 9, cap * .51 + b / 2)))
    Tw = W + cw * 1.75
    g["T"] = soft(join(box(0, cap - b, Tw, cap), box((Tw - W) / 2, 0, (Tw + W) / 2, cap)))
    Nw = 2 * W * .72 + w * 0.5 + cw * 1.35
    sn = W * .70
    g["N"] = soft(join(box(0, 0, sn, cap), box(Nw - sn, 0, Nw, cap), poly((0, cap), (W * 1.12, cap), (Nw, 0), (Nw - W * 1.12, 0))))
    Aw = 2 * W + cw * 1.28
    apex = (Aw - W * .1) / 2
    left = poly((0, 0), (th * 1.16, 0), (apex + W * .12, cap), (apex - W * .46, cap))
    right = poly((Aw - W * 1.14, 0), (Aw, 0), (apex + W * .54, cap), (apex - W * .46, cap))
    inside = poly((0, 0), (Aw, 0), (apex + W * .4, cap), (apex - W * .4, cap))
    g["A"] = soft(join(left, right, box(0, cap * .2, Aw, cap * .2 + b * .88).intersection(inside)))

    def lobe(y0, y1, far, back):
        """A moon whose back is the right side of a P, B or R."""
        h = (y1 - y0) / 2
        rx = (far - W) * 0.66 + 10
        o = join(oval(far - rx, y0 + h, rx, h), box(W - 9, y0, far - rx, y1))
        iw = max((far - back - W) * 0.78, 20)
        n = join(oval(far - back - iw, y0 + h, iw, h - t * 1.2), box(W - 9, y0 + t * 1.2, far - back - iw, y1 - t * 1.2))
        return o.difference(n).intersection(box(W - 9, -99, big, big))
    Pw = W * 2 + cw * .92
    g["P"] = join(cst(0), lobe(cap * .36, cap, Pw, W))
    g["B"] = join(cst(0), lobe(cap * .5 - t * .6, cap, Pw - 20, W * .94), lobe(0, cap * .5 + t * .6, Pw + 16, W))
    g["R"] = join(g["P"], soft(poly((W + cw * .12, cap * .40), (W + cw * .12 + W * 1.05, cap * .40), (Pw + 20, 0), (Pw + 20 - W * 1.16, 0))))

    Mw = 2 * W + cw * 1.75
    g["M"] = soft(join(box(0, 0, W * .82, cap), box(Mw - W, 0, Mw, cap), poly((0, cap), (W * 1.14, cap), (Mw / 2 + W * .42, cap * .12), (Mw / 2 - W * .42, cap * .12)),
                       poly((Mw - W * 1.02, cap), (Mw - 9, cap), (Mw / 2 + W * .42, cap * .12), (Mw / 2 + W * .42 - th * 1.1, cap * .12))))
    Dw = cap * 0.98
    g["D"] = join(cst(0), lobe(0, cap, Dw, W))
    g["W"] = join(vee(vw * 1.06, cap, W * .96, th), translate(vee(vw * 1.06, cap, W * .96, th), vw * 1.06 - th * 1.08))

    # The rest of the alphabet
    dotted = moon(w / 2, x + 72 + c.dot, c.dot)
    g["ı"] = stem(0, 0, x)
    jl = full * 0.52
    g["ȷ"] = join(stem(jl - w, 30, x), tail(full).intersection(box(full - jl, -big, big, 60)) if False else translate(tail(jl * 1.02), -jl * 0.02, 0))
    g["j"] = join(g["ȷ"], translate(dotted, jl - w, 0))
    def kay(heavy, h, tall, reach):
        arm = poly((heavy - 8, h * .36 - b * .5), (heavy - 8, h * .36 + b * .62), (reach - b * 1.25, h), (reach, h))
        foot = poly((heavy + cw * .08, h * .42), (heavy + cw * .08 + heavy * .78, h * .42 + heavy * .66), (reach + heavy * .22, 0), (reach - heavy * .96, 0))
        k = (h * .64 - b * .62) / (reach - b * 1.25 - heavy + 8)
        foot = foot.intersection(Polygon([(0, h * .36 + b * .2 - heavy * k), (big * 1.5, h * .36 + b * .2 + (big * 1.5 - heavy) * k), (big * 1.5, -999), (0, -999)]))
        return soft(join(box(0, 0, heavy, tall), arm, foot))
    g["k"] = kay(w, x, asc, w + cw * 1.14 + 34)
    g["K"] = kay(W, cap, cap, W * 2 + cw * .92)
    g["Q"] = join(g["O"], blunt(poly((cry * 1.05, cap * .22), (cry * 1.05 + W * .8, cap * .22), (cry * 2.08, -cap * .10), (cry * 2.08 - W * 1.1, -cap * .10)), c.r))
    Uw = 2 * W * .78 + cw * 1.25
    ul = th * 1.05
    uy = cap * .42
    g["U"] = soft(join(box(0, uy, W, cap), box(Uw - ul, uy, Uw, cap),
                       join(oval(Uw / 2, uy, Uw / 2, uy + OVER)).difference(oval((W + Uw - ul) / 2, uy, (Uw - ul - W) / 2, uy + OVER - t * 1.35)).intersection(box(-9, -99, big * 2, uy + 1))))
    Vw = vw * 1.22
    g["V"] = vee(Vw, cap, W, th)
    Xw = xw * 1.24
    g["X"] = soft(join(poly((0, cap), (W * 1.14, cap), (Xw, 0), (Xw - W * 1.14, 0)), poly((Xw - th * 1.25 - 10, cap), (Xw - 10, cap), (10 + th * 1.25, 0), (10, 0))))
    Yw = Xw * 1.0
    ym = Yw * .5
    g["Y"] = soft(join(box(ym - W / 2, 0, ym + W / 2, cap * .42), poly((0, cap), (W * 1.14, cap), (ym + W / 2, cap * .40), (ym + W / 2, cap * .30), (ym - W / 2, cap * .30), (ym - W / 2, cap * .36)),
                       poly((Yw - th * 1.2, cap), (Yw, cap), (ym + W / 2, cap * .36), (ym + W / 2 - th, cap * .36))))
    Zw = xw * 1.12
    g["Z"] = soft(join(box(0, cap - b, Zw, cap), box(0, 0, Zw, b), poly((Zw - W * 1.08, cap - 4), (Zw, cap - 4), (W * 1.08, 4), (0, 4))))
    jh = W + cw * .86
    hookJ = blunt(crescent(jh * .5, cap * .30, jh * .5, cap * .30 + OVER, W, cap * .16), c.tip).intersection(box(-9, -99, big, cap * .30))
    g["J"] = join(mir(hookJ, jh), stem(jh - W, cap * .28, cap, W))
    def moon_ring(x0, y0, x1, y1, heavy=None, thin=t, top=t * 1.12, side=-1):
        """A full moon between two corners: heavy on the left, or on the right when `side` is 1."""
        heavy = w if heavy is None else heavy
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        ix = rx - (heavy + thin) / 2
        return oval(cx, cy, rx, ry).difference(oval(cx - side * (heavy - thin) / 2, cy, ix, ry - top))


    # Figures
    F = cap
    Q = 2 * w + cw * .86
    heavy = w * .98
    g["0"] = moon_ring(0, -OVER, Q, F + OVER, heavy, t, t * 1.2)
    one = w * (.52 if c.fat else .78)
    g["1"] = soft(join(box(one, 0, one + W, F), poly((0, F * .80), (0, F * .80 - b * 1.08), (one + 6, F * .80 - b * .62), (one + 6, F), (one - w * .02, F))))
    top_r = F * .30
    cap_two = blunt(mir(crescent(Q * .48, F + OVER - top_r, Q * .48, top_r, heavy, top_r * .52), Q * .96), c.tip)
    cap_two = cap_two.intersection(box(-9, F + OVER - top_r - 1, big, big))
    hx = Q * .96
    sweep = Polygon([(hx, F + OVER - top_r + 2), *[(hx - (hx - heavy * 1.05) * s ** 1.7, (F + OVER - top_r) * (1 - s) + b * .5 * s) for s in np.linspace(.03, 1, 50)],
                     (0, b * .5), *[((hx - heavy) * (1 - s) ** .72 if s < 1 else 0, (F + OVER - top_r) * (1 - s) + b * .5 * s) for s in np.linspace(.97, .03, 50)], (hx - heavy, F + OVER - top_r + 2)])
    g["2"] = join(cap_two, blunt(sweep.buffer(0), c.r), soft(box(0, 0, hx + 6, b)))
    lo, hi = F * .30 + OVER / 2, F * .255 + OVER / 2
    horns = lambda y, r, wide, mouth: mir(crescent(wide / 2, y, wide / 2, r, heavy, r * mouth), wide)
    lower3 = blunt(horns(lo - OVER, lo, Q, .52), c.tip)
    upper3 = blunt(translate(horns(F + OVER - hi, hi, Q * .93, .50), Q * .02), c.tip)
    g["3"] = join(lower3, upper3, blunt(box(Q * .36, 2 * lo - OVER - t * 1.2, Q * .62, F + OVER - 2 * hi + t * 1.2), c.tip * .8)).difference(box(-9, F * .37, Q * .33, F * .70))
    w4 = Q * 1.06
    sx = w4 - w * (.34 if c.fat else .5) - W
    g["4"] = soft(join(box(sx, 0, sx + W, F), box(0, F * .18, w4, F * .18 + b), poly((0, F * .18), (0, F * .18 + b * 1.05), (sx - w * .10, F), (sx + 9, F), (sx + 9, F - w * .2), (th * 1.3, F * .18))))
    five = F * .315 + OVER / 2
    bowl5 = blunt(horns(five - OVER, five, Q * .98, .56), c.tip)
    g["5"] = join(bowl5, soft(box(Q * .10, F - b, Q * .92, F)), soft(box(Q * .10, 2 * five - OVER - t * 1.5, Q * .10 + th, F)),
                  blunt(mir(crescent(Q * .49, five - OVER, Q * .49, five, heavy, five * .2), Q * .98).intersection(box(Q * .10, five * 1.55, Q * .6, big)), c.r))
    six = F * .315 + OVER / 2
    back = crescent(Q * .62, F / 2, Q * .62, F / 2 + OVER, heavy, F * .36)
    g["6"] = join(box(0, six - OVER, heavy * .8, F / 2), moon_ring(0, -OVER, Q, 2 * six - OVER, heavy, t), blunt(back.intersection(box(-9, six * .9, big, big)), c.tip).difference(oval(Q / 2 + (heavy - t) / 2, six - OVER, Q / 2 - (heavy + t) / 2, six - t * 1.12)))
    g["9"] = flip(g["6"], Q / 2, F / 2)
    g["7"] = soft(join(box(0, F - b, Q * .97, F), poly((Q * .97 - w * 1.0, F - 5), (Q * .97, F - 5), (Q * .97, F - b), (Q * .16 + w * 1.02, 0), (Q * .16, 0))))
    e1, e2 = F * .485, F * .485 + t * 1.1
    g["8"] = join(moon_ring(Q * .05, e1 - t * .1, Q * .95, F + OVER, heavy * .96, t * 1.15, t * 1.25), moon_ring(0, -OVER, Q, e2, heavy * 1.04, t * 1.15, t * 1.25, side=1))

    # Every letter is done, so the signs can borrow them
    signs(c, g, SimpleNamespace(ring=moon_ring, kay=kay, stem=stem, crescent=crescent, mir=mir, tail=tail, lobe=lobe, horns=horns, soft=soft))
    return g
