"""Check coverage, tables, metrics, equal-width figures and that no two letters touch."""

from multiprocessing import Pool
from pathlib import Path
import sys

import uharfbuzz as hb
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build import ASCENT, DESCENT, FONT_VERSION  # noqa: E402

GROUPS = {
    "English": map(chr, range(0x20, 0x7F)),
    "Western European": [chr(c) for c in range(0xA0, 0x100) if c != 0xAD],
    "Central and Eastern European": [chr(c) for c in range(0x100, 0x180)] + list("ȘșȚțẞẀẁẂẃẄẅỲỳ"),
    "Vietnamese": [chr(c) for c in range(0x1EA0, 0x1EFA)] + list("ƠơƯưĂăĐđ₫"),
    "money": "$¢£¤¥€₡₦₨₩₪₫₭₮₱₲₴₵₸₹₺₼₽₾₿฿",
    "maths": "+−±×÷=≠≈<>≤≥¬∞∂∅∆∏∑√∫πΩ\u2126µ°%‰′″⁄",
    "fractions": "½⅓⅔¼¾⅛⅜⅝⅞⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉",
    "arrows": "←↑→↓↔↕↖↗↘↙",
    "game signs": "★☆♥✓■□▲△▶▷▼▽◀◁◆◇●○",
}
PLAIN = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?':"
WIDE = "TVWYFPfrkl"


def shape_of(font, name):
    pen = DecomposingRecordingPen(font.getGlyphSet())
    font.getGlyphSet()[name].draw(pen)
    rings, ring = [], []
    for kind, points in pen.value:
        if kind == "moveTo":
            ring = [points[0]]
        elif kind == "lineTo":
            ring.append(points[0])
        elif kind == "qCurveTo":
            previous, offs = ring[-1], list(points[:-1])
            for k, off in enumerate(offs):
                end = points[-1] if k == len(offs) - 1 else ((off[0] + offs[k + 1][0]) / 2, (off[1] + offs[k + 1][1]) / 2)
                for t in (0.25, 0.5, 0.75, 1):
                    ring.append(tuple((1 - t) ** 2 * p + 2 * t * (1 - t) * q + t * t * r for p, q, r in zip(previous, off, end)))
                previous = end
        elif kind == "closePath":
            rings.append(Polygon(ring).buffer(0))
    return unary_union([r for r in rings if not any(o is not r and o.contains(r) for o in rings)])


def shaped(face, text, features=None):
    buffer = hb.Buffer()
    buffer.add_str(text)
    buffer.guess_segment_properties()
    hb.shape(face, buffer, features or {})
    return buffer


def check(path):
    font = TTFont(path)
    web = TTFont(ROOT / "fonts" / "webfonts" / f"{path.stem}.woff2")
    cmap = font.getBestCmap()
    for group, chars in GROUPS.items():
        missing = [c for c in chars if ord(c) not in cmap]
        assert not missing, (path.stem, group, missing)
    assert web.getBestCmap() == cmap and web.flavor == "woff2"
    assert (ROOT / "sources" / "ufo" / f"{path.stem}.ufo").is_dir()
    assert {"GPOS", "GSUB", "GDEF", "STAT", "gasp", "prep"} <= set(font.keys())
    assert {"kern", "mark", "mkmk"} <= {f.FeatureTag for f in font["GPOS"].table.FeatureList.FeatureRecord}
    assert {"ccmp", "frac", "tnum", "locl"} <= {f.FeatureTag for f in font["GSUB"].table.FeatureList.FeatureRecord}

    line = font["OS/2"]
    assert (font["hhea"].ascent, font["hhea"].descent, font["hhea"].lineGap) == (ASCENT, -DESCENT, 0)
    assert (line.sTypoAscender, line.sTypoDescender, line.sTypoLineGap) == (ASCENT, -DESCENT, 0)
    assert line.usWinAscent >= font["head"].yMax and line.usWinDescent >= -font["head"].yMin
    assert line.fsType == 0 and line.fsSelection & 0x80
    assert font["name"].getDebugName(0) == (ROOT / "OFL.txt").read_text().splitlines()[0]
    assert font["name"].getDebugName(5) == f"Version {FONT_VERSION}"

    face = hb.Font(hb.Face(path.read_bytes()))
    assert len({p.x_advance for p in shaped(face, "0123456789", {"tnum": True}).glyph_positions}) == 1
    for apart, joined in (("e\u0302\u0301", "ế"), ("o\u031b\u0323", "ợ"), ("i\u0301", "í")):
        assert shaped(face, apart).glyph_infos[0].codepoint == font.getGlyphID(cmap[ord(joined)])

    accented = [c for c in map(chr, [*range(0xC0, 0x180), *range(0x1EA0, 0x1EFA)]) if c not in "×÷"]
    shapes = {c: shape_of(font, cmap[ord(c)]) for c in {*PLAIN, *WIDE, *accented}}
    pairs = [(a, b) for a in PLAIN for b in PLAIN]
    pairs += [pair for a in WIDE for b in accented for pair in ((a, b), (b, a))]
    touching = []
    for a, b in pairs:
        gap = shapes[a].distance(translate(shapes[b], shaped(face, a + b).glyph_positions[0].x_advance))
        if gap < 8:
            touching.append((a + b, round(gap)))
    assert not touching, (path.stem, touching)
    return f"{path.stem}: {len(cmap)} characters, {len(pairs)} letter pairs, nothing missing and nothing touching"


if __name__ == "__main__":
    with Pool() as pool:
        for result in pool.imap(check, sorted((ROOT / "fonts" / "ttf").glob("*.ttf"))):
            print(result)
