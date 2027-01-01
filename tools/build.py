"""Build Moonful Display, Moonful Text and Moonful Marble: bash sources/build.sh"""

from multiprocessing import Pool
from pathlib import Path
import shutil
import sys
import unicodedata

import numpy as np
from fontTools.agl import UV2AGL
from fontTools.otlLib.builder import buildStatTable
from fontTools.ttLib import newTable, woff2
from fontTools.ttLib.tables.ttProgram import Program
from shapely.affinity import scale, translate
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from ufo2ft import compileTTF
from ufoLib2 import Font

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sources"), str(ROOT / "tools")]
from fit import outline  # noqa: E402
from letters import DISPLAY, MARBLE, TEXT, draw  # noqa: E402
from shapes import merge  # noqa: E402
from spacing import Spacer, profiles  # noqa: E402

VERSION = "1.0.0"
FONT_VERSION = "1.000"
CUTS = {
    "Display": dict(cut=DISPLAY, space=214, spacer=dict(white=96, tight=46, deep=104)),
    "Text": dict(cut=TEXT, space=262, spacer=dict(white=134, tight=68, deep=124)),
    "Marble": dict(cut=MARBLE, space=214, spacer=dict(white=96, tight=46, deep=104)),
}
ASCENT, DESCENT = 980, 270
DIGITS = "0123456789"
SUPERIORS, INFERIORS = "⁰¹²³⁴⁵⁶⁷⁸⁹", "₀₁₂₃₄₅₆₇₈₉"
BLANKS = {" ": 1.0, "\u00a0": 1.0, "\u2009": 0.5, "\u202f": 0.5, "\u200b": 0.0}
LOWER = "abcdefghijklmnopqrstuvwxyzßæœøðþđħłıȷĸŋŧſơưĳŀŉ"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZÆŒØÐÞĐĦŁẞŊŦƠƯĲĿ"
TALL_LOWER = "bdfhklßþđħłſŀŉ"
KERN_SIGNS = ".,:;!?'\"‘’“”-–—()/*+×=%&"
GRAVE, ACUTE, CIRCUMFLEX, TILDE, BREVE, HOOK, HORN, DOT_BELOW, COMMA, CEDILLA, OGONEK, TURNED = (
    chr(c) for c in (0x300, 0x301, 0x302, 0x303, 0x306, 0x309, 0x31B, 0x323, 0x326, 0x327, 0x328, 0x312))
BELOW = (DOT_BELOW, COMMA, CEDILLA, OGONEK)
JOINED = (CEDILLA, OGONEK)
CARON_TICKS = "ďľťĽ"
TICK = "\u030c.alt"
LATVIAN = "ĢĶĻŅŖķļņŗ"
ABOVE_GAP = 34
STACKS = [a + b for a in (CIRCUMFLEX, BREVE) for b in (ACUTE, GRAVE, HOOK, TILDE)]
DOTLESS = {"i": "ı", "j": "ȷ", "į": "į.dotless"}
ACCENTED = [*range(0xC0, 0x180), *range(0x1CD, 0x1D5), 0x1E6, 0x1E7, 0x218, 0x219, 0x21A, 0x21B, *range(0x1E80, 0x1E86), 0x1E9E, *range(0x1EA0, 0x1EFA)]


def glyph_name(key):
    """The Adobe glyph list name when there is one, because tools and PDFs read it."""
    if len(key) == 2 and unicodedata.combining(key[0]):
        return "_".join(glyph_name(c) for c in key)
    char, _, suffix = (key[0], "", key[1:].lstrip(".")) if len(key) > 1 else (key, "", "")
    code = ord(char)
    name = UV2AGL.get(code, "")
    if not name or name[-1].isdigit() or code in (0xB5, 0x2126, 0x2206):
        name = f"uni{code:04X}"
    return f"{name}.{suffix}" if suffix else name


def stack_marks(shapes):
    """Vietnamese pairs of marks: a tone sits beside a circumflex and inside a breve."""
    for stack in STACKS:
        lower, tone = shapes[stack[0]], shapes[stack[1]]
        small = scale(lower, 0.92, 0.86, origin=(0, 0))
        x0, _, x1, y1 = small.bounds
        t0, b0, t1, b1 = tone.bounds
        if stack[1] == TILDE:
            mark = translate(scale(tone, 0.92, 0.86, origin=(0, b0)), 0, y1 + 24 - b0)
        elif stack[0] == BREVE:
            mark = translate(scale(tone, 0.86, 0.86, origin=(0, b0)), 0, 0)
            while mark.distance(small) < 24:
                mark = translate(mark, 0, 6)
        else:
            mark = translate(scale(tone, 0.86, 0.86, origin=(0, b0)), x1 * 0.62 - t0 * 0.86, y1 * 0.34 - b0)
            while mark.distance(small) < 22:
                mark = translate(mark, 4, 5)
            small, mark = translate(small, -x1 * 0.16, 0), translate(mark, -x1 * 0.16, 0)
        shapes[stack] = merge(small, mark)


def anchors(base, shape):
    """Where the marks of a letter go: centre of the top, centre of the foot."""
    x0, _, x1, top = shape.bounds
    low = (x0 + x1) / 2
    high = low
    if base in "ıȷ":
        high += 8
    elif base in "dhl":
        high = x0 + (x1 - x0) * (0.5 if base == "l" else 0.28)
    return (high, top + ABOVE_GAP), (low, 0)


def compose(shapes):
    """Every accented Latin letter: its base, its separate marks with their places, and its joined marks."""
    accented = {}
    plain = {"ơ": "o", "Ơ": "O", "ư": "u", "Ư": "U"}
    for char in [chr(code) for code in ACCENTED] + ["į.dotless"]:
        parts = unicodedata.normalize("NFD", char[0])
        if char in shapes or len(parts) < 2:
            continue
        base, marks = parts[0], parts[1:]
        if HORN in marks:
            base = unicodedata.normalize("NFC", base + HORN)
            marks = marks.replace(HORN, "")
        if char in LATVIAN:
            marks = COMMA
        if char == "ģ":
            marks = TURNED
        above, below = "".join(m for m in marks if m not in BELOW), "".join(m for m in marks if m in BELOW)
        if base in DOTLESS and (above or len(char) > 1):
            base = DOTLESS[base]
        if base not in shapes or any(m not in shapes for m in (above, below) if m):
            continue
        body, placed = shapes[base], []
        measure = shapes[plain[base]] if base in plain else body
        (x, top), (low, _) = anchors(base, measure)
        if char in CARON_TICKS:
            tick = shapes[TICK]
            x1, y1 = body.bounds[2], body.bounds[3]
            accented[char] = (base, [(TICK, x1 + 26 - tick.bounds[0], y1 - tick.bounds[3])], None)
            continue
        if above:
            if base in plain:
                x -= (shapes[above].bounds[2] - shapes[above].bounds[0]) * 0.10
            placed.append((above, x, top))
        joined = None
        if below == DOT_BELOW and base == "y":
            low = body.bounds[0] + (body.bounds[2] - body.bounds[0]) * 0.80
        if below in JOINED:
            if below == OGONEK:
                x0, _, x1, _ = body.bounds
                low = x1 - (x1 - x0) * 0.24
            joined = merge(body, translate(shapes[below], low, 0))
        elif below:
            placed.append((below, low, -26 if below == COMMA else 0))
        accented[char] = (base, placed, joined)
    return accented


def outlines(shape):
    """Every ring of a shape as curves, in the direction a UFO wants."""
    for polygon in getattr(shape, "geoms", [shape]):
        if polygon.geom_type != "Polygon" or polygon.area < 60:
            continue
        polygon = orient(polygon, sign=1.0)
        for ring in [polygon.exterior, *polygon.interiors]:
            if Polygon(ring).area > 60:
                yield outline(ring)


def whole(point):
    return round(float(point[0])), round(float(point[1]))


def pen_out(contours, pen):
    for start, steps in contours:
        last = whole(start)
        pen.moveTo(last)
        for index, (kind, *points) in enumerate(steps, 1):
            points = [whole(p) for p in points]
            if kind == "line" and index < len(steps):
                (x0, y0), (x1, y1) = last, points[0]
                points[0] = (x0 if abs(x1 - x0) == 1 and abs(y1 - y0) > 40 else x1, y0 if abs(y1 - y0) == 1 and abs(x1 - x0) > 40 else y1)
            last = points[-1]
            pen.lineTo(points[0]) if kind == "line" else pen.curveTo(*points)
        pen.closePath()


def space(shapes, spacer):
    """Side bearings from each letter beside a round and an upright, then kerning from what is left."""
    sides = {char: profiles(shape) for char, shape in shapes.items() if len(char) == 1 and not unicodedata.combining(char)}
    tall = lambda char: char in UPPER or char in DIGITS
    bearing = {}
    for char in sides:
        low = not tall(char)
        ref = ("H", "0") if char in DIGITS else ("n", "o") if low else ("H", "O")
        left, right = sides[char]
        half = {r: spacer.distance(sides[r][1], sides[r][0], not low) / 2 for r in ref}
        before = sum(spacer.distance(sides[r][1], left, not low) - half[r] for r in ref) / 2
        after = sum(spacer.distance(right, sides[r][0], not low) - half[r] for r in ref) / 2
        if char not in LOWER + UPPER + DIGITS:
            before, after = (min(max(v, spacer.tight * 0.75), spacer.tight * 1.5) for v in (before, after))
        if char in DIGITS:
            before, after = before + 8, after + 8
        bearing[char] = (before, after)
    bearing["⁄"] = (-spacer.cap * 0.20,) * 2
    for figure, high in zip(DIGITS, SUPERIORS):
        bearing[figure + ".dnom"] = bearing[high]
    bearing[TICK] = (0, 0)
    pairs = {}
    letters = [c for c in LOWER + UPPER + DIGITS + KERN_SIGNS if c in sides]
    for a in letters:
        for b in letters:
            if a in KERN_SIGNS and b in KERN_SIGNS:
                continue
            both_tall = (tall(a) or a in TALL_LOWER or a in KERN_SIGNS) and (tall(b) or b in TALL_LOWER or b in KERN_SIGNS)
            wanted = spacer.distance(sides[a][1], sides[b][0], both_tall)
            extra = wanted - bearing[a][1] - bearing[b][0]
            extra = max(min(extra * 0.9, extra if extra > 0 else 0), -130)
            # A c whose horns come close to a stem reads as a d.
            if a == "c":
                extra = max(extra, 0) + (34 if b in "bhiklmnprtu" else 12)
            if abs(extra) >= 7:
                pairs[a, b] = round(extra)
    return bearing, pairs


def families(accented, shapes):
    """Accented letters kern like their base, so each base and its children make one class."""
    groups = {c: [c] for c in LOWER + UPPER + DIGITS + KERN_SIGNS if c in shapes}
    for char, (base, *_) in accented.items():
        if char not in CARON_TICKS:
            groups[{"ı": "i", "ȷ": "j"}.get(base, base)].append(char)
    return groups


def clashes(groups, pairs, placed, advance, least):
    """Kerning that is right for a bare letter can push an accent into its neighbour: open those pairs up."""
    chars = [(c, base) for base, members in groups.items() for c in members]
    chars += [(c, None) for c in CARON_TICKS if c in placed]
    sides = [profiles(placed[c]) for c, _ in chars]
    lefts = np.array([s[0] for s in sides])
    rights = np.array([np.max([np.roll(s[1], k) for k in range(-2, 3)], axis=0) for s in sides])
    found = {}
    for i, (a, base_a) in enumerate(chars):
        gaps = (advance[a] + lefts - rights[i]).min(axis=1)
        for j, (b, base_b) in enumerate(chars):
            if a in KERN_SIGNS and b in KERN_SIGNS:
                continue
            value = pairs.get((base_a, base_b), 0)
            short = least - gaps[j] - value
            if short > 3:
                found[a, b] = round(value + short)
    return found


def features(pairs, opened, groups, accented, placed, shapes):
    name = glyph_name
    listed = lambda chars: " ".join(name(c) for c in chars)
    firsts, seconds = {a for a, _ in pairs}, {b for _, b in pairs}
    code = ["languagesystem DFLT dflt;", "languagesystem latn dflt;", "languagesystem latn ROM;", "languagesystem latn MOL;"]
    label = {base: name(base).replace(".", "_") for base in groups}
    code += [f"@first_{label[c]} = [{listed(groups[c])}];" for c in groups if c in firsts]
    code += [f"@second_{label[c]} = [{listed(groups[c])}];" for c in groups if c in seconds]

    singles = [m for m in shapes if len(m) == 1 and unicodedata.combining(m)]
    above = [m for m in singles if m not in BELOW and m != HORN]
    marks = singles + STACKS
    for mark in marks:
        if mark == HORN:
            code.append(f"markClass {name(mark)} <anchor 0 0> @HORN;")
        elif mark in BELOW:
            code.append(f"markClass {name(mark)} <anchor 0 {26 if mark == COMMA else 0}> @BELOW;")
        else:
            code.append(f"markClass {name(mark)} <anchor 0 0> @ABOVE;")
    bases = [c for c in LOWER + UPPER if c in shapes] + [c for c in accented if c not in CARON_TICKS]
    plain = {"ơ": "o", "Ơ": "O", "ư": "u", "Ư": "U"}
    to_base, to_mark = [], []
    for char in [*bases, "◌"]:
        root = accented[char][0] if char in accented else char
        body = translate(shapes[plain.get(root, root)], placed[char].bounds[0] - shapes[root].bounds[0])
        if char in accented:
            body = translate(shapes[plain.get(root, root)], accented[char][3])
        (x, top), (low, _) = anchors(root, body)
        top = placed[char].bounds[3] + ABOVE_GAP if char in accented and placed[char].bounds[3] > top else top
        side = body.bounds[2] if root in "oOuU◌" else x
        to_base.append(f"  pos base {name(char)} <anchor {round(x)} {round(top)}> mark @ABOVE <anchor {round(low)} 0> mark @BELOW <anchor {round(side)} {round(body.bounds[3])}> mark @HORN;")
    for mark in marks:
        _, y0, _, y1 = shapes[mark].bounds
        if mark in BELOW:
            to_mark.append(f"  pos mark {name(mark)} <anchor 0 {round(y0 - 20)}> mark @BELOW;")
        elif mark != HORN:
            to_mark.append(f"  pos mark {name(mark)} <anchor 0 {round(y1 + 24)}> mark @ABOVE;")

    high = listed(above)
    low_marks = listed(BELOW)
    code += ["feature ccmp {", "  lookup dotless {"]
    for dotted, bare in DOTLESS.items():
        code += [f"    sub {name(dotted)}' [{high}] by {name(bare)};", f"    sub {name(dotted)}' [{low_marks}] [{high}] by {name(bare)};"]
    code += ["  } dotless;", "  lookup stacks {"]
    code += [f"    sub {name(s[0])} {name(s[1])} by {name(s)};" for s in STACKS]
    code += [f"    sub {name(b)} {name(HORN)} by {name(h)};" for h, b in plain.items()]
    code += ["  } stacks;", "} ccmp;"]
    code += ["feature locl {"]
    for language in ("ROM", "MOL"):
        code += [f"  script latn; language {language};", *(f"  sub {name(a)} by {name(b)};" for a, b in zip("ŞşŢţ", "ȘșȚț"))]
    code += ["} locl;"]
    figures, high_f, low_f = listed(DIGITS), listed(SUPERIORS), listed(INFERIORS)
    under = listed(d + ".dnom" for d in DIGITS)
    code += [f"feature sups {{ sub [{figures}] by [{high_f}]; }} sups;", f"feature subs {{ sub [{figures}] by [{low_f}]; }} subs;",
             f"feature sinf {{ sub [{figures}] by [{low_f}]; }} sinf;", f"feature numr {{ sub [{figures}] by [{high_f}]; }} numr;",
             f"feature dnom {{ sub [{figures}] by [{under}]; }} dnom;",
             "feature frac {", f"  lookup raise {{ sub slash by fraction; sub [{figures}] by [{high_f}]; }} raise;",
             f"  lookup lower {{ sub [fraction {under}] [{high_f}]' by [{under}]; }} lower;", "} frac;",
             f"feature ordn {{ sub [{figures}] [a A]' by ordfeminine; sub [{figures}] [o O]' by ordmasculine; }} ordn;",
             f"feature tnum {{ sub [{figures}] by [{listed(d + '.tnum' for d in DIGITS)}]; }} tnum;"]
    code += ["feature kern {"]
    rows = {}
    for (a, b), value in opened.items():
        rows.setdefault((a, value), []).append(b)
    code += [f"  enum pos {name(a)} [{listed(chars)}] {value};" for (a, value), chars in rows.items()]
    code += [f"  pos @first_{label[a]} @second_{label[b]} {value};" for (a, b), value in pairs.items()]
    code += ["} kern;", "feature mark {", *to_base, "} mark;", "feature mkmk {", *to_mark, "} mkmk;"]
    every_base = listed(c for c in placed if c not in marks)
    code += [f"table GDEF {{ GlyphClassDef [{every_base}], , [{listed(marks)}], ; }} GDEF;"]
    return "\n".join(code) + "\n"


def build(name):
    spec = CUTS[name]
    cut = spec["cut"]
    shapes = draw(cut)
    tick = scale(shapes["’"], 0.88, 0.92, origin=(0, 0))
    shapes[TICK] = translate(tick, -tick.bounds[0])
    for figure in DIGITS:
        shapes[figure + ".dnom"] = shapes.pop(figure + "low")
    stack_marks(shapes)
    accented = compose(shapes)
    spacer = Spacer(**spec["spacer"], x_height=cut.x, cap=cut.cap)
    bearing, pairs = space(shapes, spacer)

    placed, advance, parts = {}, {}, {}
    for char, shape in shapes.items():
        if unicodedata.combining(char[0]) and char != TICK:
            placed[char], advance[char] = shape, 0
            continue
        before, after = bearing[char]
        shift = round(before - shape.bounds[0])
        placed[char] = translate(shape, shift)
        advance[char] = round(shape.bounds[2] + before - shape.bounds[0] + after)
    placed["≈"], advance["≈"] = translate(placed["≈"], round((advance["="] - advance["≈"]) / 2)), advance["="]
    for char, (base, marks, joined) in list(accented.items()):
        body, (before, after) = shapes[base], bearing[base]
        shift = before - body.bounds[0]
        letter = merge(joined if joined is not None else body, *[translate(shapes[m], x, y) for m, x, y in marks])
        advance[char] = advance[base]
        if char in CARON_TICKS:
            advance[char] = round(max(body.bounds[2], letter.bounds[2] - 30) + shift + after)
        elif base in "ıȷl":
            room = [max(0, 14 - letter.bounds[0] - shift), max(0, letter.bounds[2] + shift + 14 - advance[base])]
            shift += room[0]
            advance[char] = round(advance[base] + sum(room))
        shift = round(shift)
        placed[char] = translate(letter, shift)
        parts[char] = (base, round(shift - round(before - body.bounds[0])), [(m, round(x + shift), round(y)) for m, x, y in marks], joined)
        accented[char] = (base, marks, joined, shift)
    figure = max(advance[c] for c in DIGITS if c != "1")
    for char in DIGITS:
        placed[char + ".tnum"], advance[char + ".tnum"] = translate(placed[char], round((figure - advance[char]) / 2)), figure
    groups = families(accented, shapes)
    opened = clashes(groups, pairs, placed, advance, spacer.tight * 0.55)

    family = f"Moonful {name}"
    stem = f"Moonful{name}-Regular"
    ufo = Font()
    info = ufo.info
    info.familyName, info.styleName, info.unitsPerEm = family, "Regular", 1000
    info.styleMapFamilyName, info.styleMapStyleName = family, "regular"
    info.postscriptFontName, info.postscriptFullName = stem, f"{family} Regular"
    info.ascender, info.descender, info.capHeight, info.xHeight = ASCENT, -DESCENT, round(cut.cap), round(cut.x)
    info.copyright = (ROOT / "OFL.txt").read_text().splitlines()[0]
    info.versionMajor, info.versionMinor = (int(v) for v in FONT_VERSION.split("."))
    info.openTypeNameVersion = f"Version {FONT_VERSION}"
    info.openTypeNameUniqueID = f"{FONT_VERSION};CHAO;{stem}"
    info.openTypeNameDesigner, info.openTypeNameDesignerURL = "Shravanpuri Goswami", "https://github.com/shravanngoswamii"
    info.openTypeNameManufacturer, info.openTypeNameManufacturerURL = "Chaosmos Studio", "https://chaosmos.studio"
    info.openTypeNameLicense = ("This Font Software is licensed under the SIL Open Font License, Version 1.1. "
                                "This license is available with a FAQ at: https://openfontlicense.org")
    info.openTypeNameLicenseURL = "https://openfontlicense.org"
    info.openTypeOS2VendorID, info.openTypeOS2WeightClass, info.openTypeOS2WidthClass = "CHAO", 400, 5
    info.openTypeOS2Type, info.openTypeOS2Selection = [], [7]
    info.openTypeOS2TypoAscender, info.openTypeOS2TypoDescender, info.openTypeOS2TypoLineGap = ASCENT, -DESCENT, 0
    info.openTypeHheaAscender, info.openTypeHheaDescender, info.openTypeHheaLineGap = ASCENT, -DESCENT, 0
    info.openTypeOS2WinAscent = max(ASCENT, int(max(s.bounds[3] for s in placed.values())) + 4)
    info.openTypeOS2WinDescent = max(DESCENT, int(-min(s.bounds[1] for s in placed.values())) + 4)
    info.postscriptUnderlinePosition, info.postscriptUnderlineThickness = -110, round(cut.bar * 0.7)
    info.openTypeHeadCreated = "2027/01/01 00:00:00"

    frame = box(60, 0, 440, cut.cap).difference(box(110, 50, 390, cut.cap - 50))
    order = [".notdef"]
    glyph = ufo.newGlyph(".notdef")
    glyph.width = 500
    pen_out(outlines(frame.buffer(-4).buffer(4)), glyph.getPen())
    for blank, part in BLANKS.items():
        glyph = ufo.newGlyph(glyph_name(blank))
        glyph.width, glyph.unicodes = round(spec["space"] * part), [ord(blank)]
        order.append(glyph.name)
    for char in sorted(placed, key=lambda c: (len(c), c)):
        glyph = ufo.newGlyph(glyph_name(char))
        glyph.width = advance[char]
        if len(char) == 1:
            glyph.unicodes = [ord(char)]
        order.append(glyph.name)
        pen = glyph.getPen()
        if char in parts and parts[char][3] is None:
            base, slide, marks, _ = parts[char]
            pen.addComponent(glyph_name(base), (1, 0, 0, 1, slide, 0))
            for mark, x, y in marks:
                pen.addComponent(glyph_name(mark), (1, 0, 0, 1, x, y))
        elif char.endswith(".tnum"):
            pen.addComponent(glyph_name(char[0]), (1, 0, 0, 1, round((figure - advance[char[0]]) / 2), 0))
        else:
            pen_out(outlines(placed[char]), pen)
    ufo.lib["public.glyphOrder"] = order
    ufo.features.text = features(pairs, opened, groups, accented, placed, shapes)
    path = ROOT / "sources" / "ufo" / f"{stem}.ufo"
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ufo.save(path)

    font = compileTTF(Font.open(path), removeOverlaps=False, cubicConversionError=0.0006, useProductionNames=False)
    finish(font, cut)
    target = ROOT / "fonts" / "ttf" / f"{stem}.ttf"
    web = ROOT / "fonts" / "webfonts" / f"{stem}.woff2"
    for folder in (target.parent, web.parent):
        folder.mkdir(parents=True, exist_ok=True)
    font.save(target)
    woff2.compress(str(target), str(web))
    print(f"{family}: {len(font.getBestCmap())} characters, {len(pairs)} kerning pairs and {len(opened)} for accents, "
          f"{target.stat().st_size // 1024} KB, {web.stat().st_size // 1024} KB for the web")


def finish(font, cut):
    """Smooth drawing at every size, the language tags and the weight that font menus read."""
    gasp = newTable("gasp")
    gasp.gaspRange = {65535: 0x000F}
    font["gasp"] = gasp
    prep = newTable("prep")
    prep.program = Program()
    prep.program.fromAssembly(["PUSHW[]", "511", "SCANCTRL[]", "PUSHB[]", "4", "SCANTYPE[]"])
    font["prep"] = prep
    meta = newTable("meta")
    meta.data = {"dlng": "Latn", "slng": "Latn"}
    font["meta"] = meta
    buildStatTable(font, [{"tag": "wght", "name": "Weight", "values": [{"value": 400, "name": "Regular", "flags": 0x2}]}], macNames=False)
    font["name"].removeNames(platformID=1)
    font["head"].flags |= 1 << 3
    font["head"].modified = font["head"].created
    font.recalcTimestamp = False


if __name__ == "__main__":
    with Pool() as pool:
        pool.map(build, sys.argv[1:] or CUTS)
