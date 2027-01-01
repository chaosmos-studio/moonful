"""Draw the specimen pictures from the built fonts."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "specimens"
VIOLET, GOLD, WHITE, INK, LILAC, PAPER = (90, 72, 220), (255, 210, 63), (255, 255, 255), (27, 23, 32), (196, 188, 255), (246, 245, 251)
ROWS = ("ABCDEFGHIJKLM", "NOPQRSTUVWXYZ", "abcdefghijklm", "nopqrstuvwxyz", "0123456789!?&", "$€£¥₹₩₫₱₺₿%#@",
        "ÀÉÎÕÜÅÆŒØÞĐŁẞ", "ąçěğķńőşțůýžß", "ẤẰỂỖỢỮỴắặệổựỹ", "½¾⅔±×÷≈≠≤≥∞√π", "←↑→↓↗↔★♥✓●◆▲■")
LANGUAGES = (("English", "Calm, clever games"), ("Français", "Où est ma bille préférée ?"), ("Deutsch", "Große Kugeln rollen weiß"),
             ("Español", "¿Jugamos a las canicas, niño?"), ("Polski", "Źdźbło, łódź, gęś i mąż"), ("Čeština", "Příliš žluťoučký kůň"),
             ("Magyar", "Árvíztűrő tükörfúrógép"), ("Türkçe", "Işığı gören çocuk güldü"), ("Română", "Știință și țară"),
             ("Íslenska", "Það er æði, bróðir"), ("Tiếng Việt", "Trẻ con chơi bắn bi giữa ngõ"))


def font(name, size):
    return ImageFont.truetype(ROOT / "fonts" / "ttf" / f"Moonful{name}-Regular.ttf", size, layout_engine=ImageFont.Layout.RAQM)


def fitted(name, text, width):
    return font(name, int(1000 * width / font(name, 1000).getlength(text)))


def page(width, height, colour):
    canvas = Image.new("RGB", (width, height), colour)
    return canvas, ImageDraw.Draw(canvas)


def wordmark():
    canvas, draw = page(1400, 420, VIOLET)
    draw.text((100, 318), "Moonful", font=fitted("Display", "Moonful", 1200), fill=WHITE, anchor="ls")
    canvas.save(OUTPUT / "wordmark.png", optimize=True)


def preview():
    canvas, draw = page(1400, 1180, VIOLET)
    draw.text((80, 320), "chaosmos", font=fitted("Display", "chaosmos", 1240), fill=WHITE, anchor="ls")
    draw.text((84, 380), "Calm, clever games.", font=font("Display", 96), fill=GOLD)
    draw.text((84, 510), "0123456789 & ?", font=font("Display", 96), fill=WHITE)
    draw.text((84, 690), "Moonful Text", font=font("Text", 30), fill=LILAC)
    draw.text((84, 734), "Games   Fonts   Blog   About   Support", font=font("Text", 50), fill=WHITE)
    draw.text((84, 812), "Get it on Google Play.  12 November 2026, 3:07, ₹199", font=font("Text", 34), fill=WHITE)
    draw.text((84, 930), "Moonful Marble", font=font("Text", 30), fill=LILAC)
    draw.text((84, 966), "chaosmos", font=font("Marble", 130), fill=GOLD)
    canvas.save(OUTPUT / "preview.png", optimize=True)


def glyphs(name):
    canvas, draw = page(1600, 1480, PAPER)
    draw.text((72, 26), f"Moonful {name}", font=font("Display", 44), fill=VIOLET)
    face = font(name, 72)
    for row_index, row in enumerate(ROWS):
        for column, char in enumerate(row):
            draw.text((68 + column * 113 + 52 - face.getlength(char) / 2, 104 + row_index * 122 + 14), char, font=face, fill=INK)
    canvas.save(OUTPUT / f"glyphs-{name.lower()}.png", optimize=True)


def languages():
    canvas, draw = page(1400, 60 + len(LANGUAGES) * 104, PAPER)
    for index, (language, line) in enumerate(LANGUAGES):
        y = 34 + index * 104
        draw.text((72, y + 32), language, font=font("Text", 32), fill=(120, 112, 140))
        size = min(68, int(1000 * 1030 / font("Display", 1000).getlength(line)))
        draw.text((300, y), line, font=font("Display", size), fill=VIOLET if index % 2 else INK)
    canvas.save(OUTPUT / "languages.png", optimize=True)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    wordmark()
    preview()
    for cut in ("Display", "Text", "Marble"):
        glyphs(cut)
    languages()
