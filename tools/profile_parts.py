import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tools" / "parts_src"
ICONS = SRC / "icons"
FONTS = SRC / "fonts"
OUT = ROOT / "assets" / "parts"

SERIF = FONTS / "InstrumentSerif-Regular.ttf"
SERIF_ITALIC = FONTS / "InstrumentSerif-Italic.ttf"
SANS = FONTS / "InstrumentSans[wdth,wght].ttf"
FACES = {
    "serif": (SERIF, None),
    "italic": (SERIF_ITALIC, None),
    "sans": (SANS, 500),
    "sans_bold": (SANS, 600),
}
USE_TYPO_METRICS = 1 << 7
PAIR_POS = 2
EXTENSION = 9

THEMES = {
    "dark": {
        "card": "#101217",
        "edge": "#22242d",
        "pill_edge": "#262832",
        "rule": "#1b1d24",
        "ink": "#ece6da",
        "text": "#e9e4da",
        "row": "#cfcbc3",
        "dim": "#7d8190",
        "accent": "#f0b46c",
        "ring": "#ffffff",
        "ring_opacity": 0.14,
    },
    "light": {
        "card": "#f6f8fa",
        "edge": "#d1d9e0",
        "pill_edge": "#d1d9e0",
        "rule": "#e3e8ed",
        "ink": "#1f2328",
        "text": "#1f2328",
        "row": "#31373d",
        "dim": "#59636e",
        "accent": "#9a5b13",
        "ring": "#000000",
        "ring_opacity": 0.12,
    },
}

BORDER = 1
CARD_R = 14

PILL_H = 46
PILL_PAD_L = 16
PILL_PAD_R = 20
PILL_ICON = 18
PILL_GAP = 10
PILL_SIZE = 15
CAPSULES = (
    ("telegram", "telegram", "Telegram", "@veemp"),
    ("linkedin", "linkedin", "LinkedIn", "robertpold"),
    ("instagram", "instagram", "Instagram", "@ohveemp"),
)

TITLE_SIZE = 38
TITLE_PAD = 2
TITLES = (
    ("languages", "Languages"),
    ("stack", "What I build with"),
)

LANG_W = 206
LANG_H = 108
LANG_PAD = 18
LANG_NAME_SIZE = 34
LANG_LEVEL_GAP = 16
LANG_LEVEL_SIZE = 13
LANG_LEVEL_SPACE = 8
FLAG_W = 24
FLAG_H = 16
FLAG_R = 3
FLAG_TOP = 20
LANGUAGES = (
    ("english", "English", "B2", "Upper intermediate", "gb"),
    ("russian", "Russian", "Native", "", "ru"),
    ("estonian", "Estonian", "B2", "Upper intermediate", "ee"),
    ("spanish", "Spanish", "A1", "Beginner", "es"),
)

GROUP_W = 276
GROUP_PAD_T = 16
GROUP_PAD_X = 18
GROUP_PAD_B = 10
GROUP_TITLE_SIZE = 24
GROUP_TITLE_GAP = 8
ROW_H = 32
ROW_ICON = 18
ROW_GAP = 12
ROW_SIZE = 15
GROUPS = (
    ("code", "Code", (
        ("python", "Python"),
        ("typescript", "TypeScript"),
        ("cplusplus", "C++"),
        ("react", "React"),
        ("nextdotjs", "Next.js"),
        ("tailwindcss", "Tailwind CSS"),
    )),
    ("servers", "Servers", (
        ("nodedotjs", "Node.js"),
        ("fastapi", "FastAPI"),
        ("postgresql", "PostgreSQL"),
        ("redis", "Redis"),
        ("docker", "Docker"),
        ("nginx", "Nginx"),
    )),
    ("tools", "Tools", (
        ("linux", "Linux"),
        ("cloudflare", "Cloudflare"),
        ("githubactions", "GitHub Actions"),
        ("vite", "Vite"),
        ("blender", "Blender"),
        ("opencv", "OpenCV"),
    )),
)

GB_CROSS = "M30,15h30v15zv15h-30zh-30v-15zv-15h30z"
FLAGS = {
    "gb": (
        '<clipPath id="gbx"><path d="' + GB_CROSS + '"/></clipPath>'
        '<path d="M0,0v30h60v-30z" fill="#012169"/>'
        '<path d="M0,0L60,30M60,0L0,30" stroke="#fff" stroke-width="6"/>'
        '<path d="M0,0L60,30M60,0L0,30" clip-path="url(#gbx)" stroke="#C8102E" stroke-width="4"/>'
        '<path d="M30,0v30M0,15h60" stroke="#fff" stroke-width="10"/>'
        '<path d="M30,0v30M0,15h60" stroke="#C8102E" stroke-width="6"/>'
    ),
    "ru": (("#ffffff", 1), ("#0039a6", 1), ("#d52b1e", 1)),
    "ee": (("#0072ce", 1), ("#000000", 1), ("#ffffff", 1)),
    "es": (("#aa151b", 1), ("#f1bf00", 2), ("#aa151b", 1)),
}
FLAG_VIEW_W = 60
FLAG_VIEW_H = 30


def num(value):
    value = round(value, 2)
    return f"{value:g}" if value else "0"


class Face:
    def __init__(self, path, weight=None):
        font = TTFont(path)
        if "fvar" in font:
            font = instancer.instantiateVariableFont(font, {"wght": weight, "wdth": 100})
        self.glyphs = font.getGlyphSet()
        self.cmap = font.getBestCmap()
        self.advances = {name: metric[0] for name, metric in font["hmtx"].metrics.items()}
        self.upm = font["head"].unitsPerEm
        os2 = font["OS/2"]
        if os2.fsSelection & USE_TYPO_METRICS:
            self.ascent, self.descent, self.line_gap = os2.sTypoAscender, -os2.sTypoDescender, os2.sTypoLineGap
        else:
            hhea = font["hhea"]
            self.ascent, self.descent, self.line_gap = hhea.ascent, -hhea.descent, hhea.lineGap
        self.subtables = pair_subtables(font)
        self.kern = lru_cache(maxsize=None)(self._kern)

    def _kern(self, left, right):
        total = 0
        for lookup in self.subtables:
            for sub in lookup:
                value = pair_value(sub, left, right)
                if value is not None:
                    total += value
                    break
        return total

    def glyph(self, char):
        name = self.cmap.get(ord(char))
        if name is None:
            raise ValueError(f"no glyph for {char!r}")
        return name

    def layout(self, value):
        placed = []
        pen = 0
        prev = None
        for char in value:
            name = self.glyph(char)
            if prev is not None:
                pen += self.kern(prev, name)
            placed.append((name, pen))
            pen += self.advances[name]
            prev = name
        return placed, pen

    def width(self, value, size):
        return self.layout(value)[1] * size / self.upm

    def _draw(self, value, x, baseline, size, pen):
        scale = size / self.upm
        placed, _ = self.layout(value)
        for name, offset in placed:
            self.glyphs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, x + offset * scale, baseline)))

    def path(self, value, x, baseline, size):
        pen = SVGPathPen(self.glyphs, ntos=num)
        self._draw(value, x, baseline, size, pen)
        return pen.getCommands()

    def ink(self, value, size):
        pen = BoundsPen(self.glyphs)
        self._draw(value, 0, 0, size, pen)
        return pen.bounds

    def line(self, size):
        return (self.ascent + self.descent + self.line_gap) * size / self.upm

    def baseline(self, top, size, line_height=None):
        content = (self.ascent + self.descent) * size / self.upm
        box = self.line(size) if line_height is None else line_height
        return top + (box - content) / 2 + self.ascent * size / self.upm


def pair_subtables(font):
    if "GPOS" not in font:
        return []
    table = font["GPOS"].table
    indices = set()
    for record in table.FeatureList.FeatureRecord:
        if record.FeatureTag == "kern":
            indices.update(record.Feature.LookupListIndex)
    lookups = []
    for index in sorted(indices):
        lookup = table.LookupList.Lookup[index]
        subs = []
        for sub in lookup.SubTable:
            if lookup.LookupType == EXTENSION:
                if sub.ExtensionLookupType != PAIR_POS:
                    continue
                sub = sub.ExtSubTable
            elif lookup.LookupType != PAIR_POS:
                continue
            sub.coverage_index = {name: i for i, name in enumerate(sub.Coverage.glyphs)}
            subs.append(sub)
        if subs:
            lookups.append(subs)
    return lookups


def x_advance(record):
    return (getattr(record, "XAdvance", 0) or 0) if record is not None else 0


def pair_value(sub, left, right):
    index = sub.coverage_index.get(left)
    if index is None:
        return None
    if sub.Format == 1:
        for record in sub.PairSet[index].PairValueRecord:
            if record.SecondGlyph == right:
                return x_advance(record.Value1)
        return None
    first = sub.ClassDef1.classDefs.get(left, 0)
    second = sub.ClassDef2.classDefs.get(right, 0)
    return x_advance(sub.Class1Record[first].Class2Record[second].Value1)


@lru_cache(maxsize=None)
def face(name):
    path, weight = FACES[name]
    return Face(path, weight)


def svg(w, h, body, label, defs=""):
    safe = escape(label, {'"': "&quot;"})
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{num(w)}" height="{num(h)}" '
        f'viewBox="0 0 {num(w)} {num(h)}" role="img" aria-label="{safe}"><title>{safe}</title>'
        f'{f"<defs>{defs}</defs>" if defs else ""}{body}</svg>\n'
    )


def text(font, value, x, baseline, size, color):
    if not value:
        return ""
    return f'<path d="{font.path(value, x, baseline, size)}" fill="{color}"/>'


def card(w, h, r, fill, edge):
    inset = BORDER / 2
    return (
        f'<rect x="{num(inset)}" y="{num(inset)}" width="{num(w - BORDER)}" height="{num(h - BORDER)}" '
        f'rx="{num(r - inset)}" fill="{fill}" stroke="{edge}" stroke-width="{BORDER}"/>'
    )


def icon_path(slug):
    found = re.findall(r'<path[^>]* d="([^"]+)"', (ICONS / f"{slug}.svg").read_text(encoding="utf-8"))
    if not found:
        raise ValueError(f"no path in icon {slug}")
    return " ".join(found)


def icon(slug, x, y, size, color):
    return (
        f'<path transform="translate({num(x)} {num(y)}) scale({num(size / 24)})" '
        f'd="{icon_path(slug)}" fill="{color}"/>'
    )


def flag(code, x, y, theme):
    spec = FLAGS[code]
    if isinstance(spec, str):
        art = spec
    else:
        total = sum(part for _, part in spec)
        art = ""
        top = 0
        for color, part in spec:
            height = FLAG_VIEW_H * part / total
            art += f'<rect y="{num(top)}" width="{FLAG_VIEW_W}" height="{num(height)}" fill="{color}"/>'
            top += height
    inset = BORDER / 2
    return (
        f'<clipPath id="flag"><rect x="{num(x)}" y="{num(y)}" width="{FLAG_W}" height="{FLAG_H}" rx="{FLAG_R}"/></clipPath>'
        f'<g clip-path="url(#flag)"><svg x="{num(x)}" y="{num(y)}" width="{FLAG_W}" height="{FLAG_H}" '
        f'viewBox="0 0 {FLAG_VIEW_W} {FLAG_VIEW_H}" preserveAspectRatio="xMidYMid slice">{art}</svg></g>'
        f'<rect x="{num(x + inset)}" y="{num(y + inset)}" width="{FLAG_W - BORDER}" height="{FLAG_H - BORDER}" '
        f'rx="{num(FLAG_R - inset)}" fill="none" stroke="{theme["ring"]}" stroke-opacity="{theme["ring_opacity"]}" '
        f'stroke-width="{BORDER}"/>'
    )


def capsule_width(name, handle):
    return (
        BORDER + PILL_PAD_L + PILL_ICON + PILL_GAP
        + face("sans_bold").width(name, PILL_SIZE) + PILL_GAP
        + face("sans").width(handle, PILL_SIZE) + PILL_PAD_R + BORDER
    )


def capsule(slug, name, handle, theme):
    w = math.ceil(capsule_width(name, handle))
    sans, bold = face("sans"), face("sans_bold")
    mid = PILL_H / 2
    baseline = sans.baseline(mid - sans.line(PILL_SIZE) / 2, PILL_SIZE)
    x = BORDER + PILL_PAD_L
    body = card(w, PILL_H, PILL_H / 2, theme["card"], theme["pill_edge"])
    body += icon(slug, x, mid - PILL_ICON / 2, PILL_ICON, theme["text"])
    x += PILL_ICON + PILL_GAP
    body += text(bold, name, x, baseline, PILL_SIZE, theme["text"])
    x += bold.width(name, PILL_SIZE) + PILL_GAP
    body += text(sans, handle, x, baseline, PILL_SIZE, theme["dim"])
    return svg(w, PILL_H, body, f"{name} {handle}")


def title(label, theme):
    font = face("italic")
    x_min, _, x_max, _ = font.ink(label, TITLE_SIZE)
    shift = TITLE_PAD - min(0, x_min)
    w = math.ceil(max(font.width(label, TITLE_SIZE), x_max) + shift + TITLE_PAD)
    h = math.ceil((font.ascent + font.descent) * TITLE_SIZE / font.upm)
    baseline = font.ascent * TITLE_SIZE / font.upm
    return svg(w, h, text(font, label, shift, baseline, TITLE_SIZE, theme["ink"]), label)


def language(name, level, note, code, theme):
    serif, sans, bold = face("serif"), face("sans"), face("sans_bold")
    left = top = BORDER + LANG_PAD
    inner = LANG_W - 2 * (BORDER + LANG_PAD)
    level_w = bold.width(level, LANG_LEVEL_SIZE)
    if serif.width(name, LANG_NAME_SIZE) > inner - FLAG_W - LANG_LEVEL_SPACE:
        raise ValueError(f"language name {name!r} runs into the flag")
    if level_w + LANG_LEVEL_SPACE + sans.width(note, LANG_LEVEL_SIZE) > inner:
        raise ValueError(f"level line for {name!r} is too long")
    body = card(LANG_W, LANG_H, CARD_R, theme["card"], theme["edge"])
    body += text(serif, name, left, serif.baseline(top, LANG_NAME_SIZE, LANG_NAME_SIZE), LANG_NAME_SIZE, theme["ink"])
    level_top = top + LANG_NAME_SIZE + LANG_LEVEL_GAP
    baseline = sans.baseline(level_top, LANG_LEVEL_SIZE)
    body += text(bold, level, left, baseline, LANG_LEVEL_SIZE, theme["accent"])
    body += text(sans, note, left + level_w + LANG_LEVEL_SPACE, baseline, LANG_LEVEL_SIZE, theme["dim"])
    body += flag(code, LANG_W - BORDER - LANG_PAD - FLAG_W, BORDER + FLAG_TOP, theme)
    label = f"{name}, {level}" + (f", {note.lower()}" if note else "")
    return svg(LANG_W, LANG_H, body, label)


def group_height():
    return math.ceil(
        BORDER + GROUP_PAD_T + face("italic").line(GROUP_TITLE_SIZE) + GROUP_TITLE_GAP
        + len(GROUPS[0][2]) * ROW_H + GROUP_PAD_B + BORDER
    )


def group(label, items, theme):
    italic, sans = face("italic"), face("sans")
    x = BORDER + GROUP_PAD_X
    inner = GROUP_W - 2 * x
    top = BORDER + GROUP_PAD_T
    h = group_height()
    body = card(GROUP_W, h, CARD_R, theme["card"], theme["edge"])
    body += text(italic, label, x, italic.baseline(top, GROUP_TITLE_SIZE), GROUP_TITLE_SIZE, theme["ink"])
    row_top = top + italic.line(GROUP_TITLE_SIZE) + GROUP_TITLE_GAP
    for slug, name in items:
        if ROW_ICON + ROW_GAP + sans.width(name, ROW_SIZE) > inner:
            raise ValueError(f"stack row {name!r} is too long")
        body += f'<rect x="{num(x)}" y="{num(row_top)}" width="{num(inner)}" height="{BORDER}" fill="{theme["rule"]}"/>'
        mid = row_top + BORDER + (ROW_H - BORDER) / 2
        body += icon(slug, x, mid - ROW_ICON / 2, ROW_ICON, theme["text"])
        baseline = sans.baseline(mid - sans.line(ROW_SIZE) / 2, ROW_SIZE)
        body += text(sans, name, x + ROW_ICON + ROW_GAP, baseline, ROW_SIZE, theme["row"])
        row_top += ROW_H
    names = ", ".join(name for _, name in items)
    return svg(GROUP_W, h, body, f"{label}: {names}")


def parts():
    files = {}
    for theme_name, theme in THEMES.items():
        suffix = "" if theme_name == "dark" else f"_{theme_name}"
        for file, slug, name, handle in CAPSULES:
            files[f"capsule_{file}{suffix}.svg"] = capsule(slug, name, handle, theme)
        for file, label in TITLES:
            files[f"title_{file}{suffix}.svg"] = title(label, theme)
        for file, name, level, note, code in LANGUAGES:
            files[f"lang_{file}{suffix}.svg"] = language(name, level, note, code, theme)
        for file, label, items in GROUPS:
            files[f"stack_{file}{suffix}.svg"] = group(label, items, theme)
    return files


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    files = parts()
    for path in out.iterdir():
        if path.is_file() and path.name not in files:
            path.unlink()
    for name, content in files.items():
        (out / name).write_text(content, encoding="utf-8")
    return sorted(files)


def main():
    names = build()
    print(f"{len(names)} files in {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
