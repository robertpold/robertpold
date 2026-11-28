import colorsys
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pixkit import CORNER_STEPS, RAMPS

W, H = 240, 120
SCALE = 4
FRAMES = 48
DELAY_MS = 90
RGB_HUES = 12
DITHER_SHARP = 3.0

for i in range(RGB_HUES):
    dim = colorsys.hsv_to_rgb(i / RGB_HUES, 0.85, 0.42)
    full = colorsys.hsv_to_rgb(i / RGB_HUES, 0.7, 1.0)
    RAMPS[f"rgb{i}"] = " ".join("%02x%02x%02x" % tuple(round(v * 255) for v in c) for c in (dim, full))

EMISSIVE = ("sky", "skyw", "city", "roof", "snow", "lit", "fb", "fk", "fw", "scr", "c_", "rgb", "bulb", "chamber")

NAMES = list(RAMPS)
MI = {n: i for i, n in enumerate(NAMES)}
_ramps = [[tuple(int(h[k:k + 2], 16) for k in (0, 2, 4)) for h in RAMPS[n].split()] for n in NAMES]
LENS = np.array([len(r) for r in _ramps])
LUT = np.zeros((len(NAMES), LENS.max(), 3), np.uint8)
for i, r in enumerate(_ramps):
    for j in range(LENS.max()):
        LUT[i, j] = r[min(j, len(r) - 1)]
EMISSIVE_IDS = np.array([MI[n] for n in NAMES if n.startswith(EMISSIVE)])

YY, XX = np.mgrid[0:H, 0:W]
B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
BAYER = (np.tile(B4, (H // 4 + 1, W // 4 + 1))[:H, :W] + 0.5) / 16


def sharp(f):
    return np.clip((f - 0.5) * DITHER_SHARP + 0.5, 0, 1)


def radial(cx, cy, rx, ry):
    d = np.sqrt(((XX - cx) / rx) ** 2 + ((YY - cy) / ry) ** 2)
    return np.clip(1 - d, 0, 1)


def ellipse(cx, cy, rx, ry):
    return ((XX - cx) / rx) ** 2 + ((YY - cy) / ry) ** 2 <= 1


def poly(pts):
    im = Image.new("1", (W, H), 0)
    ImageDraw.Draw(im).polygon(pts, fill=1)
    return np.array(im, bool)


class Canvas:
    def __init__(self):
        self.m = np.full((H, W), MI["wall"], np.int16)
        self.l = np.zeros((H, W), np.float32)
        self.clip = (0, 0, W, H)

    def inside(self, x, y):
        x0, y0, x1, y1 = self.clip
        return x0 <= x < x1 and y0 <= y < y1

    def put(self, x, y, mat, lv):
        x, y = int(x), int(y)
        if self.inside(x, y):
            self.m[y, x] = MI[mat]
            self.l[y, x] = lv

    def rect(self, x, y, w, h, mat, lv):
        cx0, cy0, cx1, cy1 = self.clip
        x0, y0, x1, y1 = max(x, cx0), max(y, cy0), min(x + w, cx1), min(y + h, cy1)
        if x1 > x0 and y1 > y0:
            self.m[y0:y1, x0:x1] = MI[mat]
            self.l[y0:y1, x0:x1] = lv

    def fill(self, msk, mat, lv):
        cx0, cy0, cx1, cy1 = self.clip
        box = (XX >= cx0) & (XX < cx1) & (YY >= cy0) & (YY < cy1)
        sel = msk & box
        self.m[sel] = MI[mat]
        self.l[sel] = lv if np.isscalar(lv) else lv[sel]

    def spr(self, x, y, rows, key):
        for j, row in enumerate(rows):
            for i, ch in enumerate(row):
                if ch in key:
                    self.put(x + i, y + j, *key[ch])

    def line(self, x0, y0, x1, y1, mat, lv):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for k in range(n + 1):
            self.put(round(x0 + (x1 - x0) * k / n), round(y0 + (y1 - y0) * k / n), mat, lv)

    def of(self, mats):
        return np.isin(self.m, [MI[n] for n in mats])

    def add(self, amount, mats, boost=1.0):
        sel = self.of(mats)
        self.l[sel] += (amount * boost)[sel] if not np.isscalar(amount) else amount * boost

    def tint(self, amount, mapping):
        for src, dst in mapping.items():
            sel = (self.m == MI[src]) & (BAYER < sharp(amount))
            self.m[sel] = MI[dst]

    def shade(self):
        base = np.floor(self.l)
        lv = (base + (BAYER < sharp(self.l - base))).astype(np.int32)
        lv = np.clip(lv, 0, LENS[self.m] - 1)
        return LUT[self.m, lv]


def tri(t, period):
    u = (t % period) / period
    return 1 - abs(2 * u - 1)


def room_shell(c):
    c.rect(0, 0, W, 89, "wall", 2)
    c.rect(0, 89, W, 3, "frame", 1)
    c.rect(0, 89, W, 1, "frame", 2)
    c.rect(0, 92, W, 28, "floor", 2)
    for y in (95, 99, 104, 110, 117):
        c.rect(0, y, W, 1, "floor", 1)
    bands = [(92, 95), (96, 99), (100, 104), (105, 110), (111, 117), (118, 120)]
    for k, (a, b) in enumerate(bands):
        step = 26 + k * 6
        for x in range((k * 11) % step, W, step):
            c.rect(x, a, 1, b - a, "floor", 1)


def poster(c):
    c.rect(212, 8, 22, 28, "metal", 1)
    c.rect(212, 8, 22, 1, "metal", 3)
    c.rect(214, 10, 18, 24, "paper", 2)
    c.fill(ellipse(222.5, 17, 3.6, 3.6), "orange", 3)
    c.fill(poly([(214, 33), (214, 25), (219, 22), (225, 26), (231, 23), (231, 33)]), "curtain", 2)
    c.fill(poly([(214, 33), (214, 29), (222, 26), (231, 30), (231, 33)]), "curtain", 1)


def shelf(c):
    c.rect(148, 24, 60, 2, "desk", 3)
    c.rect(148, 24, 60, 1, "desk", 5)
    c.rect(148, 26, 60, 1, "wall", 1)
    c.rect(154, 26, 2, 3, "metal", 3)
    c.rect(200, 26, 2, 3, "metal", 3)
    x = 151
    for w, h, mat, lv in ((2, 10, "rug", 4), (2, 11, "curtain", 4), (3, 9, "orange", 2), (2, 12, "frame", 4), (2, 10, "plant", 4), (2, 8, "rug", 3)):
        c.rect(x, 24 - h, w, h, mat, lv)
        c.rect(x, 24 - h + 2, w, 1, mat, lv + 1)
        c.rect(x + w - 1, 24 - h, 1, h, mat, lv - 1)
        x += w
    c.rect(165, 21, 7, 1, "curtain", 3)
    c.rect(164, 22, 8, 1, "orange", 2)
    c.rect(165, 23, 7, 1, "frame", 4)
    clawd = [
        ".######.",
        ".#k##k#.",
        "########",
        ".######.",
        ".#.##.#.",
    ]
    c.spr(175, 19, clawd, {"#": ("orange", 3), "k": ("chair", 0)})
    c.rect(176, 19, 6, 1, "orange", 4)
    c.rect(192, 19, 6, 5, "frame", 5)
    c.rect(192, 19, 6, 1, "frame", 6)
    c.rect(197, 19, 1, 5, "frame", 4)
    for x, y, lv in ((191, 17, 3), (192, 16, 4), (193, 15, 3), (194, 16, 4), (195, 15, 3), (196, 16, 4), (197, 17, 3), (198, 18, 2), (193, 17, 2), (195, 17, 2), (190, 18, 2)):
        c.put(x, y, "plant", lv)
    for x, y, lv in ((197, 24, 2), (198, 25, 3), (199, 26, 2), (199, 27, 3), (200, 28, 2), (201, 29, 3), (201, 30, 2), (200, 31, 3), (192, 24, 2), (191, 25, 3), (191, 26, 2), (190, 27, 3)):
        c.put(x, y, "plant", lv)


def city_house(c, x, w, top, peak, wall_lv, roof_lv, snow_lv, lit_p, lit_lv, rng, base=64):
    c.rect(x, top, w, base - top + 1, "city", wall_lv)
    half = w / 2
    for i in range(w):
        dist = abs(i - (w - 1) / 2)
        h = math.floor(peak * (1 - dist / half) + 0.5)
        for k in range(1, h + 1):
            c.put(x + i, top - k, "roof" if roof_lv is not None else "city", roof_lv if roof_lv is not None else wall_lv)
        c.put(x + i, top - h, "snow", snow_lv)
    for yy in range(top + 2, base - 1, 2):
        for xx in range(x + 1, x + w - 1, 2):
            if rng.random() < lit_p:
                c.put(xx, yy, "lit", lit_lv)


FRONT_HOUSES = (
    (15, 11, 58, 4, 1, 7), (25, 9, 59, 3, 0, None), (33, 12, 57, 5, 1, 3), (44, 8, 59, 3, 0, None),
    (53, 11, 58, 4, 1, 6), (63, 9, 59, 3, 0, None), (71, 12, 57, 4, 1, 2), (82, 8, 58, 4, 0, None),
)


def snow_house(c, x, w, eave, roof_h, wall_lv, chim, rng):
    c.rect(x, eave, w, 65 - eave, "city", wall_lv)
    if chim is not None:
        c.rect(x + chim, eave - roof_h - 2, 2, 3, "roof", 2)
        c.rect(x + chim, eave - roof_h - 2, 2, 1, "snow", 3)
    for k in range(roof_h):
        ins = roof_h - 1 - k
        c.rect(x + ins, eave - roof_h + k, w - 2 * ins, 1, "snow", 3 if k == 0 else 2)
    c.rect(x, eave - 1, w, 1, "snow", 1)
    c.rect(x, eave, w, 1, "roof", 1)
    for yy in range(eave + 2, 64, 3):
        for xx in range(x + 2, x + w - 1, 3):
            if rng.random() < 0.55:
                c.rect(xx, yy, 1, 2, "lit", 2 if rng.random() < 0.6 else 3)


def cone_tower(c, x, btop, ctop):
    c.rect(x, btop, 6, 64 - btop + 1, "city", 1)
    c.rect(x + 5, btop, 1, 64 - btop + 1, "city", 2)
    n = btop - ctop
    cx = x + 2.5
    for k in range(n):
        hw = 0.5 + (k / max(n - 1, 1)) * 3.5
        for xx in range(math.ceil(cx - hw), math.floor(cx + hw) + 1):
            c.put(xx, ctop + k, "roof", 3 if xx > cx else 1)
    c.put(x + 2, ctop, "snow", 2)
    c.put(x + 3, ctop, "snow", 2)
    for k in (2, 4, 6):
        c.put(x + 1 + k // 2, ctop + k, "snow", 1)
    c.put(x + 2, btop + 3, "lit", 1)
    c.put(x + 3, btop + 3, "lit", 2)


def window(c, t):
    gx0, gy0, gx1, gy1 = 16, 11, 89, 65
    c.rect(14, 9, 77, 56, "frame", 2)
    c.clip = (gx0, gy0, gx1, gy1)
    sky_lv = 1.0 + (YY - gy0) / (gy1 - gy0) * 5.4
    c.fill(np.ones((H, W), bool), "sky", sky_lv.astype(np.float32))
    c.tint(np.clip((YY - 36) / 18, 0, 1), {"sky": "skyw"})
    c.add(radial(77, 19, 12, 12), ["sky", "skyw"], 1.7)
    rng = random.Random(11)
    for i in range(20):
        sx, sy = rng.randint(17, 88), rng.randint(12, 40)
        if abs(sx - 77) < 6 and abs(sy - 19) < 6:
            continue
        if 62 <= sx <= 72 and sy > 10:
            continue
        period = (12, 16, 24)[i % 3]
        on = ((t + i * 5) % period) < period // 2
        c.put(sx, sy, "snow", 3 if on else 1)
    c.fill(ellipse(77, 19, 3.6, 3.6), "snow", 4)
    c.put(76, 18, "snow", 3)
    c.put(78, 20, "snow", 3)
    c.put(75, 20, "snow", 3)

    rng = random.Random(5)
    for x, w, top, peak in ((40, 6, 53, 2), (46, 5, 52, 3), (51, 7, 54, 2), (58, 5, 51, 3), (63, 6, 53, 2), (69, 5, 52, 3), (74, 7, 54, 2), (81, 5, 52, 3), (86, 4, 53, 2)):
        city_house(c, x, w, top, peak, 3, None, 0, 0.15, 0, rng)

    c.fill(poly([(16, 47), (38, 46), (43, 49), (48, 57), (48, 64), (16, 64)]), "city", 2)
    for x in range(16, 40, 2):
        c.put(x, 45, "city", 2)
    c.rect(16, 46, 24, 1, "city", 2)
    for x, w, top, peak in ((17, 5, 44, 2), (28, 5, 43, 2), (37, 4, 44, 2)):
        city_house(c, x, w, top, peak, 2, None, 1, 0.3, 1, rng, base=47)
    c.rect(21, 31, 6, 16, "city", 2)
    c.rect(26, 31, 1, 16, "rim", 0)
    for x in (21, 23, 25):
        c.put(x, 30, "city", 2)
    c.put(23, 35, "lit", 1)
    c.put(24, 39, "lit", 2)
    c.rect(24, 20, 1, 10, "snow", 0)
    stripes = ("fb", "fb", "fk", "fk", "fw", "fw")
    for col in range(7):
        dy = 1 if col > 1 and math.sin(2 * math.pi * t / 12 - col * 0.9) > 0.3 else 0
        for row, mat in enumerate(stripes):
            c.put(25 + col, 20 + row + dy, mat, 0)
    c.rect(33, 37, 3, 9, "city", 2)
    c.rect(32, 36, 5, 1, "city", 2)
    c.rect(33, 34, 3, 2, "city", 2)
    c.rect(34, 31, 1, 3, "city", 2)
    c.put(34, 40, "lit", 1)

    cone_tower(c, 44, 50, 42)
    for x, w, top, peak in ((50, 6, 56, 3), (59, 5, 55, 3), (72, 6, 55, 3), (86, 4, 56, 2)):
        city_house(c, x, w, top, peak, 1, 2, 2, 0.35, 2, rng)
    c.rect(56, 44, 3, 21, "city", 1)
    c.rect(58, 44, 1, 21, "city", 2)
    c.rect(57, 36, 1, 8, "city", 1)
    c.rect(56, 39, 3, 2, "city", 1)
    c.rect(57, 34, 1, 2, "city", 1)
    c.put(57, 47, "lit", 2)
    c.put(57, 51, "lit", 1)
    c.rect(65, 33, 6, 32, "city", 1)
    c.rect(70, 33, 1, 32, "city", 2)
    c.put(66, 36, "city", 0)
    c.put(68, 36, "city", 0)
    c.put(66, 37, "city", 0)
    c.put(68, 37, "city", 0)
    c.put(67, 44, "lit", 1)
    c.put(67, 50, "lit", 2)
    for row in range(13, 33):
        hw = 0.5 + (row - 13) / 19 * 2.6
        cols = range(math.ceil(67.5 - hw), math.floor(67.5 + hw) + 1)
        for xx in cols:
            c.put(xx, row, "city", 0)
        c.put(cols[-1], row, "snow", 0)
    c.put(67, 11, "city", 0)
    c.put(67, 12, "city", 0)
    cone_tower(c, 80, 51, 44)

    for x, w, eave, roof_h, wall_lv, chim in FRONT_HOUSES:
        snow_house(c, x, w, eave, roof_h, wall_lv, chim, rng)

    rng = random.Random(3)
    span = gy1 - gy0
    for i in range(46):
        x0, y0 = rng.uniform(gx0, gx1), rng.uniform(0, span)
        near = rng.random() < 0.4
        k = 2 if near else 1
        m = rng.choice((1, 2))
        amp = rng.choice((1.0, 1.6))
        ph = rng.random()
        y = gy0 + (y0 + t * k * span / FRAMES) % span
        x = gx0 + (x0 - gx0 + amp * math.sin(2 * math.pi * (t * m / FRAMES + ph))) % (gx1 - gx0)
        c.put(x, y, "snow", (3 if rng.random() < 0.5 else 4) if near else (1 if rng.random() < 0.5 else 2))
    for x in range(gx0, gx1):
        h = int(np.clip(1.6 + math.sin(x * 0.37) + 0.8 * math.sin(x * 0.13 + 1), 1, 3))
        for k in range(h):
            c.put(x, 64 - k, "snow", 3 if k == h - 1 else 2)
    c.clip = (0, 0, W, H)

    c.rect(14, 9, 77, 2, "frame", 3)
    c.rect(14, 9, 77, 1, "frame", 4)
    c.rect(14, 9, 2, 56, "frame", 3)
    c.rect(89, 9, 2, 56, "frame", 2)
    c.rect(90, 9, 1, 56, "frame", 1)
    c.rect(51, 11, 2, 54, "frame", 3)
    c.rect(52, 11, 1, 54, "frame", 2)
    c.rect(16, 27, 73, 2, "frame", 3)
    c.rect(16, 28, 73, 1, "frame", 2)
    c.rect(11, 65, 83, 4, "frame", 2)
    c.rect(11, 65, 83, 1, "frame", 5)
    c.rect(11, 68, 83, 1, "frame", 1)
    c.rect(11, 69, 83, 1, "wall", 1)


def curtains(c):
    c.rect(2, 5, 101, 1, "metal", 4)
    c.rect(1, 4, 2, 3, "metal", 5)
    c.rect(102, 4, 2, 3, "metal", 5)
    folds = (1, 2, 3, 2, 1, 2, 3, 3, 2, 1)
    for i, lv in enumerate(folds):
        c.rect(4 + i, 6, 1, 83, "curtain", lv)
        c.rect(91 + i, 6, 1, 83, "curtain", folds[-1 - i])
    for x in range(4, 101, 3):
        c.put(x, 6, "metal", 3)
    c.rect(4, 87, 10, 2, "curtain", 0)
    c.rect(91, 87, 10, 2, "curtain", 0)


def cat(c, t):
    body = [
        "..#.....#....",
        "..##...##....",
        "..#######....",
        ".#########...",
        ".#########...",
        "..#######....",
        ".#########...",
        "###########..",
        "############.",
        "############.",
        "############.",
    ]
    x0, y0 = 70, 54
    c.spr(x0, y0, body, {"#": ("cat", 1)})
    for i in range(13):
        for j, row in enumerate(body):
            if i < len(row) and row[i] == "#":
                c.put(x0 + i, y0 + j, "rim", 1)
                break
    for j, row in enumerate(body):
        first, last = row.find("#"), row.rfind("#")
        c.put(x0 + first, y0 + j, "rim", 0)
        c.put(x0 + last, y0 + j, "rim", 0)
    for x, y in ((81, 64), (82, 64), (83, 65), (84, 66)):
        c.put(x, y, "cat", 1)
    for i in range(7):
        sway = round((i / 6) ** 1.5 * 2.2 * math.sin(2 * math.pi * t / 24 - i * 0.5))
        c.put(84 + sway, 67 + i, "cat", 1)
        c.put(85 + sway, 67 + i, "cat", 2 if i < 6 else 1)


def printer(c, t):
    c.rect(102, 68, 16, 27, "desk", 2)
    c.rect(102, 68, 16, 2, "desk", 4)
    c.rect(102, 68, 16, 1, "desk", 5)
    c.rect(117, 70, 1, 25, "desk", 1)
    for y in (71, 83):
        c.rect(103, y, 14, 11, "desk", 3)
        c.rect(103, y + 10, 14, 1, "desk", 1)
        c.rect(108, y + 4, 4, 1, "metal", 5)
    c.rect(102, 95, 16, 1, "floor", 0)
    x0, y0, x1, y1 = 103, 47, 117, 68
    c.rect(x0, y0, x1 - x0, y1 - y0, "metal", 2)
    c.rect(x0, y0, x1 - x0, 1, "metal", 4)
    c.rect(x1 - 1, y0, 1, y1 - y0, "metal", 1)
    c.rect(x0, y0, 1, y1 - y0, "metal", 3)
    gx0, gy0, gx1, gy1 = 105, 49, 115, 63
    c.rect(gx0, gy0, gx1 - gx0, gy1 - gy0, "chamber", 2)
    c.rect(gx0, gy0, gx1 - gx0, 1, "bulb", 0)
    c.rect(gx0, gy0 + 1, gx1 - gx0, 2, "chamber", 4)
    c.rect(gx0, gy0 + 3, gx1 - gx0, 2, "chamber", 3)
    c.rect(gx0, 53, gx1 - gx0, 1, "metal", 1)
    c.rect(gx0, 60, gx1 - gx0, 2, "metal", 1)
    c.rect(gx0, 60, gx1 - gx0, 1, "metal", 3)
    c.rect(gx0, 62, gx1 - gx0, 1, "chamber", 1)
    c.rect(108, 57, 4, 3, "orange", 3)
    c.rect(108, 57, 4, 1, "orange", 5)
    c.rect(111, 58, 1, 2, "orange", 2)
    c.put(109, 56, "orange", 4)
    hx = gx0 + round(tri(t, 16) * 7)
    c.rect(hx, 52, 3, 3, "metal", 0)
    c.rect(hx, 52, 3, 1, "metal", 4)
    c.put(hx + 1, 55, "orange", 4)
    c.put(gx1 - 1, 50, "metal", 1)
    c.rect(x0 + 2, 64, 3, 2, "scr", 4)
    c.put(x0 + 3, 64, "c_grn", 0)
    c.put(x1 - 3, 65, "c_or", 0)
    c.rect(x0, y1 - 1, x1 - x0, 1, "metal", 1)


def desk(c):
    c.rect(118, 70, 118, 4, "desk", 2)
    c.rect(118, 70, 118, 1, "desk", 4)
    c.rect(118, 73, 118, 1, "desk", 1)
    c.rect(120, 74, 3, 22, "desk", 1)
    c.rect(122, 74, 1, 22, "desk", 2)
    c.rect(231, 74, 3, 22, "desk", 1)
    c.rect(231, 74, 1, 22, "desk", 2)
    c.rect(119, 95, 5, 1, "floor", 0)
    c.rect(230, 95, 5, 1, "floor", 0)


EDITOR = [
    (0, (("c_kw", 3), ("c_fn", 6), ("c_txt", 4))),
    (1, (("c_txt", 3), ("c_kw", 1), ("c_fn", 5), ("c_txt", 3))),
    (1, (("c_kw", 2), ("c_txt", 4), ("c_kw", 2), ("c_txt", 3))),
    (2, (("c_txt", 4), ("c_kw", 1), ("c_str", 8))),
    (2, (("c_kw", 5), ("c_txt", 3))),
    (1, ()),
    (1, (("c_kw", 3), ("c_txt", 2), ("c_kw", 2), ("c_fn", 6))),
    (2, (("c_fn", 4), ("c_txt", 2), ("c_num", 2), ("c_txt", 1))),
    (2, (("c_txt", 3), ("c_kw", 1), ("c_str", 6))),
    (1, (("c_kw", 6), ("c_txt", 5))),
    (0, ()),
    (0, (("c_kw", 3), ("c_fn", 7))),
]

TERMINAL = [
    ("tool", 10), ("out", 8), ("blank", 0), ("tool", 13), ("add", 12), ("add", 9),
    ("del", 7), ("add", 14), ("blank", 0), ("tool", 8), ("out", 11), ("out", 6),
    ("blank", 0), ("text", 15), ("text", 12), ("text", 9), ("blank", 0), ("tool", 11),
    ("add", 10), ("add", 6), ("del", 9), ("blank", 0), ("tool", 9), ("out", 7),
]


def monitor(c, t):
    c.rect(146, 33, 60, 31, "metal", 1)
    c.rect(146, 33, 60, 1, "metal", 2)
    c.rect(173, 64, 6, 5, "metal", 2)
    c.rect(173, 64, 1, 5, "metal", 3)
    c.rect(166, 68, 20, 2, "metal", 2)
    c.rect(166, 68, 20, 1, "metal", 4)
    c.rect(148, 35, 56, 27, "scr", 2)
    c.rect(148, 35, 56, 2, "scr", 0)
    c.rect(155, 35, 12, 2, "scr", 2)
    c.rect(157, 35, 6, 1, "c_txt", 0)
    c.put(165, 35, "c_or", 0)
    c.rect(183, 35, 10, 2, "scr", 1)
    c.rect(185, 35, 5, 1, "c_dim", 0)
    c.rect(148, 37, 6, 24, "scr", 1)
    c.rect(148, 42, 6, 1, "scr", 4)
    for k, y in enumerate(range(38, 54, 2)):
        c.put(149, y, "c_fn" if k % 3 == 0 else "c_dim", 0)
        c.rect(150 + (k % 3 != 0), y, 2 + k % 2, 1, "c_txt" if y == 42 else "c_dim", 0)
    c.rect(154, 37, 1, 24, "scr", 0)
    c.rect(182, 35, 1, 27, "scr", 0)
    for i, (indent, toks) in enumerate(EDITOR):
        y = 38 + i * 2
        c.put(155, y, "c_dim", 0)
        x = 157 + indent * 2
        for mat, n in toks:
            for xx in range(x, min(x + n, 181)):
                c.put(xx, y, mat, 0)
            x += n + 1
        if i == 2 and (t % 12) < 6:
            c.put(min(x, 180), y, "c_or", 0)
    c.rect(183, 37, 21, 24, "scr", 1)
    for i, (kind, n) in enumerate(TERMINAL):
        y = 37 + ((i * 2 - t) % 48)
        if not 37 <= y <= 59 or kind == "blank":
            continue
        if kind == "tool":
            c.put(184, y, "c_or", 0)
            segs = (("c_txt", 186, n),)
        elif kind == "out":
            c.put(185, y, "c_dim", 0)
            segs = (("c_dim", 187, n),)
        elif kind == "add":
            segs = (("c_grn", 185, n),)
        elif kind == "del":
            segs = (("c_red", 185, n),)
        else:
            segs = (("c_txt", 184, n),)
        for mat, x, ln in segs:
            for xx in range(x, min(x + ln, 203)):
                c.put(xx, y, mat, 0)
    c.rect(148, 61, 34, 1, "c_or", 0)
    for x in (150, 151, 152, 156, 157):
        c.put(x, 61, "scr", 0)
    c.rect(183, 61, 21, 1, "scr", 0)


def lamp(c):
    c.rect(226, 68, 7, 2, "metal", 2)
    c.rect(226, 68, 7, 1, "metal", 4)
    c.line(229, 67, 227, 57, "metal", 3)
    c.put(227, 56, "metal", 5)
    c.line(227, 56, 221, 49, "metal", 3)
    shade = [
        "......####",
        "....######",
        "..########",
        ".#########",
        "##########",
    ]
    c.spr(213, 46, shade, {"#": ("orange", 2)})
    c.rect(219, 46, 4, 1, "orange", 3)
    c.rect(213, 50, 10, 1, "orange", 5)
    c.rect(215, 51, 6, 1, "bulb", 0)


def desk_items(c, t):
    c.rect(124, 64, 7, 6, "roof", 2)
    c.rect(124, 64, 7, 1, "roof", 3)
    c.rect(130, 65, 1, 5, "roof", 1)
    succulent = [
        "..#.#..",
        ".##.##.",
        "#######",
        ".#####.",
    ]
    c.spr(124, 60, succulent, {"#": ("plant", 3)})
    for x, y in ((126, 60), (128, 60), (124, 62), (130, 62), (127, 63)):
        c.put(x, y, "plant", 5)
    c.rect(134, 64, 5, 6, "frame", 5)
    c.rect(134, 64, 1, 6, "frame", 4)
    c.rect(134, 64, 5, 1, "frame", 6)
    c.rect(135, 64, 3, 1, "desk", 0)
    c.rect(134, 66, 5, 1, "orange", 3)
    for x, y in ((139, 65), (140, 66), (140, 67), (139, 68)):
        c.put(x, y, "frame", 4)
    for w in range(2):
        for k in range(26):
            p = k / 26
            if ((p * 2.4 - t / 24 + w * 0.5) % 1) > 0.62:
                continue
            x = 136 + w * 1.5 + 1.4 * math.sin(2 * math.pi * (p * 1.3 - t / 24 + w * 0.5))
            lv = 2.4 * (1 - p) - 0.2
            if lv > 0.2:
                c.put(round(x), round(62 - p * 13), "snow", lv)
    c.rect(188, 69, 16, 1, "chair", 1)
    c.rect(195, 67, 4, 2, "metal", 3)
    c.rect(196, 67, 2, 1, "metal", 5)


def pc(c, t):
    x, y = 204, 75
    c.rect(x, y, 18, 21, "metal", 1)
    c.rect(x, y, 18, 1, "metal", 4)
    c.rect(x + 17, y, 1, 21, "metal", 2)
    c.rect(x + 2, y + 2, 14, 17, "metal", 0)
    c.rect(x + 3, y + 3, 12, 9, "chair", 2)
    c.put(x + 1, y + 1, "c_or", 0)
    h = (t // 4) % RGB_HUES
    for yy in range(y + 3, y + 10):
        for xx in range(x + 3, x + 11):
            d = math.hypot(xx - (x + 6.5), yy - (y + 6.5))
            if d <= 3.6:
                if d >= 2.4:
                    a = (math.atan2(yy - (y + 6.5), xx - (x + 6.5)) / (2 * math.pi)) % 1
                    c.put(xx, yy, f"rgb{(int(a * RGB_HUES) + t // 2) % RGB_HUES}", 1)
                else:
                    c.put(xx, yy, "metal", 2 if d < 0.8 else 1)
    for k, xx in enumerate((x + 12, x + 14)):
        c.rect(xx, y + 3, 1, 6, "metal", 3)
        c.put(xx, y + 3, f"rgb{(h + k * 2) % RGB_HUES}", 1)
    c.rect(x + 3, y + 12, 12, 3, "metal", 3)
    c.rect(x + 3, y + 14, 12, 1, "metal", 2)
    for xx in range(x + 3, x + 15):
        c.put(xx, y + 12, f"rgb{(h + (xx - x) // 2) % RGB_HUES}", 1)
    c.rect(x + 3, y + 16, 12, 3, "metal", 2)
    c.rect(x + 3, y + 16, 12, 1, "metal", 3)
    c.put(x + 8, y + 17, f"rgb{h}", 1)
    c.rect(x, 96, 18, 1, "floor", 0)
    for xx in range(189, 205):
        c.put(xx, 74 + round(5 * math.sin(math.pi * (xx - 178) / 26)), "chair", 0)


def rug(c):
    e = np.sqrt(((XX - 175) / 50) ** 2 + ((YY - 108) / 10) ** 2)
    c.fill(e <= 1, "rug", 2)
    c.fill((e > 0.8) & (e <= 0.88), "rug", 4)
    c.fill((e > 0.42) & (e <= 0.48), "rug", 3)
    for y in range(106, 111, 2):
        c.put(124, y, "rug", 4)
        c.put(226, y, "rug", 4)


def lights(c, t):
    under = np.zeros((H, W), np.float32)
    under[74:92, 123:231] = 0.85
    keep = 1 - under
    c.add(radial(52, 40, 70, 52) * 0.6, ["wall", "curtain"], 1.0)
    mon = radial(176, 48, 60, 44) ** 1.2 * keep
    c.tint(mon * 1.15, {"wall": "wall_cool"})
    c.add(mon, ["wall", "wall_cool", "desk", "plant", "rug", "curtain", "frame", "orange", "paper"], 1.7)
    lamp = radial(219, 50, 38, 32) ** 1.1 * keep
    cone = poly([(214, 51), (222, 51), (236, 70), (202, 70)]) * np.clip(1.1 - (YY - 51) / 28, 0, 1)
    c.tint(np.clip(lamp * 1.3 + cone, 0, 1), {"wall": "wall_warm", "wall_cool": "wall_warm"})
    c.add(lamp, ["wall", "wall_cool", "wall_warm", "desk", "paper", "frame"], 2.2)
    c.add(cone, ["wall", "wall_cool", "wall_warm"], 1.0)
    c.add(-under, ["wall", "wall_cool", "wall_warm", "frame"], 1.0)
    patch = poly([(18, 92), (88, 92), (72, 119), (2, 119)])
    xm = 52 - (YY - 92) * 0.6
    patch &= np.abs(XX - xm) > 1.2
    c.add(patch * np.clip(1 - (YY - 92) / 40, 0, 1), ["floor", "rug"], 1.4)
    c.add(np.isin(XX, (13, 91)) & (YY > 8) & (YY < 87), ["curtain"], 1.0)
    c.add(radial(110, 57, 16, 13), ["wall", "wall_cool", "desk"], 1.0)
    c.add(ellipse(175, 107, 26, 4).astype(np.float32), ["floor", "rug"], -1.2)


def vignette(c):
    d = np.sqrt(((XX - 120) / 150) ** 2 + ((YY - 58) / 95) ** 2)
    v = np.clip((d - 0.5) / 0.5, 0, 1) ** 1.4 * 1.6
    sel = ~np.isin(c.m, EMISSIVE_IDS)
    c.l[sel] -= v[sel]


HEAD = [
    "....#######....",
    "..###########..",
    ".#############.",
    ".#############.",
    "###############",
    "###############",
    "###############",
    "###############",
    "###############",
    ".#############.",
    ".#############.",
    "..###########..",
    "....#######....",
]


def person(c, t):
    nod = 1 if (t % 8) < 3 else 0
    tl = (t // 2) % 2
    tr = 1 - tl
    hx, hy = 168, 44 + nod
    c.spr(hx, hy, HEAD, {"#": ("hair", 1)})
    cells = {(i, j) for j, row in enumerate(HEAD) for i, ch in enumerate(row) if ch == "#"}
    for i, j in cells:
        if j < 10 and any((i + di, j + dj) not in cells for di, dj in ((0, -1), (-1, 0), (1, 0))):
            c.put(hx + i, hy + j, "rim", 1 if j < 4 else 0)
    for x, y in ((4, 3), (5, 4), (9, 3), (10, 4), (6, 7), (7, 8), (11, 7), (3, 8), (8, 10), (12, 9)):
        c.put(hx + x, hy + y, "hair", 2)
    c.put(hx + 6, hy - 2, "hair", 1)
    c.put(hx + 9, hy - 2, "hair", 2)
    for j in (9, 10, 11):
        row = HEAD[j]
        c.put(hx + row.find("#"), hy + j, "rim", 0)
        c.put(hx + row.rfind("#"), hy + j, "rim", 0)
    c.rect(hx + 4, hy - 1, 7, 1, "rim", 1)
    for x in (2, 3, 11, 12):
        c.put(hx + x, hy, "metal", 4)
    for x in (1, 13):
        c.put(hx + x, hy + 1, "metal", 3)
    for x in (0, 14):
        c.put(hx + x, hy + 2, "metal", 3)
        c.put(hx + x, hy + 3, "metal", 3)
    for cx, ox in ((hx - 2, hx - 2), (hx + 13, hx + 16)):
        c.rect(cx, hy + 4, 4, 6, "metal", 1)
        c.rect(cx, hy + 4, 4, 1, "metal", 4)
        c.rect(ox, hy + 5, 1, 4, "orange", 3)
    c.rect(hx + 5, hy + 13, 5, 2, "skin", 1)

    bx = 160
    for y, (a, b) in ((57, (6, 24)), (58, (3, 27)), (59, (1, 29))):
        c.rect(bx + a, y, b - a + 1, 1, "hoodie", 3)
    c.rect(bx, 60, 31, 28, "hoodie", 2)
    c.rect(bx + 29, 59, 2, 12, "hoodie", 4)
    c.rect(bx, 60, 1, 11, "hoodie", 3)
    c.rect(bx + 15, 62, 1, 14, "hoodie", 1)
    c.rect(bx + 11, 55, 9, 1, "hoodie", 4)
    c.rect(bx + 10, 56, 11, 1, "hoodie", 3)
    c.rect(bx + 9, 57, 13, 3, "hoodie", 3)
    c.rect(bx + 13, 55, 5, 2, "hoodie", 2)
    c.rect(bx + 14, 57, 3, 3, "hoodie", 1)
    c.rect(bx - 3, 61, 3, 9 + tl, "hoodie", 1)
    c.rect(bx - 3, 61, 1, 9 + tl, "hoodie", 2)
    c.rect(bx - 3, 69 + tl, 3, 1, "hoodie", 0)
    c.rect(bx + 31, 61, 3, 9 + tr, "hoodie", 3)
    c.rect(bx + 33, 61, 1, 9 + tr, "hoodie", 4)
    c.rect(bx + 31, 69 + tr, 3, 1, "hoodie", 2)


def chair(c):
    c.rect(164, 66, 23, 1, "chair", 3)
    c.rect(163, 67, 25, 1, "chair", 2)
    c.rect(162, 68, 27, 21, "chair", 2)
    c.rect(164, 70, 23, 17, "chair", 1)
    c.rect(164, 78, 23, 2, "chair", 2)
    c.rect(158, 88, 35, 3, "chair", 2)
    c.rect(158, 88, 35, 1, "chair", 3)
    c.rect(155, 79, 7, 2, "chair", 3)
    c.rect(189, 79, 7, 2, "chair", 3)
    c.rect(158, 81, 2, 7, "chair", 1)
    c.rect(191, 81, 2, 7, "chair", 1)
    c.rect(173, 91, 4, 11, "metal", 2)
    c.rect(174, 91, 1, 11, "metal", 4)
    for x1, y1 in ((158, 104), (191, 104), (174, 105)):
        c.line(175, 101, x1, y1, "metal", 2)
        c.line(175, 102, x1, y1 + 1, "metal", 1)
    for x, y in ((156, 104), (190, 104), (172, 105)):
        c.rect(x, y, 4, 3, "chair", 0)
        c.rect(x, y, 4, 1, "chair", 2)


def floor_plant(c):
    c.rect(1, 89, 11, 10, "roof", 2)
    c.rect(1, 89, 11, 2, "roof", 3)
    c.rect(10, 91, 2, 8, "roof", 1)
    for (cx, cy, rx, ry) in ((4, 76, 5, 3), (11, 71, 4, 3), (3, 67, 3, 4), (13, 80, 4, 2.5), (7, 84, 5, 2.5), (9, 63, 3, 3)):
        c.line(6, 89, round(cx), round(cy), "plant", 1)
        m = ellipse(cx, cy, rx, ry)
        c.fill(m, "plant", 2)
        rim = m & ~np.roll(m, -1, axis=1)
        c.fill(rim, "plant", 4)
        c.line(round(cx - rx + 1), round(cy), round(cx + rx - 1), round(cy), "plant", 1)


def frame_at(t):
    c = Canvas()
    room_shell(c)
    poster(c)
    shelf(c)
    window(c, t)
    curtains(c)
    cat(c, t)
    printer(c, t)
    desk(c)
    monitor(c, t)
    lamp(c)
    desk_items(c, t)
    pc(c, t)
    rug(c)
    lights(c, t)
    vignette(c)
    person(c, t)
    chair(c)
    floor_plant(c)
    return c.shade()


def corner_mask():
    m = np.zeros((H, W), bool)
    for row, n in enumerate(CORNER_STEPS):
        for y in (row, H - 1 - row):
            m[y, :n] = True
            m[y, W - n:] = True
    return m


def save_gif(frames, path):
    stack = np.stack(frames).astype(np.int32)
    keys = (stack[..., 0] << 16) | (stack[..., 1] << 8) | stack[..., 2]
    clear = corner_mask()
    uniq = np.unique(keys[:, ~clear])
    if len(uniq) > 255:
        raise SystemExit(f"too many colors: {len(uniq)}")
    pal = [(255, 0, 255)] + [((k >> 16) & 255, (k >> 8) & 255, k & 255) for k in uniq]
    flat = [v for col in pal for v in col] + [0] * (768 - 3 * len(pal))
    idx = np.searchsorted(uniq, keys) + 1
    idx[:, clear] = 0
    images = []
    for f in idx:
        big = np.repeat(np.repeat(f.astype(np.uint8), SCALE, 0), SCALE, 1)
        im = Image.fromarray(big, "P")
        im.putpalette(flat)
        images.append(im)
    images[0].save(path, save_all=True, append_images=images[1:], duration=DELAY_MS, loop=0, transparency=0, disposal=1, optimize=False)
    return len(uniq)


def main():
    out = Path(sys.argv[1])
    frames = [frame_at(t) for t in range(FRAMES)]
    n = save_gif(frames, out)
    preview = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if preview:
        Image.fromarray(np.repeat(np.repeat(frames[0], SCALE, 0), SCALE, 1)).save(preview)
    print(f"{out} colors={n} bytes={out.stat().st_size}")


if __name__ == "__main__":
    main()
