import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pixkit import CORNER_STEPS

W, H = 640, 320
SCALE = 2
FRAMES = 96
DELAY_MS = 80
SEED = 11

HORIZON = 128
CAM_X = 250
FOCAL = 470.0
CAM_H = 180.0
Z_MIN = 380.0
Z_CITY = 3600.0
Z_BLD = 6500.0
FAR_WIN_DENSITY = 0.05
HWY_EDGE_Z = 2400.0
FAR_PX = 2.0
Z_FAR = 24000.0
HAZE_Z = 2400.0
BLOCK_X = 112.0
BLOCK_Z = 96.0
BLOCK_OFFSET_X = -38.0
STREET = 14.0
FLOOR_M = 3.6
BAY_M = 3.3
NEAR_DETAIL_Z = 1500.0
UNLIT_GRID_Z = 1100.0
AVIATION_H = 110.0
FAR_KEEP = 0.33

DOWNTOWN = (-430.0, 2400.0)
TOWERS = (
    (-400, 2200, 56, 56, 520, "landmark"),
    (-585, 2480, 48, 42, 345, "office"),
    (-255, 2620, 44, 44, 385, "office"),
    (-730, 2160, 58, 50, 255, "office"),
    (-170, 2080, 40, 40, 235, "office"),
    (-480, 2950, 52, 52, 300, "office"),
    (-860, 2750, 54, 46, 225, "res"),
    (-330, 1880, 44, 36, 205, "office"),
    (-640, 1820, 40, 40, 190, "res"),
    (130, 2850, 46, 46, 275, "office"),
    (260, 3250, 50, 40, 240, "office"),
    (-1000, 3300, 46, 46, 265, "office"),
    (1250, 2300, 52, 52, 300, "office"),
    (1650, 2800, 60, 46, 255, "office"),
    (980, 2650, 44, 44, 215, "res"),
    (2050, 3300, 50, 50, 230, "office"),
)
LANDMARK_TIERS = ((0.0, 400.0, 1.0), (400.0, 470.0, 0.72), (470.0, 520.0, 0.5))
SPIRE_M = 70.0

HWY_PTS = ((-380, 420), (-285, 760), (-150, 1350), (-30, 2250), (80, 3500), (323, 6074), (896, 10528), (2310, 19740))
HWY_HALF = 14.0
HWY_H = 12.0
HWY_CLEAR = 30.0
HWY_LOW_ZONE = 150.0
HWY_LOW_H = (8.0, 22.0)
HWY_LAMP_M = 30.0
HWY_PILLAR_M = 48.0
LANES = ((5.0, 1, 230.0, 2), (10.0, 1, 265.0, 2), (-5.0, -1, 245.0, 2), (-10.0, -1, 210.0, 1))

CEIL_Y = 14
GLASS_Y1 = 264
FLOOR_Y = 270
CORNER_X = 500
WALL_L = 16
MULLIONS = (128, 268, 408)
CURTAIN = (16, 46)
BAYER = (np.array(((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))) + 0.5) / 16.0
REFL = (4.6, 26.0, 0.4, 9)
RUG = (284.0, 468.0, 1.1)
RUG_TEX = (0.1, 30.0, 0.9)
SHELF_WASH = (4.6, 14.0, 20.0, 34.0)
PLANT_WASH = (5.6, 612.0, 9.0, 0.35, 85.0)
LAMP_WASH = (2.6, 1.015, 186.0, 18.0)
SHADOW_GAP = 2
VEIL = ("8e97ad", 0.36)
LEDGE_SNOW = (2.0, 2.2, 5.0, 2.5)

DESK_Y = (224, 236)
DESK_R = 1.125
DESK_X0 = 236
DESK_EDGE = 4
DESK_LEGS = (236, 524)
MAT_X = (334, 420)
MAIN_SCR = (344, 146, 104, 58)
HEAD = (372, 166)
NOD_PERIOD = 12
NOD_FRAMES = 3
CAN_POS = (436, 213)
TOY_POS = (452, 219)
LAMP_BASE = (506, 231)
LAMP_POOL = (452, 231)
PHONE = (262, 196, 15, 24)
PHONE_CANDLES = (
    (1, 11, 15, 9, 16, "ph_g"), (4, 9, 12, 8, 14, "ph_r"), (7, 6, 10, 4, 11, "ph_g"), (10, 2, 7, 1, 8, "ph_g"),
)
PHONE_LIVE = (24, 2)
LEDGER = (298, 228)
BIN = (253, 263, 269, 279)
CRUSHED_POS = (272, 276)
STRIP = (412, 272, 430, 274)
CHAIR_BASE = 296
CODE_LINES = 24
CODE_STEP = 4
MAIN_SPLIT = 54
PANE_OFFSET = 11

SHELF = (74.0, 1.04, 1.44, 10.0, 2.0)
BOOKS = (
    (1.1, 1.122, 21, "bk0", 4), (1.122, 1.146, 25, "bk1", 5), (1.146, 1.164, 18, "bk3", 0),
    (1.164, 1.19, 23, "bk5", 6), (1.19, 1.206, 16, "bk2", 3), (1.206, 1.226, 19, "bk4", 4),
    (1.255, 1.28, 22, "bk6", 5), (1.28, 1.3, 17, "bk1", 0),
)
SHELF_POT = (1.05, 1.088, 9)
VINES = ((1.056, 34, 0.0), (1.07, 48, 1.7), (1.083, 26, 3.1))
LEAVES = (
    (600, 172, 18, 12, -35), (622, 192, 17, 11, 25), (588, 210, 16, 10, -55), (616, 226, 16, 11, 30),
    (598, 248, 15, 10, -20), (630, 158, 15, 10, 45), (608, 142, 13, 9, -15), (634, 254, 14, 9, 10),
)
POT = (590, 292, 634, 319)
SNOW_SPAN = 256
SNOW_LAYERS = ((220, 1, 1, "fl_far"), (130, 2, 1, "fl_mid"), (40, 3, 2, "fl_near"))
RAIN_LAYERS = ((150, 9, 3, "rn_far"), (90, 13, 5, "rn_mid"), (26, 19, 8, "rn_near"))
RAIN_SLANT = 0.22
DROPS = (70, 5)
DROP_TONE = (0.4, 0.82)
STAR_COUNT = 90
STAR_TWINKLE = 8
MOON = (452, 38, 5)
SKY_SHAPE = (0.47, 0.06, 0.6, 2.4, 0.08, 0.2, 0.2, 0.32)
LIT_SCALE = 1.0
LAMPS = True
CARPET = None
CAR_BODY = None
PRECIP = "snow"
LEDGE = "snow"
STARS = False
DEFAULT_THEME = "night_snow_snowy"


def hexes(s):
    return [tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) for h in s.split()]


def veiled(s):
    v, k = hexes(VEIL[0])[0], VEIL[1]
    return [tuple(int(round(a + (b - a) * k)) for a, b in zip(c, v)) for c in hexes(s)]


SKY = veiled("171b2b 1d2233 242a3c 2c3246 353b50 3f455a 4a5064 565b6e 626778 6e7382 7a7e8c")
HAZE = hexes("7c849a 7f879c 828a9e 858ca0 888fa2 8b91a3 8e93a4 9196a6")
FACE = veiled("1c2232 20273a 252c3f 2b3245 32384b 3a4052 434859 4c5161 565a69 606372")
ROOF = hexes("cdd5e5 c5cee0 bcc6da b3bdd3 aab4cb a1abc3 99a2bb 9199b3 8a92ab 848ba4")
SIDE = veiled("11151f 151a26 1a1f2c 1f2532 252b39 2c3240 343a48 3d4250 464a58 4f5361")
ROAD = veiled("434756 474b5a 4c505f 515563 565a68 5b5f6c 616472 676a77 6d707c 737681")
LIGHTS = {
    "warm": hexes("f8e7c9 e8d5c0 d4c2b6 bfb0ad a99fa5 958f9d"),
    "cool": hexes("e4ece8 d0d9d9 bcc4c8 a8b0b9 959dab 848c9e"),
    "pink": hexes("eab0c0 d6a2b4 c294a8 ae889e 9b7e96 8b768f"),
    "teal": hexes("c4ece0 b0d9d0 9dc4c0 8cb0b2 7d9ea6 70909b"),
    "yell": hexes("ffd88e ebc786 d6b77f c0a87a ab9b76 978e72"),
    "sod": hexes("ffbe72 eeb06e d9a26b c2966a ab8a68 958066"),
}
STYLE_COLORS = {
    "res": (("warm", 0.62), ("yell", 0.22), ("pink", 0.1), ("cool", 0.06)),
    "office": (("cool", 0.7), ("teal", 0.18), ("warm", 0.12)),
    "landmark": (("cool", 0.8), ("warm", 0.2)),
    "dark": (("warm", 1.0),),
}
STYLE_MIX = (("res", 0.55), ("office", 0.3), ("dark", 0.15))
RED = hexes("ff4a55 e44754 c8434f a83e4c 8c3a4a 763748")
HEADL = hexes("fff4dc ece2d0 d6cdc3 bdb6b4 a5a0a6 908c99")
GROUND = hexes("7a8399")[0]
STREET_C = veiled("3a3f50")[0]
PARK = hexes("a3adc2")[0]
TAIL_REFL = hexes("5a3442")[0]

IC = dict(zip(*zip(*[(k, hexes(v)[0]) for k, v in {
    "ceil": "0a0a0d", "frame": "121318", "frame_rim": "56607a",
    "cur0": "0b0c0f", "cur1": "111217", "cur2": "181a20", "cur3": "22252c", "cur4": "343844",
    "floor0": "0c0d11", "floor1": "131419", "floor2": "1b1d24", "floor3": "262931", "floor4": "32363f", "floor5": "40444f",
    "rug0": "08090c", "rug1": "202127", "rug2": "282930", "rug3": "363841", "paper": "b9bcc6",
    "wall0": "0e0f13", "wall1": "17171b", "wall2": "221f21", "wall3": "312a26", "wall4": "463a2f", "wall5": "63503b",
    "led": "ffdcaa", "sh_under": "141418", "sh_face": "1a1a1f", "sh_hi": "2e2e35", "bk_band": "7d5a33",
    "desk0": "0a0a0c", "desk1": "1b1b20", "desk2": "3a2f27", "desk3": "5c4836", "desk4": "8a6b4c",
    "desk_c1": "202638", "desk_c2": "323b54",
    "edge": "0b0b0e", "edge_hi": "33333a", "edge_w": "6b5541",
    "m0": "07080c", "m1": "12131b", "m2": "20222d", "m3": "383b4a", "m4": "5a5f72",
    "hood0": "0a0b12", "hood1": "10131d", "hood2": "181c2a", "hood3": "232839",
    "rim0": "3c4a70", "rim1": "6a80b4", "rim2": "a6bce6",
    "hair": "09080c", "hair_hi": "1a1924", "neck": "251b1d",
    "ph": "0d0d13", "ph_hi": "2e3040",
    "ch0": "07080d", "ch1": "0e1018", "ch2": "171a25", "ch3": "232736",
    "lamp_in": "ffe2a6", "bulb": "fff7e2",
    "can_L": "eef0f5", "can_S": "c9ced9", "can_s": "959cab", "can_m": "5f6576", "can_B": "2f5fc0",
    "can_b": "1d3d8e", "can_Y": "ffc72a", "can_R": "d8283a", "can_H": "ffffff",
    "cl_hi": "f2a07c", "cl": "d97757", "cl_sh": "a9533a", "cl_dk": "6e321f", "cl_eye": "1a0e0b",
    "bk0": "5c1f1c", "bk1": "26324f", "bk2": "8c6d3f", "bk3": "c2ae86", "bk4": "1e3a2a", "bk5": "17161b", "bk6": "6b4529",
    "ph_bg": "0e1217", "ph_grid": "1b222c", "ph_g": "3fd47a", "ph_r": "e5484d", "lg_scr": "dfe8f2",
    "leaf0": "142016", "leaf1": "24391f", "leaf2": "35522c", "leaf_rim": "56733f", "leaf_w": "776a3b",
    "tc0": "5e2c1e", "tc1": "8a4630",
    "snow0": "8e99b3", "snow1": "c3cce0", "snow2": "e8edf8", "fl_far": "a9b4ce", "fl_mid": "d2daeb", "fl_near": "f3f6ff",
    "scr_bg": "1a2136", "scr_gut": "151b2d", "scr_line": "242d47", "scr_tab": "0b0e18", "scr_tab_on": "1a2032",
    "scr_halo": "222b44", "scr_mini": "2a3350",
    "c_txt": "c8d0e8", "c_dim": "4a5578", "c_kw": "c792ea", "c_fn": "82aaff", "c_str": "c3e88d",
    "c_num": "f78c6c", "c_pun": "89ddff", "c_red": "f07178",
    "t_or": "d97757",
    "rn_far": "6f7a93", "rn_mid": "98a3bb", "rn_near": "c4cde0", "wet": "4e5872", "wet_hi": "8f9bb8",
}.items()])))


def ramp(a, b, n):
    ca, cb = hexes(a)[0], hexes(b)[0]
    return [tuple(int(round(x + (y - x) * i / (n - 1))) for x, y in zip(ca, cb)) for i in range(n)]


def toward(pal, c, k0, k1):
    n = len(pal)
    return [tuple(int(round(a + (b - a) * (k0 + (k1 - k0) * (i / max(1, n - 1)) ** 0.6))) for a, b in zip(col, c))
            for i, col in enumerate(pal)]


NIGHT_BARE = dict(
    ROOF=ramp("5d6477", "787f91", 10),
    GROUND=hexes("585e70")[0],
    PARK=hexes("4c5262")[0],
)
NIGHT_SKY = {
    "snow": dict(SKY_SHAPE=(0.47, 0.06, 0.6, 2.4, 0.08, 0.2, 0.2, 0.32)),
    "clouds": dict(SKY_SHAPE=(0.4, 0.06, 0.6, 2.4, 0.08, 0.2, 0.2, 0.32)),
    "rain": dict(SKY_SHAPE=(0.35, 0.03, 0.55, 2.4, 0.05, 0.16, 0.13, 0.24)),
    "clear": dict(SKY=ramp("0d1121", "5f6476", 11), SKY_SHAPE=(0.68, 0.0, 0.95, 2.3, 0.05, 0.12, 0.1, 0.16), STARS=True),
    "fog": dict(SKY=ramp("4c5265", "777c8d", 11), SKY_SHAPE=(9.0, 0.15, 0.75, 1.3, 0, 0, 0, 0)),
}
NIGHT_FOG = (hexes("6d7385")[0], 0.12, 0.92)

DAY_ALL = dict(
    FACE=ramp("4f5666", "a7aebb", 10),
    SIDE=ramp("343a48", "8d939e", 10),
    ROAD=ramp("3e4351", "8a909c", 10),
    HAZE=ramp("aab1bd", "bec3cc", 8),
    STREET_C=hexes("4c5261")[0],
    LIT_SCALE=0.3,
    LAMPS=False,
    CAR_BODY=hexes("1f2229 3a3e48 d9dce1 7e1d23 2a3d60 666a73"),
)
DAY_GROUND = {
    "snowy": dict(ROOF=ramp("f1f3f7", "bcc2cd", 10), GROUND=hexes("c9cfd9")[0], PARK=hexes("dfe3ea")[0],
                  STREET_C=hexes("626877")[0]),
    "bare": dict(ROOF=ramp("6c7282", "9aa0ad", 10), GROUND=hexes("60666f")[0], PARK=hexes("57594f")[0]),
}
DAY_SKY = {
    "snow": dict(SKY=ramp("7d8697", "dde1e7", 11), SKY_SHAPE=(0.42, 0.5, 0.42, 1.3, -0.12, -0.04, -0.1, -0.06)),
    "clouds": dict(SKY=ramp("6e788a", "dfe3e8", 11), SKY_SHAPE=(0.4, 0.42, 0.45, 1.4, -0.16, -0.04, -0.14, -0.06)),
    "rain": dict(SKY=ramp("5a6375", "b9bfc8", 11), SKY_SHAPE=(0.36, 0.38, 0.5, 1.4, -0.18, -0.05, -0.12, -0.06),
                 HAZE=ramp("8f97a4", "a6acb6", 8)),
    "clear": dict(SKY=ramp("3a64a3", "d3dfeb", 11), SKY_SHAPE=(0.64, 0.04, 0.86, 1.6, 0.34, 0.12, -0.12, -0.04),
                  FACE=ramp("76767a", "b6b9c0", 10), SIDE=ramp("323a4c", "8e96a6", 10), HAZE=ramp("b9c6d6", "cdd6e0", 8)),
    "fog": dict(SKY=ramp("a9afb9", "c4c8cf", 11), SKY_SHAPE=(9.0, 0.2, 0.7, 1.2, 0, 0, 0, 0)),
}
DAY_FOG = (hexes("c1c6cd")[0], 0.18, 0.96)


def apply_theme(name):
    time, weather, ground = name.split("_")
    g = globals()
    if time == "day":
        upd = dict(DAY_ALL)
        upd.update(DAY_GROUND[ground])
        upd.update(DAY_SKY[weather])
        upd["LIGHTS"] = {k: toward(v, upd["HAZE"][3], 0.12, 0.7) for k, v in LIGHTS.items()}
        upd["CARPET"] = toward(upd["SIDE"][4:], upd["HAZE"][0], 0.2, 0.6)
        fog = DAY_FOG
    else:
        upd = dict(NIGHT_BARE) if ground == "bare" else {}
        upd.update(NIGHT_SKY[weather])
        fog = NIGHT_FOG
    upd["PRECIP"] = weather if weather in ("snow", "rain") else None
    upd["LEDGE"] = "snow" if ground == "snowy" else ("wet" if weather == "rain" else None)
    g.update(upd)
    if weather == "fog":
        fc, k0, k1 = fog
        for key in ("FACE", "SIDE", "ROOF", "ROAD"):
            g[key] = toward(g[key], fc, k0, k1)
        g["HAZE"] = [fc] * len(g["HAZE"])
        g["LIGHTS"] = {k: toward(v, fc, k0 * 0.5, k1) for k, v in g["LIGHTS"].items()}
        for key in ("GROUND", "PARK", "STREET_C"):
            g[key] = toward([g[key]], fc, 0.45, 0.45)[0]
        if g["CARPET"] is not None:
            g["CARPET"] = toward(g["CARPET"], fc, 0.6, 0.9)

CLAWD = (
    "...############...",
    "...############...",
    "...##k######k##...",
    "...##k######k##...",
    ".################.",
    ".################.",
    "...############...",
    "...############...",
    "....#.#....#.#....",
    "....#.#....#.#....",
)
CAN = (
    ".mSLLSsm.",
    "msSLHSssm",
    "msSHSSssm",
    "bBBHsSssm",
    "bBBHBSsSm",
    "bBbHBBsSm",
    "bBYHYYRsm",
    "bYYHYRRRm",
    "bBYHYYRsm",
    "bBBHBBsSm",
    "msRHRRRsm",
    "msSHSSssm",
    "bBBHBBSsm",
    "bBbHBSsSm",
    "bBBHSSssm",
    "msSHSSssm",
    "msSHSSssm",
    ".mmmmmmm.",
)
CAN_CRUSHED = (
    ".sSm.",
    "BbHsm",
    "mBYbm",
    ".mmm.",
)


def lvl(z, n):
    t = 1.0 - np.exp(-max(z - Z_MIN, 0.0) / HAZE_Z)
    return int(min(n - 1, t * n))


def proj(x, y, z):
    return (CAM_X + FOCAL * x / z, HORIZON + FOCAL * (CAM_H - y) / z)


def pick(rng, table):
    r = rng.random()
    for name, p in table:
        r -= p
        if r <= 0:
            return name
    return table[-1][0]


def value_noise(rng, h, w, sy, sx):
    g = rng.random((h // sy + 3, w // sx + 3))
    yy = np.arange(h) / sy
    xx = np.arange(w) / sx
    y0 = yy.astype(int)
    x0 = xx.astype(int)
    fy = yy - y0
    fx = xx - x0
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    a = g[y0][:, x0]
    b = g[y0][:, x0 + 1]
    c = g[y0 + 1][:, x0]
    d = g[y0 + 1][:, x0 + 1]
    top = a + (b - a) * fx[None]
    bot = c + (d - c) * fx[None]
    return top + (bot - top) * fy[:, None]


def fbm(rng, h, w, sy, sx, octaves):
    total = np.zeros((h, w))
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        total += amp * value_noise(rng, h, w, max(1, sy >> o), max(1, sx >> o))
        norm += amp
        amp *= 0.5
    return total / norm


def catmull(pts, n):
    p = np.array(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(p[-2])
    return np.array(out)


class Highway:
    def __init__(self):
        self.xz = catmull(HWY_PTS, 240)
        seg = np.diff(self.xz, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
        self.length = self.s[-1]

    def at(self, s):
        x = np.interp(s, self.s, self.xz[:, 0])
        z = np.interp(s, self.s, self.xz[:, 1])
        x2 = np.interp(s + 1.0, self.s, self.xz[:, 0])
        z2 = np.interp(s + 1.0, self.s, self.xz[:, 1])
        n = np.hypot(x2 - x, z2 - z) + 1e-9
        return x, z, (z2 - z) / n, -(x2 - x) / n

    def dist(self, x, z):
        return float(np.min(np.hypot(self.xz[:, 0] - x, self.xz[:, 1] - z)))


class Scene:
    def __init__(self, base):
        self.img = Image.fromarray(base)
        self.dr = ImageDraw.Draw(self.img)
        self.ids = Image.new("I", (W, H), 0)
        self.di = ImageDraw.Draw(self.ids)
        self.depth = [1e12]

    def new_id(self, z):
        self.depth.append(z)
        return len(self.depth) - 1

    def poly(self, pts, col, oid):
        self.dr.polygon(pts, fill=col)
        self.di.polygon(pts, fill=oid)

    def rect(self, x0, y0, x1, y1, col, oid):
        self.dr.rectangle((x0, y0, x1, y1), fill=col)
        self.di.rectangle((x0, y0, x1, y1), fill=oid)

    def line(self, pts, col, oid, width=1):
        self.dr.line(pts, fill=col, width=width)
        self.di.line(pts, fill=oid, width=width)


def sky_and_ground(rng):
    arr = np.zeros((H, W, 3), np.uint8)
    y = (np.arange(HORIZON)[:, None] + 0.5) / HORIZON
    c = fbm(rng, HORIZON, W, 16, 64, 4)
    c2 = fbm(rng, HORIZON, W, 5, 34, 3)
    th, base, grad, gam, da, db, la, lb = SKY_SHAPE
    dens = np.clip((c - th) * 3.4 + (c2 - 0.5) * 0.9, 0, 1)
    below = np.vstack([dens[5:], np.repeat(dens[-1:], 5, 0)])
    lit = np.clip(dens - below, 0, 1)
    v = base + grad * y ** gam + dens * (da + db * y) + lit * (la + lb * y)
    idx = np.clip(np.round(v * (len(SKY) - 1)).astype(int), 0, len(SKY) - 1)
    arr[:HORIZON] = np.array(SKY, np.uint8)[idx]
    stars = []
    if STARS:
        srng = np.random.default_rng(SEED + 7)
        ys = srng.integers(CEIL_Y, int(HORIZON * 0.62), STAR_COUNT * 3)
        xs = srng.integers(WALL_L, CORNER_X, STAR_COUNT * 3)
        ok = dens[ys, xs] < 0.02
        ys, xs = ys[ok][:STAR_COUNT], xs[ok][:STAR_COUNT]
        for i, (sy, sx) in enumerate(zip(ys, xs)):
            col = IC["fl_near"] if i % 5 == 0 else IC["fl_far"] if i % 2 else IC["snow0"]
            arr[sy, sx] = col
            stars.append((int(sx), int(sy), col))
        mx, my, mr = MOON
        yy, xx = np.mgrid[0:HORIZON, 0:W]
        d = np.hypot(xx - mx, yy - my)
        halo = (d > mr + 0.5) & (d <= mr + 3.5)
        arr[:HORIZON][halo] = np.array(SKY, np.uint8)[np.clip(idx[halo] + 1, 0, len(SKY) - 1)]
        disc = d <= mr + 0.5
        arr[:HORIZON][disc] = IC["fl_near"]
        arr[:HORIZON][disc & (xx - mx + yy - my > mr * 0.9)] = IC["fl_mid"]
        for cx, cy in ((-2, -1), (1, 2), (2, -2)):
            arr[my + cy, mx + cx] = IC["fl_far"]
    lo, hi = np.log(Z_BLD), np.log(FOCAL * CAM_H / 0.5)
    for yy in range(HORIZON, H):
        z = FOCAL * CAM_H / (yy - HORIZON + 0.5)
        if z > Z_BLD:
            k = int(np.clip((np.log(z) - lo) / (hi - lo) * len(HAZE), 0, len(HAZE) - 1))
            arr[yy] = HAZE[k]
        else:
            arr[yy] = GROUND
    return arr, stars


def far_carpet(sc, rng):
    pts = []
    for z in np.arange(Z_BLD, Z_FAR, BLOCK_Z):
        xs = np.arange(-0.6 * z, 0.9 * z, 45.0)
        keep = rng.random(len(xs)) < FAR_KEEP * (Z_BLD / z) ** 1.5
        pts += [(x, z) for x in xs[keep]]
    k0 = int(np.floor(-0.6 * Z_FAR / BLOCK_X))
    for k in range(k0, int(0.9 * Z_FAR / BLOCK_X)):
        x = k * BLOCK_X + BLOCK_OFFSET_X
        zs = np.arange(max(Z_BLD, abs(x) * 1.2), Z_FAR, 45.0)
        keep = rng.random(len(zs)) < FAR_KEEP * 0.8 * (Z_BLD / zs) ** 1.5
        pts += [(x, z) for z in zs[keep]]
    pts.sort(key=lambda p: -p[1])
    names = list(LIGHTS)
    for x, z in pts:
        px, py = proj(x, 0, z)
        if 0 <= px < W and HORIZON < py < H:
            col = LIGHTS[names[int(rng.integers(0, 2))]][lvl(z, 6)]
            if CARPET is not None:
                col = CARPET[lvl(z, len(CARPET))]
            sc.dr.point((int(px), int(py)), fill=col)


def near_ground(sc, rng):
    xs = [k * BLOCK_X + BLOCK_OFFSET_X for k in range(-40, 60)]
    zs = [m * BLOCK_Z for m in range(int(Z_MIN / BLOCK_Z), int(Z_BLD / BLOCK_Z) + 1)]
    half = STREET / 2
    for x in xs:
        sc.dr.polygon([proj(x - half, 0, Z_MIN), proj(x + half, 0, Z_MIN), proj(x + half, 0, Z_BLD), proj(x - half, 0, Z_BLD)], fill=STREET_C)
    for z in zs:
        xa, xb = -0.6 * z, 0.9 * z
        sc.dr.polygon([proj(xa, 0, z - half), proj(xb, 0, z - half), proj(xb, 0, z + half), proj(xa, 0, z + half)], fill=STREET_C)
    pts = []
    for i, x in enumerate(xs):
        kind = "yell" if i % 4 == 0 else "cool"
        for z in np.arange(Z_MIN, Z_BLD, 34.0):
            for side in (-5.5, 5.5):
                pts.append((x + side, z, kind))
    for j, z in enumerate(zs):
        kind = "warm" if j % 3 == 0 else "cool"
        for x in np.arange(-0.6 * z, 0.9 * z, 34.0):
            for side in (-5.0, 5.0):
                pts.append((x, z + side, kind))
    pts.sort(key=lambda p: -p[1])
    for x, z, kind in pts:
        px, py = proj(x, 0.0, z)
        if 0 <= px < W and HORIZON < py < H and rng.random() < 0.8 * min(1.0, (Z_CITY / z) ** 1.5) and LAMPS:
            sc.dr.point((int(px), int(py)), fill=LIGHTS[kind][lvl(z, 6)])


def gen_buildings(rng, hwy):
    out = []
    towers = [(t[0], t[1], max(t[2], t[3]) * 0.9 + 30) for t in TOWERS]
    for m in range(int((Z_MIN - BLOCK_Z) / BLOCK_Z), int(Z_BLD / BLOCK_Z)):
        zb = m * BLOCK_Z
        za, zc = zb + STREET / 2, zb + BLOCK_Z - STREET / 2
        if zc < Z_MIN * 0.8:
            continue
        for k in range(int(-0.65 * zc / BLOCK_X) - 1, int(0.95 * zc / BLOCK_X) + 1):
            xa = k * BLOCK_X + BLOCK_OFFSET_X + STREET / 2
            xc = xa + BLOCK_X - STREET
            if rng.random() < 0.05:
                out.append(("park", za, (xa, xc, za, zc)))
                continue
            nx = int(rng.choice((1, 2, 2, 3)))
            nz = int(rng.choice((1, 2)))
            cx = np.sort(rng.uniform(0.25, 0.75, nx - 1)) if nx > 1 else np.array([])
            cz = np.sort(rng.uniform(0.35, 0.65, nz - 1)) if nz > 1 else np.array([])
            ex = np.concatenate([[0.0], cx, [1.0]])
            ez = np.concatenate([[0.0], cz, [1.0]])
            for i in range(nx):
                for j in range(nz):
                    x0 = xa + ex[i] * (xc - xa) + rng.uniform(1, 4)
                    x1 = xa + ex[i + 1] * (xc - xa) - rng.uniform(1, 4)
                    z0 = za + ez[j] * (zc - za) + rng.uniform(1, 4)
                    z1 = za + ez[j + 1] * (zc - za) - rng.uniform(1, 4)
                    if x1 - x0 < 8 or z1 - z0 < 8 or z0 < Z_MIN * 0.75:
                        continue
                    mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
                    hd = hwy.dist(mx, mz)
                    if hd < HWY_CLEAR + max(x1 - x0, z1 - z0) / 2:
                        continue
                    if any(np.hypot(mx - tx, mz - tz) < r for tx, tz, r in towers):
                        continue
                    d = np.hypot(mx - DOWNTOWN[0], (mz - DOWNTOWN[1]) * 0.8)
                    h = rng.lognormal(np.log(24), 0.42) + 150 * np.exp(-(d / 650) ** 2) * rng.uniform(0.3, 1.1)
                    if rng.random() < 0.02:
                        h += rng.uniform(60, 110)
                    h = float(np.clip(h, 8, 165))
                    if hd < HWY_LOW_ZONE:
                        h = min(h, rng.uniform(*HWY_LOW_H))
                    out.append(("bld", z0, (x0, x1, z0, z1, h, pick(rng, STYLE_MIX))))
    for x, z, w, d, h, style in TOWERS:
        if style == "landmark":
            for lo_h, hi_h, scale in LANDMARK_TIERS:
                hw, hd = w * scale / 2, d * scale / 2
                out.append(("tier", z - hd, (x - hw, x + hw, z - hd, z + hd, lo_h, hi_h)))
        else:
            out.append(("bld", z - d / 2, (x - w / 2, x + w / 2, z - d / 2, z + d / 2, float(h), style)))
    return out


def draw_box(sc, x0, x1, z0, z1, h, oid, base=0.0):
    lv = lvl(z0, 10)
    if x1 < 0:
        sc.poly([proj(x1, h, z0), proj(x1, h, z1), proj(x1, base, z1), proj(x1, base, z0)], SIDE[lv], oid)
    elif x0 > 0:
        sc.poly([proj(x0, h, z0), proj(x0, h, z1), proj(x0, base, z1), proj(x0, base, z0)], SIDE[lv], oid)
    if h < CAM_H - 0.5:
        sc.poly([proj(x0, h, z0), proj(x1, h, z0), proj(x1, h, z1), proj(x0, h, z1)], ROOF[lv], oid)
    xl, yt = proj(x0, h, z0)
    xr, yb = proj(x1, base, z0)
    xl = int(round(xl))
    xr = max(xl, int(round(xr)) - 1)
    yt = int(round(yt))
    yb = max(yt, int(round(yb)) - 1)
    sc.rect(xl, yt, xr, yb, FACE[lv], oid)
    return xl, xr, yt, yb


def windows(sc, rng, box, z0, style, lit_out, floors_from=0.0):
    xl, xr, yt, yb = box
    l6 = lvl(z0, 6)
    if FOCAL * BAY_M / z0 < FAR_PX:
        n = int(rng.poisson((xr - xl + 1) * (yb - yt + 1) * FAR_WIN_DENSITY * LIT_SCALE * (0.4 if style == "dark" else 1.0)))
        if n:
            col = LIGHTS[pick(rng, STYLE_COLORS[style])][l6]
            sc.dr.point([(int(rng.integers(xl, xr + 1)), int(rng.integers(yt, yb + 1))) for _ in range(n)], fill=col)
        return
    py = max(2, int(round(FOCAL * FLOOR_M / z0)))
    px = max(2, int(round(FOCAL * BAY_M / z0)))
    ww = 2 if px >= 5 else 1
    wh = 2 if py >= 7 else 1
    if xr - xl < 2 or yb - yt < 3:
        return
    ncol = (xr - xl - 1 - ww) // px + 1
    off = xl + 1 + (xr - xl - 1 - ((ncol - 1) * px + ww)) // 2
    main = pick(rng, STYLE_COLORS[style])
    lit = {}
    unlit = []
    for y in range(yt + max(1, py // 2), yb - wh, py):
        if style == "office":
            p = 0.86 if rng.random() < 0.32 else 0.05
        elif style == "landmark":
            p = 0.9 if rng.random() < 0.6 else 0.1
        elif style == "res":
            p = float(np.clip(0.3 * rng.uniform(0.3, 1.7), 0, 0.85))
        else:
            p = 0.05
        for i in range(ncol):
            x = off + i * px
            cells = [(x + a, y + b) for a in range(ww) for b in range(wh)]
            if rng.random() < p * LIT_SCALE:
                name = main if rng.random() > 0.12 else "warm"
                col = LIGHTS[name][l6]
                lit.setdefault(col, []).extend(cells)
                if z0 < NEAR_DETAIL_Z:
                    lit_out.append((cells, col, SIDE[lvl(z0, 10)]))
            elif z0 < UNLIT_GRID_Z and py >= 3:
                unlit.extend(cells)
    if unlit:
        sc.dr.point(unlit, fill=SIDE[lvl(z0, 10)])
    for col, cells in lit.items():
        sc.dr.point(cells, fill=col)


def draw_building(sc, rng, data, lit_out, aviation):
    x0, x1, z0, z1, h, style = data
    oid = sc.new_id(z0)
    box = draw_box(sc, x0, x1, z0, z1, h, oid)
    windows(sc, rng, box, z0, style, lit_out)
    if z0 < NEAR_DETAIL_Z and h < CAM_H - 10:
        for _ in range(int(rng.integers(0, 3))):
            bw, bd = rng.uniform(4, 9), rng.uniform(4, 8)
            if x1 - x0 < bw + 4 or z1 - z0 < bd + 4:
                break
            bx = rng.uniform(x0 + 2, x1 - bw - 2)
            bz = rng.uniform(z0 + 2, z1 - bd - 2)
            draw_box(sc, bx, bx + bw, bz, bz + bd, h + rng.uniform(2.5, 5.5), oid, base=h)
    if h >= AVIATION_H:
        xl, xr, yt, _ = box
        aviation.append((xl, yt - (1 if h < CAM_H else 0), oid, int(rng.integers(0, 24))))
        if xr - xl > 3:
            aviation.append((xr, yt - (1 if h < CAM_H else 0), oid, int(rng.integers(0, 24))))


def draw_tier(sc, rng, data, lit_out, aviation):
    x0, x1, z0, z1, lo_h, hi_h = data
    oid = sc.new_id(z0)
    box = draw_box(sc, x0, x1, z0, z1, hi_h, oid, base=lo_h)
    windows(sc, rng, box, z0, "landmark", lit_out)
    xl, xr, yt, yb = box
    if hi_h >= LANDMARK_TIERS[-1][1]:
        cx = (xl + xr) // 2
        sx, sy = proj((x0 + x1) / 2, hi_h + SPIRE_M, z0)
        sc.line([(cx, yt), (cx, int(sy))], SIDE[lvl(z0, 10)], oid)
        sc.dr.line([(cx, yt - 1), (cx, yt - 3)], fill=LIGHTS["cool"][1])
        aviation.append((cx, int(sy), oid, 0))
        aviation.append((cx, int(sy) + 6, oid, 12))
        sc.dr.line([(xl, yt), (xr, yt)], fill=LIGHTS["cool"][0])
    else:
        sc.dr.line([(xl, yt), (xr, yt)], fill=LIGHTS["cool"][2])


def draw_park(sc, rng, data):
    xa, xc, za, zc = data
    oid = sc.new_id(za)
    sc.poly([proj(xa, 0, za), proj(xc, 0, za), proj(xc, 0, zc), proj(xa, 0, zc)], PARK, oid)
    for _ in range(6):
        px, py = proj(rng.uniform(xa, xc), 0, rng.uniform(za, zc))
        if 0 <= px < W and 0 <= py < H and LAMPS:
            sc.dr.point((int(px), int(py)), fill=LIGHTS["warm"][lvl(za, 6)])


def hwy_segments(hwy):
    out = []
    s = 0.0
    while s < hwy.length - 1:
        _, z, _, _ = hwy.at(s)
        step = max(5.0, z / 70.0)
        out.append(("hwy", z, (s, min(s + step, hwy.length - 0.5))))
        s += step
    return out


def draw_hwy(sc, hwy, data):
    s0, s1 = data
    xa, za, nxa, nza = hwy.at(s0)
    xb, zb, nxb, nzb = hwy.at(s1)
    if za < 60 or zb < 60:
        return
    z = min(za, zb)
    oid = sc.new_id(z)
    lv = lvl(z, 10)
    la, ra = (xa - nxa * HWY_HALF, za - nza * HWY_HALF), (xa + nxa * HWY_HALF, za + nza * HWY_HALF)
    lb, rb = (xb - nxb * HWY_HALF, zb - nzb * HWY_HALF), (xb + nxb * HWY_HALF, zb + nzb * HWY_HALF)
    sc.poly([proj(la[0], HWY_H, la[1]), proj(ra[0], HWY_H, ra[1]), proj(rb[0], HWY_H, rb[1]), proj(lb[0], HWY_H, lb[1])], ROAD[lv], oid)
    if z < HWY_EDGE_Z:
        edge = ROOF[min(9, lv + 2)]
        sc.line([proj(la[0], HWY_H + 1, la[1]), proj(lb[0], HWY_H + 1, lb[1])], edge, oid)
        sc.line([proj(ra[0], HWY_H + 1, ra[1]), proj(rb[0], HWY_H + 1, rb[1])], edge, oid)
        sc.line([proj(xa, HWY_H + 0.5, za), proj(xb, HWY_H + 0.5, zb)], ROOF[min(9, lv + 1)], oid)
    if np.floor(s1 / HWY_LAMP_M) > np.floor(s0 / HWY_LAMP_M) and z < Z_FAR and LAMPS:
        for ex, ez in (la, ra):
            px, py = proj(ex, HWY_H + 1.5, ez)
            if 0 <= px < W and 0 <= py < H:
                sc.dr.point((int(px), int(py)), fill=LIGHTS["sod"][lvl(z, 6)])


def build_city(rng, hwy, glass):
    sky, stars = sky_and_ground(rng)
    sc = Scene(sky)
    far_carpet(sc, rng)
    near_ground(sc, rng)
    items = gen_buildings(rng, hwy) + hwy_segments(hwy)
    items.sort(key=lambda it: -it[1])
    lit_out = []
    aviation = []
    for kind, _, data in items:
        if kind == "bld":
            draw_building(sc, rng, data, lit_out, aviation)
        elif kind == "tier":
            draw_tier(sc, rng, data, lit_out, aviation)
        elif kind == "park":
            draw_park(sc, rng, data)
        else:
            draw_hwy(sc, hwy, data)
    img = np.asarray(sc.img).copy()
    ids = np.asarray(sc.ids)
    zbuf = np.array(sc.depth)[ids]
    av = [(x, y, ph) for x, y, oid, ph in aviation if 0 <= x < W and 0 <= y < H and ids[y, x] == oid]
    toggles = []
    order = rng.permutation(len(lit_out))
    for i in order:
        cells, on, off = lit_out[i]
        x, y = cells[0]
        if 0 <= x < W and 0 <= y < H and glass[y, x] and (img[y, x] == on).all():
            start = int(rng.integers(0, FRAMES))
            toggles.append((cells, on, off, start, int(rng.integers(12, 40))))
        if len(toggles) >= 14:
            break
    return img, zbuf, av, toggles, stars


def cars_pattern(rng, hwy):
    lanes = []
    for off, direction, period, n in LANES:
        base = np.sort(rng.uniform(0, period, n))
        reps = int(np.ceil(hwy.length / period)) + 1
        lanes.append((off, direction, period, base, reps))
    return lanes


def draw_cars(frame, zbuf, hwy, lanes, t):
    for off, direction, period, base, reps in lanes:
        shift = direction * period * t / FRAMES
        s = ((base[None] + shift) % period + np.arange(reps)[:, None] * period).ravel()
        car = np.tile(np.arange(len(base)), reps)
        keep = (s > 0) & (s < hwy.length - 2)
        s, car = s[keep], car[keep]
        x, z, nx, nz = hwy.at(s)
        px = CAM_X + FOCAL * (x + nx * off) / (z + nz * off)
        zz = z + nz * off
        py = HORIZON + FOCAL * (CAM_H - HWY_H - 0.8) / zz
        for X, Y, Z, k in zip(px, py, zz, car):
            xi, yi = int(X), int(Y)
            if not (0 <= xi < W and 0 <= yi < GLASS_Y1) or zbuf[yi, xi] < Z - 30:
                continue
            l6 = lvl(Z, 6)
            if CAR_BODY is not None:
                body = CAR_BODY[(int(k) * 3 + int(off)) % len(CAR_BODY)]
                frame[yi, xi] = body
                if Z < 900 and 0 <= xi - direction < W and zbuf[yi, xi - direction] >= Z - 30:
                    frame[yi, xi - direction] = body
                if Z < 1400:
                    frame[yi, xi + direction if 0 <= xi + direction < W else xi] = RED[l6] if direction > 0 else HEADL[l6]
                continue
            if direction > 0:
                frame[yi, xi] = RED[l6]
                if Z < 1400 and yi + 1 < GLASS_Y1 and zbuf[yi + 1, xi] >= Z - 30:
                    frame[yi + 1, xi] = TAIL_REFL
            else:
                frame[yi, xi] = HEADL[l6]


def shift(a, dy, dx):
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def sprite(dr, rows, x, y, cmap):
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch in cmap:
                dr.point((x + i, y + j), fill=cmap[ch])


def leaf_mask(cx, cy, rx, ry, ang):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    a = np.radians(ang)
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ex = rx * np.cos(t)
    ey = ry * np.sin(t) * (1 - 0.25 * np.cos(t))
    pts = [(cx + u * np.cos(a) - v * np.sin(a), cy + u * np.sin(a) + v * np.cos(a)) for u, v in zip(ex, ey)]
    d.polygon(pts, fill=255)
    for k, u in enumerate((-0.45, 0.0, 0.45)):
        for side in (-1, 1):
            ux, uy = u * rx, side * ry * 0.95
            bx, by = u * rx * 0.6, side * ry * 0.35
            p1 = (cx + ux * np.cos(a) - uy * np.sin(a), cy + ux * np.sin(a) + uy * np.cos(a))
            p2 = (cx + bx * np.cos(a) - by * np.sin(a), cy + bx * np.sin(a) + by * np.cos(a))
            d.line([p1, p2], fill=0, width=1)
    rib = [(cx - rx * 0.9 * np.cos(a), cy - rx * 0.9 * np.sin(a)), (cx + rx * 0.8 * np.cos(a), cy + rx * 0.8 * np.sin(a))]
    return np.asarray(m) > 0, rib


def fwd(x, y, r):
    return (CAM_X + (x - CAM_X) * r, HORIZON + (y - HORIZON) * r)


def floor_y(r):
    return int(round(HORIZON + (FLOOR_Y - HORIZON) * r))


def dither_pick(level, pal, xs, ys):
    idx = np.clip(np.floor(level + BAYER[ys % 4, xs % 4]).astype(int), 0, len(pal) - 1)
    return np.array(pal, np.uint8)[idx]


def room_surfaces(arr, rng):
    ys, xs = np.mgrid[0:H, 0:W]
    yc, xc = ys + 0.5, xs + 0.5
    rf = np.maximum((yc - HORIZON) / (FLOOR_Y - HORIZON), 1e-3)
    bx = CAM_X + (xc - CAM_X) / rf
    peak, fade, jit, smooth = REFL
    cols = 1.0 - jit * np.convolve(rng.random(W + smooth - 1), np.ones(smooth) / smooth, "valid")
    pane = (xs > CURTAIN[1] + 1) & (xs < CORNER_X - 4)
    for mx in MULLIONS:
        pane &= ~((xs >= mx) & (xs < mx + 3))
    level = np.where(pane, peak * cols[xs] * np.exp(-(yc - FLOOR_Y) / fade), 0.0)
    col = dither_pick(level, [IC["floor%d" % i] for i in range(6)], xs, ys)
    x0, x1, r0 = RUG
    share, lit_d, lit_pk = RUG_TEX
    v = (1.0 / r0 - 1.0 / rf) * FOCAL
    rug = (bx >= x0) & (bx < x1) & (v >= 0) & (ys >= FLOOR_Y)
    rl = 1.0 + lit_pk * np.exp(-np.maximum(v, 0.0) / lit_d) + (rng.random((H, W)) < share)
    rc = dither_pick(rl, [IC["rug%d" % i] for i in range(4)], xs, ys)
    rc[rug & ~np.roll(rug, 1, axis=0)] = IC["rug3"]
    rc[rug & ~(np.roll(rug, 1, axis=1) & np.roll(rug, -1, axis=1))] = IC["rug0"]
    col[rug] = rc[rug]
    fl = ys >= FLOOR_Y
    arr[fl, :3] = col[fl]
    rw = np.maximum((xc - CAM_X) / (CORNER_X - CAM_X), 1e-3)
    yw = HORIZON + (yc - HORIZON) / rw
    right = xs >= CORNER_X + 3
    ceil = right & (yw < CEIL_Y)
    wall = right & (yw >= CEIL_Y) & (yw < FLOOR_Y)
    u = (1.0 - 1.0 / rw) * FOCAL
    shelf_y, sr0, sr1 = SHELF[:3]
    pk, side_f, up_f, down_f = SHELF_WASH
    dh = np.maximum(np.maximum((1.0 - 1.0 / sr0) * FOCAL - u, u - (1.0 - 1.0 / sr1) * FOCAL), 0.0)
    dv = yw - shelf_y
    lev = pk * np.exp(-dh / side_f) * np.exp(-np.abs(dv) / np.where(dv < 0, up_f, down_f))
    ppk, pxw, pw0, spread, pfall = PLANT_WASH
    pu = (1.0 - (CORNER_X - CAM_X) / (pxw - CAM_X)) * FOCAL
    hgt = np.maximum(FLOOR_Y - yw, 0.0)
    lev += ppk * np.exp(-((u - pu) / (pw0 + spread * hgt)) ** 2) * np.exp(-hgt / pfall)
    lpk, lr, ly, lfall = LAMP_WASH
    lev += lpk * np.exp(-np.hypot((1.0 / lr - 1.0 / rw) * FOCAL, yw - ly) / lfall)
    wc = dither_pick(lev, [IC["wall%d" % i] for i in range(6)], xs, ys)
    wc[yw >= FLOOR_Y - SHADOW_GAP] = IC["edge"]
    arr[wall, :3] = wc[wall]
    arr[ceil, :3] = IC["ceil"]
    arr[fl | wall | ceil, 3] = 255


def ledge_snow(d, c, rng):
    noise = value_noise(rng, 1, W, 1, 9)[0]
    edges = (WALL_L + 3,) + tuple(m for mx in MULLIONS for m in (mx, mx + 3)) + (CORNER_X - 4,)
    base, amp, drift, fall = LEDGE_SNOW
    for x0, x1 in zip(edges[::2], edges[1::2]):
        for x in range(x0, x1):
            hs = int(round(base + amp * noise[x] + drift * (np.exp(-(x - x0) / fall) + np.exp(-(x1 - 1 - x) / fall))))
            d.line([(x, GLASS_Y1 - hs), (x, GLASS_Y1 - 1)], fill=c["snow1"])
            d.point((x, GLASS_Y1 - hs), fill=c["snow2"])
            d.point((x, GLASS_Y1 - 1), fill=c["snow0"])


def ledge_wet(d, c, rng):
    edges = (WALL_L + 3,) + tuple(m for mx in MULLIONS for m in (mx, mx + 3)) + (CORNER_X - 4,)
    for x0, x1 in zip(edges[::2], edges[1::2]):
        d.line([(x0, GLASS_Y1 - 1), (x1 - 1, GLASS_Y1 - 1)], fill=c["wet"])
        for x in range(x0, x1):
            if rng.random() < 0.12:
                d.point((x, GLASS_Y1 - 1), fill=c["wet_hi"])


def build_room():
    rng = np.random.default_rng(SEED + 1)
    c = {k: v + (255,) for k, v in IC.items()}
    arr = np.zeros((H, W, 4), np.uint8)
    room_surfaces(arr, rng)
    back = Image.fromarray(arr)
    d = ImageDraw.Draw(back)
    d.rectangle((0, 0, CORNER_X + 2, CEIL_Y - 1), fill=c["ceil"])
    d.rectangle((0, CEIL_Y - 2, CORNER_X + 2, CEIL_Y - 1), fill=c["frame"])
    d.rectangle((0, CEIL_Y, WALL_L - 1, FLOOR_Y - 1), fill=c["ceil"])
    d.rectangle((WALL_L, CEIL_Y, WALL_L + 2, GLASS_Y1 - 1), fill=c["frame"])
    for mx in MULLIONS:
        d.rectangle((mx, CEIL_Y, mx + 2, GLASS_Y1 - 1), fill=c["frame"])
        d.line([(mx, CEIL_Y), (mx, GLASS_Y1 - 1)], fill=c["frame_rim"])
    d.rectangle((CORNER_X - 4, CEIL_Y - 2, CORNER_X + 2, FLOOR_Y - 1), fill=c["frame"])
    d.line([(CORNER_X - 4, CEIL_Y), (CORNER_X - 4, GLASS_Y1 - 1)], fill=c["frame_rim"])
    d.rectangle((WALL_L, GLASS_Y1, CORNER_X - 5, FLOOR_Y - 1), fill=c["frame"])
    d.line([(WALL_L + 3, GLASS_Y1), (CORNER_X - 5, GLASS_Y1)], fill=c["edge_hi"])
    if LEDGE == "snow":
        ledge_snow(d, c, rng)
    elif LEDGE == "wet":
        ledge_wet(d, c, rng)
    x0, x1 = CURTAIN
    for x in range(x0, x1 + 1):
        tone = max(0, min(3, int(round(1.6 + 1.5 * np.sin((x - x0) * 0.85 + 0.4)))))
        d.line([(x, CEIL_Y), (x, FLOOR_Y + 1)], fill=c["cur%d" % tone])
    d.line([(x1 + 1, CEIL_Y), (x1 + 1, FLOOR_Y)], fill=c["cur4"])
    d.rectangle((x0, CEIL_Y, x1 + 1, CEIL_Y + 1), fill=c["cur0"])

    shelf_y, sr0, sr1, sdep, sth = SHELF
    fx = CORNER_X - sdep
    stop = shelf_y - sth
    for r0, r1, bh, bcol, band in BOOKS:
        q = [fwd(fx + 1, stop - bh, r0), fwd(fx + 1, stop - bh, r1), fwd(fx + 1, stop, r1), fwd(fx + 1, stop, r0)]
        d.polygon(q, fill=c[bcol])
        d.line([q[0], q[3]], fill=c["desk0"])
        if band:
            d.line([fwd(fx + 1, stop - bh + band, r0), fwd(fx + 1, stop - bh + band, r1)], fill=c["bk_band"])
    pr0, pr1, phh = SHELF_POT
    q = [fwd(fx + 3, stop - phh, pr0), fwd(fx + 3, stop - phh, pr1), fwd(fx + 3, stop, pr1), fwd(fx + 3, stop, pr0)]
    d.polygon(q, fill=c["tc0"])
    d.line([q[0], q[1]], fill=c["tc1"])
    qx, qy = int(q[0][0]), int(q[0][1])
    for dx, dy in ((0, -2), (3, -4), (6, -3), (2, -6), (5, -7), (8, -5)):
        d.rectangle((qx + dx, qy + dy, qx + dx + 1, qy + dy + 1), fill=c["leaf2"])
        d.point((qx + dx, qy + dy), fill=c["leaf_rim"])
    under = [fwd(CORNER_X, shelf_y, sr0), fwd(CORNER_X, shelf_y, sr1), fwd(fx, shelf_y, sr1), fwd(fx, shelf_y, sr0)]
    face = [fwd(fx, stop, sr0), fwd(fx, stop, sr1), fwd(fx, shelf_y, sr1), fwd(fx, shelf_y, sr0)]
    d.polygon(under, fill=c["sh_under"])
    d.line([under[0], under[1]], fill=c["led"])
    d.polygon(face, fill=c["sh_face"])
    d.line([face[0], face[1]], fill=c["sh_hi"])
    d.polygon([fwd(fx, stop, sr1), fwd(CORNER_X, stop, sr1), fwd(CORNER_X, shelf_y, sr1), fwd(fx, shelf_y, sr1)], fill=c["desk0"])
    for vr, ln, phs in VINES:
        vx, vy = fwd(fx, stop, vr)
        vx, vy = int(vx), int(vy)
        for k in range(ln):
            x = vx + int(round(1.2 * np.sin(k * 0.22 + phs)))
            d.point((x, vy + k), fill=c["leaf1"])
            if k % 4 == 1:
                lx = x + (1 if (k // 4) % 2 else -2)
                d.rectangle((lx, vy + k, lx + 1, vy + k + 1), fill=c["leaf2"])
                d.point((lx + (k // 4) % 2, vy + k + 1), fill=c["leaf_rim"])

    dy0, dy1 = DESK_Y
    desk = [(DESK_X0, dy0), (CORNER_X, dy0), fwd(CORNER_X, dy0, DESK_R), fwd(DESK_X0, dy0, DESK_R)]
    d.polygon(desk, fill=c["desk1"])
    d.line([(DESK_X0, dy0), (CORNER_X, dy0)], fill=c["desk0"])
    mr = (dy1 - 1 - HORIZON) / (dy0 + 2 - HORIZON)
    mat = [(MAT_X[0], dy0 + 2), (MAT_X[1], dy0 + 2), fwd(MAT_X[1], dy0 + 2, mr), fwd(MAT_X[0], dy0 + 2, mr)]
    d.polygon(mat, fill=c["desk_c1"])
    d.line([mat[0], mat[1]], fill=c["desk_c2"])
    px, py = LAMP_POOL
    for rx, ry, col in ((42, 5, "desk2"), (27, 4, "desk3"), (13, 3, "desk4")):
        d.ellipse((px - rx, py - ry, px + rx, py + ry), fill=c[col])
    ex0, ex1 = int(desk[3][0]), int(desk[2][0])
    d.rectangle((ex0, dy1 + 1, ex1, dy1 + DESK_EDGE), fill=c["edge"])
    d.line([(ex0, dy1 + 1), (ex1, dy1 + 1)], fill=c["edge_hi"])
    d.line([(px - 36, dy1 + 1), (px + 36, dy1 + 1)], fill=c["edge_w"])
    ly0 = dy1 + DESK_EDGE + 1
    fy = floor_y(DESK_R)
    d.rectangle((DESK_X0 + 6, ly0, DESK_X0 + 8, FLOOR_Y + 1), fill=c["m0"])
    for lx in DESK_LEGS:
        d.rectangle((lx, ly0, lx + 3, fy), fill=c["m1"])
        d.line([(lx, ly0), (lx, fy)], fill=c["m2"])

    bx0, by0, bx1, by1 = BIN
    d.polygon([(bx0, by0), (bx1, by0), (bx1 - 2, by1), (bx0 + 2, by1)], fill=c["m1"])
    for x in range(bx0 + 3, bx1 - 1, 3):
        d.line([(x, by0 + 2), (x, by1 - 1)], fill=c["m2"])
    d.line([(bx0, by0), (bx1, by0)], fill=c["m3"])
    d.point([(bx0 + 4, by0 - 1), (bx0 + 5, by0 - 1), (bx0 + 5, by0 - 2), (bx0 + 9, by0 - 1), (bx0 + 10, by0 - 2), (bx0 + 11, by0 - 1)], fill=c["paper"])
    sprite(d, CAN_CRUSHED, CRUSHED_POS[0], CRUSHED_POS[1], {k: c["can_" + k] for k in "LSsmBbYRH"})
    s0x, s0y, s1x, s1y = STRIP
    d.line([(404, ly0), (405, 252), (409, 264), (s0x + 2, s0y)], fill=c["m1"])
    d.rectangle((s0x, s0y, s1x, s1y), fill=c["m2"])
    d.line([(s0x, s0y), (s1x, s0y)], fill=c["m3"])
    d.point((s1x - 2, s0y + 1), fill=c["ph_r"])

    sx, sy, sw, sh = MAIN_SCR
    mx_ = sx + sw // 2
    d.rectangle((sx - 1, sy - 1, sx + sw, sy + sh + 1), fill=c["m0"])
    d.rectangle((mx_ - 4, sy + sh + 2, mx_ + 3, dy0 - 4), fill=c["m1"])
    d.line([(mx_ - 4, sy + sh + 2), (mx_ - 4, dy0 - 4)], fill=c["m2"])
    d.polygon([(mx_ - 16, dy0 - 3), (mx_ + 15, dy0 - 3), (mx_ + 18, dy0 + 1), (mx_ - 19, dy0 + 1)], fill=c["m2"])
    d.line([(mx_ - 16, dy0 - 3), (mx_ + 15, dy0 - 3)], fill=c["m3"])

    phx, phy, phw, phh = PHONE
    d.polygon([(phx + 2, phy + phh), (phx + phw - 3, phy + phh), (phx + phw, dy0 + 2), (phx - 1, dy0 + 2)], fill=c["m2"])
    d.rounded_rectangle((phx, phy, phx + phw - 1, phy + phh - 1), radius=2, fill=c["m0"])
    d.line([(phx + 1, phy), (phx + phw - 2, phy)], fill=c["m3"])
    lgx, lgy = LEDGER
    d.rectangle((lgx, lgy, lgx + 17, lgy + 3), fill=c["m0"])
    d.rectangle((lgx, lgy, lgx + 9, lgy + 3), fill=c["can_s"])
    d.line([(lgx, lgy), (lgx + 9, lgy)], fill=c["can_L"])
    d.point((lgx + 8, lgy + 2), fill=c["can_m"])
    d.line([(lgx + 11, lgy + 1), (lgx + 15, lgy + 1)], fill=c["lg_scr"])

    canx, cany = CAN_POS
    d.ellipse((canx - 2, cany + len(CAN) - 2, canx + 10, cany + len(CAN) + 1), fill=c["desk0"])
    sprite(d, CAN, canx, cany, {k: c["can_" + k] for k in "LSsmBbYRH"})
    tox, toy = TOY_POS
    d.ellipse((tox - 1, toy + 8, tox + 18, toy + 11), fill=c["desk2"])
    sprite(d, CLAWD, tox, toy, {"#": c["cl"], "k": c["cl_eye"]})
    for j, row in enumerate(CLAWD):
        for i, ch in enumerate(row):
            if ch != "#":
                continue
            p = (tox + i, toy + j)
            if j <= 1:
                d.point(p, fill=c["cl_hi"])
            elif 6 <= j < 8:
                d.point(p, fill=c["cl_sh"])
            elif j >= 8:
                d.point(p, fill=c["cl_dk"])
            if (i == len(row) - 1 or row[i + 1] != "#") and j < 8:
                d.point(p, fill=c["cl_sh"])

    lbx, lby = LAMP_BASE
    ex, ey = lbx - 2, lby - 50
    hx2, hy2 = lbx - 26, lby - 60
    d.rectangle((lbx - 8, lby - 2, lbx + 8, lby + 1), fill=c["m1"])
    d.line([(lbx - 8, lby - 2), (lbx + 8, lby - 2)], fill=c["m3"])
    d.line([(lbx, lby - 2), (ex, ey)], fill=c["m1"], width=2)
    d.line([(lbx - 1, lby - 3), (ex - 1, ey)], fill=c["m3"])
    d.line([(ex, ey), (hx2, hy2)], fill=c["m1"], width=2)
    d.line([(ex, ey - 1), (hx2, hy2 - 1)], fill=c["m3"])
    d.ellipse((ex - 3, ey - 3, ex + 3, ey + 3), fill=c["m2"])
    shade = [(lbx - 35, lby - 66), (lbx - 24, lby - 63), (lbx - 20, lby - 50), (lbx - 47, lby - 46)]
    d.polygon(shade, fill=c["m1"])
    d.line([shade[0], shade[1]], fill=c["m3"])
    d.line([(lbx - 46, lby - 47), (lbx - 21, lby - 51)], fill=c["lamp_in"])
    d.line([(lbx - 42, lby - 46), (lbx - 26, lby - 49)], fill=c["bulb"])

    p0x, p0y, p1x, p1y = POT
    stem = ((p0x + p1x) // 2, p0y)
    for lcx, lcy, rx, ry, ang in LEAVES:
        a = np.radians(ang)
        d.line([stem, (lcx - int(rx * 0.7 * np.cos(a)), lcy - int(rx * 0.7 * np.sin(a)))], fill=c["leaf1"])
    d.polygon([(p0x, p0y), (p1x, p0y), (p1x - 4, p1y), (p0x + 4, p1y)], fill=c["m1"])
    d.rectangle((p0x - 2, p0y - 2, p1x + 2, p0y + 1), fill=c["m2"])
    d.line([(p0x - 2, p0y - 2), (p1x + 2, p0y - 2)], fill=c["m3"])
    d.line([(p0x + 1, p0y + 2), (p0x + 4, p1y)], fill=c["m2"])
    arr = np.asarray(back).copy()
    for lcx, lcy, rx, ry, ang in LEAVES:
        m, rib = leaf_mask(lcx, lcy, rx, ry, ang)
        a = np.radians(ang)
        yy, xx = np.nonzero(m)
        v = -(xx - lcx) * np.sin(a) + (yy - lcy) * np.cos(a)
        arr[yy[v > 0], xx[v > 0], :3] = IC["leaf0"]
        arr[yy[v <= 0], xx[v <= 0], :3] = IC["leaf1"]
        arr[yy, xx, 3] = 255
        rm = Image.new("L", (W, H), 0)
        ImageDraw.Draw(rm).line(rib, fill=255)
        arr[(np.asarray(rm) > 0) & m, :3] = IC["leaf2"]
        edge = m & ~(shift(m, 1, 0) & shift(m, -1, 0) & shift(m, 0, 1) & shift(m, 0, -1))
        arr[edge & ~shift(m, 1, 0), :3] = IC["leaf_rim"]
        arr[edge & ~shift(m, 0, 1), :3] = IC["leaf_w"]

    front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    f = ImageDraw.Draw(front)
    hx_, hy_ = HEAD
    f.rounded_rectangle((hx_ - 36, hy_ + 40, hx_ + 36, hy_ + 96), radius=9, fill=c["ch1"], outline=c["ch2"])
    f.line([(hx_ - 27, hy_ + 40), (hx_ + 27, hy_ + 40)], fill=c["ch3"])
    f.rectangle((hx_ - 30, hy_ + 70, hx_ + 30, hy_ + 75), fill=c["ch2"])
    f.rectangle((hx_ - 42, hy_ + 92, hx_ + 42, hy_ + 98), fill=c["ch0"])
    f.line([(hx_ - 42, hy_ + 92), (hx_ + 42, hy_ + 92)], fill=c["ch2"])
    f.rectangle((hx_ - 2, hy_ + 99, hx_ + 1, CHAIR_BASE - 1), fill=c["m1"])
    f.line([(hx_ - 2, hy_ + 99), (hx_ - 2, CHAIR_BASE - 1)], fill=c["m3"])
    for lx, ly in ((-30, 5), (30, 5), (-16, 7), (16, 7), (0, 6)):
        f.line([(hx_, CHAIR_BASE), (hx_ + lx, CHAIR_BASE + ly)], fill=c["m1"], width=2)
        f.rectangle((hx_ + lx - 1, CHAIR_BASE + ly, hx_ + lx + 2, CHAIR_BASE + ly + 1), fill=c["m0"])
        f.point((hx_ + lx, CHAIR_BASE + ly), fill=c["m3"])
    return arr, np.asarray(front).copy()


def gen_snow(rng):
    layers = []
    for n, k, size, col in SNOW_LAYERS:
        layers.append((rng.uniform(WALL_L, CORNER_X, n), rng.uniform(0, SNOW_SPAN, n), rng.uniform(0.4, 1.6, n),
                       rng.integers(1, 4, n), rng.uniform(0, 2 * np.pi, n), k, size, IC[col]))
    return layers


def gen_rain(rng):
    layers = []
    for n, k, length, col in RAIN_LAYERS:
        layers.append((rng.uniform(WALL_L, CORNER_X + SNOW_SPAN * RAIN_SLANT, n), rng.uniform(0, SNOW_SPAN, n), k, length, IC[col]))
    return layers


def draw_rain(frame, layers, t):
    for x0, y0, k, length, col in layers:
        ys = (y0 + k * SNOW_SPAN * t / FRAMES) % SNOW_SPAN
        for j in range(length):
            y = (CEIL_Y + ys - j).astype(int)
            x = np.round(x0 - (ys - j) * RAIN_SLANT).astype(int)
            ok = (y >= CEIL_Y) & (y < GLASS_Y1) & (x >= WALL_L) & (x < CORNER_X)
            frame[y[ok], x[ok]] = col


def gen_drops(rng, glass):
    n, slide = DROPS
    ys, xs = np.nonzero(glass[: GLASS_Y1 - 2])
    pick_i = rng.choice(len(ys), n, replace=False)
    still = [(int(xs[i]), int(ys[i])) for i in pick_i[slide:]]
    moving = [(int(xs[i]), int(rng.integers(CEIL_Y, GLASS_Y1 - 40)), int(rng.integers(0, FRAMES))) for i in pick_i[:slide]]
    return still, moving


def drop_px(frame, x, y, lift):
    c = frame[y, x].astype(int)
    frame[y, x] = (c + (255 - c) * DROP_TONE[0]).astype(np.uint8) if lift else (c * DROP_TONE[1]).astype(np.uint8)


def draw_drops(frame, drops, glass, t):
    still, moving = drops
    for x, y in still:
        if glass[y + 1, x]:
            drop_px(frame, x, y + 1, False)
        drop_px(frame, x, y, True)
    for x, y0, ph in moving:
        y = y0 + ((t + ph) % FRAMES) * 40 // FRAMES
        for j in range(3):
            if glass[y - j, x]:
                drop_px(frame, x, y - j, j == 0)


def draw_snow(frame, layers, t):
    for x0, y0, amp, m, phs, k, size, col in layers:
        y = (CEIL_Y + (y0 + k * SNOW_SPAN * t / FRAMES) % SNOW_SPAN).astype(int)
        x = np.round(x0 + amp * np.sin(2 * np.pi * m * t / FRAMES + phs)).astype(int)
        ok = (y <= GLASS_Y1 - size) & (x >= 0) & (x <= W - size)
        for dy in range(size):
            for dx in range(size):
                frame[y[ok] + dy, x[ok] + dx] = col


def gen_code(rng):
    lines = []
    indent = 0
    pal = ("c_kw", "c_fn", "c_txt", "c_str", "c_num", "c_pun", "c_dim", "c_red")
    for i in range(CODE_LINES):
        r = rng.random()
        if r < 0.08:
            lines.append((0, ()))
            continue
        if r < 0.2 or indent == 0:
            toks = ((3, "c_kw"), (0, None), (int(rng.integers(5, 10)), "c_fn"), (1, "c_pun"), (int(rng.integers(3, 9)), "c_txt"), (2, "c_pun"))
            lines.append((indent, toks))
            indent = min(indent + 1, 3)
            continue
        if r < 0.32:
            lines.append((indent, ((int(rng.integers(10, 30)), "c_dim"),)))
            continue
        if r < 0.45:
            lines.append((indent, ((2, "c_kw"), (0, None), (int(rng.integers(4, 9)), "c_txt"), (0, None), (2, "c_pun"), (0, None), (int(rng.integers(2, 5)), "c_num"), (1, "c_pun"))))
            indent = min(indent + 1, 3)
            continue
        if r < 0.58:
            lines.append((indent, ((6, "c_kw"), (0, None), (int(rng.integers(4, 12)), "c_txt"))))
            indent = max(indent - 1, 0)
            continue
        toks = [(int(rng.integers(3, 8)), "c_txt"), (0, None), (1, "c_pun"), (0, None), (int(rng.integers(4, 9)), "c_fn"), (1, "c_pun")]
        toks.append((int(rng.integers(3, 10)), pal[int(rng.choice((2, 3, 4, 3)))]))
        toks.append((1, "c_pun"))
        lines.append((indent, tuple(toks)))
    return lines


def put_tokens(frame, x, y, toks, xmax):
    for n, col in toks:
        if col is None:
            x += 1
            continue
        x1 = min(x + n, xmax)
        if x1 > x:
            frame[y, x:x1] = IC[col]
        x = x1 + 1
        if x >= xmax:
            break


def draw_main_screen(frame, code, t):
    sx, sy, sw, sh = MAIN_SCR
    split = sx + MAIN_SPLIT
    frame[sy:sy + sh, sx:sx + sw] = IC["scr_bg"]
    frame[sy:sy + 5, sx:sx + sw] = IC["scr_tab"]
    frame[sy + sh - 3:sy + sh, sx:sx + sw] = IC["scr_tab"]
    frame[sy + sh - 2, sx + 3:sx + 9] = IC["t_or"]
    frame[sy + sh - 2, sx + 12:sx + 26] = IC["c_dim"]
    frame[sy + 5:sy + sh - 3, split] = IC["scr_tab"]
    first = t // CODE_STEP
    nvis = (sh - 9) // 3
    cur = nvis - 3
    panes = ((sx, split, 0, False), (split + 1, sx + sw - 9, PANE_OFFSET, True))
    for x0, x1, off, active in panes:
        frame[sy:sy + 5, x0 + 2:x0 + 30] = IC["scr_tab_on"]
        frame[sy + 2, x0 + 6:x0 + 22] = IC["c_txt" if active else "c_dim"]
        if active:
            frame[sy, x0 + 2:x0 + 30] = IC["t_or"]
        frame[sy + 5:sy + sh - 3, x0:x0 + 8] = IC["scr_gut"]
        for i in range(nvis):
            ind, toks = code[(first + off + i) % CODE_LINES]
            y = sy + 6 + i * 3
            if active and i == cur:
                frame[y - 1:y + 2, x0 + 8:x1] = IC["scr_line"]
            frame[y, x0 + 2:x0 + 5 + (i % 3 == 0)] = IC["c_dim"]
            put_tokens(frame, x0 + 11 + ind * 3, y, toks, x1 - 2)
    mini = sx + sw - 8
    for i in range(nvis):
        ind, toks = code[(first + PANE_OFFSET + i) % CODE_LINES]
        if toks:
            ln = min(7, sum(n for n, _ in toks) // 5 + 1)
            frame[sy + 6 + i * 3, mini + ind:mini + min(7, ind + ln)] = IC["scr_mini"]
    if (t // 6) % 2 == 0:
        x0 = split + 1
        ind, toks = code[(first + PANE_OFFSET + cur) % CODE_LINES]
        ln = sum(n + 1 for n, _ in toks)
        x = min(x0 + 11 + ind * 3 + ln, sx + sw - 12)
        frame[sy + 5 + cur * 3:sy + 8 + cur * 3, x] = IC["c_txt"]


def draw_phone(frame, t):
    x, y, w, h = PHONE
    x0, y0 = x + 1, y + 2
    frame[y0:y0 + h - 5, x0:x0 + w - 2] = IC["ph_bg"]
    for gy in (4, 9, 14):
        frame[y0 + gy, x0:x0 + w - 2] = IC["ph_grid"]
    period, drop = PHONE_LIVE
    down = drop if (t // period) % 2 else 0
    last = len(PHONE_CANDLES) - 1
    for i, (dx, bt, bb, wt, wb, col) in enumerate(PHONE_CANDLES):
        if i == last:
            bt, wt = bt + down, wt + down
        frame[y0 + wt:y0 + wb + 1, x0 + dx] = IC[col]
        frame[y0 + bt:y0 + bb + 1, x0 + dx:x0 + dx + 2] = IC[col]


def person_layer(t):
    nod = 1 if (t % NOD_PERIOD) < NOD_FRAMES else 0
    hx, hy = HEAD
    hy += nod
    img = Image.new("RGB", (W, H), (0, 0, 0))
    m = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(m)
    di = ImageDraw.Draw(img)
    c = IC
    body_y = HEAD[1]
    torso = [(hx - 42, body_y + 62), (hx - 40, body_y + 38), (hx - 31, body_y + 26), (hx - 16, body_y + 20),
             (hx + 15, body_y + 20), (hx + 30, body_y + 26), (hx + 39, body_y + 38), (hx + 41, body_y + 62)]
    larm = [(hx - 40, body_y + 32), (hx - 47, body_y + 56), (hx - 44, body_y + 68), (hx - 34, body_y + 66), (hx - 32, body_y + 40)]
    rarm = [(2 * hx - x, y) for x, y in larm]
    for poly in (torso, larm, rarm):
        dm.polygon(poly, fill=1)
        di.polygon(poly, fill=c["hood1"])
    di.polygon([(hx - 47, body_y + 56), (hx - 44, body_y + 68), (hx - 34, body_y + 66), (hx - 38, body_y + 54)], fill=c["hood0"])
    di.polygon([(2 * hx + 47, body_y + 56), (2 * hx - hx + 44 + hx - hx, body_y + 68), (hx + 34, body_y + 66), (hx + 38, body_y + 54)], fill=c["hood0"])
    di.line([(hx, body_y + 30), (hx, body_y + 44)], fill=c["hood0"])
    dm.ellipse((hx - 17, body_y + 13, hx + 16, body_y + 31), fill=1)
    di.ellipse((hx - 17, body_y + 13, hx + 16, body_y + 31), fill=c["hood2"])
    di.arc((hx - 13, body_y + 15, hx + 12, body_y + 29), 200, 340, fill=c["hood1"])
    dm.rectangle((hx - 6, hy + 11, hx + 5, hy + 18), fill=2)
    di.rectangle((hx - 6, hy + 11, hx + 5, hy + 18), fill=c["neck"])
    dm.ellipse((hx - 14, hy - 15, hx + 13, hy + 14), fill=3)
    di.ellipse((hx - 14, hy - 15, hx + 13, hy + 14), fill=c["hair"])
    for dx, dy in ((-6, -11), (-2, -13), (3, -12), (7, -9), (-9, -6), (9, -3), (-4, -8), (5, -6)):
        di.point((hx + dx, hy + dy), fill=c["hair_hi"])
    dm.arc((hx - 16, hy - 18, hx + 15, hy + 10), 195, 345, fill=4, width=2)
    di.arc((hx - 16, hy - 18, hx + 15, hy + 10), 195, 345, fill=c["ph"], width=2)
    di.arc((hx - 16, hy - 18, hx + 15, hy + 10), 205, 335, fill=c["ph_hi"], width=1)
    for x0 in (hx - 18, hx + 12):
        dm.rounded_rectangle((x0, hy - 3, x0 + 6, hy + 11), radius=2, fill=4)
        di.rounded_rectangle((x0, hy - 3, x0 + 6, hy + 11), radius=2, fill=c["ph"])
    di.line([(hx - 18, hy - 1), (hx - 18, hy + 9)], fill=c["ph_hi"])
    di.line([(hx + 18, hy - 1), (hx + 18, hy + 9)], fill=c["ph_hi"])
    return np.asarray(img).copy(), np.asarray(m).copy()


def apply_person(frame, t):
    col, mk = person_layer(t)
    mask = mk > 0
    sx, sy, sw, sh = MAIN_SCR
    emit = np.zeros((H, W), bool)
    emit[sy:sy + sh, sx:sx + sw] = True
    frame[mask] = col[mask]
    rim_s = np.zeros((H, W), bool)
    rim_w = np.zeros((H, W), bool)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        outside = mask & ~shift(mask, dy, dx)
        rim_s |= outside & shift(emit, dy, dx)
        rim_w |= outside & ~shift(emit, dy, dx)
    hair = mk == 3
    frame[rim_w & (mk != 4)] = IC["hood3"]
    frame[rim_w & (mk == 4)] = IC["ph_hi"]
    frame[rim_s] = IC["rim0"]
    top = rim_s & ~shift(mask, 1, 0)
    frame[top & (hair | (mk == 4))] = IC["rim1"]
    return mask


def corner_mask():
    m = np.zeros((H, W), bool)
    for row, n in enumerate(CORNER_STEPS):
        for y in (row, H - 1 - row):
            m[y, :n] = True
            m[y, W - n:] = True
    return m


def composite(frame, layer):
    a = layer[..., 3] > 0
    frame[a] = layer[a, :3]


def render(rng):
    hwy = Highway()
    back, front = build_room()
    glass = back[..., 3] == 0
    city, zbuf, aviation, toggles, stars = build_city(rng, hwy, glass)
    lanes = cars_pattern(rng, hwy)
    code = gen_code(rng)
    flakes = gen_snow(np.random.default_rng(SEED + 3))
    rain = gen_rain(np.random.default_rng(SEED + 4))
    drops = gen_drops(np.random.default_rng(SEED + 5), glass)
    twinkle = [(x, y, col) for x, y, col in stars[:STAR_TWINKLE] if (city[y, x] == col).all()]
    frames = []
    for t in range(FRAMES):
        f = city.copy()
        for cells, on, off, start, length in toggles:
            if (t - start) % FRAMES < length:
                for x, y in cells:
                    f[y, x] = off
        for x, y, ph in aviation:
            if (t + ph) % 24 < 6:
                f[y, x] = RED[0]
        for i, (x, y, col) in enumerate(twinkle):
            if (t + i * 11) % 32 < 4:
                f[y, x] = city[y, x - 1]
        draw_cars(f, zbuf, hwy, lanes, t)
        if PRECIP == "snow":
            draw_snow(f, flakes, t)
        elif PRECIP == "rain":
            draw_rain(f, rain, t)
            draw_drops(f, drops, glass, t)
        composite(f, back)
        draw_main_screen(f, code, t)
        draw_phone(f, t)
        apply_person(f, t)
        composite(f, front)
        frames.append(f)
    return frames


def merge_colors(keys, clear, uniq):
    counts = np.bincount(np.searchsorted(uniq, keys[:, ~clear]).ravel(), minlength=len(uniq)).astype(float)
    rgb = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1).astype(float)
    target = np.arange(len(uniq))
    alive = np.ones(len(uniq), bool)
    dist = ((rgb[:, None] - rgb[None]) ** 2).sum(-1)
    np.fill_diagonal(dist, np.inf)
    while alive.sum() > 255:
        i, j = np.unravel_index(np.argmin(dist), dist.shape)
        keep, drop = (i, j) if counts[i] >= counts[j] else (j, i)
        target[target == drop] = keep
        counts[keep] += counts[drop]
        alive[drop] = False
        dist[drop, :] = np.inf
        dist[:, drop] = np.inf
    mapped = uniq[target]
    keys = mapped[np.minimum(np.searchsorted(uniq, keys), len(uniq) - 1)]
    return keys, np.unique(mapped)


def save_gif(frames, path):
    stack = np.stack(frames).astype(np.int32)
    keys = (stack[..., 0] << 16) | (stack[..., 1] << 8) | stack[..., 2]
    clear = corner_mask()
    uniq = np.unique(keys[:, ~clear])
    if len(uniq) > 255:
        keys, uniq = merge_colors(keys, clear, uniq)
    pal = [(255, 0, 255)] + [((k >> 16) & 255, (k >> 8) & 255, k & 255) for k in uniq]
    flat = [v for col in pal for v in col] + [0] * (768 - 3 * len(pal))
    idx = np.searchsorted(uniq, keys) + 1
    idx[:, clear] = 0
    delta = idx.copy()
    delta[1:][idx[1:] == idx[:-1]] = 0
    images = []
    for f in delta:
        im = Image.fromarray(np.repeat(np.repeat(f.astype(np.uint8), SCALE, 0), SCALE, 1), "P")
        im.putpalette(flat)
        images.append(im)
    images[0].save(path, save_all=True, append_images=images[1:], duration=DELAY_MS, loop=0, transparency=0, disposal=1, optimize=False)
    return len(uniq)


def main():
    out = Path(sys.argv[1])
    apply_theme(sys.argv[3] if len(sys.argv) > 3 else DEFAULT_THEME)
    frames = render(np.random.default_rng(SEED))
    n = save_gif(frames, out)
    if len(sys.argv) > 2:
        pre = Path(sys.argv[2])
        for t in (0, FRAMES // 2):
            Image.fromarray(np.repeat(np.repeat(frames[t], 2, 0), 2, 1)).save(f"{pre}_f{t}.png")
        g = Image.fromarray(frames[0]).convert("L").resize((W // 4, H // 4), Image.BOX)
        g.resize((W, H), Image.NEAREST).save(f"{pre}_gray.png")
    diffs = [int((frames[t] != frames[(t + 1) % FRAMES]).any(-1).sum()) for t in range(FRAMES)]
    print(f"{out.name} colors={n} bytes={out.stat().st_size} diff_min={min(diffs)} diff_max={max(diffs)} wrap={diffs[-1]}")


if __name__ == "__main__":
    main()
