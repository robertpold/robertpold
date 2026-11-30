import json
import re
import sys
import time
import urllib.request
from pathlib import Path

LAT, LON = 59.437, 24.7536
API = (
    "https://api.open-meteo.com/v1/forecast"
    f"?latitude={LAT}&longitude={LON}"
    "&current=weather_code,is_day,snow_depth&timezone=Europe%2FTallinn"
)
TRIES = 3
TIMEOUT = 20
RETRY_PAUSE = 10
SNOW_DEPTH_MIN = 0.02
ROOM_DIR = "assets/room"
README = Path(__file__).resolve().parent.parent / "README.md"
BLOCK = re.compile(r"(<!-- room:start -->\n)(.*?)(\n<!-- room:end -->)", re.S)

CODES = {
    "clear": {0, 1},
    "clouds": {2, 3},
    "fog": {45, 48},
    "rain": {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99},
    "snow": {71, 73, 75, 77, 85, 86},
}

SCENE = {
    "clear": {"night": "stars and the moon hang over the city", "day": "the sun is out over the city"},
    "clouds": {"night": "low clouds drift over the city", "day": "grey clouds hang over the city"},
    "fog": {"night": "fog swallows the city lights", "day": "fog hides the far side of the city"},
    "rain": {"night": "rain streaks the glass over the night city", "day": "rain streaks the glass over the city"},
    "snow": {"night": "snow falls over the city at night", "day": "snow falls over the city"},
}


def weather_of(code):
    for name, codes in CODES.items():
        if code in codes:
            return name
    return "clouds"


def theme_of(current):
    code = int(current.get("weather_code") or 0)
    weather = weather_of(code)
    time_of_day = "day" if current.get("is_day") else "night"
    depth = current.get("snow_depth") or 0
    ground = "snowy" if weather == "snow" or depth >= SNOW_DEPTH_MIN else "bare"
    return time_of_day, weather, ground


def alt_text(time_of_day, weather, ground):
    tail = " with snow on the roofs" if ground == "snowy" and weather != "snow" else ""
    return (
        "Pixel art of a dark room high in a skyscraper: someone codes at a desk with a Red Bull "
        f"and a tiny Clawd while {SCENE[weather][time_of_day]}{tail}. "
        "The weather outside matches Tallinn right now"
    )


def block_html(time_of_day, weather, ground):
    src = f"{ROOM_DIR}/{time_of_day}_{weather}_{ground}.gif"
    return (
        '<p align="center">\n'
        f'  <img src="{src}" width="100%" alt="{alt_text(time_of_day, weather, ground)}">\n'
        "</p>"
    )


def fetch(url=API, opener=urllib.request.urlopen, pause=time.sleep):
    last = None
    for attempt in range(TRIES):
        try:
            with opener(url, timeout=TIMEOUT) as resp:
                data = json.load(resp)
            current = data["current"]
            if "weather_code" not in current or "is_day" not in current:
                raise ValueError(f"incomplete answer: {sorted(current)}")
            return current
        except (OSError, ValueError, KeyError, TypeError) as err:
            last = err
            if attempt + 1 < TRIES:
                pause(RETRY_PAUSE)
    raise RuntimeError(f"Open-Meteo failed after {TRIES} tries: {last}")


def update(readme, theme):
    text = readme.read_text(encoding="utf-8")
    if not BLOCK.search(text):
        raise RuntimeError("room markers not found in README")
    new = BLOCK.sub(lambda m: m.group(1) + block_html(*theme) + m.group(3), text, count=1)
    if new == text:
        return False
    readme.write_text(new, encoding="utf-8")
    return True


def main():
    theme = theme_of(fetch())
    gif = README.parent / ROOM_DIR / f"{'_'.join(theme)}.gif"
    if not gif.is_file():
        raise RuntimeError(f"missing {gif}")
    changed = update(README, theme)
    print(f"{', '.join(theme)} changed={changed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
