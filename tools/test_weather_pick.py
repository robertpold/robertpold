import io
import json
import tempfile
import unittest
from pathlib import Path

import weather_pick as wp


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def opener_from(answers):
    calls = []

    def opener(url, timeout):
        calls.append(url)
        item = answers[len(calls) - 1]
        if isinstance(item, Exception):
            raise item
        return FakeResp(json.dumps(item).encode())

    opener.calls = calls
    return opener


README_TEXT = "top\n<!-- room:start -->\nold\n<!-- room:end -->\nbottom\n"


class ThemeTests(unittest.TestCase):
    def test_theme_snow_at_night_always_snowy_ground(self):
        self.assertEqual(wp.theme_of({"weather_code": 73, "is_day": 0, "snow_depth": 0}), ("night", "snow", "snowy"))

    def test_theme_rain_with_old_snow_keeps_snowy_ground(self):
        self.assertEqual(wp.theme_of({"weather_code": 61, "is_day": 1, "snow_depth": 0.05}), ("day", "rain", "snowy"))

    def test_theme_depth_below_threshold_is_bare(self):
        self.assertEqual(wp.theme_of({"weather_code": 0, "is_day": 1, "snow_depth": 0.019}), ("day", "clear", "bare"))

    def test_theme_depth_at_threshold_is_snowy(self):
        self.assertEqual(wp.theme_of({"weather_code": 3, "is_day": 0, "snow_depth": 0.02}), ("night", "clouds", "snowy"))

    def test_theme_missing_snow_depth_is_bare(self):
        self.assertEqual(wp.theme_of({"weather_code": 45, "is_day": 0, "snow_depth": None}), ("night", "fog", "bare"))

    def test_theme_unknown_code_falls_back_to_clouds(self):
        self.assertEqual(wp.weather_of(42), "clouds")

    def test_every_theme_has_a_gif(self):
        room = Path(wp.__file__).resolve().parent.parent / wp.ROOM_DIR
        for code in (0, 2, 45, 61, 71):
            for is_day in (0, 1):
                for depth in (0, 0.1):
                    theme = wp.theme_of({"weather_code": code, "is_day": is_day, "snow_depth": depth})
                    self.assertTrue((room / f"{'_'.join(theme)}.gif").is_file(), theme)


class FetchTests(unittest.TestCase):
    def test_fetch_retries_then_succeeds(self):
        good = {"current": {"weather_code": 3, "is_day": 1, "snow_depth": 0}}
        opener = opener_from([OSError("dns"), good])
        pauses = []
        self.assertEqual(wp.fetch(opener=opener, pause=pauses.append)["weather_code"], 3)
        self.assertEqual(len(opener.calls), 2)
        self.assertEqual(pauses, [wp.RETRY_PAUSE])

    def test_fetch_broken_answer_fails_after_all_tries(self):
        opener = opener_from([{"error": True}, {"current": {}}, OSError("timeout")])
        with self.assertRaises(RuntimeError):
            wp.fetch(opener=opener, pause=lambda s: None)
        self.assertEqual(len(opener.calls), wp.TRIES)


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.readme = Path(self.dir.name) / "README.md"
        self.readme.write_text(README_TEXT, encoding="utf-8")

    def tearDown(self):
        self.dir.cleanup()

    def test_update_replaces_only_the_block(self):
        self.assertTrue(wp.update(self.readme, ("night", "rain", "bare")))
        text = self.readme.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("top\n<!-- room:start -->\n<p"))
        self.assertTrue(text.endswith("</p>\n<!-- room:end -->\nbottom\n"))
        self.assertIn('src="assets/room/night_rain_bare.gif"', text)

    def test_update_same_weather_twice_reports_no_change(self):
        wp.update(self.readme, ("day", "snow", "snowy"))
        self.assertFalse(wp.update(self.readme, ("day", "snow", "snowy")))

    def test_update_without_markers_raises_and_keeps_file(self):
        self.readme.write_text("no markers\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            wp.update(self.readme, ("day", "fog", "bare"))
        self.assertEqual(self.readme.read_text(encoding="utf-8"), "no markers\n")

    def test_alt_text_has_no_quotes_that_break_html(self):
        for weather in wp.SCENE:
            for tod in ("day", "night"):
                self.assertNotIn('"', wp.alt_text(tod, weather, "snowy"))


if __name__ == "__main__":
    unittest.main()
