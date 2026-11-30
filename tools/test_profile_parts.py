import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import profile_parts as pp

ROOT = Path(__file__).resolve().parent.parent
MOBILE_W = 293
DESKTOP_W = 846
INLINE_GAP = 5
KERN_PAIRS = ("AV", "To", "Ty", "Wa", "LT", "Yo")


class FaceTest(unittest.TestCase):
    def test_width_empty_string_is_zero(self):
        for name in pp.FACES:
            self.assertEqual(pp.face(name).width("", 15), 0)

    def test_width_scales_linearly_with_size(self):
        font = pp.face("sans")
        self.assertAlmostEqual(font.width("Python", 30), 2 * font.width("Python", 15))

    def test_width_includes_kerning(self):
        font = pp.face("serif")
        kerned = [p for p in KERN_PAIRS if font.kern(font.glyph(p[0]), font.glyph(p[1]))]
        self.assertTrue(kerned)
        pair = kerned[0]
        left, right = font.glyph(pair[0]), font.glyph(pair[1])
        plain = (font.advances[left] + font.advances[right]) * 20 / font.upm
        self.assertNotAlmostEqual(font.width(pair, 20), plain)
        self.assertAlmostEqual(font.width(pair, 20), plain + font.kern(left, right) * 20 / font.upm)

    def test_glyph_missing_char_raises(self):
        with self.assertRaises(ValueError):
            pp.face("sans").width("中", 15)

    def test_path_empty_string_is_empty(self):
        self.assertEqual(pp.face("serif").path("", 0, 10, 20), "")

    def test_baseline_centers_content_in_box(self):
        font = pp.face("sans")
        content = (font.ascent + font.descent) * 15 / font.upm
        top = font.baseline(0, 15, 40) - font.ascent * 15 / font.upm
        self.assertAlmostEqual(top * 2 + content, 40)


class PartsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = pp.parts()

    def size(self, name):
        root = ET.fromstring(self.files[name])
        return float(root.get("width")), float(root.get("height"))

    def test_parts_every_part_has_both_themes(self):
        dark = {n for n in self.files if not n.endswith("_light.svg")}
        self.assertEqual(len(dark) * 2, len(self.files))
        for name in dark:
            self.assertIn(name.replace(".svg", "_light.svg"), self.files)

    def test_parts_are_valid_svg_with_label(self):
        for name, content in self.files.items():
            root = ET.fromstring(content)
            self.assertEqual(root.get("role"), "img", name)
            self.assertTrue(root.get("aria-label"), name)

    def test_parts_have_no_text_nodes_only_outlines(self):
        for name, content in self.files.items():
            self.assertNotIn("<text", content, name)

    def test_language_cards_fit_one_row_on_desktop(self):
        w, _ = self.size("lang_english.svg")
        self.assertEqual(w, pp.LANG_W)
        self.assertLessEqual(len(pp.LANGUAGES) * w + (len(pp.LANGUAGES) - 1) * INLINE_GAP, DESKTOP_W)
        self.assertLessEqual(w, MOBILE_W)

    def test_stack_cards_fit_one_row_on_desktop_and_mobile(self):
        w, _ = self.size("stack_code.svg")
        self.assertEqual(w, pp.GROUP_W)
        self.assertLessEqual(len(pp.GROUPS) * w + (len(pp.GROUPS) - 1) * INLINE_GAP, DESKTOP_W)
        self.assertLessEqual(w, MOBILE_W)

    def test_stack_cards_share_one_height(self):
        heights = {self.size(f"stack_{file}.svg")[1] for file, _, _ in pp.GROUPS}
        self.assertEqual(len(heights), 1)

    def test_capsules_fit_mobile_width(self):
        for file, _, _, _ in pp.CAPSULES:
            w, h = self.size(f"capsule_{file}.svg")
            self.assertLessEqual(w, MOBILE_W)
            self.assertEqual(h, pp.PILL_H)

    def test_language_label_reads_level_and_note(self):
        root = ET.fromstring(self.files["lang_spanish.svg"])
        self.assertEqual(root.get("aria-label"), "Spanish, A1, beginner")
        root = ET.fromstring(self.files["lang_russian.svg"])
        self.assertEqual(root.get("aria-label"), "Russian, Native")

    def test_label_with_markup_is_escaped(self):
        content = pp.svg(10, 10, "", 'a<b>&"c"')
        root = ET.fromstring(content)
        self.assertEqual(root.get("aria-label"), 'a<b>&"c"')

    def test_language_long_name_raises(self):
        with self.assertRaises(ValueError):
            pp.language("Portuguese Brazil", "B2", "", "es", pp.THEMES["dark"])

    def test_language_long_note_raises(self):
        with self.assertRaises(ValueError):
            pp.language("Latin", "C1", "Advanced, reads classical texts", "es", pp.THEMES["dark"])

    def test_group_long_row_raises(self):
        with self.assertRaises(ValueError):
            pp.group("Code", (("python", "Python with a very long description"),), pp.THEMES["dark"])

    def test_flags_exist_for_every_language(self):
        for _, _, _, _, code in pp.LANGUAGES:
            self.assertIn(code, pp.FLAGS)

    def test_icons_exist_for_every_slug(self):
        slugs = [slug for _, slug, _, _ in pp.CAPSULES]
        slugs += [slug for _, _, items in pp.GROUPS for slug, _ in items]
        for slug in slugs:
            self.assertTrue((pp.ICONS / f"{slug}.svg").is_file(), slug)


class BuildTest(unittest.TestCase):
    def test_build_writes_every_part_and_removes_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "old_tile.svg").write_text("x")
            names = pp.build(out)
            self.assertFalse((out / "old_tile.svg").exists())
            self.assertEqual(sorted(p.name for p in out.iterdir()), names)

    def test_build_is_deterministic(self):
        self.assertEqual(pp.parts(), pp.parts())

    def test_committed_parts_match_generator(self):
        files = pp.parts()
        self.assertEqual(sorted(p.name for p in pp.OUT.iterdir()), sorted(files))
        for name, content in files.items():
            self.assertEqual((pp.OUT / name).read_text(encoding="utf-8"), content, name)


class ReadmeTest(unittest.TestCase):
    def test_readme_images_all_exist(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        srcs = re.findall(r'(?:src|srcset)="(assets/[^"]+)"', text)
        self.assertTrue(srcs)
        for src in srcs:
            self.assertTrue((ROOT / src).is_file(), src)

    def test_readme_images_have_alt(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for tag in re.findall(r"<img [^>]+>", text):
            self.assertIn("alt=", tag)

    def test_readme_every_part_has_light_source(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for src in re.findall(r'src="(assets/parts/[^"]+)"', text):
            light = src.replace(".svg", "_light.svg")
            self.assertIn(f'srcset="{light}"', text, src)


if __name__ == "__main__":
    unittest.main()
