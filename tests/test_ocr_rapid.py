"""Unit tests for chromfig.ocr_rapid on small synthetic images. Tests that read text skip cleanly without RapidOCR."""

from __future__ import annotations

import os
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chromfig.models import TextToken  # noqa: E402
from chromfig.ocr_rapid import (  # noqa: E402
    CombinedConfig, CombinedReader, RapidOcrConfig, RapidOcrEngine, _Pass, is_cjk_marker, is_marker_text, strip_symbols,
)

FONT = r"C:\Windows\Fonts\arial.ttf"


def _font(size):
    return ImageFont.truetype(FONT, size)


def text_image(text, size=28, canvas=(520, 120), at=(30, 40)):
    """White canvas with black text; returns the array and the ink bbox (pixel-centre convention)."""
    img = Image.new("RGB", canvas, "white")
    ImageDraw.Draw(img).text(at, text, fill="black", font=_font(size))
    arr = np.asarray(img)
    ys, xs = np.nonzero(arr.min(axis=2) < 128)
    return arr, (xs.min() - 0.5, ys.min() - 0.5, xs.max() + 0.5, ys.max() + 0.5)


def contains(outer, inner, tol):
    return outer[0] <= inner[0] + tol and outer[1] <= inner[1] + tol and outer[2] >= inner[2] - tol and outer[3] >= inner[3] - tol


ENGINE = RapidOcrEngine(RapidOcrConfig(intra_op_threads=2))


@unittest.skipUnless(ENGINE.available, "rapidocr not installed")
class FigureTokens(unittest.TestCase):
    def test_upright_words_and_boxes(self):
        arr, ink = text_image("Retention time (min)")
        tokens = sorted(ENGINE.figure_tokens(arr), key=lambda t: t.bbox[0])  # engine order is top-to-bottom
        texts = [t.text for t in tokens]
        self.assertEqual(texts, ["Retention", "time", "(min)"])
        for t in tokens:
            self.assertEqual(t.rotation, 0)
            self.assertTrue(0 <= t.conf <= 100)
            self.assertEqual(t.source, "ocr")
        x0 = min(t.bbox[0] for t in tokens); x1 = max(t.bbox[2] for t in tokens)
        y0 = min(t.bbox[1] for t in tokens); y1 = max(t.bbox[3] for t in tokens)
        self.assertTrue(contains((x0, y0, x1, y1), ink, tol=4), ((x0, y0, x1, y1), ink))
        self.assertLess((x1 - x0) - (ink[2] - ink[0]), 20)  # boxes are tight, not the padded detector polygon

    def _rotated(self, k, expected_rotation):
        arr, _ = text_image("Molar mass (g/mol)", canvas=(420, 90), at=(20, 25))
        turned = np.ascontiguousarray(np.rot90(arr, k=k))  # k=1: counter-clockwise, text reads bottom to top
        big = np.full((turned.shape[0] + 40, turned.shape[1] + 300, 3), 255, np.uint8)
        big[20:-20, 20:20 + turned.shape[1]] = turned
        ys, xs = np.nonzero(big.min(axis=2) < 128)
        ink = (xs.min() - 0.5, ys.min() - 0.5, xs.max() + 0.5, ys.max() + 0.5)
        tokens = ENGINE.figure_tokens(big)
        rotated = [t for t in tokens if t.rotation == expected_rotation]
        self.assertEqual(" ".join(t.text for t in sorted(rotated, key=lambda t: -t.bbox[1] if expected_rotation == 90 else t.bbox[1])),
                         "Molar mass (g/mol)")
        self.assertFalse([t for t in tokens if t.rotation != expected_rotation], tokens)
        for t in rotated:
            self.assertGreater(t.bbox[3] - t.bbox[1], t.bbox[2] - t.bbox[0])  # tall boxes in input coords
            # across the reading direction the detector polygon is expanded (unclip), so allow ~1/3 line height
            self.assertTrue(ink[0] - 12 <= t.bbox[0] and t.bbox[2] <= ink[2] + 12, (t, ink))
            # along it, word boxes are split from the line box by the recogniser's character positions
            self.assertTrue(ink[1] - 8 <= t.bbox[1] and t.bbox[3] <= ink[3] + 8, (t, ink))

    def test_rotated_90_reads_bottom_to_top(self):
        self._rotated(1, 90)

    def test_rotated_270_reads_top_to_bottom(self):
        self._rotated(-1, 270)

    def test_markers_are_not_text(self):
        img = Image.new("RGB", (400, 200), "white")
        d = ImageDraw.Draw(img)
        for i, x in enumerate(range(30, 380, 50)):
            y = 60 + 15 * (i % 3)
            if i % 2:
                d.rectangle([x, y, x + 14, y + 14], fill="black")
            else:
                d.ellipse([x, y, x + 14, y + 14], outline="black", width=2)
        d.text((150, 140), "12", fill="black", font=_font(26))
        tokens = ENGINE.figure_tokens(np.asarray(img))
        self.assertEqual([t.text for t in tokens], ["12"], tokens)

    def test_small_text_is_upscaled(self):
        arr, _ = text_image("0.25 0.50 0.75", size=11, canvas=(200, 40), at=(8, 12))
        tokens = sorted(ENGINE.figure_tokens(arr), key=lambda t: t.bbox[0])
        self.assertEqual([t.text for t in tokens], ["0.25", "0.50", "0.75"])

    def test_read_line_upright_and_rotated(self):
        arr, ink = text_image("Elution volume (mL)", canvas=(330, 60), at=(10, 12))
        text, conf = ENGINE.read_line(arr)
        self.assertEqual(text, "Elution volume (mL)")
        self.assertGreater(conf, 80)
        turned = np.ascontiguousarray(np.rot90(arr, k=1))
        self.assertEqual(ENGINE.read_line(turned, rotate=90)[0], "Elution volume (mL)")
        self.assertEqual(ENGINE.read_line(np.full((30, 80, 3), 255, np.uint8)), ("", 0.0))

    def test_read_line_whitelist(self):
        arr, _ = text_image("12.5 s", canvas=(150, 60), at=(10, 12))
        self.assertEqual(ENGINE.read_line(arr, whitelist="0123456789.,-")[0], "12.5")


class Geometry(unittest.TestCase):
    def test_pass_mapping_matches_numpy_rotation(self):
        h, w = 7, 11
        for rotate, k in ((0, 0), (90, -1), (270, 1)):
            src = np.zeros((h, w)); src[2, 8] = 1  # pixel row 2, column 8
            turned = np.rot90(src, k=k)
            r, c = map(int, np.argwhere(turned)[0])
            scale, pad = 2.0, 5
            square = np.array([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]], float) * scale + pad
            box = _Pass(w, h, rotate, scale, pad).to_input(square)
            self.assertEqual(tuple(round(v, 6) for v in box), (7.5, 1.5, 8.5, 2.5), rotate)

    def test_symbol_filter(self):
        self.assertTrue(is_marker_text("■"))
        self.assertTrue(is_marker_text("● ▲"))
        self.assertTrue(is_marker_text("O"))
        self.assertFalse(is_marker_text("0"))
        self.assertFalse(is_marker_text("M"))
        self.assertEqual(strip_symbols("■PS"), "PS")
        self.assertEqual(strip_symbols("10⁴"), "10⁴")
        self.assertEqual(strip_symbols("−1.5"), "−1.5")

    def test_cjk_marker_filter(self):
        for marker in ("日", "口", "一", "中山"):
            self.assertTrue(is_cjk_marker(marker), marker)
        for text in ("PS", "εWA", "Mw", "10⁴", "C2H5日N7O2"):
            self.assertFalse(is_cjk_marker(text), text)
        # the pass filter drops such words
        eng = RapidOcrEngine.__new__(RapidOcrEngine)
        eng.cfg, eng._engine, eng._cache = RapidOcrConfig(), None, {}
        line = ("日", 0.95, (10.0, 10.0, 20.0, 20.0), (("日", 0.95, (10.0, 10.0, 20.0, 20.0)),))
        self.assertEqual(eng._pass_tokens([line], 0), [])


class MergeRule(unittest.TestCase):
    def test_conflicts_on_same_ink(self):
        reader = CombinedReader.__new__(CombinedReader)
        reader.cfg = CombinedConfig()
        tess = [TextToken("te", (10, 10, 40, 30), 90.0, "ocr", 0),       # upright word: RapidOCR wins
                TextToken("Molar", (0, 100, 20, 160), 80.0, "ocr", 90),  # rotated: higher plain score wins
                TextToken("only", (200, 10, 240, 30), 60.0, "ocr", 0)]   # found by one engine: kept
        rapid = [TextToken("tE", (11, 9, 41, 31), 85.0, "ocr", 0),
                 TextToken("Molr", (1, 101, 21, 158), 70.0, "ocr", 90),
                 TextToken("solo", (300, 10, 340, 30), 70.0, "ocr", 0)]
        merged = {t.text for t in reader.merge(tess, rapid)}
        self.assertEqual(merged, {"tE", "Molar", "only", "solo"})



class _Recorder:
    """A stand-in engine that records which reads reach it."""

    def __init__(self, name, words=()):
        from chromfig.ocr import OcrConfig

        self.name, self.calls, self.available, self.version, self.failures, self.cfg = name, [], True, f"{name} 1", 0, OcrConfig()
        self.word_texts = list(words)  # what words() returns, one token per text

    def figure_tokens(self, rgb):
        self.calls.append("figure_tokens")
        return [TextToken(self.name, (0.0, 0.0, 10.0, 10.0), 90.0, "ocr", 0)]

    def words(self, image, **kwargs):
        self.calls.append(("words", kwargs.get("psm")))
        self.last_kwargs = kwargs
        return [TextToken(text, (2.0, 2.0, 12.0, 20.0), 88.0, "ocr", kwargs.get("rotate", 0)) for text in self.word_texts]

    def read_line(self, image, **kwargs):
        self.calls.append("read_line")
        return "1", 90.0

    def targeted_number(self, image, rotate=0):
        self.calls.append("targeted_number")
        return "1", 90.0


class ReaderRoutes(unittest.TestCase):
    """Round 6: title_psm_matters on every reader, and the 'tesseract_rapid_titles' route."""

    def test_title_psm_matters_on_each_reader(self):
        from chromfig.textread import ENGINE_ROUTES, EngineReader

        engine = RapidOcrEngine.__new__(RapidOcrEngine)
        self.assertIs(engine.title_psm_matters, False)
        self.assertIs(CombinedReader.__new__(CombinedReader).title_psm_matters, False)
        expected = {"tesseract": True, "rapid": False, "combined": False, "tesseract_rapid_titles": False}
        self.assertEqual(set(expected), set(ENGINE_ROUTES))
        for name, value in expected.items():
            reader = EngineReader(name, tesseract=_Recorder("tesseract"), rapid=_Recorder("rapid"), combined=CombinedReader.__new__(CombinedReader))
            self.assertIs(reader.title_psm_matters, value, name)
            self.assertEqual(reader.title_psm_matters, ENGINE_ROUTES[name]["title_words"] == "tesseract")

    def test_axes_read_the_declared_property(self):
        from chromfig.axes import _reader_uses_psm
        from chromfig.textread import EngineReader

        for name, value in (("tesseract", True), ("tesseract_rapid_titles", False)):
            self.assertIs(_reader_uses_psm(EngineReader(name, tesseract=_Recorder("tesseract"), rapid=_Recorder("rapid"))), value)

    def test_rapid_titles_route_sends_only_title_reads_to_rapidocr(self):
        from chromfig.textread import ENGINE_ROUTES, EngineReader

        self.assertEqual(ENGINE_ROUTES["tesseract_rapid_titles"], {**ENGINE_ROUTES["tesseract"], "title_words": "rapid_else_tesseract"})
        tess, rapid = _Recorder("tesseract"), _Recorder("rapid", words=["Mw"])  # a usable RapidOCR read: no fallback
        reader = EngineReader("tesseract_rapid_titles", tesseract=tess, rapid=rapid)
        image = np.zeros((4, 4, 3), np.uint8)
        self.assertEqual([t.text for t in reader.figure_tokens(image)], ["tesseract"])
        reader.title_words(image, psm=7, rotate=90)
        reader.words(image)
        reader.read_line(image, whitelist="0123456789")
        reader.targeted_number(image)
        self.assertEqual(rapid.calls, [("words", 7)])
        self.assertEqual(tess.calls, ["figure_tokens", ("words", 11), "read_line", "targeted_number"])
        self.assertTrue(reader.available)
        tess.available = False  # the whole-figure read is Tesseract's on this route
        self.assertFalse(reader.available)
        self.assertEqual(reader.versions()["ocr_engine"], "tesseract_rapid_titles")
        self.assertEqual(reader.title_reads, {"tesseract": 0, "rapid": 1, "none": 0})

    def test_a_rapidocr_title_error_is_a_failed_read(self):
        from chromfig.textread import EngineReader

        tess, rapid = _Recorder("tesseract"), _Recorder("rapid")

        def boom(*args, **kwargs):
            raise RuntimeError("onnx went away")

        rapid.words = boom
        reader = EngineReader("tesseract_rapid_titles", tesseract=tess, rapid=rapid)
        self.assertEqual(reader.title_words(np.zeros((4, 4, 3), np.uint8)), [])
        self.assertEqual(reader.failures, 1)
        self.assertEqual(tess.calls, [])  # no silent fallback to Tesseract for a title

    @unittest.skipIf(ENGINE.available, "rapidocr is installed")
    def test_rapid_titles_route_needs_rapidocr(self):
        from chromfig.config import load_config
        from chromfig.textread import OcrEngineUnavailable, make_reader, require_engine

        with self.assertRaisesRegex(OcrEngineUnavailable, "RapidOCR"):
            require_engine("tesseract_rapid_titles")
        with self.assertRaises(OcrEngineUnavailable):
            make_reader(load_config({"ocr_engine": "tesseract_rapid_titles"}))

    def test_configuration_accepts_the_route(self):
        from chromfig.config import ConfigError, load_config

        self.assertEqual(load_config({"ocr_engine": "tesseract_rapid_titles"}).ocr_engine, "tesseract_rapid_titles")
        self.assertEqual(load_config({}).ocr_engine, "tesseract")
        with self.assertRaises(ConfigError):
            load_config({"ocr_engine": "rapid_titles"})


class RapidTitleFallback(unittest.TestCase):
    """Round 8: under "tesseract_rapid_titles" a title read without a usable RapidOCR word is Tesseract's."""

    ARGS = dict(psm=7, scale=1.5, rotate=90, min_conf=30)

    def _reader(self, name, rapid_words, tess_words=("m",)):
        from chromfig.textread import EngineReader

        tess, rapid = _Recorder("tesseract", words=tess_words), _Recorder("rapid", words=rapid_words)
        merger = CombinedReader.__new__(CombinedReader)
        return EngineReader(name, tesseract=tess, rapid=rapid if name != "tesseract" else None, combined=merger), tess, rapid

    def test_empty_rapidocr_read_uses_tesseract_and_says_so(self):
        reader, tess, rapid = self._reader("tesseract_rapid_titles", rapid_words=[])
        words = reader.title_words(np.zeros((4, 4, 3), np.uint8), **self.ARGS)
        self.assertEqual([w.text for w in words], ["m"])
        self.assertEqual(rapid.calls, [("words", 7)])
        self.assertEqual(tess.calls, [("words", 7)])
        self.assertEqual(tess.last_kwargs, self.ARGS)  # the same call the "tesseract" reader makes
        self.assertEqual(reader.title_reads, {"tesseract": 1, "rapid": 0, "none": 0})  # not credited to RapidOCR

    def test_unusable_rapidocr_words_count_as_empty(self):
        reader, tess, _ = self._reader("tesseract_rapid_titles", rapid_words=["—", "|"])
        self.assertEqual([w.text for w in reader.title_words(np.zeros((4, 4, 3), np.uint8), **self.ARGS)], ["m"])
        self.assertEqual(reader.title_reads["tesseract"], 1)

    def test_fallback_matches_the_default_reader(self):
        image = np.zeros((4, 4, 3), np.uint8)
        fallback, _, _ = self._reader("tesseract_rapid_titles", rapid_words=[], tess_words=["(a.u.)", "Signal"])
        default, _, _ = self._reader("tesseract", rapid_words=[], tess_words=["(a.u.)", "Signal"])
        self.assertEqual(fallback.title_words(image, **self.ARGS), default.title_words(image, **self.ARGS))

    def test_neither_engine_reads_anything(self):
        reader, tess, _ = self._reader("tesseract_rapid_titles", rapid_words=[], tess_words=[])
        self.assertEqual(reader.title_words(np.zeros((4, 4, 3), np.uint8), **self.ARGS), [])
        self.assertEqual(reader.title_reads, {"tesseract": 0, "rapid": 0, "none": 1})

    def test_rapidocr_text_is_used_without_tesseract(self):
        reader, tess, _ = self._reader("tesseract_rapid_titles", rapid_words=["t", "/min"])
        self.assertEqual([w.text for w in reader.title_words(np.zeros((4, 4, 3), np.uint8), **self.ARGS)], ["t", "/min"])
        self.assertEqual(tess.calls, [])
        self.assertEqual(reader.title_reads, {"tesseract": 0, "rapid": 1, "none": 0})

    def test_other_routes_do_not_fall_back(self):
        image = np.zeros((4, 4, 3), np.uint8)
        for name in ("rapid", "combined"):
            reader, tess, rapid = self._reader(name, rapid_words=[])
            self.assertEqual(reader.title_words(image, **self.ARGS), [], name)
            self.assertEqual(tess.calls, [], name)
            self.assertEqual(reader.title_reads, {"tesseract": 0, "rapid": 0, "none": 1}, name)
        reader, tess, _ = self._reader("tesseract", rapid_words=[])
        self.assertEqual([w.text for w in reader.title_words(image, **self.ARGS)], ["m"])
        self.assertEqual(tess.calls, [("words", 7)])
        self.assertEqual(reader.title_reads, {"tesseract": 1, "rapid": 0, "none": 0})

    def test_route_value_is_recorded_as_the_fallback(self):
        from chromfig.textread import ENGINE_ROUTES, RAPID_ELSE_TESSERACT

        self.assertEqual(ENGINE_ROUTES["tesseract_rapid_titles"]["title_words"], RAPID_ELSE_TESSERACT)
        for name in ("tesseract", "rapid", "combined"):  # unchanged by round 8
            self.assertIn(ENGINE_ROUTES[name]["title_words"], ("tesseract", "rapid"), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
