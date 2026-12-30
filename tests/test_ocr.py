"""Tests for the Tesseract wrapper: geometry, parsing, failure handling and real figures."""

import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
import pytest
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from chromfig import ocr as ocr_module
from chromfig.models import TextToken
from chromfig.ocr import (
    OcrConfig,
    OcrEngine,
    _non_max_suppression,
    _Transform,
    _without_large_components,
    _Word,
    estimate_text_height,
    otsu_threshold,
    parse_tsv,
)
from chromfig.textparse import parse_tick_label

FONT_PATH = font_manager.findfont("DejaVu Sans")
WORKTREE = Path(__file__).resolve().parents[2]
DATA = WORKTREE / "data"
FULL_SET = WORKTREE.parent.parent.parent / "Dataset Papers" / "Full-Set"
# CHROMFIG_PDF_DIRS (os.pathsep-separated: example PDFs, then the full set) serves copies of the
# project that live outside the repository.
_ENV_DIRS = [Path(p) for p in os.environ.get("CHROMFIG_PDF_DIRS", "").split(os.pathsep) if p]
if not DATA.is_dir() and _ENV_DIRS:
    DATA = _ENV_DIRS[0]
if not FULL_SET.is_dir() and len(_ENV_DIRS) > 1:
    FULL_SET = _ENV_DIRS[1]


@pytest.fixture(scope="module")
def engine():
    instance = OcrEngine()
    if not instance.available:
        pytest.skip("Tesseract is not installed")
    return instance


def text_image(text, size=30, canvas=(420, 120), origin=(30, 30)):
    """Return a grayscale array with dark text on white at a known position."""
    image = Image.new("L", canvas, 255)
    ImageDraw.Draw(image).text(origin, text, font=ImageFont.truetype(FONT_PATH, size), fill=0)
    return np.asarray(image)


def ink_box(array):
    """Return the box around the dark pixels, in model coordinates (integers are pixel centres)."""
    rows, cols = np.where(array < 128)
    return cols.min() - 0.5, rows.min() - 0.5, cols.max() + 0.5, rows.max() + 0.5


def assert_box_close(box, truth, tolerance):
    assert np.max(np.abs(np.subtract(box, truth))) <= tolerance, f"box {box} differs from {truth}"


# --- coordinates ------------------------------------------------------------


def test_transform_inverts_each_rotation_exactly():
    """A pixel rectangle mapped by numpy rotation and padding comes back exactly."""
    width, height, pad = 37, 23, 4
    array = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = 5, 3, 21, 11  # inclusive-exclusive pixel rectangle
    array[y0:y1, x0:x1] = 1
    truth = (x0 - 0.5, y0 - 0.5, x1 - 0.5, y1 - 0.5)
    for rotate, turns in ((0, 0), (90, -1), (270, 1)):
        turned = np.pad(np.rot90(array, k=turns), pad)
        rows, cols = np.where(turned == 1)
        left, top, box_w, box_h = cols.min(), rows.min(), cols.max() + 1 - cols.min(), rows.max() + 1 - rows.min()
        transform = _Transform(width=width, height=height, rotate=rotate, scale_x=1.0, scale_y=1.0, pad=pad)
        assert transform.to_input(left, top, box_w, box_h) == truth


def test_transform_undoes_scale_with_pad():
    transform = _Transform(width=100, height=50, rotate=0, scale_x=2.0, scale_y=4.0, pad=10)
    assert transform.to_input(30, 50, 20, 40) == (9.5, 9.5, 19.5, 19.5)


def test_transform_clips_to_the_image():
    transform = _Transform(width=100, height=50, rotate=0, scale_x=1.0, scale_y=1.0, pad=5)
    box = transform.to_input(0, 0, 200, 100)
    assert box == (-0.5, -0.5, 99.5, 49.5)


@pytest.mark.parametrize("rotate", [0, 90, 270])
@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0, 2.37, 0.8, None])
def test_word_box_maps_to_true_ink_for_any_scale_and_rotation(engine, rotate, scale):
    upright = text_image("Retention")
    source = np.rot90(upright, k={0: 0, 90: 1, 270: -1}[rotate])  # text reading along ``rotate``
    tokens = engine.words(source, psm=11, scale=scale, rotate=rotate)
    token = next(t for t in tokens if t.text == "Retention")
    assert token.rotation == rotate
    assert token.source == "ocr"
    assert token.conf > 50
    assert_box_close(token.bbox, ink_box(source), tolerance=2.5)


def test_rotation_records_reading_direction_of_a_multi_word_title(engine):
    upright = text_image("Molar mass (g/mol)", canvas=(620, 110))
    bottom_to_top = np.rot90(upright, k=1)
    words = {t.text: t for t in engine.words(bottom_to_top, rotate=90)}
    assert set(words) >= {"Molar", "mass", "(g/mol)"}
    assert all(t.rotation == 90 for t in words.values())
    # reading bottom to top, later words sit higher in the image (smaller row)
    assert words["Molar"].bbox[1] > words["mass"].bbox[1] > words["(g/mol)"].bbox[1]
    top_to_bottom = np.rot90(upright, k=-1)
    words = {t.text: t for t in engine.words(top_to_bottom, rotate=270)}
    assert set(words) >= {"Molar", "mass", "(g/mol)"}
    assert words["Molar"].bbox[1] < words["mass"].bbox[1] < words["(g/mol)"].bbox[1]


def test_invalid_rotation_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.words(text_image("Time"), rotate=45)


# --- TSV parsing ------------------------------------------------------------

TSV_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"


def test_parse_tsv_keeps_words_and_skips_layout_rows():
    rows = [
        TSV_HEADER,
        "1\t1\t0\t0\t0\t0\t0\t0\t500\t300\t-1\t",
        "4\t1\t1\t1\t1\t0\t10\t20\t100\t30\t-1\t",
        '5\t1\t1\t1\t1\t1\t10\t20\t60\t30\t96.123456\t"quoted"',
        "5\t1\t1\t1\t1\t2\t80\t20\t30\t30\t41\t(mL)",
        "5\t1\t1\t1\t1\t3\t80\t20\t30\t30\t0\t",
        "5\t1\t1\t1\t1\t4\t80\t20\t30\t30\t-1\tspace",
        "5\t1\t1\t1\t1\t5\t80\t20\t0\t30\t88\tzerowidth",
        "5\t1\t1\t1\t1\t6\tx\t20\t10\t30\t88\tbadnumber",
        "5\t1\t2\t3\t4\t1\t200\t50\t10\t30\t77.5\twith\ttab",
        "garbage line",
        "",
    ]
    words = parse_tsv("\r\n".join(rows))
    assert [(w["text"], w["conf"], w["left"], w["top"], w["width"], w["height"]) for w in words] == [
        ('"quoted"', 96.123456, 10, 20, 60, 30),
        ("(mL)", 41.0, 80, 20, 30, 30),
        ("with\ttab", 77.5, 200, 50, 10, 30),
    ]
    assert words[0]["line"] == ("1", "1", "1")
    assert words[2]["line"] == ("2", "3", "4")


@pytest.mark.parametrize("tsv", ["", "not a header", "level\ttext\n5\thello"])
def test_parse_tsv_rejects_unusable_input(tsv):
    assert parse_tsv(tsv) == []


# --- finding and failing ----------------------------------------------------


def isolate_from_real_binaries(monkeypatch):
    monkeypatch.setattr(ocr_module.shutil, "which", lambda name: name if Path(str(name)).is_absolute() else None)
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(ocr_module, "_COMMON_INSTALL_PATHS", ())


def test_missing_binary_gives_empty_results_and_never_raises(monkeypatch):
    isolate_from_real_binaries(monkeypatch)
    monkeypatch.setattr(OcrEngine, "_probe", lambda self, candidate: None)
    missing = OcrEngine()
    assert missing.available is False
    assert missing.cmd is None
    image = text_image("Time")
    assert missing.words(image) == []
    assert missing.read_line(image) == ("", 0.0)
    assert missing.figure_tokens(np.stack([image] * 3, axis=2)) == []
    assert missing.targeted_number(image) == ("", 0.0)
    assert missing.runs == 0


def test_nonexistent_paths_are_treated_as_missing(monkeypatch):
    isolate_from_real_binaries(monkeypatch)
    monkeypatch.setenv("TESSERACT_CMD", str(WORKTREE / "no" / "such" / "tesseract.exe"))
    assert OcrEngine(OcrConfig(cmd=str(WORKTREE / "nope.exe"))).available is False


def test_search_order_prefers_cfg_then_env_then_path_then_install_dirs(monkeypatch):
    usable = {"cfg-bin", "env-bin", "path-bin", "install-bin"}
    monkeypatch.setattr(OcrEngine, "_probe", lambda self, candidate: "tesseract v5" if candidate in usable else None)
    monkeypatch.setenv("TESSERACT_CMD", "env-bin")
    monkeypatch.setattr(ocr_module.shutil, "which", lambda name: "path-bin" if name == "tesseract" else None)
    monkeypatch.setattr(ocr_module, "_COMMON_INSTALL_PATHS", ("install-bin",))
    assert OcrEngine(OcrConfig(cmd="cfg-bin")).cmd == "cfg-bin"
    # An explicit binary that cannot run is not replaced by another Tesseract (finding foundation-8).
    broken = OcrEngine(OcrConfig(cmd="broken"))
    assert broken.available is False and broken.cmd is None and "broken" in broken.cmd_error
    assert OcrEngine().cmd == "env-bin"  # without cfg.cmd, TESSERACT_CMD comes before PATH
    # round 6: TESSERACT_CMD is as explicit as cfg.cmd; a binary it names that cannot run is not
    # replaced by the one on PATH (this test used to expect the fallback to path-bin)
    usable.discard("env-bin")
    env_broken = OcrEngine()
    assert env_broken.available is False and "TESSERACT_CMD" in env_broken.cmd_error and "env-bin" in env_broken.cmd_error
    monkeypatch.delenv("TESSERACT_CMD")
    assert OcrEngine().cmd == "path-bin"
    usable.discard("path-bin")
    assert OcrEngine().cmd == "install-bin"
    usable.discard("install-bin")
    assert OcrEngine().available is False


def test_version_is_recorded_for_provenance(engine):
    assert engine.version.startswith("tesseract")


def test_timeout_returns_empty_and_is_not_cached(engine, monkeypatch):
    image = text_image("Timeout case")
    failures_before = engine.failures

    def too_slow(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="tesseract", timeout=1.0)

    monkeypatch.setattr(ocr_module, "run_child", too_slow)
    assert engine.words(image) == []
    assert engine.failures == failures_before + 1
    monkeypatch.undo()
    assert any(t.text == "Timeout" for t in engine.words(image))


def test_nonzero_exit_returns_empty(engine, monkeypatch):
    image = text_image("Failure case")
    monkeypatch.setattr(
        ocr_module,
        "run_child",
        lambda *a, **k: subprocess.CompletedProcess(args=a, returncode=1, stdout=b"", stderr=b"Error: bad image"),
    )
    assert engine.words(image) == []


@pytest.mark.parametrize("folder", [None, "C:/models/tessdata_best"])
def test_tessdata_dir_is_passed_only_when_set(engine, monkeypatch, folder):
    """OcrConfig.tessdata_dir reaches Tesseract as --tessdata-dir, so another model can be tried by configuration."""
    configured = OcrEngine(dataclasses.replace(engine.cfg, tessdata_dir=folder))
    seen: list[list[str]] = []

    def capture(command, *args, **kwargs):
        seen.append([str(part) for part in command])
        return subprocess.CompletedProcess(args=command, returncode=1, stdout=b"", stderr=b"")

    monkeypatch.setattr(ocr_module, "run_child", capture)
    configured._run_tesseract(np.full((20, 20), 255, dtype=np.uint8), 7, None)
    command = seen[-1]
    if folder is None:
        assert "--tessdata-dir" not in command
    else:
        position = command.index("--tessdata-dir")
        assert command[position + 1] == folder
        assert position > 2  # after the input and output paths, as Tesseract expects options


def test_temporary_files_are_private_and_removed(engine, monkeypatch):
    with tempfile.TemporaryDirectory() as folder:
        monkeypatch.setattr(tempfile, "tempdir", folder)
        engine.words(text_image("Temporary"), scale=1.1)
        assert os.listdir(folder) == []


# --- inputs and caching -----------------------------------------------------


def test_numpy_pil_and_color_inputs_agree(engine):
    array = text_image("Molar mass")
    runs_before = engine.runs
    from_array = engine.words(array)
    assert engine.words(Image.fromarray(array)) == from_array
    assert engine.words(np.stack([array] * 3, axis=2)) == from_array
    assert engine.runs == runs_before + 1, "identical pixels must share one Tesseract run"


def test_rgba_is_composited_on_white(engine):
    array = text_image("Elution")
    rgba = np.dstack([array, array, array, np.where(array < 128, 255, 0).astype(np.uint8)])
    assert any(t.text == "Elution" for t in engine.words(rgba))


def test_float_and_bool_arrays_are_accepted(engine):
    array = text_image("Volume")
    assert any(t.text == "Volume" for t in engine.words(array.astype(float) / 255.0))
    assert any(t.text == "Volume" for t in engine.words(array > 128))


def test_empty_image_gives_empty_result(engine):
    empty = np.zeros((0, 10), dtype=np.uint8)
    assert engine.words(empty) == []
    assert engine.read_line(empty) == ("", 0.0)
    assert engine.figure_tokens(empty) == []
    assert engine.targeted_number(empty) == ("", 0.0)


def test_cache_is_used_and_cannot_be_poisoned_by_the_caller(engine):
    image = text_image("Cache check")
    first = engine.words(image)
    runs_after_first = engine.runs
    first[0].text = "CHANGED"
    second = engine.words(image)
    assert engine.runs == runs_after_first
    assert second[0].text != "CHANGED"
    assert second is not first


def test_cache_key_includes_parameters(engine):
    image = text_image("Parameters")
    engine.words(image, scale=1.25)
    runs = engine.runs
    engine.words(image, scale=1.25, min_conf=50)  # filtering after the read needs no new run
    assert engine.runs == runs
    engine.words(image, scale=1.4)
    engine.words(image, scale=1.25, psm=6)
    engine.words(image, scale=1.25, whitelist="0123")
    engine.words(np.rot90(image), scale=1.25, rotate=90)
    assert engine.runs == runs + 4


def test_cache_limit_bounds_memory():
    cache_limited = OcrEngine(OcrConfig(cache_max_entries=2))
    if not cache_limited.available:
        pytest.skip("Tesseract is not installed")
    for k in range(5):
        cache_limited.words(text_image(f"Word{k}"), scale=1.0)
    assert len(cache_limited._cache) <= 2


def test_min_conf_filters_tokens(engine):
    image = text_image("Retention volume")
    all_tokens = engine.words(image)
    assert engine.words(image, min_conf=101) == []
    assert len(engine.words(image, min_conf=0)) == len(all_tokens)


def test_results_are_deterministic_across_engines():
    first, second = OcrEngine(), OcrEngine()
    if not first.available:
        pytest.skip("Tesseract is not installed")
    image = text_image("Elution volume (mL)", canvas=(560, 120))
    assert first.words(image) == second.words(image)
    assert first.read_line(image) == second.read_line(image)


# --- scale estimation -------------------------------------------------------


def test_otsu_splits_a_bimodal_image():
    image = np.array([20] * 200 + [230] * 800, dtype=np.uint8)
    assert 20 < otsu_threshold(image) <= 230


def test_text_height_estimate_matches_measured_digit_height():
    image = text_image("0123456789", size=24)
    rows = np.where((image < 128).any(axis=1))[0]
    assert estimate_text_height(image) == pytest.approx(rows.max() - rows.min() + 1, abs=2)


@pytest.mark.parametrize("size", [11, 14, 20, 40])
def test_auto_scale_brings_digits_to_the_target_height(engine, size):
    image = text_image("0.5 1.0 1.5 2.0 2.5", size=size, canvas=(size * 14, size * 3), origin=(size, size // 2))
    height = estimate_text_height(image)
    scale = engine._auto_scale(image)
    assert 30 <= height * scale <= 40


@pytest.mark.parametrize(
    "image",
    [
        np.full((60, 200), 255, dtype=np.uint8),  # blank
        np.pad(np.zeros((3, 180), dtype=np.uint8), 20, constant_values=255),  # only a line
    ],
)
def test_auto_scale_falls_back_to_a_fixed_factor(engine, image):
    assert estimate_text_height(image) is None
    assert engine._auto_scale(image) == engine.cfg.fallback_scale


def test_large_components_are_removed_and_digits_survive():
    image = text_image("1.5  20", size=24, canvas=(300, 130), origin=(20, 20))
    image = image.copy()
    image[100:103, 5:295] = 0  # an axis line with attached ticks
    image[85:100, 50:52] = 0
    image[85:100, 150:152] = 0
    cleaned = _without_large_components(image, text_height=20.0, cfg=OcrConfig())
    assert cleaned[100:103, 5:295].min() == 255
    assert cleaned[85:100, 50:52].min() == 255
    assert (cleaned[:80] == image[:80]).all(), "digits above the axis must be untouched"


def test_large_components_leave_text_only_images_alone():
    image = text_image("Molar mass", size=24)
    assert _without_large_components(image, text_height=20.0, cfg=OcrConfig()) is image


# --- targeted reads ---------------------------------------------------------


def test_read_line_known_text(engine):
    text, conf = engine.read_line(text_image("Elution volume", size=28))
    assert text == "Elution volume"
    assert conf > 60


def test_read_line_blank_image(engine):
    assert engine.read_line(np.full((40, 200), 255, dtype=np.uint8)) == ("", 0.0)


def test_read_line_whitelist_restricts_characters(engine):
    text, conf = engine.read_line(text_image("12.5", size=28), whitelist="0123456789.")
    assert text == "12.5"
    assert conf > 60
    forced, _ = engine.read_line(text_image("Time", size=28), whitelist="0123456789.")
    assert not any(c.isalpha() for c in forced)


def test_read_line_reads_rotated_text(engine):
    text, conf = engine.read_line(np.rot90(text_image("Molar mass", size=28)), rotate=90)
    assert text == "Molar mass"
    assert conf > 60


def crop_image(text, size=20, blur=0.0):
    """Return a tight, padded crop with one number, as axes.py would cut it."""
    font = ImageFont.truetype(FONT_PATH, size)
    x0, y0, x1, y1 = font.getbbox(text)
    image = Image.new("L", (x1 - x0 + 16, y1 - y0 + 16), 255)
    ImageDraw.Draw(image).text((8 - x0, 8 - y0), text, font=font, fill=0)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(image)


@pytest.mark.parametrize("text", ["0", "1.2", "0.25", "2,8", "350", "1000", "10000", "-5", "100000"])
@pytest.mark.parametrize("size,blur", [(16, 0.0), (24, 0.5), (36, 0.0)])
def test_targeted_number_known_answers(engine, text, size, blur):
    read, conf = engine.targeted_number(crop_image(text, size=size, blur=blur))
    parsed = parse_tick_label(read)
    assert parsed is not None, f"{text!r} read as {read!r}"
    assert parsed.value == pytest.approx(parse_tick_label(text).value), f"{text!r} read as {read!r}"
    assert conf >= engine.cfg.number_min_conf


@pytest.mark.parametrize("text,value", [("10k", 10000.0), ("2.5k", 2500.0), ("100K", 100000.0), ("1E5", 100000.0)])
def test_targeted_number_does_not_force_letters_into_digits(engine, text, value):
    """A digit whitelist alone would turn these into 10, 2.5, 100 and 15."""
    read, _ = engine.targeted_number(crop_image(text, size=26))
    assert parse_tick_label(read).value == value


def raised_exponent_crop(base="10", exponent="5", size=30):
    """Return a crop that draws a label like 10^5, with a smaller, raised exponent."""
    font = ImageFont.truetype(FONT_PATH, size)
    small = ImageFont.truetype(FONT_PATH, int(size * 0.65))
    width = font.getlength(base) + small.getlength(exponent) + 14
    image = Image.new("L", (int(width), int(size * 2.0)), 255)
    draw = ImageDraw.Draw(image)
    draw.text((6, 8 + int(size * 0.3)), base, font=font, fill=0)
    draw.text((6 + font.getlength(base) + 1, 8), exponent, font=small, fill=0)
    return np.asarray(image)


@pytest.mark.parametrize("exponent,value", [("3", 1e3), ("4", 1e4), ("5", 1e5), ("6", 1e6), ("-3", 1e-3), ("0", 1.0)])
def test_targeted_number_reads_raised_exponents_by_geometry(engine, exponent, value):
    read, conf = engine.targeted_number(raised_exponent_crop(exponent=exponent))
    assert read == f"10^{exponent}"
    assert parse_tick_label(read).value == value
    assert conf >= engine.cfg.number_min_conf


def test_targeted_number_keeps_a_plain_104_ambiguous(engine):
    read, _ = engine.targeted_number(crop_image("104", size=26))
    assert read == "104"
    assert parse_tick_label(read).alternatives == [104.0, 10000.0]


def test_targeted_number_on_blank_crop(engine):
    assert engine.targeted_number(np.full((40, 80), 255, dtype=np.uint8)) == ("", 0.0)


def test_targeted_number_rejects_letters(engine):
    assert engine.targeted_number(crop_image("mL", size=26))[0] == ""


# --- rotated-pass filtering and merging -------------------------------------


def word(text, bbox, conf=90.0, rotation=90, line=("1", "1", "1")):
    return _Word(token=TextToken(text=text, bbox=bbox, conf=conf, source="ocr", rotation=rotation), line=line)


def test_rotated_filter_keeps_a_tall_title_line(engine):
    words = [word("Molar", (10, 300, 40, 400)), word("mass", (10, 200, 40, 290)), word("(g/mol)", (10, 60, 40, 190))]
    assert [w.token.text for w in engine._keep_rotated(words)] == ["Molar", "mass", "(g/mol)"]


def test_rotated_filter_keeps_a_short_token_on_a_tall_line(engine):
    words = [word("M,", (10, 300, 40, 360), conf=70.0), word("[kg/mol]", (10, 120, 40, 290), conf=85.0)]
    assert len(engine._keep_rotated(words)) == 2


def test_rotated_filter_drops_wide_lines(engine):
    """A line that is wider than tall in the input image is sideways horizontal text."""
    words = [word("ono", (100, 200, 240, 240))]
    assert engine._keep_rotated(words) == []


def test_rotated_filter_keeps_long_confident_words_regardless_of_shape(engine):
    words = [word("Retention", (100, 200, 240, 240), conf=96.0)]
    assert len(engine._keep_rotated(words)) == 1


def test_rotated_filter_drops_low_confidence_lines(engine):
    words = [word("ab", (10, 300, 40, 340), conf=40.0, line=("2", "1", "1")), word("cd", (10, 200, 40, 280), conf=40.0, line=("2", "1", "1"))]
    assert engine._keep_rotated(words) == []


def test_rotated_filter_drops_single_glyph_lines(engine):
    assert engine._keep_rotated([word("L", (10, 300, 40, 380), conf=89.0)]) == []


@pytest.mark.parametrize("text", ["WwW", "aaa", "NNN", "oooo"])
def test_rotated_filter_drops_repeated_letter_patterns(engine, text):
    assert engine._keep_rotated([word(text, (10, 300, 40, 380), conf=61.0)]) == []


def token(text, bbox, conf=90.0, rotation=0):
    return TextToken(text=text, bbox=bbox, conf=conf, source="ocr", rotation=rotation)


def test_nms_keeps_the_better_of_two_readings():
    cfg = OcrConfig()
    kept = _non_max_suppression([token("15", (10, 10, 40, 30), conf=70), token("1.5", (11, 11, 41, 31), conf=96)], cfg)
    assert [t.text for t in kept] == ["1.5"]


def test_nms_keeps_disjoint_tokens():
    cfg = OcrConfig()
    kept = _non_max_suppression([token("1.0", (10, 10, 40, 30)), token("2.0", (60, 10, 90, 30))], cfg)
    assert [t.text for t in kept] == ["1.0", "2.0"]


def test_nms_prefers_upright_numbers_over_sideways_garbage():
    cfg = OcrConfig()
    kept = _non_max_suppression(
        [token("3.5", (100, 200, 140, 240), conf=69), token("WwW", (100, 200, 120, 240), conf=61, rotation=90)], cfg
    )
    assert [t.text for t in kept] == ["3.5"]


def test_nms_prefers_a_rotated_word_over_upright_scraps():
    cfg = OcrConfig()
    kept = _non_max_suppression(
        [token("mass", (10, 100, 40, 200), conf=95, rotation=90), token("NL", (12, 120, 38, 150), conf=60)], cfg
    )
    assert [t.text for t in kept] == ["mass"]


def test_nms_is_order_independent():
    cfg = OcrConfig()
    tokens = [token("aa", (0, 0, 10, 10)), token("bb", (0, 0, 10, 10)), token("cc", (50, 0, 60, 10))]
    assert _non_max_suppression(tokens, cfg) == _non_max_suppression(list(reversed(tokens)), cfg)


# --- whole figures ----------------------------------------------------------


def synthetic_plot(dpi=300):
    """Return an RGB plot and the true ink box of each tick label, in pixel coordinates."""
    fig, ax = plt.subplots(figsize=(4.5, 3.2), dpi=dpi)
    x = np.linspace(2, 8, 200)
    ax.plot(x, np.exp(-((x - 5) ** 2)), color="tab:red", linewidth=1.5)
    ax.set_xlim(2, 8)
    ax.set_ylim(0, 1.2)
    ax.set_xticks([2, 4, 6, 8])
    ax.set_yticks([0.0, 0.4, 0.8, 1.2])
    ax.set_xlabel("Retention volume (mL)")
    ax.set_ylabel("Detector response (a.u.)")
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_height = fig.canvas.get_width_height()[1]
    labels = [(label.get_text(), label.get_window_extent(renderer)) for label in ax.get_xticklabels() + ax.get_yticklabels()]
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    plt.close(fig)
    buffer.seek(0)
    rgb = np.asarray(Image.open(buffer).convert("RGB"))
    truth = {}
    for text, extent in labels:
        x0, x1 = int(extent.x0) - 1, int(extent.x1) + 2
        y0, y1 = int(canvas_height - extent.y1) - 1, int(canvas_height - extent.y0) + 2
        rows, cols = np.where(rgb[y0:y1, x0:x1].min(axis=2) < 128)
        truth[text] = (cols.min() + x0 - 0.5, rows.min() + y0 - 0.5, cols.max() + x0 + 0.5, rows.max() + y0 + 0.5)
    return rgb, truth


def test_figure_tokens_recovers_labels_titles_and_positions(engine):
    rgb, truth = synthetic_plot()
    tokens = engine.figure_tokens(rgb)
    height, width = rgb.shape[:2]
    for t in tokens:
        x0, y0, x1, y1 = t.bbox
        assert -0.5 <= x0 <= x1 <= width - 0.5 and -0.5 <= y0 <= y1 <= height - 0.5
    upright = {t.text: t for t in tokens if t.rotation == 0}
    # every tick label is found, including isolated single digits, and its box matches its ink
    for text, ink in truth.items():
        assert text in upright, f"{text} missing from {sorted(upright)}"
        assert_box_close(upright[text].bbox, ink, tolerance=2.0)
    assert {"Retention", "volume", "(mL)"} <= set(upright)
    rotated = [t for t in tokens if t.rotation == 90]
    assert [t.text for t in sorted(rotated, key=lambda t: -t.bbox[1])] == ["Detector", "response", "(a.u.)"]
    assert tokens == sorted(tokens, key=lambda t: (t.bbox[1], t.bbox[0], t.text, t.rotation))


def test_figure_tokens_has_no_rotated_garbage_on_horizontal_text(engine):
    image = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT_PATH, 28)
    for row, text in enumerate(("Retention volume (mL)", "Molar mass 96/4 50/50", "2.5 3.0 3.5 4.0 4.5", "ELSD response 10000")):
        draw.text((40, 40 + 110 * row), text, font=font, fill="black")
    tokens = engine.figure_tokens(np.asarray(image))
    assert tokens
    assert all(t.rotation == 0 for t in tokens)


def test_figure_tokens_are_independent_copies(engine):
    rgb, _ = synthetic_plot()
    first = engine.figure_tokens(rgb)
    expected = dataclasses.replace(first[0])
    first[0].bbox = (0.0, 0.0, 1.0, 1.0)
    assert engine.figure_tokens(rgb)[0] == expected


def test_figure_tokens_blank_figure(engine):
    assert engine.figure_tokens(np.full((200, 300, 3), 255, dtype=np.uint8)) == []


# --- real figures -----------------------------------------------------------


GOLD_DIR = Path(__file__).resolve().parents[1] / "validation" / "gold"


def holdout_names():
    """Names under "holdout" in split.json (never opened by tests); None when unreadable."""
    try:
        return frozenset(json.loads((GOLD_DIR / "split.json").read_text(encoding="utf-8"))["holdout"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def render_real(path, page, clip, dpi=400):
    holdout = holdout_names()
    if holdout is None:
        pytest.skip("validation/gold/split.json is not readable; no real paper is used")
    if path.name in holdout:
        pytest.skip(f"hold-out paper, never used in development tests: {path.name}")
    if not path.is_file():
        pytest.skip(f"corpus file not available: {path.name}")
    document = pymupdf.open(str(path))
    pixmap = document[page - 1].get_pixmap(dpi=dpi, clip=pymupdf.Rect(clip), alpha=False, colorspace=pymupdf.csRGB)
    array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3).copy()
    document.close()
    return array


PDF_203 = DATA / "[203] 10.1016j.chroma.2017.01.075.pdf"
PDF_319 = DATA / "[319] c5py00278h.pdf"
PDF_246 = FULL_SET / "[246] Sinha2012.pdf"
CLIP_203 = (3, (305, 175, 560, 375))
CLIP_319 = (6, (60, 540, 300, 680))
CLIP_246 = (3, (70, 370, 320, 535))


def test_real_ocr_papers_are_not_holdout_papers(tmp_path):
    """No paper used by the real-figure tests is a hold-out paper, and render_real refuses one."""
    holdout = holdout_names()
    if holdout is None:
        pytest.skip("validation/gold/split.json is not readable")
    assert holdout and not {PDF_203.name, PDF_319.name, PDF_246.name} & holdout
    stand_in = tmp_path / sorted(holdout)[0]  # an empty file with a hold-out name: must not be opened
    stand_in.write_bytes(b"")
    with pytest.raises(pytest.skip.Exception, match="hold-out"):
        render_real(stand_in, 1, (0, 0, 10, 10))


def numbers(tokens):
    return {parse_tick_label(t.text).value for t in tokens if parse_tick_label(t.text) is not None}


def test_real_critical_diagram_tick_labels_and_titles(engine):
    tokens = engine.figure_tokens(render_real(PDF_203, *CLIP_203))
    expected = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0}
    assert len(numbers(tokens) & expected) >= 16
    upright = {t.text for t in tokens if t.rotation == 0}
    assert {"elution", "volume", "[mL]"} <= upright
    rotated = {t.text for t in tokens if t.rotation == 90}
    assert "[kg/mol]" in rotated
    assert all(t.rotation != 270 for t in tokens), "no top-to-bottom text is printed in this figure"


def test_real_log_axis_figure(engine):
    tokens = engine.figure_tokens(render_real(PDF_319, *CLIP_319))
    expected = {2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 10000.0}
    assert len(numbers(tokens) & expected) >= 7
    assert {"Retention", "volume", "(mL)"} <= {t.text for t in tokens if t.rotation == 0}
    assert {"Molar", "mass"} <= {t.text for t in tokens if t.rotation == 90}


def test_real_decimal_comma_figure(engine):
    tokens = engine.figure_tokens(render_real(PDF_246, *CLIP_246))
    assert len(numbers(tokens) & {2.8, 3.0, 3.2, 3.4, 3.6, 3.8}) >= 5
    assert {"ELSD", "detector", "response"} <= {t.text for t in tokens if t.rotation == 90}


def real_label_boxes():
    """Label boxes measured on the 400 DPI crops, with the values printed there."""
    boxes = []
    for k, value in enumerate(("1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "1.8", "1.9")):
        centre = 211 + 130.2 * k
        boxes.append(("203", value, (int(centre - 46), 936, int(centre + 46), 980)))
    for k, value in enumerate(("0", "10", "20", "30", "40", "50", "60")):
        centre = 912 - 132.2 * k
        boxes.append(("203", value, (130, int(centre - 24), 192, int(centre + 24))))
    for k, value in enumerate(("2.0", "2.5", "3.0", "3.5", "4.0", "4.5", "5.0")):
        centre = 264 + 143.6 * k
        boxes.append(("319", value, (int(centre - 46), 606, int(centre + 46), 654)))
    boxes.append(("319", "10000", (95, 555, 226, 604)))
    for k, value in enumerate(("2,8", "3,0", "3,2", "3,4", "3,6", "3,8")):
        centre = 138 + 217.5 * k
        boxes.append(("246", value, (int(centre - 40), 762, int(centre + 40), 802)))
    return boxes


def test_real_tick_labels_read_with_targeted_number(engine):
    sources = {"203": (PDF_203, *CLIP_203), "319": (PDF_319, *CLIP_319), "246": (PDF_246, *CLIP_246)}
    images = {}
    wrong = []
    n_checked = 0
    for name, truth, (x0, y0, x1, y1) in real_label_boxes():
        if name not in images:
            path, page, clip = sources[name]
            if not path.is_file():
                continue
            images[name] = render_real(path, page, clip)
        read, conf = engine.targeted_number(images[name][y0:y1, x0:x1])
        parsed = parse_tick_label(read)
        n_checked += 1
        if parsed is None or parsed.value != pytest.approx(parse_tick_label(truth).value) or conf < 50:
            wrong.append((truth, read, conf))
    if not n_checked:
        pytest.skip("corpus files not available")
    assert wrong == []


# --- Decimal separators from the image of a number ------------------------------------------------


def _number_crop(text: str, size: int = 40, blur: float = 0.0) -> np.ndarray:
    """A grayscale crop of a printed number with a real TrueType font."""
    font = ImageFont.truetype(FONT_PATH, size)
    box = font.getbbox(text)
    image = Image.new("L", (box[2] - box[0] + 16, box[3] - box[1] + 16), 255)
    ImageDraw.Draw(image).text((8 - box[0], 8 - box[1]), text, font=font, fill=0)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(image)


@pytest.mark.parametrize(
    ("text", "digits", "places"),
    [("2,6", 2, 1), ("3.5", 2, 1), ("10.25", 4, 2), ("0.5", 2, 1), ("12.5", 3, 1)],
)
def test_separator_is_found_between_the_digits(text, digits, places):
    from chromfig.ocr import separator_evidence

    evidence = separator_evidence(_number_crop(text), digits)
    assert evidence.known and evidence.places == places


@pytest.mark.parametrize(("text", "digits"), [("26", 2), ("100", 3), ("4000", 4), ("10", 2), ("175", 3)])
def test_integers_show_no_separator(text, digits):
    from chromfig.ocr import separator_evidence

    evidence = separator_evidence(_number_crop(text), digits)
    assert evidence.known and evidence.places is None


@pytest.mark.parametrize(("text", "digits", "places"), [("2,8", 2, 1), ("3.0", 2, 1)])
def test_a_separator_touching_blurred_digits_is_still_found(text, digits, places):
    from chromfig.ocr import separator_evidence

    evidence = separator_evidence(_number_crop(text, size=28, blur=1.0), digits)
    assert evidence.known and evidence.places == places


def test_unsegmentable_digits_give_no_evidence():
    from chromfig.ocr import separator_evidence

    crop = _number_crop("26")
    assert not separator_evidence(crop, 3).known  # the text claims three digits, the image holds two
    assert separator_evidence(np.full((30, 60), 255, dtype=np.uint8), 2).known is False
    assert separator_evidence(crop, 1).known is False



# --- left-over temp folders and child processes (foundation-7) --------------------------


def test_stale_tesseract_temp_folders_are_removed_and_fresh_ones_kept(tmp_path):
    old, fresh = tmp_path / "chromfig_ocr_old1", tmp_path / "chromfig_ocr_new1"
    other = tmp_path / "someone_else_old"
    for folder in (old, fresh, other):
        folder.mkdir()
        (folder / "in.png").write_bytes(b"x")
    two_hours_ago = time.time() - 7200
    os.utime(old, (two_hours_ago, two_hours_ago))
    os.utime(other, (two_hours_ago, two_hours_ago))
    assert ocr_module.clean_stale_temp_dirs(3600, tmp_path) == 1
    assert not old.exists() and fresh.exists() and other.exists()


def test_engine_cleans_stale_temp_folders_once_per_process(monkeypatch):
    calls = []
    monkeypatch.setattr(ocr_module, "_stale_cleanup_done", False)
    monkeypatch.setattr(ocr_module, "clean_stale_temp_dirs", lambda age, root=None: calls.append(age) or 0)
    monkeypatch.setattr(OcrEngine, "_locate_binary", lambda self: None)
    OcrEngine(OcrConfig(timeout_s=60))
    OcrEngine(OcrConfig(timeout_s=60))
    # Never younger than an hour, and well beyond the longest a running call can take.
    assert calls == [max(ocr_module.STALE_TEMP_MIN_AGE_S, 600.0)]


def test_run_child_stops_a_child_that_overruns_its_time():
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        ocr_module.run_child([sys.executable, "-c", "import time; time.sleep(30)"], 0.5)
    assert time.monotonic() - started < 15


def _process_alive(pid):
    """True while a process with this id is running (Windows only)."""
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x00100000 | 0x0001, False, pid)  # SYNCHRONIZE | PROCESS_TERMINATE
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # WAIT_TIMEOUT: still running
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def _terminate(pid):
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x0001, False, pid)
    if handle:
        kernel32.TerminateProcess(ctypes.c_void_p(handle), 1)
        kernel32.CloseHandle(ctypes.c_void_p(handle))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows does not end child processes with their parent")
def test_child_started_by_run_child_dies_with_a_terminated_worker(tmp_path):
    """A worker stopped by TerminateProcess (the pipeline watchdog) takes its OCR child with it."""
    pid_file = tmp_path / "child.pid"
    grandchild = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(120)"
    src = str(Path(ocr_module.__file__).resolve().parents[1])
    worker = (
        f"import sys; sys.path.insert(0, {src!r}); from chromfig.ocr import run_child; "
        f"run_child([sys.executable, '-c', {grandchild!r}], 300)"
    )
    parent = subprocess.Popen([sys.executable, "-c", worker])
    child_pid = None
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not (pid_file.is_file() and pid_file.read_text()):
            time.sleep(0.2)
        child_pid = int(pid_file.read_text())
        assert _process_alive(child_pid)
        parent.terminate()  # TerminateProcess, as Slot.stop does
        parent.wait(30)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and _process_alive(child_pid):
            time.sleep(0.2)
        assert not _process_alive(child_pid), "the OCR child outlived its terminated worker"
    finally:
        if parent.poll() is None:
            parent.kill()
        if child_pid is not None and _process_alive(child_pid):
            _terminate(child_pid)


# --- an explicit Tesseract path is honoured or refused (foundation-8) ---------------------


def test_explicit_binary_that_cannot_run_is_not_replaced_even_when_another_works(monkeypatch):
    monkeypatch.setattr(OcrEngine, "_probe", lambda self, candidate: "tesseract v5" if candidate == "good-bin" else None)
    monkeypatch.setenv("TESSERACT_CMD", "good-bin")
    monkeypatch.setattr(ocr_module.shutil, "which", lambda name: "good-bin" if name == "tesseract" else None)
    engine = OcrEngine(OcrConfig(cmd="C:/no/such/tesseract.exe"))
    assert engine.available is False and engine.cmd is None and engine.version is None and engine.path is None
    assert "C:/no/such/tesseract.exe" in engine.cmd_error


def test_make_reader_refuses_an_explicit_binary_that_cannot_run(monkeypatch):
    from chromfig.config import PipelineConfig
    from chromfig.textread import OcrEngineUnavailable, make_reader, require_engine

    monkeypatch.setattr(OcrEngine, "_probe", lambda self, candidate: "tesseract v5" if candidate == "good-bin" else None)
    monkeypatch.setenv("TESSERACT_CMD", "good-bin")
    cfg = PipelineConfig()
    cfg.ocr_engine = "tesseract"
    cfg.ocr = dataclasses.replace(cfg.ocr, cmd="C:/no/such/tesseract.exe")
    with pytest.raises(OcrEngineUnavailable, match="cannot be run"):
        make_reader(cfg)
    with pytest.raises(OcrEngineUnavailable, match="cannot be run"):
        require_engine("tesseract", cfg.ocr)
    require_engine("tesseract")  # without the OCR config only the engine name is checked


def test_resolved_binary_path_is_recorded(engine):
    from chromfig.textread import EngineReader

    assert engine.path is not None and Path(engine.path).is_absolute() and Path(engine.path).is_file()
    assert EngineReader("tesseract", tesseract=engine).binary_paths() == {"tesseract_path": engine.path}


# --- TESSERACT_CMD is an explicit path too (round 6) -----------------------------------------


def test_tesseract_cmd_naming_a_missing_binary_is_not_replaced_by_another(monkeypatch):
    monkeypatch.setattr(OcrEngine, "_probe", lambda self, candidate: "tesseract v5" if candidate == "good-bin" else None)
    monkeypatch.setenv("TESSERACT_CMD", "C:/no/such/tesseract.exe")
    monkeypatch.setattr(ocr_module.shutil, "which", lambda name: "good-bin" if name == "tesseract" else None)
    monkeypatch.setattr(ocr_module, "_COMMON_INSTALL_PATHS", ("good-bin",))
    engine = OcrEngine()
    assert engine.available is False and engine.cmd is None and engine.path is None
    assert "TESSERACT_CMD" in engine.cmd_error and "C:/no/such/tesseract.exe" in engine.cmd_error
    # cfg.cmd still comes first: a working explicit binary is used and the variable is not consulted
    assert OcrEngine(OcrConfig(cmd="good-bin")).cmd == "good-bin"
    # an empty or blank variable counts as unset
    monkeypatch.setenv("TESSERACT_CMD", "  ")
    assert OcrEngine().cmd == "good-bin"


def test_require_engine_stops_on_a_broken_tesseract_cmd(monkeypatch):
    from chromfig.config import PipelineConfig
    from chromfig.textread import OcrEngineUnavailable, make_reader, require_engine

    monkeypatch.setattr(OcrEngine, "_probe", lambda self, candidate: "tesseract v5" if candidate == "good-bin" else None)
    monkeypatch.setattr(ocr_module.shutil, "which", lambda name: "good-bin" if name == "tesseract" else None)
    monkeypatch.setenv("TESSERACT_CMD", "C:/no/such/tesseract.exe")
    cfg = PipelineConfig()
    with pytest.raises(OcrEngineUnavailable, match="TESSERACT_CMD"):
        require_engine(cfg.ocr_engine, cfg.ocr)
    with pytest.raises(OcrEngineUnavailable, match="TESSERACT_CMD"):
        make_reader(cfg)
    monkeypatch.delenv("TESSERACT_CMD")
    require_engine(cfg.ocr_engine, cfg.ocr)  # nothing explicit: no error
