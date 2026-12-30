"""Tests of the reference-PDF generator.

The guarantees that matter are that the truth records describe what is really on
the page and that generation is deterministic. Pages are rendered and compared
with the truth using code that does not share the generator's drawing logic, and
several tests perturb the truth to confirm that the checks can fail.
"""

from __future__ import annotations

import copy
import difflib
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage

from chromfig.benchmark import generate as gen

SEED = gen.DEFAULT_SEED
MINOR_TICK_PT = 2.0
RENDER_DPI = 300

# One clean and one degraded delivery from every family, in addition to the smoke set.
DELIVERY_SAMPLE = (
    "chrom_overlap__r150j75",
    "chrom_stacked_colour__outlined",
    "chrom_many_peaks__r600png",
    "chrom_overlay_styles__outlined",
    "chrom_single__scan",
    "cd_log_plain__r150j75",
    "cd_few_labels__scan_notext",
    "cd_log_math__outlined",
    "cd_one_label__r600png",
    "cal_log_plain__scan",
    "cal_log_math__r150j75",
    "sec_mals_log__r150j75",
    "gradient_profile__scan_notext",
    "mp_grid_stacked__r150j75",
    "mp_shared_x__outlined",
    "mp_side_chrom_cd__scan",
    "err_cd_xerr__scan",
    "err_mn_conversion__r300j75",
    "inset_zoom__scan",
    "broken_repeated__outlined",
    "neg_mwd__scan",
    "neg_ms__r300j75",
)


def load_truth(out_dir: Path, case_id: str) -> dict[str, Any]:
    return json.loads((out_dir / "truth" / f"{case_id}.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def _render(pdf_path: str, page_index: int, dpi: int) -> np.ndarray:
    doc = pymupdf.open(pdf_path)
    pixmap = doc[page_index].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    image = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width).copy()
    doc.close()
    return image


def render_gray(out_dir: Path, truth: dict[str, Any], dpi: int = RENDER_DPI) -> np.ndarray:
    return _render(str(out_dir / "pdfs" / f"{truth['case_id']}.pdf"), truth["page_number"] - 1, dpi)


def ink_level(gray: np.ndarray) -> float:
    """Grey level below which a pixel counts as ink; adapts to scanned paper tone."""
    return float(np.median(gray)) - 45.0


def to_pixels(truth: dict[str, Any], panel: dict[str, Any], x: Any, y: Any, y_axis: str, dpi: int) -> tuple[np.ndarray, np.ndarray]:
    """Data coordinates to pixel coordinates in a rendering of the page."""
    u_pt, v_pt = gen.panel_to_page(panel, x, y, y_axis)
    u_pt, v_pt = gen.apply_page_transform(truth, u_pt, v_pt)
    scale = dpi / 72.0
    return u_pt * scale - 0.5, v_pt * scale - 0.5


def densify(u: np.ndarray, v: np.ndarray, step: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Points every ``step`` pixels along a polyline."""
    distance = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(u), np.diff(v)))))
    samples = np.arange(0.0, distance[-1] + step * 0.5, step)
    return np.interp(samples, distance, u), np.interp(samples, distance, v)


def hit_rate(gray: np.ndarray, u: np.ndarray, v: np.ndarray, radius: int) -> float:
    """Fraction of positions with ink within a square of half-width ``radius``."""
    darkest = ndimage.minimum_filter(gray, size=2 * radius + 1)
    rows = np.clip(np.rint(v).astype(int), 0, gray.shape[0] - 1)
    cols = np.clip(np.rint(u).astype(int), 0, gray.shape[1] - 1)
    return float(np.mean(darkest[rows, cols] < ink_level(gray)))


def visible_samples(truth: dict[str, Any], panel: dict[str, Any], u: np.ndarray, v: np.ndarray, dpi: int) -> tuple[np.ndarray, np.ndarray]:
    """Drop line samples that lie under the white face of a hollow marker."""
    keep = np.ones(u.shape, bool)
    for series in panel["series"]:
        if series["type"] == "measured_marker" and not series["marker_filled"]:
            mark_u, mark_v = to_pixels(truth, panel, series["x"], series["y"], series["y_axis"], dpi)
            radius = series["marker_size_pt"] * dpi / 72.0 / 2.0 + 2.0
            for a, b in zip(mark_u, mark_v):
                keep &= np.hypot(u - a, v - b) > radius
    return u[keep], v[keep]


def series_hit_rate(gray: np.ndarray, truth: dict[str, Any], panel: dict[str, Any], series: dict[str, Any], dpi: int) -> float:
    scale = dpi / 72.0
    x, y = np.asarray(series["x"], float), np.asarray(series["y"], float)
    u, v = to_pixels(truth, panel, x, y, series["y_axis"], dpi)
    if series["type"] == "measured_marker":
        radius = int(math.ceil(series["marker_size_pt"] * scale / 2.0)) + 2
        return hit_rate(gray, u, v, radius)
    if series["drawn_as"] == "sticks":
        u_mid, v_mid = to_pixels(truth, panel, x, y * 0.5, series["y_axis"], dpi)
        return hit_rate(gray, u_mid, v_mid, 3)
    if series["drawn_as"] == "bars":
        u_mid, v_mid = to_pixels(truth, panel, x, y * 0.5, series["y_axis"], dpi)
        return hit_rate(gray, u_mid, v_mid, 2)
    radius = int(math.ceil(series["line_width_pt"] * scale / 2.0)) + 2
    dense_u, dense_v = densify(u, v)
    dense_u, dense_v = visible_samples(truth, panel, dense_u, dense_v, dpi)
    return hit_rate(gray, dense_u, dense_v, radius)


def required_hit_rate(series: dict[str, Any], delivery: str) -> float:
    degraded = delivery in ("scan", "raster")
    if series["line_style"] in ("dashed", "dotted", "dashdot") and series["type"] != "measured_marker":
        return 0.45
    return 0.95 if degraded else 0.985


def check_series_ink(out_dir: Path, truth: dict[str, Any]) -> None:
    gray = render_gray(out_dir, truth)
    for panel in truth["panels"]:
        for series in panel["series"]:
            rate = series_hit_rate(gray, truth, panel, series, RENDER_DPI)
            needed = required_hit_rate(series, truth["attributes"]["delivery"])
            assert rate >= needed, f"{truth['case_id']} panel {panel['panel_id']} series {series['series_id']}: hit rate {rate:.3f}"


def explained_mask(truth: dict[str, Any], panel: dict[str, Any], shape: tuple[int, int], dpi: int) -> np.ndarray:
    """Pixels that the truth accounts for inside one panel."""
    scale = dpi / 72.0
    canvas = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(canvas)
    skeleton = Image.new("L", (shape[1], shape[0]), 0)  # 1-pixel centre lines, widened below
    skeleton_draw = ImageDraw.Draw(skeleton)
    line_radius = 0.0

    def rectangle(box: list[float], margin: float) -> None:
        draw.rectangle([box[0] * scale - margin, box[1] * scale - margin, box[2] * scale + margin, box[3] * scale + margin], fill=255)

    for series in panel["series"]:
        x, y = np.asarray(series["x"], float), np.asarray(series["y"], float)
        u, v = to_pixels(truth, panel, x, y, series["y_axis"], dpi)
        if series["drawn_as"] == "bars":
            left, top = to_pixels(truth, panel, x - 0.31, y, series["y_axis"], dpi)
            right, bottom = to_pixels(truth, panel, x + 0.31, np.zeros_like(y), series["y_axis"], dpi)
            for box in zip(left, top, right, bottom):
                draw.rectangle([box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4], fill=255)
        elif series["drawn_as"] == "sticks":
            _, bottom = to_pixels(truth, panel, x, np.zeros_like(y), series["y_axis"], dpi)
            for ui, vi, bi in zip(u, v, bottom):
                draw.line([(float(ui), float(vi)), (float(ui), float(bi))], fill=255, width=int(series["line_width_pt"] * scale + 6))
        elif series["type"] == "measured_marker":
            radius = (0.75 * series["marker_size_pt"] + 1.0) * scale
            for ui, vi in zip(u, v):
                draw.ellipse([ui - radius, vi - radius, ui + radius, vi + radius], fill=255)
            for low, high, direction in ((series["xerr_low"], series["xerr_high"], "x"), (series["yerr_low"], series["yerr_high"], "y")):
                if low is None:
                    continue
                low_v, high_v = np.asarray(low, float), np.asarray(high, float)
                if direction == "x":
                    p, q = to_pixels(truth, panel, x - low_v, y, series["y_axis"], dpi), to_pixels(truth, panel, x + high_v, y, series["y_axis"], dpi)
                else:
                    p, q = to_pixels(truth, panel, x, y - low_v, series["y_axis"], dpi), to_pixels(truth, panel, x, y + high_v, series["y_axis"], dpi)
                for a, b, c, d in zip(p[0], p[1], q[0], q[1]):
                    draw.line([(float(a), float(b)), (float(c), float(d))], fill=255, width=int(6 * scale))
                    for ex, ey in ((a, b), (c, d)):  # the caps extend past the end of the bar
                        draw.rectangle([ex - 3 * scale, ey - 3 * scale, ex + 3 * scale, ey + 3 * scale], fill=255)
        else:
            skeleton_draw.line(list(zip(u.tolist(), v.tolist())), fill=255, width=1)
            line_radius = max(line_radius, series["line_width_pt"] * scale / 2.0 + 3.5)
    if panel["legend"]["bbox_pt"]:
        rectangle(panel["legend"]["bbox_pt"], 4.0)
    if panel["printed_label_bbox_pt"]:
        rectangle(panel["printed_label_bbox_pt"], 4.0)
    for note in panel["annotations"]:
        rectangle(note["bbox_pt"], 4.0)
    for guide in panel["guides_x"]:
        u, _ = to_pixels(truth, panel, [guide], [panel["y"]["limits"][0]], "primary", dpi)
        draw.line([(float(u[0]), 0.0), (float(u[0]), float(shape[0]))], fill=255, width=7)
    for other in truth["panels"]:
        if other["inset_of"] == panel["panel_id"]:
            x0, y0, x1, y1 = other["plot_rect_pt"]
            rectangle([x0 - 32.0, y0 - 6.0, x1 + 6.0, y1 + 20.0], 2.0)
    mask = np.asarray(canvas) > 0
    centre_lines = np.asarray(skeleton) > 0
    if centre_lines.any():
        x0, y0, x1, y1 = [int(v * scale) for v in panel["plot_rect_pt"]]
        window = (slice(max(y0 - 30, 0), y1 + 30), slice(max(x0 - 30, 0), x1 + 30))
        mask[window] |= ndimage.distance_transform_edt(~centre_lines[window]) <= line_radius
    return mask


def plot_interior(panel: dict[str, Any], shape: tuple[int, int], dpi: int, margin_pt: float) -> np.ndarray:
    """Mask of the plot rectangle minus a border that may hold spines and ticks."""
    scale = dpi / 72.0
    x0, y0, x1, y1 = panel["plot_rect_pt"]
    mask = np.zeros(shape, bool)
    mask[int((y0 + margin_pt) * scale):int((y1 - margin_pt) * scale), int((x0 + margin_pt) * scale):int((x1 - margin_pt) * scale)] = True
    return mask


def unexplained_ink(out_dir: Path, truth: dict[str, Any]) -> dict[str, int]:
    """Dark pixels inside each plot that are not attributable to anything in the truth."""
    gray = render_gray(out_dir, truth)
    dark = gray < ink_level(gray)
    margin = 6.0 + truth["attributes"]["style"]["axis_width"]
    return {
        panel["panel_id"]: int(np.count_nonzero(dark & plot_interior(panel, gray.shape, RENDER_DPI, margin) & ~explained_mask(truth, panel, gray.shape, RENDER_DPI)))
        for panel in truth["panels"]
    }


def run_centres(flags: np.ndarray) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(int), [0]))))
    return (edges[::2] + edges[1::2] - 1) / 2.0


def check_ticks_drawn(out_dir: Path, truth: dict[str, Any]) -> int:
    """Check every tick of every axis against the rendering; returns ticks verified."""
    gray = render_gray(out_dir, truth)
    dark = gray < ink_level(gray)
    scale = RENDER_DPI / 72.0
    style = truth["attributes"]["style"]
    tolerance = 1.5 * max(1.0, RENDER_DPI / float(truth["attributes"]["dpi"] or RENDER_DPI))
    checked = 0
    for panel in truth["panels"]:
        x0, y0, x1, y1 = panel["plot_rect_pt"]
        markers: list[tuple[np.ndarray, np.ndarray, float]] = []
        for series in panel["series"]:
            if series["type"] == "measured_marker":
                mark_u, mark_v = to_pixels(truth, panel, series["x"], series["y"], series["y_axis"], RENDER_DPI)
                markers.append((mark_u, mark_v, series["marker_size_pt"] * scale))
        # (axis, position of the axis line in pixels, sign of the outward direction, values mapped along the axis)
        specs = [("x", panel["x"], y1 * scale - 0.5, 1)]
        specs.append(("y", panel["y"], x0 * scale - 0.5, -1))
        if panel["y2"] is not None:
            specs.append(("y2", panel["y2"], x1 * scale - 0.5, 1))
        for name, axis, line_pos, outward in specs:
            values = [*axis["ticks"], *axis["minor_ticks"]]
            if not values or not axis["line_drawn"]:
                continue
            direction = style["tick_dir"]
            near = 0.5 * style["axis_width"] * scale + 1.5
            far = (MINOR_TICK_PT if direction != "inout" else MINOR_TICK_PT / 2.0) * scale - 1.5
            sign = outward if direction != "in" else -outward
            lo, hi = sorted((line_pos + sign * near, line_pos + sign * far))
            lo_i, hi_i = int(round(lo)), int(round(hi)) + 1
            if name == "x":
                u, _ = to_pixels(truth, panel, values, [panel["y"]["limits"][0]] * len(values), "primary", RENDER_DPI)
                expected = u
                across = np.full(u.shape, 0.5 * (lo_i + hi_i))
                strip = dark[lo_i:hi_i, :]
                found_all = run_centres(strip.any(axis=0))
                start, stop = x0 * scale, x1 * scale
            else:
                y_axis = "secondary" if name == "y2" else "primary"
                _, v = to_pixels(truth, panel, [panel["x"]["limits"][0]] * len(values), values, y_axis, RENDER_DPI)
                expected = v
                across = np.full(v.shape, 0.5 * (lo_i + hi_i))
                strip = dark[:, lo_i:hi_i]
                found_all = run_centres(strip.any(axis=1))
                start, stop = y0 * scale, y1 * scale
            visible = (expected > start + 4.0) & (expected < stop - 4.0)
            if direction == "in":
                # A marker sitting on the axis can cover an inner tick mark.
                for mark_u, mark_v, size in markers:
                    along, cross = (mark_u, mark_v) if name == "x" else (mark_v, mark_u)
                    near = np.abs(expected[:, None] - along[None, :]) < 0.8 * size + 3.0
                    close = np.abs(across[:, None] - cross[None, :]) < 0.8 * size + 3.0
                    visible &= ~np.any(near & close, axis=1)
            expected = expected[visible]
            found = found_all[(found_all > start + 4.0) & (found_all < stop - 4.0)]
            profile = strip.any(axis=0 if name == "x" else 1)
            for position in expected:
                if direction == "in":
                    # A curve running along the axis merges with inner ticks, so only require ink here.
                    low, high = int(position - tolerance), int(position + tolerance) + 1
                    assert profile[low:high].any(), f"{truth['case_id']} {panel['panel_id']}.{name}: no ink at tick {position:.1f}"
                else:
                    assert found.size and np.min(np.abs(found - position)) <= tolerance, f"{truth['case_id']} {panel['panel_id']}.{name}: no tick at {position:.1f}"
                checked += 1
            if direction != "in":
                for position in found:
                    assert expected.size and np.min(np.abs(expected - position)) <= tolerance, f"{truth['case_id']} {panel['panel_id']}.{name}: unexpected tick at {position:.1f}"
    return checked


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    out = tmp_path_factory.mktemp("smoke run [a]")
    return out, gen.generate_benchmark(out, seed=SEED, subset="smoke")


@pytest.fixture(scope="module")
def vector_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    out = tmp_path_factory.mktemp("vector")
    cases = [case for case in gen.list_cases() if case.delivery.key == "vector"]
    gen.generate_cases(cases, out, SEED)
    return out, [case.case_id for case in cases]


@pytest.fixture(scope="module")
def sample_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    out = tmp_path_factory.mktemp("sample")
    wanted = set(DELIVERY_SAMPLE)
    cases = [case for case in gen.list_cases() if case.case_id in wanted]
    assert len(cases) == len(wanted)
    gen.generate_cases(cases, out, SEED)
    return out, [case.case_id for case in cases]


# --- Design -------------------------------------------------------------------------


def test_case_design_matrix_covers_families_and_deliveries() -> None:
    cases = gen.list_cases()
    assert 80 <= len(cases) <= 140
    assert len({c.case_id for c in cases}) == len(cases)
    assert all(re.fullmatch(r"[a-z0-9_]+", c.case_id) for c in cases)
    assert {c.recipe.family for c in cases} == set(gen.FAMILIES)
    keys = {c.delivery.key for c in cases}
    combos = {f"r{dpi}{suffix}" for dpi in (150, 300, 600) for suffix in ("png", "j75", "j90")}
    assert combos <= keys, combos - keys
    assert {"vector", "outlined", "scan", "scan_notext"} <= keys
    clean = {"vector", "outlined", "r300png", "r600png"}
    degraded = {"r150j75", "r150j90", "r150png", "r300j75", "r300j90", "r600j75", "r600j90", "scan", "scan_notext"}
    for family in gen.FAMILIES:
        own = {c.delivery.key for c in cases if c.recipe.family == family}
        assert own & clean, family
        assert own & degraded, family


def test_style_variation_required_by_the_task_is_present() -> None:
    styles = {recipe.style for recipe in gen.RECIPES}
    assert {s.spines for s in styles} == {"box", "L"}
    assert {s.tick_dir for s in styles} == {"in", "out", "inout"}
    assert {s.minor_ticks for s in styles} == {True, False}
    assert {s.black_only for s in styles} == {True, False}
    assert {s.decimal for s in styles} == {".", ","}
    assert {"DejaVu Sans", "DejaVu Serif", "Arial", "Times New Roman"} <= {s.font for s in styles}
    widths = [s.line_width for s in styles]
    assert min(widths) == 0.5 and max(widths) == 2.0


def test_smoke_subset_is_small_and_representative() -> None:
    smoke = gen.list_cases("smoke")
    assert 6 <= len(smoke) <= 12
    full = {c.case_id for c in gen.list_cases()}
    assert {c.case_id for c in smoke} <= full
    assert {c.recipe.family for c in smoke} == set(gen.FAMILIES)
    assert {c.delivery.kind for c in smoke} == {"vector", "vector_outlined", "raster", "scan"}


def test_unknown_subset_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        gen.generate_benchmark(tmp_path, subset="nonsense")


# --- Determinism and bookkeeping ----------------------------------------------------


def test_same_seed_gives_byte_identical_files(smoke_run: tuple[Path, list[str]], tmp_path_factory: pytest.TempPathFactory) -> None:
    first, ids = smoke_run
    second = tmp_path_factory.mktemp("smoke run b")
    assert gen.generate_benchmark(second, seed=SEED, subset="smoke") == ids
    names = sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(second).as_posix() for p in second.rglob("*") if p.is_file())
    assert len(names) == 2 * len(ids) + 1
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_different_seed_changes_the_data(smoke_run: tuple[Path, list[str]], tmp_path_factory: pytest.TempPathFactory) -> None:
    first, _ = smoke_run
    other = tmp_path_factory.mktemp("other seed")
    case = next(c for c in gen.list_cases("smoke") if c.case_id == "chrom_overlap__vector")
    gen.generate_cases([case], other, seed=SEED + 1)
    a = load_truth(first, case.case_id)["panels"][0]["series"][0]["y"]
    b = load_truth(other, case.case_id)["panels"][0]["series"][0]["y"]
    assert not np.allclose(a[: min(len(a), len(b))], b[: min(len(a), len(b))])


def test_manifest_lists_every_case_with_required_attributes(smoke_run: tuple[Path, list[str]]) -> None:
    out, ids = smoke_run
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [c["case_id"] for c in manifest["cases"]] == ids
    assert manifest["seed"] == SEED and manifest["n_cases"] == len(ids)
    assert set(manifest["software"]) >= {"python", "numpy", "matplotlib", "pymupdf"}
    for entry in manifest["cases"]:
        for key in ("family", "style", "delivery", "dpi", "jpeg_quality", "skew_deg", "pdf_sha256", "truth_sha256"):
            assert key in entry
        assert (out / entry["pdf"]).is_file() and (out / entry["truth"]).is_file()
    assert sum(sum(row.values()) for row in manifest["case_matrix"].values()) == len(ids)


def test_deliveries_of_one_recipe_share_data_and_layout(vector_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    vector_truth = load_truth(vector_run[0], "cd_log_plain__vector")
    degraded_truth = load_truth(sample_run[0], "cd_log_plain__r150j75")
    assert vector_truth["panels"] == degraded_truth["panels"]
    assert vector_truth["caption"] == degraded_truth["caption"]
    assert vector_truth["figure_bbox_pt"] == degraded_truth["figure_bbox_pt"]


# --- Page content and storage -------------------------------------------------------


def _all_truths(smoke_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> list[tuple[Path, dict[str, Any]]]:
    return [(out, load_truth(out, case_id)) for out, ids in (smoke_run, sample_run) for case_id in ids]


def test_every_delivery_opens_with_expected_page_count(smoke_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    for out, truth in _all_truths(smoke_run, sample_run):
        with pymupdf.open(out / "pdfs" / f"{truth['case_id']}.pdf") as doc:
            assert len(doc) == truth["n_pages"], truth["case_id"]
            assert 1 <= truth["page_number"] <= len(doc)
            for page in doc:
                assert page.rect.width == pytest.approx(gen.PAGE_WIDTH_PT, abs=0.01)
                assert page.rect.height == pytest.approx(gen.PAGE_HEIGHT_PT, abs=0.01)
            assert "synthetic" in doc.metadata["subject"].lower()


def _page_text(out: Path, truth: dict[str, Any]) -> str:
    with pymupdf.open(out / "pdfs" / f"{truth['case_id']}.pdf") as doc:
        return " ".join(doc[truth["page_number"] - 1].get_text().split())


def test_caption_and_citing_sentences_in_text_layer_when_expected(smoke_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    for out, truth in _all_truths(smoke_run, sample_run):
        text = _page_text(out, truth)
        layer = truth["attributes"]["text_layer"]
        if layer in ("figure_and_page", "page_only"):
            assert truth["caption"] in text, truth["case_id"]
            assert truth["caption"].startswith(truth["figure_label"])
            assert re.search(rf"\b{re.escape(truth['figure_label'].split()[-1])}\b", truth["citing_sentences"][0])
            for sentence in truth["citing_sentences"]:
                assert sentence in text, truth["case_id"]
        elif layer == "hidden_ocr":
            words = truth["caption"].split()
            present = sum(1 for word in words if word in text)
            assert present / len(words) > 0.7, truth["case_id"]
            assert difflib.SequenceMatcher(None, truth["caption"], text[: len(truth["caption"]) * 3]).find_longest_match().size > 8
        else:
            assert layer == "none"
            assert text == "", truth["case_id"]


def test_figure_text_is_extractable_only_in_the_vector_delivery(vector_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    vector = _page_text(vector_run[0], load_truth(vector_run[0], "cd_log_math__vector"))
    assert "Retention volume (mL)" in vector
    outlined = _page_text(sample_run[0], load_truth(sample_run[0], "cd_log_math__outlined"))
    assert "Retention volume (mL)" not in outlined
    assert "Critical diagram" in outlined  # the caption stays real text
    with pymupdf.open(sample_run[0] / "pdfs" / "cd_log_math__outlined.pdf") as doc:
        page = doc[load_truth(sample_run[0], "cd_log_math__outlined")["page_number"] - 1]
        assert not page.get_images()
        assert len(page.get_drawings()) > 100  # glyphs and plot marks are paths


def test_outlined_delivery_keeps_dashes_and_hollow_markers(vector_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    """Guards against the failure of the SVG route, which fills markers and drops dashes."""
    out, _ = sample_run
    truth = load_truth(out, "chrom_overlay_styles__outlined")
    gray = render_gray(out, truth, 600)
    panel = truth["panels"][0]
    styles = {}
    for series in panel["series"]:
        u, v = to_pixels(truth, panel, series["x"], series["y"], "primary", 600)
        dense_u, dense_v = densify(u, v, 1.0)
        styles[series["line_style"]] = hit_rate(gray, dense_u, dense_v, 0)
    assert styles["solid"] > 0.97
    assert styles["dashed"] < 0.8
    assert styles["dotted"] < 0.7

    truth = load_truth(out, "cd_log_math__outlined")
    gray = render_gray(out, truth, 600)
    panel = truth["panels"][0]
    hollow = next(s for s in panel["series"] if s["type"] == "measured_marker" and not s["marker_filled"])
    u, v = to_pixels(truth, panel, hollow["x"], hollow["y"], "primary", 600)
    assert hit_rate(gray, u, v, 0) < 0.3, "hollow markers must not be filled"
    filled = next(s for s in panel["series"] if s["type"] == "measured_marker" and s["marker_filled"])
    u, v = to_pixels(truth, panel, filled["x"], filled["y"], "primary", 600)
    assert hit_rate(gray, u, v, 0) > 0.9


def test_outlined_rendering_matches_vector_rendering(vector_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    vector_truth = load_truth(vector_run[0], "cd_log_math__vector")
    outlined_truth = load_truth(sample_run[0], "cd_log_math__outlined")
    assert vector_truth["figure_bbox_pt"] == outlined_truth["figure_bbox_pt"]
    x0, y0, x1, y1 = [int(v * 200 / 72) for v in vector_truth["figure_bbox_pt"]]
    a = render_gray(vector_run[0], vector_truth, 200)[y0:y1, x0:x1].astype(int)
    b = render_gray(sample_run[0], outlined_truth, 200)[y0:y1, x0:x1].astype(int)
    assert np.mean(np.abs(a - b) > 100) < 0.01


def test_raster_deliveries_have_known_size_and_encoding(smoke_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    seen = set()
    for out, truth in _all_truths(smoke_run, sample_run):
        attributes = truth["attributes"]
        if attributes["delivery"] != "raster":
            continue
        with pymupdf.open(out / "pdfs" / f"{truth['case_id']}.pdf") as doc:
            page = doc[truth["page_number"] - 1]
            infos = page.get_image_info(xrefs=True)
            assert len(infos) == 1
            info = infos[0]
            assert info["bbox"] == pytest.approx(truth["figure_bbox_pt"], abs=0.05)
            assert info["width"] / ((info["bbox"][2] - info["bbox"][0]) / 72.0) == pytest.approx(attributes["dpi"], abs=0.5)
            assert doc.extract_image(info["xref"])["ext"] == attributes["image_format"]
            seen.add((attributes["dpi"], attributes["image_format"], attributes["jpeg_quality"]))
    assert len(seen) >= 4


def test_lower_jpeg_quality_gives_a_smaller_image(tmp_path: Path) -> None:
    cases = [c for c in gen.list_cases() if c.case_id in ("chrom_overlay_styles__r300j75", "chrom_overlay_styles__r300png")]
    gen.generate_cases(cases, tmp_path, SEED)
    sizes = {}
    for case in cases:
        truth = load_truth(tmp_path, case.case_id)
        with pymupdf.open(tmp_path / "pdfs" / f"{case.case_id}.pdf") as doc:
            info = doc[truth["page_number"] - 1].get_image_info(xrefs=True)[0]
            sizes[case.delivery.key] = len(doc.extract_image(info["xref"])["image"])
    assert sizes["r300j75"] < sizes["r300png"]


def test_scan_pages_are_full_page_greyscale_images(smoke_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    count = 0
    for out, truth in _all_truths(smoke_run, sample_run):
        if truth["attributes"]["delivery"] != "scan":
            continue
        count += 1
        with pymupdf.open(out / "pdfs" / f"{truth['case_id']}.pdf") as doc:
            for page in doc:
                infos = page.get_image_info(xrefs=True)
                assert len(infos) == 1
                assert infos[0]["bbox"] == pytest.approx((0.0, 0.0, gen.PAGE_WIDTH_PT, gen.PAGE_HEIGHT_PT), abs=0.05)
                assert (infos[0]["width"], infos[0]["height"]) == (2480, 3510)
                assert infos[0]["colorspace"] == 1
                assert not page.get_drawings()
        skew = abs(truth["attributes"]["skew_deg"])
        assert 0.3 <= skew <= 1.5
        assert truth["page_transform"]["angle_ccw_deg"] == truth["attributes"]["skew_deg"]
    assert count >= 3


def estimate_skew_ccw(dark: np.ndarray, angles_deg: np.ndarray) -> float:
    """Tilt of the strongest straight line in ``dark``, from a projection profile."""
    rows, cols = np.nonzero(dark)
    middle = 0.5 * (cols.min() + cols.max())
    best_angle, best_peak = 0.0, -1
    for angle in angles_deg:
        # A line tilted counter-clockwise on screen has rows that fall as columns rise.
        flattened = np.rint(rows + math.tan(math.radians(angle)) * (cols - middle)).astype(int)
        score = int(np.sum(np.bincount(flattened - flattened.min()) ** 2))
        if score > best_peak:
            best_angle, best_peak = float(angle), score
    return best_angle


def test_scan_rotation_matches_its_recorded_sign_and_size(sample_run: tuple[Path, list[str]]) -> None:
    """Measure the tilt of a plot spine in the scan without using the truth transform."""
    out, ids = sample_run
    checked = 0
    for case_id in ids:
        truth = load_truth(out, case_id)
        if truth["attributes"]["delivery"] != "scan" or not truth["panels"]:
            continue
        panel = truth["panels"][0]
        gray = render_gray(out, truth)
        scale = RENDER_DPI / 72.0
        x0, _, x1, y1 = panel["plot_rect_pt"]
        row = int(y1 * scale)
        window = gray[row - 70:row + 70, int(x0 * scale) + 12:int(x1 * scale) - 12] < ink_level(gray)
        measured = estimate_skew_ccw(window, np.arange(-2.0, 2.0001, 0.02))
        assert measured == pytest.approx(truth["page_transform"]["angle_ccw_deg"], abs=0.08), case_id
        checked += 1
    assert checked >= 3


def test_page_text_avoids_figure_and_caption(smoke_run: tuple[Path, list[str]], sample_run: tuple[Path, list[str]]) -> None:
    for out, truth in _all_truths(smoke_run, sample_run):
        if truth["attributes"]["delivery"] not in ("raster", "vector_outlined"):
            continue
        figure = pymupdf.Rect(truth["figure_bbox_pt"])
        caption = pymupdf.Rect(truth["caption_bbox_pt"])
        assert not figure.intersects(caption), truth["case_id"]
        assert pymupdf.Rect(0, 0, gen.PAGE_WIDTH_PT, gen.PAGE_HEIGHT_PT).contains(figure)
        with pymupdf.open(out / "pdfs" / f"{truth['case_id']}.pdf") as doc:
            for word in doc[truth["page_number"] - 1].get_text("words"):
                box = pymupdf.Rect(word[:4])
                inside = pymupdf.Rect(box.x0 + 1, box.y0 + 2, box.x1 - 1, box.y1 - 2)
                assert not inside.intersects(figure), (truth["case_id"], word[4])


# --- Truth matches the drawing ------------------------------------------------------


def test_series_ink_exists_where_truth_says_for_all_recipes_vector(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    for case_id in ids:
        check_series_ink(out, load_truth(out, case_id))


def test_series_ink_exists_where_truth_says_for_degraded_deliveries(sample_run: tuple[Path, list[str]]) -> None:
    out, ids = sample_run
    for case_id in ids:
        check_series_ink(out, load_truth(out, case_id))


def test_ink_check_fails_when_truth_is_wrong(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    truth = load_truth(out, "chrom_single__vector")
    gray = render_gray(out, truth)
    panel = truth["panels"][0]
    series = panel["series"][0]
    assert series_hit_rate(gray, truth, panel, series, RENDER_DPI) > 0.985
    shifted = copy.deepcopy(series)
    span = panel["y"]["limits"][1] - panel["y"]["limits"][0]
    shifted["y"] = (np.asarray(series["y"]) + 0.07 * span).tolist()
    assert series_hit_rate(gray, truth, panel, shifted, RENDER_DPI) < 0.75
    moved = copy.deepcopy(series)
    moved["x"] = (np.asarray(series["x"]) + 0.5).tolist()
    assert series_hit_rate(gray, truth, panel, moved, RENDER_DPI) < 0.9

    stacked = load_truth(out, "chrom_stacked_black__vector")
    panel = stacked["panels"][0]
    top = panel["series"][-1]
    unshifted = copy.deepcopy(top)
    unshifted["y"] = top["y_true_trace"]
    gray_stacked = render_gray(out, stacked)
    assert series_hit_rate(gray_stacked, stacked, panel, top, RENDER_DPI) > 0.985
    assert series_hit_rate(gray_stacked, stacked, panel, unshifted, RENDER_DPI) < 0.9


def test_no_unexplained_ink_inside_plots(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    for case_id in ids:
        truth = load_truth(out, case_id)
        if truth["attributes"]["style"]["grid"]:
            continue  # gridlines are not part of the truth
        for panel_id, count in unexplained_ink(out, {**truth, "panels": [p for p in truth["panels"] if p["kind"] != "contour"]}).items():
            assert count <= 3, f"{case_id} panel {panel_id}: {count} unexplained dark pixels"


def test_unexplained_ink_check_detects_a_missing_series(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    truth = load_truth(out, "chrom_overlay_colour__vector")
    assert unexplained_ink(out, truth)["main"] <= 3
    truth["panels"][0]["series"] = truth["panels"][0]["series"][:-1]
    assert unexplained_ink(out, truth)["main"] > 500


def test_legend_never_covers_a_series(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    for case_id in ids:
        truth = load_truth(out, case_id)
        for panel in truth["panels"]:
            box = panel["legend"]["bbox_pt"]
            if box is None or panel["legend"]["location"] != "in":
                continue
            for series in panel["series"]:
                u, v = gen.panel_to_page(panel, series["x"], series["y"], series["y_axis"])
                if series["type"] != "measured_marker":
                    u, v = densify(u, v, 0.5)
                inside = (u > box[0]) & (u < box[2]) & (v > box[1]) & (v < box[3])
                assert not inside.any(), f"{case_id}: {series['series_id']}"


def test_tick_marks_are_drawn_at_truth_positions(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    total = 0
    for case_id in ids:
        truth = load_truth(out, case_id)
        if truth["expected_subtype"] == "contour_2d":
            continue
        total += check_ticks_drawn(out, truth)
    assert total > 1000


def test_tick_marks_in_low_resolution_rasters_agree_with_truth(sample_run: tuple[Path, list[str]]) -> None:
    out, _ = sample_run
    checked = sum(check_ticks_drawn(out, load_truth(out, case_id)) for case_id in ("cd_one_label__r600png", "cd_log_plain__r150j75", "chrom_overlap__r150j75"))
    assert checked > 40


def test_tick_check_fails_for_wrong_limits(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    truth = load_truth(out, "cd_one_label__vector")
    assert check_ticks_drawn(out, truth) > 15
    bad = copy.deepcopy(truth)
    lo, hi = bad["panels"][0]["y"]["limits"]
    bad["panels"][0]["y"]["limits"] = [lo, hi * 1.5]
    with pytest.raises(AssertionError):
        check_ticks_drawn(out, bad)


def test_tick_labels_are_printed_at_truth_positions(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    verified = 0
    for case_id in ids:
        truth = load_truth(out, case_id)
        with pymupdf.open(out / "pdfs" / f"{case_id}.pdf") as doc:
            words = doc[truth["page_number"] - 1].get_text("words")
        for panel in truth["panels"]:
            for key, axis_is_x in (("x", True), ("y", False), ("y2", False)):
                axis = panel[key]
                if axis is None:
                    continue
                for tick, label in zip(axis["ticks"], axis["tick_labels"]):
                    if not label:
                        continue
                    if "^" in label:
                        text, tolerance = label.replace("^", ""), 4.0  # the text layer merges base and exponent
                    else:
                        text, tolerance = label, 1.5
                    if axis_is_x:
                        expected, _ = gen.panel_to_page(panel, [tick], [panel["y"]["limits"][0]])
                    else:
                        _, expected = gen.panel_to_page(panel, [panel["x"]["limits"][0]], [tick], "secondary" if key == "y2" else "primary")
                    centres = [((w[0] + w[2]) / 2.0 if axis_is_x else (w[1] + w[3]) / 2.0) for w in words if w[4] == text]
                    assert centres and min(abs(c - float(expected[0])) for c in centres) <= tolerance, f"{case_id} {panel['panel_id']}.{key}: '{label}'"
                    verified += 1
    assert verified > 300


# --- Truth schema and internal consistency ------------------------------------------


def parse_printed_tick(label: str, decimal: str) -> float:
    """Read a tick label as printed, independently of the generator."""
    text = label.replace("−", "-")
    if re.fullmatch(r"10\^-?\d+", text):
        return 10.0 ** int(text.split("^")[1])
    if decimal == ",":
        return float(text.replace(",", "."))
    if re.fullmatch(r"\d{1,3}(,\d{3})+", text):
        return float(text.replace(",", ""))
    return float(text)


REQUIRED_TOP_LEVEL = (
    "case_id", "attributes", "page_number", "figure_label", "caption", "expected_class", "expected_subtype", "panels",
    "figure_bbox_pt", "caption_bbox_pt", "citing_sentences", "n_pages",
)
REQUIRED_AXIS = ("label", "unit", "scale", "ticks", "tick_labels", "limits", "numeric")
REQUIRED_SERIES = ("series_id", "label", "type", "y_axis", "x", "y", "yerr_low", "yerr_high", "color", "line_style", "marker")


def test_truth_schema_and_invariants(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    for case_id in ids:
        truth = load_truth(out, case_id)
        for key in REQUIRED_TOP_LEVEL:
            assert key in truth, key
        assert truth["expected_class"] in ("chromatogram", "critical_diagram", "other")
        for panel in truth["panels"]:
            assert set(panel) >= {"panel_id", "x", "y", "y2", "n_series", "series"}
            assert panel["n_series"] == sum(1 for s in panel["series"] if s["type"] != "connecting_line")
            for key in ("x", "y", "y2"):
                axis = panel[key]
                if axis is None:
                    continue
                for field_name in REQUIRED_AXIS:
                    assert field_name in axis, field_name
                lo, hi = axis["limits"]
                assert lo < hi
                assert len(axis["ticks"]) == len(axis["tick_labels"])
                assert not set(axis["ticks"]) & set(axis["minor_ticks"])
                for tick in [*axis["ticks"], *axis["minor_ticks"]]:
                    assert lo <= tick <= hi
                if axis["scale"] == "log10":
                    assert lo > 0
                if axis["numeric"]:
                    labelled = [(t, l) for t, l in zip(axis["ticks"], axis["tick_labels"]) if l]
                    assert labelled, f"{case_id} {key}"
                    for tick, label in labelled:
                        decimal = truth["attributes"]["style"]["decimal"]
                        assert parse_printed_tick(label, decimal) == pytest.approx(tick), (case_id, label)
                elif key != "x" or axis["shared_from"]:
                    assert not any(axis["tick_labels"]), f"{case_id} {key}"
            for series in panel["series"]:
                for field_name in REQUIRED_SERIES:
                    assert field_name in series, field_name
                assert series["type"] in gen.SERIES_TYPES
                assert len(series["x"]) == len(series["y"]) == series["n_points"]
                y_axis = panel["y2"] if series["y_axis"] == "secondary" else panel["y"]
                assert min(series["x"]) >= panel["x"]["limits"][0] and max(series["x"]) <= panel["x"]["limits"][1]
                assert min(series["y"]) >= y_axis["limits"][0] and max(series["y"]) <= y_axis["limits"][1]
                for low, high in ((series["yerr_low"], series["yerr_high"]), (series["xerr_low"], series["xerr_high"])):
                    if low is not None:
                        assert len(low) == len(high) == series["n_points"]
                        assert min(low) > 0 and min(high) > 0
                if series["type"] == "connecting_line":
                    target = next(s for s in panel["series"] if s["series_id"] == series["connects"])
                    assert target["connected_by"] == series["series_id"] and target["x"] == series["x"]


def test_family_expected_classes(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    for case_id in ids:
        truth = load_truth(out, case_id)
        family = truth["attributes"]["family"]
        if family == "negative_control":
            assert truth["expected_class"] == "other", case_id
        if family == "chromatogram":
            assert truth["expected_class"] == "chromatogram", case_id
        if family == "critical_diagram":
            assert truth["expected_class"] == "critical_diagram", case_id
        if family == "calibration":
            assert truth["expected_subtype"] == "sec_calibration_curve", case_id
            assert truth["expected_class"] == "other" and "uncertain" in truth["acceptable_classes"]
    assert load_truth(out, "neg_scheme__vector")["panels"] == []


def test_stacked_traces_store_true_trace_and_offset(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    panel = load_truth(out, "chrom_stacked_colour__vector")["panels"][0]
    assert not panel["y"]["numeric"]
    assert panel["y"]["ticks"] == []
    offsets = [s["offset"] for s in panel["series"]]
    assert offsets == sorted(offsets) and offsets[0] == 0.0 and len(set(offsets)) == len(offsets)
    for series in panel["series"]:
        drawn = np.asarray(series["y"])
        true_trace = np.asarray(series["y_true_trace"])
        assert drawn == pytest.approx(true_trace + series["offset"], abs=1e-4)


def test_numeric_false_axes_print_no_numbers(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    truth = load_truth(out, "chrom_many_peaks__vector")
    panel = truth["panels"][0]
    assert panel["y"]["numeric"] is False and panel["y"]["ticks"] and not any(panel["y"]["tick_labels"])
    x0, y0, _, y1 = panel["plot_rect_pt"]
    with pymupdf.open(out / "pdfs" / "chrom_many_peaks__vector.pdf") as doc:
        words = doc[truth["page_number"] - 1].get_text("words")
    fig_x0 = truth["figure_bbox_pt"][0]
    numbers_left = [w[4] for w in words if fig_x0 < w[2] < x0 and y0 < w[3] < y1 and re.fullmatch(r"[\d.,]+", w[4])]
    assert not numbers_left


def test_critical_diagram_series_show_the_three_regimes(vector_run: tuple[Path, list[str]]) -> None:
    out, ids = vector_run
    checked = 0
    for case_id in ids:
        truth = load_truth(out, case_id)
        for panel in truth["panels"]:
            if panel["expected_class"] != "critical_diagram":
                continue
            swapped = panel["x"]["unit"] and "g/mol" in str(panel["x"]["unit"])
            spans = {}
            for series in panel["series"]:
                mode = series["elution_mode"]
                if mode is None:
                    continue
                mass = np.asarray(series["x"] if swapped else series["y"])
                volume = np.asarray(series["y"] if swapped else series["x"])
                order = np.argsort(mass)
                trend = np.polyfit(np.log10(mass[order]) if mass.min() > 0 else mass[order], volume[order], 1)[0]
                spans.setdefault(mode, []).append(abs(volume.max() - volume.min()))
                if mode == "SEC":
                    assert trend < 0, case_id
                elif mode == "LAC":
                    assert trend > 0, case_id
                checked += 1
            if "critical" in spans and "SEC" in spans:
                assert max(spans["critical"]) < 0.5 * max(spans["SEC"]), case_id
    assert checked >= 40


def test_calibration_fit_differs_from_a_line_through_the_markers(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    panel = load_truth(out, "cal_log_plain__vector")["panels"][0]
    markers = next(s for s in panel["series"] if s["type"] == "measured_marker")
    fit = next(s for s in panel["series"] if s["type"] == "fitted_line")
    x, y = np.asarray(markers["x"]), np.log10(markers["y"])
    fit_y = np.interp(x, fit["x"], np.log10(fit["y"]))
    assert np.max(np.abs(y - fit_y)) > 1e-3
    assert np.max(np.abs(y - fit_y)) < 0.1
    assert np.all(np.diff(fit["y"]) < 0)


def test_secondary_axis_series_sit_on_the_right_axis(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    for case_id in ("sec_mals_log__vector", "sec_mals_linear__vector", "gradient_profile__vector"):
        truth = load_truth(out, case_id)
        panel = truth["panels"][0]
        assert panel["y2"] is not None and panel["y2"]["side"] == "right"
        secondary = [s for s in panel["series"] if s["y_axis"] == "secondary"]
        assert secondary, case_id
        gray = render_gray(out, truth)
        for series in secondary:
            correct = series_hit_rate(gray, truth, panel, series, RENDER_DPI)
            assert correct > 0.45, case_id
            # the same curve read on the primary axis scale must not coincide with the ink
            wrong = copy.deepcopy(series)
            fraction = gen._axis_fraction(panel["y2"], np.asarray(series["y"], float))
            lo, hi = panel["y"]["limits"]
            wrong["y"] = (lo + (hi - lo) * (1.0 - fraction)).tolist()
            wrong["y_axis"] = "primary"
            assert series_hit_rate(gray, truth, panel, wrong, RENDER_DPI) < correct - 0.2, case_id


def test_multi_panel_ids_labels_and_shared_axis(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    grid = load_truth(out, "mp_grid_stacked__vector")["panels"]
    assert [p["panel_id"] for p in grid] == list("ABCD")
    assert [p["printed_label"] for p in grid] == ["(A)", "(B)", "(C)", "(D)"]
    shared = load_truth(out, "mp_shared_x__vector")["panels"]
    assert [p["panel_id"] for p in shared] == list("abc")
    for panel in shared[:-1]:
        assert panel["x"]["numeric"] is False and panel["x"]["shared_from"] == "c" and not any(panel["x"]["tick_labels"])
    assert shared[-1]["x"]["numeric"] is True
    # the shared axis has the same limits, and the panels touch without a gap
    assert all(p["x"]["limits"] == shared[-1]["x"]["limits"] for p in shared)
    assert shared[0]["plot_rect_pt"][3] == pytest.approx(shared[1]["plot_rect_pt"][1], abs=0.5)


def test_inset_and_broken_axis_structure(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    inset_panels = load_truth(out, "inset_zoom__vector")["panels"]
    inset = next(p for p in inset_panels if p["inset_of"])
    main = next(p for p in inset_panels if p["panel_id"] == inset["inset_of"])
    a0, a1, a2, a3 = main["plot_rect_pt"]
    b0, b1, b2, b3 = inset["plot_rect_pt"]
    assert a0 < b0 < b2 < a2 and a1 < b1 < b3 < a3
    broken = load_truth(out, "broken_repeated__vector")["panels"]
    assert {p["segment_of"] for p in broken} == {"main"}
    labels = [tuple(p["x"]["tick_labels"]) for p in broken]
    assert labels[0] == labels[1] == labels[2]
    assert not broken[1]["y"]["line_drawn"] and broken[1]["y"]["shared_from"] == broken[0]["panel_id"]


def test_curve_arrays_are_dense_enough_for_interpolation(vector_run: tuple[Path, list[str]]) -> None:
    out, _ = vector_run
    truth = load_truth(out, "chrom_many_peaks__vector")
    panel = truth["panels"][0]
    series = panel["series"][0]
    u, _ = gen.panel_to_page(panel, series["x"], series["y"])
    assert np.max(np.diff(u)) < 0.5  # points: much finer than a stroke width
    x = np.asarray(series["x"])
    midpoints = 0.5 * (x[:-1] + x[1:])
    interpolated = np.interp(midpoints, x, series["y"])
    span = panel["y"]["limits"][1] - panel["y"]["limits"][0]
    exact = sum(p["height"] * gen.emg_peak(midpoints, p["mu"], p["sigma"], p["tau"]) for p in series["peaks"])
    drift = interpolated - exact
    detrended = drift - np.polyval(np.polyfit(midpoints, drift, 2), midpoints)
    assert np.max(np.abs(detrended)) < 0.01 * span


def test_marker_centres_match_truth_in_a_clean_render(vector_run: tuple[Path, list[str]]) -> None:
    """Measure marker centres from the pixels and compare them with the truth."""
    out, _ = vector_run
    truth = load_truth(out, "cd_markers_only__vector")
    panel = truth["panels"][0]
    dpi = 300
    gray = render_gray(out, truth, dpi)
    # Triangles are excluded: a mitred stroke shifts their bounding box by about 0.25 pt.
    markers = [s for s in panel["series"] if s["type"] == "measured_marker" and s["marker"] in ("circle", "square")]
    centres = [np.column_stack(to_pixels(truth, panel, s["x"], s["y"], "primary", dpi)) for s in markers]
    every_marker = [s for s in panel["series"] if s["type"] == "measured_marker"]
    everything = np.vstack([np.column_stack(to_pixels(truth, panel, s["x"], s["y"], "primary", dpi)) for s in every_marker])
    checked = 0
    for series, positions in zip(markers, centres):
        red, green, blue = (int(series["color"][i:i + 2], 16) for i in (1, 3, 5))
        dark = gray < 0.299 * red + 0.587 * green + 0.114 * blue + 30.0  # excludes pale grid lines
        half = int(math.ceil(series["marker_size_pt"] * dpi / 72.0 / 2.0)) + 4
        for (u, v) in positions:
            separation = np.hypot(everything[:, 0] - u, everything[:, 1] - v)
            if np.sort(separation)[1] < 3.0 * half:
                continue  # another marker is too close for an isolated measurement
            row0, col0 = int(round(v)) - half, int(round(u)) - half
            rows, cols = np.nonzero(dark[row0:row0 + 2 * half + 1, col0:col0 + 2 * half + 1])
            assert rows.size
            assert (cols.min() + cols.max()) / 2.0 + col0 == pytest.approx(u, abs=1.0)
            assert (rows.min() + rows.max()) / 2.0 + row0 == pytest.approx(v, abs=1.0)
            checked += 1
    assert checked >= 10


# --- Known answers for the numerical building blocks --------------------------------


def test_emg_matches_numerical_convolution() -> None:
    t = np.linspace(0.0, 40.0, 40001)
    mu, sigma, tau = 15.0, 0.4, 0.3
    gaussian = np.exp(-0.5 * ((t - mu) / sigma) ** 2)
    kernel = np.exp(-t / tau)
    convolved = np.convolve(gaussian, kernel)[: t.size]
    convolved /= convolved.max()
    assert np.max(np.abs(gen.emg_peak(t, mu, sigma, tau) - convolved)) < 2e-3


def test_emg_has_a_tail_and_stays_finite_on_long_axes() -> None:
    t = np.linspace(0.0, 60.0, 60001)
    narrow = gen.emg_peak(t, 5.0, 0.02, 0.005)  # sigma/tau is large: rising-side formula dominates
    assert np.all(np.isfinite(narrow)) and narrow.max() == pytest.approx(1.0)
    tailed = gen.emg_peak(t, 5.0, 0.05, 0.1)  # a pronounced exponential tail
    assert np.all(np.isfinite(tailed))
    apex = t[np.argmax(tailed)]
    assert apex > 5.0
    half = tailed >= 0.5
    assert t[half].max() - apex > 1.3 * (apex - t[half].min())
    # the peak ends in a decaying exponential: its log falls at the rate 1/tau
    far = (t > 6.0) & (t < 7.0)
    slope = np.polyfit(t[far], np.log(tailed[far]), 1)[0]
    assert slope == pytest.approx(-1.0 / 0.1, rel=1e-3)
    wide = gen.emg_peak(np.linspace(0.0, 10.0, 2001), 3.0, 0.2, 2.0)
    assert np.all(np.isfinite(wide))


def test_elution_model_limiting_cases() -> None:
    masses = np.array([1000.0, 10000.0, 100000.0])
    v_i, v_p = 2.0, 1.5
    assert gen.elution_volume(masses, 1.0, v_i, v_p) == pytest.approx(v_i + v_p)
    assert np.all(np.diff(gen.elution_volume(masses, 0.0, v_i, v_p)) < 0)
    assert np.all(np.diff(gen.elution_volume(masses, 1.3, v_i, v_p)) > 0)
    assert gen.elution_volume(np.array([1e9]), 0.0, v_i, v_p)[0] == pytest.approx(v_i, abs=1e-3)  # full exclusion


def test_log_axis_known_answer() -> None:
    axis = gen._log_axis(gen.T_M, (4000.0, 110000.0))
    assert axis.ticks == [10000.0, 100000.0]
    assert axis.tick_labels == ["10000", "100000"]
    assert axis.minor_ticks == [4000.0, 5000.0, 6000.0, 7000.0, 8000.0, 9000.0, 20000.0, 30000.0, 40000.0, 50000.0, 60000.0, 70000.0, 80000.0, 90000.0]
    math_axis = gen._log_axis(gen.T_M, (1000.0, 100000.0), "math")
    assert math_axis.tick_labels == ["10^3", "10^4", "10^5"]
    assert math_axis.tex_tick_labels == [r"$10^{3}$", r"$10^{4}$", r"$10^{5}$"]


def test_linear_axis_decimal_comma_and_minor_ticks() -> None:
    style = gen.PlotStyle("t", decimal=",")
    axis = gen._linear_axis(gen.T_RV, (2.8, 3.8), 0.2, style)
    assert axis.ticks == pytest.approx([2.8, 3.0, 3.2, 3.4, 3.6, 3.8])
    assert axis.tick_labels == ["2,8", "3,0", "3,2", "3,4", "3,6", "3,8"]
    assert axis.minor_ticks == pytest.approx([2.9, 3.1, 3.3, 3.5, 3.7])
    negative = gen._linear_axis(gen.T_RV, (-1.0, 1.0), 1.0, gen.PlotStyle("t", minor_ticks=False))
    assert negative.tick_labels == ["−1", "0", "1"]
    assert negative.minor_ticks == []


def test_rounding_to_significant_digits() -> None:
    assert float(gen._rounded(123456.789, 3)) == 123000.0
    assert float(gen._rounded(0.00123456, 2)) == 0.0012
    assert float(gen._rounded(0.0)) == 0.0
    assert gen._rounded(np.array([1.23456789, -987654.321]), 4).tolist() == [1.235, -987700.0]


def test_page_transform_rotates_counter_clockwise() -> None:
    truth = {"page_transform": {"type": "rotation", "angle_ccw_deg": 90.0, "center_pt": [100.0, 100.0]}}
    # A point to the right of the centre moves to above the centre on screen (smaller y).
    x, y = gen.apply_page_transform(truth, np.array([150.0]), np.array([100.0]))
    assert x[0] == pytest.approx(100.0, abs=1e-9) and y[0] == pytest.approx(50.0, abs=1e-9)
    same_x, same_y = gen.apply_page_transform({"page_transform": None}, np.array([1.0]), np.array([2.0]))
    assert same_x[0] == 1.0 and same_y[0] == 2.0


def test_panel_to_page_handles_log_axes() -> None:
    panel = {
        "plot_rect_pt": [100.0, 50.0, 300.0, 250.0],
        "x": {"limits": [0.0, 10.0], "scale": "linear"},
        "y": {"limits": [100.0, 10000.0], "scale": "log10"},
        "y2": None,
    }
    x, y = gen.panel_to_page(panel, [5.0], [1000.0])
    assert x[0] == pytest.approx(200.0)
    assert y[0] == pytest.approx(150.0)


# --- Vector-level exactness and independence of cases -------------------------------


def _stroked_paths(page: pymupdf.Page, color: str, min_segments: int) -> list[dict[str, Any]]:
    target = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return [
        d for d in page.get_drawings()
        if d.get("color") is not None and np.allclose(d["color"], target, atol=0.01) and len(d["items"]) >= min_segments
    ]


def test_vector_paths_carry_exactly_the_truth_vertices(vector_run: tuple[Path, list[str]]) -> None:
    """Read the curve back from the PDF path operators and compare it vertex by vertex."""
    out, _ = vector_run
    truth = load_truth(out, "chrom_many_peaks__vector")
    panel = truth["panels"][0]
    series = panel["series"][0]
    with pymupdf.open(out / "pdfs" / "chrom_many_peaks__vector.pdf") as doc:
        paths = _stroked_paths(doc[truth["page_number"] - 1], series["color"], 50)
    assert len(paths) == series["n_vector_paths"] == 3
    pieces = []
    for path in paths:
        segments = [item for item in path["items"] if item[0] == "l"]
        pieces.append(np.array([[s[1].x, s[1].y] for s in segments] + [[segments[-1][2].x, segments[-1][2].y]]))
    vertices = np.vstack([pieces[0], *[piece[1:] for piece in pieces[1:]]])
    assert vertices.shape[0] == series["n_points"]
    u, v = gen.panel_to_page(panel, series["x"], series["y"])
    assert np.max(np.abs(vertices[:, 0] - u)) < 0.02
    assert np.max(np.abs(vertices[:, 1] - v)) < 0.02


def test_axis_lines_in_the_pdf_coincide_with_the_plot_rectangle(vector_run: tuple[Path, list[str]]) -> None:
    """The spines themselves fix the geometry that all the data mapping relies on."""
    out, _ = vector_run
    for case_id in ("cd_log_plain__vector", "chrom_overlap__vector"):
        truth = load_truth(out, case_id)
        x0, y0, x1, y1 = truth["panels"][0]["plot_rect_pt"]
        with pymupdf.open(out / "pdfs" / f"{case_id}.pdf") as doc:
            drawings = doc[truth["page_number"] - 1].get_drawings()
        horizontal, vertical = [], []
        for drawing in drawings:
            for item in drawing["items"]:
                if item[0] == "l":
                    p, q = item[1], item[2]
                    if abs(p.y - q.y) < 0.01 and abs(p.x - q.x) > 0.9 * (x1 - x0):
                        horizontal.append(p.y)
                    if abs(p.x - q.x) < 0.01 and abs(p.y - q.y) > 0.9 * (y1 - y0):
                        vertical.append(p.x)
        assert min(abs(value - y1) for value in horizontal) < 0.05, case_id
        assert min(abs(value - x0) for value in vertical) < 0.05, case_id


def test_a_case_does_not_depend_on_which_other_cases_were_generated(
    smoke_run: tuple[Path, list[str]], tmp_path: Path
) -> None:
    out, _ = smoke_run
    case = next(c for c in gen.list_cases("smoke") if c.case_id == "cd_log_plain__outlined")
    gen.generate_cases([case], tmp_path, SEED)
    for name in ("pdfs/cd_log_plain__outlined.pdf", "truth/cd_log_plain__outlined.json"):
        assert (tmp_path / name).read_bytes() == (out / name).read_bytes(), name


def test_hidden_ocr_layer_is_placed_on_the_rotated_page(sample_run: tuple[Path, list[str]]) -> None:
    """The invisible text must sit where the rotated caption is in the page image."""
    out, ids = sample_run
    checked = 0
    for case_id in ids:
        truth = load_truth(out, case_id)
        if truth["attributes"]["text_layer"] != "hidden_ocr" or abs(truth["attributes"]["skew_deg"]) < 0.8:
            continue
        with pymupdf.open(out / "pdfs" / f"{case_id}.pdf") as doc:
            words = doc[truth["page_number"] - 1].get_text("words")
        candidates = [w for w in truth["caption"].split() if len(w) >= 8]
        word = next(w for w in candidates if any(item[4] == w for item in words))
        item = next(i for i in words if i[4] == word)
        centre_x, centre_y = (item[0] + item[2]) / 2.0, (item[1] + item[3]) / 2.0
        inverse = copy.deepcopy(truth)
        inverse["page_transform"]["angle_ccw_deg"] = -truth["page_transform"]["angle_ccw_deg"]
        x, y = gen.apply_page_transform(inverse, np.array([centre_x]), np.array([centre_y]))
        x0, y0, x1, y1 = truth["caption_bbox_pt"]
        assert x0 - 3.0 <= x[0] <= x1 + 3.0 and y0 - 3.0 <= y[0] <= y1 + 3.0, case_id
        checked += 1
    assert checked >= 1


def test_missing_fonts_fall_back_to_bundled_dejavu() -> None:
    assert gen._resolve_font("DejaVu Sans") == "DejaVu Sans"
    assert gen._resolve_font("No Such Font Times XYZ") == "DejaVu Serif"
    assert gen._resolve_font("No Such Font Grotesk XYZ") == "DejaVu Sans"
