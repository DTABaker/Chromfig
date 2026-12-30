"""Tests for vector_series: synthetic PDFs built from raw operators, matplotlib, benchmark and real files."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pymupdf
import pytest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.textpath import TextPath

from chromfig.benchmark.generate import generate_cases, list_cases, panel_to_page
from chromfig.figures import FigureConfig, pdf_tokens_for_figure, render_figure
from chromfig.flags import FLAG_DEFINITIONS
from chromfig.models import Axis, FigureCandidate, FigureRaster, Panel, Series, TextToken, Tick
from chromfig.vector_series import (
    VectorPath,
    VectorSeriesConfig,
    assess_vector_route,
    collect_vector_paths,
    extract_vector_series,
)

WIDTH, HEIGHT = 400.0, 300.0
PLOT = (50.0, 30.0, 350.0, 250.0)  # points
SCALE = 2.0  # 144 DPI


def make_doc(stream: str, width: float = WIDTH, height: float = HEIGHT) -> pymupdf.Document:
    """A one-page PDF drawn with raw content operators in a y-down frame."""
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, f"1 0 0 -1 0 {height} cm\n{stream}".encode("latin-1"), new=True)
    doc.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
    return doc


def make_raster(dpi: float = 144.0, width: float = WIDTH, height: float = HEIGHT) -> FigureRaster:
    scale = dpi / 72.0
    return FigureRaster(rgb=np.full((int(height * scale), int(width * scale), 3), 255, dtype=np.uint8), dpi=dpi, origin_pt=(0.0, 0.0))


def make_cand(width: float = WIDTH, height: float = HEIGHT, rotation: int = 0) -> FigureCandidate:
    return FigureCandidate("t", "t.pdf", 1, (width, height), (0.0, 0.0, width, height), storage="vector", rotation=rotation)


def make_panel(plot: tuple[float, float, float, float] = PLOT, scale: float = SCALE, secondary: bool = False) -> Panel:
    x0, y0, x1, y1 = (v * scale for v in plot)
    axes = [
        Axis("x", "bottom", line_pos=y1, line_start=x0, line_end=x1, ticks=[Tick(pos=x0 + i * (x1 - x0) / 6) for i in range(7)]),
        Axis("y", "left", line_pos=x0, line_start=y0, line_end=y1, ticks=[Tick(pos=y0 + i * (y1 - y0) / 5) for i in range(6)]),
    ]
    if secondary:
        axes.append(Axis("y", "right", role="secondary", line_pos=x1, line_start=y0, line_end=y1))
    return Panel("main", plot_rect=(x0, y0, x1, y1), axes=axes)


def axes_ops(color: str = "0 0 0") -> str:
    """Left and bottom axis lines with outward ticks, as separate strokes."""
    lines = [f"{color} RG 1 w", "50 30 m 50 250 l S", "50 250 m 350 250 l S"]
    lines += [f"{x} 250 m {x} 254 l S" for x in range(50, 351, 50)]
    lines += [f"46 {y} m 50 {y} l S" for y in range(30, 251, 44)]
    return "\n".join(lines)


def polyline(points: Sequence[tuple[float, float]], color: str = "1 0 0", width: float = 0.8, extra: str = "") -> str:
    head = " ".join(f"{x:.4f} {y:.4f} {'m' if i == 0 else 'l'}" for i, (x, y) in enumerate(points))
    return f"{color} RG {width} w {extra} {head} S"


def run(stream: str, cfg: VectorSeriesConfig | None = None, panel: Panel | None = None, tokens: Sequence[TextToken] | None = None, width: float = WIDTH, height: float = HEIGHT) -> tuple[list[Series], Panel, list[VectorPath], pymupdf.Document]:
    doc = make_doc(stream, width, height)
    raster = make_raster(width=width, height=height)
    paths = collect_vector_paths(doc[0], make_cand(width, height), raster)
    panel = panel or make_panel()
    series = extract_vector_series(paths, raster, panel, cfg, tokens=tokens)
    return series, panel, paths, doc


def gaussian_curve(n: int = 30, x0: float = 60.0, x1: float = 340.0, height: float = 150.0, base: float = 220.0, centre: float = 200.0) -> list[tuple[float, float]]:
    xs = np.linspace(x0, x1, n)
    return [(float(x), float(base - height * math.exp(-(((x - centre) / 40.0) ** 2)))) for x in xs]


def circle(cx: float, cy: float, r: float, ops: str = "B", stroke: str = "0 0 0", fill: str = "0 0 0") -> str:
    k = 0.5523 * r
    return (
        f"{stroke} RG {fill} rg 0.5 w {cx + r} {cy} m "
        f"{cx + r} {cy + k} {cx + k} {cy + r} {cx} {cy + r} c "
        f"{cx - k} {cy + r} {cx - r} {cy + k} {cx - r} {cy} c "
        f"{cx - r} {cy - k} {cx - k} {cy - r} {cx} {cy - r} c "
        f"{cx + k} {cy - r} {cx + r} {cy - k} {cx + r} {cy} c h {ops}"
    )


def square(cx: float, cy: float, half: float, color: str = "0 0 1") -> str:
    return f"{color} RG {color} rg 0.5 w {cx - half} {cy - half} {2 * half} {2 * half} re B"


def triangle_up(cx: float, cy: float, half: float, color: str = "0 0.6 0") -> str:
    # In a y-down frame the apex has the smaller y; the data point is the bounding-box centre.
    return f"{color} RG {color} rg 0.5 w {cx} {cy - half} m {cx + half} {cy + half} l {cx - half} {cy + half} l h B"


def bars(cx: float, cy: float, half: float, diagonal: bool = False, color: str = "0 0 0") -> str:
    """A plus or an x drawn as two crossing bars in one path."""
    if diagonal:
        return f"{color} RG 0.5 w {cx - half} {cy - half} m {cx + half} {cy + half} l {cx - half} {cy + half} m {cx + half} {cy - half} l S"
    return f"{color} RG 0.5 w {cx - half} {cy} m {cx + half} {cy} l {cx} {cy - half} m {cx} {cy + half} l S"


# --------------------------------------------------------------------------
# Reading drawings
# --------------------------------------------------------------------------


def test_collect_maps_vertices_to_pixels_and_keeps_style() -> None:
    doc = make_doc(polyline([(60.0, 200.0), (100.0, 120.5), (140.0, 150.25)], "1 0 0", 2.0, "[3 2] 0 d"))
    raster = make_raster()
    paths = collect_vector_paths(doc[0], make_cand(), raster)
    assert len(paths) == 1
    path = paths[0]
    assert path.points.tolist() == [[120.0, 400.0], [200.0, 241.0], [280.0, 300.5]]
    assert path.stroke_rgb == (255, 0, 0) and path.fill_rgb is None
    assert path.stroke_width_px == pytest.approx(4.0)
    assert path.dash == (3.0, 2.0)
    assert not path.closed


def test_collect_splits_subpaths_and_records_clip() -> None:
    stream = "q 60 40 100 100 re W n 0 0 0 RG 70 50 m 90 60 l 80 70 m 95 75 l S Q 0 0 1 RG 200 200 m 210 210 l S"
    doc = make_doc(stream)
    raster = make_raster()
    paths = collect_vector_paths(doc[0], make_cand(), raster)
    assert [p.n_points for p in paths] == [2, 2, 2]
    assert paths[0].drawing == paths[1].drawing != paths[2].drawing
    assert paths[0].clip_px == pytest.approx((120.0, 80.0, 320.0, 280.0))
    assert paths[2].clip_px is None


def test_collect_ignores_drawings_outside_candidate() -> None:
    doc = make_doc(polyline([(10.0, 10.0), (40.0, 20.0)]) + "\n" + polyline([(200.0, 100.0), (300.0, 100.0)]))
    raster = make_raster()
    cand = FigureCandidate("t", "t.pdf", 1, (WIDTH, HEIGHT), (100.0, 50.0, 390.0, 290.0), storage="vector")
    paths = collect_vector_paths(doc[0], cand, raster)
    assert len(paths) == 1 and paths[0].bbox[0] == pytest.approx(400.0)


def test_page_rotation_maps_vertices_onto_rendered_ink() -> None:
    """A vertex must land on dark pixels of the rendering, also on a rotated page."""
    stream = polyline([(80.0, 150.0), (200.0, 90.0), (320.0, 210.0)], "0 0 0", 3.0)
    for rotation in (0, 90):
        doc = make_doc(stream)
        doc[0].set_rotation(rotation)
        page = doc[0]
        cand = FigureCandidate("t", "t.pdf", 1, (page.rect.width, page.rect.height), tuple(page.rect), storage="vector")
        raster = render_figure(doc, cand, FigureConfig())
        paths = collect_vector_paths(page, cand, raster)
        assert len(paths) == 1
        points = paths[0].points
        samples = [points[1], 0.5 * (points[0] + points[1]), 0.5 * (points[1] + points[2])]
        for u, v in samples:  # the end points are excluded: a butt cap ends exactly on them
            assert raster.rgb[int(round(v)), int(round(u))].max() < 80


def test_figure_rotation_is_applied_through_raster() -> None:
    """With raster.rotation the pixel frame is turned; vertices must follow pt_to_px exactly."""
    doc = make_doc(polyline([(60.0, 200.0), (100.0, 120.0)]))
    raster = FigureRaster(rgb=np.zeros((10, 10, 3), np.uint8), dpi=144.0, origin_pt=(0.0, 300.0), rotation=90)
    paths = collect_vector_paths(doc[0], make_cand(rotation=90), raster)
    expected = [raster.pt_to_px(60.0, 200.0), raster.pt_to_px(100.0, 120.0)]
    assert paths[0].points == pytest.approx(np.array(expected))


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------


def test_curve_split_across_chunks_is_chained_with_all_vertices_once() -> None:
    points = gaussian_curve(30)
    chunks = [points[:11], points[10:21], points[20:]]
    stream = "\n".join([axes_ops(), *[polyline(c, "1 0 0") for c in chunks]])
    series, panel, _, _ = run(stream)
    assert len(series) == 1
    s = series[0]
    assert s.series_type == "continuous_curve" and s.extraction == "vector"
    assert s.color_rgb == (255, 0, 0) and s.line_style == "solid"
    assert s.sampling["n_path_chunks"] == 3
    assert s.sampling["method"] == "vector_path_vertices"
    expected = np.array(points) * SCALE
    assert s.u.size == len(points)
    assert s.u == pytest.approx(expected[:, 0], abs=1e-3)
    assert s.v == pytest.approx(expected[:, 1], abs=1e-3)
    assert s.stroke_width_px == pytest.approx(0.8 * SCALE)


def test_curves_are_not_chained_across_real_gaps_or_styles() -> None:
    upper = gaussian_curve(40, base=120.0, height=60.0)
    lower = gaussian_curve(40, base=240.0, height=60.0, centre=250.0)
    # Same style, disjoint, stacked traces of one panel stay separate.
    stream = "\n".join([axes_ops(), polyline(upper, "0 0 0"), polyline(lower, "0 0 0")])
    series, panel, _, _ = run(stream)
    assert len(series) == 2 and all(s.series_type == "continuous_curve" for s in series)
    assert sorted(s.u.size for s in series) == [40, 40]
    crossing = "\n".join([axes_ops(), polyline(gaussian_curve(40, height=120.0, centre=150.0), "1 0 0"), polyline(gaussian_curve(40, height=120.0, centre=250.0), "0 0 1")])
    _, panel, _, _ = run(crossing)
    assert "stacked_offset_traces" not in {f.code for f in panel.flags}  # traces overlap in v, so they are not stacked


def test_chunk_end_points_must_meet_to_chain() -> None:
    points = gaussian_curve(40)
    # The second chunk starts 1 pt away from the end of the first: no chaining.
    second = [(x + 1.0, y) for x, y in points[20:]]
    stream = "\n".join([axes_ops(), polyline(points[:21], "1 0 0"), polyline(second, "1 0 0")])
    series, _, _, _ = run(stream)
    assert len(series) == 2


def test_chaining_prefers_nearby_drawing_order() -> None:
    """Two interleaved curves of one style chain only with their own continuation."""
    a = gaussian_curve(30, base=240.0, height=100.0, centre=150.0)
    b = gaussian_curve(30, base=200.0, height=120.0, centre=250.0)
    stream = "\n".join([polyline(a[:16], "0 0 0"), polyline(b[:16], "0 0 0"), polyline(a[15:], "0 0 0"), polyline(b[15:], "0 0 0"), axes_ops()])
    series, _, _, _ = run(stream)
    assert len(series) == 2
    assert all(s.u.size == 30 for s in series)
    assert all(np.all(np.diff(s.u) > 0) for s in series)


def test_stacked_traces_flagged_when_no_numeric_y_axis() -> None:
    upper = gaussian_curve(40, base=100.0, height=50.0)
    lower = gaussian_curve(40, base=230.0, height=50.0)
    panel = make_panel()
    panel.axes[1].calibration = None
    stream = "\n".join([axes_ops(), polyline(upper, "0 0 0"), polyline(lower, "1 0 0")])
    series, panel, _, _ = run(stream, panel=panel)
    assert len(series) == 2
    assert "stacked_offset_traces" in {f.code for f in panel.flags}


def test_bezier_curve_is_flattened_on_the_true_curve() -> None:
    p0, p1, p2, p3 = (60.0, 220.0), (120.0, 40.0), (280.0, 40.0), (340.0, 220.0)
    stream = f"{axes_ops()}\n0 0 1 RG 0.8 w {p0[0]} {p0[1]} m {p1[0]} {p1[1]} {p2[0]} {p2[1]} {p3[0]} {p3[1]} c S"
    series, _, _, _ = run(stream)
    assert len(series) == 1
    s = series[0]
    assert s.sampling["n_bezier_segments"] == 1
    assert (s.u[0], s.v[0]) == pytest.approx((p0[0] * SCALE, p0[1] * SCALE))
    assert (s.u[-1], s.v[-1]) == pytest.approx((p3[0] * SCALE, p3[1] * SCALE))
    t = np.linspace(0.0, 1.0, 4001)
    curve_x = (1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t**2 * p2[0] + t**3 * p3[0]
    curve_y = (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t**2 * p2[1] + t**3 * p3[1]
    distances = np.hypot(s.u[:, None] - curve_x[None, :] * SCALE, s.v[:, None] - curve_y[None, :] * SCALE).min(axis=1)
    assert distances.max() < 0.2


def test_dash_pattern_keeps_vertices_and_reports_style() -> None:
    a = gaussian_curve(30, base=240.0, height=100.0, centre=150.0)
    b = gaussian_curve(30, base=200.0, height=120.0, centre=250.0)
    stream = "\n".join([axes_ops(), polyline(a, "0 0 0", 1.0, "[4 2] 0 d"), polyline(b, "0 0 0", 1.0, "[1 2] 0 d")])
    series, _, _, _ = run(stream)
    assert sorted(s.line_style for s in series) == ["dashed", "dotted"]
    assert all(s.u.size == 30 for s in series)
    assert all(s.sampling["dash_array"] for s in series)


def test_dashes_emitted_as_separate_strokes_form_one_flagged_curve() -> None:
    points = gaussian_curve(61, height=60.0, centre=200.0)
    dashes = [points[i : i + 2] for i in range(0, 60, 3)]  # dash, gap, dash, ...
    stream = "\n".join([axes_ops(), *[polyline(d, "0 0 0") for d in dashes]])
    series, _, _, _ = run(stream)
    assert len(series) == 1
    s = series[0]
    assert s.series_type == "continuous_curve"
    assert "dashed_line_gaps" in {f.code for f in s.flags}
    assert s.u.size == 2 * len(dashes)
    # Vertices stay the dash end points: nothing is interpolated across a gap.
    expected = np.array([p for d in dashes for p in d]) * SCALE
    assert s.u == pytest.approx(expected[:, 0], abs=1e-3)


def test_vertical_sticks_are_not_chained_as_dashes() -> None:
    """Regression: the tips of neighbouring sticks of a spectrum must not become a dashed curve."""
    sticks = [polyline([(60.0 + 6.0 * i, 200.0), (60.0 + 6.0 * i, 200.0 - 4.0 - 0.3 * (i % 7))], "0 0 0", 0.5) for i in range(45)]
    series, _, _, _ = run("\n".join([axes_ops(), *sticks]))
    assert series == []


def test_a_wiggly_near_vertical_polyline_is_a_stick_not_a_curve() -> None:
    """Regression ([201] Fig. 16): sticks drawn as a few nearly collinear vertices must not become curves."""
    sticks = [polyline([(100.0 + 20.0 * i, 240.0), (100.1 + 20.0 * i, 160.0), (99.9 + 20.0 * i, 90.0 + 5.0 * i), (100.0 + 20.0 * i, 40.0)], "0 0 0", 0.5) for i in range(8)]
    series, _, _, _ = run("\n".join([axes_ops(), *sticks]))
    assert series == []


def test_sparse_line_crossing_the_plot_border_is_clipped_not_lost() -> None:
    """Regression: a fit whose end vertex lies outside the plot keeps its visible part, ending on the border."""
    markers = [circle(100.0 + 25.0 * i, 200.0 - 12.0 * i, 2.5, stroke="0 0 1", fill="0 0 1") for i in range(6)]
    line = polyline([(100.0, 200.0), (400.0, 200.0 - 12.0 * 12.0)], "1 0 0", 1.0)
    series, panel, _, _ = run("\n".join([axes_ops(), *markers, line]))
    fits = [s for s in series if s.series_type == "fitted_line"]
    assert len(fits) == 1
    fit = fits[0]
    assert fit.u.size == 2
    assert fit.u.max() == pytest.approx(panel.plot_rect[2], abs=1.5)  # the visible end, cut by the frame
    assert fit.point_flags is not None and fit.point_flags[-1] == "clipped_at_plot_limit" and fit.point_flags[0] == ""
    assert "curve_clipped_at_plot_limit" in {f.code for f in fit.flags}
    # The clipped end lies on the drawn line: the slope of the kept part equals the slope of the original.
    slope = (fit.v[1] - fit.v[0]) / (fit.u[1] - fit.u[0])
    assert slope == pytest.approx(-12.0 / 25.0, abs=1e-6)


def test_marker_error_bars_ignore_stray_fragments_of_dotted_connectors() -> None:
    """Regression: a few slivers near markers of a dense trace are not error bars ([251] Fig. 2)."""
    centres = [(60.0 + 0.8 * i, 150.0 - 60.0 * math.sin(i / 40.0)) for i in range(150)]
    ops = [axes_ops(), *[circle(x, y, 1.5, stroke="0 0 1", fill="0 0 1") for x, y in centres]]
    for index in (10, 80, 140):
        x, y = centres[index]
        ops.append(f"0 0 1 RG 0.3 w {x} {y - 2.5} m {x} {y + 2.5} l S")  # as long as a real bar, but on only 2% of the markers
    series, _, _, _ = run("\n".join(ops))
    markers = [s for s in series if s.series_type == "measured_marker"]
    assert len(markers) == 1
    assert markers[0].err_v_low is None and markers[0].err_v_high is None
    assert "error_bars_unresolved" not in {f.code for f in markers[0].flags}


def test_clip_rectangle_hides_vertices_and_flags_series() -> None:
    points = [(x, 100.0 + 0.5 * x) for x in np.linspace(60.0, 340.0, 15)]
    stream = f"{axes_ops()}\nq 50 30 200 220 re W n {polyline(points, '0 0 1')} Q"
    series, _, _, _ = run(stream)
    assert len(series) == 1
    s = series[0]
    assert s.u.max() <= 250.0 * SCALE + 1e-3  # the clip rectangle, not the plot rectangle, limits the curve
    assert s.u.size == sum(1 for x, _ in points if x <= 250.0)
    assert "curve_clipped_at_plot_limit" in {f.code for f in s.flags}


def test_vertices_outside_plot_are_dropped_without_interpolation() -> None:
    points = [(x, 120.0) for x in np.linspace(60.0, 340.0, 8)] + [(360.0, 120.0), (380.0, 60.0)]
    points = [(x, y + 0.2 * i) for i, (x, y) in enumerate(points)]
    stream = f"{axes_ops()}\n{polyline(points, '0 0 1')}"
    series, _, _, _ = run(stream)
    assert len(series) == 1
    assert series[0].u.size == 8
    assert "curve_clipped_at_plot_limit" in {f.code for f in series[0].flags}


def test_page_rotated_chunks_still_chain() -> None:
    points = gaussian_curve(21)
    stream = "\n".join([axes_ops(), polyline(points[:11], "1 0 0"), polyline(points[10:], "1 0 0")])
    doc = make_doc(stream)
    doc[0].set_rotation(270)
    page = doc[0]
    cand = FigureCandidate("t", "t.pdf", 1, (page.rect.width, page.rect.height), tuple(page.rect), storage="vector")
    raster = render_figure(doc, cand, FigureConfig())
    paths = collect_vector_paths(page, cand, raster)
    # Whatever panel the rotated axes form, the two chunks must join end to end in figure pixels.
    pieces = [p for p in paths if p.n_points > 8]
    assert len(pieces) == 2
    assert np.abs(pieces[0].points[-1] - pieces[1].points[0]).max() < 1e-6


# --------------------------------------------------------------------------
# Axes, frames, clutter, regions
# --------------------------------------------------------------------------


def test_axes_ticks_frame_grid_and_guides_are_not_series() -> None:
    frame = "0 0 0 RG 1 w 50 30 300 220 re S"
    ticks_top = "\n".join(f"{x} 30 m {x} 34 l S" for x in range(50, 351, 50))
    grid = "0.8 0.8 0.8 RG 0.5 w " + " ".join(f"50 {y} m 350 {y} l S" for y in range(74, 250, 44))
    grid += " " + " ".join(f"{x} 30 m {x} 250 l S" for x in range(100, 350, 50))
    guide = "0 0 0 RG 0.5 w [3 2] 0 d 200 30 m 200 250 l S [] 0 d"
    curve = polyline(gaussian_curve(40), "1 0 0")
    series, _, _, _ = run("\n".join([frame, ticks_top, grid, guide, axes_ops(), curve]))
    assert len(series) == 1
    assert series[0].u.size == 40


def test_axes_and_ticks_drawn_as_one_comb_path_are_not_series() -> None:
    comb = "0 0 0 RG 0.7 w 50 30 m 50 250 l 350 250 l " + " ".join(f"{x} 254 m {x} 250 l" for x in range(50, 351, 50)) + " S"
    series, _, _, _ = run("\n".join([comb, polyline(gaussian_curve(30), "0 0 1")]))
    assert len(series) == 1
    assert series[0].color_rgb == (0, 0, 255)


def test_inward_ticks_and_panel_edges_tolerate_small_axis_offsets() -> None:
    panel = make_panel()
    # The detected axis is 3 px off the drawn line, as a raster axis detector may report.
    panel.axes[0].line_pos += 3.0
    panel.axes[1].line_pos -= 3.0
    ticks = "0 0 0 RG 1 w " + " ".join(f"{x} 250 m {x} 246 l S" for x in range(100, 301, 50))
    series, _, _, _ = run("\n".join([axes_ops(), ticks, polyline(gaussian_curve(30), "0 0 1")]), panel=panel)
    assert len(series) == 1


def test_fill_only_regions_and_white_masks_are_not_series() -> None:
    area = "0.7 0.8 1 rg 60 250 m 200 100 l 340 250 l h f"
    white = "1 1 1 rg 100 100 150 50 re f"
    background = "1 1 1 rg 50 30 300 220 re f"
    series, _, _, _ = run("\n".join([background, area, white, axes_ops(), polyline(gaussian_curve(30), "1 0 0")]))
    assert len(series) == 1 and series[0].color_rgb == (255, 0, 0)


def test_fill_only_plot_recovers_nothing() -> None:
    area = "0.2 0.4 0.8 rg 60 250 m 200 100 l 340 250 l h f 1 0 0 rg 120 240 80 10 re f"
    series, _, _, _ = run("\n".join([axes_ops(), area]))
    assert series == []


def test_short_arrows_brackets_and_callouts_are_not_series() -> None:
    arrow = "0 0 0 RG 0.7 w 120 80 m 150 110 l S 0 0 0 rg 150 110 m 145 106 l 147 112 l h f"
    bracket = "0 0 0 RG 0.7 w 200 150 m 200 160 l 260 160 l 260 150 l S"
    box = "0 0 0 RG 0.7 w 250 40 m 330 40 l 330 80 l 250 80 l h S"
    series, _, _, _ = run("\n".join([axes_ops(), polyline(gaussian_curve(30), "1 0 0"), arrow, bracket, box]))
    assert len(series) == 1 and series[0].u.size == 30


def test_white_strokes_are_ignored() -> None:
    halo = polyline(gaussian_curve(40, base=180.0), "1 1 1", 3.0)
    series, _, _, _ = run("\n".join([axes_ops(), halo, polyline(gaussian_curve(30), "1 0 0")]))
    assert len(series) == 1 and series[0].color_rgb == (255, 0, 0)


def test_duplicate_curves_are_reported_once() -> None:
    points = gaussian_curve(30)
    series, _, _, _ = run("\n".join([axes_ops(), polyline(points, "1 0 0"), polyline(points, "1 0 0")]))
    assert len(series) == 1


def text_ops(text: str, x: float, y: float, size: float = 9.0) -> str:
    """Filled glyph outlines of a string, one drawing per glyph group, positioned at (x, y)."""
    path = TextPath((0, 0), text, size=size, prop=None)
    polygons = path.to_polygons(closed_only=True)
    ops = ["0 0 0 rg"]
    for polygon in polygons:
        cmds = " ".join(f"{x + px:.3f} {y - py:.3f} {'m' if i == 0 else 'l'}" for i, (px, py) in enumerate(polygon[:-1]))
        ops.append(cmds + " h")
    ops.append("f")
    return "\n".join(ops)


def glyph_by_glyph(text: str, x: float, y: float, size: float = 9.0) -> str:
    out = []
    advance = 0.0
    for character in text:
        out.append(text_ops(character, x + advance, y, size))
        advance += size * 0.62
    return "\n".join(out)


def test_glyph_outlines_are_not_markers_or_curves() -> None:
    labels = "\n".join([text_ops("(A)", 70.0, 60.0, 11.0), glyph_by_glyph("Mp=19640", 200.0, 200.0, 10.0), glyph_by_glyph("0.5", 300.0, 90.0, 9.0)])
    series, _, _, _ = run("\n".join([axes_ops(), polyline(gaussian_curve(30), "1 0 0"), labels]))
    assert len(series) == 1 and series[0].series_type == "continuous_curve"


def test_only_glyphs_gives_no_series_and_unsuitable_route() -> None:
    stream = "\n".join([axes_ops(), text_ops("Scheme", 80.0, 100.0, 14.0), glyph_by_glyph("ABC", 200.0, 200.0, 12.0)])
    doc = make_doc(stream)
    raster = make_raster()
    paths = collect_vector_paths(doc[0], make_cand(), raster)
    panel = make_panel()
    assert extract_vector_series(paths, raster, panel) == []
    assert not assess_vector_route(paths, raster, panel).suitable


# --------------------------------------------------------------------------
# Markers
# --------------------------------------------------------------------------

CENTRES = [(80.0 + 30.0 * i, 200.0 - 12.0 * i) for i in range(8)]


def centres_px(points: Sequence[tuple[float, float]]) -> np.ndarray:
    return np.array(points) * SCALE


@pytest.mark.parametrize(
    "draw,shape",
    [
        (lambda c: circle(c[0], c[1], 3.0), "circle"),
        (lambda c: square(c[0], c[1], 2.5), "square"),
        (lambda c: triangle_up(c[0], c[1], 3.0), "triangle_up"),
        (lambda c: bars(c[0], c[1], 3.0), "plus"),
        (lambda c: bars(c[0], c[1], 3.0, diagonal=True), "cross"),
    ],
)
def test_marker_series_centres_and_shapes(draw, shape) -> None:
    series, _, _, _ = run("\n".join([axes_ops(), *[draw(c) for c in CENTRES]]))
    assert len(series) == 1
    s = series[0]
    assert s.series_type == "measured_marker" and s.marker_shape == shape
    assert s.u == pytest.approx(centres_px(CENTRES)[:, 0], abs=1e-2)
    assert s.v == pytest.approx(centres_px(CENTRES)[:, 1], abs=1e-2)
    assert s.extraction == "vector" and s.sampling["method"] == "vector_marker_centers"


def test_triangle_down_and_diamond_and_star_shapes() -> None:
    tri = "\n".join(f"0 0 0 rg {x} {y + 3} m {x + 3} {y - 3} l {x - 3} {y - 3} l h f" for x, y in CENTRES)
    dia = "\n".join(f"1 0 0 rg {x} {y - 3} m {x + 3} {y} l {x} {y + 3} l {x - 3} {y} l h f" for x, y in CENTRES)
    star_points = []
    for x, y in CENTRES:
        pts = []
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            r = 3.5 if i % 2 == 0 else 1.4
            pts.append((x + r * math.cos(angle), y + r * math.sin(angle)))
        star_points.append("0 0 1 rg " + " ".join(f"{px:.3f} {py:.3f} {'m' if j == 0 else 'l'}" for j, (px, py) in enumerate(pts)) + " h f")
    series, _, _, _ = run("\n".join([axes_ops(), tri, dia, "\n".join(star_points)]))
    by_shape = {s.marker_shape: s for s in series}
    assert set(by_shape) == {"triangle_down", "diamond", "star"}
    for s in by_shape.values():
        assert s.u.size == len(CENTRES)
    # The star centre is the mean of its vertices, not its bounding-box centre.
    assert by_shape["star"].v == pytest.approx(centres_px(CENTRES)[:, 1], abs=0.02)
    assert by_shape["triangle_down"].v == pytest.approx(centres_px(CENTRES)[:, 1], abs=0.02)


def test_series_differing_only_by_shape_stay_separate() -> None:
    a = [(80.0 + 25.0 * i, 200.0 - 10.0 * i) for i in range(8)]
    b = [(80.0 + 25.0 * i, 220.0 - 10.0 * i) for i in range(8)]
    series, _, _, _ = run("\n".join([axes_ops(), *[bars(x, y, 3.0, color="0 0 0") for x, y in a], *[bars(x, y, 3.0, diagonal=True, color="0 0 0") for x, y in b]]))
    assert sorted(s.marker_shape for s in series) == ["cross", "plus"]
    assert all(s.u.size == 8 for s in series)
    plus = next(s for s in series if s.marker_shape == "plus")
    assert plus.v == pytest.approx(centres_px(a)[:, 1], abs=1e-2)


def test_same_shape_series_separated_by_drawing_order() -> None:
    """Two identical black circle series, drawn apart, are told apart by the restart of their columns."""
    a = [(80.0 + 25.0 * i, 200.0 - 10.0 * i) for i in range(8)]
    b = [(80.0 + 25.0 * i, 240.0 - 10.0 * i) for i in range(8)]
    series, _, _, _ = run("\n".join([axes_ops(), *[circle(x, y, 3.0) for x, y in a], *[circle(x, y, 3.0) for x, y in b]]))
    assert len(series) == 2
    assert all(s.series_type == "measured_marker" and s.u.size == 8 for s in series)


def test_same_shape_series_in_different_colours_do_not_merge() -> None:
    a = [(80.0 + 25.0 * i, 200.0 - 10.0 * i) for i in range(8)]
    b = [(90.0 + 25.0 * i, 220.0 - 10.0 * i) for i in range(8)]
    series, _, _, _ = run("\n".join([axes_ops(), *[circle(x, y, 3.0, stroke="1 0 0", fill="1 0 0") for x, y in a], *[circle(x, y, 3.0, stroke="0 0 1", fill="0 0 1") for x, y in b]]))
    assert sorted(s.color_rgb for s in series) == [(0, 0, 255), (255, 0, 0)]


def test_alternating_drawing_order_stays_one_series_per_style() -> None:
    a = [(80.0 + 25.0 * i, 200.0 - 10.0 * i) for i in range(8)]
    b = [(80.0 + 25.0 * i, 225.0 - 10.0 * i) for i in range(8)]
    ops = []
    for p, q in zip(a, b):
        ops.append(square(p[0], p[1], 2.5, "0 0 0"))
        ops.append(triangle_up(q[0], q[1], 3.0, "0 0 0"))
    series, _, _, _ = run("\n".join([axes_ops(), *ops]))
    assert sorted(s.marker_shape for s in series) == ["square", "triangle_up"]
    assert all(s.u.size == 8 for s in series)


def test_hollow_and_filled_markers_are_distinguished() -> None:
    a = [(80.0 + 25.0 * i, 200.0 - 10.0 * i) for i in range(8)]
    b = [(80.0 + 25.0 * i, 225.0 - 10.0 * i) for i in range(8)]
    series, _, _, _ = run("\n".join([axes_ops(), *[circle(x, y, 3.0, fill="1 1 1") for x, y in a], *[circle(x, y, 3.0, fill="0 0 0") for x, y in b]]))
    assert len(series) == 2
    assert {s.marker_filled for s in series} == {True, False}


def test_excel_style_many_markers_in_one_path_as_spokes() -> None:
    """Pluses and asterisks written as spokes from the centre, all in one stroke path."""
    n = 40
    plus_centres = [(70.0 + 6.0 * i, 200.0 - 100.0 * math.exp(-(((i - 20) / 6.0) ** 2))) for i in range(n)]
    star_centres = [(70.0 + 6.0 * i, 228.0 - 100.0 * math.exp(-(((i - 12) / 6.0) ** 2))) for i in range(n)]
    plus = "0 0 0 RG 0.5 w " + " ".join(
        f"{x} {y} m {x + 3} {y} l {x} {y} m {x - 3} {y} l {x} {y} m {x} {y + 3} l {x} {y} m {x} {y - 3} l" for x, y in plus_centres
    ) + " S"
    star = "0 0 0 RG 0.5 w " + " ".join(
        " ".join(f"{x} {y} m {x + dx:.3f} {y + dy:.3f} l" for dx, dy in ((2.1, 2.1), (-2.1, 2.1), (2.1, -2.1), (-2.1, -2.1), (0, 3), (0, -3)))
        for x, y in star_centres
    ) + " S"
    series, _, _, _ = run("\n".join([axes_ops(), plus, star]))
    assert sorted(s.marker_shape for s in series) == ["plus", "star"]
    plus_series = next(s for s in series if s.marker_shape == "plus")
    assert plus_series.u.size == n
    assert plus_series.u == pytest.approx(centres_px(plus_centres)[:, 0], abs=1e-2)
    assert plus_series.v == pytest.approx(centres_px(plus_centres)[:, 1], abs=1e-2)
    star_series = next(s for s in series if s.marker_shape == "star")
    assert star_series.u.size == n
    assert star_series.v == pytest.approx(centres_px(star_centres)[:, 1], abs=1e-2)


def test_spoke_markers_split_across_separate_drawings_are_grouped() -> None:
    """Each spoke of an x marker is its own stroke (as in the [201] chart)."""
    centres = [(100.0 + 20.0 * i, 180.0 - 8.0 * i) for i in range(10)]
    ops = []
    for x, y in centres:
        for dx, dy in ((2.5, 2.5), (-2.5, 2.5), (2.5, -2.5), (-2.5, -2.5)):
            ops.append(f"0 0 0 RG 0.4 w {x} {y} m {x + dx} {y + dy} l S")
    series, _, _, _ = run("\n".join([axes_ops(), *ops]))
    assert len(series) == 1 and series[0].marker_shape == "cross" and series[0].u.size == 10
    assert series[0].u == pytest.approx(centres_px(centres)[:, 0], abs=1e-2)


def test_markers_at_identical_positions_count_twice() -> None:
    centres = [(100.0 + 20.0 * i, 180.0 - 8.0 * i) for i in range(6)]
    plus = "0 0 0 RG 0.5 w " + " ".join(
        f"{x} {y} m {x + 3} {y} l {x} {y} m {x - 3} {y} l {x} {y} m {x} {y + 3} l {x} {y} m {x} {y - 3} l" for x, y in centres + centres[-1:]
    ) + " S"
    series, _, _, _ = run("\n".join([axes_ops(), plus]))
    assert len(series) == 1
    assert series[0].u.size == len(centres) + 1


def test_closed_markers_chained_in_one_path_are_split() -> None:
    """Closed triangles written in one path where the pen ends where the next begins."""
    centres = [(100.0 + 20.0 * i, 180.0 - 8.0 * i) for i in range(10)]
    ops = "0 0 0 RG 0.5 w "
    for index, (x, y) in enumerate(centres):
        ops += f"{x} {y - 3} {'m' if index == 0 else 'l'} {x + 3} {y + 3} l {x - 3} {y + 3} l {x} {y - 3} l "
        ops += "S " if index < len(centres) - 1 else "S"
        if index < len(centres) - 1:
            ops += f"{centres[index + 1][0]} {centres[index + 1][1] - 3} m "
    # The second triangle shares its first vertex with the end of the first: a 7-point chain.
    series, _, _, _ = run("\n".join([axes_ops(), ops]))
    assert len(series) == 1 and series[0].marker_shape == "triangle_up"
    assert series[0].u.size == len(centres)
    # The data point is the centre of the bounding box of the triangle, as the design requires.
    assert series[0].v == pytest.approx(centres_px(centres)[:, 1], abs=1e-2)


def test_three_point_series_stacked_in_columns_are_data_not_legend_keys() -> None:
    """Small data series whose points happen to form an evenly spaced column must survive."""
    rows = (120.0, 170.0, 220.0)
    columns = (120.0, 200.0, 280.0)
    ops = [axes_ops()]
    for col, x in enumerate(columns):
        marker = {0: circle, 1: lambda a, b, c: square(a, b, 2.5, "0 0 0"), 2: lambda a, b, c: triangle_up(a, b, 3.0, "0 0 0")}[col]
        ops.extend(marker(x + 4.0 * i, y, 2.5) for i, y in enumerate(rows))
    series, panel, _, _ = run("\n".join(ops))
    assert sorted(s.marker_shape for s in series) == ["circle", "square", "triangle_up"]
    assert all(s.u.size == 3 for s in series)
    assert not panel.legend_entries


def test_stars_clipped_at_plot_border_join_their_series() -> None:
    """Asterisks at the bottom edge lost their lower arms to the plot clip; they belong to the asterisk series."""
    centres = [(80.0 + 12.0 * i, 250.0 - 4.0) for i in range(5)] + [(140.0 + 12.0 * i, 200.0 - 8.0 * i) for i in range(10)]
    ops = [axes_ops()]
    for index, (x, y) in enumerate(centres):
        arms = ((2.1, 2.1), (-2.1, 2.1), (2.1, -2.1), (-2.1, -2.1), (0.0, 3.0), (0.0, -3.0))
        if index < 5:  # clipped at the bottom: only the upward arms remain
            arms = ((2.1, -2.1), (-2.1, -2.1), (0.0, -3.0))
        ops.append("0 0 0 RG 0.5 w " + " ".join(f"{x} {y} m {x + dx:.3f} {y + dy:.3f} l" for dx, dy in arms) + " S")
    series, _, _, _ = run("\n".join(ops))
    assert len(series) == 1
    assert series[0].marker_shape == "star" and series[0].u.size == len(centres)


def test_arrowheads_and_tiny_fragments_are_not_marker_series() -> None:
    curve = polyline(gaussian_curve(30), "1 0 0")
    heads = []
    for y in (70.0, 95.0, 120.0):
        heads.append("0 0 0 rg 200 %s m 208 %s l 208 %s l h f" % (y, y - 3, y + 3))  # pointing left
        heads.append("0 0 0 rg 300 %s m 292 %s l 292 %s l h f" % (y, y - 3, y + 3))  # pointing right
    tiny = "\n".join(f"0 0 0 rg {100 + i * 9} 90 0.6 0.6 re f" for i in range(5))
    series, _, _, _ = run("\n".join([axes_ops(), curve, *heads, tiny]))
    assert [s.series_type for s in series] == ["continuous_curve"]


def test_reader_highlight_stroke_is_ignored() -> None:
    highlight = polyline([(100.0 + 2.0 * i, 80.0 + 0.1 * i) for i in range(40)], "0.99 0.88 0.01", 11.25)
    series, _, _, _ = run("\n".join([axes_ops(), polyline(gaussian_curve(30), "1 0 0"), highlight]))
    assert len(series) == 1 and series[0].color_rgb == (255, 0, 0)


def test_fill_and_outline_drawn_separately_are_one_marker() -> None:
    centres = [(100.0 + 20.0 * i, 180.0 - 8.0 * i) for i in range(10)]
    ops = []
    for x, y in centres:
        ops.append(f"0.8 0.8 0.8 rg {x - 3} {y - 3} m {x + 3} {y - 3} l {x + 3} {y + 3} l {x - 3} {y + 3} l h f")
        ops.append(f"0 0 0 RG 0.5 w {x - 3} {y - 3} m {x + 3} {y - 3} l {x + 3} {y + 3} l {x - 3} {y + 3} l h S")
    series, _, _, _ = run("\n".join([axes_ops(), *ops]))
    assert len(series) == 1
    assert series[0].marker_shape == "square" and series[0].marker_filled is True
    assert series[0].color_rgb == (0, 0, 0)
    assert series[0].u.size == 10


def test_dotted_connectors_as_tiny_fills_do_not_become_markers() -> None:
    """Excel-style dash fragments between markers: small, thin, of varying orientation."""
    centres = [(100.0 + 20.0 * i, 200.0 - 12.0 * i) for i in range(10)]
    fragments = []
    for (x0, y0), (x1, y1) in zip(centres[:-1], centres[1:]):
        for t in np.linspace(0.1, 0.9, 7):
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            fragments.append(f"0 0 0 rg {x - 0.5:.3f} {y - 0.25:.3f} m {x + 0.5:.3f} {y - 0.1:.3f} l {x + 0.5:.3f} {y + 0.25:.3f} l {x - 0.5:.3f} {y + 0.1:.3f} l h f")
    series, _, _, _ = run("\n".join([axes_ops(), *fragments, *[square(x, y, 2.5, "0 0 0") for x, y in centres]]))
    assert len(series) == 1 and series[0].marker_shape == "square"
    assert series[0].u.size == 10


# --------------------------------------------------------------------------
# Series types
# --------------------------------------------------------------------------


def test_connecting_line_through_markers_is_not_returned_by_default() -> None:
    centres = [(100.0 + 25.0 * i, 200.0 - 15.0 * i - 3.0 * math.sin(i)) for i in range(8)]
    stream = "\n".join([axes_ops(), polyline(centres, "0 0 0", 0.8), *[circle(x, y, 2.5) for x, y in centres]])
    series, _, _, _ = run(stream)
    assert len(series) == 1 and series[0].series_type == "measured_marker"
    assert series[0].line_style == "solid"
    keep, _, _, _ = run(stream, VectorSeriesConfig(keep_connecting_lines=True))
    assert sorted(s.series_type for s in keep) == ["connecting_line", "measured_marker"]


def test_two_vertex_line_through_scatter_is_fitted_and_flagged() -> None:
    xs = np.linspace(80.0, 320.0, 9)
    ys = 220.0 - 0.5 * (xs - 80.0) + np.array([3, -4, 2, -3, 4, -2, 3, -4, 2], dtype=float)
    stream = "\n".join([axes_ops(), polyline([(70.0, 225.0), (330.0, 95.0)], "0 0 0", 1.0), *[circle(x, y, 2.5) for x, y in zip(xs, ys)]])
    series, _, _, _ = run(stream)
    types = {s.series_type: s for s in series}
    assert set(types) == {"fitted_line", "measured_marker"}
    assert "fit_vs_connect_uncertain" in {f.code for f in types["fitted_line"].flags}
    assert types["fitted_line"].u.size == 2


def test_smooth_dense_line_near_markers_is_fitted() -> None:
    xs = np.linspace(80.0, 320.0, 9)
    ys = 220.0 - 0.0012 * (xs - 60.0) ** 2 + np.array([3, -3, 2, -3, 3, -2, 3, -3, 2], dtype=float)
    line_x = np.linspace(70.0, 330.0, 120)
    line = [(float(x), float(220.0 - 0.0012 * (x - 60.0) ** 2)) for x in line_x]
    series, _, _, _ = run("\n".join([axes_ops(), polyline(line, "1 0 0", 1.0), *[circle(x, y, 2.5) for x, y in zip(xs, ys)]]))
    assert {s.series_type for s in series} == {"fitted_line", "measured_marker"}


def test_dense_trace_elsewhere_stays_a_curve_when_markers_exist() -> None:
    xs = np.linspace(80.0, 320.0, 9)
    markers = [circle(x, 60.0 + 2.0 * i, 2.5) for i, x in enumerate(xs)]
    trace = polyline(gaussian_curve(200, base=230.0, height=120.0), "0 0 0", 1.0)
    series, _, _, _ = run("\n".join([axes_ops(), trace, *markers]))
    assert {s.series_type for s in series} == {"continuous_curve", "measured_marker"}


def test_spline_connector_through_markers_is_connecting() -> None:
    """A dense smooth line that passes exactly through markers joins them; it is no independent curve."""
    xs = np.linspace(100.0, 300.0, 9)
    ys = 150.0 + 60.0 * np.sin((xs - 100.0) / 60.0)
    dense_x = np.linspace(100.0, 300.0, 200)
    dense = [(float(x), float(150.0 + 60.0 * math.sin((x - 100.0) / 60.0))) for x in dense_x]
    stream = "\n".join([axes_ops(), polyline(dense, "0 0 0", 0.7), *[circle(x, y, 2.5, fill="1 1 1") for x, y in zip(xs, ys)]])
    series, _, _, _ = run(stream)
    assert [s.series_type for s in series] == ["measured_marker"]
    assert series[0].line_style == "solid"
    keep, _, _, _ = run(stream, VectorSeriesConfig(keep_connecting_lines=True))
    assert sorted(s.series_type for s in keep) == ["connecting_line", "measured_marker"]


def test_trace_with_its_own_legend_key_stays_a_curve_over_other_markers() -> None:
    """Overlapping traces: the solid trace has a line-only legend row, the markers belong to another series."""
    xs = np.linspace(100.0, 300.0, 9)
    ys = 150.0 + 60.0 * np.sin((xs - 100.0) / 60.0)
    dense_x = np.linspace(100.0, 300.0, 200)
    dense = [(float(x), float(150.0 + 60.0 * math.sin((x - 100.0) / 60.0))) for x in dense_x]
    key_line = polyline([(260.0, 45.0), (285.0, 45.0)], "0 0 0", 0.7)
    token = TextToken("reference", (590.0, 80.0, 680.0, 100.0), 100.0, "pdf_text")
    stream = "\n".join([axes_ops(), polyline(dense, "0 0 0", 0.7), *[circle(x, y, 2.5, fill="1 1 1") for x, y in zip(xs, ys)], key_line])
    series, panel, _, _ = run(stream, tokens=[token])
    assert sorted(s.series_type for s in series) == ["continuous_curve", "measured_marker"]
    assert next(s for s in series if s.series_type == "continuous_curve").label == "reference"
    assert len(panel.legend_entries) == 1


def test_error_bars_are_measured_and_not_series() -> None:
    centres = [(100.0 + 30.0 * i, 180.0 - 10.0 * i) for i in range(6)]
    ops = [axes_ops()]
    for x, y in centres:
        ops.append(f"0 0 1 RG 0.5 w {x} {y - 8} m {x} {y + 5} l S")  # asymmetric vertical bar
        ops.append(f"0 0 1 RG 0.5 w {x - 2} {y - 8} m {x + 2} {y - 8} l S {x - 2} {y + 5} m {x + 2} {y + 5} l S")  # caps
        ops.append(f"0 0 1 RG 0.5 w {x - 6} {y} m {x + 9} {y} l S")  # horizontal bar
        ops.append(f"0 0 1 RG 0.5 w {x - 6} {y - 2} m {x - 6} {y + 2} l S {x + 9} {y - 2} m {x + 9} {y + 2} l S")  # caps
    ops += [circle(x, y, 2.5, stroke="0 0 1", fill="0 0 1") for x, y in centres]
    series, _, _, _ = run("\n".join(ops))
    assert len(series) == 1
    s = series[0]
    assert s.err_v_high == pytest.approx(np.full(6, 8.0 * SCALE), abs=1e-3)
    assert s.err_v_low == pytest.approx(np.full(6, 5.0 * SCALE), abs=1e-3)
    assert s.err_u_low == pytest.approx(np.full(6, 6.0 * SCALE), abs=1e-3)
    assert s.err_u_high == pytest.approx(np.full(6, 9.0 * SCALE), abs=1e-3)
    assert "error_bars_unresolved" not in {f.code for f in s.flags}


def test_error_bars_on_few_markers_are_flagged_unresolved() -> None:
    centres = [(100.0 + 30.0 * i, 180.0 - 10.0 * i) for i in range(6)]
    ops = [axes_ops(), *[circle(x, y, 2.5, stroke="0 0 1", fill="0 0 1") for x, y in centres]]
    x, y = centres[2]
    ops.append(f"0 0 1 RG 0.5 w {x} {y - 8} m {x} {y + 5} l S")
    series, _, _, _ = run("\n".join(ops))
    assert "error_bars_unresolved" in {f.code for f in series[0].flags}


# --------------------------------------------------------------------------
# Legends
# --------------------------------------------------------------------------


def legend_ops() -> str:
    """Line keys and marker keys in the top right corner of the plot."""
    rows = [
        polyline([(260.0, 50.0), (285.0, 50.0)], "1 0 0", 1.0),
        polyline([(260.0, 64.0), (285.0, 64.0)], "0 0 1", 1.0),
        circle(272.5, 78.0, 2.5, stroke="0 0.6 0", fill="0 0.6 0"),
    ]
    return "\n".join(rows)


def legend_tokens() -> list[TextToken]:
    return [
        TextToken("PS", (590.0, 90.0, 616.0, 110.0), 100.0, "pdf_text"),
        TextToken("19640", (624.0, 90.0, 680.0, 110.0), 100.0, "pdf_text"),
        TextToken("PMMA", (590.0, 118.0, 650.0, 138.0), 100.0, "pdf_text"),
        TextToken("sample", (590.0, 146.0, 662.0, 166.0), 100.0, "pdf_text"),
    ]


def legend_chart_stream() -> str:
    red = polyline(gaussian_curve(40, height=120.0, centre=150.0), "1 0 0", 1.0)
    blue = polyline(gaussian_curve(40, height=90.0, centre=250.0), "0 0 1", 1.0)
    markers = "\n".join(circle(90.0 + 25.0 * i, 200.0 - 5.0 * i, 2.5, stroke="0 0.6 0", fill="0 0.6 0") for i in range(9))
    return "\n".join([axes_ops(), red, blue, markers, legend_ops()])


def test_legend_keys_label_series_and_are_not_data() -> None:
    series, panel, _, _ = run(legend_chart_stream(), tokens=legend_tokens())
    assert len(series) == 3
    labels = {s.series_type + ":" + str(s.color_rgb): s.label for s in series}
    assert labels["continuous_curve:(255, 0, 0)"] == "PS 19640"
    assert labels["continuous_curve:(0, 0, 255)"] == "PMMA"
    assert labels["measured_marker:(0, 153, 0)"] == "sample"
    assert all(s.label_source == "legend" for s in series)
    marker = next(s for s in series if s.series_type == "measured_marker")
    assert marker.u.size == 9  # the key is not a data point
    assert len(panel.legend_entries) == 3
    assert {e["series_id"] for e in panel.legend_entries} == {s.series_id for s in series}
    assert panel.legend_bbox is not None
    assert panel.legend_bbox[0] < 260.0 * SCALE + 1 and panel.legend_bbox[2] >= 662.0


def test_legend_keys_without_text_are_still_excluded_when_stacked() -> None:
    """No tokens: three regularly stacked key rows are recognised by geometry alone."""
    series, panel, _, _ = run(legend_chart_stream())
    assert len(series) == 3
    assert next(s for s in series if s.series_type == "measured_marker").u.size == 9
    assert all(s.label is None for s in series)
    assert len(panel.legend_entries) == 3


def test_framed_legend_contents_are_removed() -> None:
    frame = "0 0 0 RG 1 1 1 rg 0.6 w 255 42 95 45 re B"
    line = polyline([(262.0, 52.0), (280.0, 52.0)], "1 0 0", 1.0)
    marker = "0 0 1 RG 0 0 1 rg 0.5 w 268 68 4 4 re B"
    curve = polyline(gaussian_curve(40), "1 0 0", 1.0)
    series, panel, _, _ = run("\n".join([axes_ops(), curve, frame, line, marker]))
    assert len(series) == 1 and series[0].series_type == "continuous_curve"
    assert panel.legend_entries  # both rows recognised


def test_single_key_next_to_text_is_a_legend_entry() -> None:
    key = circle(280.0, 60.0, 2.5, stroke="1 0 0", fill="1 0 0")
    token = TextToken("Sample-1", (580.0, 110.0, 690.0, 130.0), 100.0, "pdf_text")
    data = [circle(90.0 + 20.0 * i, 200.0 - 5.0 * i, 2.5, stroke="1 0 0", fill="1 0 0") for i in range(9)]
    series, panel, _, _ = run("\n".join([axes_ops(), *data, key]), tokens=[token])
    assert len(series) == 1 and series[0].u.size == 9
    assert series[0].label == "Sample-1"
    assert len(panel.legend_entries) == 1


def test_key_marker_without_any_text_stays_with_data_when_uncertain() -> None:
    """Without text or stacking evidence no element is declared a legend key."""
    lone = circle(280.0, 60.0, 2.5, stroke="1 0 0", fill="1 0 0")
    data = [circle(90.0 + 20.0 * i, 200.0 - 5.0 * i, 2.5, stroke="1 0 0", fill="1 0 0") for i in range(9)]
    series, panel, _, _ = run("\n".join([axes_ops(), *data, lone]))
    assert len(series) == 1
    assert series[0].u.size == 10
    assert not panel.legend_entries


def test_outlined_legend_text_is_detected_from_glyphs() -> None:
    labels = "\n".join(text_ops(t, 292.0, y, 8.0) for t, y in (("PS", 53.0), ("PMMA", 67.0), ("sample", 81.0)))
    stream = legend_chart_stream() + "\n" + labels
    series, panel, _, _ = run(stream)
    assert len(series) == 3 and len(panel.legend_entries) == 3
    assert all(e["text_bbox"] is not None for e in panel.legend_entries)


def test_legend_outside_plot_labels_series() -> None:
    red = polyline(gaussian_curve(40, height=120.0, centre=150.0), "1 0 0", 1.0)
    keys = polyline([(354.0, 100.0), (378.0, 100.0)], "1 0 0", 1.0)
    token = TextToken("Trace-A", (760.0, 188.0, 860.0, 212.0), 100.0, "pdf_text")
    # Add some room to the right in a wider page.
    series, panel, _, _ = run("\n".join([axes_ops(), red, keys]), tokens=[token], width=460.0)
    assert len(series) == 1
    assert series[0].label == "Trace-A"
    assert len(panel.legend_entries) == 1


# --------------------------------------------------------------------------
# Secondary axes, route decision, exclusion, determinism
# --------------------------------------------------------------------------


def test_secondary_axis_role_from_colour() -> None:
    right = "0 0 1 RG 1 w 350 30 m 350 250 l S"
    primary = polyline(gaussian_curve(40, height=120.0, centre=150.0), "0 0 0", 1.0)
    secondary = polyline(gaussian_curve(40, height=90.0, centre=250.0), "0 0 1", 1.0)
    series, _, _, _ = run("\n".join([axes_ops(), right, primary, secondary]), panel=make_panel(secondary=True))
    roles = {s.color_rgb: s.y_axis_role for s in series}
    assert roles == {(0, 0, 0): "primary", (0, 0, 255): "secondary"}


def test_secondary_axis_uncertain_when_colours_agree() -> None:
    right = "0 0 0 RG 1 w 350 30 m 350 250 l S"
    primary = polyline(gaussian_curve(40, height=120.0, centre=150.0), "0 0 0", 1.0)
    second = polyline(gaussian_curve(40, height=90.0, centre=250.0), "1 0 0", 1.0)
    series, _, _, _ = run("\n".join([axes_ops(), right, primary, second]), panel=make_panel(secondary=True))
    assert all("secondary_assignment_uncertain" in {f.code for f in s.flags} for s in series)


def test_route_decision_needs_stroke_or_marker_content() -> None:
    raster = make_raster()
    panel = make_panel()
    doc = make_doc("\n".join([axes_ops(), polyline(gaussian_curve(40), "1 0 0")]))
    decision = assess_vector_route(collect_vector_paths(doc[0], make_cand(), raster), raster, panel)
    assert decision.suitable and decision.stroke_length_px > 0.5 * 600.0
    bare = make_doc(axes_ops())
    decision = assess_vector_route(collect_vector_paths(bare[0], make_cand(), raster), raster, panel)
    assert not decision.suitable
    arrow_only = make_doc(axes_ops() + "\n0 0 0 RG 0.7 w 120 80 m 150 110 l S")
    assert not assess_vector_route(collect_vector_paths(arrow_only[0], make_cand(), raster), raster, panel).suitable
    markers = make_doc("\n".join([axes_ops(), *[circle(100.0 + 25.0 * i, 150.0, 2.5) for i in range(8)]]))
    decision = assess_vector_route(collect_vector_paths(markers[0], make_cand(), raster), raster, panel)
    assert decision.suitable and decision.n_markers == 8


def test_exclude_boxes_keep_inset_content_out() -> None:
    inset_frame = "0 0 0 RG 0.7 w 250 40 90 60 re S"
    inset_curve = polyline(gaussian_curve(30, x0=255.0, x1=335.0, base=95.0, height=40.0, centre=295.0), "0 0 0", 1.0)
    main_curve = polyline(gaussian_curve(30), "1 0 0", 1.0)
    panel = make_panel()
    doc = make_doc("\n".join([axes_ops(), main_curve, inset_frame, inset_curve]))
    raster = make_raster()
    paths = collect_vector_paths(doc[0], make_cand(), raster)
    inset_box = (500.0, 80.0, 680.0, 200.0)
    series = extract_vector_series(paths, raster, panel, exclude=[inset_box])
    assert len(series) == 1 and series[0].color_rgb == (255, 0, 0)
    # A box containing the whole panel is ignored: it is this panel's own parent region.
    parent_box = (0.0, 0.0, 800.0, 600.0)
    series = extract_vector_series(paths, raster, make_panel(), exclude=[parent_box, inset_box])
    assert len(series) == 1


def test_extraction_is_deterministic() -> None:
    stream = legend_chart_stream()
    first, panel_a, _, _ = run(stream, tokens=legend_tokens())
    second, panel_b, _, _ = run(stream, tokens=legend_tokens())
    assert [s.series_id for s in first] == [s.series_id for s in second]
    for a, b in zip(first, second):
        assert a.u.tolist() == b.u.tolist() and a.v.tolist() == b.v.tolist() and a.label == b.label
    assert panel_a.legend_entries == panel_b.legend_entries


def test_flags_used_are_declared() -> None:
    for stream, tokens in ((legend_chart_stream(), legend_tokens()), (axes_ops(), None)):
        series, panel, _, _ = run(stream, tokens=tokens)
        for flag in [*panel.flags, *[f for s in series for f in s.flags]]:
            assert flag.code in FLAG_DEFINITIONS


def test_series_ids_are_unique_and_ordered_by_drawing() -> None:
    curves = "\n".join(polyline(gaussian_curve(30, height=60.0 + 20.0 * i), color) for i, color in enumerate(("1 0 0", "0 0 1", "0 0.6 0")))
    series, _, _, _ = run("\n".join([axes_ops(), curves]))
    assert [s.series_id for s in series] == ["s1", "s2", "s3"]
    assert [s.color_rgb for s in series] == [(255, 0, 0), (0, 0, 255), (0, 153, 0)]


# --------------------------------------------------------------------------
# Matplotlib and benchmark figures
# --------------------------------------------------------------------------


def test_matplotlib_figure_end_to_end_is_pixel_exact() -> None:
    """Curves, markers, ticks and legend from matplotlib; compared with the drawn data."""
    with matplotlib.rc_context({"path.simplify": False}):  # matplotlib would otherwise thin the 300 vertices
        fig = Figure(figsize=(5, 4), dpi=72)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0.15, 0.15, 0.8, 0.8))
        x = np.linspace(1.0, 9.0, 300)
        ax.plot(x, np.exp(-((x - 4) ** 2)) + 0.3, color="tab:red", lw=1.2, label="trace")
        mx, my = np.array([2.0, 3.5, 5.0, 6.5, 8.0]), np.array([0.2, 0.9, 0.4, 0.6, 0.1])
        ax.plot(mx, my, "ko-", ms=4, lw=0.8, label="points")
        ax.legend(loc="upper right")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 1.5)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="pdf")
    data = ax.transData
    doc = pymupdf.open("pdf", buffer.getvalue())
    page = doc[0]
    width, height = page.rect.width, page.rect.height
    raster = FigureRaster(rgb=np.zeros((int(height * 4), int(width * 4), 3), np.uint8), dpi=288.0, origin_pt=(0.0, 0.0))
    cand = FigureCandidate("t", "t.pdf", 1, (width, height), (0.0, 0.0, width, height), storage="vector")
    paths = collect_vector_paths(page, cand, raster)

    def to_px(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        points = data.transform(np.column_stack((xs, ys)))
        return np.column_stack((points[:, 0], height - points[:, 1])) * 4.0

    corner = to_px(np.array([0.0, 10.0]), np.array([1.5, 0.0]))
    panel = Panel(
        "main",
        plot_rect=(corner[0, 0], corner[0, 1], corner[1, 0], corner[1, 1]),
        axes=[
            Axis("x", "bottom", line_pos=corner[1, 1], line_start=corner[0, 0], line_end=corner[1, 0]),
            Axis("y", "left", line_pos=corner[0, 0], line_start=corner[0, 1], line_end=corner[1, 1]),
        ],
    )
    tokens = pdf_tokens_for_figure(doc, cand, raster)
    series = extract_vector_series(paths, raster, panel, tokens=tokens)
    types = sorted(s.series_type for s in series)
    assert types == ["continuous_curve", "measured_marker"]
    curve = next(s for s in series if s.series_type == "continuous_curve")
    assert curve.label == "trace" and next(s for s in series if s.series_type == "measured_marker").label == "points"
    truth = to_px(x, np.exp(-((x - 4) ** 2)) + 0.3)
    distance = np.min(np.hypot(curve.u[:, None] - truth[None, :, 0], curve.v[:, None] - truth[None, :, 1]), axis=1)
    assert np.sqrt(np.mean(distance**2)) < 0.02
    assert curve.u.size == x.size
    marker = next(s for s in series if s.series_type == "measured_marker")
    expected = to_px(mx, my)
    assert marker.marker_shape == "circle" and marker.u.size == mx.size
    assert marker.u == pytest.approx(expected[:, 0], abs=0.05)
    assert marker.v == pytest.approx(expected[:, 1], abs=0.05)


def _benchmark_panel(raster: FigureRaster, truth_panel: dict) -> Panel:
    x0, y0, x1, y1 = truth_panel["plot_rect_pt"]
    u0, v0 = raster.pt_to_px(x0, y0)
    u1, v1 = raster.pt_to_px(x1, y1)
    axes = [
        Axis("x", "bottom", line_pos=v1, line_start=u0, line_end=u1),
        Axis("y", "left", line_pos=u0, line_start=v0, line_end=v1),
    ]
    if truth_panel.get("y2"):
        axes.append(Axis("y", "right", role="secondary", line_pos=u1, line_start=v0, line_end=v1))
    return Panel(truth_panel["panel_id"], plot_rect=(u0, v0, u1, v1), axes=axes)


@pytest.mark.parametrize(
    "case_id",
    [
        "chrom_overlap__vector",
        "chrom_many_peaks__vector",
        "chrom_overlay_styles__outlined",
        "cd_log_plain__outlined",
        "err_cd_xerr__vector",
        "fit_lss_lines__vector",
        "sec_mals_linear__vector",
        "inset_zoom__vector",
        "broken_repeated__vector",
        "gradient_profile__outlined",
    ],
)
def test_benchmark_cases_recover_truth(case_id: str, tmp_path: Path) -> None:
    cases = [case for case in list_cases() if case.case_id == case_id]
    assert cases, case_id
    generate_cases(cases, tmp_path)
    truth = json.loads((tmp_path / "truth" / f"{case_id}.json").read_text(encoding="utf-8"))
    doc = pymupdf.open(str(tmp_path / "pdfs" / f"{case_id}.pdf"))
    cand = FigureCandidate("t", case_id, truth["page_number"], tuple(truth["page_size_pt"]), tuple(truth["figure_bbox_pt"]), storage="vector")
    raster = render_figure(doc, cand, FigureConfig())
    page = doc[cand.page_number - 1]
    paths = collect_vector_paths(page, cand, raster)
    tokens = pdf_tokens_for_figure(doc, cand, raster)
    rects = {p["panel_id"]: tuple(_benchmark_panel(raster, p).plot_rect) for p in truth["panels"]}
    for truth_panel in truth["panels"]:
        panel = _benchmark_panel(raster, truth_panel)
        others = [box for key, box in rects.items() if key != truth_panel["panel_id"]]
        decision = assess_vector_route(paths, raster, panel, exclude=others)
        assert decision.suitable, decision
        series = extract_vector_series(paths, raster, panel, tokens=tokens, exclude=others)
        assert len(series) == truth_panel["n_series"]
        wanted = [s for s in truth_panel["series"] if s["type"] != "connecting_line"]
        remaining = list(series)
        for spec in wanted:
            x_pt, y_pt = panel_to_page(truth_panel, spec["x"], spec["y"], spec["y_axis"])
            u, v = raster.pt_to_px(np.asarray(x_pt), np.asarray(y_pt))
            truth_points = np.column_stack((u, v))
            best = min(remaining, key=lambda s: _polyline_rmse(np.column_stack((s.u, s.v)), truth_points))
            remaining.remove(best)
            assert best.series_type == spec["type"]
            points = np.column_stack((best.u, best.v))
            # Markers must match one to one; curves vertex-on-polyline.
            assert _polyline_rmse(points, truth_points) < 0.05
            if spec["type"] == "measured_marker":
                assert best.u.size == truth_points.shape[0]
            if spec["y_axis"] == "secondary":
                assert best.y_axis_role == "secondary"
            if spec.get("xerr_low") is not None:
                order = np.argmin(np.hypot(points[:, None, 0] - u[None, :], points[:, None, 1] - v[None, :]), axis=1)
                x_low_pt, _ = panel_to_page(truth_panel, np.asarray(spec["x"]) - np.asarray(spec["xerr_low"]), spec["y"], spec["y_axis"])
                expected = u - raster.pt_to_px(np.asarray(x_low_pt), np.zeros(len(x_low_pt)))[0]
                assert np.nanmax(np.abs(best.err_u_low - expected[order])) < 0.2
    doc.close()


def _polyline_rmse(points: np.ndarray, polyline_points: np.ndarray) -> float:
    a = polyline_points[:-1][None, :, :]
    b = polyline_points[1:][None, :, :]
    p = points[:, None, :]
    ab = b - a
    denom = np.sum(ab * ab, axis=2)
    denom = np.where(denom > 0, denom, 1.0)
    t = np.clip(np.sum((p - a) * ab, axis=2) / denom, 0.0, 1.0)
    return float(np.sqrt(np.mean(np.linalg.norm(p - (a + t[:, :, None] * ab), axis=2).min(axis=1) ** 2)))


def test_negative_controls_give_no_data_series(tmp_path: Path) -> None:
    for case_id in ("neg_bar__vector", "neg_contour__vector", "neg_ms__vector"):
        cases = [case for case in list_cases() if case.case_id == case_id]
        generate_cases(cases, tmp_path)
        truth = json.loads((tmp_path / "truth" / f"{case_id}.json").read_text(encoding="utf-8"))
        doc = pymupdf.open(str(tmp_path / "pdfs" / f"{case_id}.pdf"))
        cand = FigureCandidate("t", case_id, truth["page_number"], tuple(truth["page_size_pt"]), tuple(truth["figure_bbox_pt"]), storage="vector")
        raster = render_figure(doc, cand, FigureConfig())
        paths = collect_vector_paths(doc[cand.page_number - 1], cand, raster)
        panel = _benchmark_panel(raster, truth["panels"][0])
        assert extract_vector_series(paths, raster, panel) == []
        doc.close()


# --------------------------------------------------------------------------
# Real PDFs (read-only; skipped when the files are not present)
# --------------------------------------------------------------------------

_REPO = Path(__file__).resolve().parents[2]
_REAL_306 = _REPO / "data" / "[306] 10.1021acs.macromol.2c01087.pdf"
_REAL_251 = _REPO.parent.parent.parent / "Dataset Papers" / "Full-Set" / "[251] Trathnigg2005.pdf"


@pytest.mark.skipif(not _REAL_306.exists(), reason="real PDF not available")
def test_real_306_curves_are_chained_per_colour() -> None:
    doc = pymupdf.open(str(_REAL_306))
    page = doc[4]
    cand = FigureCandidate("f", str(_REAL_306), 5, (page.rect.width, page.rect.height), (79.36, 58.48, 263.36, 464.96), storage="vector")
    raster = render_figure(doc, cand, FigureConfig())
    paths = collect_vector_paths(page, cand, raster)
    # Plot areas read from the drawings of the three stacked panels.
    panels = []
    for rect in ((100.0, 61.5, 258.5, 173.0), (100.0, 199.0, 258.5, 310.5), (100.0, 340.0, 258.5, 451.5)):
        u0, v0 = raster.pt_to_px(rect[0], rect[1])
        u1, v1 = raster.pt_to_px(rect[2], rect[3])
        panels.append(Panel("p", plot_rect=(u0, v0, u1, v1)))
    for panel in panels:
        series = extract_vector_series(paths, raster, panel)
        curves = [s for s in series if s.series_type == "continuous_curve"]
        # Six concentration traces plus the dotted precursor peak (census: 7 per panel).
        assert len(curves) == 7, [s.color_rgb for s in curves]
        colours = {s.color_rgb for s in curves}
        assert (255, 0, 0) in colours and (0, 0, 255) in colours
        assert sum(s.sampling["n_path_chunks"] >= 3 for s in curves) >= 5
        assert max(s.u.size for s in curves) > 2500
        assert len(panel.legend_entries) >= 6
    doc.close()


@pytest.mark.skipif(not _REAL_251.exists(), reason="real PDF not available")
def test_real_251_excel_chart_separates_marker_series() -> None:
    doc = pymupdf.open(str(_REAL_251))
    page = doc[4]
    cand = FigureCandidate("f", str(_REAL_251), 5, (page.rect.width, page.rect.height), (105.28, 69.28, 482.24, 306.56), storage="vector")
    raster = render_figure(doc, cand, FigureConfig())
    paths = collect_vector_paths(page, cand, raster)
    u0, v0 = raster.pt_to_px(122.68, 71.59)
    u1, v1 = raster.pt_to_px(475.43, 274.13)
    panel = Panel("main", plot_rect=(u0, v0, u1, v1), axes=[
        Axis("x", "bottom", line_pos=v1, line_start=u0, line_end=u1),
        Axis("y", "left", line_pos=u0, line_start=v0, line_end=v1),
    ])
    series = extract_vector_series(paths, raster, panel)
    markers = [s for s in series if s.series_type == "measured_marker"]
    curves = [s for s in series if s.series_type == "continuous_curve"]
    assert len(curves) == 1  # the water trace
    assert len(markers) == 8, [(s.marker_shape, s.marker_filled, s.u.size) for s in markers]
    assert sorted(s.marker_shape for s in markers) == ["circle", "cross", "diamond", "plus", "square", "star", "triangle_up", "triangle_up"]
    assert min(s.u.size for s in markers) >= 250
    assert len(panel.legend_entries) == 9
    doc.close()


# --------------------------------------------------------------------------
# Second repair round: overprints, small keys, two-line labels, one-point series
# --------------------------------------------------------------------------


def test_markers_drawn_twice_at_the_same_place_are_one_series() -> None:
    """Some PDFs draw a plot twice; the copy must not become a second, identical series."""
    data = [circle(90.0 + 25.0 * i, 200.0 - 5.0 * i, 2.5, stroke="1 0 0", fill="1 0 0") for i in range(9)]
    series, _, _, _ = run("\n".join([axes_ops(), *data, *data]))
    assert len(series) == 1 and series[0].u.size == 9


def test_small_legend_key_drawn_apart_from_its_data_is_still_a_key() -> None:
    """A key smaller than the tiny-marker size is believed because its style repeats in the data."""
    data = [square(90.0 + 25.0 * i, 200.0 - 5.0 * i, 0.6, color="1 0 0") for i in range(9)]
    key = square(280.0, 60.0, 0.6, color="1 0 0")
    token = TextToken("Sample-1", (580.0, 110.0, 690.0, 130.0), 100.0, "pdf_text")
    series, panel, _, _ = run("\n".join([axes_ops(), *data, key]), tokens=[token])
    assert len(series) == 1 and series[0].u.size == 9, "the key is not a data point"
    assert series[0].label == "Sample-1"


def test_legend_label_printed_on_two_lines_keeps_its_second_line() -> None:
    keys = [circle(280.0, 60.0 + 25.0 * r, 2.5, stroke=c, fill=c) for r, c in enumerate(("1 0 0", "0 0 1"))]
    data = [circle(90.0 + 25.0 * i, 200.0 - 5.0 * i - 40.0 * r, 2.5, stroke=c, fill=c) for r, c in enumerate(("1 0 0", "0 0 1")) for i in range(9)]
    tokens = [
        TextToken("PCL-PEG", (580.0, 110.0, 680.0, 130.0), 100.0, "pdf_text"),
        TextToken("2:1", (580.0, 132.0, 610.0, 152.0), 100.0, "pdf_text"),
        TextToken("PCL-PEG", (580.0, 160.0, 680.0, 180.0), 100.0, "pdf_text"),
        TextToken("1:1", (580.0, 182.0, 610.0, 202.0), 100.0, "pdf_text"),
    ]
    series, panel, _, _ = run("\n".join([axes_ops(), *data, *keys]), tokens=tokens)
    assert sorted(s.label for s in series) == ["PCL-PEG 1:1", "PCL-PEG 2:1"]


def test_series_of_one_point_each_with_a_stacked_legend() -> None:
    """Three series of a single point; the triangle key is drawn in one run with its data point."""
    data = [square(100.0, 200.0, 2.0, color="0 0 0"), circle(150.0, 200.0, 2.2, stroke="0 0 0", fill="1 1 1"), triangle_up(300.0, 205.0, 2.4, color="0 0 0")]
    keys = [square(280.0, 50.0, 2.4, color="0 0 0"), circle(280.0, 70.0, 2.6, stroke="0 0 0", fill="1 1 1"), triangle_up(280.0, 90.0, 2.6, color="0 0 0")]
    tokens = [TextToken(t, (580.0, 90.0 + 40.0 * i, 620.0, 110.0 + 40.0 * i), 100.0, "pdf_text") for i, t in enumerate(("48", "77", "193"))]
    series, panel, _, _ = run("\n".join([axes_ops(), *data, *keys]), tokens=tokens)
    found = sorted((s.label, s.u.size) for s in series)
    assert found == [("193", 1), ("48", 1), ("77", 1)]
    assert all(abs(float(s.v[0]) - 2 * (205.0 if s.label == "193" else 200.0)) < 3 for s in series), "no key is exported as a point"


def test_a_lone_mark_drawn_twice_is_not_a_series_of_two_points() -> None:
    data = [circle(90.0 + 25.0 * i, 200.0 - 5.0 * i, 2.5, stroke="1 0 0", fill="1 0 0") for i in range(9)]
    lone = bars(250.0, 120.0, 1.5)
    series, _, _, _ = run("\n".join([axes_ops(), *data, lone, lone]))
    assert len(series) == 1 and series[0].u.size == 9


# --------------------------------------------------------------------------
# Repair round 5: provenance of points, hidden stretches, gaps, legend rows
# --------------------------------------------------------------------------


def run_doc(doc: pymupdf.Document, tokens: Sequence[TextToken] | None = None) -> tuple[list[Series], Panel]:
    raster = make_raster()
    paths = collect_vector_paths(doc[0], make_cand(), raster)
    panel = make_panel()
    return extract_vector_series(paths, raster, panel, tokens=tokens), panel


def _codes(item: Series) -> list[list[str]]:
    return [codes.split(";") if codes else [] for codes in (item.point_flags or [""] * item.u.size)]


def test_bezier_points_are_marked_as_computed_and_the_sampling_says_so() -> None:
    """values-1: flattened Bezier points must not be described as PDF path vertices."""
    stream = "\n".join([axes_ops(), "0 0 1 RG 1 w 60 220 m 100 220 140 60 200 60 c 260 60 300 220 340 220 c S"])
    series, _, _, _ = run(stream)
    assert len(series) == 1
    s = series[0]
    assert s.sampling["method"] == "vector_path_flattened"
    assert s.sampling["n_written_vertices"] == 3
    assert s.sampling["n_bezier_samples"] == s.u.size - 3
    assert s.sampling["bezier_flattening"]["step_pt"] == VectorSeriesConfig().bezier_step_pt
    assert s.sampling["bezier_flattening"]["max_points"] == VectorSeriesConfig().bezier_max_points
    assert "bezier_sample" in s.sampling["point_flag_meanings"]
    codes = _codes(s)
    written = [i for i, c in enumerate(codes) if "bezier_sample" not in c]
    # exactly the three points written in the PDF carry no bezier_sample code
    assert np.column_stack((s.u, s.v))[written] == pytest.approx(np.array([[60, 220], [200, 60], [340, 220]]) * SCALE)


def test_polyline_points_keep_the_vertex_method_and_no_point_codes() -> None:
    series, _, _, _ = run("\n".join([axes_ops(), polyline(gaussian_curve(40))]))
    assert series[0].sampling["method"] == "vector_path_vertices"
    assert series[0].sampling["n_written_vertices"] == 40 and series[0].sampling["n_bezier_samples"] == 0
    assert series[0].point_flags is None


def _box_over_peak(before: bool, opacity: float | None = None) -> tuple[list[Series], Panel]:
    """A red peak with a white box (legend-like, no edge) over its apex, drawn after or before it."""
    curve = polyline(gaussian_curve(60), "1 0 0", 1.0)
    box = "1 1 1 rg 170 50 60 60 re f"
    if opacity is not None:
        doc = make_doc("\n".join([axes_ops(), curve]))
        shape = doc[0].new_shape()
        shape.draw_rect(pymupdf.Rect(170, 50, 230, 110))
        shape.finish(color=None, fill=(1, 1, 1), fill_opacity=opacity)
        shape.commit()
        return run_doc(doc)
    parts = [axes_ops(), box, curve] if before else [axes_ops(), curve, box]
    series, panel, _, _ = run("\n".join(parts))
    return series, panel


def _inside_box(s: Series, box=(170.0, 50.0, 230.0, 110.0)) -> np.ndarray:
    x0, y0, x1, y1 = (v * SCALE for v in box)
    return (s.u > x0 + 1) & (s.u < x1 - 1) & (s.v > y0 + 1) & (s.v < y1 - 1)


def test_curve_points_under_an_opaque_box_drawn_later_are_left_out_and_flagged() -> None:
    """values-2: no value is exported where the figure shows no ink, and the gap is flagged."""
    series, _ = _box_over_peak(before=False)
    assert len(series) == 1
    s = series[0]
    assert not _inside_box(s).any()
    assert "occlusion_gap" in {f.code for f in s.flags}
    hidden = s.sampling["n_points_hidden"]
    assert hidden > 0 and s.u.size + hidden == 60
    codes = _codes(s)
    gaps = [i for i, c in enumerate(codes) if "gap_before_hidden" in c]
    assert len(gaps) == 1
    i = gaps[0]
    assert s.u[i] - s.u[i - 1] > 50 * SCALE * 0.9  # the two points on either side of the box are not neighbours on the path


def test_box_drawn_before_the_curve_hides_nothing() -> None:
    series, _ = _box_over_peak(before=True)
    assert series[0].u.size == 60
    assert "occlusion_gap" not in {f.code for f in series[0].flags}


@pytest.mark.parametrize("opacity, hidden", [(0.5, False), (0.85, False), (0.95, True), (1.0, True)])
def test_only_a_nearly_opaque_box_hides_the_curve(opacity: float, hidden: bool) -> None:
    """Under a fill of opacity a the line keeps 1 - a of its contrast; at a >= 0.9 it is taken as hidden."""
    series, _ = _box_over_peak(before=False, opacity=opacity)
    s = series[0]
    assert ("occlusion_gap" in {f.code for f in s.flags}) is hidden
    assert bool(_inside_box(s).any()) is not hidden


def test_markers_drawn_on_a_curve_do_not_cut_it() -> None:
    curve = polyline(gaussian_curve(60), "1 0 0", 1.0)
    marks = [square(x, y, 2.0, color="0 0 1") for x, y in gaussian_curve(60)[::6]]
    series, _, _, _ = run("\n".join([axes_ops(), curve, *marks]), cfg=VectorSeriesConfig(keep_connecting_lines=True))
    curve_series = [s for s in series if s.series_type != "measured_marker"]
    assert curve_series and curve_series[0].u.size == 60
    assert "occlusion_gap" not in {f.code for f in curve_series[0].flags}


def test_markers_under_an_opaque_box_drawn_later_are_left_out_and_flagged() -> None:
    marks = [square(80.0 + 30.0 * i, 200.0 - 10.0 * i, 2.5, color="0 0 1") for i in range(8)]
    box = "1 1 1 rg 160 155 25 30 re f"  # covers the whole marker at (170, 170) and no other
    series, _, _, _ = run("\n".join([axes_ops(), *marks, box]))
    assert len(series) == 1
    s = series[0]
    assert s.u.size == 7
    assert not np.any(np.hypot(s.u - 170 * SCALE, s.v - 170 * SCALE) < 2)
    flag = next(f for f in s.flags if f.code == "occlusion_gap")
    assert flag.details["n_points_left_out"] == 1


def test_points_after_a_clip_out_are_marked_so_no_chord_is_drawn_across() -> None:
    """Suspicion from the review: a peak leaving the frame top must not be joined across the gap."""
    peak = polyline(gaussian_curve(60, height=230.0), "1 0 0", 1.0)
    stream = "\n".join([axes_ops(), f"q 50 30 300 220 re W n {peak} Q"])
    series, _, _, _ = run(stream)
    assert len(series) == 1
    s = series[0]
    assert float(s.v.min()) >= 30 * SCALE - 1.0  # nothing above the frame
    codes = _codes(s)
    gaps = [i for i, c in enumerate(codes) if "gap_before_clipped" in c]
    assert len(gaps) == 1
    assert "curve_clipped_at_plot_limit" in {f.code for f in s.flags}
    assert next(f for f in s.flags if f.code == "curve_clipped_at_plot_limit").details["n_gaps"] == 1


def test_overlapping_markers_are_point_flagged() -> None:
    """values-12: markers that overlap another series' marker carry a per-point code."""
    a = [square(80.0 + 30.0 * i, 200.0, 3.0, color="0 0 1") for i in range(8)]
    b_places = [(80.0 + 30.0 * i, 100.0) for i in range(8)]
    b_places[2] = (141.0, 201.0)  # on top of the third blue square
    b = [triangle_up(x, y, 3.0) for x, y in b_places]
    series, _, _, _ = run("\n".join([axes_ops(), *a, *b]))
    assert len(series) == 2
    for s in series:
        codes = _codes(s)
        hit = [i for i, c in enumerate(codes) if "marker_overlap" in c]
        assert hit == [2]
        assert "vector_markers_overlap" in {f.code for f in s.flags}
        assert FLAG_DEFINITIONS["vector_markers_overlap"][0] == "info"


def test_separate_markers_get_no_overlap_codes() -> None:
    a = [square(80.0 + 30.0 * i, 200.0, 3.0, color="0 0 1") for i in range(8)]
    series, _, _, _ = run("\n".join([axes_ops(), *a]))
    assert series[0].point_flags is None


def _dotted_key(x: float, y: float, color: str, n: int = 5, dash: float = 1.0, gap: float = 2.3) -> list[str]:
    """A dotted legend key written as separate short strokes, as some producers do."""
    return [polyline([(x + k * (dash + gap), y), (x + k * (dash + gap) + dash, y)], color, 0.8) for k in range(n)]


def _dash_curve(color: str, centre: float, height: float) -> list[str]:
    points = gaussian_curve(61, height=height, centre=centre)
    return [polyline(points[i : i + 2], color, 0.8) for i in range(0, 60, 3)]


def test_dotted_legend_key_of_separate_strokes_labels_its_curve() -> None:
    """values-6: a dotted key drawn as separate dashes is a legend key and labels the dotted curve."""
    solid = polyline(gaussian_curve(40, height=120.0, centre=150.0), "1 0 0", 0.8)
    keys = [polyline([(262.0, 52.0), (280.0, 52.0)], "1 0 0", 0.8), *_dotted_key(262.0, 64.0, "1 0 0")]
    tokens = [
        TextToken("linear", (570.0, 96.0, 630.0, 112.0), 100.0, "pdf_text"),
        TextToken("cyclic", (570.0, 120.0, 630.0, 136.0), 100.0, "pdf_text"),
    ]
    series, panel, _, _ = run("\n".join([axes_ops(), solid, *_dash_curve("1 0 0", 250.0, 100.0), *keys]), tokens=tokens)
    assert len(series) == 2
    by_gaps = {("dashed_line_gaps" in {f.code for f in s.flags}): s for s in series}
    assert by_gaps[False].label == "linear"
    assert by_gaps[True].label == "cyclic"
    assert by_gaps[True].line_style == "dotted"
    record = next(e for e in panel.legend_entries if e["label"] == "cyclic")
    assert record["line_style"] == "dotted" and record["series_id"] == by_gaps[True].series_id
    assert not any(f.code == "legend_label_unmatched" for f in panel.flags)
    # the key dashes are not data: the dotted curve holds only its own 20 dashes
    assert by_gaps[True].u.size == 40


def test_flat_stretch_of_a_dotted_curve_is_not_a_legend_key() -> None:
    """A level run of dashes that a further dash continues is part of a curve, even with text beside it."""
    flat = [(60.0 + 4.0 * k, 220.0) for k in range(10)]
    rise = [(100.0 + 2.83 * k, 220.0 - 2.83 * k) for k in range(40)]  # the same dash rhythm along a 45 degree rise
    dashes = [polyline([p, (p[0] + 1.5, p[1])], "0 0 0", 0.8) for p in flat]
    dashes += [polyline([p, (p[0] + 1.06, p[1] - 1.06)], "0 0 0", 0.8) for p in rise]
    token = TextToken("note", (250.0, 432.0, 300.0, 448.0), 100.0, "pdf_text")
    series, panel, _, _ = run("\n".join([axes_ops(), *dashes]), tokens=[token])
    assert not panel.legend_entries


def _grouped_legend(header_x0: float = 500.0) -> tuple[list[Series], Panel]:
    colours = ("1 0 0", "0 0 1", "0 0.6 0")
    # the dash state of a content stream persists, so the solid strokes reset it
    curves = [polyline(gaussian_curve(40, height=60.0 + 20.0 * i, centre=100.0 + 30.0 * i), c, 0.8, "[] 0 d") for i, c in enumerate(colours)]
    curves += [polyline(gaussian_curve(40, height=50.0 + 20.0 * i, centre=110.0 + 30.0 * i, base=230.0), c, 0.8, "[3 2] 0 d") for i, c in enumerate(colours)]
    keys = [polyline([(262.0, 52.0 + 12.0 * r), (280.0, 52.0 + 12.0 * r)], c, 0.8, "[] 0 d") for r, c in enumerate(colours)]
    keys += [polyline([(262.0, 100.0 + 12.0 * r), (280.0, 100.0 + 12.0 * r)], c, 0.8, "[3 2] 0 d") for r, c in enumerate(colours)]
    tokens = [TextToken("l-PS, n =", (header_x0, 66.0, header_x0 + 100.0, 82.0), 100.0, "pdf_text")]
    tokens += [TextToken("c-PS, n =", (header_x0, 162.0, header_x0 + 100.0, 178.0), 100.0, "pdf_text")]
    for top in (104.0, 200.0):
        tokens += [TextToken(t, (570.0, top - 8.0 + 24.0 * r, 600.0, top + 8.0 + 24.0 * r), 100.0, "pdf_text") for r, t in enumerate(("48", "77", "193"))]
    series, panel, _, _ = run("\n".join([axes_ops(), *curves, *keys]), tokens=tokens)
    return series, panel


def test_group_header_above_legend_rows_prefixes_their_labels() -> None:
    """values-6: 'c-PS, n =' over rows 48, 77, 193 must not be lost, or c-PS48 reads like l-PS48."""
    series, panel = _grouped_legend()
    labels = sorted(s.label for s in series)
    assert labels == sorted(f"{h} {n}" for h in ("l-PS, n =", "c-PS, n =") for n in ("48", "77", "193"))
    solid = {s.label for s in series if s.line_style == "solid"}
    assert solid == {"l-PS, n = 48", "l-PS, n = 77", "l-PS, n = 193"}
    assert {e["group_header"] for e in panel.legend_entries} == {"l-PS, n =", "c-PS, n ="}


def test_text_starting_in_the_label_column_is_not_a_group_header() -> None:
    series, panel = _grouped_legend(header_x0=570.0)
    assert all(e["group_header"] is None for e in panel.legend_entries)
    # (the line directly under '193' is read as the second line of that label, as before this repair)
    assert sorted(str(s.label) for s in series if s.line_style == "dashed") == ["193", "48", "77"]
    assert not any(str(s.label).startswith(("l-PS", "c-PS")) for s in series)


def test_legend_row_with_an_unrecognised_key_is_flagged_not_ignored() -> None:
    """values-6: a label row beside key-like ink that no key reading took raises legend_label_unmatched."""
    curves = [polyline(gaussian_curve(40, height=60.0 + 30.0 * i, centre=110.0 + 40.0 * i), c, 0.8) for i, c in enumerate(("1 0 0", "0 0 1", "0 0.6 0"))]
    keys = [polyline([(262.0, 52.0 + 12.0 * r), (280.0, 52.0 + 12.0 * r)], c, 0.8) for r, c in enumerate(("1 0 0", "0 0 1"))]
    wavy = polyline([(262.0, 76.0), (266.0, 74.0), (270.0, 78.0), (274.0, 74.0), (278.0, 78.0), (280.0, 76.0)], "0 0.6 0", 0.8)
    tokens = [
        TextToken("first", (570.0, 96.0, 620.0, 112.0), 100.0, "pdf_text"),
        TextToken("second", (570.0, 120.0, 630.0, 136.0), 100.0, "pdf_text"),
        TextToken("third", (570.0, 144.0, 620.0, 160.0), 100.0, "pdf_text"),
        TextToken("note", (570.0, 168.0, 620.0, 184.0), 100.0, "pdf_text"),  # no ink beside it: not a legend row
    ]
    series, panel, _, _ = run("\n".join([axes_ops(), *curves, *keys, wavy]), tokens=tokens)
    unmatched = [f for f in panel.flags if f.code == "legend_label_unmatched"]
    assert [f.details["label"] for f in unmatched] == ["third"]
    assert sorted(str(s.label) for s in series) == ["None", "first", "second"]


@pytest.mark.parametrize(
    "frame_ops",
    [
        "0 0 0 rg 49 29 302 222 re 50 30 300 220 re f*",  # even-odd ring
        "0 0 0 rg 49 29 m 351 29 l 351 251 l 49 251 l h 50 30 m 50 250 l 350 250 l 350 30 l h f",  # nonzero, inner wound the other way
    ],
)
def test_a_frame_drawn_later_as_a_filled_ring_hides_nothing(frame_ops: str) -> None:
    """Verifier's case: the hole of a filled ring is not covered; the curve inside must survive whole."""
    series, _, _, _ = run("\n".join([axes_ops(), polyline(gaussian_curve(50), "1 0 0", 0.8), frame_ops]))
    assert len(series) == 1 and series[0].u.size == 50
    assert "occlusion_gap" not in {f.code for f in series[0].flags}
