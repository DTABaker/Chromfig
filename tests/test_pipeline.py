"""Integration tests: configuration, conversion, status rules, outputs, overlays, CLI, end to end."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import shutil
import sys
import types
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pymupdf
import pytest
from PIL import Image

from chromfig import pipeline
from chromfig.axes import deskew
from chromfig.benchmark.generate import generate_cases, list_cases
from chromfig.cli import main, parse_pages
from chromfig.config import ConfigError, PipelineConfig, load_config
from chromfig.export import (
    CSV_COLUMNS,
    DATA_STATUS_STATEMENT,
    FAILURE_COLUMNS,
    RELATIVE_Y_UNIT,
    SUMMARY_COLUMNS,
    write_figure_outputs,
    write_run_outputs,
)
from chromfig.figures import FigureConfig, StageConfig, _is_number_row, _parse_label
from chromfig.flags import make_flag
from chromfig.models import (
    DATA_STATUS,
    Axis,
    AxisCalibration,
    Classification,
    FigureCandidate,
    FigureRaster,
    FigureResult,
    Panel,
    Series,
    TextLine,
    TextToken,
    Tick,
)
from chromfig.ocr import OcrEngine
from chromfig.overlay import write_overlay
from chromfig.pdfio import PdfIoConfig, _cluster_rows, _Piece
from chromfig.pipeline import _output_dirs, _rotated_tokens, _set_status, apply_calibration, collect_pdfs, figure_matches, panel_outcome, process_figure, process_paths, process_pdf
from chromfig.raster_series import RasterSeriesConfig, _is_key_glyph, _skips_whole_rows, _text_lines

CASES = ("chrom_overlap__vector", "err_cd_xerr__vector", "neg_scheme__outlined", "cal_log_plain__r300png")
NO_OCR = {"use_ocr": False}


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Reference PDFs with known plotted data, generated once for this module."""
    out = tmp_path_factory.mktemp("bench")
    cases = [case for case in list_cases("smoke") if case.case_id in CASES]
    generate_cases(cases, out, seed=20261108)
    return {
        case_id: (out / "pdfs" / f"{case_id}.pdf", json.loads((out / "truth" / f"{case_id}.json").read_text(encoding="utf-8")))
        for case_id in CASES
    }


# ---------------------------------------------------------------------------
# Helpers that build figures with known geometry
# ---------------------------------------------------------------------------


def calibration(slope: float, intercept: float, scale: str = "linear") -> AxisCalibration:
    return AxisCalibration(scale=scale, slope=slope, intercept=intercept, method="tick_labels", n_ticks_used=3, rms_px=0.1, max_abs_px=0.2)


def axis(orientation: str, cal: Optional[AxisCalibration] = None, role: str = "primary", **kwargs: Any) -> Axis:
    side = kwargs.pop("side", "bottom" if orientation == "x" else ("left" if role == "primary" else "right"))
    return Axis(orientation=orientation, side=side, role=role, calibration=cal, line_pos=kwargs.pop("line_pos", 300.0), line_start=50.0, line_end=450.0, **kwargs)


def series(u: Any, v: Any, **kwargs: Any) -> Series:
    return Series(kwargs.pop("series_id", "s1"), kwargs.pop("series_type", "continuous_curve"), np.asarray(u, float), np.asarray(v, float), **kwargs)


def panel(x_cal: Optional[AxisCalibration], y_cal: Optional[AxisCalibration], items: Any = (), panel_id: str = "main", **kwargs: Any) -> Panel:
    made = Panel(panel_id=panel_id, bbox=(20.0, 10.0, 480.0, 340.0), plot_rect=(50.0, 100.0, 450.0, 300.0), axes=[axis("x", x_cal), axis("y", y_cal, line_pos=50.0)], **kwargs)
    made.series = list(items)
    apply_calibration(made.series, made)
    return made


def candidate(pdf_path: str = "paper.pdf", key: str = "p001_fig01", number: Optional[str] = "1", **kwargs: Any) -> FigureCandidate:
    return FigureCandidate(figure_key=key, pdf_path=pdf_path, page_number=1, page_size_pt=(600.0, 800.0), bbox_pt=(50.0, 50.0, 550.0, 400.0), figure_number=number, figure_label=f"Fig. {number}", **kwargs)


def raster_image(width: int = 500, height: int = 400) -> FigureRaster:
    return FigureRaster(rgb=np.full((height, width, 3), 255, dtype=np.uint8), dpi=300.0, origin_pt=(0.0, 0.0))


def result_with(*panels: Panel, status: str = "digitized", reason: str = "", cand: Optional[FigureCandidate] = None) -> FigureResult:
    return FigureResult(candidate=cand or candidate(), status=status, status_reason=reason, panels=list(panels), render_dpi=300.0)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def blank_pdf(path: Path) -> None:
    doc = pymupdf.open()
    doc.new_page(width=600, height=800)
    doc.save(path)
    doc.close()


def assert_same_tree(first: Path, second: Path, names: Any) -> None:
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


# ---------------------------------------------------------------------------
# Pixel to data conversion: known answers
# ---------------------------------------------------------------------------


def test_linear_conversion_known_values() -> None:
    item = series([100.0, 200.0], [150.0, 250.0])
    apply_calibration([item], panel(calibration(0.05, 1.0), calibration(-0.01, 3.5)))
    assert item.x == pytest.approx([6.0, 11.0])
    assert item.y == pytest.approx([2.0, 1.0])
    assert item.flags == []


def test_log_y_conversion_and_asymmetric_error_bars() -> None:
    item = series([100.0], [400.0], err_v_high=np.array([100.0]), err_v_low=np.array([100.0]), series_type="measured_marker")
    apply_calibration(item, panel(calibration(1.0, 0.0), calibration(-0.01, 7.0, "log10")))
    assert item.y == pytest.approx([1000.0])
    assert item.y_err_high == pytest.approx([9000.0])  # up one decade
    assert item.y_err_low == pytest.approx([900.0])  # down one decade


def test_error_bars_follow_axis_direction() -> None:
    """On a reversed x axis, the extent toward smaller columns reaches higher values."""
    item = series([100.0], [200.0], err_u_low=np.array([2.0]), err_u_high=np.array([4.0]), err_v_high=np.array([3.0]), err_v_low=np.array([5.0]))
    apply_calibration(item, panel(calibration(-0.5, 100.0), calibration(0.5, 0.0)))
    assert item.x_err_high == pytest.approx([1.0])
    assert item.x_err_low == pytest.approx([2.0])
    # a y axis increasing downward: the extent toward larger rows reaches higher values
    assert item.y_err_high == pytest.approx([2.5])
    assert item.y_err_low == pytest.approx([1.5])


def test_missing_one_sided_error_bar_stays_nan() -> None:
    item = series([100.0], [200.0], err_u_low=np.array([np.nan]), err_u_high=np.array([4.0]))
    apply_calibration(item, panel(calibration(0.5, 0.0), calibration(-1.0, 0.0)))
    assert math.isnan(item.x_err_low[0])
    assert item.x_err_high == pytest.approx([2.0])
    assert item.y_err_low is None


def test_relative_y_is_fraction_of_plot_height() -> None:
    item = series([100.0, 100.0, 100.0], [300.0, 200.0, 100.0], err_v_low=np.array([20.0, np.nan, np.nan]))
    target = panel(calibration(1.0, 0.0), None)
    apply_calibration(item, target)
    apply_calibration(item, target)  # flags must not pile up
    assert item.y == pytest.approx([0.0, 0.5, 1.0])
    assert item.y_err_low[0] == pytest.approx(0.1)
    assert [flag.code for flag in item.flags] == ["y_relative_only"]


def test_uncalibrated_x_leaves_x_empty() -> None:
    item = series([100.0], [200.0])
    apply_calibration(item, panel(None, calibration(-1.0, 300.0)))
    assert item.x is None
    assert item.y == pytest.approx([100.0])


def test_secondary_series_use_their_own_axis() -> None:
    target = panel(calibration(1.0, 0.0), calibration(-1.0, 300.0))
    target.axes.append(axis("y", calibration(-2.0, 1000.0), role="secondary", line_pos=450.0))
    primary = series([100.0], [200.0])
    secondary = series([100.0], [200.0], series_id="s2", y_axis_role="secondary")
    apply_calibration([primary, secondary], target)
    assert primary.y == pytest.approx([100.0])
    assert secondary.y == pytest.approx([600.0])


def test_uncalibrated_secondary_axis_is_relative_for_that_series_only() -> None:
    target = panel(calibration(1.0, 0.0), calibration(-1.0, 300.0))
    target.axes.append(axis("y", None, role="secondary", line_pos=450.0))
    secondary = series([100.0], [200.0], series_id="s2", y_axis_role="secondary")
    primary = series([100.0], [200.0])
    apply_calibration([primary, secondary], target)
    assert primary.y == pytest.approx([100.0]) and primary.flags == []
    assert secondary.y == pytest.approx([0.5]) and [f.code for f in secondary.flags] == ["y_relative_only"]


# ---------------------------------------------------------------------------
# Status rules
# ---------------------------------------------------------------------------


def data() -> list[Series]:
    return [series([100.0, 200.0], [120.0, 180.0])]


def good(panel_id: str = "main") -> Panel:
    return panel(calibration(0.1, 0.0), calibration(-1.0, 300.0), data(), panel_id=panel_id)


def decide(*panels: Panel, text_available: bool = True) -> FigureResult:
    result = result_with(*panels, status="failed")
    _set_status(result, text_available)
    return result


def out_of_scope(subtype: str, panel_id: str = "a") -> Panel:
    made = panel(calibration(0.1, 0.0), calibration(-1.0, 300.0), panel_id=panel_id)
    made.classification = Classification("other", subtype)
    made.flags.append(make_flag("unsupported_plot_type", scope="panel", subtype=subtype))
    return made


def test_status_digitized_needs_calibrated_x_and_series_everywhere() -> None:
    result = decide(good("a"), good("b"))
    assert (result.status, result.status_reason) == ("digitized", "")


def test_status_partial_when_y_is_relative_only() -> None:
    result = decide(panel(calibration(0.1, 0.0), None, data()))
    assert result.status == "partial"
    assert "fraction of the plot height" in result.status_reason


def test_status_partial_when_some_panel_fails() -> None:
    bad = panel(None, calibration(-1.0, 300.0), data(), panel_id="b")
    bad.axis("x").flags.append(make_flag("calibration_failed", "the labels were nonsense", scope="axis"))
    result = decide(good("a"), bad)
    assert result.status == "partial"
    assert "panel b" in result.status_reason and "the labels were nonsense" in result.status_reason


def test_status_failed_when_x_calibration_fails_everywhere() -> None:
    result = decide(panel(None, calibration(-1.0, 300.0), data()))
    assert result.status == "failed"
    assert "x axis calibration failed" in result.status_reason


def test_status_failed_when_no_series_anywhere() -> None:
    result = decide(panel(calibration(0.1, 0.0), calibration(-1.0, 300.0)))
    assert result.status == "failed"
    assert "no data series" in result.status_reason


def test_status_unsupported_names_the_plot_type() -> None:
    result = decide(out_of_scope("contour_2d"), out_of_scope("bar_chart", "b"))
    assert result.status == "unsupported"
    assert "contour_2d" in result.status_reason and "bar_chart" in result.status_reason


def test_status_partial_with_one_panel_out_of_scope() -> None:
    result = decide(good("a"), out_of_scope("contour_2d", "b"))
    assert result.status == "partial"
    assert "contour_2d" in result.status_reason


def test_status_schematic_without_text_is_a_failure_not_a_plot_type() -> None:
    assert decide(out_of_scope("schematic"), text_available=True).status == "unsupported"
    assert decide(out_of_scope("schematic"), text_available=False).status == "failed"


def test_panels_not_digitized_are_flagged_with_their_state() -> None:
    result = decide(good("a"), out_of_scope("contour_2d", "b"), panel(calibration(0.1, 0.0), calibration(-1.0, 300.0), panel_id="c"))
    flagged = {p.panel_id: [f for f in p.flags if f.code == "panel_not_digitized"] for p in result.panels}
    assert flagged["a"] == []
    assert flagged["b"][0].details["state"] == "unsupported" and "contour_2d" in flagged["b"][0].message
    assert flagged["c"][0].details["state"] == "failed" and "no data series" in flagged["c"][0].message


def stick_panel_raster(width: int = 500, height: int = 400) -> tuple[FigureRaster, Panel]:
    """A panel holding only black vertical sticks of varying height rising from the x axis."""
    raster = raster_image(width, height)
    made = panel(calibration(0.1, 0.0), calibration(-1.0, 300.0))
    x0, y0, x1, y1 = (int(v) for v in made.plot_rect)
    raster.rgb[y1 - 1 : y1 + 2, x0 : x1] = 0  # the x axis
    raster.rgb[y0:y1, x0 - 1 : x0 + 2] = 0  # the y axis
    for index, column in enumerate(range(x0 + 20, x1 - 15, 12)):
        top = y0 + 5 + (index * 37) % 170
        raster.rgb[top:y1 - 1, column : column + 2] = 0
    return raster, made


def test_stick_spectrum_without_series_is_unsupported_not_failed() -> None:
    """Regression (neg_ms): a stick spectrum is out of scope; 'no series' must not become a failure."""
    raster, made = stick_panel_raster()
    pipeline._note_stick_plots([made], raster, StageConfig())
    result = decide(made)
    assert result.status == "unsupported"
    assert "stick_spectrum" in result.status_reason
    flag = next(f for f in made.flags if f.code == "unsupported_plot_type")
    assert flag.details["subtype"] == "stick_spectrum" and flag.details["n_sticks"] >= 8


def test_panel_with_a_real_curve_is_not_called_a_stick_plot() -> None:
    raster, made = stick_panel_raster()
    raster.rgb[:] = 255
    x0, y0, x1, y1 = (int(v) for v in made.plot_rect)
    columns = np.arange(x0 + 3, x1 - 3)
    rows = (y1 - 10 - 150 * np.exp(-(((columns - 250.0) / 60.0) ** 2))).astype(int)
    for column, row in zip(columns, rows):
        raster.rgb[row - 1 : row + 2, column] = 0
    pipeline._note_stick_plots([made], raster, StageConfig())
    assert not any(f.code == "unsupported_plot_type" for f in made.flags)
    assert decide(made).status == "failed", "a real curve that was not traced stays a failure"


def test_panel_with_vector_series_is_never_rejected_as_stick_plot() -> None:
    """Vector strokes are judged one by one (sticks are left out there); only raster traces are withdrawn."""
    raster, _ = stick_panel_raster()
    made = good("a")
    for item in made.series:
        item.extraction = "vector"
    pipeline._note_stick_plots([made], raster, StageConfig())
    assert not any(f.code == "unsupported_plot_type" for f in made.flags)
    traced = good("b")
    pipeline._note_stick_plots([traced], raster, StageConfig())
    assert any(f.code == "unsupported_plot_type" for f in traced.flags) and not traced.series


def test_no_series_reason_names_the_vector_route_verdict() -> None:
    made = panel(calibration(0.1, 0.0), calibration(-1.0, 300.0))
    made.flags.append(make_flag("no_series_found", "Masked everything.", scope="panel", vector_route="too little stroke content"))
    result = decide(made)
    assert "Masked everything." in result.status_reason and "vector route" in result.status_reason and "too little stroke content" in result.status_reason


# --- status follows the flags (blind review: 'digitized' with empty reason on doubtful axes or series) ---


def test_calibration_doubt_on_an_axis_makes_the_panel_doubtful_and_names_the_flag() -> None:
    """Regression: a y axis calibrated from label centres or two labels was reported as 'digitized' with no reason."""
    made = good("a")
    made.axis("y").flags.append(make_flag("label_center_calibration", scope="axis"))
    made.axis("x").flags.append(make_flag("calibration_few_ticks", scope="axis"))
    result = decide(made, good("b"))
    assert result.status == "partial"
    assert "panel a" in result.status_reason and "label_center_calibration" in result.status_reason and "calibration_few_ticks" in result.status_reason
    assert "panel b" not in result.status_reason
    assert made.outcome.state == "doubtful" and made.outcome.exported
    assert result.review_recommended
    assert result.review_reasons == ["panel a, x axis: calibration_few_ticks", "panel a, y axis: label_center_calibration"]
    assert result.panels[1].outcome.state == "digitized"


def test_series_warnings_make_the_panel_doubtful() -> None:
    """Regression: figures with merged markers, overlaps or unmatched legend entries were 'digitized' with empty reason."""
    made = good()
    made.series[0].flags.append(make_flag("overlapping_curves", scope="series"))
    made.flags.append(make_flag("legend_label_unmatched", scope="panel", label="B"))
    result = decide(made)
    assert result.status == "partial" and made.outcome.state == "doubtful"
    assert result.review_reasons == ["panel main: legend_label_unmatched", "panel main, series s1: overlapping_curves"]


@pytest.mark.parametrize("code", ["curve_clipped_at_plot_limit", "stacked_offset_traces", "classification_low_evidence", "axis_title_unreadable"])
def test_caveats_and_info_flags_do_not_count_against_a_panel(code: str) -> None:
    """A flag that says how to read the values, or concerns a title or the class, leaves the panel digitized."""
    made = good()
    made.flags.append(make_flag(code, scope="panel"))
    made.series[0].flags.append(make_flag("dashed_line_gaps", scope="series"))  # info
    made.series[0].flags.append(make_flag("series_label_missing", scope="series"))  # info
    result = decide(made)
    assert (result.status, result.status_reason) == ("digitized", "")
    assert not result.review_recommended and result.review_reasons == []


def test_single_tick_label_notes_count_only_when_the_fit_cannot_expose_them() -> None:
    """A misread label shows as an outlier among four or more fitted ticks; with fewer the fit proves nothing."""
    supported = good("a")
    supported.axis("x").calibration.n_ticks_used = 5
    supported.axis("x").flags.append(make_flag("tick_label_decimal_inferred", scope="axis"))
    thin = good("b")
    thin.axis("x").calibration.n_ticks_used = 3
    thin.axis("x").flags.append(make_flag("tick_label_decimal_inferred", scope="axis"))
    suspect = good("c")
    suspect.axis("x").calibration.n_ticks_used = 9
    suspect.axis("x").flags.append(make_flag("tick_label_power_of_ten_suspected", scope="axis"))
    result = decide(supported, thin, suspect)
    assert [p.outcome.state for p in result.panels] == ["digitized", "doubtful", "doubtful"]
    assert result.review_reasons == ["panel b, x axis: tick_label_decimal_inferred", "panel c, x axis: tick_label_power_of_ten_suspected"]


def test_flags_of_an_axis_no_exported_series_uses_do_not_count() -> None:
    made = good()
    made.axes.append(axis("y", calibration(-2.0, 1000.0), role="secondary", line_pos=450.0))
    made.axis("y", "secondary").flags.append(make_flag("calibration_few_ticks", scope="axis"))
    assert decide(made).status == "digitized"
    on_secondary = good()
    on_secondary.axes.append(axis("y", calibration(-2.0, 1000.0), role="secondary", line_pos=450.0))
    on_secondary.axis("y", "secondary").flags.append(make_flag("calibration_few_ticks", scope="axis"))
    on_secondary.series[0].y_axis_role = "secondary"
    result = decide(on_secondary)
    assert result.status == "partial" and result.review_reasons == ["panel main, secondary y axis: calibration_few_ticks"]


def test_relative_y_reason_tells_no_scale_from_failed_calibration_and_missing_axis() -> None:
    """Regression: 'y axis has no numeric scale' was given when 0 and 100 were printed but the fit had failed."""
    no_numbers = panel(calibration(0.1, 0.0), None, data(), panel_id="a")
    failed_fit = Panel(panel_id="b", bbox=(20.0, 10.0, 480.0, 340.0), plot_rect=(50.0, 100.0, 450.0, 300.0), axes=[axis("x", calibration(0.1, 0.0)), axis("y", None, line_pos=50.0)])
    failed_fit.axis("y").ticks = [Tick(pos=100.0, label="100", value=100.0), Tick(pos=200.0, label="38", value=38.0), Tick(pos=300.0, label="0", value=0.0)]
    failed_fit.axis("y").flags.append(make_flag("calibration_failed", "The labels do not fit a monotonic linear or log10 scale with enough support.", scope="axis"))
    failed_fit.series = data()
    apply_calibration(failed_fit.series, failed_fit)
    no_axis = Panel(panel_id="c", bbox=(20.0, 10.0, 480.0, 340.0), plot_rect=(50.0, 100.0, 450.0, 300.0), axes=[axis("x", calibration(0.1, 0.0))], flags=[make_flag("axis_y_missing", scope="panel")])
    no_axis.series = data()
    apply_calibration(no_axis.series, no_axis)
    result = decide(no_numbers, failed_fit, no_axis)
    assert result.status == "partial"
    by_id = {p.panel_id: p.outcome for p in result.panels}
    assert all(outcome.state == "relative" for outcome in by_id.values())
    assert by_id["a"].reason == "the y axis has no numeric scale, so y is a fraction of the plot height" and by_id["a"].review_reasons == []
    assert "printed labels that could not be calibrated" in by_id["b"].reason and "do not fit a monotonic" in by_id["b"].reason
    assert "no numeric scale" not in by_id["b"].reason
    assert "no y axis line was found" in by_id["c"].reason and "no numeric scale" not in by_id["c"].reason
    assert result.review_reasons == ["panel b, y axis: calibration_failed", "panel c: axis_y_missing"]
    unflagged = Panel(panel_id="d", bbox=(20.0, 10.0, 480.0, 340.0), plot_rect=(50.0, 100.0, 450.0, 300.0), axes=[axis("x", calibration(0.1, 0.0)), axis("y", None, line_pos=50.0)])
    unflagged.axis("y").ticks = [Tick(pos=100.0, label="100", value=100.0)]
    unflagged.series = data()
    apply_calibration(unflagged.series, unflagged)
    assert decide(unflagged).review_reasons == ["panel d, y axis: printed labels not calibrated"]
    assert "printed labels" in failed_fit.series[0].flags[0].message, "the series flag must state the same cause"


def test_a_series_of_mostly_low_confidence_points_asks_for_review() -> None:
    made = good()
    made.series[0].point_flags = ["low_confidence", "occluded;low_confidence"]
    result = decide(made)
    assert result.status == "partial" and result.review_reasons == ["panel main, series s1: low_confidence points (2 of 2)"]
    few = good()
    few.series[0].point_flags = ["", "apex_corrected"]
    assert decide(few).status == "digitized"


def test_review_is_not_recommended_for_failed_or_out_of_scope_figures_but_is_for_unresolved_axes() -> None:
    failed = decide(panel(None, calibration(-1.0, 300.0), data()))
    assert failed.status == "failed" and not failed.review_recommended
    out = decide(out_of_scope("contour_2d"))
    assert out.status == "unsupported" and not out.review_recommended
    unresolved = result_with(status="failed")
    pipeline._no_axes(unresolved, unresolved.candidate, PipelineConfig(), "no panel", unresolved=True)
    assert unresolved.status == "unsupported" and unresolved.review_recommended
    assert unresolved.review_reasons == ["figure: plot_axes_unresolved"]
    drawing = result_with(status="failed")
    pipeline._no_axes(drawing, drawing.candidate, PipelineConfig(), "no lines")
    assert drawing.status == "unsupported" and not drawing.review_recommended


def test_figure_level_warnings_ask_for_review_of_exported_data() -> None:
    result = result_with(good(), status="failed")
    result.flags.append(make_flag("ocr_reads_failed"))
    _set_status(result, True)
    assert result.status == "digitized" and result.review_recommended and result.review_reasons == ["figure: ocr_reads_failed"]


def test_tesseract_failures_during_a_figure_are_recorded(page_doc: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a Tesseract timeout must leave a mark on the figure it affected."""
    ocr = types.SimpleNamespace(available=True, version="test", failures=4)

    def stages(doc: Any, work: Any, cfg: Any, engine: Any) -> None:
        engine.failures += 2
        work.result.status, work.result.status_reason = "unsupported", "stub"

    monkeypatch.setattr(pipeline, "_run_stages", stages)
    result = process_figure(page_doc, candidate(), PipelineConfig(), ocr)
    flag = next(f for f in result.flags if f.code == "ocr_reads_failed")
    assert flag.details["n_failed_reads"] == 2 and "2 OCR read" in flag.message


# ---------------------------------------------------------------------------
# process_figure: robustness and routing, with the analysis stages replaced
# ---------------------------------------------------------------------------


class ExplodingOcr:
    """Fails the test if heavy OCR is attempted."""

    available = True
    version = "test"

    def figure_tokens(self, rgb: Any) -> list[TextToken]:
        raise AssertionError("heavy OCR must not run for this figure")


@pytest.fixture()
def page_doc() -> Any:
    doc = pymupdf.open()
    doc.new_page(width=600, height=800)
    yield doc
    doc.close()


def fail_with(error: Exception) -> Any:
    def raiser(*args: Any, **kwargs: Any) -> Any:
        raise error

    return raiser


@pytest.mark.parametrize("stage", ["render_figure", "detect_panels", "classify_figure", "pdf_tokens_for_figure"])
def test_exception_in_any_stage_is_recorded_not_raised(page_doc: Any, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    monkeypatch.setattr(pipeline, "has_axis_structure", lambda *a, **k: True)
    monkeypatch.setattr(pipeline, stage, fail_with(ValueError("boom in stage")))
    result = process_figure(page_doc, candidate(), PipelineConfig(), None)
    assert result.status == "failed"
    assert "ValueError" in result.status_reason and "boom in stage" in result.status_reason
    assert result.timing_s is not None


def test_exception_in_one_panel_does_not_lose_the_others(page_doc: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = [Tick(10.0, value=1.0, label="1"), Tick(20.0, value=2.0, label="2")]
    first = Panel(panel_id="a", plot_rect=(50.0, 100.0, 200.0, 300.0), axes=[axis("x", calibration(1.0, 0.0), title_raw="Elution volume (mL)", ticks=list(ticks))])
    second = Panel(panel_id="b", plot_rect=(250.0, 100.0, 400.0, 300.0), axes=[axis("x", calibration(1.0, 0.0), title_raw="Elution volume (mL)", ticks=list(ticks))])

    def extract(raster: Any, target: Panel, tokens: Any, cfg: Any, exclude: Any) -> list[Series]:
        if target.panel_id == "b":
            raise RuntimeError("panel b is cursed")
        return data()

    monkeypatch.setattr(pipeline, "has_axis_structure", lambda *a, **k: True)
    monkeypatch.setattr(pipeline, "detect_panels", lambda *a, **k: [first, second])
    monkeypatch.setattr(pipeline, "extract_raster_series", extract)
    result = process_figure(page_doc, candidate(), PipelineConfig(), None)
    assert result.status == "partial"
    assert "panel b" in result.status_reason and "panel b is cursed" in result.status_reason
    assert first.series and not second.series
    assert any(flag.code == "ocr_unavailable" for flag in result.flags)


def test_scheme_is_unsupported_without_ocr(page_doc: Any) -> None:
    result = process_figure(page_doc, candidate(is_scheme=True), PipelineConfig(), ExplodingOcr())
    assert result.status == "unsupported"
    assert "scheme" in result.status_reason
    assert result.classification.label == "other"


def test_figure_without_axis_structure_skips_ocr(page_doc: Any) -> None:
    result = process_figure(page_doc, candidate(), PipelineConfig(), ExplodingOcr())
    assert result.status == "unsupported"
    assert any(flag.code == "no_axes_detected" for flag in result.flags)


def test_out_of_scope_panel_skips_series_extraction(page_doc: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    contour = Panel(
        panel_id="main",
        plot_rect=(50.0, 100.0, 450.0, 300.0),
        axes=[
            axis("x", calibration(1.0, 0.0), title_raw="SEC elution volume (mL)", title_conf=95.0, ticks=[Tick(10.0, value=1.0, label="1"), Tick(20.0, value=2.0, label="2")]),
            axis("y", calibration(1.0, 0.0), title_raw="LC elution volume (mL)", title_conf=95.0, line_pos=50.0, ticks=[Tick(10.0, value=1.0, label="1"), Tick(20.0, value=2.0, label="2")]),
        ],
    )
    monkeypatch.setattr(pipeline, "has_axis_structure", lambda *a, **k: True)
    monkeypatch.setattr(pipeline, "detect_panels", lambda *a, **k: [contour])
    monkeypatch.setattr(pipeline, "extract_raster_series", fail_with(AssertionError("series extraction must not run")))
    result = process_figure(page_doc, candidate(), PipelineConfig(), None)
    assert result.status == "unsupported"
    assert "contour_2d" in result.status_reason


def _vector_setup(monkeypatch: pytest.MonkeyPatch, vector_series: list[Series]) -> None:
    ticks = [Tick(10.0, value=1.0, label="1"), Tick(20.0, value=2.0, label="2")]
    target = Panel(panel_id="main", plot_rect=(50.0, 100.0, 450.0, 300.0), axes=[axis("x", calibration(1.0, 0.0), ticks=list(ticks)), axis("y", calibration(-1.0, 300.0), line_pos=50.0, ticks=list(ticks))])

    def vector(paths: Any, raster: Any, panel_: Panel, cfg: Any, tokens: Any, exclude: Any) -> list[Series]:
        panel_.flags.append(make_flag("legend_not_found", scope="panel"))
        return vector_series

    monkeypatch.setattr(pipeline, "has_axis_structure", lambda *a, **k: True)
    monkeypatch.setattr(pipeline, "detect_panels", lambda *a, **k: [target])
    monkeypatch.setattr(pipeline, "_vector_paths", lambda *a, **k: ["a path"])
    monkeypatch.setattr(pipeline, "assess_vector_route", lambda *a, **k: types.SimpleNamespace(suitable=True))
    monkeypatch.setattr(pipeline, "extract_vector_series", vector)


def test_vector_route_used_when_it_recovers_series(page_doc: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _vector_setup(monkeypatch, [series([100.0, 200.0], [120.0, 180.0], extraction="vector")])
    monkeypatch.setattr(pipeline, "extract_raster_series", fail_with(AssertionError("raster route not needed")))
    result = process_figure(page_doc, candidate(storage="vector"), PipelineConfig(), None)
    assert result.status == "digitized"
    assert result.extraction_method == "vector"


def test_raster_fallback_when_vector_route_recovers_nothing(page_doc: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _vector_setup(monkeypatch, [])
    monkeypatch.setattr(pipeline, "extract_raster_series", lambda *a, **k: data())
    result = process_figure(page_doc, candidate(storage="mixed"), PipelineConfig(), None)
    assert result.status == "digitized"
    assert result.extraction_method == "raster_rendered"
    assert not any(flag.code == "legend_not_found" for flag in result.panels[0].flags), "flags of the abandoned vector attempt must not survive"


def test_deskew_moves_text_tokens_with_the_image() -> None:
    """Sign and centre of the deskew rotation applied to PDF text must match ``axes.deskew``."""
    rgb = np.full((600, 800, 3), 255, dtype=np.uint8)
    slope = np.tan(np.deg2rad(1.2))
    for row in range(50, 590, 90):
        for u in range(800):
            rgb[int(round(row + slope * u)) % 600, u] = 0
    rgb[100:120, 600:620] = 0
    before = FigureRaster(rgb=rgb, dpi=300.0, origin_pt=(0.0, 0.0))
    after = deskew(before)
    assert after is not before and abs(after.deskew_deg) > 1.0
    blob = TextToken("x", (600.0, 100.0, 619.0, 119.0), 100.0, "pdf_text")
    moved = _rotated_tokens([blob], before, after)[0]
    centre_u, centre_v = 0.5 * (moved.bbox[0] + moved.bbox[2]), 0.5 * (moved.bbox[1] + moved.bbox[3])
    padded = np.zeros(after.rgb.shape[:2], dtype=bool)
    padded[int(centre_v) - 20 : int(centre_v) + 20, int(centre_u) - 20 : int(centre_u) + 20] = True
    rows, cols = np.nonzero((after.rgb.mean(axis=2) < 128) & padded)
    assert abs(cols.mean() - centre_u) < 1.5
    assert abs(rows.mean() - centre_v) < 1.5


# ---------------------------------------------------------------------------
# CSV, metadata and overlay
# ---------------------------------------------------------------------------

CONTRACT_COLUMNS = [
    "figure_key", "panel_id", "series_id", "series_label", "series_type", "y_axis", "point_index", "x",
    "x_unit", "x_quantity", "y", "y_unit", "y_quantity", "y_err_low", "y_err_high", "x_err_low", "x_err_high",
    "x_px", "y_px", "point_flags", "data_status",
    # Repair round 6 (calibration-4): the printed multipliers, appended so that existing columns keep their places.
    "x_multiplier", "x_multiplier_value_factor", "y_multiplier", "y_multiplier_value_factor",
]
PROVENANCE = {"path": "C:/papers/[1] a b.pdf", "file_name": "[1] a b.pdf", "sha256": "ab" * 32, "size_bytes": 123, "page_count": 2, "metadata": {"title": "t"}}


def write(result: FigureResult, out: Path, raster: Optional[FigureRaster] = None, stem: str = "paper") -> Path:
    write_figure_outputs(result, raster or raster_image(), out, PROVENANCE, PipelineConfig(), stem=stem)
    return out / stem


def annotated_panel(*items: Series) -> Panel:
    made = panel(calibration(0.1, 0.0), calibration(-1.0, 300.0), items)
    made.axes[0].unit, made.axes[0].quantity = "mL", "Elution volume"
    made.axes[1].unit, made.axes[1].quantity = "mV", "RI signal"
    return made


def test_csv_columns_and_values(tmp_path: Path) -> None:
    item = series([100.0, 200.0], [120.0, 180.0], label="sample A", point_flags=["", "overlap;apex_corrected"])
    root = write(result_with(annotated_panel(item)), tmp_path)
    assert list(CSV_COLUMNS) == CONTRACT_COLUMNS
    rows = read_csv(root / "data" / "p001_fig01.csv")
    assert list(rows[0]) == CONTRACT_COLUMNS
    assert len(rows) == 2
    first = rows[0]
    assert first["figure_key"] == "p001_fig01" and first["panel_id"] == "main" and first["series_id"] == "s1"
    assert first["series_label"] == "sample A" and first["series_type"] == "continuous_curve" and first["y_axis"] == "primary"
    assert first["point_index"] == "0"
    assert float(first["x"]) == pytest.approx(10.0) and float(first["y"]) == pytest.approx(180.0)
    assert (first["x_unit"], first["x_quantity"], first["y_unit"], first["y_quantity"]) == ("mL", "Elution volume", "mV", "RI signal")
    assert (first["y_err_low"], first["y_err_high"], first["x_err_low"], first["x_err_high"]) == ("", "", "", "")
    assert (first["x_px"], first["y_px"]) == ("100.000", "120.000")
    assert first["data_status"] == DATA_STATUS == "digitized_estimate"
    assert rows[1]["point_flags"] == "overlap;apex_corrected"


def test_csv_relative_y_unit(tmp_path: Path) -> None:
    made = panel(calibration(0.1, 0.0), None, data())
    made.axes[1].unit, made.axes[1].quantity = "a.u.", "Detector response"
    root = write(result_with(made, status="partial"), tmp_path)
    rows = read_csv(root / "data" / "p001_fig01.csv")
    assert {row["y_unit"] for row in rows} == {RELATIVE_Y_UNIT} == {"fraction_of_plot_height"}
    assert {row["y_quantity"] for row in rows} == {"Detector response"}
    assert float(rows[0]["y"]) == pytest.approx(0.9)


def test_csv_omits_panels_without_numeric_x(tmp_path: Path) -> None:
    ok = good("a")
    bad = panel(None, calibration(-1.0, 300.0), data(), panel_id="b")
    root = write(result_with(ok, bad, status="partial"), tmp_path)
    assert {row["panel_id"] for row in read_csv(root / "data" / "p001_fig01.csv")} == {"a"}


@pytest.mark.parametrize("status", ["unsupported", "failed"])
def test_no_csv_for_unsupported_or_failed(tmp_path: Path, status: str) -> None:
    result = result_with(good(), status=status, reason="because")
    root = write(result, tmp_path)
    assert not (root / "data").exists()
    assert (root / "figures" / "p001_fig01.png").exists()
    assert (root / "metadata" / "p001_fig01.json").exists()
    assert "csv" not in result.outputs


def test_metadata_contract(tmp_path: Path) -> None:
    made = annotated_panel(series([100.0, 200.0], [120.0, 180.0], label="A", color_rgb=(255, 0, 0), sampling={"method": "column_centroid", "median_dx_data": np.float64(0.1)}))
    made.axes[0].title_raw = "Elution volume (mL)"
    made.axes[0].multiplier = "x10^3"
    made.axes[0].limits = (5.0, 45.0)
    made.axes[0].ticks = [Tick(pos=100.0, value=10.0, label="10", used_in_fit=True, residual_px=np.float64(0.25)), Tick(pos=150.0, value=None, label="?", residual_px=float("nan"))]
    made.classification = Classification("chromatogram", None, 0.5, ["rule:R7"], [])
    made.flags.append(make_flag("multi_panel", scope="panel", details_value=np.float64(1.5)))
    cand = candidate(caption="Fig. 1. A chromatogram.", mentions=["See Fig. 1."], storage="raster_embedded", native_dpi=300.0)
    result = result_with(made, cand=cand)
    result.classification = Classification("chromatogram", None, 0.5, ["panels:1"], [])
    result.extraction_method = "raster_embedded"
    root = write(result, tmp_path, raster_image())
    data_ = json.loads((root / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"), parse_constant=fail_with(AssertionError("NaN in JSON")))
    assert data_["schema_version"] == "1.0"
    assert data_["data_status"] == "digitized_estimate"
    assert data_["data_status_statement"] == DATA_STATUS_STATEMENT
    assert "estimate" in DATA_STATUS_STATEMENT and "not the original" in DATA_STATUS_STATEMENT
    assert data_["source"]["pdf_path"] == PROVENANCE["path"] and data_["source"]["pdf_sha256"] == PROVENANCE["sha256"]
    assert data_["figure"]["page"] == 1 and data_["figure"]["figure_label"] == "Fig. 1"
    assert data_["figure"]["caption"] == "Fig. 1. A chromatogram." and data_["figure"]["citing_sentences"] == ["See Fig. 1."]
    assert data_["figure"]["bbox_pt"] == [50.0, 50.0, 550.0, 400.0] and data_["figure"]["storage"] == "raster_embedded"
    assert data_["render"]["dpi"] == 300.0 and data_["render"]["deskew_deg"] == 0.0 and data_["render"]["size_px"] == [500, 400]
    x_axis = data_["panels"][0]["axes"][0]
    assert x_axis["title_raw"] == "Elution volume (mL)" and x_axis["quantity"] == "Elution volume" and x_axis["unit"] == "mL"
    assert x_axis["multiplier"] == "x10^3" and x_axis["multiplier_applied"] is False
    assert (x_axis["scale"], x_axis["slope"], x_axis["intercept"]) == ("linear", 0.1, 0.0)
    assert x_axis["calibration_method"] == "tick_labels" and x_axis["limits"] == [5.0, 45.0]
    assert x_axis["ticks"][0] == {"pos_px": 100.0, "major": True, "length_px": 0.0, "side": "out", "label_raw": "10", "value": 10.0, "label_conf": None, "label_source": None, "used_in_fit": True, "residual_px": 0.25, "position_source": "ink"}
    assert x_axis["ticks"][1]["residual_px"] is None
    panel_ = data_["panels"][0]
    assert panel_["classification"]["evidence"] == ["rule:R7"]
    summary = panel_["series"][0]
    assert (summary["series_type"], summary["n_points"], summary["label"], summary["color_rgb"]) == ("continuous_curve", 2, "A", [255, 0, 0])
    assert summary["sampling"]["median_dx_data"] == 0.1
    assert summary["x_range"] == [10.0, 20.0]
    assert panel_["flags"][0]["code"] == "multi_panel"
    assert data_["extraction_method"] == "raster_embedded"
    assert data_["config_hash"] == PipelineConfig().stable_hash()
    assert set(data_["software"]) >= {"chromfig", "python", "numpy", "scipy", "pillow", "pymupdf", "matplotlib", "tesseract"}
    assert data_["software"]["numpy"] == np.__version__
    assert data_["outputs"]["csv"] == "paper/data/p001_fig01.csv"


def test_metadata_states_every_transformation(tmp_path: Path) -> None:
    """The contract asks to record any transformations used to recover numerical coordinates."""
    made = panel(calibration(0.1, 2.0), None, data())
    log_axis_panel = panel(calibration(-0.002, 3.0, "log10"), calibration(-1.0, 300.0), data(), panel_id="b")
    result = result_with(made, log_axis_panel, status="partial")
    _set_status(result, True)
    root = write(result, tmp_path, FigureRaster(rgb=np.full((400, 500, 3), 255, dtype=np.uint8), dpi=300.0, origin_pt=(12.0, 34.0), deskew_deg=0.3))
    metadata = json.loads((root / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))
    transforms = metadata["coordinate_transformations"]
    assert transforms["page_to_pixel"]["dpi"] == 300.0 and transforms["page_to_pixel"]["origin_pt"] == [12.0, 34.0]
    assert transforms["page_to_pixel"]["deskew_deg"] == 0.0 or transforms["page_to_pixel"]["deskew_deg"] == pytest.approx(0.3)
    assert "printed_multipliers" in transforms and "never applied" in transforms["printed_multipliers"]
    linear = metadata["panels"][0]["axes"][0]["value_transform"]
    assert linear["model"] == "linear" and linear["equation"] == "x = slope * u_px + intercept" and linear["slope"] == 0.1 and linear["intercept"] == 2.0
    assert linear["multiplier_applied"] is False
    assert metadata["panels"][0]["axes"][1]["value_transform"] is None, "an uncalibrated axis has no value transform"
    relative = metadata["panels"][0]["relative_y_transform"]
    assert relative["model"] == "fraction_of_plot_height" and relative["plot_top_px"] == 100.0 and relative["plot_bottom_px"] == 300.0
    log_transform = metadata["panels"][1]["axes"][0]["value_transform"]
    assert log_transform["model"] == "log10" and log_transform["equation"] == "x = 10 ** (slope * u_px + intercept)"
    assert metadata["panels"][1]["relative_y_transform"] is None
    assert "no numeric scale" in relative["note"] and "relative positions" in relative["note"]
    assert metadata["panels"][0]["outcome"] == {
        "digitized": False, "exported": True, "state": "relative",
        "reason": "the y axis has no numeric scale, so y is a fraction of the plot height", "review_reasons": [],
    }
    assert metadata["panels"][1]["outcome"] == {"digitized": True, "exported": True, "state": "digitized", "reason": "", "review_reasons": []}
    assert metadata["review_recommended"] is False and metadata["review_reasons"] == []


def test_metadata_records_the_review_verdict_and_its_reasons(tmp_path: Path) -> None:
    made = good()
    made.axis("y").flags.append(make_flag("scale_ambiguous", scope="axis"))
    result = decide(made)
    root = write(result, tmp_path)
    metadata = json.loads((root / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "partial" and "scale_ambiguous" in metadata["status_reason"]
    assert metadata["review_recommended"] is True and metadata["review_reasons"] == ["panel main, y axis: scale_ambiguous"]
    outcome = metadata["panels"][0]["outcome"]
    assert outcome["state"] == "doubtful" and outcome["digitized"] is False and outcome["exported"] is True
    assert outcome["review_reasons"] == ["y axis: scale_ambiguous"]


def test_metadata_panel_outcome_states_why_a_panel_was_skipped(tmp_path: Path) -> None:
    result = decide(good("a"), out_of_scope("contour_2d", "b"))
    root = write(result, tmp_path)
    metadata = json.loads((root / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))
    by_id = {p["panel_id"]: p for p in metadata["panels"]}
    assert by_id["b"]["outcome"]["digitized"] is False and by_id["b"]["outcome"]["state"] == "unsupported" and "contour_2d" in by_id["b"]["outcome"]["reason"]
    assert by_id["a"]["outcome"]["digitized"] is True


def test_failed_render_writes_metadata_only(tmp_path: Path) -> None:
    result = result_with(status="failed", reason="exception: boom")
    write_figure_outputs(result, None, tmp_path, PROVENANCE, PipelineConfig(), stem="paper")
    meta = json.loads((tmp_path / "paper" / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed" and meta["outputs"]["figure_png"] is None
    assert not (tmp_path / "paper" / "figures").exists()


def test_figure_crop_is_the_raster_and_files_follow_the_layout(tmp_path: Path) -> None:
    raster = raster_image()
    raster.rgb[100:200, 100:200] = (10, 20, 30)
    result = result_with(annotated_panel(*data()))
    root = write(result, tmp_path, raster, stem="[3] my paper")
    assert root.name == "[3] my paper"
    assert np.array_equal(np.asarray(Image.open(root / "figures" / "p001_fig01.png").convert("RGB")), raster.rgb)
    assert result.outputs["overlay"] == str(root / "overlays" / "p001_fig01_overlay.png")
    assert result.outputs["csv"] == str(root / "data" / "p001_fig01.csv")
    assert Path(result.outputs["metadata"]).parent == root / "metadata"


def test_rerun_removes_outputs_of_an_earlier_status(tmp_path: Path) -> None:
    root = write(result_with(good()), tmp_path)
    assert (root / "data" / "p001_fig01.csv").exists() and (root / "overlays" / "p001_fig01_overlay.png").exists()
    result = result_with(status="failed", reason="exception: boom")
    write_figure_outputs(result, raster_image(), tmp_path, PROVENANCE, PipelineConfig(), stem="paper")
    assert not (root / "data" / "p001_fig01.csv").exists()
    assert not (root / "overlays" / "p001_fig01_overlay.png").exists()


def overlay_pixels(result: FigureResult, raster: FigureRaster, tmp_path: Path) -> np.ndarray:
    path = tmp_path / "overlay.png"
    write_overlay(result, raster, path)
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def changed(image: np.ndarray, source: np.ndarray) -> np.ndarray:
    return np.abs(image - source).sum(axis=2) > 0


def test_overlay_draws_at_native_scale_and_leaves_other_pixels_alone(tmp_path: Path) -> None:
    raster = raster_image(600, 500)
    curve = series(np.arange(100.0, 400.0), np.full(300, 220.0), color_rgb=(0, 0, 0))
    target = Panel("main", bbox=(0.0, 0.0, 599.0, 499.0), plot_rect=(50.0, 100.0, 450.0, 300.0), series=[curve])
    apply_calibration(curve, target)
    image = overlay_pixels(result_with(target), raster, tmp_path)
    assert image.shape == (500, 600, 3)
    delta = changed(image, raster.rgb.astype(int))
    assert delta[220, 150:350].all(), "the curve must be drawn on its own pixels"
    assert not delta[230:290, 150:350].any(), "pixels with nothing to draw must be untouched"
    assert not delta[305:490, 100:400].any()


def test_overlay_curve_does_not_bridge_a_gap(tmp_path: Path) -> None:
    raster = raster_image(600, 500)
    u = np.concatenate((np.arange(100.0, 200.0), np.arange(300.0, 400.0)))
    curve = series(u, np.full(u.size, 220.0), sampling={"method": "column_centroid"})
    target = Panel("main", bbox=(0.0, 0.0, 599.0, 499.0), plot_rect=(50.0, 100.0, 450.0, 300.0), series=[curve])
    apply_calibration(curve, target)
    delta = changed(overlay_pixels(result_with(target), raster, tmp_path), raster.rgb.astype(int))
    assert delta[220, 100:190].all() and delta[220, 310:390].all()
    assert not delta[215:225, 215:285].any(), "nothing may be drawn across a gap in the trace"


def test_overlay_markers_are_hollow_circles(tmp_path: Path) -> None:
    raster = raster_image(600, 500)
    item = series([200.0], [200.0], series_type="measured_marker")
    target = Panel("main", bbox=(0.0, 0.0, 599.0, 499.0), plot_rect=(50.0, 100.0, 450.0, 300.0), series=[item])
    apply_calibration(item, target)
    delta = changed(overlay_pixels(result_with(target), raster, tmp_path), raster.rgb.astype(int))
    assert not delta[200, 200], "the marker centre must stay visible through the circle"
    ring = delta[195:206, 191:210]
    assert ring.any(axis=0)[0:4].any() and ring.any(axis=0)[-4:].any(), "the ring must be drawn on both sides of the centre"


def test_overlay_marks_rejected_and_used_ticks_and_panel_note(tmp_path: Path) -> None:
    raster = raster_image(600, 500)
    target = panel(calibration(0.1, 0.0), calibration(-1.0, 300.0))
    target.axes[0].ticks = [Tick(pos=100.0, value=10.0, used_in_fit=True), Tick(pos=300.0, value=999.0, used_in_fit=False), Tick(pos=200.0)]
    target.classification = Classification("chromatogram")
    delta = changed(overlay_pixels(result_with(target), raster, tmp_path), raster.rgb.astype(int))
    for column in (100, 200, 300):
        assert delta[295:300, column].any(), "every tick position must be drawn"
    assert delta[:98, 50:450].any(), "the panel note must be drawn above the plot, where there is room"
    assert not delta[101:270, 52:448].any(), "the note must not cover the plot when there is room outside it"


def test_overlay_note_goes_to_the_emptiest_corner_when_there_is_no_room_outside(tmp_path: Path) -> None:
    raster = raster_image(500, 400)
    along_top = series(np.arange(12.0, 480.0), np.full(468, 20.0))  # data along the whole top of the plot
    target = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(5.0, 5.0, 494.0, 394.0), series=[along_top])
    apply_calibration(along_top, target)
    delta = changed(overlay_pixels(result_with(target), raster, tmp_path), raster.rgb.astype(int))
    assert delta[300:392, 7:250].any(), "the note must move to the first corner with no traced points"
    assert not delta[30:280, 8:490].any(), "nothing else is drawn between the curve and the note"


def test_overlay_is_deterministic(tmp_path: Path) -> None:
    raster = raster_image(600, 500)
    target = panel(calibration(0.1, 0.0), None, data())
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    write_overlay(result_with(target), raster, first)
    write_overlay(result_with(target), raster, second)
    assert first.read_bytes() == second.read_bytes()


# ---------------------------------------------------------------------------
# Run-level outputs
# ---------------------------------------------------------------------------


def test_run_outputs_list_every_figure(tmp_path: Path) -> None:
    pdf = tmp_path / "[2] x y.pdf"
    blank_pdf(pdf)
    made = [
        result_with(good(), cand=candidate(str(pdf), "p001_fig01", "1")),
        result_with(panel(calibration(0.1, 0.0), None, data()), status="partial", reason="y relative", cand=candidate(str(pdf), "p002_fig02", "2")),
        result_with(status="unsupported", reason="a scheme", cand=candidate(str(pdf), "p003_scheme01", "1")),
        result_with(status="failed", reason="exception: boom", cand=candidate(str(pdf), "p004_fig03", "3")),
    ]
    for result in made:
        write_figure_outputs(result, raster_image(), tmp_path, PROVENANCE, PipelineConfig(), stem=pdf.stem)
    write_run_outputs({str(pdf): made}, tmp_path, PipelineConfig(), run_info={"elapsed_s": 1.0})
    summary = read_csv(tmp_path / "summary.csv")
    assert [row["figure_key"] for row in summary] == [r.candidate.figure_key for r in made]
    assert list(summary[0]) == list(SUMMARY_COLUMNS)
    assert [row["status"] for row in summary] == ["digitized", "partial", "unsupported", "failed"]
    assert summary[0]["csv"] == "[2] x y/data/p001_fig01.csv"
    assert summary[0]["pdf_file"] == "[2] x y.pdf"
    assert summary[0]["n_series"] == "1" and summary[0]["n_points"] == "2" and summary[0]["n_panels_with_data"] == "1"
    assert summary[2]["csv"] == "" and summary[2]["n_panels_with_data"] == "0"
    failures = read_csv(tmp_path / "failures.csv")
    assert list(failures[0]) == list(FAILURE_COLUMNS)
    assert [(row["figure_key"], row["status"], row["reason"]) for row in failures] == [
        ("p003_scheme01", "unsupported", "a scheme"),
        ("p004_fig03", "failed", "exception: boom"),
    ]
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status_counts"] == {"digitized": 1, "partial": 1, "unsupported": 1, "failed": 1}
    assert manifest["n_figures"] == 4 and manifest["n_pdfs"] == 1
    assert manifest["config_hash"] == PipelineConfig().stable_hash()
    assert manifest["pdfs"][0]["sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert manifest["run"] == {"elapsed_s": 1.0}
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| digitized | 1 |" in report and "| failed | 1 |" in report
    assert DATA_STATUS_STATEMENT in report
    assert "exception: boom" in report and "a scheme" in report and "y relative" in report


def test_summary_counts_only_series_that_are_in_the_csv(tmp_path: Path) -> None:
    """Regression ([201] Fig. 12: 675 points listed against 512 CSV rows): series of a panel without x are not counted."""
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    exported = good("a")
    not_exported = panel(None, calibration(-1.0, 300.0), [series([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])], panel_id="b")
    result = decide(exported, not_exported)
    result.candidate.pdf_path = str(pdf)
    write_figure_outputs(result, raster_image(), tmp_path, PROVENANCE, PipelineConfig(), stem="p")
    write_run_outputs({str(pdf): [result]}, tmp_path, PipelineConfig())
    row = read_csv(tmp_path / "summary.csv")[0]
    rows = read_csv(tmp_path / "p" / "data" / "p001_fig01.csv")
    assert row["status"] == "partial"
    assert int(row["n_points"]) == len(rows) == 2
    assert int(row["n_series"]) == len({(r["panel_id"], r["series_id"]) for r in rows}) == 1
    assert row["n_series_not_exported"] == "1" and row["n_panels_with_data"] == "1"


def test_summary_and_report_carry_the_review_verdict(tmp_path: Path) -> None:
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    clean = decide(good())
    clean.candidate = candidate(str(pdf), "p001_fig01", "1")
    doubtful_panel = good()
    doubtful_panel.axis("x").flags.append(make_flag("calibration_few_ticks", scope="axis"))
    doubtful_panel.series[0].flags.append(make_flag("markers_merged", scope="series"))
    doubtful = decide(doubtful_panel)
    doubtful.candidate = candidate(str(pdf), "p002_fig02", "2")
    relative = decide(panel(calibration(0.1, 0.0), None, data()))
    relative.candidate = candidate(str(pdf), "p003_fig03", "3")
    made = [clean, doubtful, relative]
    for result in made:
        write_figure_outputs(result, raster_image(), tmp_path, PROVENANCE, PipelineConfig(), stem="p")
    write_run_outputs({str(pdf): made}, tmp_path, PipelineConfig())
    summary = read_csv(tmp_path / "summary.csv")
    assert [(row["status"], row["review_recommended"]) for row in summary] == [("digitized", "no"), ("partial", "yes"), ("partial", "no")]
    assert summary[1]["review_reasons"] == "calibration_few_ticks;markers_merged" and summary[0]["review_reasons"] == ""
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| usable as exported (data, no review reason) | 2 |" in report
    assert "| look at the overlay first (data, review recommended) | 1 |" in report
    assert "## Review recommended" in report and "| p.pdf | p002_fig02 | 1 | partial | calibration_few_ticks, markers_merged |" in report
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["review_counts"] == {"usable_as_exported": 2, "review_recommended": 1}


def test_report_escapes_table_cells(tmp_path: Path) -> None:
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    made = [result_with(status="failed", reason="a|b\nc", cand=candidate(str(pdf)))]
    write_run_outputs({str(pdf): made}, tmp_path, PipelineConfig())
    assert "a\\|b c" in (tmp_path / "report.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_hash_is_stable_and_reflects_results_relevant_settings() -> None:
    base = PipelineConfig()
    assert base.stable_hash() == PipelineConfig().stable_hash()
    assert len(base.stable_hash()) == 64
    assert base.with_overrides({"axes": {"calib": {"inlier_tol_axis_frac": 0.123456}}}).stable_hash() != base.stable_hash()
    assert base.with_overrides({"vector": {"join_tol_pt": 0.123}}).stable_hash() != base.stable_hash()
    assert base.with_overrides({"use_ocr": False}).stable_hash() != base.stable_hash()


def test_hash_ignores_tesseract_location_but_not_language() -> None:
    base = PipelineConfig()
    assert base.with_overrides({"ocr": {"cmd": "C:/elsewhere/tesseract.exe"}}).stable_hash() == base.stable_hash()
    assert base.with_overrides({"ocr": {"lang": "deu"}}).stable_hash() != base.stable_hash()


def test_overrides_are_nested_and_do_not_mutate_the_original() -> None:
    base = PipelineConfig()
    default = base.figures.render_floor_dpi
    changed_cfg = base.with_overrides({"figures": {"render_floor_dpi": 400, "pdfio": {"ocr_dpi": 200.0}}, "ocr": {"number_scale_factors": [1.0, 2.0], "upright_passes": [["raw", 1.0, 11]]}})
    assert changed_cfg.figures.render_floor_dpi == 400.0 and isinstance(changed_cfg.figures.render_floor_dpi, float)
    assert changed_cfg.figures.pdfio.ocr_dpi == 200.0
    assert changed_cfg.ocr.number_scale_factors == (1.0, 2.0)
    assert changed_cfg.ocr.upright_passes == (("raw", 1.0, 11),)
    assert base.figures.render_floor_dpi == default


@pytest.mark.parametrize(
    "overrides",
    [
        {"no_such_section": {}},
        {"axes": {"no_such_threshold": 1.0}},
        {"figures": {"render_floor_dpi": "high"}},
        {"figures": {"render_floor_dpi": True}},
        {"use_ocr": 1},
        {"axes": 3},
        {"ocr": {"number_scale_factors": 2.0}},
    ],
)
def test_bad_overrides_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        PipelineConfig().with_overrides(overrides)


def test_config_from_json_file_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "[cfg] my config.json"
    path.write_text(json.dumps({"use_ocr": False, "axes": {"calib": {}}}), encoding="utf-8")
    assert load_config(path).use_ocr is False
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
    array = tmp_path / "array.json"
    array.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(array)
    assert load_config(None) == PipelineConfig()
    assert load_config({"use_ocr": False}).use_ocr is False


def test_config_can_go_to_a_worker_process() -> None:
    cfg = PipelineConfig().with_overrides({"use_ocr": False})
    assert pickle.loads(pickle.dumps(cfg)).stable_hash() == cfg.stable_hash()


# ---------------------------------------------------------------------------
# Selection and input handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [("3", {3}), ("3,5-7", {3, 5, 6, 7}), (" 2 , 4-4 ", {2, 4})],
)
def test_parse_pages(text: str, expected: set[int]) -> None:
    assert parse_pages(text) == expected


@pytest.mark.parametrize("text", ["", "a", "0", "7-5", "3,", "1-2-3"])
def test_parse_pages_rejects_bad_input(text: str) -> None:
    with pytest.raises(ValueError):
        parse_pages(text)


@pytest.mark.parametrize(
    ("selector", "kwargs", "expected"),
    [
        ("Fig.6", {"number": "6"}, True),
        ("Fig. 6", {"number": "6"}, True),
        ("figure 6", {"number": "6"}, True),
        ("6", {"number": "6"}, True),
        ("Fig.6", {"number": "7"}, False),
        ("Fig.6", {"number": "6", "is_scheme": True}, False),
        ("Scheme 6", {"number": "6", "is_scheme": True}, True),
        ("Fig.6", {"number": None}, False),
        ("Fig. S3", {"number": "S3"}, True),
        ("6", {"number": "6a"}, True),
        ("p001_fig01", {"number": "6"}, True),
        ("nonsense!", {"number": "6"}, False),
    ],
)
def test_figure_selector(selector: str, kwargs: dict[str, Any], expected: bool) -> None:
    assert figure_matches(selector, candidate(**kwargs)) is expected


def test_collect_pdfs_handles_hostile_names_and_directories(tmp_path: Path) -> None:
    folder = tmp_path / "a [dir] with spaces"
    folder.mkdir()
    for name in ("[2] b.pdf", "[1] a.PDF", "notes.txt"):
        (folder / name).write_bytes(b"x")
    (folder / "sub").mkdir()
    (folder / "sub" / "[3] nested.pdf").write_bytes(b"x")
    single = folder / "[2] b.pdf"
    found = collect_pdfs([folder, single])
    assert [path.name for path in found] == ["[1] a.PDF", "[2] b.pdf"]
    with pytest.raises(FileNotFoundError):
        collect_pdfs([folder / "missing [x].pdf"])


def test_colliding_stems_get_distinct_output_folders(tmp_path: Path) -> None:
    first, second = tmp_path / "a" / "[1] p.pdf", tmp_path / "b" / "[1] P.pdf"
    third = tmp_path / "c" / "[2] q.pdf"
    names = _output_dirs([first, second, third])
    assert names[first] != names[second]
    assert names[first].startswith("[1] p__") and names[third] == "[2] q"


def test_unreadable_pdf_is_recorded_and_the_run_continues(tmp_path: Path) -> None:
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"this is not a pdf")
    good_one = tmp_path / "blank.pdf"
    blank_pdf(good_one)
    out = tmp_path / "out"
    results = process_paths([bad, good_one], out, load_config(NO_OCR))
    assert results[str(bad.resolve())][0].status == "failed"
    rows = read_csv(out / "failures.csv")
    assert rows[0]["pdf_file"] == "broken.pdf" and rows[0]["figure_key"] == "document" and rows[0]["reason"]
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert {record["file_name"]: record["n_figures"] for record in manifest["pdfs"]} == {"broken.pdf": 1, "blank.pdf": 0}


# ---------------------------------------------------------------------------
# Small fixes in other modules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "noisy", "number", "repaired"),
    [
        ("Figure I. Elution of PS", True, "1", True),
        ("Figure I. Elution of PS", False, "1", False),
        ("Figure l. Elution of PS", False, "1", True),
        ("Fig. O. Elution of PS", False, "0", True),
        ("Figure 1O. Elution of PS", True, "10", True),
        ("Figure lO. Elution of PS", False, "10", True),
        ("Figure 12. Elution of PS", False, "12", False),
        ("Figure 6a. Elution of PS", False, "6a", False),
        ("Figure II. Elution of PS", False, "II", False),
        ("Figure III. Elution of PS", True, "III", False),
        ("Figure IV. Elution of PS", True, "IV", False),
        ("Figure VI. Elution of PS", True, "VI", False),
        ("Scheme II. Synthesis", False, "II", False),
    ],
)
def test_caption_number_misreads(text: str, noisy: bool, number: str, repaired: bool) -> None:
    label = _parse_label(text, noisy, FigureConfig())
    assert label is not None
    assert (label.number, label.repaired) == (number, repaired)


@pytest.mark.parametrize(("text", "noisy"), [("Figure Of merit is a number", False), ("Figure It shows", False), ("Figure Old results", False)])
def test_caption_numbers_only_in_the_number_position(text: str, noisy: bool) -> None:
    assert _parse_label(text, noisy, FigureConfig()) is None


def test_row_of_numbers_is_not_prose() -> None:
    def line(text: str) -> TextLine:
        return TextLine(text, (0.0, 0.0, 200.0, 10.0))

    assert _is_number_row(line("1.5 2.0 2.5 3.0 3.5"))
    assert _is_number_row(line("0 -5 1,000"))
    assert not _is_number_row(line("1.5 2.0 mL"))
    assert not _is_number_row(line("10 20"))


def test_rows_follow_the_skew_of_a_scanned_page() -> None:
    """Words of one line drift across the page on a skewed scan but stay one row; two lines stay two."""

    def word(text: str, x0: float, baseline: float) -> _Piece:
        return _Piece(text, x0, baseline - 8.0, x0 + 20.0, baseline + 2.0, baseline, 10.0, "F", False, 0)

    slope = np.tan(np.deg2rad(0.6))
    pieces = [word(f"w{i}", 40.0 + 30.0 * i, 200.0 + slope * (40.0 + 30.0 * i)) for i in range(16)]
    pieces += [word(f"n{i}", 40.0 + 30.0 * i, 212.0 + slope * (40.0 + 30.0 * i)) for i in range(16)]
    rows = _cluster_rows(pieces, PdfIoConfig())
    assert sorted(len(row) for row in rows) == [16, 16]
    assert {piece.text[0] for piece in rows[0]} in ({"w"}, {"n"})


def test_legend_words_are_joined_whatever_order_they_arrive_in() -> None:
    """Regression: a word to the left of the first one on its row must join the same line."""
    words = [TextToken("standards", (788.0, 108.0, 922.0, 130.0), 96.0, "ocr"), TextToken("PS", (739.0, 109.0, 776.0, 131.0), 97.0, "ocr")]
    lines = _text_lines(words, RasterSeriesConfig())
    assert [[token.text for token in line] for line in lines] == [["PS", "standards"]]


def test_ocr_reading_of_a_legend_key_is_not_legend_text() -> None:
    """Regression: "-a-" read from a line-and-marker key must leave the key to be found as ink."""
    key = TextToken("—a—", (727.0, 56.0, 801.0, 70.0), 64.0, "ocr")
    label = TextToken("96/4", (809.0, 51.0, 868.0, 74.0), 97.0, "ocr")
    assert _is_key_glyph(key) and not _is_key_glyph(label)
    assert not _is_key_glyph(TextToken("PS", (0.0, 0.0, 10.0, 10.0), 90.0, "ocr"))
    assert not _is_key_glyph(TextToken("R?", (0.0, 0.0, 10.0, 10.0), 90.0, "ocr")), "'R^2' misread must not be taken for a key"


@pytest.mark.parametrize(("spacings", "expected"), [([38.0, 77.0], True), ([40.0, 40.0, 80.0], True), ([40.0, 60.0], False), ([40.0, 70.0, 40.0], False)])
def test_legend_rows_may_be_missed_by_ocr(spacings: list[float], expected: bool) -> None:
    assert _skips_whole_rows(np.array(spacings), RasterSeriesConfig()) is expected


def test_panels_with_different_y_titles_do_not_share_a_calibration() -> None:
    """Regression: a y axis naming its own quantity must not borrow the scale of an aligned neighbour."""
    from chromfig.axes import AxisConfig, _Context, _share_calibrations

    source = Axis(orientation="y", side="left", role="primary", line_start=30.0, line_end=690.0, title_raw="Molar mass (g/mol)", calibration=calibration(-0.01, 6.0, "log10"))
    same_title = Axis(orientation="y", side="left", role="primary", line_start=30.0, line_end=690.0, title_raw="Molar mass (g/mol)")
    other_title = Axis(orientation="y", side="left", role="primary", line_start=30.0, line_end=690.0, title_raw="Detector response (a.u.)")
    no_title = Axis(orientation="y", side="left", role="primary", line_start=30.0, line_end=690.0)
    panels = [Panel("a", axes=[source]), Panel("b", axes=[same_title]), Panel("c", axes=[other_title]), Panel("d", axes=[no_title])]
    context = _Context(raster=None, dark=None, mask=None, soft_mask=None, text_h=20.0, tokens=[], ocr=None, cfg=AxisConfig(), ocr_budget=0)
    _share_calibrations(panels, context)
    assert same_title.calibration is not None and same_title.calibration.method == "shared:a"
    assert no_title.calibration is not None
    assert other_title.calibration is None, "a detector signal cannot inherit a molar mass scale"


# ---------------------------------------------------------------------------
# End to end on reference PDFs with known truth
# ---------------------------------------------------------------------------


def run_case(case: tuple[Path, dict[str, Any]], out: Path, overrides: Optional[dict[str, Any]] = NO_OCR) -> FigureResult:
    results = process_pdf(case[0], out, load_config(overrides))
    assert len(results) == 1
    return results[0]


def test_end_to_end_vector_chromatogram_matches_truth(bench: dict[str, Any], tmp_path: Path) -> None:
    case = bench["chrom_overlap__vector"]
    result = run_case(case, tmp_path)
    truth = case[1]["panels"][0]
    assert result.status == "digitized"
    assert result.extraction_method == "vector"
    assert result.classification.label == case[1]["expected_class"]
    rows = read_csv(Path(result.outputs["csv"]))
    assert {row["data_status"] for row in rows} == {"digitized_estimate"}
    assert {row["x_unit"] for row in rows} == {"min"} and {row["y_unit"] for row in rows} == {"AU"}
    x = np.array([float(row["x"]) for row in rows])
    y = np.array([float(row["y"]) for row in rows])
    order = np.argsort(x)
    true_x, true_y = np.array(truth["series"][0]["x"]), np.array(truth["series"][0]["y"])
    inside = (true_x >= x.min()) & (true_x <= x.max())
    assert inside.mean() > 0.99
    span = truth["y"]["limits"][1] - truth["y"]["limits"][0]
    rmse = np.sqrt(np.mean((np.interp(true_x[inside], x[order], y[order]) - true_y[inside]) ** 2))
    assert rmse < 0.002 * span
    meta = json.loads(Path(result.outputs["metadata"]).read_text(encoding="utf-8"))
    assert meta["source"]["pdf_sha256"] == hashlib.sha256(case[0].read_bytes()).hexdigest()
    assert meta["figure"]["figure_label"] == case[1]["figure_label"]
    panels = meta["panels"]
    assert len(panels) == 1 and panels[0]["axes"][0]["unit"] == "min"
    assert Path(result.outputs["overlay"]).exists()


def test_end_to_end_markers_and_error_bars_match_truth(bench: dict[str, Any], tmp_path: Path) -> None:
    case = bench["err_cd_xerr__vector"]
    result = run_case(case, tmp_path)
    # Without OCR only part of the y labels is read and one is rejected, and one series has bars on few markers:
    # the data are exported, and the status says what to check instead of claiming a clean digitization.
    assert result.status == "partial" and result.panels[0].outcome.state == "doubtful"
    assert "tick_label_outliers_rejected" in result.status_reason and "error_bars_unresolved" in result.status_reason
    assert result.review_recommended
    assert result.classification.label == "critical_diagram"
    rows = read_csv(Path(result.outputs["csv"]))
    truth = case[1]["panels"][0]
    markers = [series_ for series_ in truth["series"] if series_["type"] == "measured_marker"]
    assert {row["series_id"] for row in rows} == {s["series_id"] for s in markers}
    for true_series in markers:
        own = [row for row in rows if row["series_id"] == true_series["series_id"]]
        assert own[0]["series_label"] == true_series["label"]
        assert [float(row["x"]) for row in own] == pytest.approx(true_series["x"], abs=0.02)
        assert [float(row["y"]) for row in own] == pytest.approx(true_series["y"], rel=0.05)
        extents = [(float(row["x_err_low"]), float(row["x_err_high"]), low, high) for row, low, high in zip(own, true_series["xerr_low"], true_series["xerr_high"]) if row["x_err_low"]]
        assert extents, "error bars must reach the CSV"
        for found_low, found_high, low, high in extents:
            assert found_low == pytest.approx(low, abs=0.01) and found_high == pytest.approx(high, abs=0.01)


def test_end_to_end_scheme_is_unsupported_with_no_csv(bench: dict[str, Any], tmp_path: Path) -> None:
    result = run_case(bench["neg_scheme__outlined"], tmp_path)
    assert result.status == "unsupported"
    assert "csv" not in result.outputs
    assert Path(result.outputs["figure_png"]).exists()


@pytest.mark.skipif(not OcrEngine().available, reason="Tesseract is not installed")
def test_end_to_end_raster_figure_with_ocr_matches_truth(bench: dict[str, Any], tmp_path: Path) -> None:
    case = bench["cal_log_plain__r300png"]
    result = run_case(case, tmp_path, overrides=None)
    assert result.status in ("digitized", "partial")  # which of the two depends on the flags the series carry
    assert (result.status == "digitized") == (result.panels[0].outcome.review_reasons == [])
    assert result.status == "digitized" or ("review recommended" in result.status_reason and result.review_recommended)
    assert result.extraction_method == "raster_embedded"
    rows = read_csv(Path(result.outputs["csv"]))
    truth = case[1]["panels"][0]
    markers = next(s for s in truth["series"] if s["type"] == "measured_marker")
    found = np.array([(float(row["x"]), float(row["y"])) for row in rows if row["series_type"] == "measured_marker"])
    true = np.column_stack((markers["x"], markers["y"]))
    near = lambda point, others: np.any((np.abs(others[:, 0] - point[0]) < 0.08) & (np.abs(np.log10(others[:, 1] / point[1])) < 0.05))
    assert all(near(point, found) for point in true[:-2]), "markers that do not touch another must each be found"
    assert all(np.any(np.abs(true[:, 0] - point[0]) < 0.3) and near(point, true) or point[0] > 25.0 for point in found), "no marker may be invented, for example from a legend"
    assert len(found) >= len(true) - 1, "the last two markers touch; at most they may merge"
    assert {row["series_label"] for row in rows if row["series_type"] == "measured_marker"} == {markers["label"]}


def result_files(out: Path) -> list[str]:
    return sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file() and path.name != "run_manifest.json")


def test_two_runs_write_identical_files(bench: dict[str, Any], tmp_path: Path) -> None:
    pdf = bench["chrom_overlap__vector"][0]
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        process_paths([pdf], out, load_config(NO_OCR))
    files = result_files(first)
    assert "summary.csv" in files and len(files) >= 7
    assert files == result_files(second)
    assert_same_tree(first, second, files)
    manifests = [json.loads((out / "run_manifest.json").read_text(encoding="utf-8")) for out in (first, second)]
    for manifest in manifests:
        assert manifest["run"]["workers"] == 1
        del manifest["run"]
    assert manifests[0] == manifests[1]


def test_worker_processes_give_the_same_files_as_one_process(bench: dict[str, Any], tmp_path: Path) -> None:
    folder = tmp_path / "in [put]"
    folder.mkdir()
    for case_id in ("chrom_overlap__vector", "neg_scheme__outlined"):
        shutil.copy(bench[case_id][0], folder / f"{case_id}.pdf")
    single, pool = tmp_path / "single", tmp_path / "pool"
    cfg = load_config(NO_OCR)
    process_paths([folder], single, cfg, workers=1)
    results = process_paths([folder], pool, cfg, workers=2)
    assert [result.status for group in results.values() for result in group] == ["digitized", "unsupported"]
    files = result_files(single)
    assert files == result_files(pool)
    assert_same_tree(single, pool, files)


def test_watchdog_stops_a_worker_stuck_on_a_figure_and_the_run_continues(bench: dict[str, Any], tmp_path: Path) -> None:
    """Regression: one figure that hangs must not stall the run; it gets a failed result and metadata."""
    folder = tmp_path / "in"
    folder.mkdir()
    shutil.copy(bench["chrom_overlap__vector"][0], folder / "first.pdf")
    shutil.copy(bench["err_cd_xerr__vector"][0], folder / "second.pdf")
    cfg = load_config({**NO_OCR, "figures": {"stage": {"figure_timeout_s": 0.01, "locate_timeout_s": 120.0}}})  # every figure now exceeds the limit
    out = tmp_path / "out"
    results = process_paths([folder], out, cfg, workers=2)
    assert len(results) == 2 and all(len(group) == 1 for group in results.values())
    for group in results.values():
        assert group[0].status == "failed"
        assert "time limit" in group[0].status_reason
        assert any(flag.code == "processing_timed_out" for flag in group[0].flags)
    assert (out / "summary.csv").exists()
    assert len(read_csv(out / "failures.csv")) == 2
    assert sorted(path.name for path in out.glob("*/metadata/*.json")) == ["p001_fig03.json", "p001_fig08.json"] or len(list(out.glob("*/metadata/*.json"))) == 2


STALL_PAGE_ENV = "CHROMFIG_TEST_STALL_PAGE"
_REAL_POOL_WORKER = pipeline._pool_worker


def _stalling_pool_worker(*args: Any) -> None:
    """Worker-process target for the watchdog tests: figures on the page named in STALL_PAGE_ENV hang.

    Worker processes are spawned, so a monkeypatch of the parent does not reach them; the
    parent replaces the worker target by this function (importable by the child from this
    module) and names the page in the environment, which the child inherits.
    """
    import os
    import time as time_

    page = int(os.environ[STALL_PAGE_ENV])
    real = pipeline._digitize

    def digitize(doc: Any, cand: Any, *rest: Any, **kw: Any) -> Any:
        if cand.page_number == page:
            time_.sleep(3600)
        return real(doc, cand, *rest, **kw)

    pipeline._digitize = digitize
    _REAL_POOL_WORKER(*args)


def two_figure_pdf(bench: dict[str, Any], path: Path) -> Path:
    """One PDF whose page 1 and page 2 each hold one figure (two benchmark cases joined)."""
    doc = pymupdf.open()
    for case_id in ("chrom_overlap__vector", "err_cd_xerr__vector"):
        with pymupdf.open(bench[case_id][0]) as part:
            doc.insert_pdf(part)
    doc.save(path)
    doc.close()
    return path


def test_isolated_single_worker_stops_a_stalled_figure_and_exports_the_others(bench: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: with workers=1 and isolate=True, the time limit applies (it did not in-process)."""
    folder = tmp_path / "in"
    folder.mkdir()
    two_figure_pdf(bench, folder / "two.pdf")
    monkeypatch.setattr(pipeline, "_pool_worker", _stalling_pool_worker)
    monkeypatch.setenv(STALL_PAGE_ENV, "1")
    # 15 s: far above what one benchmark figure takes, far below the 3600 s the stalled figure would hang
    cfg = load_config({**NO_OCR, "figures": {"stage": {"figure_timeout_s": 15.0, "locate_timeout_s": 120.0}}})
    out = tmp_path / "out"
    results = process_paths([folder], out, cfg, workers=1, isolate=True)
    (group,) = results.values()
    by_page = {result.candidate.page_number: result for result in group}
    assert sorted(by_page) == [1, 2]
    stalled, other = by_page[1], by_page[2]
    assert stalled.status == "failed" and "time limit" in stalled.status_reason
    assert any(flag.code == "processing_timed_out" for flag in stalled.flags)
    assert "csv" not in stalled.outputs and Path(stalled.outputs["metadata"]).exists()
    assert other.status in ("digitized", "partial") and Path(other.outputs["csv"]).exists()
    failures = read_csv(out / "failures.csv")
    assert [row["figure_key"] for row in failures] == [stalled.candidate.figure_key]
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run"]["workers"] == 1 and manifest["run"]["isolated"] is True


def test_isolated_and_in_process_single_worker_runs_give_the_same_files(bench: dict[str, Any], tmp_path: Path) -> None:
    folder = tmp_path / "in"
    folder.mkdir()
    for case_id in ("chrom_overlap__vector", "neg_scheme__outlined"):
        shutil.copy(bench[case_id][0], folder / f"{case_id}.pdf")
    inproc, isolated = tmp_path / "inproc", tmp_path / "isolated"
    cfg = load_config(NO_OCR)
    first = process_paths([folder], inproc, cfg, workers=1)
    second = process_paths([folder], isolated, cfg, workers=1, isolate=True)
    assert [(r.status, r.candidate.figure_key) for g in first.values() for r in g] == [(r.status, r.candidate.figure_key) for g in second.values() for r in g]
    files = result_files(inproc)
    assert files == result_files(isolated)
    assert_same_tree(inproc, isolated, files)
    flags = [json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["run"]["isolated"] for out in (inproc, isolated)]
    assert flags == [False, True]


def textless_graphic_pdf(path: Path) -> Path:
    """A page with a framed drawing and no text layer at all, as a scan without OCR looks to figure location."""
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(100, 100, 480, 400), color=(0, 0, 0), width=1)
    for x in np.linspace(120, 460, 40):
        page.draw_line((x, 120), (x + 5, 380), width=0.4)
    doc.save(path)
    doc.close()
    return path


def test_candidate_says_ocr_was_switched_off_or_not_found_as_the_case_is(tmp_path: Path) -> None:
    """Regression: figure location said 'Tesseract was not found' also when OCR was switched off."""
    pdf = textless_graphic_pdf(tmp_path / "notext.pdf")
    off = process_paths([pdf], tmp_path / "off", load_config(NO_OCR))
    cand = next(iter(off.values()))[0].candidate
    codes = {flag.code: flag for flag in cand.flags}
    assert "ocr_unavailable" not in codes and "switched off" in codes["ocr_disabled"].message
    assert "Tesseract was not found" not in " ".join(flag.message for flag in cand.flags)

    class MissingEngine:  # a reader whose engine was not found
        available = False

    doc = pymupdf.open(pdf)
    try:
        (found,) = pipeline.locate_figures_report(doc, pdf, FigureConfig(), MissingEngine()).candidates
    finally:
        doc.close()
    codes = {flag.code: flag for flag in found.flags}
    assert "ocr_disabled" not in codes and "not found" in codes["ocr_unavailable"].message


def test_a_run_with_ocr_on_and_no_engine_never_says_ocr_was_switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checker's addition (repair round 7): the pipeline must hand the unavailable reader itself to
    figure location; handing over None (as _usable_ocr did) made a run with OCR on say it was off."""
    pdf = textless_graphic_pdf(tmp_path / "notext.pdf")

    class MissingEngine:  # what make_reader gives when the engine is not installed
        available = False
        failures = 0
        binary_paths = None

        def versions(self) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(pipeline, "make_reader", lambda cfg: MissingEngine())
    monkeypatch.setattr(pipeline, "require_engine", lambda *args, **kwargs: None)
    results = process_paths([pdf], tmp_path / "on", load_config({"use_ocr": True}))  # in-process
    (result,) = next(iter(results.values()))
    for flags in (result.candidate.flags, result.flags):
        codes = {flag.code for flag in flags}
        assert "ocr_disabled" not in codes and "ocr_unavailable" in codes


def test_selection_by_page_and_figure(bench: dict[str, Any], tmp_path: Path) -> None:
    pdf = bench["chrom_overlap__vector"][0]
    assert len(process_pdf(pdf, tmp_path, load_config(NO_OCR), pages={2})) == 0
    assert len(process_pdf(pdf, tmp_path, load_config(NO_OCR), figure="Fig. 99")) == 0
    selected = process_pdf(pdf, tmp_path, load_config(NO_OCR), pages={1}, figure="Fig. 3")
    assert [result.candidate.figure_number for result in selected] == ["3"]


def test_command_line_run_on_a_hostile_path(bench: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "[pdfs] with spaces"
    folder.mkdir()
    pdf = folder / "[1] chrom overlap.pdf"
    shutil.copy(bench["chrom_overlap__vector"][0], pdf)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"write_overlays": False}), encoding="utf-8")
    out = tmp_path / "out dir"
    assert main(["run", str(pdf), "-o", str(out), "--no-ocr", "--pages", "1", "--figure", "FIG. 3", "--config", str(config), "--tesseract", "C:/nowhere/tesseract.exe"]) == 0
    root = out / "[1] chrom overlap"
    assert (root / "data" / "p001_fig03.csv").exists()
    assert not (root / "overlays").exists()
    assert {name for name in ("run_manifest.json", "summary.csv", "failures.csv", "report.md") if (out / name).exists()} == {"run_manifest.json", "summary.csv", "failures.csv", "report.md"}
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["write_overlays"] is False and manifest["config"]["use_ocr"] is False
    assert manifest["config"]["ocr"]["cmd"] == "C:/nowhere/tesseract.exe"
    assert manifest["run"]["selection"] == {"pages": [1], "figure": "FIG. 3"}
    assert capsys.readouterr().out == "", "progress belongs on stderr, not stdout"


@pytest.mark.parametrize(
    "arguments",
    [
        ["run", "missing [x].pdf", "-o", "out"],
        ["run", "{pdf}", "-o", "out", "--pages", "x"],
        ["run", "{pdf}", "-o", "out", "--workers", "0"],
        ["run", "{pdf}", "-o", "out", "--config", "{missing}"],
    ],
)
def test_command_line_rejects_bad_arguments(tmp_path: Path, arguments: list[str]) -> None:
    pdf = tmp_path / "blank.pdf"
    blank_pdf(pdf)
    filled = [item.format(pdf=pdf, missing=tmp_path / "missing.json") for item in arguments]
    filled[filled.index("out")] = str(tmp_path / "out")
    with pytest.raises(SystemExit) as excinfo:
        main(filled)
    assert excinfo.value.code == 2


def test_empty_directory_is_an_error(tmp_path: Path) -> None:
    folder = tmp_path / "empty"
    folder.mkdir()
    assert main(["run", str(folder), "-o", str(tmp_path / "out")]) == 2


def test_benchmark_and_census_commands_call_the_evaluation_lazily(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, Path, dict[str, Any]]] = []
    fake = types.ModuleType("chromfig.benchmark.evaluate")
    fake.run_benchmark = lambda out, **kw: calls.append(("benchmark", out, kw))  # type: ignore[attr-defined]
    fake.run_census = lambda out, **kw: calls.append(("census", out, kw))  # type: ignore[attr-defined]
    fake.CENSUS_SPLITS = ("dev", "holdout", "holdout_touched")  # type: ignore[attr-defined]  # cli checks --split against it
    monkeypatch.setitem(sys.modules, "chromfig.benchmark.evaluate", fake)
    assert main(["benchmark", "-o", str(tmp_path), "--subset", "smoke", "--seed", "7"]) == 0
    assert main(["census", "-o", str(tmp_path), "--split", "dev", "--workers", "3"]) == 0
    configs = [kw.pop("pipeline_config") for _, _, kw in calls]
    assert calls == [("benchmark", tmp_path, {"subset": "smoke", "seed": 7, "workers": 1}), ("census", tmp_path, {"split": "dev", "workers": 3})]
    assert [c.ocr_engine for c in configs] == ["tesseract", "tesseract"]  # the default engine is passed on


# ---------------------------------------------------------------------------
# Gates for plots that are not single-valued x-y plots (second repair round)
# ---------------------------------------------------------------------------


def _peak(u: np.ndarray, centre: float, base: float, height: float = 60.0) -> np.ndarray:
    return base - height * np.exp(-(((u - centre) / 15.0) ** 2))


def test_perspective_waterfall_is_out_of_scope_and_exports_nothing() -> None:
    from chromfig.pipeline import _note_perspective_stack

    traces = []
    for k in range(8):  # each trace further back is drawn higher and shifted to the right
        u = np.arange(60.0 + 12.0 * k, 300.0 + 12.0 * k)
        traces.append(series(u, _peak(u, 150.0 + 12.0 * k, 380.0 - 25.0 * k), series_id=f"s{k + 1}"))
    target = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0), series=traces)
    _note_perspective_stack(target, StageConfig())
    flag = next(f for f in target.flags if f.code == "unsupported_plot_type")
    assert flag.details["subtype"] == "perspective_3d" and not target.series
    assert panel_outcome(target).state == "unsupported"


def test_vertically_offset_stack_on_one_x_axis_stays_an_xy_plot() -> None:
    from chromfig.pipeline import _note_perspective_stack

    traces = []
    for k in range(8):  # offset for display, but every trace spans the same columns
        u = np.arange(60.0, 400.0)
        traces.append(series(u, _peak(u, 150.0 + 20.0 * k, 380.0 - 25.0 * k), series_id=f"s{k + 1}"))
    target = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0), series=traces)
    _note_perspective_stack(target, StageConfig())
    assert len(target.series) == 8 and not any(f.code == "unsupported_plot_type" for f in target.flags)


def test_table_rules_inside_the_plot_are_removed_and_a_full_width_baseline_is_kept() -> None:
    from chromfig.pipeline import _drop_drawn_shapes

    u = np.arange(55.0, 445.0)
    trace = series(u, _peak(u, 150.0, 380.0), series_id="s1")
    baseline = series(np.arange(52.0, 448.0), np.full(396, 385.0), series_id="s2")  # spans the whole plot
    rules = [series(np.arange(250.0, 420.0), np.full(170, v), series_id=f"s{3 + i}") for i, v in enumerate((100.0, 130.0, 160.0))]
    target = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0), series=[trace, baseline, *rules])
    _drop_drawn_shapes(target, StageConfig())
    assert [s.series_id for s in target.series] == ["s1", "s2"]
    assert any(f.code == "drawn_shapes_removed" for f in target.flags)


def test_a_single_flat_piece_is_not_taken_for_a_table() -> None:
    from chromfig.pipeline import _drop_drawn_shapes

    flat = series(np.arange(250.0, 420.0), np.full(170, 300.0), series_id="s1")
    target = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0), series=[flat])
    _drop_drawn_shapes(target, StageConfig())
    assert len(target.series) == 1 and not target.flags


def test_panel_with_the_same_scales_as_a_rejected_sibling_is_flagged_for_review() -> None:
    from chromfig.pipeline import _note_sibling_conflicts

    def scaled(panel_id: str, items: Any = ()) -> Panel:
        made = panel(calibration(0.1, 0.0), calibration(-1.0, 300.0), items, panel_id=panel_id)
        for ax in made.axes:
            ax.ticks = [Tick(pos=float(p), value=float(v), used_in_fit=True) for p, v in ((100, 10), (200, 20), (300, 30))]
        return made

    rejected = scaled("b")
    rejected.flags.append(make_flag("unsupported_plot_type", scope="panel", subtype="contour_2d"))
    digitized = scaled("a", data())
    other = panel(calibration(0.1, 0.0), calibration(-1.0, 300.0), data(), panel_id="c")
    _note_sibling_conflicts([digitized, rejected, other])
    assert [f.details["sibling"] for f in digitized.flags if f.code == "sibling_plot_type_conflict"] == ["b"]
    assert not any(f.code == "sibling_plot_type_conflict" for f in other.flags)
    assert panel_outcome(digitized).state == "doubtful"


def test_stick_spectrum_with_traced_series_is_withdrawn_but_a_chromatogram_is_not() -> None:
    from chromfig.pipeline import _note_stick_plots

    rgb = np.full((400, 500, 3), 255, dtype=np.uint8)
    rgb[380:382, 50:450] = 0  # baseline
    for k, u in enumerate(range(70, 440, 30)):  # 13 sticks of varying height
        rgb[380 - 40 - 20 * (k % 5) : 380, u : u + 2] = 0
    spectrum = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0), series=[series(np.arange(55.0, 445.0), np.full(390, 380.0), extraction="raster")])
    _note_stick_plots([spectrum], FigureRaster(rgb=rgb, dpi=300.0, origin_pt=(0.0, 0.0)), StageConfig())
    assert any(f.code == "unsupported_plot_type" and f.details["subtype"] == "stick_spectrum" for f in spectrum.flags)
    assert not spectrum.series

    smooth = np.full((400, 500, 3), 255, dtype=np.uint8)
    u = np.arange(55, 445)
    v = np.rint(_peak(u.astype(float), 200.0, 380.0, 200.0)).astype(int)
    for a, b in zip(u, v):
        smooth[b - 1 : b + 2, a] = 0
    chromatogram = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0), series=[series(u.astype(float), v.astype(float), extraction="raster")])
    _note_stick_plots([chromatogram], FigureRaster(rgb=smooth, dpi=300.0, origin_pt=(0.0, 0.0)), StageConfig())
    assert chromatogram.series and not chromatogram.flags


def test_vertical_lines_in_another_colour_than_the_traced_series_do_not_make_a_stick_plot() -> None:
    """Repair round 6 ([289] Fig. 3): green fraction-cut lines over a black chromatogram are drawing elements.

    The same lines in the ink of the traced series still make the panel a stick spectrum.
    """
    from chromfig.pipeline import _note_stick_plots

    def drawn(stick_rgb: tuple[int, int, int]) -> FigureRaster:
        rgb = np.full((400, 500, 3), 255, dtype=np.uint8)
        rgb[380:382, 50:450] = 0  # baseline
        for k, u in enumerate(range(70, 440, 30)):  # 13 vertical lines of varying height
            rgb[380 - 40 - 20 * (k % 5) : 380, u : u + 2] = stick_rgb
        return FigureRaster(rgb=rgb, dpi=300.0, origin_pt=(0.0, 0.0))

    def traced() -> Panel:
        return Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0),
                     series=[series(np.arange(55.0, 445.0), np.full(390, 380.0), extraction="raster", color_rgb=(20, 20, 20))])

    chromatogram = traced()
    _note_stick_plots([chromatogram], drawn((0, 160, 0)), StageConfig())
    assert chromatogram.series and not any(f.code == "unsupported_plot_type" for f in chromatogram.flags)
    spectrum = traced()
    _note_stick_plots([spectrum], drawn((0, 0, 0)), StageConfig())
    assert not spectrum.series and any(f.code == "unsupported_plot_type" for f in spectrum.flags)
    unknown = traced()
    unknown.series[0].color_rgb = None  # without a traced colour nothing is excluded
    _note_stick_plots([unknown], drawn((0, 160, 0)), StageConfig())
    assert not unknown.series


def test_closed_outline_traced_as_two_arcs_is_removed_but_overlaid_peaks_are_kept() -> None:
    from chromfig.pipeline import _drop_drawn_shapes

    t = np.linspace(0.0, np.pi, 60)
    u = 300.0 - 40.0 * np.cos(t)
    upper = series(u, 300.0 - 12.0 * np.sin(t), series_id="s2", color_rgb=(250, 100, 100))  # an ellipse round a small peak
    lower = series(u, 300.0 + 12.0 * np.sin(t), series_id="s3", color_rgb=(252, 102, 104))
    w = np.arange(80.0, 200.0)
    first = series(w, _peak(w, 130.0, 380.0), series_id="s1", color_rgb=(0, 0, 0))
    second = series(w, _peak(w, 140.0, 380.0, 40.0), series_id="s4", color_rgb=(0, 0, 0))  # same colour, same columns, both peaks
    target = Panel("main", bbox=(0.0, 0.0, 499.0, 399.0), plot_rect=(50.0, 50.0, 450.0, 390.0), series=[first, upper, lower, second])
    _drop_drawn_shapes(target, StageConfig())
    assert [s.series_id for s in target.series] == ["s1", "s4"]
    assert next(f for f in target.flags if f.code == "drawn_shapes_removed").details["series_ids"] == ["s2", "s3"]
