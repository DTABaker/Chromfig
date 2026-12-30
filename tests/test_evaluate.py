"""Tests of benchmark.evaluate on hand-made truth files and pipeline outputs.

Every expected number follows from a known error planted in the found data, so that a
wrong metric, a wrong pairing or a dropped failure changes the result. Pipeline outputs
use the schema written by ``chromfig.export``.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from chromfig import pipeline as pipeline_module
from chromfig.benchmark import evaluate as ev
from chromfig.benchmark.evaluate import (
    AxisMap,
    EvalConfig,
    PanelScales,
    Trace,
    apex_errors,
    compare_routes,
    curve_errors,
    evaluate_benchmark,
    evaluate_census,
    load_census_split,
    marker_errors,
)
from chromfig.export import CSV_COLUMNS, RELATIVE_Y_UNIT

# --- Hand-made benchmark truth ---------------------------------------------------------


def truth_axis(limits=(0.0, 10.0), scale="linear", numeric=True, ticks=(), labels=None, shared_from=None, is_log_quantity=False):
    ticks = list(ticks)
    labels = [str(t) for t in ticks] if labels is None else list(labels)
    return {
        "label": "q (u)", "quantity": "q", "unit": "u", "multiplier": None, "side": "bottom", "scale": scale,
        "is_log_quantity": is_log_quantity, "numeric": numeric, "ticks": ticks, "tick_labels": labels, "minor_ticks": [],
        "limits": list(limits), "line_drawn": True, "color": "#000000", "shared_from": shared_from,
    }


def truth_series(series_id, x, y, kind="continuous_curve", y_axis="primary", peaks=None, marker_size_pt=None):
    return {
        "series_id": series_id, "label": series_id, "type": kind, "y_axis": y_axis, "n_points": len(x),
        "x": [float(v) for v in x], "y": [float(v) for v in y], "yerr_low": None, "yerr_high": None, "xerr_low": None,
        "xerr_high": None, "color": "#000000", "line_style": "solid", "line_width_pt": 1.0, "marker": None,
        "marker_filled": None, "marker_size_pt": marker_size_pt, "drawn_as": "line", "connects": None, "connected_by": None,
        "offset": None, "y_true_trace": None, "peaks": peaks, "elution_mode": None, "n_vector_paths": 1,
    }


def truth_panel(panel_id="main", series=(), x=None, y=None, y2=None, rect=(100.0, 100.0, 400.0, 400.0), expected_class="chromatogram", kind="xy"):
    return {
        "panel_id": panel_id, "printed_label": None, "printed_label_bbox_pt": None, "kind": kind, "expected_class": expected_class,
        "plot_rect_pt": list(rect), "inset_of": None, "segment_of": None, "x": x if x is not None else truth_axis(),
        "y": y if y is not None else truth_axis((0.0, 20.0)), "y2": y2, "n_series": sum(1 for s in series if s["type"] != "connecting_line"),
        "series": list(series), "legend": {"location": "none", "framed": False, "entries": [], "bbox_pt": None}, "annotations": [], "guides_x": [],
    }


def truth_case(case_id, panels, family="chromatogram", delivery="raster", dpi=300, label="Fig. 1", expected="chromatogram", acceptable=None):
    return {
        "schema_version": "1.0", "case_id": case_id, "data_status": "synthetic_reference", "seed": 1,
        "attributes": {
            "family": family, "recipe": case_id, "style": {}, "delivery": delivery, "delivery_key": delivery,
            "dpi": dpi, "image_format": "png", "jpeg_quality": None, "skew_deg": None, "scan_params": None,
            "text_layer": "page_only", "page_layout": "single_top", "caption_position": "below",
        },
        "page_number": 1, "n_pages": 1, "page_size_pt": [595.2, 842.4], "page_transform": None, "figure_label": label,
        "caption": "", "caption_bbox_pt": [0, 0, 1, 1], "figure_bbox_pt": [0, 0, 1, 1], "citing_sentences": [],
        "expected_class": expected, "expected_subtype": None, "acceptable_classes": list(acceptable or [expected]), "panels": list(panels),
    }


def write_truth(truth_dir: Path, case: dict) -> None:
    truth_dir.mkdir(parents=True, exist_ok=True)
    (truth_dir / f"{case['case_id']}.json").write_text(json.dumps(case), encoding="utf-8")


# --- Hand-made pipeline outputs (schema of chromfig.export) ------------------------------


def found_axis(orientation, role="primary", scale="linear", ticks=(), title=None, rejected=()):
    """An exported axis; ``ticks`` were used in the fit, ``rejected`` were read but rejected as outliers."""
    return {
        "orientation": orientation, "role": role, "scale": scale, "title_raw": title,
        "ticks": [{"value": float(v), "label_raw": str(v), "used_in_fit": True} for v in ticks]
        + [{"value": float(v), "label_raw": str(v), "used_in_fit": False} for v in rejected],
    }


def found_panel(panel_id="main", rect=(100.0, 100.0, 400.0, 400.0), axes=None, label="chromatogram", series_meta=()):
    return {
        "panel_id": panel_id, "printed_label": None, "plot_rect_px": list(rect), "classification": {"label": label},
        "axes": axes if axes is not None else [found_axis("x"), found_axis("y")], "series": list(series_meta),
    }


def csv_rows(figure_key, panel_id, series_id, series_type, x, y, y_axis="primary", y_unit="u", x_px=None):
    px = np.arange(len(x), dtype=float) if x_px is None else x_px
    return [
        {
            "figure_key": figure_key, "panel_id": panel_id, "series_id": series_id, "series_label": "", "series_type": series_type,
            "y_axis": y_axis, "point_index": i, "x": repr(float(x[i])), "x_unit": "u", "x_quantity": "q", "y": repr(float(y[i])),
            "y_unit": y_unit, "y_quantity": "q", "y_err_low": "", "y_err_high": "", "x_err_low": "", "x_err_high": "",
            "x_px": repr(float(px[i])), "y_px": "0", "point_flags": "", "data_status": "digitized_estimate",
        }
        for i in range(len(x))
    ]


def write_export(pipeline_out, stem, panels, rows, status="digitized", figure_class="chromatogram", number="1", is_scheme=False, key="p001_fig01", reason=""):
    root = Path(pipeline_out) / stem
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": "1.0", "status": status, "status_reason": reason,
        "figure": {"figure_key": key, "page": 1, "figure_label": f"Fig. {number}", "figure_number": number, "is_scheme": is_scheme, "bbox_pt": [0, 0, 500, 500], "rotation_deg": 0},
        "render": {"dpi": 72.0, "origin_pt": [0.0, 0.0], "size_px": [500, 500], "deskew_deg": 0.0},
        "classification": {"label": figure_class},
        "panels": panels,
    }
    (root / "metadata" / f"{key}.json").write_text(json.dumps(meta), encoding="utf-8")
    if rows:
        (root / "data").mkdir(parents=True, exist_ok=True)
        with (root / "data" / f"{key}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


def result_rows(results, level, **match):
    rows = [row for case in results["cases"] for row in case["rows"] if row.get("level") == level]
    return [row for row in rows if all(row.get(key) == value for key, value in match.items())]


def run(tmp_path, cases, exports):
    """Write truth and outputs; ``exports`` is a list of argument tuples for ``write_export``."""
    truth_dir, out = tmp_path / "truth", tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        write_truth(truth_dir, case)
    for export in exports:
        write_export(out, *export[0], **export[1])
    return evaluate_benchmark(out, truth_dir), out


def curve_case(y_found, case_id="c1"):
    """One curve y = 2x on 0..10 (y axis limits 0..20, span 20), found as ``y_found``."""
    x = np.linspace(0.0, 10.0, 401)
    fx = np.linspace(0.0, 10.0, 301)
    panel = truth_panel(series=[truth_series("s1", x, 2.0 * x)])
    case = truth_case(case_id, [panel])
    export = ((case_id, [found_panel()], csv_rows("p001_fig01", "main", "f1", "continuous_curve", fx, y_found(fx))), {})
    return case, export


# --- Curve metrics -----------------------------------------------------------------------


def test_constant_offset_gives_known_rmse_mae_max_and_percent_span(tmp_path):
    case, export = curve_case(lambda x: 2.0 * x + 0.5)
    results, _ = run(tmp_path, [case], [export])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert row["matched"] and row["found_series"] == "f1"
    assert row["y_space"] == "data"
    assert row["rmse_y"] == pytest.approx(0.5, abs=1e-9)
    assert row["mae_y"] == pytest.approx(0.5, abs=1e-9)
    assert row["max_y"] == pytest.approx(0.5, abs=1e-9)
    assert row["rmse_pct_span"] == pytest.approx(2.5, abs=1e-9)  # 0.5 of a span of 20
    assert row["coverage"] == pytest.approx(1.0)


def test_errors_on_half_the_grid_separate_rmse_mae_and_max():
    x = np.linspace(0.0, 1.0, 1001)
    found = np.where(x <= 0.5 + 1e-12, 1.0, 0.0)
    fit = curve_errors(x, np.zeros_like(x), x, found, vector=True)
    assert fit.n_points == 1001
    assert fit.max_abs == pytest.approx(1.0)
    assert fit.mae == pytest.approx(501 / 1001, abs=1e-12)
    assert fit.rmse == pytest.approx(math.sqrt(501 / 1001), abs=1e-12)


def test_log_axis_is_scored_in_decades_with_percent_error(tmp_path):
    x = np.linspace(1.0, 9.0, 321)
    truth_y = 10.0 ** (3.0 + x / 3.0)  # log10 y = 3 + x/3, axis 1e3 .. 1e6 (3 decades)
    delta = 0.01
    panel = truth_panel(series=[truth_series("s1", x, truth_y)], y=truth_axis((1e3, 1e6), scale="log10"))
    case = truth_case("log1", [panel])
    found_y = 10.0 ** (3.0 + x / 3.0 + delta)
    export = (("log1", [found_panel(axes=[found_axis("x"), found_axis("y", scale="log10")])], csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, found_y)), {})
    results, _ = run(tmp_path, [case], [export])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert row["y_space"] == "log10"
    assert row["rmse_y"] == pytest.approx(delta, abs=1e-9)
    assert row["rmse_pct_span"] == pytest.approx(100.0 * delta / 3.0, abs=1e-7)
    assert row["rmse_pct_value"] == pytest.approx(100.0 * (10.0**delta - 1.0), abs=1e-6)
    assert row["max_pct_value"] == pytest.approx(100.0 * (10.0**delta - 1.0), abs=1e-6)


def test_relative_y_axis_is_compared_as_fraction_of_plot_height(tmp_path):
    x = np.linspace(0.0, 10.0, 201)
    panel = truth_panel(series=[truth_series("s1", x, np.full_like(x, 5.0))], y=truth_axis((0.0, 10.0), numeric=False))
    case = truth_case("rel1", [panel])
    found = np.full_like(x, 0.52)  # truth is 5.0 on limits 0..10, i.e. 0.5 of the plot height
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, found, y_unit=RELATIVE_Y_UNIT)
    results, _ = run(tmp_path, [case], [(("rel1", [found_panel(axes=[found_axis("x")])], rows), {"status": "partial"})])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert row["y_space"] == "fraction"
    assert row["rmse_y"] == pytest.approx(0.02, abs=1e-9)
    assert row["rmse_pct_span"] == pytest.approx(2.0, abs=1e-7)


def test_numeric_axis_read_as_relative_is_flagged_and_measured_in_fractions(tmp_path):
    x = np.linspace(0.0, 10.0, 201)
    panel = truth_panel(series=[truth_series("s1", x, np.full_like(x, 5.0))], y=truth_axis((0.0, 10.0)))
    case = truth_case("rel2", [panel])
    found = np.full_like(x, 0.47)
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, found, y_unit=RELATIVE_Y_UNIT)
    results, _ = run(tmp_path, [case], [(("rel2", [found_panel(axes=[found_axis("x")])], rows), {"status": "partial"})])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert row["y_space"] == "fraction"
    assert "y_calibration_lost" in row["notes"]
    assert row["rmse_pct_span"] == pytest.approx(3.0, abs=1e-7)


def test_a_numeric_reading_of_an_axis_without_numbers_is_a_failure_not_a_score(tmp_path):
    x = np.linspace(0.0, 10.0, 201)
    panel = truth_panel(series=[truth_series("s1", x, np.full_like(x, 5.0))], y=truth_axis((0.0, 10.0), numeric=False))
    case = truth_case("inv", [panel])
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, np.full_like(x, 123.0))
    results, _ = run(tmp_path, [case], [(("inv", [found_panel()], rows), {})])
    assert result_rows(results, "axis", axis="y")[0]["invented_calibration"] is True
    missed = result_rows(results, "series", truth_series="s1")[0]
    assert not missed["matched"] and "cannot be compared" in missed["reason"]
    stats = results["aggregates"]["overall"]["metrics"]["curve_rmse_pct_span"]
    assert stats["n"] == 1 and stats["n_failed"] == 1 and math.isinf(stats["median"])


def test_truth_polyline_with_two_vertices_is_scored_along_its_whole_length():
    # A fitted line is drawn from two vertices; a found line equal to it except for a mid-point
    # bump would be scored as perfect if only the two vertices served as the grid.
    tx, ty = np.array([0.0, 10.0]), np.array([0.0, 10.0])
    fx = np.linspace(0.0, 10.0, 1001)
    fy = fx + np.where(np.abs(fx - 5.0) < 2.0, 1.0, 0.0)
    fit = curve_errors(tx, ty, fx, fy, vector=True)
    assert fit.n_points >= 201
    assert fit.max_abs == pytest.approx(1.0)
    assert fit.mae == pytest.approx(0.4, abs=0.02)


def test_gap_in_raster_trace_is_not_interpolated_and_reduces_coverage():
    x = np.linspace(0.0, 100.0, 1001)
    truth = 100.0 * np.exp(-0.5 * ((x - 50.0) / 4.0) ** 2)  # a peak hidden in the gap of the found trace
    keep = (x <= 40.0) | (x >= 60.0)
    found_x, found_y = x[keep], truth[keep]
    fit = curve_errors(x, truth, found_x, found_y, found_px=found_x * 10.0)
    assert fit is not None
    assert fit.max_abs == pytest.approx(0.0, abs=1e-9)
    assert fit.coverage == pytest.approx(keep.mean(), abs=2 / 1001)
    # With no pixel information, the same gap shows in x relative to the median step.
    fit_no_px = curve_errors(x, truth, found_x, found_y)
    assert fit_no_px.max_abs == pytest.approx(0.0, abs=1e-9)
    # Vector paths are drawn between their vertices, so the same points are interpolated.
    fit_vector = curve_errors(x, truth, found_x, found_y, vector=True)
    assert fit_vector.max_abs > 50.0
    assert fit_vector.coverage == pytest.approx(1.0)


def test_partial_coverage_is_reported_on_the_truth_grid(tmp_path):
    x = np.linspace(0.0, 10.0, 401)
    panel = truth_panel(series=[truth_series("s1", x, 2.0 * x)])
    case = truth_case("cov", [panel])
    fx = np.linspace(2.0, 4.0, 81)
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", fx, 2.0 * fx)
    results, _ = run(tmp_path, [case], [(("cov", [found_panel()], rows), {})])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert row["coverage"] == pytest.approx(81 / 401, abs=1e-9)
    assert row["rmse_y"] == pytest.approx(0.0, abs=1e-9)


# --- Series pairing ------------------------------------------------------------------------


def test_curves_are_paired_by_distance_not_by_order(tmp_path):
    x = np.linspace(0.0, 10.0, 201)
    panel = truth_panel(series=[truth_series("low", x, np.full_like(x, 1.0)), truth_series("high", x, np.full_like(x, 5.0))], y=truth_axis((0.0, 10.0)))
    case = truth_case("pair", [panel])
    rows = csv_rows("p001_fig01", "main", "a", "continuous_curve", x, np.full_like(x, 5.1)) + csv_rows("p001_fig01", "main", "b", "continuous_curve", x, np.full_like(x, 1.1))
    results, _ = run(tmp_path, [case], [(("pair", [found_panel()], rows), {})])
    assert result_rows(results, "series", truth_series="low")[0]["found_series"] == "b"
    assert result_rows(results, "series", truth_series="high")[0]["found_series"] == "a"
    assert result_rows(results, "series", truth_series="low")[0]["rmse_y"] == pytest.approx(0.1, abs=1e-9)


def test_a_full_curve_is_preferred_to_an_exact_fragment(tmp_path):
    x = np.linspace(0.0, 10.0, 401)
    panel = truth_panel(series=[truth_series("s1", x, 2.0 * x)])
    case = truth_case("frag", [panel])
    fragment_x = x[(x >= 1.0) & (x <= 1.5)]
    rows = csv_rows("p001_fig01", "main", "fragment", "continuous_curve", fragment_x, 2.0 * fragment_x) + csv_rows("p001_fig01", "main", "whole", "continuous_curve", x, 2.0 * x + 0.1)
    results, _ = run(tmp_path, [case], [(("frag", [found_panel()], rows), {})])
    assert result_rows(results, "series", truth_series="s1")[0]["found_series"] == "whole"
    extras = result_rows(results, "series", found_series="fragment")
    assert extras and extras[0]["reason"] == "no truth counterpart"


def test_missing_and_extra_series_are_counted(tmp_path):
    x = np.linspace(0.0, 10.0, 201)
    panel = truth_panel(series=[truth_series("s1", x, 2.0 * x), truth_series("s2", x, 10.0 + x)])
    case = truth_case("count", [panel])
    results, _ = run(tmp_path, [case], [(("count", [found_panel()], csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, 2.0 * x + 0.05)), {})])
    case_row = result_rows(results, "case")[0]
    assert case_row["n_series_true"] == 2 and case_row["n_series_found"] == 1 and case_row["series_count_correct"] is False
    missing = result_rows(results, "series", truth_series="s2")[0]
    assert not missing["matched"]
    stats = results["aggregates"]["overall"]["metrics"]["curve_rmse_pct_span"]
    assert stats["n"] == 2 and stats["n_failed"] == 1 and math.isinf(stats["worst"])
    assert stats["worst_ref"] == "count/main/s2"
    assert stats["worst_finite"] == pytest.approx(0.25, abs=1e-6)  # 0.05 of a span of 20


def test_connecting_lines_are_not_series_on_either_side(tmp_path):
    x = np.linspace(1.0, 9.0, 9)
    y = 2.0 * x
    panel = truth_panel(series=[truth_series("m", x, y, kind="measured_marker", marker_size_pt=5.0), truth_series("m_line", x, y, kind="connecting_line")])
    case = truth_case("conn", [panel])
    rows = csv_rows("p001_fig01", "main", "f1", "measured_marker", x, y) + csv_rows("p001_fig01", "main", "f2", "connecting_line", x, y)
    results, _ = run(tmp_path, [case], [(("conn", [found_panel()], rows), {})])
    case_row = result_rows(results, "case")[0]
    assert case_row["n_series_true"] == 1 and case_row["n_series_found"] == 1 and case_row["series_count_correct"] is True
    assert len(result_rows(results, "series")) == 1


# --- Peaks -------------------------------------------------------------------------------


def test_apex_position_and_height_errors_have_known_values(tmp_path):
    x = np.linspace(0.0, 10.0, 801)  # step 0.0125
    gauss = np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
    panel = truth_panel(series=[truth_series("s1", x, gauss, peaks=[{"mu": 5.0, "sigma": 0.5, "tau": 0.0, "height": 1.0}])], y=truth_axis((0.0, 2.0)))
    case = truth_case("peak", [panel])
    dx, dy = 0.05, 0.02
    found = (1.0 + dy) * np.exp(-0.5 * ((x - 5.0 - dx) / 0.5) ** 2)
    results, _ = run(tmp_path, [case], [(("peak", [found_panel()], csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, found)), {})])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert (row["apex_true"], row["apex_found"], row["apex_matched"]) == (1, 1, 1)
    assert row["apex_x_err_median"] == pytest.approx(dx, abs=1e-9)
    assert row["apex_x_err_pct_span_median"] == pytest.approx(100.0 * dx / 10.0, abs=1e-7)
    assert row["apex_h_err_median"] == pytest.approx(dy, abs=1e-9)
    assert row["apex_h_err_pct_span_median"] == pytest.approx(100.0 * dy / 2.0, abs=1e-7)
    metrics = results["aggregates"]["overall"]["metrics"]
    assert metrics["apex_x_err_pct_span"]["median"] == pytest.approx(0.5, abs=1e-7)
    assert metrics["apex_height_err_pct_span"]["median"] == pytest.approx(1.0, abs=1e-7)


def test_missing_peak_lowers_apex_recall():
    x = np.linspace(0.0, 10.0, 801)
    two_peaks = np.exp(-0.5 * ((x - 3.0) / 0.3) ** 2) + np.exp(-0.5 * ((x - 7.0) / 0.3) ** 2)
    one_peak = np.exp(-0.5 * ((x - 3.0) / 0.3) ** 2)
    row = apex_errors(x, two_peaks, x, one_peak, 10.0, 2.0)
    assert (row["apex_true"], row["apex_found"], row["apex_matched"]) == (2, 1, 1)
    assert row["apex_recall"] == pytest.approx(0.5)
    assert row["apex_precision"] == pytest.approx(1.0)


def test_apex_farther_than_tolerance_does_not_match():
    x = np.linspace(0.0, 10.0, 801)
    truth = np.exp(-0.5 * ((x - 3.0) / 0.3) ** 2)
    found = np.exp(-0.5 * ((x - 4.0) / 0.3) ** 2)  # 10% of the span away; the tolerance is 2%
    row = apex_errors(x, truth, x, found, 10.0, 2.0)
    assert row["apex_matched"] == 0 and "apex_x_err_median" not in row


# --- Markers -----------------------------------------------------------------------------

SCALES = PanelScales(AxisMap("data", 0.0, 10.0), {"primary": AxisMap("data", 0.0, 100.0)}, 300.0, 300.0)


def test_marker_position_errors_have_known_values():
    x = np.array([1.0, 3.0, 5.0, 7.0])
    y = np.array([10.0, 20.0, 30.0, 40.0])
    row = marker_errors(x, y, x + 0.1, y + 1.0, SCALES, 100.0, False, 5.0)  # 3 pt and 3 pt: 4.24 pt, within 5 pt
    assert (row["marker_true"], row["marker_found"], row["marker_matched"]) == (4, 4, 4)
    assert row["marker_recall"] == 1.0 and row["marker_precision"] == 1.0
    assert row["marker_x_err_median"] == pytest.approx(0.1, abs=1e-9)
    assert row["marker_y_err_max"] == pytest.approx(1.0, abs=1e-9)
    assert row["marker_pos_err_pct_span_median"] == pytest.approx(100.0 * math.hypot(0.01, 0.01), abs=1e-7)


def test_marker_recall_and_precision_with_a_miss_and_false_positives():
    x, y = np.array([1.0, 3.0, 5.0, 7.0]), np.array([10.0, 20.0, 30.0, 40.0])
    fx = np.array([1.0, 3.0, 5.0, 9.5, 2.0])
    fy = np.array([10.0, 20.0, 30.0, 90.0, 70.0])
    row = marker_errors(x, y, fx, fy, SCALES, 100.0, False, 5.0)
    assert row["marker_recall"] == pytest.approx(3 / 4)
    assert row["marker_precision"] == pytest.approx(3 / 5)


def test_marker_beyond_one_diameter_is_not_recovered():
    x, y = np.array([5.0]), np.array([50.0])
    row = marker_errors(x, y, x + 0.2, y, SCALES, 100.0, False, 5.0)  # 6 pt away; radius is 5 pt
    assert row["marker_matched"] == 0 and row["marker_recall"] == 0.0


def test_marker_percent_error_on_a_log_axis():
    scales = PanelScales(AxisMap("data", 0.0, 10.0), {"primary": AxisMap("log10", 1e3, 1e6)}, 300.0, 300.0)
    x, y = np.array([2.0, 4.0]), np.array([3.0, 4.0])  # log10 M values
    row = marker_errors(x, y, x, y + 0.02, scales, 3.0, True, 5.0)
    assert row["marker_y_err_median"] == pytest.approx(0.02, abs=1e-9)
    assert row["marker_y_err_pct_value_median"] == pytest.approx(100.0 * (10.0**0.02 - 1.0), abs=1e-6)


def test_vertical_marker_series_sharing_y_levels_are_paired_by_their_positions(tmp_path):
    levels = np.array([1050.0, 3250.0, 11300.0, 34800.0, 275000.0])
    critical_x = np.array([3.30, 3.305, 3.31, 3.315, 3.32])  # vertical: x is nearly constant
    sec_x = np.array([3.1, 2.9, 2.7, 2.5, 2.2])
    panel = truth_panel(
        series=[truth_series("critical", critical_x, levels, kind="measured_marker", marker_size_pt=5.0), truth_series("sec", sec_x, levels * 1.02, kind="measured_marker", marker_size_pt=5.0)],
        x=truth_axis((2.0, 6.0)),
        y=truth_axis((500.0, 500000.0), scale="log10"),
        expected_class="critical_diagram",
    )
    case = truth_case("cd", [panel], family="critical_diagram", expected="critical_diagram")
    # Each digitized series sits exactly on the y levels of the other truth series, so y distance
    # alone would swap them; only the x positions tell them apart.
    rows = csv_rows("p001_fig01", "main", "found_crit", "measured_marker", critical_x + 0.002, levels * 1.02) + csv_rows("p001_fig01", "main", "found_sec", "measured_marker", sec_x + 0.004, levels)
    axes = [found_axis("x"), found_axis("y", scale="log10")]
    results, _ = run(tmp_path, [case], [(("cd", [found_panel(axes=axes, label="critical_diagram")], rows), {"figure_class": "critical_diagram"})])
    critical = result_rows(results, "series", truth_series="critical")[0]
    assert critical["found_series"] == "found_crit" and critical["marker_recall"] == 1.0
    sec = result_rows(results, "series", truth_series="sec")[0]
    assert sec["found_series"] == "found_sec" and sec["marker_precision"] == 1.0
    assert sec["marker_x_err_max"] == pytest.approx(0.004, abs=1e-9)
    assert critical["marker_y_err_max"] == pytest.approx(math.log10(1.02), abs=1e-9)
    assert critical["marker_y_err_pct_value_max"] == pytest.approx(2.0, abs=1e-9)


# --- Axes, panels and classification --------------------------------------------------------


def test_tick_values_recall_precision_and_scale_are_scored(tmp_path):
    x = np.linspace(0.0, 10.0, 101)
    ticks = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    y_axis = truth_axis((100.0, 100000.0), scale="log10", ticks=[1e2, 1e3, 1e4, 1e5], labels=["10^2", "10^3", "10^4", "10^5"])
    panel = truth_panel(series=[truth_series("s1", x, 1e3 * (1.0 + x))], x=truth_axis(ticks=ticks), y=y_axis, expected_class="critical_diagram")
    case = truth_case("tk", [panel], expected="critical_diagram")
    misread = [0.0, 2.0, 9.0, 6.0, 8.0, 10.0]  # 4.0 read as 9.0
    axes = [found_axis("x", ticks=misread), found_axis("y", scale="linear", ticks=[1e2, 1e3, 1e4, 1e5])]
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, 1e3 * (1.0 + x))
    results, _ = run(tmp_path, [case], [(("tk", [found_panel(axes=axes, label="critical_diagram")], rows), {"figure_class": "critical_diagram"})])
    x_row = result_rows(results, "axis", axis="x")[0]
    assert (x_row["ticks_true"], x_row["ticks_read"], x_row["ticks_used"], x_row["ticks_correct"]) == (6, 6, 6, 5)
    assert x_row["tick_recall"] == pytest.approx(5 / 6) and x_row["tick_precision"] == pytest.approx(5 / 6) and x_row["tick_values_correct"] is False
    y_row = result_rows(results, "axis", axis="y")[0]
    assert y_row["tick_recall"] == 1.0 and y_row["tick_values_correct"] is True
    assert y_row["scale_correct"] is False and y_row["scale_true"] == "log10" and y_row["scale_found"] == "linear"
    assert x_row["scale_correct"] is True


def test_values_rejected_by_the_fit_do_not_count_against_tick_precision(tmp_path):
    x = np.linspace(0.0, 10.0, 21)
    ticks = [0.0, 5.0, 10.0]
    panel = truth_panel(series=[truth_series("s1", x, x)], x=truth_axis(ticks=ticks), y=truth_axis((0.0, 10.0), ticks=ticks))
    case = truth_case("rej", [panel])
    # x: a correct reading of 10 was not used and OCR junk was rejected. y: a wrong value was used in the fit.
    axes = [found_axis("x", ticks=[0.0, 5.0], rejected=[7.0, 10.0]), found_axis("y", ticks=[0.0, 5.0, 7.0])]
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, x)
    results, _ = run(tmp_path, [case], [(("rej", [found_panel(axes=axes)], rows), {})])
    x_row = result_rows(results, "axis", axis="x")[0]
    assert (x_row["ticks_read"], x_row["ticks_used"], x_row["ticks_correct"]) == (4, 2, 3)
    assert x_row["tick_recall"] == 1.0 and x_row["tick_precision"] == 1.0 and x_row["tick_values_correct"] is True
    y_row = result_rows(results, "axis", axis="y")[0]
    assert y_row["tick_precision"] == pytest.approx(2 / 3) and y_row["tick_recall"] == pytest.approx(2 / 3) and y_row["tick_values_correct"] is False


def test_unlabelled_and_shared_axes_do_not_expect_printed_ticks(tmp_path):
    x = np.linspace(0.0, 10.0, 51)
    shared_x = truth_axis(numeric=False, ticks=[0.0, 5.0, 10.0], labels=["", "", ""], shared_from="b")
    panels = [
        truth_panel("a", series=[truth_series("s", x, x)], x=shared_x, rect=(100.0, 100.0, 400.0, 240.0)),
        truth_panel("b", series=[truth_series("s", x, x)], x=truth_axis(ticks=[0.0, 5.0, 10.0]), rect=(100.0, 260.0, 400.0, 400.0)),
    ]
    case = truth_case("sh", panels)
    found_a = found_panel("a", rect=(100.0, 100.0, 400.0, 240.0), axes=[found_axis("x"), found_axis("y")])
    found_b = found_panel("b", rect=(100.0, 260.0, 400.0, 400.0), axes=[found_axis("x", ticks=[0.0, 5.0, 10.0]), found_axis("y")])
    rows = csv_rows("p001_fig01", "a", "f1", "continuous_curve", x, x) + csv_rows("p001_fig01", "b", "f1", "continuous_curve", x, x)
    results, _ = run(tmp_path, [case], [(("sh", [found_a, found_b], rows), {})])
    a_rows = result_rows(results, "axis", axis="x", truth_panel="a")[0]
    assert "tick_recall" not in a_rows
    assert a_rows["scale_correct"] is True  # the shared axis still has a printed scale
    assert result_rows(results, "series", truth_panel="a")[0]["rmse_y"] == pytest.approx(0.0, abs=1e-9)
    assert results["aggregates"]["overall"]["metrics"]["tick_recall"]["n"] == 1


def test_missing_secondary_axis_counts_against_scale_and_ticks(tmp_path):
    x = np.linspace(0.0, 10.0, 51)
    y2 = truth_axis((0.0, 100.0), ticks=[0.0, 50.0, 100.0])
    panel = truth_panel(series=[truth_series("s1", x, 2.0 * x), truth_series("s2", x, 10.0 * x, y_axis="secondary")], y2=y2)
    case = truth_case("sec", [panel])
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", x, 2.0 * x)
    results, _ = run(tmp_path, [case], [(("sec", [found_panel()], rows), {})])
    y2_row = result_rows(results, "axis", axis="y2")[0]
    assert y2_row["scale_correct"] is False and y2_row["tick_recall"] == 0.0
    assert not result_rows(results, "series", truth_series="s2")[0]["matched"]


def test_secondary_axis_series_are_scored_on_their_own_axis(tmp_path):
    x = np.linspace(0.0, 10.0, 51)
    y2 = truth_axis((1e3, 1e6), scale="log10", ticks=[1e3, 1e4, 1e5, 1e6], labels=["1000", "10000", "100000", "1000000"])
    panel = truth_panel(series=[truth_series("s1", x, 2.0 * x), truth_series("s2", x, 10.0 ** (3.0 + x / 5.0), y_axis="secondary")], y2=y2)
    case = truth_case("sec2", [panel])
    axes = [found_axis("x"), found_axis("y"), found_axis("y", role="secondary", scale="log10", ticks=[1e3, 1e4, 1e5, 1e6])]
    rows = csv_rows("p001_fig01", "main", "a", "continuous_curve", x, 2.0 * x + 1.0) + csv_rows("p001_fig01", "main", "b", "continuous_curve", x, 10.0 ** (3.0 + x / 5.0 + 0.03), y_axis="secondary")
    results, _ = run(tmp_path, [case], [(("sec2", [found_panel(axes=axes)], rows), {})])
    s2 = result_rows(results, "series", truth_series="s2")[0]
    assert s2["found_series"] == "b" and s2["role_match"] is True and s2["y_space"] == "log10"
    assert s2["rmse_y"] == pytest.approx(0.03, abs=1e-9)
    assert result_rows(results, "series", truth_series="s1")[0]["rmse_y"] == pytest.approx(1.0, abs=1e-9)
    assert result_rows(results, "axis", axis="y2")[0]["tick_values_correct"] is True


def test_panels_are_paired_by_position_on_the_page(tmp_path):
    x = np.linspace(0.0, 10.0, 51)
    left = truth_panel("A", series=[truth_series("s", x, 2.0 * x)], rect=(50.0, 100.0, 250.0, 300.0))
    right = truth_panel("B", series=[truth_series("s", x, 20.0 - 2.0 * x)], rect=(300.0, 100.0, 500.0, 300.0))
    case = truth_case("two", [left, right])
    # The found panels are listed right-first, under different names; geometry must decide.
    found_right = found_panel("p2", rect=(300.0, 100.0, 500.0, 300.0))
    found_left = found_panel("p1", rect=(50.0, 100.0, 250.0, 300.0))
    rows = csv_rows("p001_fig01", "p1", "f", "continuous_curve", x, 2.0 * x + 0.1) + csv_rows("p001_fig01", "p2", "f", "continuous_curve", x, 20.0 - 2.0 * x - 0.3)
    results, _ = run(tmp_path, [case], [(("two", [found_right, found_left], rows), {})])
    assert result_rows(results, "panel", truth_panel="A")[0]["found_panel"] == "p1"
    assert result_rows(results, "panel", truth_panel="B")[0]["found_panel"] == "p2"
    assert result_rows(results, "series", truth_panel="A")[0]["rmse_y"] == pytest.approx(0.1, abs=1e-9)
    assert result_rows(results, "series", truth_panel="B")[0]["rmse_y"] == pytest.approx(0.3, abs=1e-9)
    assert result_rows(results, "case")[0]["panel_count_correct"] is True


def test_extra_and_missing_panels_are_counted(tmp_path):
    x = np.linspace(0.0, 10.0, 51)
    a = truth_panel("A", series=[truth_series("s", x, x)], rect=(50.0, 100.0, 250.0, 300.0))
    b = truth_panel("B", series=[truth_series("s", x, x)], rect=(300.0, 100.0, 500.0, 300.0))
    case = truth_case("miss", [a, b])
    found = found_panel("A", rect=(50.0, 100.0, 250.0, 300.0))
    rows = csv_rows("p001_fig01", "A", "f", "continuous_curve", x, x)
    results, _ = run(tmp_path, [case], [(("miss", [found], rows), {})])
    case_row = result_rows(results, "case")[0]
    assert case_row["n_panels_true"] == 2 and case_row["n_panels_found"] == 1 and case_row["panel_count_correct"] is False
    assert not result_rows(results, "panel", truth_panel="B")[0]["matched"]
    assert not result_rows(results, "series", truth_panel="B")[0]["matched"]


def test_classification_uses_acceptable_classes_for_figures_and_exact_class_for_panels(tmp_path):
    x = np.linspace(0.0, 10.0, 51)
    panel = truth_panel(series=[truth_series("s", x, x)], expected_class="other")
    accepted = truth_case("ok", [panel], family="calibration", expected="other", acceptable=["other", "uncertain"])
    wrong = truth_case("bad", [truth_panel(series=[truth_series("s", x, x)], expected_class="other")], family="calibration", expected="other", acceptable=["other"])
    rows = csv_rows("p001_fig01", "main", "f", "continuous_curve", x, x)
    results, _ = run(
        tmp_path,
        [accepted, wrong],
        [
            (("ok", [found_panel(label="other")], rows), {"figure_class": "uncertain"}),
            (("bad", [found_panel(label="critical_diagram")], rows), {"figure_class": "critical_diagram"}),
        ],
    )
    assert result_rows(results, "case", case_id="ok")[0]["class_correct"] is True
    assert result_rows(results, "case", case_id="bad")[0]["class_correct"] is False
    assert result_rows(results, "panel", case_id="bad")[0]["class_correct"] is False


# --- Failures are never dropped ---------------------------------------------------------------


def _perfect_case(case_id, delivery="raster", dpi=300, family="chromatogram"):
    x = np.linspace(0.0, 10.0, 101)
    panel = truth_panel(series=[truth_series("s", x, 2.0 * x)])
    return truth_case(case_id, [panel], delivery=delivery, dpi=dpi, family=family), x


def test_missing_and_failed_cases_count_as_failures_in_every_aggregate(tmp_path):
    ok, x = _perfect_case("ok", delivery="vector", dpi=None, family="chromatogram")
    missing, _ = _perfect_case("missing", delivery="raster", dpi=300, family="critical_diagram")
    failed, _ = _perfect_case("failed", delivery="raster", dpi=300, family="critical_diagram")
    results, out = run(
        tmp_path,
        [ok, missing, failed],
        [
            (("ok", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x)), {}),
            (("failed", [], []), {"status": "failed", "reason": "x axis calibration failed"}),
        ],
    )
    assert results["n_cases"] == 3 and results["n_failed"] == 2
    overall = results["aggregates"]["overall"]
    assert overall["n_cases"] == 3 and overall["n_failed_cases"] == 2
    rmse = overall["metrics"]["curve_rmse_pct_span"]
    assert rmse["n"] == 3 and rmse["n_failed"] == 2
    assert math.isinf(rmse["median"]) and math.isinf(rmse["worst"])
    assert rmse["worst_finite"] == pytest.approx(0.0)
    assert overall["metrics"]["case_not_refused"]["mean"] == pytest.approx(1 / 3)  # called case_ok before
    assert overall["metrics"]["case_strict_ok"]["mean"] == pytest.approx(1 / 3)
    assert overall["n_not_refused"] == 1 and overall["n_strict_ok"] == 1

    raster = results["aggregates"]["by_delivery"]["raster"]
    assert raster["n_cases"] == 2 and raster["n_failed_cases"] == 2
    assert results["aggregates"]["by_dpi"]["300"]["n_cases"] == 2
    assert results["aggregates"]["by_dpi"]["none (vector)"]["n_failed_cases"] == 0
    assert results["aggregates"]["by_family"]["critical_diagram"]["metrics"]["curve_rmse_pct_span"]["n_failed"] == 2

    with (out / "benchmark_results.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    case_rows = [r for r in table if r["level"] == "case"]
    assert {r["case_id"]: r["failed"] for r in case_rows} == {"ok": "0", "missing": "1", "failed": "1"}
    assert {r["case_id"]: r["outcome"] for r in case_rows}["missing"] == "missing"
    assert {r["case_id"]: r["outcome"] for r in case_rows}["failed"] == "failed"
    report = (out / "benchmark_report.md").read_text(encoding="utf-8")
    assert "x axis calibration failed" in report and "no pipeline output" in report


def test_median_stays_finite_when_only_a_minority_failed(tmp_path):
    good, x = _perfect_case("good1")
    good2, _ = _perfect_case("good2")
    bad, _ = _perfect_case("bad")
    results, _ = run(
        tmp_path,
        [good, good2, bad],
        [
            (("good1", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x + 0.2)), {}),
            (("good2", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x + 0.4)), {}),
        ],
    )
    rmse = results["aggregates"]["overall"]["metrics"]["curve_rmse_pct_span"]
    assert rmse["n"] == 3 and rmse["n_failed"] == 1
    assert rmse["median"] == pytest.approx(2.0, abs=1e-6)  # of 1%, 2% and a failure counted as infinite
    assert math.isinf(rmse["worst"]) and rmse["worst_ref"] == "bad/main/s"


def test_a_missing_curve_on_a_log_axis_also_fails_the_percent_error_metric(tmp_path):
    x = np.linspace(1.0, 9.0, 41)
    panel = truth_panel(series=[truth_series("s1", x, 10.0 ** (3.0 + x / 3.0))], y=truth_axis((1e3, 1e6), scale="log10"))
    case = truth_case("logmiss", [panel])
    results, _ = run(tmp_path, [case], [(("logmiss", [found_panel(axes=[found_axis("x"), found_axis("y", scale="log10")])], []), {})])
    stats = results["aggregates"]["overall"]["metrics"]["curve_rmse_pct_value"]
    assert stats["n"] == 1 and stats["n_failed"] == 1 and math.isinf(stats["worst"])


def test_rejected_figure_with_real_plot_is_a_failure(tmp_path):
    case, x = _perfect_case("rej")
    results, _ = run(tmp_path, [case], [(("rej", [], []), {"status": "unsupported", "reason": "plot type outside scope"})])
    assert results["n_failed"] == 1
    assert results["cases"][0]["outcome"] == "rejected"
    assert results["aggregates"]["overall"]["metrics"]["curve_rmse_pct_span"]["n_failed"] == 1


def test_negative_controls_pass_when_rejected_and_fail_when_digitized(tmp_path):
    scheme_ok = truth_case("scheme_ok", [], family="negative_control", expected="other", acceptable=["other"], label="Scheme 1")
    scheme_bad = truth_case("scheme_bad", [], family="negative_control", expected="other", acceptable=["other"], label="Scheme 1")
    x = np.linspace(0.0, 1.0, 11)
    results, _ = run(
        tmp_path,
        [scheme_ok, scheme_bad],
        [
            (("scheme_ok", [], []), {"status": "unsupported", "figure_class": "other", "number": "1", "is_scheme": True}),
            (("scheme_bad", [found_panel(label="other")], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, x)), {"status": "digitized", "figure_class": "other", "number": "1", "is_scheme": True}),
        ],
    )
    assert result_rows(results, "case", case_id="scheme_ok")[0]["failed"] is False
    assert result_rows(results, "case", case_id="scheme_bad")[0]["outcome"] == "negative_control_failed"


def test_rejecting_a_negative_control_is_correct_even_with_an_unacceptable_class(tmp_path):
    scheme = truth_case("scheme", [], family="negative_control", expected="other", acceptable=["other"], label="Scheme 1")
    results, _ = run(tmp_path, [scheme], [(("scheme", [], []), {"status": "unsupported", "figure_class": "uncertain", "number": "1", "is_scheme": True})])
    row = result_rows(results, "case", case_id="scheme")[0]
    assert row["failed"] is False and row["class_correct"] is False


def test_negative_control_with_axes_is_scored_on_class_not_series(tmp_path):
    x = np.linspace(1.0, 6.0, 6)
    bar_series = truth_series("s1", x, x * 10.0, kind="other_line")
    bar = truth_panel(series=[bar_series], expected_class="other", kind="bar", x=truth_axis(numeric=False), y=truth_axis((0.0, 100.0)))
    good = truth_case("bar_ok", [bar], family="negative_control", expected="other", acceptable=["other"])
    wrong = truth_case("bar_bad", [bar], family="negative_control", expected="other", acceptable=["other"])
    results, _ = run(
        tmp_path,
        [good, wrong],
        [
            (("bar_ok", [], []), {"status": "unsupported", "figure_class": "other"}),
            (("bar_bad", [found_panel(label="chromatogram")], []), {"status": "partial", "figure_class": "chromatogram"}),
        ],
    )
    assert result_rows(results, "case", case_id="bar_ok")[0]["failed"] is False
    assert result_rows(results, "case", case_id="bar_bad")[0]["failed"] is True
    assert "curve_rmse_pct_span" not in results["aggregates"]["overall"]["metrics"]


def test_run_benchmark_generates_runs_and_reports_under_one_folder(tmp_path, monkeypatch):
    case, x = _perfect_case("gen")
    root = tmp_path / "bench"

    def fake_generate(out_dir, seed, subset):
        assert (seed, subset) == (7, "smoke")
        write_truth(Path(out_dir) / "truth", case)
        (Path(out_dir) / "pdfs").mkdir(parents=True)
        (Path(out_dir) / "pdfs" / "gen.pdf").write_bytes(b"x")

    def fake_process_paths(paths, out_dir, cfg=None, workers=1):
        write_export(out_dir, "gen", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x))

    monkeypatch.setattr(ev, "generate_benchmark", fake_generate)
    monkeypatch.setattr(pipeline_module, "process_paths", fake_process_paths)
    results = ev.run_benchmark(root, subset="smoke", seed=7)
    assert results["n_failed"] == 0
    assert (root / "benchmark_results.csv").is_file() and (root / "benchmark_report.md").is_file()
    assert (root / "pipeline" / "gen" / "metadata").is_dir()


def test_run_census_uses_the_gold_folder_and_the_requested_split(tmp_path, monkeypatch):
    seen = {}

    def fake_evaluate(pipeline_out, census_files, split_file, split, **kwargs):
        seen.update(pipeline_out=pipeline_out, census_files=list(census_files), split_file=split_file, split=split, report_dir=kwargs.get("report_dir"))
        return {}

    monkeypatch.setattr(ev, "evaluate_census", fake_evaluate)
    ev.run_census(tmp_path, split="dev")
    assert seen["split"] == "dev" and seen["report_dir"] == tmp_path
    assert Path(seen["split_file"]).name == "split.json"
    names = [Path(p).name for p in seen["census_files"]]
    assert names and all(n.startswith("census_") for n in names) and names == sorted(names)


def test_outputs_are_identical_between_runs(tmp_path):
    case, x = _perfect_case("det")
    truth_dir, out = tmp_path / "truth", tmp_path / "out"
    write_truth(truth_dir, case)
    write_export(out, "det", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x + 0.1))
    evaluate_benchmark(out, truth_dir)
    first = (out / "benchmark_results.csv").read_bytes(), (out / "benchmark_report.md").read_bytes()
    evaluate_benchmark(out, truth_dir)
    assert first == ((out / "benchmark_results.csv").read_bytes(), (out / "benchmark_report.md").read_bytes())


def test_pipeline_run_writes_outputs_and_records_missing_pdfs(tmp_path, monkeypatch):
    case, x = _perfect_case("present")
    absent, _ = _perfect_case("absent")
    truth_dir, out, pdf_dir = tmp_path / "truth", tmp_path / "out", tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "present.pdf").write_bytes(b"not read by the stub")
    write_truth(truth_dir, case)
    write_truth(truth_dir, absent)
    calls = []

    def fake_process_paths(paths, out_dir, cfg=None, workers=1):
        calls.append(([Path(p).name for p in paths], workers))
        write_export(out_dir, "present", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x))
        return {}

    monkeypatch.setattr(pipeline_module, "process_paths", fake_process_paths)
    results = evaluate_benchmark(out, truth_dir, pdf_dir=pdf_dir, workers=2)
    assert calls == [(["present.pdf"], 2)]
    outcomes = {c["case_id"]: c for c in results["cases"]}
    assert outcomes["present"]["failed"] is False
    assert outcomes["absent"]["failed"] is True and outcomes["absent"]["reason"] == "PDF not found"


def test_a_crashed_pipeline_run_is_reported_for_every_pdf(tmp_path, monkeypatch):
    case, _ = _perfect_case("crash")
    truth_dir, pdf_dir = tmp_path / "truth", tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "crash.pdf").write_bytes(b"x")
    write_truth(truth_dir, case)

    def boom(paths, out_dir, cfg=None, workers=1):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pipeline_module, "process_paths", boom)
    results = evaluate_benchmark(tmp_path / "out", truth_dir, pdf_dir=pdf_dir)
    assert results["cases"][0]["failed"] is True
    assert "disk full" in results["cases"][0]["reason"]


# --- Census ------------------------------------------------------------------------------


def census_panel(panel_id="main", klass="chromatogram", x_label="Volume (mL)", y_label="RI signal", x_ticks=(), y_ticks=(), x_scale="linear", y_scale="none", secondary_label=None, secondary_ticks=()):
    return {
        "panel_id": panel_id, "class": klass, "subtype": None, "x_label": x_label, "y_label": y_label, "x_tick_labels": list(x_ticks),
        "y_tick_labels": list(y_ticks), "x_scale": x_scale, "y_scale": y_scale, "y_has_numeric_ticks": y_scale != "none",
        "secondary_y_label": secondary_label, "secondary_y_tick_labels": list(secondary_ticks), "n_series": 1, "series": [], "difficulties": [],
        "error_bars": False, "inset": False, "notes": "", "x_range_note": "",
    }


def reference(panel_id, axis, values, unit="mL", correspondence="explicit", source="Table 1", note="", series=None):
    return {"panel_id": panel_id, "series": series, "axis": axis, "values": list(values), "unit": unit, "source": source, "correspondence": correspondence, "note": note}


def census_figure(figure_id, panels, references=(), page=1):
    return {"figure_id": figure_id, "page": page, "n_panels": len(panels), "storage": "vector", "digitization_feasibility": "good", "panels": list(panels), "reference_values": list(references)}


def write_census(tmp_path, entries, dev=("[1] paper one.pdf",), holdout=("[2] secret.pdf",)):
    census = tmp_path / "census_x.json"
    census.write_text(json.dumps(entries), encoding="utf-8")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": list(dev), "holdout": list(holdout)}), encoding="utf-8")
    return census, split


def test_census_uses_only_the_requested_split_and_never_reads_other_entries(tmp_path):
    # The holdout entry has no "figures" key: reading it would raise.
    entries = [
        {"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [census_panel()])]},
        {"pdf": "[2] secret.pdf", "corpus": "test"},
    ]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    write_export(out, "[1] paper one", [found_panel()], [])
    write_export(out, "[2] secret", [found_panel()], [])
    result = evaluate_census(out, [census], split, "dev", cfg=EvalConfig())
    assert result["n_pdfs"] == 1
    assert {row["pdf"] for row in result["rows"]} == {"[1] paper one.pdf"}
    assert "secret" not in (out / "census_results.csv").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        load_census_split([census], split, "train")


def test_census_run_only_touches_pdfs_of_the_split_and_records_missing_ones(tmp_path, monkeypatch):
    entries = [
        {"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [census_panel()])]},
        {"pdf": "[3] no such file.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [census_panel()])]},
        {"pdf": "[2] secret.pdf", "corpus": "test"},
    ]
    census, split = write_census(tmp_path, entries, dev=("[1] paper one.pdf", "[3] no such file.pdf"))
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "[1] paper one.pdf").write_bytes(b"x")
    (pdf_dir / "[2] secret.pdf").write_bytes(b"holdout PDF that must not be run")
    processed = []

    def fake_process_paths(paths, out_dir, cfg=None, workers=1):
        processed.extend(Path(p).name for p in paths)
        write_export(out_dir, "[1] paper one", [found_panel()], [])

    monkeypatch.setattr(pipeline_module, "process_paths", fake_process_paths)
    summary = evaluate_census(tmp_path / "out", [census], split, "dev", pdf_dirs=[pdf_dir])
    assert processed == ["[1] paper one.pdf"]
    assert summary["run_errors"] == {"[3] no such file": "PDF not found in the given folders"}
    assert summary["n_figures"] == 2 and summary["n_figures_found"] == 1  # the missing PDF is a failure, not dropped


def test_census_panel_counts_classes_and_figure_lookup(tmp_path):
    panels_fig1 = [census_panel("a", "chromatogram", x_ticks=("0", "2", "4", "6")), census_panel("b", "calibration_curve", x_ticks=("10", "20"))]
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", panels_fig1), census_figure("Fig. 2", [census_panel(klass="other")], page=2)]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    found_a = found_panel("A", label="chromatogram", axes=[found_axis("x", ticks=[0, 2, 4])])
    found_b = found_panel("b", rect=(100.0, 500.0, 400.0, 700.0), label="other", axes=[found_axis("x", ticks=[10, 20])])
    write_export(out, "[1] paper one", [found_a, found_b], [], figure_class="chromatogram")
    summary = evaluate_census(out, [census], split, "dev")
    assert summary["n_figures"] == 2 and summary["n_figures_found"] == 1
    assert summary["panel_count"]["n_agree"] == 1 and summary["panel_count"]["n"] == 2
    confusion = summary["classification"]["confusion"]
    assert confusion["chromatogram"]["chromatogram"] == 1
    assert confusion["calibration_curve"]["other"] == 1  # a calibration curve is class "other" for the classifier
    assert confusion["other"]["no_output"] == 1  # Fig. 2 was not found
    assert summary["classification"]["n_agree"] == 2 and summary["classification"]["n"] == 3
    assert summary["tick_labels_any_reading"]["n"] == 6 and summary["tick_labels_any_reading"]["n_agree"] == 5
    assert summary["tick_labels_intended"]["n"] == 6 and summary["tick_labels_intended"]["n_agree"] == 5


def _census_counts(tmp_path, census_ids, found_main, found_insets):
    """Census panels by id, against found main panels and insets; returns the figure row."""
    panels = [census_panel(panel_id) for panel_id in census_ids]
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", panels)]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    found = [found_panel(f"p{i}", rect=(100.0, 100.0 * i, 400.0, 100.0 * i + 80.0)) for i in range(1, found_main + 1)]
    for i in range(found_insets):
        inset = found_panel(f"in{i}", rect=(150.0, 120.0, 200.0, 160.0))
        inset["inset_of"] = "p1"
        found.append(inset)
    write_export(out, "[1] paper one", found, [])
    return next(r for r in evaluate_census(out, [census], split, "dev")["rows"] if r["level"] == "figure")


def test_census_count_of_host_panels_agrees_with_main_panels_when_insets_are_flagged_only(tmp_path):
    # The census lists panels (a) to (d); the insets of (a) to (c) appear only as a flag on the hosts.
    row = _census_counts(tmp_path, ["a", "b", "c", "d"], found_main=4, found_insets=1)
    assert (row["n_panels_census"], row["n_panels_found"], row["n_insets_found"]) == (4, 4, 1)
    assert row["panel_count_correct"] is True


def test_census_count_that_lists_insets_as_panels_agrees_with_the_total(tmp_path):
    # The census lists main, a and b, where a and b are insets printed in the plot.
    row = _census_counts(tmp_path, ["main", "a", "b"], found_main=1, found_insets=2)
    assert (row["n_panels_census"], row["n_panels_found"], row["n_insets_found"]) == (3, 1, 2)
    assert row["panel_count_correct"] is True


def test_census_series_counts_leave_out_fitted_lines_on_both_sides_and_count_missing_panels(tmp_path):
    with_fit = census_panel("a", "critical_diagram")
    with_fit["n_series"], with_fit["series"] = 3, [{"kind": "markers_with_line"}, {"kind": "markers_only"}, {"kind": "fitted_line"}]
    too_few = census_panel("b", "chromatogram")
    too_few["n_series"] = 2
    no_count = census_panel("c", "other")
    no_count["n_series"] = None
    lost = census_panel("d", "chromatogram")
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [with_fit, too_few, no_count, lost])]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    x = np.linspace(1.0, 5.0, 5)
    rows = (
        csv_rows("p001_fig01", "a", "s1", "measured_marker", x, x)
        + csv_rows("p001_fig01", "a", "s2", "measured_marker", x, x)
        + csv_rows("p001_fig01", "a", "s3", "fitted_line", x, x)
        + csv_rows("p001_fig01", "a", "s4", "connecting_line", x, x)
        + csv_rows("p001_fig01", "b", "s1", "continuous_curve", x, x)
    )
    found = [found_panel("a"), found_panel("b", rect=(100.0, 500.0, 400.0, 700.0)), found_panel("c", rect=(500.0, 500.0, 800.0, 700.0))]
    write_export(out, "[1] paper one", found, rows)
    summary = evaluate_census(out, [census], split, "dev")
    panels = {r["panel_id"]: r for r in summary["rows"] if r["level"] == "panel"}
    assert (panels["a"]["n_series_census"], panels["a"]["n_series_found"], panels["a"]["series_count_correct"]) == (2, 2, True)
    assert (panels["b"]["n_series_census"], panels["b"]["n_series_found"], panels["b"]["series_count_correct"]) == (2, 1, False)
    assert panels["c"]["series_count_correct"] is None
    assert (panels["d"]["n_series_found"], panels["d"]["series_count_correct"]) == (0, False)
    counts = summary["series_count"]
    assert (counts["all"]["n"], counts["all"]["n_agree"]) == (3, 1)
    assert (counts["chromatogram"]["n"], counts["chromatogram"]["n_agree"], counts["critical_diagram"]["n_agree"]) == (2, 0, 1)
    assert counts["chromatogram"]["mean_found_minus_census"] == pytest.approx(-1.0)


def test_census_count_mismatch_is_reported(tmp_path):
    row = _census_counts(tmp_path, ["a", "b", "c", "d"], found_main=3, found_insets=0)
    assert row["panel_count_correct"] is False


def test_correctly_rejected_out_of_scope_figures_do_not_count_against_axis_agreement(tmp_path):
    schematic = census_panel(klass="other", x_label="M", y_label=None, x_ticks=("1", "2"), x_scale="linear", y_scale="none")
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Scheme 1", [schematic]), census_figure("Fig. 1", [census_panel(x_ticks=("1", "2"))])]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    write_export(out, "[1] paper one", [], [], status="unsupported", figure_class="other", number="1", is_scheme=True, key="p001_scheme01")
    write_export(out, "[1] paper one", [found_panel(axes=[found_axis("x", ticks=[1, 2])])], [], key="p002_fig01")
    summary = evaluate_census(out, [census], split, "dev")
    assert summary["panel_count"]["n"] == 1 and summary["panel_count"]["n_agree"] == 1
    assert summary["tick_labels_any_reading"]["n"] == 2 and summary["tick_labels_any_reading"]["n_agree"] == 2
    assert summary["tick_labels_intended"]["n"] == 2 and summary["tick_labels_intended"]["n_agree"] == 2
    assert not [r for r in summary["rows"] if r["level"] == "axis" and r["figure_id"] == "Scheme 1"]
    panel_rows = {r["figure_id"]: r for r in summary["rows"] if r["level"] == "panel"}
    assert panel_rows["Scheme 1"]["predicted"] == "unsupported" and panel_rows["Scheme 1"]["class_correct"] is True


def test_census_title_and_scale_agreement(tmp_path):
    panel = census_panel(x_label="Elution volume (mL)", y_label="Molar mass [g/mol]", x_ticks=("1", "2"), y_ticks=("1000", "10000"), x_scale="linear", y_scale="log")
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [panel])]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    axes = [found_axis("x", ticks=[1, 2], title="Elution volume [mL]"), found_axis("y", scale="linear", ticks=[1000, 10000], title="Detector signal")]
    write_export(out, "[1] paper one", [found_panel(axes=axes, label="critical_diagram")], [], figure_class="critical_diagram")
    summary = evaluate_census(out, [census], split, "dev")
    rows = summary["rows"]
    x_axis = next(r for r in rows if r["level"] == "axis" and r["axis"] == "x")
    y_axis = next(r for r in rows if r["level"] == "axis" and r["axis"] == "y")
    assert x_axis["title_text_close"] is True and x_axis["scale_agree"] is True
    assert x_axis["title_parts_agree"] is True  # "(mL)" and "[mL]" are the same unit
    assert y_axis["title_text_close"] is False and y_axis["scale_agree"] is False
    assert y_axis["title_parts_agree"] is False
    assert summary["axis_titles_text_close"]["n_agree"] == 1 and summary["axis_scales"]["n_agree"] == 1
    assert summary["axis_titles_parts_exact"]["n_agree"] == 1
    assert summary["tick_labels_any_reading"]["rate"] == 1.0 and summary["tick_labels_intended"]["rate"] == 1.0
    assert x_axis["ticks_census"] == 2 and x_axis["ticks_recovered_any_reading"] == 2 and x_axis["ticks_recovered_intended"] == 2


def test_census_lettered_panels_may_share_one_frame(tmp_path):
    letters = [census_panel(letter, x_ticks=("0", "5", "10", "15")) for letter in "ABCD"]
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", letters)]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    write_export(out, "[1] paper one", [found_panel(axes=[found_axis("x", ticks=[0, 5, 10, 15])])], [])
    summary = evaluate_census(out, [census], split, "dev")
    assert summary["panel_count"]["n_agree"] == 0  # the count disagrees and is reported as such
    assert summary["tick_labels_intended"]["rate"] == 1.0  # but each letter's axis is compared with the shared frame
    methods = [r["match_method"] for r in summary["rows"] if r["level"] == "panel"]
    assert methods.count("shared_frame") == 3


def test_reference_values_compare_with_markers_and_apexes_with_unit_conversion(tmp_path):
    x = np.linspace(0.0, 10.0, 801)
    peak = np.exp(-0.5 * ((x - 3.1) / 0.3) ** 2)
    panel = census_panel(x_label="Volume (mL)", y_label="Mp [kg/mol]", y_scale="log", x_ticks=("0", "5", "10"))
    references = [
        reference("main", "y", [10000.0], unit="g/mol", note="y axis in kg/mol, so divide by 1000 to compare.", correspondence="strongly_implied", source="Table 2", series="H1"),
        reference("main", "x", [3.0], unit="mL", note="apex"),
    ]
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [panel], references)]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    markers = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([2.0, 7.0]), np.array([10.5, 80.0]))
    curve = csv_rows("p001_fig01", "main", "c", "continuous_curve", x, peak)
    axes = [found_axis("x", ticks=[0, 5, 10]), found_axis("y", scale="log10")]
    write_export(out, "[1] paper one", [found_panel(axes=axes)], markers + curve)
    summary = evaluate_census(out, [census], split, "dev")
    rows = [r for r in summary["rows"] if r["level"] == "reference"]
    y_ref = next(r for r in rows if r["axis"] == "y")
    assert y_ref["axis_value"] == pytest.approx(10.0)
    assert y_ref["digitized"] == pytest.approx(10.5)
    assert y_ref["abs_diff"] == pytest.approx(0.5)
    assert y_ref["pct_diff"] == pytest.approx(5.0)
    assert y_ref["match_kind"] == "marker" and y_ref["informative"] is True
    assert y_ref["correspondence"] == "strongly_implied" and y_ref["source"] == "Table 2" and "divide by 1000" in y_ref["note"]
    assert "0.001" in y_ref["transform"]
    x_ref = next(r for r in rows if r["axis"] == "x")
    assert x_ref["match_kind"] == "apex"
    assert x_ref["digitized"] == pytest.approx(3.1, abs=0.0126)  # the apex lies on the sampling grid
    assert x_ref["abs_diff"] == pytest.approx(0.1, abs=0.0126)
    assert x_ref["pct_diff"] == pytest.approx(100.0 * 0.1 / 3.0, abs=0.5)


def test_reference_on_a_log_quantity_axis_and_on_a_molar_mass_unit_pair(tmp_path):
    panel = census_panel(x_label="Volume (mL)", y_label="log M", y_scale="linear")
    panel_kg = census_panel("b", x_label="Volume (mL)", y_label="M (kg/mol)", y_scale="linear")
    references = [
        reference("main", "y", [10000.0], unit="g/mol (nominal; plotted as log10 M)", correspondence="explicit"),
        reference("b", "y", [7500.0], unit="g/mol", correspondence="explicit"),
    ]
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [panel, panel_kg], references)]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    markers = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([2.0]), np.array([4.1]))
    markers += csv_rows("p001_fig01", "p2", "m", "measured_marker", np.array([2.0]), np.array([7.5]))
    panels = [found_panel(), found_panel("p2", rect=(100.0, 500.0, 400.0, 700.0), axes=[found_axis("x"), found_axis("y")])]
    write_export(out, "[1] paper one", panels, markers)
    summary = evaluate_census(out, [census], split, "dev")
    rows = [r for r in summary["rows"] if r["level"] == "reference"]
    log_row = next(r for r in rows if r["panel_id"] == "main")
    assert log_row["axis_value"] == pytest.approx(4.0)
    assert log_row["abs_diff"] == pytest.approx(0.1, abs=1e-9)
    assert log_row["pct_diff"] == pytest.approx(100.0 * (10.0**0.1 - 1.0), abs=1e-6)
    assert "log10" in log_row["transform"]
    kg_row = next(r for r in rows if r["panel_id"] == "b")
    assert kg_row["axis_value"] == pytest.approx(7.5)
    assert kg_row["abs_diff"] == pytest.approx(0.0, abs=1e-9)


def test_reference_note_about_a_fraction_scale_converts_percent_values(tmp_path):
    panel = census_panel(x_label="n", y_label="A_cyclic / A_total", y_scale="linear")
    references = [reference("main", "y", [50.0], unit="%", note="Text gives 50 +/- 2.0% for all mixtures; plotted on a fraction scale at 0.5.")]
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [panel], references)]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    markers = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([48.0, 77.0]), np.array([0.56, 0.2]))
    write_export(out, "[1] paper one", [found_panel()], markers)
    summary = evaluate_census(out, [census], split, "dev")
    row = next(r for r in summary["rows"] if r["level"] == "reference")
    assert row["axis_value"] == pytest.approx(0.5) and row["digitized"] == pytest.approx(0.56)
    assert row["abs_diff"] == pytest.approx(0.06) and row["pct_diff"] == pytest.approx(12.0)
    assert "fraction" in row["transform"]


def test_reference_values_not_compared_are_kept_and_marked_uninformative_when_dense(tmp_path):
    x = np.linspace(0.0, 10.0, 501)
    panel = census_panel(x_label="Volume (mL)", y_label="signal", y_scale="none")
    references = [
        reference("main", "x", [4.0], unit="mL"),  # a straight line has no apex; only dense samples remain
        reference("main", "y", [2.0], unit="wt%"),  # y is relative here
        reference("nowhere", "x", [1.0], unit="mL"),  # the panel is not in the census panel list
    ]
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [panel], references)]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    rows = csv_rows("p001_fig01", "main", "c", "continuous_curve", x, 0.1 + 0.05 * x, y_unit=RELATIVE_Y_UNIT)
    write_export(out, "[1] paper one", [found_panel(axes=[found_axis("x")])], rows, status="partial")
    summary = evaluate_census(out, [census], split, "dev")
    reference_rows = {r["compare_status"]: r for r in summary["rows"] if r["level"] == "reference"}
    assert reference_rows["compared"]["match_kind"] == "curve_sample"
    assert reference_rows["compared"]["informative"] is False
    assert "y_not_calibrated" in reference_rows and "panel_not_matched" in reference_rows
    block = summary["reference_values"]["explicit"]
    assert block["n_values"] == 3 and block["n_compared"] == 0  # none of them is usable evidence
    assert block["median_pct_diff"] is None
    assert set(block["not_compared"]) == {"dense_curve_samples_only", "y_not_calibrated", "panel_not_matched"}


def test_census_output_folder_with_brackets_and_spaces_is_found_without_globbing(tmp_path):
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [census_panel()])]}]
    census, split = write_census(tmp_path, entries)
    out = tmp_path / "out"
    write_export(out, "[1] paper one", [found_panel()], [])
    summary = evaluate_census(out, [census], split, "dev")
    assert summary["n_figures_found"] == 1
    assert ev._find_output_dir(out, "[1] paper one").name == "[1] paper one"
    assert ev._find_output_dir(out, "[9] other") is None


# --- Vector route against raster route ---------------------------------------------------------


def test_compare_routes_reports_agreement_in_data_units():
    x = np.linspace(0.0, 10.0, 201)
    scales = PanelScales(AxisMap("data", 0.0, 10.0), {"primary": AxisMap("data", 0.0, 20.0)}, 300.0, 300.0)
    vector = [Trace("v1", "continuous_curve", "primary", x, 2.0 * x, vector=True), Trace("v2", "measured_marker", "primary", np.array([1.0, 2.0]), np.array([4.0, 8.0]), vector=True)]
    raster = [Trace("r9", "measured_marker", "primary", np.array([1.05, 2.05]), np.array([4.0, 8.0])), Trace("r3", "continuous_curve", "primary", x[::2], 2.0 * x[::2] + 0.25, x_px=x[::2] * 10.0)]
    rows = compare_routes(vector, raster, scales)
    curve = next(r for r in rows if r["group"] == "curve")
    assert curve["vector_series"] == "v1" and curve["raster_series"] == "r3"
    assert curve["rmse_y"] == pytest.approx(0.25, abs=1e-9)
    assert curve["max_pct_span"] == pytest.approx(1.25, abs=1e-9)
    marker = next(r for r in rows if r["group"] == "marker")
    assert marker["raster_series"] == "r9"
    assert marker["marker_x_err_median"] == pytest.approx(0.05, abs=1e-9) and marker["marker_recall"] == 1.0


def test_compare_routes_on_a_log_axis_and_unmatched_series():
    x = np.linspace(0.0, 10.0, 101)
    scales = PanelScales(AxisMap("data", 0.0, 10.0), {"primary": AxisMap("log10", 1e2, 1e5)}, 300.0, 300.0)
    vector = [Trace("v1", "continuous_curve", "primary", x, 10.0 ** (2.0 + x * 0.3), vector=True), Trace("v2", "continuous_curve", "primary", x, 1e3 * np.ones_like(x), vector=True)]
    raster = [Trace("r1", "continuous_curve", "primary", x, 10.0 ** (2.0 + x * 0.3 + 0.002), x_px=x * 10.0)]
    rows = compare_routes(vector, raster, scales)
    matched = [r for r in rows if r.get("matched")]
    assert len(matched) == 1 and matched[0]["rmse_y"] == pytest.approx(0.002, abs=1e-9)
    assert matched[0]["y_space"] == "log10" and matched[0]["rmse_pct_value"] == pytest.approx(100.0 * (10.0**0.002 - 1.0), abs=1e-6)
    assert sum(1 for r in rows if not r.get("matched")) == 1


# --- Repairs after the adversarial review of 2026-11-10 ------------------------------------------
# Each test below fails on the evaluation code as it was before the repair (scoring-2 to -10).


def _case_row(results, case_id):
    return result_rows(results, "case", case_id=case_id)[0]


def test_not_refused_is_not_correctness_and_strict_ok_needs_every_part_right(tmp_path):
    # scoring-2: three exports that are wrong in every way but their status, and one right one.
    x = np.linspace(0.0, 10.0, 401)
    cases = [truth_case(cid, [truth_panel(series=[truth_series("s1", x, 2.0 * x)])]) for cid in ("empty", "garbage", "tenth", "right")]
    tenth = x[x <= 1.0]
    exports = [
        (("empty", [], []), {"status": "digitized", "figure_class": "critical_diagram"}),
        (("garbage", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, np.full_like(x, 19.0))), {"status": "partial"}),
        (("tenth", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", tenth, 2.0 * tenth)), {}),
        (("right", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x + 0.02)), {}),
    ]
    results, out = run(tmp_path, cases, exports)
    metrics = results["aggregates"]["overall"]["metrics"]
    assert "case_ok" not in metrics
    assert metrics["case_not_refused"]["mean"] == pytest.approx(1.0)  # all four were "not refused"
    assert metrics["case_strict_ok"]["mean"] == pytest.approx(0.25)  # only one is right
    assert _case_row(results, "right")["strict_ok"] is True and _case_row(results, "right")["defects"] == ""
    empty = _case_row(results, "empty")["defects"].split(";")
    assert {"class", "panel_count", "panel_missing@main"} <= set(empty)
    garbage = _case_row(results, "garbage")["defects"].split(";")
    assert "series_missed@main/s1" in garbage and "series_extra@main/extra:f" in garbage
    assert "curve_hit_fraction@main/s1" in _case_row(results, "tenth")["defects"]
    report = (out / "benchmark_report.md").read_text(encoding="utf-8")
    assert "Not refused by the pipeline: 4" in report and "Strictly correct (no defect at all): 1" in report
    assert "`case_not_refused`:" in report and "`case_strict_ok`:" in report


@pytest.mark.parametrize("offset_pct, strict", [(0.9, True), (1.1, False)])
def test_strict_curve_rmse_threshold_just_below_and_above(tmp_path, offset_pct, strict):
    case, export = curve_case(lambda x: 2.0 * x + 20.0 * offset_pct / 100.0)  # y span is 20
    results, _ = run(tmp_path, [case], [export])
    row = _case_row(results, "c1")
    assert row["strict_ok"] is strict
    assert row["defects"] == ("" if strict else "curve_rmse@main/s1")


def test_curve_hit_fraction_counts_uncovered_truth_as_missed():
    # scoring-3, reviewer case A: an exact found curve over 0-3 of a 0-30 chromatogram.
    x = np.linspace(0.0, 30.0, 601)
    truth = np.exp(-0.5 * ((x - 15.0) / 0.6) ** 2)
    part = x <= 3.0
    fit = curve_errors(x, truth, x[part], truth[part])
    assert fit.rmse == pytest.approx(0.0) and fit.coverage == pytest.approx(0.1, abs=0.01)
    row = ev.curve_hit_fraction(x, truth, x[part], truth[part], 30.0, 1.0)
    assert row["curve_hit_fraction"] < 0.1  # the peak, most of the drawn curve, was never found
    assert row["curve_precision"] == pytest.approx(1.0)  # what was found is right
    full = ev.curve_hit_fraction(x, truth, x, truth, 30.0, 1.0)
    assert full["curve_hit_fraction"] == pytest.approx(1.0) and full["curve_precision"] == pytest.approx(1.0)


def test_curve_hit_fraction_tolerates_a_small_shift_on_a_steep_flank_but_not_a_large_one():
    x = np.linspace(0.0, 30.0, 3001)
    truth = np.exp(-0.5 * ((x - 15.0) / 0.3) ** 2)
    small = ev.curve_hit_fraction(x, truth, x + 0.15, truth, 30.0, 1.0)  # 0.5 % of the x span
    assert small["curve_hit_fraction"] == pytest.approx(1.0)
    vertical = curve_errors(x, truth, x + 0.15, truth)
    assert vertical.max_abs > 0.2  # the vertical distance alone would call the flanks wrong
    large = ev.curve_hit_fraction(x, truth, x + 0.6, truth, 30.0, 1.0)  # 2 % of the x span
    assert large["curve_hit_fraction"] < 0.9


def test_curve_hit_fraction_does_not_join_a_raster_gap():
    x = np.linspace(0.0, 100.0, 1001)
    truth = 100.0 * np.exp(-0.5 * ((x - 50.0) / 4.0) ** 2)
    keep = (x <= 40.0) | (x >= 60.0)
    raster = ev.curve_hit_fraction(x, truth, x[keep], truth[keep], 100.0, 100.0, found_px=x[keep] * 10.0)
    vector = ev.curve_hit_fraction(x, truth, x[keep], truth[keep], 100.0, 100.0, vector=True)
    assert raster["curve_hit_fraction"] < 0.7  # the peak inside the gap is missed
    assert vector["curve_hit_fraction"] < raster["curve_hit_fraction"] + 1e-9  # a straight join is no better
    assert raster["curve_precision"] == pytest.approx(1.0)


def test_extra_found_curves_lower_curve_precision(tmp_path):
    # scoring-3, reviewer case C: three junk curves next to a right one.
    x = np.linspace(0.0, 10.0, 201)
    panel = truth_panel(series=[truth_series("s1", x, 2.0 * x)])
    case = truth_case("junk", [panel])
    rows = csv_rows("p001_fig01", "main", "good", "continuous_curve", x, 2.0 * x)
    for k in range(1, 4):
        rows += csv_rows("p001_fig01", "main", f"j{k}", "continuous_curve", x, np.full_like(x, 4.0 * k))
    results, _ = run(tmp_path, [case], [(("junk", [found_panel()], rows), {})])
    metrics = results["aggregates"]["overall"]["metrics"]
    assert metrics["curve_precision"]["n"] == 4 and metrics["curve_precision"]["mean"] == pytest.approx(0.25)
    assert metrics["curve_rmse_pct_span"]["median"] == pytest.approx(0.0)  # unchanged: RMSE alone cannot see them
    assert _case_row(results, "junk")["defects"].count("series_extra") == 3


@pytest.mark.parametrize("fraction, paired", [(0.09, True), (0.11, False)])
def test_pairing_ceiling_just_below_and_above(tmp_path, fraction, paired):
    # scoring-9: a found curve a tenth of the plot height away is not a reading of the truth curve.
    case, export = curve_case(lambda x: 2.0 * x + 20.0 * fraction)
    results, _ = run(tmp_path, [case], [export])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert row["matched"] is paired
    if not paired:
        assert "pairing ceiling" in row["reason"]
        assert result_rows(results, "series", found_series="f1")[0]["reason"] == "no truth counterpart"


def test_a_flat_line_is_not_paired_with_a_peak():
    # scoring-9, reviewer case E.
    x = np.linspace(0.0, 30.0, 601)
    scales = PanelScales(AxisMap("data", 0.0, 30.0), {"primary": AxisMap("data", 0.0, 1.0)}, 200.0, 150.0)
    truth = Trace("s1", "continuous_curve", "primary", x, np.exp(-0.5 * ((x - 15.0) / 0.6) ** 2))
    flat = Trace("w", "continuous_curve", "primary", x, np.full_like(x, 0.9))
    pairs, missed, extra = ev._pair_traces([truth], [flat], scales, EvalConfig())
    assert pairs == [] and [t.key for t in missed] == ["s1"] and [t.key for t in extra] == ["w"]


def test_series_type_is_measured_in_the_aggregates(tmp_path):
    # scoring-7: a fitted line exported as a continuous curve.
    x = np.linspace(0.0, 10.0, 101)
    panel = truth_panel(series=[truth_series("fit", x, 2.0 * x, kind="fitted_line")], expected_class="other")
    case = truth_case("typ", [panel], family="calibration", expected="other")
    rows = csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x)
    results, _ = run(tmp_path, [case], [(("typ", [found_panel(label="other")], rows), {"figure_class": "other"})])
    metrics = results["aggregates"]["overall"]["metrics"]
    assert metrics["series_type_correct"]["n"] == 1 and metrics["series_type_correct"]["mean"] == 0.0
    assert "series_type@main/fit" in _case_row(results, "typ")["defects"]


def _errorbar_case(tmp_path, found_low, found_high):
    x = np.array([2.0, 4.0, 6.0, 8.0])
    y = np.array([5.0, 8.0, 11.0, 14.0])
    series = truth_series("m", x, y, kind="measured_marker", marker_size_pt=5.0)
    series["yerr_low"], series["yerr_high"] = [1.0] * 4, [1.0] * 4
    case = truth_case("eb", [truth_panel(series=[series])])
    rows = csv_rows("p001_fig01", "main", "f", "measured_marker", x, y)
    for row in rows:
        row["y_err_low"] = "" if found_low is None else repr(found_low)
        row["y_err_high"] = "" if found_high is None else repr(found_high)
    results, _ = run(tmp_path, [case], [(("eb", [found_panel()], rows), {})])
    return results


def test_error_bar_ends_are_scored(tmp_path):
    exact = _errorbar_case(tmp_path / "a", 1.0, 1.0)
    assert exact["aggregates"]["overall"]["metrics"]["errorbar_end_err_pct_span"]["median"] == pytest.approx(0.0)
    assert _case_row(exact, "eb")["strict_ok"] is True
    long = _errorbar_case(tmp_path / "b", 1.0, 1.5)  # upper ends 0.5 too high on a span of 20
    row = result_rows(long, "series", truth_series="m")[0]
    assert row["errbar_n_true"] == 4 and row["errbar_n_found"] == 4
    assert row["errbar_end_err_pct_span_median"] == pytest.approx(2.5)
    assert "error_bars@main/m" in _case_row(long, "eb")["defects"]
    lost = _errorbar_case(tmp_path / "c", None, None)
    stats = lost["aggregates"]["overall"]["metrics"]["errorbar_end_err_pct_span"]
    assert stats["n"] == 1 and math.isinf(stats["median"])


def _bar_markers(tmp_path, truth_bars, found_bars, marker="circle", size=4.5, visible=None, extra_rows=()):
    """Four filled markers on a 300 pt plot with a y span of 20 (1 unit = 15 pt).

    ``truth_bars`` and ``found_bars`` are the symmetric y extents (None: no bars).
    """
    x = np.array([2.0, 4.0, 6.0, 8.0])
    y = np.array([5.0, 8.0, 11.0, 14.0])
    series = truth_series("m", x, y, kind="measured_marker", marker_size_pt=size)
    series["marker"], series["marker_filled"] = marker, True
    if truth_bars is not None:
        series["yerr_low"] = series["yerr_high"] = [float(v) for v in truth_bars]
    if visible is not None:
        series["errbar_end_visible"] = visible
    case = truth_case("eb", [truth_panel(series=[series])])
    rows = csv_rows("p001_fig01", "main", "f", "measured_marker", x, y)
    if found_bars is not None:
        for row, value in zip(rows, found_bars):
            row["y_err_low"] = row["y_err_high"] = "" if value is None else repr(float(value))
    results, _ = run(tmp_path, [case], [(("eb", [found_panel()], rows + list(extra_rows)), {})])
    return results


def test_error_bars_the_truth_does_not_draw_are_a_strict_defect(tmp_path):
    # scoring follow-up (1): found bars of 3.0 (15 % of the span) on markers drawn without bars.
    invented = _bar_markers(tmp_path / "a", None, [3.0] * 4)
    row = result_rows(invented, "series", truth_series="m")[0]
    assert row["errbar_invented_ends"] == 8 and row["errbar_n_true"] == 0
    assert "error_bars_invented@main/m" in _case_row(invented, "eb")["defects"]
    assert _case_row(invented, "eb")["strict_ok"] is False
    metric = invented["aggregates"]["overall"]["metrics"]["errorbar_none_invented"]
    assert metric["n"] == 1 and metric["mean"] == 0.0
    clean = _bar_markers(tmp_path / "b", None, None)
    assert _case_row(clean, "eb")["strict_ok"] is True
    assert clean["aggregates"]["overall"]["metrics"]["errorbar_none_invented"]["mean"] == 1.0
    # Bars on a found marker series with no truth partner are invented too.
    stray = csv_rows("p001_fig01", "main", "g", "measured_marker", np.array([1.0, 9.0]), np.array([18.0, 18.0]))
    for r in stray:
        r["y_err_low"] = r["y_err_high"] = "0.5"
    extra = _bar_markers(tmp_path / "c", None, None, extra_rows=stray)
    assert "error_bars_invented@main/extra:g" in _case_row(extra, "eb")["defects"]


def test_one_sided_truth_bars_make_a_reported_other_side_invented(tmp_path):
    x = np.array([2.0, 4.0])
    series = truth_series("m", x, np.array([5.0, 8.0]), kind="measured_marker", marker_size_pt=4.5)
    series["yerr_high"] = [2.0, 2.0]  # upper bars only, 30 pt long
    case = truth_case("one", [truth_panel(series=[series])])
    rows = csv_rows("p001_fig01", "main", "f", "measured_marker", x, np.array([5.0, 8.0]))
    for r in rows:
        r["y_err_low"], r["y_err_high"] = "2.0", "2.0"
    results, _ = run(tmp_path, [case], [(("one", [found_panel()], rows), {})])
    row = result_rows(results, "series", truth_series="m")[0]
    assert row["errbar_invented_ends"] == 2 and row["errbar_end_err_pct_span_median"] == pytest.approx(0.0)
    assert "error_bars_invented@main/m" in _case_row(results, "one")["defects"]


def test_bar_ends_hidden_under_their_marker_are_not_required(tmp_path):
    # scoring follow-up (2): 0.05 units = 0.75 pt; a cap 4 pt long at 0.75 pt from the centre of a
    # 4.5 pt filled circle lies wholly under it. 1.0 unit = 15 pt is plainly visible.
    hidden = _bar_markers(tmp_path / "a", [0.05] * 4, None)
    row = result_rows(hidden, "series", truth_series="m")[0]
    assert row["errbar_hidden_ends_unreported"] == 8 and row["errbar_n_scored"] == 0
    assert hidden["aggregates"]["overall"]["metrics"].get("errorbar_end_err_pct_span", {"n": 0})["n"] == 0
    assert _case_row(hidden, "eb")["strict_ok"] is True
    # Reported anyway, a hidden end is scored like any other.
    reported = _bar_markers(tmp_path / "b", [0.05] * 4, [0.05] * 4)
    row = result_rows(reported, "series", truth_series="m")[0]
    assert row["errbar_hidden_ends_reported"] == 8 and row["errbar_end_err_pct_span_median"] == pytest.approx(0.0)
    # Visible bars are still required: two long and two hidden bars, none reported.
    mixed = _bar_markers(tmp_path / "c", [1.0, 1.0, 0.05, 0.05], None)
    row = result_rows(mixed, "series", truth_series="m")[0]
    assert row["errbar_n_scored"] == 2 and row["errbar_hidden_ends_unreported"] == 4
    assert math.isinf(row["errbar_end_err_pct_span_median"])
    assert "error_bars@main/m" in _case_row(mixed, "eb")["defects"]
    # A missed series whose bars are all hidden adds no error-bar failure.
    for name, extent, n_failed in (("e", 0.05, 0), ("f", 1.0, 1)):
        series = truth_series("m", [2.0, 4.0], [5.0, 8.0], kind="measured_marker", marker_size_pt=4.5)
        series["marker"] = "circle"
        series["yerr_low"] = series["yerr_high"] = [extent, extent]
        lone = truth_series("c", np.linspace(0.0, 10.0, 51), np.linspace(0.0, 10.0, 51))
        case = truth_case("miss", [truth_panel(series=[series, lone])])
        rows = csv_rows("p001_fig01", "main", "f", "continuous_curve", np.linspace(0.0, 10.0, 51), np.linspace(0.0, 10.0, 51))
        missed, _ = run(tmp_path / name, [case], [(("miss", [found_panel()], rows), {})])
        assert result_rows(missed, "series", truth_series="m")[0]["matched"] is False
        stats = missed["aggregates"]["overall"]["metrics"].get("errorbar_end_err_pct_span", {"n_failed": 0})
        assert stats["n_failed"] == n_failed


def test_stored_visibility_of_the_truth_is_used(tmp_path):
    # The truth's own errbar_end_visible decides, not a recomputation.
    flags = {"yerr_low": [False] * 4, "yerr_high": [False] * 4, "xerr_low": None, "xerr_high": None}
    results = _bar_markers(tmp_path, [1.0] * 4, None, visible=flags)
    assert result_rows(results, "series", truth_series="m")[0]["errbar_hidden_ends_unreported"] == 8


def test_bar_end_visibility_follows_cap_and_marker_geometry():
    from chromfig.benchmark.generate import errbar_end_visibility

    panel = truth_panel(rect=(100.0, 100.0, 400.0, 400.0), y=truth_axis((0.0, 300.0)))  # 1 unit = 1 pt in y
    series = truth_series("m", [5.0, 5.0, 5.0], [100.0, 100.0, 100.0], kind="measured_marker", marker_size_pt=4.5)
    series["marker"] = "circle"
    series["yerr_low"] = [1.0, 1.5, None]
    series["yerr_high"] = [3.0, 1.0, 1.0]
    flags = errbar_end_visibility(series, panel)
    # Circle of radius 2.25 pt plus half its 0.8 pt outline; the cap (half length 2 pt, 0.8 pt thick)
    # leaves it when hypot(d + 0.4, 2) > 2.65, i.e. for d above about 1.34 pt.
    assert flags["yerr_low"] == [False, True, None] and flags["yerr_high"] == [True, False, False]
    assert flags["xerr_low"] is None and flags["xerr_high"] is None
    series["marker"] = "plus"  # strokes only: nothing paints over the bar
    assert errbar_end_visibility(series, panel)["yerr_high"] == [True, True, True]
    log_panel = truth_panel(y=truth_axis((1.0, 1000.0), scale="log10"))  # 3 decades on 300 pt
    log_series = truth_series("m", [5.0], [100.0], kind="measured_marker", marker_size_pt=4.5)
    log_series["marker"] = "circle"
    log_series["yerr_high"] = [10.0]  # log10(110/100) = 0.041 decade = 4.1 pt: visible
    log_series["yerr_low"] = [100.0]  # end at 0: not placeable on a log axis
    flags = errbar_end_visibility(log_series, log_panel)
    assert flags["yerr_high"] == [True] and flags["yerr_low"] == [None]
    assert errbar_end_visibility(truth_series("c", [1.0], [1.0]), panel) is None


def test_bar_visibility_uses_the_drawing_constants_of_the_generator():
    # The truth's visibility rule must describe what _draw_series actually draws.
    from matplotlib.figure import Figure

    from chromfig.benchmark import generate as gen

    fig = Figure()
    ax = fig.add_subplot()
    spec = gen.SeriesSpec("m", None, "measured_marker", np.array([1.0, 2.0]), np.array([1.0, 2.0]), marker="circle")
    spec.yerr_low = spec.yerr_high = np.array([0.1, 0.1])
    gen._draw_series(ax, spec)
    caps = [line for line in ax.lines if line.get_marker() in ("_", "|")]
    assert caps and all(c.get_markersize() == pytest.approx(2.0 * gen.ERRBAR_CAPSIZE_PT) for c in caps)
    assert all(c.get_markeredgewidth() == pytest.approx(gen.ERRBAR_CAPTHICK_PT) for c in caps)
    markers = [line for line in ax.lines if line.get_marker() == "o"]
    assert markers and markers[0].get_markeredgewidth() == pytest.approx(gen.MARKER_EDGE_WIDTH_PT)
    assert max(c.get_zorder() for c in caps) < markers[0].get_zorder()  # bars are drawn under the markers


# --- Curve point order and sub-paths (scoring follow-up 3) ---------------------------


def test_curve_metrics_do_not_depend_on_the_exported_point_order():
    x = np.linspace(0.0, 30.0, 601)
    truth = np.exp(-0.5 * ((x - 15.0) / 1.0) ** 2)
    order = np.random.default_rng(3).permutation(x.size)
    for vector in (True, False):
        straight = ev.curve_hit_fraction(x, truth, x, truth, 30.0, 1.0, found_px=x * 10.0, vector=vector)
        scrambled = ev.curve_hit_fraction(x, truth, x[order], truth[order], 30.0, 1.0, found_px=x[order] * 10.0, vector=vector)
        assert scrambled == pytest.approx(straight)
        assert scrambled["curve_precision"] == pytest.approx(1.0)
    fit_a = curve_errors(x, truth, x, truth, vector=True)
    fit_b = curve_errors(x, truth, x[order], truth[order], vector=True)
    assert fit_b.coverage == pytest.approx(fit_a.coverage) and fit_b.rmse == pytest.approx(fit_a.rmse)


def test_sub_paths_of_a_vector_series_are_never_joined():
    # Two sub-paths around a peak that the export left out (gap_before flag on the first point after it).
    x = np.linspace(0.0, 100.0, 1001)
    truth = 100.0 * np.exp(-0.5 * ((x - 50.0) / 4.0) ** 2)
    keep = (x <= 40.0) | (x >= 60.0)
    fx, fy = x[keep], truth[keep]
    breaks = np.zeros(fx.size, dtype=bool)
    breaks[np.argmax(fx >= 60.0)] = True
    joined = curve_errors(x, truth, fx, fy, vector=True)
    split = curve_errors(x, truth, fx, fy, vector=True, found_breaks=breaks)
    assert joined.coverage == pytest.approx(1.0)
    assert split.coverage == pytest.approx(keep.mean(), abs=0.005) and split.max_abs < 1.0
    hits = ev.curve_hit_fraction(x, truth, fx, fy, 100.0, 100.0, vector=True, found_breaks=breaks)
    assert hits["curve_precision"] == pytest.approx(1.0)  # no straight join across the peak
    # The second sub-path written first changes nothing.
    first = fx >= 60.0
    rx, ry = np.concatenate([fx[first], fx[~first]]), np.concatenate([fy[first], fy[~first]])
    rbreaks = np.zeros(rx.size, dtype=bool)
    rbreaks[int(first.sum())] = True
    again = ev.curve_hit_fraction(x, truth, rx, ry, 100.0, 100.0, vector=True, found_breaks=rbreaks)
    assert again == pytest.approx(hits)
    assert curve_errors(x, truth, rx, ry, vector=True, found_breaks=rbreaks).coverage == pytest.approx(split.coverage)


def test_gap_point_flags_of_the_export_cut_the_curve(tmp_path):
    x = np.linspace(0.0, 10.0, 201)
    truth_y = 10.0 + 8.0 * np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
    case = truth_case("gap", [truth_panel(series=[truth_series("s1", x, truth_y)])])
    keep = (x <= 4.0) | (x >= 6.0)
    rows = csv_rows("p001_fig01", "main", "f1", "continuous_curve", x[keep], truth_y[keep])
    rows[int(np.argmax(x[keep] >= 6.0))]["point_flags"] = "gap_before_hidden"
    series_meta = [{"series_id": "f1", "extraction": "vector"}]
    results, _ = run(tmp_path, [case], [(("gap", [found_panel(series_meta=series_meta)], rows), {})])
    row = result_rows(results, "series", truth_series="s1")[0]
    assert row["coverage"] == pytest.approx(keep.mean(), abs=0.01)
    assert row["curve_precision"] == pytest.approx(1.0)


def test_missed_non_xy_panel_does_not_enter_the_series_count(tmp_path):
    # scoring-10: a found bar panel adds no series-count sample, so a missed one must not either.
    x = np.linspace(0.0, 10.0, 51)
    xy = truth_panel("A", series=[truth_series("s", x, x)], rect=(50.0, 100.0, 250.0, 300.0))
    bar = truth_panel("B", series=[truth_series("b", x, x, kind="other_line")], rect=(300.0, 100.0, 500.0, 300.0), expected_class="other", kind="bar", x=truth_axis(numeric=False))
    case = truth_case("mixed", [xy, bar])
    rows = csv_rows("p001_fig01", "A", "f", "continuous_curve", x, x)
    results, _ = run(tmp_path, [case], [(("mixed", [found_panel("A", rect=(50.0, 100.0, 250.0, 300.0))], rows), {})])
    stats = results["aggregates"]["overall"]["metrics"]["series_count_correct"]
    assert stats["n"] == 1 and stats["n_failed"] == 0
    assert "panel_missing@B" in _case_row(results, "mixed")["defects"]


def test_extra_panels_and_figures_are_penalized(tmp_path):
    x = np.linspace(0.0, 10.0, 51)
    case = truth_case("extra", [truth_panel(series=[truth_series("s", x, 2.0 * x)])])
    out = tmp_path / "out"
    truth_dir = tmp_path / "truth"
    write_truth(truth_dir, case)
    panels = [found_panel(), found_panel("ghost", rect=(450.0, 450.0, 495.0, 495.0))]
    write_export(out, "extra", panels, csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x))
    write_export(out, "extra", [found_panel()], [], number="2", key="p001_fig02")
    results = evaluate_benchmark(out, truth_dir)
    metrics = results["aggregates"]["overall"]["metrics"]
    assert metrics["panel_precision"]["mean"] == pytest.approx(0.5)
    assert metrics["figure_precision"]["mean"] == pytest.approx(0.5)
    defects = _case_row(results, "extra")["defects"].split(";")
    assert "extra_panels" in defects and "extra_figures" in defects and "panel_count" in defects


def test_benchmark_report_states_seed_generator_and_in_sample(tmp_path):
    # scoring-6
    case, x = _perfect_case("prov")
    root = tmp_path / "run"
    truth_dir = root / "reference" / "truth"
    write_truth(truth_dir, case)
    manifest = {"generator": "chromfig.benchmark.generate", "seed": 20261108, "software": {"matplotlib": "3.11.2"}}
    (root / "reference" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    write_export(root / "pipeline", "prov", [found_panel()], csv_rows("p001_fig01", "main", "f", "continuous_curve", x, 2.0 * x))
    results = ev.rescore_benchmark(root, tmp_path / "rescored")
    assert results["provenance"]["seeds"] == [1, 20261108]  # the truth file says 1 here; both are shown
    report = (tmp_path / "rescored" / "benchmark_report.md").read_text(encoding="utf-8")
    assert "drawn with matplotlib" in report and "matplotlib 3.11.2" in report
    assert "1, 20261108" in report and "in-sample" in report and "census evaluation" in report
    with pytest.raises(ValueError):
        ev.rescore_benchmark(root, root)


@pytest.mark.parametrize(
    "seeds, wanted, unwanted",
    [
        ([20261108], "same cases, so the scores are in-sample", "out-of-sample"),
        ([7], "out-of-sample for the drawn data only", "same cases"),
        ([], "treat the scores as in-sample", "out-of-sample"),
    ],
)
def test_benchmark_report_says_in_sample_only_for_the_development_seed(seeds, wanted, unwanted):
    # scoring-6: a fresh-seed run must not be called "the same cases", and the development seed must not be called out-of-sample
    text = ev._seed_sample_text(seeds)
    assert wanted in text and unwanted not in text


# --- Census repairs -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "census, found, part",
    [
        ("M x 10^-3 (g/mol)", "M x 10^3 (g/mol)", "multiplier"),
        ("Mw (g/mol)", "Mw (kg/mol)", "unit"),
        ("Elution volume (mL)", "Elution volume (L)", "unit"),
        ("Retention time (min)", "Retention time (s)", "unit"),
        ("Molar Mass (g/mol)", "Molar Mass", "unit"),
        ("M_p / (g/mol)", "(g/mol)", "quantity"),
    ],
)
def test_title_parts_catch_what_text_similarity_forgives(census, found, part):
    # scoring-4: every pair is "text close" by the old rule, and wrong in one printed part.
    assert ev._title_similarity(census, found) >= EvalConfig().title_agreement
    row = ev._title_parts_agreement(census, found)
    assert row[f"{part}_agree"] is False and row["title_parts_agree"] is False


@pytest.mark.parametrize(
    "census, found",
    [
        ("M x 10^-3 (g/mol)", "M × 10⁻³ (g/mol)"),
        ("molar mass [g·mol−1]", "Molar mass (g mol-1)"),
        ("M_p (g/mol)", "Mp (g/mol)"),
    ],
)
def test_title_parts_agree_across_typography(census, found):
    assert ev._title_parts_agreement(census, found)["title_parts_agree"] is True


def _single_axis_census(tmp_path, panel, axes, rows=(), references=(), split="dev"):
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [panel], references)]}]
    tmp_path.mkdir(parents=True, exist_ok=True)
    census, split_file = write_census(tmp_path, entries)
    out = tmp_path / "out"
    write_export(out, "[1] paper one", [found_panel(axes=axes)], list(rows))
    return evaluate_census(out, [census], split_file, split)


def test_census_title_summary_separates_text_close_from_exact_parts(tmp_path):
    panel = census_panel(x_label="Elution volume (mL)", y_label="M x 10^-3 (g/mol)", y_scale="linear")
    axes = [found_axis("x", title="Elution volume (L)"), found_axis("y", title="M x 10^3 (g/mol)")]
    summary = _single_axis_census(tmp_path, panel, axes)
    assert summary["axis_titles_text_close"]["n_agree"] == 2
    assert summary["axis_titles_parts_exact"]["n_agree"] == 0
    assert summary["axis_title_unit"]["n_agree"] == 1 and summary["axis_title_multiplier"]["n_agree"] == 1


def test_census_ticks_are_scored_against_the_intended_value_with_precision(tmp_path):
    # scoring-8: a printed "100" read as 1 is not recovered; a value used in the fit that is no label lowers precision.
    panel = census_panel(x_ticks=("0", "5", "10"), y_ticks=("1", "100"), y_scale="log")
    axes = [found_axis("x", ticks=[0.0, 5.0, 7.0, 10.0]), found_axis("y", scale="log10", ticks=[1.0, 1.0])]
    summary = _single_axis_census(tmp_path, panel, axes)
    lenient, strict = summary["tick_labels_any_reading"], summary["tick_labels_intended"]
    assert (lenient["n"], lenient["n_agree"]) == (5, 5)  # "100" accepted as 1 by the old rule
    assert (strict["n"], strict["n_agree"]) == (5, 4)
    assert (strict["n_used_found"], strict["n_used_matched"]) == (6, 4)
    x_row = next(r for r in summary["rows"] if r["level"] == "axis" and r["axis"] == "x")
    assert x_row["tick_precision_intended"] == pytest.approx(3 / 4)


def test_reference_miss_is_reported_in_percent_of_span(tmp_path):
    # scoring-5, reviewer case: printed 20.0 min on an 18-22 min axis, nearest coordinate 20.95.
    panel = census_panel(x_label="Retention time (min)", y_label="signal", y_scale="none")
    x_axis = found_axis("x")
    x_axis["limits"] = [18.0, 22.0]
    markers = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([20.95]), np.array([0.5]))
    summary = _single_axis_census(tmp_path, panel, [x_axis, found_axis("y")], markers, [reference("main", "x", [20.0], unit="min")])
    row = next(r for r in summary["rows"] if r["level"] == "reference")
    assert row["pct_diff"] == pytest.approx(4.75)  # "within 5 %" of the value
    assert row["pct_span_diff"] == pytest.approx(23.75)  # but a quarter of the axis away
    block = summary["reference_values"]["explicit"]
    assert block["n_within_5_pct"] == 1 and block["n_within_pct_span"] == 0


def test_span_tolerance_on_a_log_axis_is_stated_in_decades_and_percent_of_value(tmp_path):
    # scoring follow-up (6), checker case V5: printed 1e5 on a 1e3-1e7 axis, found 1.04e5.
    panel = census_panel(x_label="Volume (mL)", y_label="M (g/mol)", y_scale="log")
    y_axis = found_axis("y", scale="log10")
    y_axis["limits"] = [1e3, 1e7]
    x_axis = found_axis("x")
    x_axis["limits"] = [0.0, 10.0]
    marker = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([5.0]), np.array([1.04e5]))
    summary = _single_axis_census(tmp_path, panel, [x_axis, y_axis], marker, [reference("main", "y", [1e5], unit="g/mol")])
    row = next(r for r in summary["rows"] if r["level"] == "reference")
    assert row["axis_scale"] == "log10"
    assert row["pct_span_tol_decades"] == pytest.approx(0.08)  # 2 % of four decades
    assert row["pct_span_tol_pct_value"] == pytest.approx(100.0 * (10.0**0.08 - 1.0))  # about 20 % of the value
    block = summary["reference_values"]["explicit"]
    assert block["n_with_span_log"] == 1 and block["n_within_pct_span_log"] == 1
    assert block["pct_span_tol_pct_value_log_median"] == pytest.approx(20.23, abs=0.01)
    report = (tmp_path / "out" / "census_report.md").read_text(encoding="utf-8")
    assert "On a log axis the span tolerance is a factor on the value" in report
    columns = (tmp_path / "out" / "census_results.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "pct_span_tol_pct_value" in columns
    # On a linear axis nothing changes: no log columns.
    lin = census_panel(x_label="Retention time (min)", y_label="signal", y_scale="none")
    x_lin = found_axis("x")
    x_lin["limits"] = [18.0, 22.0]
    rows = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([20.1]), np.array([0.5]))
    linear = _single_axis_census(tmp_path / "lin", lin, [x_lin, found_axis("y")], rows, [reference("main", "x", [20.0], unit="min")])
    lin_row = next(r for r in linear["rows"] if r["level"] == "reference")
    assert lin_row["axis_scale"] == "linear" and lin_row["pct_span_tol_pct_value"] is None


def test_span_tolerance_on_a_linear_axis_of_log_m_is_stated_as_a_factor_too(tmp_path):
    # Checker follow-up: a linear axis of log M has its span in decades, so 2 % of a span of
    # 4 is again a factor 10**0.08 on the printed M (1e5 found as 10**5.07 is 17.5 % off).
    panel = census_panel(x_label="Volume (mL)", y_label="log M", y_scale="linear")
    y_axis = found_axis("y", title="log M")
    y_axis["limits"] = [3.0, 7.0]
    x_axis = found_axis("x")
    x_axis["limits"] = [0.0, 10.0]
    marker = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([5.0]), np.array([5.07]))
    summary = _single_axis_census(tmp_path, panel, [x_axis, y_axis], marker, [reference("main", "y", [1e5], unit="g/mol")])
    row = next(r for r in summary["rows"] if r["level"] == "reference")
    assert row["transform"] == "log10" and row["axis_scale"] == "linear"
    assert row["pct_span_diff"] <= 2.0 and row["pct_diff"] == pytest.approx(17.49, abs=0.01)
    assert row["pct_span_tol_decades"] == pytest.approx(0.08)
    assert row["pct_span_tol_pct_value"] == pytest.approx(100.0 * (10.0**0.08 - 1.0))
    block = summary["reference_values"]["explicit"]
    assert block["n_with_span_log"] == 1 and block["n_within_pct_span_log"] == 1


def test_a_truth_bar_end_that_cannot_be_placed_on_a_log_axis_is_not_required(tmp_path):
    # Checker follow-up: a lower bar end at or below zero runs off a log axis, so no reader can
    # place it. Leaving it out must not be an error (as before the first repair round).
    x = np.array([2.0, 4.0, 6.0, 8.0])
    y = np.array([2.0, 10.0, 50.0, 200.0])
    series = truth_series("m", x, y, kind="measured_marker", marker_size_pt=5.0)
    series.update(yerr_low=[3.0, 5.0, 20.0, 100.0], yerr_high=[3.0, 5.0, 20.0, 100.0])
    case = truth_case("logbar", [truth_panel(series=[series], y=truth_axis((1.0, 1000.0), scale="log10"))])
    rows = csv_rows("p001_fig01", "main", "f", "measured_marker", x, y)
    for row, low, high in zip(rows, ["", "5.0", "20.0", "100.0"], ["3.0", "5.0", "20.0", "100.0"]):
        row["y_err_low"], row["y_err_high"] = low, high
    axes = [found_axis("x"), found_axis("y", scale="log10")]
    results, _ = run(tmp_path, [case], [(("logbar", [found_panel(axes=axes)], rows), {})])
    row = result_rows(results, "series", truth_series="m")[0]
    assert row["errbar_end_err_pct_span_max"] == pytest.approx(0.0, abs=1e-9)
    assert row["errbar_invented_ends"] == 0
    assert "error_bars" not in _case_row(results, "logbar")["defects"]


def test_reference_chance_rate_shows_when_many_candidates_make_hits_cheap(tmp_path):
    panel = census_panel(x_label="Volume (mL)", y_label="signal", y_scale="none")
    x_axis = found_axis("x")
    x_axis["limits"] = [10.0, 20.0]
    dense = csv_rows("p001_fig01", "main", "m", "measured_marker", np.linspace(10.0, 20.0, 41), np.full(41, 0.5))
    crowded = _single_axis_census(tmp_path / "a", panel, [x_axis, found_axis("y")], dense, [reference("main", "x", [15.0])])
    single = csv_rows("p001_fig01", "main", "m", "measured_marker", np.array([15.0]), np.array([0.5]))
    lone = _single_axis_census(tmp_path / "b", panel, [x_axis, found_axis("y")], single, [reference("main", "x", [15.0])])
    assert crowded["reference_values"]["explicit"]["n_within_pct_value"] == 1
    assert crowded["reference_values"]["explicit"]["chance_within_pct_value"] == pytest.approx(1.0)  # falsified values hit too
    assert lone["reference_values"]["explicit"]["n_within_pct_value"] == 1
    assert lone["reference_values"]["explicit"]["chance_within_pct_value"] == pytest.approx(0.0)


def test_reference_value_is_compared_with_the_series_the_census_names(tmp_path):
    panel = census_panel(x_label="Volume (mL)", y_label="signal", y_scale="none")
    x_axis = found_axis("x")
    x_axis["limits"] = [0.0, 10.0]
    rows = csv_rows("p001_fig01", "main", "a", "measured_marker", np.array([5.0]), np.array([0.5]))
    rows += csv_rows("p001_fig01", "main", "b", "measured_marker", np.array([8.0]), np.array([0.5]))
    for row in rows:
        row["series_label"] = "PS 30k" if row["series_id"] == "a" else "PMMA"
    references = [reference("main", "x", [5.0], series="PMMA"), reference("main", "x", [5.0], series="PEG")]
    summary = _single_axis_census(tmp_path, panel, [x_axis, found_axis("y")], rows, references)
    named, unknown = [r for r in summary["rows"] if r["level"] == "reference"]
    assert named["pct_diff"] == pytest.approx(0.0)  # the nearest of any series is the wrong series
    assert named["named_status"] == "identified" and named["named_series_found"] == "b"
    assert named["named_digitized"] == pytest.approx(8.0) and named["named_pct_span_diff"] == pytest.approx(30.0)
    assert unknown["named_status"] == "not_identified" and unknown.get("named_pct_diff") is None
    block = summary["reference_values"]["explicit"]
    assert block["n_named_compared"] == 1 and block["named_n_within_pct_value"] == 0


@pytest.mark.parametrize("split, meaning", [("dev", "in-sample"), ("holdout_touched", "used during development; not out-of-sample"), ("holdout", "out-of-sample")])
def test_census_report_states_the_split_and_its_meaning(tmp_path, split, meaning):
    entries = [{"pdf": "[1] paper one.pdf", "corpus": "test", "figures": [census_figure("Fig. 1", [census_panel()])]}]
    census = tmp_path / "census_x.json"
    census.write_text(json.dumps(entries), encoding="utf-8")
    split_file = tmp_path / "split.json"
    lists = {"dev": [], "holdout": [], "holdout_touched": []}
    lists[split] = ["[1] paper one.pdf"]
    split_file.write_text(json.dumps(lists), encoding="utf-8")
    out = tmp_path / "out"
    write_export(out, "[1] paper one", [found_panel()], [])
    summary = evaluate_census(out, [census], split_file, split)
    assert summary["split"] == split and summary["n_pdfs"] == 1
    head = (out / "census_report.md").read_text(encoding="utf-8").splitlines()[:4]
    assert any(f"Split: `{split}`" in line and meaning in line for line in head)


def test_census_split_names_are_exactly_the_three_and_never_mixed(tmp_path):
    entries = [{"pdf": name, "corpus": "test", "figures": []} for name in ("[1] a.pdf", "[2] b.pdf", "[3] c.pdf")]
    census = tmp_path / "census_x.json"
    census.write_text(json.dumps(entries), encoding="utf-8")
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps({"dev": ["[1] a.pdf"], "holdout": ["[2] b.pdf"], "holdout_touched": ["[3] c.pdf"], "notes": {}}), encoding="utf-8")
    assert [e["pdf"] for e in load_census_split([census], split_file, "holdout_touched")] == ["[3] c.pdf"]
    assert [e["pdf"] for e in load_census_split([census], split_file, "dev")] == ["[1] a.pdf"]
    for bad in ("notes", "train", "all", "dev+holdout"):
        with pytest.raises(ValueError):
            load_census_split([census], split_file, bad)
    split_file.write_text(json.dumps({"dev": ["[1] a.pdf", "[2] b.pdf"], "holdout": ["[2] b.pdf"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one split"):
        load_census_split([census], split_file, "dev")


def test_the_real_split_file_defines_the_three_splits_without_overlap():
    split = json.loads((Path(ev.default_gold_dir()) / "split.json").read_text(encoding="utf-8"))
    assert set(ev.CENSUS_SPLITS) <= set(split)
    names = [name for key in ev.CENSUS_SPLITS for name in split[key]]
    assert len(names) == len(set(names))
