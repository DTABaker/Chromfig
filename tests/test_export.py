"""What a user sees: CSV, metadata, overlays, summary, failures and manifest (repair round 6).

Each test pins one rule of the export: printed multipliers are carried, never applied;
extrapolated points are marked; the calibration is described as it was obtained; review
reasons, failures rows and the manifest leave nothing out; a CSV never exists without its
metadata; the overlay does not join points across a gap.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pymupdf
import pytest

from chromfig import export, pipeline
from chromfig.config import PipelineConfig, load_config
from chromfig.export import (
    CSV_COLUMNS,
    FAILURE_COLUMNS,
    POINT_FLAG_MEANINGS,
    UNKNOWN_FACTOR,
    calibration_basis,
    write_figure_outputs,
    write_run_outputs,
)
from chromfig.figures import LocateReport, UnplacedItem
from chromfig.flags import FLAG_DEFINITIONS, make_flag
from chromfig.models import Axis, AxisCalibration, FigureCandidate, FigureRaster, FigureResult, Panel, QualityFlag, Series, Tick
from chromfig.overlay import _uncertain_stretches, _with_gaps, write_overlay
from chromfig.pipeline import _set_status, apply_calibration, panel_outcome, process_figure, process_paths

PROVENANCE = {"path": "C:/papers/p.pdf", "file_name": "p.pdf", "sha256": "ab" * 32, "size_bytes": 1, "page_count": 1, "metadata": {}}


def cal(slope: float, intercept: float, scale: str = "linear", method: str = "tick_labels", **kwargs: Any) -> AxisCalibration:
    return AxisCalibration(scale=scale, slope=slope, intercept=intercept, method=method, n_ticks_used=kwargs.pop("n", 3), rms_px=kwargs.pop("rms", 0.5), max_abs_px=kwargs.pop("largest", 1.0), **kwargs)


def make_axis(orientation: str, calibration: Optional[AxisCalibration], role: str = "primary", **kwargs: Any) -> Axis:
    side = "bottom" if orientation == "x" else ("left" if role == "primary" else "right")
    return Axis(orientation=orientation, side=side, role=role, calibration=calibration, line_pos=300.0 if orientation == "x" else 50.0, line_start=50.0, line_end=450.0, **kwargs)


def make_series(u: Any, v: Any, **kwargs: Any) -> Series:
    return Series(kwargs.pop("series_id", "s1"), kwargs.pop("series_type", "continuous_curve"), np.asarray(u, float), np.asarray(v, float), **kwargs)


def make_panel(x_axis: Axis, y_axes: list[Axis], items: list[Series], panel_id: str = "main") -> Panel:
    made = Panel(panel_id=panel_id, bbox=(20.0, 10.0, 480.0, 340.0), plot_rect=(50.0, 100.0, 450.0, 300.0), axes=[x_axis, *y_axes])
    made.series = items
    apply_calibration(items, made)
    return made


def figure(*panels: Panel, status: str = "digitized") -> FigureResult:
    cand = FigureCandidate(figure_key="p001_fig01", pdf_path="p.pdf", page_number=1, page_size_pt=(600.0, 800.0), bbox_pt=(0.0, 0.0, 500.0, 400.0), figure_number="1", figure_label="Fig. 1")
    return FigureResult(candidate=cand, status=status, panels=list(panels), render_dpi=300.0)


def raster() -> FigureRaster:
    return FigureRaster(rgb=np.full((400, 500, 3), 255, dtype=np.uint8), dpi=300.0, origin_pt=(0.0, 0.0))


def write(result: FigureResult, out: Path, image: Optional[FigureRaster] = None) -> Path:
    write_figure_outputs(result, image or raster(), out, PROVENANCE, PipelineConfig(), stem="paper")
    return out / "paper"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metadata(root: Path) -> dict[str, Any]:
    return json.loads((root / "metadata" / "p001_fig01.json").read_text(encoding="utf-8"))


def plain_panel(items: Optional[list[Series]] = None, **x_kwargs: Any) -> Panel:
    return make_panel(make_axis("x", cal(0.1, 0.0), **x_kwargs), [make_axis("y", cal(-1.0, 300.0))], items or [make_series([100.0, 200.0], [150.0, 200.0])])


# ---------------------------------------------------------------------------
# (1) Multipliers and calibration, exported as the axis carries them
# ---------------------------------------------------------------------------


def test_csv_states_the_printed_multiplier_next_to_the_unit_and_never_applies_it(tmp_path: Path) -> None:
    x_axis = make_axis("x", cal(0.1, 0.0), unit="g/mol", multiplier="×10^3", multiplier_source="title", multiplier_factor=1e3, multiplier_value_factor=1e3, multiplier_meaning="quantity = printed value x 1000")
    y_axis = make_axis("y", cal(-1.0, 300.0), unit="mV", multiplier="x10^-2", multiplier_source="axis_end", multiplier_factor=1e-2, multiplier_value_factor=None)
    made = make_panel(x_axis, [y_axis], [make_series([100.0, 200.0], [150.0, 200.0])])
    rows = read_csv(write(figure(made), tmp_path) / "data" / "p001_fig01.csv")
    assert list(rows[0]) == list(CSV_COLUMNS)
    first = rows[0]
    assert float(first["x"]) == pytest.approx(10.0), "the factor must never be applied"
    assert (first["x_unit"], first["x_multiplier"], first["x_multiplier_value_factor"]) == ("g/mol", "×10^3", "1000")
    # an undecided direction is exported as unknown, never as 1
    assert (first["y_unit"], first["y_multiplier"], first["y_multiplier_value_factor"]) == ("mV", "x10^-2", UNKNOWN_FACTOR)


def test_csv_multiplier_columns_are_empty_without_a_multiplier_or_for_relative_y(tmp_path: Path) -> None:
    y_axis = make_axis("y", None, multiplier="x10^3", multiplier_value_factor=1e3)  # uncalibrated: y is a fraction of the plot height
    made = make_panel(make_axis("x", cal(0.1, 0.0)), [y_axis], [make_series([100.0, 200.0], [150.0, 200.0])])
    rows = read_csv(write(figure(made, status="partial"), tmp_path) / "data" / "p001_fig01.csv")
    assert {(r["x_multiplier"], r["x_multiplier_value_factor"], r["y_multiplier"], r["y_multiplier_value_factor"]) for r in rows} == {("", "", "", "")}


def test_metadata_carries_every_multiplier_field_and_the_labelled_range(tmp_path: Path) -> None:
    x_axis = make_axis("x", cal(0.1, 0.0), multiplier="(×10⁴)", multiplier_source="title", multiplier_factor=1e4, multiplier_value_factor=None, multiplier_meaning="direction unknown", labelled_range=(5.0, 15.0))
    entry = metadata(write(figure(make_panel(x_axis, [make_axis("y", cal(-1.0, 300.0))], [make_series([100.0], [150.0])])), tmp_path))["panels"][0]["axes"][0]
    assert entry["multiplier"] == "(×10⁴)" and entry["multiplier_applied"] is False
    assert (entry["multiplier_source"], entry["multiplier_factor"], entry["multiplier_value_factor"]) == ("title", 1e4, None)
    assert entry["multiplier_value_factor_known"] is False and entry["multiplier_meaning"] == "direction unknown"
    assert entry["labelled_range"] == [5.0, 15.0]


def test_a_non_finite_value_factor_is_unknown_in_the_csv_and_the_metadata_alike(tmp_path: Path) -> None:
    """Checker's correction (repair round 6): a NaN factor was 'unknown' in the CSV but 'known' in the metadata."""
    y_axis = make_axis("y", cal(-0.5, 200.0), unit="mAU", multiplier="10^2", multiplier_value_factor=float("nan"))
    root = write(figure(make_panel(make_axis("x", cal(0.05, 1.0)), [y_axis], [make_series([60.0, 120.0], [180.0, 260.0])])), tmp_path)
    assert read_csv(root / "data" / "p001_fig01.csv")[0]["y_multiplier_value_factor"] == UNKNOWN_FACTOR
    entry = metadata(root)["panels"][0]["axes"][1]
    assert entry["multiplier_value_factor"] is None and entry["multiplier_value_factor_known"] is False


def test_points_beyond_the_labelled_ticks_are_marked_with_their_extent() -> None:
    # labelled ticks 10..20 at u = 100..200 (slope 0.1); the curve runs from u = 80 to u = 230
    x_axis = make_axis("x", cal(0.1, 0.0), labelled_range=(10.0, 20.0))
    item = make_series([80.0, 100.2, 150.0, 200.4, 230.0], [150.0] * 5)
    made = make_panel(x_axis, [make_axis("y", cal(-1.0, 300.0))], [item])
    assert item.point_flags == ["x_beyond_labelled_range", "", "", "", "x_beyond_labelled_range"], "within half a pixel of a labelled tick is not beyond"
    flag = next(f for f in item.flags if f.code == "values_beyond_labelled_range")
    extent = flag.details["extents"][0]
    assert extent["axis"] == "x" and extent["n_points"] == 2
    assert extent["beyond_low"] == pytest.approx(2.0) and extent["beyond_high"] == pytest.approx(3.0)
    assert extent["beyond_fraction_of_labelled_span"] == pytest.approx(0.3)
    assert FLAG_DEFINITIONS["values_beyond_labelled_range"][0] == "info"
    assert not any(f.code == "values_far_beyond_labelled_range" for f in item.flags)
    apply_calibration(item, made)  # a second call recomputes, it does not pile codes or flags up
    assert item.point_flags[0] == "x_beyond_labelled_range"
    assert sum(f.code == "values_beyond_labelled_range" for f in item.flags) == 1


def test_values_far_beyond_the_labelled_ticks_raise_a_warning_that_asks_for_review() -> None:
    x_axis = make_axis("x", cal(0.1, 0.0), labelled_range=(10.0, 12.0))  # labelled span 2, data reach 25
    item = make_series([100.0, 250.0], [150.0, 150.0])
    made = make_panel(x_axis, [make_axis("y", cal(-1.0, 300.0))], [item])
    assert any(f.code == "values_far_beyond_labelled_range" for f in item.flags)
    assert "series s1: values_far_beyond_labelled_range" in panel_outcome(made).review_reasons
    assert not any("values_beyond_labelled_range" in r for r in panel_outcome(made).review_reasons), "the info flag alone is no reason for review"


def test_beyond_labelled_range_on_a_log_axis_is_measured_in_decades() -> None:
    # log10(y) = -0.01 v + 7: v = 300 -> 1e4, v = 200 -> 1e5, v = 100 -> 1e6
    y_axis = make_axis("y", cal(-0.01, 7.0, "log10"), labelled_range=(1e4, 1e5))
    item = make_series([100.0, 100.0], [250.0, 150.0])
    make_panel(make_axis("x", cal(0.1, 0.0)), [y_axis], [item])
    extent = next(f for f in item.flags if f.code == "values_beyond_labelled_range").details["extents"][0]
    assert extent["axis"] == "y" and extent["extent_unit"] == "decades (log10)"
    assert extent["beyond_high"] == pytest.approx(0.5) and extent["beyond_fraction_of_labelled_span"] == pytest.approx(0.5)
    assert item.point_flags == ["", "y_beyond_labelled_range"]


def test_a_single_label_log_lattice_gets_no_beyond_range_codes_and_its_axis_flag_carries_the_doubt() -> None:
    """Regression: labelled_range of a lattice axis is one value, so every point off it was called an extrapolation."""
    # log10(y) = -0.01 v + 7, one label 1e5 at v = 200; the lattice of unlabelled ticks spans v = 100..300
    lattice = cal(-0.01, 7.0, "log10", method="log_lattice_single_label")
    y_axis = make_axis("y", lattice, labelled_range=(1e5, 1e5), flags=[make_flag("log_calibration_single_label", scope="axis")])
    item = make_series([100.0, 100.0, 100.0], [120.0, 200.0, 290.0])
    made = make_panel(make_axis("x", cal(0.1, 0.0)), [y_axis], [item])
    assert not any(flag.code.startswith("values_") and "beyond" in flag.code for flag in item.flags)
    assert not any("beyond" in codes for codes in (item.point_flags or []))
    assert any("log_calibration_single_label" in reason for reason in panel_outcome(made).review_reasons)
    # a lattice with several labels consistent with it (calibrate._finish_lattice keeps them all) is not measured either
    wide = make_axis("y", cal(-0.01, 7.0, "log10", method="log_lattice_single_label"), labelled_range=(1e4, 1e5))
    spread = make_series([100.0, 100.0], [120.0, 290.0])
    make_panel(make_axis("x", cal(0.1, 0.0)), [wide], [spread])
    assert not any("beyond" in flag.code for flag in spread.flags) and not any("beyond" in c for c in (spread.point_flags or []))
    # checker's correction (repair round 7): a single-label lattice copied to another panel (method shared:<panel>,
    # labelled_range inherited) used to call every point off the one label an extrapolation
    copied = make_axis("y", cal(-0.01, 7.0, "log10", method="shared:b"), labelled_range=(1e5, 1e5))
    other = make_series([100.0, 100.0], [120.0, 290.0])
    make_panel(make_axis("x", cal(0.1, 0.0)), [copied], [other])
    assert not any("beyond" in flag.code for flag in other.flags) and not any("beyond" in c for c in (other.point_flags or []))
    # a lattice with several labels copied to another panel: the copy carries the source's doubt as a flag
    # (axes._share_calibrations) and is recognised by it; the same copy of a fitted axis is still measured
    carried = make_flag("log_calibration_single_label", scope="axis", source_panel="b", carried_from_source=True)
    copied_wide = make_axis("y", cal(-0.01, 7.0, "log10", method="shared:b"), labelled_range=(1e4, 1e5), flags=[carried])
    far = make_series([100.0, 100.0], [120.0, 290.0])
    make_panel(make_axis("x", cal(0.1, 0.0)), [copied_wide], [far])
    assert not any("beyond" in flag.code for flag in far.flags) and not any("beyond" in c for c in (far.point_flags or []))
    copied_fit = make_axis("y", cal(-0.01, 7.0, "log10", method="shared:b"), labelled_range=(1e4, 1e5))
    still = make_series([100.0, 100.0], [120.0, 290.0])
    make_panel(make_axis("x", cal(0.1, 0.0)), [copied_fit], [still])
    assert any(flag.code == "values_beyond_labelled_range" for flag in still.flags)
    # control: a fitted log axis whose labels span 1e4..1e5 is still measured (the rule follows the method and the span)
    fitted = make_axis("y", cal(-0.01, 7.0, "log10"), labelled_range=(1e4, 1e5))
    measured = make_series([100.0, 100.0], [120.0, 290.0])
    make_panel(make_axis("x", cal(0.1, 0.0)), [fitted], [measured])
    assert any(flag.code == "values_beyond_labelled_range" for flag in measured.flags)


def test_a_panel_whose_audit_crashed_is_sent_to_review(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: audit_failed was info, so a panel whose safety net did not run was called digitized."""
    made = plain_panel()
    assert panel_outcome(made).state == "digitized"
    monkeypatch.setattr(pipeline, "audit_panel", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("audit exploded")))
    pipeline._audit_panel(made, [made], raster(), [], PipelineConfig())
    flag = next(f for f in made.flags if f.code == "audit_failed")
    assert flag.severity == "warning" and FLAG_DEFINITIONS["audit_failed"][0] == "warning"
    outcome = panel_outcome(made)
    assert outcome.state == "doubtful" and "panel: audit_failed" in outcome.review_reasons


def test_calibration_residual_is_also_given_in_data_units(tmp_path: Path) -> None:
    y_axis = make_axis("y", cal(-0.01, 7.0, "log10", rms=2.0, largest=5.0))
    made = make_panel(make_axis("x", cal(0.1, 0.0, rms=0.5, largest=1.0), unit="mL"), [y_axis], [make_series([100.0], [150.0])])
    x_entry, y_entry = metadata(write(figure(made), tmp_path))["panels"][0]["axes"]
    assert x_entry["residual_data"] == {"kind": "printed_units", "rms": pytest.approx(0.05), "max_abs": pytest.approx(0.1), "unit": "mL", "multiplier_applied": False, "source": "this axis"}
    assert y_entry["residual_data"]["kind"] == "log10_decades"
    assert y_entry["residual_data"]["rms_decades"] == pytest.approx(0.02) and y_entry["residual_data"]["max_abs_factor"] == pytest.approx(10 ** 0.05)
    assert x_entry["residual_source"] == y_entry["residual_source"] == y_entry["residual_data"]["source"] == "this axis"


def test_residual_of_a_copied_calibration_names_the_axis_it_was_measured_on(tmp_path: Path) -> None:
    """Regression: on a shared:<panel> axis the residual is the source axis's fit, and the metadata must say so."""
    x_axis = make_axis("x", cal(0.1, 0.0, method="shared:b", rms=0.5, largest=1.0), unit="mL")
    made = make_panel(x_axis, [make_axis("y", cal(-1.0, 300.0))], [make_series([100.0], [150.0])])
    entry = metadata(write(figure(made), tmp_path))["panels"][0]["axes"][0]
    for text in (entry["residual_source"], entry["residual_data"]["source"]):
        assert "panel b" in text and "copied" in text and "own ticks were not fitted" in text
    assert entry["residual_data"]["rms"] == pytest.approx(0.05), "the value itself is unchanged; only its source is stated"


@pytest.mark.parametrize(
    "method, notes, expected, forbidden",
    [
        ("tick_labels", "", "least-squares fit", None),
        ("log_lattice_single_label", "lattice anchored on the label 1e+05", "not from a fit of labelled ticks", "least-squares"),
        ("shared:a", "copied from the x axis of panel a (method there: tick_labels); not fitted on this axis's own ticks", "copied from the aligned x axis of panel a", "least-squares"),
        ("tick_labels+decimal_shift:1", "fitted on the printed integers, then divided by 10^1", "divided by 10^1", None),
        ("census_simulated", "", "calibration method 'census_simulated'", "least-squares"),
    ],
)
def test_value_transform_describes_the_calibration_as_it_was_obtained(tmp_path: Path, method: str, notes: str, expected: str, forbidden: Optional[str]) -> None:
    x_axis = make_axis("x", cal(0.1, 0.0, method=method, notes=notes))
    basis = calibration_basis(x_axis)
    assert expected in basis and (notes in basis if notes else True)
    assert forbidden is None or forbidden not in basis
    made = make_panel(x_axis, [make_axis("y", cal(-1.0, 300.0))], [make_series([100.0], [150.0])])
    meta = metadata(write(figure(made), tmp_path))
    assert meta["panels"][0]["axes"][0]["value_transform"]["basis"] == basis
    assert "least-squares fit on the labelled ticks (ticks" not in meta["coordinate_transformations"]["pixel_to_value"], "no blanket claim of a fit"


def test_value_transform_names_label_centre_positions() -> None:
    ticks = [Tick(100.0, value=10.0, label="10", used_in_fit=True, position_source="label_center"), Tick(200.0, value=20.0, label="20", used_in_fit=True)]
    assert "label centres" in calibration_basis(make_axis("x", cal(0.1, 0.0), ticks=ticks))


# ---------------------------------------------------------------------------
# (2) Vector points and per-point codes, described truthfully
# ---------------------------------------------------------------------------


def test_metadata_describes_vector_points_and_documents_the_point_codes(tmp_path: Path) -> None:
    item = make_series([100.0, 150.0, 200.0], [150.0, 160.0, 170.0], extraction="vector", point_flags=["", "bezier_sample", "gap_before_hidden;made_up_code"])
    meta = metadata(write(figure(plain_panel([item])), tmp_path))
    text = meta["coordinate_transformations"]["vector_series"]
    assert "PDF path vertices mapped" not in text
    assert "bezier_sample" in text and "vector_path_flattened" in text and "clipped_at_plot_limit" in text
    meanings = meta["point_flags"]["meanings"]
    assert set(meanings) == {"bezier_sample", "gap_before_hidden", "made_up_code"}
    assert meanings["bezier_sample"] == POINT_FLAG_MEANINGS["bezier_sample"] and "Bezier" in meanings["bezier_sample"]
    assert meanings["made_up_code"] == "not documented in this version of chromfig"
    assert meta["point_flags"]["separator"] == ";"


def test_raster_and_pipeline_point_codes_are_documented() -> None:
    for code in ("overlap", "apex_corrected", "occluded", "dense_marker", "low_confidence", "identity_uncertain", "error_bar_not_exported",
                 "x_beyond_labelled_range", "y_beyond_labelled_range", "bezier_sample", "clipped_at_plot_limit", "gap_before_clipped", "gap_before_hidden", "marker_overlap"):
        assert POINT_FLAG_MEANINGS.get(code), code


# ---------------------------------------------------------------------------
# (3) Review reasons
# ---------------------------------------------------------------------------


def corroborated_panel() -> Panel:
    return make_panel(make_axis("x", cal(0.1, 0.0, n=6)), [make_axis("y", cal(-1.0, 300.0, n=6))], [make_series([100.0, 200.0], [150.0, 200.0])])


@pytest.mark.parametrize("code, where", [
    ("tick_label_reading_ambiguous", "axis"),  # on a fit of six labels: both readings fit, the fit cannot expose it
    ("axis_multiplier_suspected", "axis"),
    ("axis_title_partly_unread", "axis"),
    ("secondary_y_promoted", "panel"),
])
def test_new_warning_codes_make_the_panel_doubtful(code: str, where: str) -> None:
    made = corroborated_panel()
    target = made.axes[0].flags if where == "axis" else made.flags
    target.append(make_flag(code, scope=where))
    outcome = panel_outcome(made)
    assert outcome.state == "doubtful"
    assert any(reason.endswith(code) for reason in outcome.review_reasons)


@pytest.mark.parametrize("code", ["tick_label_reading_chosen", "render_resolution_reduced", "vector_markers_overlap", "ocr_disabled", "values_beyond_labelled_range"])
def test_info_codes_do_not_ask_for_review(code: str) -> None:
    made = corroborated_panel()
    made.axes[0].flags.append(make_flag(code, scope="axis"))
    made.flags.append(make_flag(code, scope="panel"))
    made.series[0].flags.append(make_flag(code, scope="series"))
    result = figure(made)
    result.flags.append(make_flag(code))
    _set_status(result, True)
    assert result.status == "digitized" and not result.review_recommended


def test_a_warning_code_unknown_to_this_module_still_reaches_review_reasons(tmp_path: Path) -> None:
    made = corroborated_panel()
    made.series[0].flags.append(QualityFlag("marker_evidence_weak", "warning", "added by another module", "series"))
    result = figure(made)
    _set_status(result, True)
    assert result.review_recommended and "panel main, series s1: marker_evidence_weak" in result.review_reasons
    write(result, tmp_path / "figs")
    write_run_outputs({"p.pdf": [result]}, tmp_path, PipelineConfig())
    row = read_csv(tmp_path / "summary.csv")[0]
    assert row["review_recommended"] == "yes" and "marker_evidence_weak" in row["review_reasons"].split(";")
    assert "| marker_evidence_weak | warning | 1 |" in (tmp_path / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("code", ["pdf_damaged", "possible_missing_panel"])
def test_candidate_warnings_send_an_exported_figure_to_review(code: str, tmp_path: Path) -> None:
    result = figure(corroborated_panel())
    result.flags.append(make_flag(code))
    _set_status(result, True)
    assert result.review_recommended and f"figure: {code}" in result.review_reasons
    write_run_outputs({"p.pdf": [result]}, tmp_path, PipelineConfig())
    assert code in read_csv(tmp_path / "summary.csv")[0]["review_reasons"].split(";")


# ---------------------------------------------------------------------------
# (4) Nothing disappears silently
# ---------------------------------------------------------------------------


def unplaced(kind: str, code: str, **kwargs: Any) -> dict[str, Any]:
    return {"kind": kind, "page_number": kwargs.pop("page", 2), "bbox_pt": [10.0, 20.0, 300.0, 400.0], "reason_code": code, "reason": kwargs.pop("reason", f"because {code}"), "figure_label": kwargs.pop("label", None), "figure_number": None, "caption": "", "is_scheme": False}


def test_failures_rows_for_orphan_captions_and_rejected_regions_but_not_mastheads(tmp_path: Path) -> None:
    record = {
        "path": "p.pdf", "file_name": "p.pdf", "output_dir": "p", "n_candidates": 1,
        "unplaced": [
            unplaced("orphan_caption", "no_figure_region", label="Fig. 4", reason="no figure region was found for this caption"),
            unplaced("rejected_region", "masthead_band", page=1),
            unplaced("rejected_region", "table_like_rules"),
        ],
        "pdf_health": {"repaired": False, "content_errors": 0, "n_warnings": 0, "warnings": []},
    }
    write_run_outputs({"p.pdf": []}, tmp_path, PipelineConfig(), pdf_records={"p.pdf": record})
    rows = read_csv(tmp_path / "failures.csv")
    assert list(rows[0]) == list(FAILURE_COLUMNS)
    assert [(r["kind"], r["status"], r["page"], r["figure_label"]) for r in rows] == [("orphan_caption", "failed", "2", "Fig. 4"), ("rejected_region", "rejected", "2", "")]
    assert "no figure region" in rows[0]["reason"] and rows[1]["reason"].startswith("table_like_rules:")
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert [item["reason_code"] for item in manifest["pdfs"][0]["unplaced"]] == ["no_figure_region", "masthead_band", "table_like_rules"], "the manifest keeps every item"


def test_damaged_pdf_without_figures_gets_a_failures_row_counting_messages(tmp_path: Path) -> None:
    health = {"repaired": True, "content_errors": 7, "n_warnings": 9, "warnings": ["format error: ..."]}
    records = {
        "a.pdf": {"file_name": "a.pdf", "output_dir": "a", "n_candidates": 0, "unplaced": [], "pdf_health": health},
        "b.pdf": {"file_name": "b.pdf", "output_dir": "b", "n_candidates": 2, "unplaced": [], "pdf_health": health},  # its figures carry pdf_damaged
    }
    write_run_outputs({"a.pdf": [], "b.pdf": []}, tmp_path, PipelineConfig(), pdf_records=records)
    rows = read_csv(tmp_path / "failures.csv")
    assert [(r["pdf_file"], r["kind"], r["status"]) for r in rows] == [("a.pdf", "pdf_damaged", "failed")]
    assert "MuPDF repaired the file" in rows[0]["reason"] and "7 MuPDF content-loading messages" in rows[0]["reason"]
    assert "content streams" not in rows[0]["reason"]


def blank_pdf(path: Path) -> None:
    doc = pymupdf.open()
    doc.new_page(width=600, height=800)
    doc.save(path)
    doc.close()


class _Reader:
    available = False
    failures = 0
    name = "tesseract"

    def versions(self) -> dict[str, Optional[str]]:
        return {"ocr_engine": "tesseract", "tesseract": "5.0", "rapidocr": None, "onnxruntime": None}

    def binary_paths(self) -> dict[str, Optional[str]]:
        return {"tesseract_path": "C:/tools/tesseract.exe"}


def test_run_records_the_locate_report_engine_check_and_binary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "damaged.pdf"
    blank_pdf(pdf)
    report = LocateReport(
        candidates=[],
        unplaced=[UnplacedItem("orphan_caption", 1, (10.0, 600.0, 500.0, 640.0), "no_figure_region", "no figure region was found", "Fig. 2", "2", "Fig. 2 Chromatograms")],
        pdf={"repaired": False, "content_errors": 3, "n_warnings": 3, "warnings": ["cannot load content stream"]},
    )
    calls: dict[str, Any] = {}
    monkeypatch.setattr(pipeline, "locate_figures_report", lambda doc, path, cfg, ocr: report)
    monkeypatch.setattr(pipeline, "require_engine", lambda name, ocr_cfg=None: calls.setdefault("require_engine", (name, ocr_cfg)))
    monkeypatch.setattr(pipeline, "make_reader", lambda cfg: _Reader())
    cfg = PipelineConfig()
    out = tmp_path / "out"
    assert process_paths([pdf], out, cfg) == {str(pdf.resolve()): []}
    assert calls["require_engine"] == ("tesseract", cfg.ocr), "an explicit Tesseract path must be checked before any work"
    rows = read_csv(out / "failures.csv")
    assert [(r["kind"], r["figure_label"]) for r in rows] == [("orphan_caption", "Fig. 2"), ("pdf_damaged", "")]
    assert "3 MuPDF content-loading messages" in rows[1]["reason"]
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    record = manifest["pdfs"][0]
    assert record["pdf_health"]["content_errors"] == 3 and record["pdf_damaged"] is True
    assert record["unplaced"][0]["figure_label"] == "Fig. 2"
    assert manifest["ocr_binary_paths"] == {"tesseract_path": "C:/tools/tesseract.exe"}


def test_selection_keeps_only_the_unplaced_items_it_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    report = LocateReport(candidates=[], unplaced=[
        UnplacedItem("orphan_caption", 1, (0.0, 0.0, 1.0, 1.0), "no_figure_region", "r", "Fig. 2", "2"),
        UnplacedItem("orphan_caption", 1, (0.0, 0.0, 1.0, 1.0), "no_figure_region", "r", "Fig. 5", "5"),
        UnplacedItem("rejected_region", 1, (0.0, 0.0, 1.0, 1.0), "few_vector_paths", "r"),
        UnplacedItem("orphan_caption", 3, (0.0, 0.0, 1.0, 1.0), "no_figure_region", "r", "Fig. 7", "7"),
    ])
    monkeypatch.setattr(pipeline, "locate_figures_report", lambda doc, path, cfg, ocr: report)
    out = tmp_path / "out"
    process_paths([pdf], out, load_config({"use_ocr": False}), figure="Fig. 5")
    assert [r["figure_label"] for r in read_csv(out / "failures.csv")] == ["Fig. 5"]
    process_paths([pdf], out, load_config({"use_ocr": False}), pages={1})
    assert [r["kind"] for r in read_csv(out / "failures.csv")] == ["orphan_caption", "orphan_caption", "rejected_region"]


def test_born_digital_words_are_read_with_the_run_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    seen: list[Any] = []
    monkeypatch.setattr(pipeline, "render_figure", lambda doc, cand, cfg: raster())
    monkeypatch.setattr(pipeline, "has_axis_structure", lambda *a, **k: True)
    monkeypatch.setattr(pipeline, "pdf_tokens_for_figure", lambda doc, cand, rendered, cfg=None: seen.append(cfg) or [])
    monkeypatch.setattr(pipeline, "detect_panels", lambda *a, **k: [])
    cfg = load_config({"use_ocr": False, "figures": {"stage": {"figure_timeout_s": 12.0}}})
    doc = pymupdf.open(pdf)
    try:
        process_figure(doc, figure().candidate, cfg, None)
    finally:
        doc.close()
    assert seen == [cfg.figures]


# ---------------------------------------------------------------------------
# (5) A CSV never exists without its metadata
# ---------------------------------------------------------------------------


def test_failed_metadata_leaves_no_csv_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(data: Any) -> str:
        raise ValueError("cannot serialise")

    monkeypatch.setattr(export, "_dump_json", broken)
    result = figure(plain_panel())
    with pytest.raises(ValueError):
        write(result, tmp_path)
    root = tmp_path / "paper"
    assert not list(root.glob("data/*")) and not list(root.glob("metadata/*"))
    assert "csv" not in result.outputs and "metadata" not in result.outputs
    assert "cannot serialise" in result.outputs["write_error"]


def test_a_failed_rename_of_the_metadata_removes_the_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = export.os.replace

    def replace(src: Any, dst: Any) -> None:
        if str(dst).endswith(".json"):
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(export.os, "replace", replace)
    result = figure(plain_panel())
    with pytest.raises(OSError):
        write(result, tmp_path)
    root = tmp_path / "paper"
    assert not list(root.glob("data/*")) and not list(root.glob("metadata/*"))


def test_a_failed_write_is_recorded_as_a_failed_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    cand = figure().candidate
    monkeypatch.setattr(pipeline, "locate_figures_report", lambda doc, path, cfg, ocr: LocateReport([cand]))
    monkeypatch.setattr(pipeline, "_digitize", lambda doc, c, cfg, ocr: pipeline._Work(figure(plain_panel()), raster()))
    monkeypatch.setattr(export, "_dump_json", lambda data: (_ for _ in ()).throw(ValueError("cannot serialise")))
    out = tmp_path / "out"
    results = pipeline.process_pdf(pdf, out, load_config({"use_ocr": False}))
    assert results[0].status == "failed" and "writing outputs" in results[0].status_reason
    assert not list(out.glob("*/data/*.csv"))


def test_a_failed_csv_write_withdraws_the_overlay_but_keeps_the_figure_crop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the overlay drew coordinates that were then not exported; it stayed on disk and in outputs."""
    def half_csv(result: Any, path: Path) -> None:
        path.write_text("figure_key,partial\n", encoding="utf-8")
        raise OSError("disk full (injected)")

    monkeypatch.setattr(export, "_write_csv", half_csv)
    result = figure(plain_panel())
    with pytest.raises(OSError):
        write(result, tmp_path)
    root = tmp_path / "paper"
    assert not list(root.glob("overlays/*")) and "overlay" not in result.outputs
    assert not list(root.glob("data/*")) and not list(root.glob("metadata/*"))
    assert (root / "figures" / "p001_fig01.png").exists() and "figure_png" in result.outputs, "the source image may stay"
    assert "disk full" in result.outputs["write_error"]


def test_after_a_failed_write_the_run_tables_name_no_overlay_and_list_the_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    cand = figure().candidate
    monkeypatch.setattr(pipeline, "locate_figures_report", lambda doc, path, cfg, ocr: LocateReport([cand]))
    monkeypatch.setattr(pipeline, "_digitize", lambda doc, c, cfg, ocr: pipeline._Work(figure(plain_panel()), raster()))
    monkeypatch.setattr(export, "_write_csv", lambda result, path: (_ for _ in ()).throw(OSError("disk full (injected)")))
    out = tmp_path / "out"
    process_paths([pdf], out, load_config({"use_ocr": False}))  # in-process, so that the monkeypatches apply
    assert not list(out.glob("*/overlays/*"))
    (row,) = read_csv(out / "summary.csv")
    assert row["status"] == "failed" and row["overlay"] == "" and row["csv"] == "" and row["metadata"] == ""
    (failure,) = read_csv(out / "failures.csv")
    assert failure["figure_key"] == "p001_fig01" and "writing outputs" in failure["reason"] and "disk full" in failure["reason"]


def test_metadata_of_an_earlier_run_does_not_survive_a_failed_rewrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(figure(plain_panel()), tmp_path)
    assert (tmp_path / "paper" / "metadata" / "p001_fig01.json").exists()
    monkeypatch.setattr(export, "_dump_json", lambda data: (_ for _ in ()).throw(ValueError("x")))
    with pytest.raises(ValueError):
        write(figure(plain_panel()), tmp_path)
    assert not (tmp_path / "paper" / "metadata" / "p001_fig01.json").exists()
    assert not (tmp_path / "paper" / "data" / "p001_fig01.csv").exists()


# ---------------------------------------------------------------------------
# (6) --no-ocr is reported as such
# ---------------------------------------------------------------------------


def test_switching_ocr_off_is_an_info_flag_not_a_missing_tesseract(tmp_path: Path) -> None:
    pdf = tmp_path / "p.pdf"
    blank_pdf(pdf)
    cand = figure().candidate
    cand.flags.append(make_flag("ocr_unavailable"))  # what figure location raises for a scanned page when no reader is passed
    doc = pymupdf.open(pdf)
    try:
        off = process_figure(doc, cand, load_config({"use_ocr": False}), None)
        on = process_figure(doc, figure().candidate, PipelineConfig(), None)
    finally:
        doc.close()
    codes = {flag.code: flag for flag in off.flags}
    assert "ocr_unavailable" not in codes and codes["ocr_disabled"].severity == "info"
    assert "switched off" in codes["ocr_disabled"].message and "Tesseract was not found" not in codes["ocr_disabled"].message
    assert any(flag.code == "ocr_unavailable" for flag in on.flags) or on.status == "unsupported"


# ---------------------------------------------------------------------------
# (7) Data-unit resolution from the axis each series uses
# ---------------------------------------------------------------------------


def test_data_per_px_comes_from_the_axis_the_series_uses() -> None:
    primary = make_series([100.0, 200.0], [150.0, 250.0], sampling={"y_data_per_px": 99.0})  # a stale value from an extraction route
    secondary = make_series([100.0, 200.0], [150.0, 250.0], series_id="s2", y_axis_role="secondary")
    unsure = make_series([100.0, 200.0], [150.0, 250.0], series_id="s3", y_axis_role="secondary", flags=[make_flag("secondary_assignment_uncertain", scope="series")])
    x_axis = make_axis("x", cal(0.1, 0.0), unit="mL", multiplier="x10")
    y_left = make_axis("y", cal(-2.0, 600.0), unit="mV")
    y_right = make_axis("y", cal(-0.01, 7.0, "log10"), role="secondary", unit="g/mol")
    make_panel(x_axis, [y_left, y_right], [primary, secondary, unsure])
    assert primary.sampling["x_data_per_px"] == pytest.approx(0.1) and primary.sampling["x_data_unit"] == "mL" and primary.sampling["x_data_multiplier"] == "x10"
    assert primary.sampling["y_data_per_px"] == pytest.approx(2.0) and primary.sampling["y_data_unit"] == "mV"
    expected = float(np.median([y_right.calibration.data_units_per_px(150.0), y_right.calibration.data_units_per_px(250.0)]))
    assert secondary.sampling["y_data_per_px"] == pytest.approx(expected) and secondary.sampling["y_data_unit"] == "g/mol"
    assert secondary.sampling["y_axis_role"] == "secondary"
    assert unsure.sampling["y_data_per_px"] is None and unsure.sampling["y_data_unit"] is None


def test_data_per_px_is_none_on_uncalibrated_axes() -> None:
    item = make_series([100.0, 200.0], [150.0, 250.0])
    make_panel(make_axis("x", None), [make_axis("y", None)], [item])
    assert item.sampling["x_data_per_px"] is None and item.sampling["y_data_per_px"] is None


# ---------------------------------------------------------------------------
# (8) Overlay
# ---------------------------------------------------------------------------


def test_overlay_does_not_join_points_across_a_gap_code() -> None:
    item = make_series([100.0, 110.0, 300.0, 310.0, 320.0], [150.0] * 5, extraction="vector", sampling={"method": "vector_path_flattened"},
                       point_flags=["", "", "gap_before_hidden", "", "bezier_sample;gap_before_clipped"])
    u, v = _with_gaps(item)
    assert np.isnan(u).sum() == 2
    assert list(np.flatnonzero(np.isnan(u))) == [2, 5], "a break before each flagged point, none before the first"


def test_overlay_marks_identity_uncertain_points(tmp_path: Path) -> None:
    flags = ["", "", "identity_uncertain;low_confidence", "identity_uncertain", ""]
    item = make_series([100.0, 150.0, 200.0, 250.0, 300.0], [150.0, 160.0, 170.0, 180.0, 190.0], point_flags=flags, color_rgb=(255, 0, 0))
    du, dv = _uncertain_stretches(item)
    assert list(np.isfinite(du)) == [False, False, True, True, False]
    plain = make_series(item.u, item.v, color_rgb=(255, 0, 0))
    image = FigureRaster(rgb=np.zeros((400, 500, 3), dtype=np.uint8), dpi=300.0, origin_pt=(0.0, 0.0))  # dark ground: white dashes show
    write_overlay(figure(plain_panel([item])), image, tmp_path / "marked.png")
    write_overlay(figure(plain_panel([plain])), image, tmp_path / "plain.png")
    assert (tmp_path / "marked.png").read_bytes() != (tmp_path / "plain.png").read_bytes()
