"""Output files: per-figure crop, CSV, JSON metadata and overlay; run manifest, summary and report.

Files that describe results are byte-identical between runs on the same input. Anything
that varies from run to run (clock times, durations) appears only under the ``run`` key
of ``run_manifest.json``.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import platform
import re
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image

from . import __version__
from .audit import summarise as summarise_audits
from .config import PipelineConfig
from .flags import FLAG_DEFINITIONS
from .models import (
    DATA_STATUS,
    FIGURE_STATUSES,
    SCHEMA_VERSION,
    Axis,
    Classification,
    FigureRaster,
    FigureResult,
    Panel,
    QualityFlag,
    Series,
)
from .overlay import write_overlay
from .pdfio import pdf_provenance
from .textread import ENGINE_ROUTES
from .vector_series import POINT_FLAG_MEANINGS as VECTOR_POINT_FLAG_MEANINGS

__all__ = [
    "CSV_COLUMNS",
    "AUDIT_STATEMENT",
    "DATA_STATUS_STATEMENT",
    "RELATIVE_Y_UNIT",
    "SUMMARY_COLUMNS",
    "FAILURE_COLUMNS",
    "FAILURE_KINDS",
    "POINT_FLAG_MEANINGS",
    "UNKNOWN_FACTOR",
    "VECTOR_SERIES_STATEMENT",
    "calibration_basis",
    "exported_series",
    "output_name",
    "series_is_relative",
    "software_versions",
    "unplaced_failure_rows",
    "write_figure_outputs",
    "write_run_outputs",
]

log = logging.getLogger(__name__)

CSV_COLUMNS = (
    "figure_key", "panel_id", "series_id", "series_label", "series_type", "y_axis", "point_index",
    "x", "x_unit", "x_quantity", "y", "y_unit", "y_quantity",
    "y_err_low", "y_err_high", "x_err_low", "x_err_high", "x_px", "y_px", "point_flags", "data_status",
    # Printed scale multipliers of the axis, as read; never applied. x and y are in the scale of the
    # printed tick values, so with a multiplier x_unit / y_unit is not the unit of the numbers alone.
    # *_multiplier_value_factor: quantity = value * factor; "unknown" when the direction cannot be told.
    "x_multiplier", "x_multiplier_value_factor", "y_multiplier", "y_multiplier_value_factor",
)
UNKNOWN_FACTOR = "unknown"  # a multiplier whose direction (multiply or divide) could not be decided
SUMMARY_COLUMNS = (
    "pdf_file", "output_dir", "figure_key", "page", "figure_label", "figure_number", "status", "status_reason",
    "review_recommended", "review_reasons",
    "class_label", "class_subtype", "class_score", "extraction_method", "storage", "render_dpi", "deskew_deg",
    "n_panels", "n_panels_with_data", "n_series", "n_points", "n_series_not_exported", "n_warning_flags", "n_error_flags", "flags",
    "figure_png", "csv", "metadata", "overlay",
)
FAILURE_COLUMNS = ("pdf_file", "output_dir", "figure_key", "page", "figure_label", "status", "reason", "flags", "kind")
# What a failures.csv row stands for (column "kind"): a located figure that was not digitized, a PDF that
# could not be processed, a caption with no figure region, an uncaptioned plot-sized graphic that was not
# accepted as a figure, or a damaged PDF from which no figure was located.
FAILURE_KINDS = ("figure", "document", "orphan_caption", "rejected_region", "pdf_damaged")
# Rejected regions that are journal page furniture: recorded in the run manifest, not in failures.csv
# (every paper has one; a row per paper would bury the real omissions).
_FURNITURE_REJECTIONS = frozenset({"masthead_band"})
DATA_STATUS_STATEMENT = (
    "Every value is a digitized estimate of a coordinate drawn in a published figure. "
    "Values are not the original experimental data, and a drawn curve need not reveal "
    "the original measurements or their sampling interval."
)
RELATIVE_Y_UNIT = "fraction_of_plot_height"
# What the ink audit (audit.py) is and is not; stored in every metadata file (docs/DESIGN.md).
AUDIT_STATEMENT = (
    "The ink audit compares the exported series with the ink of the figure and can only add flags; it never "
    "changes values. It is a warning layer, not a validation: a panel without audit flags has not been shown "
    "to be correct, and a quiet audit never upgrades a status. Measured in-sample (thresholds were tuned on "
    "the same 11 reviewed PDFs and synthetic benchmark, before integration into this pipeline; the reserved "
    "PDFs have not been measured): it flagged 93 of 120 reviewed panels that have series and a major or "
    "critical series defect, 0 of 30 clean reviewed panels, 1 of 116 correct benchmark panels and 21 of 50 "
    "failing benchmark panels. Blind spots: a trace that hops onto another curve (it still lies on ink); "
    "missing dashed or dotted traces; traces or points under a legend (the legend box is masked); dense rows "
    "of small markers read as text; steep peak flanks and curve ends classed as straight and not reported as "
    "lost; no check on the overall share of unexplained ink; ink fainter than its contrast threshold."
)
# Per-point codes in the CSV column point_flags (';'-joined). The vector codes come from
# vector_series.POINT_FLAG_MEANINGS; the codes set by the pipeline are defined in pipeline.py.
_RASTER_POINT_FLAG_MEANINGS: dict[str, str] = {
    "overlap": "the traced ink at this point is shared with another trace, or is taller than one stroke, so it may belong to another curve or symbol",
    "apex_corrected": "a peak top or valley bottom: the row was moved from the centre of the ink to its outer edge less half the stroke width",
    "occluded": "ink next to this point is masked (text, legend) or belongs to another series, so the trace may be hidden here",
    "dense_marker": "the trace runs through a band of densely packed symbols or a stroke at least 3 pt thick; the row is the centre of that ink",
    "low_confidence": "weak or truncated ink, a merged or cut symbol, or a point at the plot frame; the value is uncertain",
    "identity_uncertain": "after a contact between curves of one colour that continuity could not resolve, this point may belong to another of those curves (identity is defined from the left start of the trace)",
    "error_bar_not_exported": "a lone bar-like mark on this symbol was not exported as an error bar (see the series flag error_bars_unresolved)",
}
_PIPELINE_POINT_FLAG_MEANINGS: dict[str, str] = {
    "x_beyond_labelled_range": "x lies beyond the smallest or largest labelled tick used in the x calibration (by more than half a pixel): an extrapolation of the calibration",
    "y_beyond_labelled_range": "y lies beyond the smallest or largest labelled tick used in the calibration of the series' y axis (by more than half a pixel): an extrapolation of the calibration",
}
POINT_FLAG_MEANINGS: dict[str, str] = {**_RASTER_POINT_FLAG_MEANINGS, **VECTOR_POINT_FLAG_MEANINGS, **_PIPELINE_POINT_FLAG_MEANINGS}
VECTOR_SERIES_STATEMENT = (
    "Series with extraction \"vector\" use points of the PDF drawing mapped through page_to_pixel: vertices written in "
    "the PDF; where the path has cubic Bezier segments, points computed on those segments (point flag bezier_sample; "
    "sampling.method \"vector_path_flattened\", with the rule, step_pt and max_points in sampling.bezier_flattening); "
    "points where the plot border cuts a line (point flag clipped_at_plot_limit); and marker centres (sampling.method "
    "\"vector_marker_centers\"). Series with extraction \"raster\" use traced pixel positions. Values of both go through "
    "the same pixel_to_value equations."
)
_Y_RELATIVE_CODE = "y_relative_only"
_INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def series_is_relative(series: Series) -> bool:
    """True when the y values of a series are fractions of the plot height."""
    return any(flag.code == _Y_RELATIVE_CODE for flag in series.flags)


def output_name(stem: str) -> str:
    """A directory name for a PDF stem that is valid on every platform; spaces and brackets stay."""
    return _INVALID_NAME_CHARS.sub("_", stem).rstrip(" .") or "pdf"


def software_versions(tesseract: Optional[str] = None, ocr: Optional[Mapping[str, Optional[str]]] = None) -> dict[str, Optional[str]]:
    """Versions of the software that can affect a number in the output.

    ``ocr`` is ``textread.EngineReader.versions()``: the OCR engine name and the versions
    of Tesseract, rapidocr and onnxruntime (None when not used or not installed).
    """
    versions: dict[str, Optional[str]] = {"chromfig": __version__, "python": platform.python_version()}
    for name in ("numpy", "scipy", "pillow", "pymupdf", "matplotlib"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    versions["tesseract"] = tesseract
    versions.update({"ocr_engine": None, "rapidocr": None, "onnxruntime": None})
    if ocr:
        versions.update(ocr)
    return versions


# ---------------------------------------------------------------------------
# Plain values
# ---------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """Convert numpy values and containers to JSON types; non-finite numbers become null."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _dump_json(data: Any) -> str:
    return json.dumps(_plain(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _number(value: Any, spec: str = ".10g") -> str:
    """Text of a number for CSV, or an empty field if it is absent or not finite."""
    if value is None:
        return ""
    number = float(value)
    return format(number, spec) if math.isfinite(number) else ""


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _item(values: Optional[np.ndarray], index: int) -> Optional[float]:
    return None if values is None else float(values[index])


def _flags(flags: Iterable[QualityFlag]) -> list[dict[str, Any]]:
    """Flags as plain dicts, sorted so that the output does not depend on the order of emission."""
    rows = [
        {"code": f.code, "severity": f.severity, "message": f.message, "scope": f.scope, "details": _plain(f.details)}
        for f in flags
    ]
    return sorted(rows, key=lambda row: (row["scope"], row["code"], row["message"], json.dumps(row["details"], sort_keys=True)))


def _classification(result: Optional[Classification]) -> Optional[dict[str, Any]]:
    if result is None:
        return None
    return {
        "label": result.label,
        "subtype": result.subtype,
        "score": result.score,
        "evidence": list(result.evidence),
        "conflicts": list(result.conflicts),
    }


# ---------------------------------------------------------------------------
# Per-figure outputs
# ---------------------------------------------------------------------------


def _exportable(panel: Panel) -> bool:
    """True if a panel holds series with numeric x values."""
    return any(s.x is not None for s in panel.series) and not any(f.code == "unsupported_plot_type" for f in panel.flags)


def exported_series(result: FigureResult) -> list[tuple[Panel, Series]]:
    """The series that are written to the CSV of a figure, with their panels.

    The CSV, the counts in ``summary.csv`` and the report all use this one list, so a
    count can never include a series that has no rows in the CSV.
    """
    if result.status not in ("digitized", "partial"):
        return []
    return [(panel, series) for panel in result.panels if _exportable(panel) for series in panel.series if series.x is not None]


def _value_factor_known(axis: Axis) -> bool:
    """True when the axis carries a finite multiplier value factor (the direction was decided)."""
    factor = axis.multiplier_value_factor
    return factor is not None and math.isfinite(float(factor))


def _multiplier_cells(axis: Optional[Axis]) -> tuple[str, str]:
    """The printed multiplier of an axis and its value factor as CSV text, exactly as the axis carries them.

    No factor is computed here. A multiplier without a decided value factor gives ``unknown``
    (never 1); an axis without a multiplier gives two empty cells.
    """
    if axis is None or not axis.multiplier:
        return "", ""
    return axis.multiplier, _number(axis.multiplier_value_factor) if _value_factor_known(axis) else UNKNOWN_FACTOR


def _write_csv(result: FigureResult, path: Path) -> None:
    """Write the long-format table of recovered coordinates."""
    key = result.candidate.figure_key
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for panel, series in exported_series(result):
            x_axis = panel.axis("x")
            y_axis = panel.axis("y", series.y_axis_role)
            relative = series_is_relative(series)
            x_multiplier = _multiplier_cells(x_axis)
            y_multiplier = ("", "") if relative else _multiplier_cells(y_axis)  # fractions of the plot height carry no printed scale
            for i in range(series.u.size):
                writer.writerow(
                    [
                        key, panel.panel_id, series.series_id, _text(series.label), series.series_type,
                        series.y_axis_role, i, _number(series.x[i]),
                        _text(x_axis.unit if x_axis else None), _text(x_axis.quantity if x_axis else None),
                        _number(_item(series.y, i)),
                        RELATIVE_Y_UNIT if relative else _text(y_axis.unit if y_axis else None),
                        _text(y_axis.quantity if y_axis else None),
                        _number(_item(series.y_err_low, i)), _number(_item(series.y_err_high, i)),
                        _number(_item(series.x_err_low, i)), _number(_item(series.x_err_high, i)),
                        _number(series.u[i], ".3f"), _number(series.v[i], ".3f"),
                        series.point_flags[i] if series.point_flags is not None else "",
                        DATA_STATUS,
                        *x_multiplier,
                        *y_multiplier,
                    ]
                )


_POSITION_SOURCES = {
    "label_center": "label centres (no tick mark was found)",
    "lattice": "positions on the regular spacing of the other ticks (the tick stroke is hidden)",
    "vector": "tick strokes in the PDF drawing",
}


def calibration_basis(axis: Axis) -> str:
    """How the slope and intercept of an axis were obtained, in words, from its calibration method and notes.

    Only what the method states is claimed: a least-squares fit on labelled ticks only for
    the method ``tick_labels``. Copied, lattice and decimal-shifted calibrations say so, and
    a method this function does not know is named without a claim about it.
    """
    calibration = axis.calibration
    if calibration is None:
        return "no calibration"
    method = calibration.method or ""
    parts: list[str] = []
    if method.startswith("shared:"):
        parts.append(
            f"copied from the aligned {axis.orientation} axis of panel {method.split(':', 1)[1]}; "
            "slope and intercept were not fitted on this axis's own ticks"
        )
    else:
        base, _, shift = method.partition("+decimal_shift:")
        if base == "tick_labels":
            used = [t for t in axis.ticks if t.used_in_fit and t.value is not None]
            sources = sorted({t.position_source for t in used if t.position_source in _POSITION_SOURCES})
            where = f"; tick positions include {', '.join(_POSITION_SOURCES[s] for s in sources)}" if sources else ""
            parts.append(
                f"least-squares fit of tick position against printed value ({calibration.scale}) on the "
                f"{calibration.n_ticks_used} labelled ticks marked used_in_fit{where}"
            )
        elif base == "log_lattice_single_label":
            parts.append(
                "log10 lattice of unlabelled ticks anchored on one printed label: slope and intercept come from "
                "the spacing of the unlabelled ticks, not from a fit of labelled ticks"
            )
        else:
            parts.append(f"calibration method '{base}' (see calibration_notes)")
        if shift:
            parts.append(f"then divided by 10^{shift} because the decimal point of the printed labels was inferred")
    if calibration.notes:
        parts.append(f"notes: {calibration.notes}")
    return "; ".join(parts) + "."


def _value_transform(axis: Axis) -> Optional[dict[str, Any]]:
    """The equation that turns a pixel position on this axis into a data value; None when uncalibrated."""
    calibration = axis.calibration
    if calibration is None:
        return None
    pixel = "u_px" if axis.orientation == "x" else "v_px"
    value = "x" if axis.orientation == "x" else "y"
    if calibration.scale == "log10":
        equation = f"{value} = 10 ** (slope * {pixel} + intercept)"
    else:
        equation = f"{value} = slope * {pixel} + intercept"
    return {
        "model": calibration.scale,
        "equation": equation,
        "pixel_coordinate": pixel,
        "slope": calibration.slope,
        "intercept": calibration.intercept,
        "method": calibration.method,
        "basis": calibration_basis(axis),
        "notes": calibration.notes,
        "multiplier_applied": False,
    }


def residual_source(axis: Axis) -> Optional[str]:
    """Whose ticks the calibration residual (rms_px, max_abs_px, residual_data) was measured on.

    A calibration copied from an aligned axis of another panel (method ``shared:<panel>``) carries
    the residual of that axis's fit: this axis's own ticks were not fitted, so the residual says
    nothing about how well they agree with the copied scale.
    """
    calibration = axis.calibration
    if calibration is None:
        return None
    method = calibration.method or ""
    if method.startswith("shared:"):
        return (
            f"the aligned {axis.orientation} axis of panel {method.split(':', 1)[1]}, whose calibration was copied; "
            "this axis's own ticks were not fitted"
        )
    return "this axis"


def _residual_in_data_units(axis: Axis) -> Optional[dict[str, Any]]:
    """The calibration residual (rms and largest) converted from pixels into the axis's own scale.

    Linear axes: one pixel is ``|slope|`` printed units, so the residual is ``|slope| * px`` in the
    printed unit (multiplier not applied). Log axes: one pixel is ``|slope|`` decades, so the residual
    is given in decades and as the factor ``10 ** decades`` it stands for. ``source`` names the axis
    whose fit the residual belongs to (another panel's for a copied calibration).
    """
    calibration = axis.calibration
    if calibration is None:
        return None
    per_px = abs(float(calibration.slope))
    if calibration.scale == "log10":
        rms, largest = per_px * calibration.rms_px, per_px * calibration.max_abs_px
        return {
            "kind": "log10_decades", "rms_decades": rms, "max_abs_decades": largest, "rms_factor": 10.0 ** rms,
            "max_abs_factor": 10.0 ** largest, "source": residual_source(axis),
        }
    return {
        "kind": "printed_units",
        "rms": per_px * calibration.rms_px,
        "max_abs": per_px * calibration.max_abs_px,
        "unit": axis.unit,
        "multiplier_applied": False,
        "source": residual_source(axis),
    }


def _axis_metadata(axis: Axis) -> dict[str, Any]:
    calibration = axis.calibration
    return {
        "orientation": axis.orientation,
        "side": axis.side,
        "role": axis.role,
        "line_pos_px": axis.line_pos,
        "line_extent_px": [axis.line_start, axis.line_end],
        "thickness_px": axis.thickness,
        "title_raw": axis.title_raw,
        "title_source": axis.title_source,
        "title_conf": axis.title_conf,
        "quantity": axis.quantity,
        "unit": axis.unit,
        "multiplier": axis.multiplier,
        "multiplier_applied": False,
        # Exactly what the axis reading recorded; nothing is computed here. multiplier_value_factor is
        # null both without a multiplier and when the direction is unknown; multiplier_value_factor_known
        # tells the two apart (null without a multiplier).
        "multiplier_source": axis.multiplier_source,
        "multiplier_factor": axis.multiplier_factor,
        "multiplier_value_factor": axis.multiplier_value_factor,
        "multiplier_value_factor_known": _value_factor_known(axis) if axis.multiplier else None,  # the same test as the CSV's 'unknown'
        "multiplier_meaning": axis.multiplier_meaning,
        "labelled_range": list(axis.labelled_range) if axis.labelled_range is not None else None,
        "is_log_quantity": axis.is_log_quantity,
        "scale": calibration.scale if calibration else None,
        "slope": calibration.slope if calibration else None,
        "intercept": calibration.intercept if calibration else None,
        "calibration_method": calibration.method if calibration else None,
        "n_ticks_used": calibration.n_ticks_used if calibration else 0,
        "n_ticks_rejected": calibration.n_ticks_rejected if calibration else 0,
        "rms_px": calibration.rms_px if calibration else None,
        "max_abs_px": calibration.max_abs_px if calibration else None,
        "residual_data": _residual_in_data_units(axis),
        "residual_source": residual_source(axis),  # whose fit rms_px, max_abs_px and residual_data belong to
        "alternative_scale": calibration.alternative_scale if calibration else None,
        "calibration_notes": calibration.notes if calibration else None,
        "value_transform": _value_transform(axis),
        "limits": axis.limits,
        "ticks": [
            {
                "pos_px": t.pos,
                "major": t.major,
                "length_px": t.length_px,
                "side": t.side,
                "label_raw": t.label,
                "value": t.value,
                "label_conf": t.label_conf,
                "label_source": t.label_source,
                "used_in_fit": t.used_in_fit,
                "residual_px": t.residual_px,
                "position_source": t.position_source,
            }
            for t in axis.ticks
        ],
        "flags": _flags(axis.flags),
    }


def _range(values: Optional[np.ndarray]) -> Optional[list[float]]:
    """Smallest and largest finite values, or None."""
    if values is None:
        return None
    finite = values[np.isfinite(values)]
    return [float(finite.min()), float(finite.max())] if finite.size else None


def _series_metadata(series: Series) -> dict[str, Any]:
    return {
        "series_id": series.series_id,
        "series_type": series.series_type,
        "n_points": int(series.u.size),
        "label": series.label,
        "label_source": series.label_source,
        "color_rgb": series.color_rgb,
        "line_style": series.line_style,
        "marker_shape": series.marker_shape,
        "marker_filled": series.marker_filled,
        "stroke_width_px": series.stroke_width_px,
        "y_axis_role": series.y_axis_role,
        "y_is_relative": series_is_relative(series),
        "extraction": series.extraction,
        "x_range": _range(series.x),
        "y_range": _range(series.y),
        "sampling": _plain(series.sampling),
        "flags": _flags(series.flags),
    }


def _panel_state(panel: Panel) -> dict[str, Any]:
    """What became of this panel: the outcome decided by ``pipeline.panel_outcome``.

    ``digitized`` is true only for the state ``digitized`` (calibrated, exported and with
    no flag that puts a value in doubt); ``exported`` says whether the panel has rows in
    the CSV. A panel that did not pass through the pipeline's status step gets a plain
    record of what it holds, without a verdict on its flags.
    """
    outcome = panel.outcome
    if outcome is None:
        flag = next((f for f in panel.flags if f.code == "panel_not_digitized"), None)
        if flag is not None:
            return {"digitized": False, "exported": False, "state": flag.details.get("state", "failed"), "reason": flag.message, "review_reasons": []}
        exported = _exportable(panel)
        return {"digitized": exported, "exported": exported, "state": "digitized" if exported else "failed", "reason": "", "review_reasons": []}
    return {
        "digitized": outcome.state == "digitized",
        "exported": outcome.exported,
        "state": outcome.state,
        "reason": outcome.reason,
        "review_reasons": list(outcome.review_reasons),
    }


def _relative_y_transform(panel: Panel) -> Optional[dict[str, Any]]:
    """The equation behind fraction-of-plot-height y values, or None when no series uses it."""
    if not any(series_is_relative(series) for series in panel.series):
        return None
    top, bottom = panel.plot_rect[1], panel.plot_rect[3]
    stated = [f.message for f in panel.flags if f.code == _Y_RELATIVE_CODE] + [f.message for s in panel.series for f in s.flags if f.code == _Y_RELATIVE_CODE]
    why = stated[0] if stated else "The y axis could not be read as a numeric scale."
    return {
        "model": "fraction_of_plot_height",
        "equation": "y = (plot_bottom_px - v_px) / (plot_bottom_px - plot_top_px)",
        "plot_top_px": top,
        "plot_bottom_px": bottom,
        "note": f"{why} These are relative positions in the plot, not values of the plotted quantity.",
    }


def _panel_metadata(panel: Panel) -> dict[str, Any]:
    return {
        "panel_id": panel.panel_id,
        "printed_label": panel.printed_label,
        "bbox_px": panel.bbox,
        "plot_rect_px": panel.plot_rect,
        "inset_of": panel.inset_of,
        "outcome": _panel_state(panel),
        "relative_y_transform": _relative_y_transform(panel),
        "legend_bbox_px": panel.legend_bbox,
        "legend_entries": _plain(panel.legend_entries),
        "classification": _classification(panel.classification),
        "axes": [_axis_metadata(axis) for axis in panel.axes],
        "series": [_series_metadata(series) for series in panel.series],
        "flags": _flags(panel.flags),
        "audit": _plain(panel.audit),  # metrics, flags (also in the flags lists) and regions of the ink audit
    }


def _coordinate_transformations(result: FigureResult, raster: Optional[FigureRaster]) -> dict[str, Any]:
    """Everything that was applied to get from the page to the reported numbers, in plain equations."""
    cand = result.candidate
    return {
        "pixel_coordinates": "u_px and v_px are column and row of the figure PNG (figures/<figure_key>.png, origin top-left, integer positions are pixel centres).",
        "page_to_pixel": {
            "dpi": raster.dpi if raster is not None else None,
            "origin_pt": raster.origin_pt if raster is not None else None,
            "equation": "u_px = (x_pt - origin_x_pt) * dpi / 72; v_px = (y_pt - origin_y_pt) * dpi / 72, in the upright frame of the crop",
            "figure_rotation_deg": cand.rotation,
            "deskew_deg": result.deskew_deg,
            "note": "A figure printed sideways is rendered upright; a skewed scan is deskewed by deskew_deg before reading (see models.FigureRaster).",
        },
        "pixel_to_value": (
            "Per axis: panels[].axes[].value_transform. How its slope and intercept were obtained is stated per axis in "
            "value_transform.basis, from the calibration method and notes: a least-squares fit on labelled ticks (method "
            "tick_labels; ticks with used_in_fit are listed with residuals), a log lattice of unlabelled ticks anchored on "
            "one label (log_lattice_single_label), a copy of an aligned axis of another panel (shared:<panel>), or a fit "
            "followed by a decimal shift (+decimal_shift:<n>). residual_data gives the calibration residual in the axis's "
            "printed units (decades on log axes). residual_source (also residual_data.source) says whose fit rms_px, "
            "max_abs_px and residual_data belong to: this axis, or, for a copied calibration, the aligned axis of the "
            "panel it was copied from, in which case this axis's own ticks were not fitted."
        ),
        "relative_y": "Per panel: panels[].relative_y_transform, when y could not be calibrated (its note says whether the axis prints no numbers, its labels could not be calibrated, or no axis line was found).",
        "printed_multipliers": (
            "Scale factors printed on an axis are never applied: x and y are on the scale of the printed tick values. Per "
            "axis, multiplier is the text as read, multiplier_source where it was found, multiplier_factor the number it "
            "prints, multiplier_value_factor the factor in quantity = printed value * factor (null with "
            "multiplier_value_factor_known false when the direction could not be decided), and multiplier_meaning a plain "
            "statement. The CSV repeats the multiplier and the value factor ('unknown' when undecided) in the columns "
            "x_multiplier, x_multiplier_value_factor, y_multiplier and y_multiplier_value_factor; when they are filled, "
            "x_unit and y_unit are the units printed in the title, which apply to the values only together with the multiplier."
        ),
        "labelled_range": (
            "Per axis, labelled_range is the smallest and largest printed value used in the calibration. Points beyond it "
            "(by more than half a pixel) are extrapolated and carry the point flag x_beyond_labelled_range or "
            "y_beyond_labelled_range; the series flag values_beyond_labelled_range says how far. An axis calibrated as "
            "log_lattice_single_label rests on the lattice of unlabelled ticks anchored on a printed label, so its "
            "labelled ticks do not bound the calibration: its points get no beyond-range codes, and the axis flag "
            "log_calibration_single_label carries the doubt about the whole calibration. Nor do points on an axis whose "
            "labelled_range is a single value (one labelled tick, for example a lattice calibration copied from "
            "another panel), where beyond-range would say nothing about how far the calibration reaches."
        ),
        "data_per_px": (
            "Per series, sampling.x_data_per_px and sampling.y_data_per_px give the median size of one pixel in the units "
            "printed on the axis the series uses (sampling.x_data_unit, y_data_unit; multiplier not applied); null when that "
            "axis is uncalibrated, y is a fraction of the plot height, or the series' y axis is uncertain."
        ),
        "vector_series": VECTOR_SERIES_STATEMENT,
    }


def _point_flag_record(result: FigureResult) -> dict[str, Any]:
    """The meaning of every per-point code used in this figure's series (the CSV column point_flags)."""
    used = sorted({code for panel in result.panels for series in panel.series for codes in (series.point_flags or []) for code in codes.split(";") if code})
    return {
        "separator": ";",
        "meanings": {code: POINT_FLAG_MEANINGS.get(code, "not documented in this version of chromfig") for code in used},
    }


def _metadata(
    result: FigureResult,
    raster: Optional[FigureRaster],
    provenance: Mapping[str, Any],
    cfg: PipelineConfig,
    software: Mapping[str, Optional[str]],
    outputs: Mapping[str, Optional[str]],
) -> dict[str, Any]:
    cand = result.candidate
    return {
        "schema_version": SCHEMA_VERSION,
        "data_status": DATA_STATUS,
        "data_status_statement": DATA_STATUS_STATEMENT,
        "status": result.status,
        "status_reason": result.status_reason,
        "review_recommended": result.review_recommended,
        "review_reasons": list(result.review_reasons),
        "audit": {
            "enabled": cfg.run_audit,
            "role": "warning layer, not a validation",
            "statement": AUDIT_STATEMENT,
            "summary": summarise_audits([p.audit for p in result.panels if p.audit and "error" not in p.audit]),
            "n_panels_audit_failed": sum(1 for p in result.panels if p.audit and "error" in p.audit),
        },
        "source": {
            "pdf_path": provenance.get("path", cand.pdf_path),
            "pdf_file_name": provenance.get("file_name", Path(cand.pdf_path).name),
            "pdf_sha256": provenance.get("sha256"),
            "pdf_size_bytes": provenance.get("size_bytes"),
            "pdf_page_count": provenance.get("page_count"),
            "pdf_metadata": provenance.get("metadata", {}),
        },
        "figure": {
            "figure_key": cand.figure_key,
            "page": cand.page_number,
            "page_size_pt": cand.page_size_pt,
            "figure_label": cand.figure_label,
            "figure_number": cand.figure_number,
            "caption": cand.caption,
            "caption_bbox_pt": cand.caption_bbox_pt,
            "citing_sentences": list(cand.mentions),
            "bbox_pt": cand.bbox_pt,
            "storage": cand.storage,
            "native_dpi": cand.native_dpi,
            "n_images": cand.n_images,
            "n_vector_paths": cand.n_vector_paths,
            "is_scheme": cand.is_scheme,
            "rotation_deg": cand.rotation,
        },
        "render": {
            "dpi": result.render_dpi,
            "source_dpi": raster.source_dpi if raster is not None else None,
            "deskew_deg": result.deskew_deg,
            "size_px": [raster.width, raster.height] if raster is not None else None,
            "origin_pt": raster.origin_pt if raster is not None else None,
            "rotation_deg": raster.rotation if raster is not None else cand.rotation,
        },
        "coordinate_transformations": _coordinate_transformations(result, raster),
        "point_flags": _point_flag_record(result),
        "extraction_method": result.extraction_method,
        "classification": _classification(result.classification),
        "panels": [_panel_metadata(panel) for panel in result.panels],
        "flags": _flags(result.flags),
        "software": dict(software),
        "ocr": {
            "engine": cfg.ocr_engine if cfg.use_ocr else None,
            "routes": ENGINE_ROUTES.get(cfg.ocr_engine) if cfg.use_ocr else None,
        },
        "config_hash": cfg.stable_hash(),
        "outputs": dict(outputs),
    }


def write_figure_outputs(
    result: FigureResult,
    raster: Optional[FigureRaster],
    out_dir: Path,
    provenance: Mapping[str, Any],
    cfg: PipelineConfig,
    *,
    stem: Optional[str] = None,
    software: Optional[Mapping[str, Optional[str]]] = None,
) -> None:
    """Write the crop, CSV, metadata and overlay of one figure under ``<out_dir>/<pdf_stem>/``.

    ``stem`` overrides the folder name. The CSV exists only for ``digitized`` and
    ``partial`` figures. ``result.outputs`` records the paths written.
    """
    cand = result.candidate
    folder = output_name(stem if stem is not None else Path(cand.pdf_path).stem)
    root = Path(out_dir) / folder
    result.outputs = {"output_dir": folder}
    relative: dict[str, Optional[str]] = {"figure_png": None, "csv": None, "overlay": None}
    csv_path = root / "data" / f"{cand.figure_key}.csv"
    metadata_file = root / "metadata" / f"{cand.figure_key}.json"
    for stale in (csv_path, metadata_file, root / "overlays" / f"{cand.figure_key}_overlay.png"):
        stale.unlink(missing_ok=True)  # a rerun into the same folder must not leave outputs of an earlier status behind

    def target(kind: str, name: str, subdir: str) -> Path:
        (root / subdir).mkdir(parents=True, exist_ok=True)
        relative[kind] = f"{folder}/{subdir}/{name}"
        result.outputs[kind] = str(root / subdir / name)
        return root / subdir / name

    if raster is not None:
        Image.fromarray(raster.rgb).save(
            target("figure_png", f"{cand.figure_key}.png", "figures"), format="PNG", dpi=(raster.dpi, raster.dpi)
        )
        if cfg.write_overlays and result.panels:
            path = target("overlay", f"{cand.figure_key}_overlay.png", "overlays")
            try:
                write_overlay(result, raster, path)
            except Exception as error:  # the data remain valid without their overlay
                log.warning("%s: overlay not written: %s: %s", cand.figure_key, type(error).__name__, error)
                relative["overlay"] = None
                result.outputs.pop("overlay")
                result.outputs["overlay_error"] = f"{type(error).__name__}: {error}"
    _write_data_and_metadata(result, raster, provenance, cfg, software, root, relative, target)


def _write_data_and_metadata(
    result: FigureResult,
    raster: Optional[FigureRaster],
    provenance: Mapping[str, Any],
    cfg: PipelineConfig,
    software: Optional[Mapping[str, Optional[str]]],
    root: Path,
    relative: dict[str, Optional[str]],
    target: Any,
) -> None:
    """Write the CSV and its metadata together: both files or neither.

    The metadata text is built first, both files are written under temporary names and then
    renamed. If anything fails, every file of the pair is removed, ``result.outputs`` loses
    both entries and gains ``write_error``, and the error is raised to the caller, which records
    the figure as failed. A CSV can therefore never exist without the metadata that says what
    its numbers are.
    """
    cand = result.candidate
    want_csv = result.status in ("digitized", "partial")
    csv_path = target("csv", f"{cand.figure_key}.csv", "data") if want_csv else None
    metadata_path = target("metadata", f"{cand.figure_key}.json", "metadata")
    outputs = dict(relative)
    if "overlay_error" in result.outputs:
        outputs["overlay_error"] = result.outputs["overlay_error"]
    versions = dict(software) if software is not None else software_versions()
    written: list[Path] = []
    try:
        text = _dump_json(_metadata(result, raster, provenance, cfg, versions, outputs))
        if csv_path is not None:
            csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
            written.append(csv_tmp)
            _write_csv(result, csv_tmp)
        meta_tmp = metadata_path.with_name(metadata_path.name + ".tmp")
        written.append(meta_tmp)
        meta_tmp.write_text(text, encoding="utf-8")
        if csv_path is not None:
            written.append(csv_path)
            os.replace(csv_tmp, csv_path)
        written.append(metadata_path)
        os.replace(meta_tmp, metadata_path)
    except Exception as error:
        for path in written:
            try:
                path.unlink(missing_ok=True)
            except OSError:  # the error that matters is the one being raised
                log.warning("%s: could not remove %s after a failed write", cand.figure_key, path)
        # The overlay draws coordinates that are now not exported: it is withdrawn too, so that no
        # overlay exists without the CSV and metadata it illustrates. The figure crop (figure_png)
        # shows only the source image and stays.
        overlay = result.outputs.get("overlay")
        if overlay:
            try:
                Path(overlay).unlink(missing_ok=True)
            except OSError:
                log.warning("%s: could not remove the overlay %s after a failed write", cand.figure_key, overlay)
        for kind in ("csv", "metadata", "overlay"):
            result.outputs.pop(kind, None)
            relative[kind] = None
        result.outputs["write_error"] = f"{type(error).__name__}: {error}"
        raise


# ---------------------------------------------------------------------------
# Run-level outputs
# ---------------------------------------------------------------------------


def _all_flags(result: FigureResult) -> list[QualityFlag]:
    """Every flag of a figure, at any level."""
    flags = list(result.flags)
    for panel in result.panels:
        flags.extend(panel.flags)
        for axis in panel.axes:
            flags.extend(axis.flags)
        for series in panel.series:
            flags.extend(series.flags)
    return flags


def _flag_codes(result: FigureResult) -> list[str]:
    return sorted({flag.code for flag in _all_flags(result)})


def _output_dir(result: FigureResult) -> str:
    return result.outputs.get("output_dir") or output_name(Path(result.candidate.pdf_path).stem)


def _relative(result: FigureResult, kind: str, out_dir: Path) -> str:
    """Path of an output relative to the run directory, for portable tables."""
    if kind not in result.outputs:
        return ""
    try:
        return Path(result.outputs[kind]).resolve().relative_to(out_dir.resolve()).as_posix()
    except ValueError:
        return result.outputs[kind]


def _n_panels_with_data(result: FigureResult) -> int:
    return len({id(panel) for panel, _ in exported_series(result)})


def _review_codes(result: FigureResult) -> list[str]:
    """The distinct reasons for review without their location, for a compact table cell."""
    return list(dict.fromkeys(reason.rsplit(": ", 1)[-1].split(" points (")[0] for reason in result.review_reasons))


def _summary_row(result: FigureResult, out_dir: Path) -> dict[str, Any]:
    """One row of ``summary.csv``. ``n_series`` and ``n_points`` count what is in the figure's CSV, nothing else."""
    cand = result.candidate
    flags = _all_flags(result)
    classification = result.classification
    by_severity = Counter(severity for severity, _ in {(f.severity, f.code) for f in flags})
    exported = exported_series(result)
    return {
        "pdf_file": Path(cand.pdf_path).name,
        "output_dir": _output_dir(result),
        "figure_key": cand.figure_key,
        "page": cand.page_number,
        "figure_label": _text(cand.figure_label),
        "figure_number": _text(cand.figure_number),
        "status": result.status,
        "status_reason": result.status_reason,
        "review_recommended": "yes" if result.review_recommended else "no",
        "review_reasons": ";".join(_review_codes(result)),
        "class_label": classification.label if classification else "",
        "class_subtype": _text(classification.subtype) if classification else "",
        "class_score": _number(classification.score, ".3f") if classification else "",
        "extraction_method": result.extraction_method,
        "storage": cand.storage,
        "render_dpi": _number(result.render_dpi, ".6g"),
        "deskew_deg": _number(result.deskew_deg, ".3f"),
        "n_panels": len(result.panels),
        "n_panels_with_data": _n_panels_with_data(result),
        "n_series": len(exported),
        "n_points": sum(int(series.u.size) for _, series in exported),
        "n_series_not_exported": sum(len(panel.series) for panel in result.panels) - len(exported),
        "n_warning_flags": by_severity["warning"],
        "n_error_flags": by_severity["error"],
        "flags": ";".join(_flag_codes(result)),
        "figure_png": _relative(result, "figure_png", out_dir),
        "csv": _relative(result, "csv", out_dir),
        "metadata": _relative(result, "metadata", out_dir),
        "overlay": _relative(result, "overlay", out_dir),
    }


def _write_table(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _cell(value: Any) -> str:
    """Text safe to place in a Markdown table cell."""
    return " ".join(_text(value).split()).replace("|", "\\|")


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines.extend("| " + " | ".join(_cell(item) for item in row) + " |" for row in rows)
    return lines


def _report(ordered: Sequence[tuple[str, list[FigureResult]]], cfg: PipelineConfig, software: Mapping[str, Optional[str]]) -> str:
    """Markdown report: counts, per-PDF table, failures, partial figures and quality flags."""
    results = [r for _, group in ordered for r in group]
    counts = Counter(r.status for r in results)
    labels = Counter(r.classification.label if r.classification else "unclassified" for r in results)
    lines = ["# chromfig run report", "", DATA_STATUS_STATEMENT, ""]
    lines += [f"- PDFs: {len(ordered)}", f"- Figures: {len(results)}", f"- Config hash: `{cfg.stable_hash()}`"]
    lines += [f"- Software: {', '.join(f'{name} {value}' for name, value in sorted(software.items()) if value)}", ""]
    lines += ["## Figures by status", ""]
    lines += _table(("Status", "Figures"), ((status, counts[status]) for status in FIGURE_STATUSES))
    with_data = [r for r in results if r.status in ("digitized", "partial")]
    without_data = [r for r in results if r.status not in ("digitized", "partial")]
    lines += ["", "## Trust in the exported figures", ""]
    lines += [
        "`review_recommended` is derived from the quality flags: it is set when a warning or error puts an exported value in doubt "
        "(see docs/DESIGN.md, status and review rule). A figure with data and without it carries no known doubt; that is not a proof of correctness.",
        "",
    ]
    lines += _table(
        ("Group", "Figures"),
        (
            ("usable as exported (data, no review reason)", sum(not r.review_recommended for r in with_data)),
            ("look at the overlay first (data, review recommended)", sum(r.review_recommended for r in with_data)),
            ("nothing exported, possible unread plot (review recommended)", sum(r.review_recommended for r in without_data)),
            ("nothing exported", sum(not r.review_recommended for r in without_data)),
        ),
    )
    lines += ["", "## Figures by class", ""]
    lines += _table(("Class", "Figures"), sorted(labels.items()))
    lines += ["", "## Per PDF", ""]
    lines += _table(
        ("PDF", "Figures", *FIGURE_STATUSES),
        (
            (Path(pdf).name, len(group), *(sum(r.status == s for r in group) for s in FIGURE_STATUSES))
            for pdf, group in ordered
        ),
    )
    for title, wanted in (("Failed figures", "failed"), ("Unsupported figures", "unsupported"), ("Partial figures", "partial")):
        chosen = [r for r in results if r.status == wanted]
        if chosen:
            lines += ["", f"## {title}", ""]
            lines += _table(
                ("PDF", "Figure", "Page", "Label", "Reason"),
                ((Path(r.candidate.pdf_path).name, r.candidate.figure_key, r.candidate.page_number, r.candidate.figure_label, r.status_reason) for r in chosen),
            )
    review = [r for r in results if r.review_recommended]
    if review:
        lines += ["", "## Review recommended", "", "Look at the overlay of these figures before using their values. The full reasons, with their panel, axis and series, are in each figure's metadata.", ""]
        lines += _table(
            ("PDF", "Figure", "Page", "Status", "Reasons"),
            ((Path(r.candidate.pdf_path).name, r.candidate.figure_key, r.candidate.page_number, r.status, ", ".join(_review_codes(r))) for r in review),
        )
    flagged = Counter(code for r in results for code in _flag_codes(r))
    # The severity a flag carries itself, so that a code missing from the registry is not shown without one.
    severity = {flag.code: flag.severity for r in results for flag in _all_flags(r)}
    if flagged:
        lines += ["", "## Quality flags", "", "Figures carrying each flag, at any level.", ""]
        lines += _table(
            ("Flag", "Severity", "Figures"),
            ((code, FLAG_DEFINITIONS.get(code, (severity.get(code, ""), ""))[0], number) for code, number in sorted(flagged.items(), key=lambda item: (-item[1], item[0]))),
        )
    return "\n".join(lines) + "\n"


def write_run_outputs(
    results_by_pdf: Mapping[str, Sequence[FigureResult]],
    out_dir: Path,
    cfg: PipelineConfig,
    *,
    pdf_records: Optional[Mapping[str, Mapping[str, Any]]] = None,
    software: Optional[Mapping[str, Optional[str]]] = None,
    run_info: Optional[Mapping[str, Any]] = None,
    binary_paths: Optional[Mapping[str, Optional[str]]] = None,
) -> None:
    """Write ``run_manifest.json``, ``summary.csv``, ``failures.csv`` and ``report.md`` under ``out_dir``.

    ``pdf_records`` holds extra fields per PDF, normally the provenance, plus what figure
    location could not place (``unplaced``) and what MuPDF reported (``pdf_health``); PDFs
    without a record are hashed here. ``run_info`` is stored under the manifest's ``run`` key,
    ``binary_paths`` (``textread.EngineReader.binary_paths()``) under ``ocr_binary_paths``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = [(str(pdf), list(group)) for pdf, group in results_by_pdf.items()]
    results = [result for _, group in ordered for result in group]
    rows = [_summary_row(result, out_dir) for result in results]
    _write_table(out_dir / "summary.csv", SUMMARY_COLUMNS, rows)
    failures = [
        {
            "pdf_file": row["pdf_file"], "output_dir": row["output_dir"], "figure_key": row["figure_key"], "page": row["page"],
            "figure_label": row["figure_label"], "status": row["status"], "reason": row["status_reason"], "flags": row["flags"],
            "kind": "document" if row["figure_key"] == "document" else "figure",
        }
        for row in rows
        if row["status"] in ("unsupported", "failed")
    ]
    for pdf, _ in ordered:
        if pdf_records is not None and pdf in pdf_records:
            failures.extend(unplaced_failure_rows(pdf, pdf_records[pdf]))
    _write_table(out_dir / "failures.csv", FAILURE_COLUMNS, failures)
    versions = dict(software) if software is not None else software_versions()
    (out_dir / "report.md").write_text(_report(ordered, cfg, versions), encoding="utf-8")
    pdfs = []
    for pdf, group in ordered:
        record = dict(pdf_records[pdf]) if pdf_records is not None and pdf in pdf_records else _hash_record(pdf)
        record["status_counts"] = {status: sum(r.status == status for r in group) for status in FIGURE_STATUSES}
        record["n_figures"] = len(group)
        pdfs.append(record)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "data_status": DATA_STATUS,
        "data_status_statement": DATA_STATUS_STATEMENT,
        "software": versions,
        "ocr_binary_paths": dict(binary_paths) if binary_paths is not None else {"tesseract_path": None},
        "config_hash": cfg.stable_hash(),
        "config": cfg.to_dict(),
        "n_pdfs": len(ordered),
        "n_figures": len(results),
        "status_counts": {status: sum(r.status == status for r in results) for status in FIGURE_STATUSES},
        "review_counts": {
            "usable_as_exported": sum(r.status in ("digitized", "partial") and not r.review_recommended for r in results),
            "review_recommended": sum(r.review_recommended for r in results),
        },
        "pdfs": pdfs,
        "run": dict(run_info or {}),
    }
    (out_dir / "run_manifest.json").write_text(_dump_json(manifest), encoding="utf-8")


def unplaced_failure_rows(pdf: str, record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """failures.csv rows for what figure location found but could not turn into a figure.

    ``record`` is the manifest entry of one PDF: ``unplaced`` (``figures.UnplacedItem`` as
    dicts), ``pdf_health`` (``figures.LocateReport.pdf``) and ``n_candidates``. One row per
    orphan caption (status failed), one per rejected plot-sized region except journal page
    furniture (status rejected), and one for a damaged PDF in which no figure was located
    (status failed); the manifest keeps every item, furniture included.
    """
    name = Path(pdf).name
    folder = record.get("output_dir") or output_name(Path(pdf).stem)
    rows: list[dict[str, Any]] = []
    for item in record.get("unplaced") or []:
        kind = item.get("kind")
        code = item.get("reason_code") or ""
        box = ", ".join(f"{float(v):.1f}" for v in item.get("bbox_pt") or ())
        if kind == "orphan_caption":
            status = "failed"
            reason = f"caption without a figure region: {item.get('reason') or code}"
        elif kind == "rejected_region" and code not in _FURNITURE_REJECTIONS:
            status = "rejected"
            reason = f"{code}: {item.get('reason') or ''} (region at [{box}] pt)"
        else:
            continue
        rows.append({
            "pdf_file": name, "output_dir": folder, "figure_key": "", "page": item.get("page_number"),
            "figure_label": _text(item.get("figure_label")), "status": status, "reason": reason, "flags": "", "kind": kind,
        })
    health = record.get("pdf_health") or {}
    damaged = bool(health.get("repaired")) or int(health.get("content_errors") or 0) > 0
    if damaged and not int(record.get("n_candidates") or 0):
        parts = (["MuPDF repaired the file"] if health.get("repaired") else []) + (
            [f"{int(health['content_errors'])} MuPDF content-loading messages"] if int(health.get("content_errors") or 0) else []
        )
        rows.append({
            "pdf_file": name, "output_dir": folder, "figure_key": "", "page": "", "figure_label": "", "status": "failed",
            "reason": f"pdf_damaged: {'; '.join(parts)}; no figure was located, and figures may be missing", "flags": "pdf_damaged", "kind": "pdf_damaged",
        })
    return rows


def _hash_record(pdf: str) -> dict[str, Any]:
    """Provenance of a PDF, or a note saying why it could not be read."""
    try:
        return pdf_provenance(pdf)
    except Exception as error:
        return {"path": pdf, "file_name": Path(pdf).name, "error": f"{type(error).__name__}: {error}"}
