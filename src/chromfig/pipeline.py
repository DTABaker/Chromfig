"""Orchestration: one figure, one PDF, or many PDFs.

``apply_calibration`` is the single place where figure pixels become axis values.
``process_figure`` never raises: whatever goes wrong is recorded on the returned
``FigureResult`` so that a batch always reaches its last figure. Status rules are in
``docs/DESIGN.md``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import multiprocessing
import re
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from multiprocessing.connection import Connection, wait as wait_for_connections
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Optional, Sequence, Union

import numpy as np
import pymupdf
from scipy import ndimage as ndi

from .audit import attach_audit, audit_panel
from .axes import deskew, detect_panels, has_axis_structure
from .classify import classify_figure
from .config import PipelineConfig
from .export import output_name, series_is_relative, software_versions, write_figure_outputs, write_run_outputs
from .figures import LocateReport, StageConfig, UnplacedItem, locate_figures_report, pdf_tokens_for_figure, render_figure
from .flags import make_flag
from .models import Axis, AxisCalibration, FigureCandidate, FigureRaster, FigureResult, Panel, PanelOutcome, QualityFlag, Series, TextToken
from .textread import TextReader, make_reader, require_engine
from .pdfio import open_pdf, pdf_provenance
from .raster_series import extract_raster_series
from .vector_series import VectorPath, assess_vector_route, collect_vector_paths, extract_vector_series

__all__ = ["apply_calibration", "collect_pdfs", "figure_matches", "panel_outcome", "process_figure", "process_paths", "process_pdf", "relative_y_reason"]

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def _stage_config(cfg: PipelineConfig) -> StageConfig:
    """Orchestration thresholds (stick plots, worker time limits); they live in ``cfg.figures.stage``."""
    return cfg.figures.stage


# ---------------------------------------------------------------------------
# Pixel to data conversion
# ---------------------------------------------------------------------------


def _extent_to_data(
    pixels: np.ndarray,
    toward_smaller: Optional[np.ndarray],
    toward_larger: Optional[np.ndarray],
    convert: Any,
    increasing: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Error-bar extents in data units, as positive distances toward lower and higher values."""
    if toward_smaller is None and toward_larger is None:
        return None, None
    centre = convert(pixels)
    nan = np.full(pixels.shape, np.nan)
    at_smaller = np.abs(convert(pixels - toward_smaller) - centre) if toward_smaller is not None else nan
    at_larger = np.abs(convert(pixels + toward_larger) - centre) if toward_larger is not None else nan
    return (at_smaller, at_larger) if increasing else (at_larger, at_smaller)


def _relative_height(panel: Panel) -> Optional[Any]:
    """Conversion from row to fraction of the plot height (0 bottom, 1 top), or None if degenerate."""
    top, bottom = panel.plot_rect[1], panel.plot_rect[3]
    if not bottom > top:
        return None
    return lambda v: (bottom - np.asarray(v, dtype=float)) / (bottom - top)


# Point codes and series flags this module sets in apply_calibration (meanings: export.POINT_FLAG_MEANINGS).
_BEYOND_CODES = {"x": "x_beyond_labelled_range", "y": "y_beyond_labelled_range"}
_BEYOND_FLAGS = ("values_beyond_labelled_range", "values_far_beyond_labelled_range")
# A position within half a pixel of the outermost labelled tick is that tick: the tick position itself is
# only known to about a pixel, so a smaller excursion is not an extrapolation that can be measured.
_BEYOND_TOL_PX = 0.5
# Extrapolating a least-squares line by d beyond a labelled span L inflates its standard error roughly as
# sqrt(1 + 12 (L/2 + d)^2 / L^2) / 2 (uniform ticks): about 1.8 times the error at the last label when
# d = L/2. Beyond that the values rest more on the extrapolated slope than on the labels, which is doubt.
_FAR_BEYOND_FRACTION = 0.5
# Calibration method of a log axis read from one label plus the lattice of unlabelled ticks (calibrate.py).
_LATTICE_METHOD = "log_lattice_single_label"


def _pixel_size_record(calibration: Optional[AxisCalibration], px: np.ndarray) -> Optional[float]:
    """Median size of one pixel in axis units over the given positions (constant on a linear axis)."""
    if calibration is None or px.size == 0:
        return None
    if calibration.scale != "log10":
        return abs(float(calibration.slope))
    sizes = [calibration.data_units_per_px(float(p)) for p in px if math.isfinite(float(p))]
    return float(np.median(sizes)) if sizes else None


def _record_resolution(item: Series, x_axis: Optional[Axis], y_axis: Optional[Axis], y_trusted: bool) -> None:
    """Data-unit resolution of a series from the axes it actually uses (values-8, values-12).

    ``x_data_per_px`` and ``y_data_per_px`` are in the units printed on those axes (the
    multiplier is not applied), or None when the axis is uncalibrated or, for y, when the
    series' y axis is uncertain or y is a fraction of the plot height.
    """
    u = np.asarray(item.u, dtype=float)
    v = np.asarray(item.v, dtype=float)
    x_cal = x_axis.calibration if x_axis is not None else None
    y_cal = y_axis.calibration if y_axis is not None and y_trusted else None
    item.sampling.update({
        "x_data_per_px": _pixel_size_record(x_cal, u),
        "x_data_unit": x_axis.unit if x_axis is not None and x_cal is not None else None,
        "x_data_multiplier": x_axis.multiplier if x_axis is not None and x_cal is not None else None,
        "y_data_per_px": _pixel_size_record(y_cal, v),
        "y_data_unit": y_axis.unit if y_cal is not None else None,
        "y_data_multiplier": y_axis.multiplier if y_cal is not None else None,
        "y_axis_role": item.y_axis_role,
        "data_per_px_basis": "median over the series' points of the size of one pixel in the printed units of its axes (multiplier not applied)",
    })


def _beyond_labelled(item: Series, axis: Optional[Axis], orientation: str, values: Optional[np.ndarray], px: np.ndarray) -> Optional[dict[str, Any]]:
    """Mark points beyond the labelled range of one axis; returns the extent, or None when none lie beyond."""
    if axis is None or axis.calibration is None or axis.labelled_range is None or values is None or px.size == 0:
        return None
    calibration = axis.calibration
    method = calibration.method or ""
    lattice = method.partition("+")[0] == _LATTICE_METHOD
    if not lattice and method.startswith("shared:"):
        # A calibration copied from another panel does not name its source's method, but the copy carries the
        # source's calibration doubts as flags (axes._share_calibrations), so a copied lattice calibration is
        # recognised by the carried log_calibration_single_label, also when the lattice had several labels.
        lattice = any(flag.code == "log_calibration_single_label" for flag in axis.flags)
    if lattice:
        # The scale rests on the lattice of unlabelled ticks anchored on a printed label (calibrate._finish_lattice;
        # often one label, so the labelled "range" is a single value): the labelled ticks do not bound what the
        # calibration used, so a point beyond them would be called an extrapolation although lattice ticks may
        # span it. Nothing true can be said against the labels here; the axis flag log_calibration_single_label
        # carries the doubt instead.
        return None
    low, high = sorted(float(v) for v in axis.labelled_range)
    if high <= low:
        # A labelled range of no width (checker, repair round 7): "beyond the labels" would call every point off
        # the one labelled tick an extrapolation, which says nothing about how far the calibration reaches, and the
        # far-beyond test (a fraction of the span) could never fire. It comes from a single-label lattice, also
        # when copied to another panel (method shared:<panel>, which the test above does not see).
        return None
    if calibration.scale == "log10" and low <= 0.0:
        return None
    ends_px = sorted(float(calibration.value_to_px(v)) for v in (low, high))
    outside = (px < ends_px[0] - _BEYOND_TOL_PX) | (px > ends_px[1] + _BEYOND_TOL_PX)
    outside &= np.isfinite(values)
    if not outside.any():
        return None
    code = _BEYOND_CODES[orientation]
    flags = item.point_flags if item.point_flags is not None else [""] * px.size
    item.point_flags = [";".join([*(c for c in codes.split(";") if c), code]) if hit else codes for codes, hit in zip(flags, outside)]
    log_scale = calibration.scale == "log10"
    scaled = np.log10(values[outside]) if log_scale else values[outside]
    lo, hi = (math.log10(low), math.log10(high)) if log_scale else (low, high)
    below = float(max(0.0, lo - float(scaled.min())))
    above = float(max(0.0, float(scaled.max()) - hi))
    span = hi - lo
    return {
        "axis": orientation,
        "n_points": int(outside.sum()),
        "labelled_range": [low, high],
        "data_range": [float(np.nanmin(values[np.isfinite(values)])), float(np.nanmax(values[np.isfinite(values)]))],
        "beyond_low": below,
        "beyond_high": above,
        "extent_unit": "decades (log10)" if log_scale else "printed units",
        "beyond_fraction_of_labelled_span": (max(below, above) / span) if span > 0 else None,
    }


def _note_beyond_labelled(item: Series, x_axis: Optional[Axis], y_axis: Optional[Axis], y_relative: bool) -> None:
    """Point codes and series flags for values extrapolated beyond the labelled ticks (calibration-6)."""
    if item.point_flags is not None:  # recomputed from scratch, so that a second call does not pile codes up
        own = set(_BEYOND_CODES.values())
        item.point_flags = [";".join(c for c in codes.split(";") if c and c not in own) for codes in item.point_flags]
    item.flags = [flag for flag in item.flags if flag.code not in _BEYOND_FLAGS]
    extents = [
        extent
        for extent in (
            _beyond_labelled(item, x_axis, "x", item.x, np.asarray(item.u, dtype=float)),
            None if y_relative else _beyond_labelled(item, y_axis, "y", item.y, np.asarray(item.v, dtype=float)),
        )
        if extent is not None
    ]
    if not extents:
        return
    words = "; ".join(
        f"{e['n_points']} points beyond the labelled {e['axis']} range {e['labelled_range'][0]:g} to {e['labelled_range'][1]:g}, "
        f"by up to {max(e['beyond_low'], e['beyond_high']):.4g} {e['extent_unit']}"
        + (f" ({e['beyond_fraction_of_labelled_span']:.0%} of the labelled span)" if e["beyond_fraction_of_labelled_span"] is not None else "")
        for e in extents
    )
    item.flags.append(make_flag("values_beyond_labelled_range", f"Values extrapolated beyond the labelled ticks: {words}.", scope="series", extents=extents))
    far = [e for e in extents if (e["beyond_fraction_of_labelled_span"] or 0.0) > _FAR_BEYOND_FRACTION]
    if far:
        item.flags.append(make_flag("values_far_beyond_labelled_range", scope="series", axes=[e["axis"] for e in far], extents=far))


def apply_calibration(series: Union[Series, Iterable[Series]], panel: Panel) -> None:
    """Fill the x, y and data-unit error bars of series from the panel's axis calibrations.

    An uncalibrated x axis leaves ``x`` as None. An uncalibrated y axis gives y as a
    fraction of the plot height and flags the series ``y_relative_only``. Error bars
    are positive extents in the direction of lower and higher data values. Points beyond
    the labelled range of an axis get a point code and the series a flag saying how far;
    ``sampling`` gets the data-unit size of a pixel on the axes the series uses.
    """
    items = [series] if isinstance(series, Series) else list(series)
    x_axis = panel.axis("x")
    x_calibration: Optional[AxisCalibration] = x_axis.calibration if x_axis is not None else None
    for item in items:
        u = np.asarray(item.u, dtype=float)
        v = np.asarray(item.v, dtype=float)
        item.x = np.asarray(x_calibration.px_to_value(u), dtype=float) if x_calibration is not None else None
        if x_calibration is not None:
            item.x_err_low, item.x_err_high = _extent_to_data(
                u, item.err_u_low, item.err_u_high, x_calibration.px_to_value, x_calibration.slope > 0
            )
        y_axis = panel.axis("y", item.y_axis_role)
        y_calibration = y_axis.calibration if y_axis is not None else None
        convert = y_calibration.px_to_value if y_calibration is not None else _relative_height(panel)
        increasing = y_calibration is not None and y_calibration.slope > 0
        if convert is None:
            item.y = None
        else:
            item.y = np.asarray(convert(v), dtype=float)
            item.y_err_low, item.y_err_high = _extent_to_data(v, item.err_v_high, item.err_v_low, convert, increasing)
        if y_calibration is None and not series_is_relative(item):
            reason = relative_y_reason(panel, item.y_axis_role)[0]
            item.flags.append(make_flag("y_relative_only", f"Y values are fractions of the plot height: {reason}.", scope="series"))
        y_trusted = y_calibration is not None and not any(flag.code == "secondary_assignment_uncertain" for flag in item.flags)
        _record_resolution(item, x_axis, y_axis, y_trusted)
        _note_beyond_labelled(item, x_axis, y_axis, y_calibration is None)


# ---------------------------------------------------------------------------
# One figure
# ---------------------------------------------------------------------------


@dataclass
class _Work:
    """What is known about a figure so far; survives an exception part-way through."""

    result: FigureResult
    raster: Optional[FigureRaster] = None


def _usable_ocr(ocr: Optional[TextReader]) -> Optional[TextReader]:
    return ocr if ocr is not None and ocr.available else None


def _note_no_ocr(result: FigureResult, cfg: PipelineConfig) -> None:
    """Say why no OCR was used for a figure, truthfully (foundation-4).

    With OCR switched off, the info flag ``ocr_disabled`` replaces any ``ocr_unavailable``
    (whose text says Tesseract was not found, which is then false; figure location raises it
    for scanned pages). With OCR on and no usable engine, ``ocr_unavailable`` stands.
    """
    if not cfg.use_ocr:
        replaced = [flag for flag in result.flags if flag.code == "ocr_unavailable"]
        result.flags = [flag for flag in result.flags if flag.code != "ocr_unavailable"]
        if not any(flag.code == "ocr_disabled" for flag in result.flags):
            note = " The page has no usable text layer, so its text could not be read." if replaced else ""
            result.flags.append(make_flag("ocr_disabled", f"OCR was switched off for this run; only text embedded in the PDF was read.{note}"))
    elif not any(flag.code == "ocr_unavailable" for flag in result.flags):
        result.flags.append(make_flag("ocr_unavailable"))


def _rotated_tokens(tokens: Sequence[TextToken], before: FigureRaster, after: FigureRaster) -> list[TextToken]:
    """Move tokens read on ``before`` into the deskewed frame of ``after``."""
    pad_u = (after.width - before.width) / 2.0
    pad_v = (after.height - before.height) / 2.0
    centre_u = (after.width - 1) / 2.0
    centre_v = (after.height - 1) / 2.0
    angle = math.radians(after.deskew_deg - before.deskew_deg)
    cos, sin = math.cos(angle), math.sin(angle)
    moved: list[TextToken] = []
    for token in tokens:
        x0, y0, x1, y1 = token.bbox
        corners = [
            (centre_u + cos * (u + pad_u - centre_u) + sin * (v + pad_v - centre_v), centre_v + cos * (v + pad_v - centre_v) - sin * (u + pad_u - centre_u))
            for u, v in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))
        ]
        us, vs = zip(*corners)
        moved.append(TextToken(token.text, (min(us), min(vs), max(us), max(vs)), token.conf, token.source, token.rotation))
    return moved


# ---------------------------------------------------------------------------
# Status and review rule: the only place that decides what counts as digitized
# ---------------------------------------------------------------------------

# Warnings that say how exported values are to be read, or that concern a title or the class
# label. They never count against a panel. Every other warning or error on an exported panel,
# on an axis its series use, or on an exported series is a reason for review (docs/DESIGN.md).
_CAVEAT_FLAGS = frozenset({
    "y_relative_only",  # reported through the panel state "relative"
    "y_axis_uncalibrated",  # the same fact on the axis
    "curve_clipped_at_plot_limit",  # the drawing itself ends at the frame
    "stacked_offset_traces",  # y is not comparable across traces; each trace is as drawn
    "axis_title_unreadable",  # a title, not a value
    "classification_low_evidence",  # the class label, not a value
    "classification_conflict",
    "no_series_found",  # reported through the panel state "failed"
    "panel_not_digitized",
})
# Notes on single tick labels. A fit resting on enough labelled ticks would expose a wrong reading
# as an outlier, so these count only below ``StageConfig.trusted_fit_min_ticks``.
_TICK_LABEL_NOTES = frozenset({
    "tick_label_decimal_inferred",
    "tick_label_low_confidence",
    "tick_label_outliers_rejected",
    "tick_label_alternative_used",
})
# Flags that ask for a look at a figure from which nothing was exported.
_REVIEW_WITHOUT_EXPORT = frozenset({"plot_axes_unresolved"})
_LOW_CONFIDENCE_POINT = "low_confidence"
_REASONS_IN_STATUS = 4  # review reasons spelled out in a status reason before "and N more"


def _counts_against(flag: QualityFlag) -> bool:
    """True for a flag that puts an exported value in doubt."""
    return flag.severity in ("warning", "error") and flag.code not in _CAVEAT_FLAGS


def _axis_name(axis: Axis) -> str:
    return f"{axis.orientation} axis" if axis.role == "primary" else f"{axis.role} {axis.orientation} axis"


def _has_printed_labels(axis: Axis) -> bool:
    """True when numbers were seen at the ticks of an axis, whether or not they could be calibrated."""
    return any(tick.label or tick.value is not None for tick in axis.ticks) or any(
        flag.code in ("calibration_failed", "tick_labels_unreadable", "broken_axis") for flag in axis.flags
    )


def relative_y_reason(panel: Panel, role: str = "primary") -> tuple[str, bool]:
    """Why y on one y axis is a fraction of the plot height, and whether a printed scale was lost.

    Three cases are kept apart: no axis line was found, labels are printed but could not be
    calibrated, and the axis prints no numbers at all. Only the last is no loss.
    """
    axis = panel.axis("y", role)
    name = "y axis" if role == "primary" else f"{role} y axis"
    if axis is None:
        return f"no {name} line was found, so y is a fraction of the estimated plot height", True
    if _has_printed_labels(axis):
        detail = next((flag.message for flag in axis.flags if flag.code in ("calibration_failed", "tick_labels_unreadable", "broken_axis")), "")
        cause = f" ({detail.rstrip('.')})" if detail else ""
        return f"the {name} has printed labels that could not be calibrated{cause}, so y is a fraction of the plot height", True
    return f"the {name} has no numeric scale, so y is a fraction of the plot height", False


def _review_reasons(panel: Panel, stage: StageConfig) -> list[str]:
    """Everything that puts the exported values of one panel in doubt, as '<where>: <flag code>'."""
    exported = [item for item in panel.series if item.x is not None]
    roles = {item.y_axis_role for item in exported}
    reasons: list[str] = []
    for flag in sorted(panel.flags, key=lambda f: (f.code, f.message)):
        if _counts_against(flag):
            reasons.append(f"panel: {flag.code}")
    for axis in panel.axes:
        used = axis.role == "primary" if axis.orientation == "x" else axis.role in roles
        if not used:
            continue
        calibration = axis.calibration
        corroborated = calibration is not None and calibration.n_ticks_used >= stage.trusted_fit_min_ticks
        named = [
            f"{_axis_name(axis)}: {flag.code}"
            for flag in sorted(axis.flags, key=lambda f: (f.code, f.message))
            if _counts_against(flag) and not (corroborated and flag.code in _TICK_LABEL_NOTES)
        ]
        if not named and axis.orientation == "y" and calibration is None and _has_printed_labels(axis):
            named.append(f"{_axis_name(axis)}: printed labels not calibrated")  # a printed scale was lost without a flag saying so
        reasons.extend(named)
    for item in exported:
        for flag in sorted(item.flags, key=lambda f: (f.code, f.message)):
            if _counts_against(flag):
                reasons.append(f"series {item.series_id}: {flag.code}")
        if item.point_flags:
            doubtful = sum(_LOW_CONFIDENCE_POINT in codes.split(";") for codes in item.point_flags)
            if doubtful and doubtful >= stage.review_low_confidence_share * len(item.point_flags):
                reasons.append(f"series {item.series_id}: {_LOW_CONFIDENCE_POINT} points ({doubtful} of {len(item.point_flags)})")
    return list(dict.fromkeys(reasons))


def _summarize(reasons: Sequence[str]) -> str:
    """The first few review reasons as text."""
    shown = "; ".join(reasons[:_REASONS_IN_STATUS])
    return shown if len(reasons) <= _REASONS_IN_STATUS else f"{shown}; and {len(reasons) - _REASONS_IN_STATUS} more"


def panel_outcome(panel: Panel, text_available: bool = True, stage: Optional[StageConfig] = None) -> PanelOutcome:
    """Decide what became of one panel. This is the single definition of a digitized panel.

    A panel counts as digitized when its x axis and every y axis its series use are
    calibrated, at least one series has numeric x, and no warning or error that puts an
    exported value in doubt lies on the panel, on those axes or on those series.
    """
    stage = stage or StageConfig()
    unsupported = next((flag for flag in panel.flags if flag.code == "unsupported_plot_type"), None)
    if unsupported is not None:
        subtype = unsupported.details.get("subtype") or (panel.classification.subtype if panel.classification is not None else "unknown")
        if subtype == "schematic" and not text_available:
            return PanelOutcome("failed", "tick labels could not be read because no OCR is available and the PDF has no text here")
        return PanelOutcome("unsupported", f"plot type outside scope: {subtype}")
    x_axis = panel.axis("x")
    if x_axis is None:
        return PanelOutcome("failed", "no x axis found")
    if x_axis.calibration is None:
        detail = next((flag.message for flag in x_axis.flags if flag.code == "calibration_failed"), "")
        return PanelOutcome("failed", f"x axis calibration failed{': ' + detail if detail else ''}")
    if not panel.series:
        found = next((flag for flag in panel.flags if flag.code == "no_series_found"), None)
        detail = found.message if found is not None else ""
        route = found.details.get("vector_route") if found is not None else None
        return PanelOutcome("failed", f"no data series recovered{': ' + detail if detail else ''}{' (vector route: ' + route + ')' if route else ''}")
    reasons = _review_reasons(panel, stage)
    review = f"review recommended ({_summarize(reasons)})" if reasons else ""
    relative_roles = sorted({item.y_axis_role for item in panel.series if series_is_relative(item)})
    if relative_roles:
        why = "; ".join(relative_y_reason(panel, role)[0] for role in relative_roles)
        return PanelOutcome("relative", f"{why}{'; ' + review if review else ''}", reasons, exported=True)
    if reasons:
        return PanelOutcome("doubtful", review, reasons, exported=True)
    return PanelOutcome("digitized", exported=True)


def _join_reasons(panels: Sequence[Panel], outcomes: Sequence[PanelOutcome], states: Collection[str]) -> str:
    """Group panels by reason: 'panels a, b: reason; panel c: other reason'."""
    grouped: dict[str, list[str]] = {}
    for panel, outcome in zip(panels, outcomes):
        if outcome.state in states:
            grouped.setdefault(outcome.reason, []).append(panel.panel_id)
    return "; ".join(f"{'panel' if len(ids) == 1 else 'panels'} {', '.join(ids)}: {reason}" for reason, ids in grouped.items())


def _set_review(result: FigureResult) -> None:
    """Fill the figure-level review fields from the flags of the figure and the outcomes of its panels."""
    reasons: list[str] = []
    exported = [panel for panel in result.panels if panel.outcome is not None and panel.outcome.exported]
    for flag in sorted(result.flags, key=lambda f: (f.code, f.message)):
        if flag.code in _REVIEW_WITHOUT_EXPORT or (exported and _counts_against(flag)):
            reasons.append(f"figure: {flag.code}")
    for panel in exported:
        for reason in panel.outcome.review_reasons:
            where, _, what = reason.partition(": ")
            reasons.append(f"panel {panel.panel_id}: {what}" if where == "panel" else f"panel {panel.panel_id}, {reason}")
    result.review_reasons = list(dict.fromkeys(reasons))
    result.review_recommended = bool(result.review_reasons)


def _set_status(result: FigureResult, text_available: bool, stage: Optional[StageConfig] = None) -> None:
    """Apply the status rules to a figure whose panels have been processed."""
    panels = result.panels
    outcomes = [panel_outcome(panel, text_available, stage) for panel in panels]
    for panel, outcome in zip(panels, outcomes):
        panel.outcome = outcome
        panel.flags = [flag for flag in panel.flags if flag.code != "panel_not_digitized"]
        if outcome.state in ("failed", "unsupported"):
            panel.flags.append(make_flag("panel_not_digitized", outcome.reason, scope="panel", state=outcome.state))
    states = {outcome.state for outcome in outcomes}
    if states == {"unsupported"}:
        result.status, result.status_reason = "unsupported", _join_reasons(panels, outcomes, {"unsupported"})
    elif states == {"digitized"}:
        result.status, result.status_reason = "digitized", ""
    elif states & {"digitized", "doubtful", "relative"}:
        result.status = "partial"
        result.status_reason = _join_reasons(panels, outcomes, {"doubtful", "relative", "failed", "unsupported"})
    else:
        result.status, result.status_reason = "failed", _join_reasons(panels, outcomes, {"failed", "unsupported"})
    _set_review(result)


# A stick whose ink colour lies further than this (RGB distance) from the colour of every traced series is
# not part of what was traced. The traced colour is the median of anti-aliased ink, which moves a thin
# stroke by a few tens of levels; colours printed to tell elements apart lie well over 100 apart (the
# overlay itself needs 120 to stand out). Example: green fraction-cut lines over a black chromatogram.
_STICK_COLOUR_TOL = 80.0


def _stick_colour_matches(rgb: np.ndarray, top: int, left: int, ink: np.ndarray, lengths: np.ndarray, columns: np.ndarray, colours: Sequence[Sequence[float]]) -> bool:
    """True when the median ink colour of one stick (its columns) lies near the colour of a traced series."""
    rows = ink.shape[0]
    pixels = [rgb[top + r, left + u] for u in columns for r in np.flatnonzero(ink[max(rows - lengths[u], 0):, u]) + max(rows - lengths[u], 0)]
    if not pixels:
        return True
    median = np.median(np.asarray(pixels, dtype=float), axis=0)
    return min(float(np.linalg.norm(median - np.asarray(c, dtype=float))) for c in colours) <= _STICK_COLOUR_TOL


def _stick_plot_evidence(rgb: np.ndarray, rect: Sequence[float], stage: StageConfig, colours: Optional[Sequence[Sequence[float]]] = None) -> Optional[dict[str, float]]:
    """Measure narrow vertical runs of ink rising from the x axis of a panel, or None when the panel has no usable ink.

    ``colours``, when given, are the colours of the series traced in the panel: only sticks of
    one of those colours count. In a traced stick spectrum the traced 'curves' are the sticks and
    their baseline, drawn in one ink; vertical lines in another colour (fraction cuts, markers)
    are drawing elements beside the data, not the data.
    """
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    height, width = rgb.shape[:2]
    margin = stage.stick_roi_margin_px
    left, top = max(0, x0 + margin), max(0, y0 + margin)
    right, bottom = min(width, x1 - margin), min(height, y1 - margin)
    if right - left < 30 or bottom - top < 30:
        return None
    gray = rgb[top:bottom, left:right].astype(float).min(axis=2)
    paper = float(np.percentile(gray, 90))
    dark = float(np.percentile(gray, 1))
    if paper - dark < stage.stick_min_contrast:
        return None
    ink = gray < paper - max(stage.stick_min_contrast, 0.4 * (paper - dark))
    if not ink.any():
        return None
    rows, columns = ink.shape
    anchor = max(3, int(round(stage.stick_anchor_fraction * rows)))
    lengths = np.zeros(columns, dtype=int)
    for u in np.flatnonzero(ink[-anchor:, :].any(axis=0)):
        column = ink[:, u]
        last = rows - anchor + int(np.flatnonzero(column[-anchor:]).min())
        row = last
        while row >= 0:
            if column[row]:
                last = row
                row -= 1
            elif last - row <= stage.stick_row_gap_px:
                row -= 1
            else:
                break
        lengths[u] = rows - last
    tall = lengths >= max(stage.stick_min_height_px, int(stage.stick_min_height_fraction * rows))
    groups, n_groups = ndi.label(tall)
    if n_groups == 0:
        return {"n_sticks": 0.0, "share_ink": 0.0, "span": 0.0, "narrow_fraction": 0.0}
    index = np.arange(1, n_groups + 1)
    widths = np.asarray(ndi.sum_labels(tall, groups, index=index), dtype=float)
    max_width = max(stage.stick_min_width_floor_px, stage.stick_max_width_factor * float(np.median(widths)))
    narrow = widths <= max_width
    n_other_colour = 0
    if colours:
        for g in np.flatnonzero(narrow):
            if not _stick_colour_matches(rgb, top, left, ink, lengths, np.flatnonzero(groups == g + 1), colours):
                narrow[g] = False
                n_other_colour += 1
    n_sticks = int(narrow.sum())
    if n_sticks == 0:
        return {"n_sticks": 0.0, "share_ink": 0.0, "span": 0.0, "narrow_fraction": 0.0, "n_sticks_other_colour": float(n_other_colour)}
    centres = np.array([float(c[0]) for c in ndi.center_of_mass(tall, groups, index=index)])[narrow]
    stick_columns = np.isin(groups, np.flatnonzero(narrow) + 1)
    in_sticks = sum(int(ink[max(rows - lengths[u], 0) :, u].sum()) for u in np.flatnonzero(stick_columns))
    return {
        "n_sticks": float(n_sticks),
        "share_ink": in_sticks / max(1, int(ink.sum())),
        "span": float(centres.max() - centres.min()) / columns if n_sticks > 1 else 0.0,
        "narrow_fraction": n_sticks / n_groups,
        "median_width_px": float(np.median(widths)),
        "n_sticks_other_colour": float(n_other_colour),
    }


def _is_stick_plot(evidence: Optional[dict[str, float]], stage: StageConfig, traced: bool = False) -> bool:
    """True when a panel is dominated by sticks (a mass spectrum drawn as lines from the baseline).

    A panel from which nothing was traced must hold little else than sticks. A panel from
    which series were traced needs a smaller share: in a chromatogram narrow vertical runs
    of ink rising from the axis are rare (tick marks, a few steep flanks), while in a stick
    spectrum the traced 'curves' are the sticks and their baseline.
    """
    share = stage.stick_min_ink_share_with_series if traced else stage.stick_min_ink_share
    return (
        evidence is not None
        and evidence["n_sticks"] >= stage.stick_min_count
        and evidence["share_ink"] >= share
        and evidence["span"] >= stage.stick_min_span
        and evidence["narrow_fraction"] >= stage.stick_min_narrow_fraction
    )


def _note_stick_plots(panels: Sequence[Panel], raster: FigureRaster, stage: StageConfig) -> None:
    """Mark stick plots as out of scope, not failed, and withdraw what was traced from them."""
    for panel in panels:
        if any(flag.code == "unsupported_plot_type" for flag in panel.flags):
            continue
        traced = bool(panel.series)
        if traced and all(item.extraction == "vector" for item in panel.series):
            continue  # vector strokes are classified one by one; sticks are already left out there
        # Only sticks in the ink of a traced series can make the traced series stick artefacts; without a
        # colour for every traced series nothing is excluded.
        colours = [item.color_rgb for item in panel.series] if traced and all(item.color_rgb is not None for item in panel.series) else None
        evidence = _stick_plot_evidence(raster.rgb, panel.plot_rect, stage, colours)
        if _is_stick_plot(evidence, stage, traced):
            panel.flags.append(
                make_flag(
                    "unsupported_plot_type",
                    "The panel holds vertical sticks rising from the baseline (a stick spectrum); no curve or marker series exists to digitize.",
                    scope="panel",
                    subtype="stick_spectrum",
                    n_series_withdrawn=len(panel.series),
                    **{key: round(value, 4) for key, value in evidence.items()},
                )
            )
            panel.series = []


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of two equally long arrays (0 when either is constant)."""
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _perspective_stack_evidence(panel: Panel, stage: StageConfig) -> Optional[dict[str, float]]:
    """Measure whether the curves of a panel form a perspective (3D waterfall) stack.

    In an x-y plot every trace is drawn against the same x axis, so traces stacked with a
    vertical offset still start (and end) at the same columns. In a perspective drawing the
    traces further back are shifted sideways as well as up, so the start column of a trace,
    or its end column where the plot frame does not cut it, moves in step with the height of
    its baseline. Only whole traces count: a trace must start and end on its own baseline (within
    ``perspective_end_tol`` of the plot height), and short ones (span below half the median
    span) are left out, so the fragments of a 2D overlay cut at crossings cannot mimic a stack. Returns
    the measurements, or None when the panel has too few curves to judge.
    """
    x0, y0, x1, y1 = panel.plot_rect
    width, height = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    end_tol = stage.perspective_end_tol * height

    def complete(item: Series) -> bool:  # starts and ends on its own baseline: a whole trace, not a flank
        order = np.argsort(item.u, kind="stable")
        v = np.asarray(item.v, dtype=float)[order]
        base = float(np.percentile(v, 90))
        return abs(float(np.median(v[:3])) - base) <= end_tol and abs(float(np.median(v[-3:])) - base) <= end_tol

    curves = [item for item in panel.series if item.series_type != "measured_marker" and item.u.size >= 5 and complete(item)]
    if curves:
        spans = np.array([float(np.ptp(item.u)) for item in curves])
        curves = [item for item, span in zip(curves, spans) if span >= 0.5 * float(np.median(spans))]
    if len(curves) < stage.perspective_min_traces:
        return None
    base = np.array([float(np.percentile(item.v, 90)) for item in curves])  # lowest ink of the trace (v grows downward)
    rise = float(np.ptp(base))
    best = {"rho": 0.0, "shift": 0.0}
    for ends in (np.array([float(item.u.min()) for item in curves]), np.array([float(item.u.max()) for item in curves])):
        rho = _rank_corr(base, ends)
        slope = float(np.polyfit(base, ends, 1)[0]) if rise > 0 else 0.0
        if abs(rho) > abs(best["rho"]):
            best = {"rho": rho, "shift": abs(slope) * rise / width}
    return {
        "n_traces": float(len(curves)),
        "rank_corr": round(best["rho"], 3),
        "shift": round(best["shift"], 4),
        "rise": round(rise / height, 4),
    }


def _note_perspective_stack(panel: Panel, stage: StageConfig) -> None:
    """Mark a panel whose curves form a perspective stack as out of scope and withdraw its series."""
    evidence = _perspective_stack_evidence(panel, stage)
    if evidence is None:
        return
    if (
        abs(evidence["rank_corr"]) >= stage.perspective_min_rank_corr
        and evidence["shift"] >= stage.perspective_min_shift
        and evidence["rise"] >= stage.perspective_min_rise
    ):
        panel.flags.append(
            make_flag(
                "unsupported_plot_type",
                "The traces are shifted sideways in step with their height, as in a perspective (3D waterfall) drawing; their positions are not on the printed x axis.",
                scope="panel",
                subtype="perspective_3d",
                **evidence,
            )
        )
        panel.series = []


def _ends(item: Series) -> tuple[float, float, float, float]:
    """First and last column of a trace and the row at each (median of three points)."""
    order = np.argsort(item.u, kind="stable")
    u = np.asarray(item.u, dtype=float)[order]
    v = np.asarray(item.v, dtype=float)[order]
    return float(u[0]), float(u[-1]), float(np.median(v[:3])), float(np.median(v[-3:]))


def _bulge(item: Series, tol: float) -> int:
    """+1 for a trace that rises between ends lying on its lowest rows (a peak or an upper arc),
    -1 for one that dips between ends lying on its highest rows (a lower arc), 0 otherwise."""
    _, _, first, last = _ends(item)
    v = np.asarray(item.v, dtype=float)
    low, high = float(v.max()), float(v.min())  # v grows downward
    if abs(first - low) <= tol and abs(last - low) <= tol and low - high > tol:
        return 1
    if abs(first - high) <= tol and abs(last - high) <= tol and low - high > tol:
        return -1
    return 0


def _drop_drawn_shapes(panel: Panel, stage: StageConfig) -> None:
    """Remove traced table rules, box edges and closed outlines: drawn shapes, not data.

    Two or more perfectly flat traces that start and end at the same columns are the rules
    of a table or the edges of a box. An upper arc and a lower arc of the same colour that
    span the same columns and meet at both ends are one closed outline (an ellipse or a
    circle drawn round a feature). A data trace has no reason to do either. Traces that run
    across nearly the whole plot are kept (a baseline), and closed outlines are only sought
    among traces narrower than ``outline_max_span`` of the plot.
    """
    x0, _, x1, _ = panel.plot_rect
    width = max(x1 - x0, 1.0)
    tol = stage.ruled_line_end_tol_px
    curves = [item for item in panel.series if item.series_type != "measured_marker" and item.u.size >= 2]
    flat = [
        item for item in curves
        if float(np.ptp(item.v)) <= stage.ruled_line_flat_px
        and stage.ruled_line_min_length_px <= float(np.ptp(item.u)) <= stage.ruled_line_max_span * width
    ]
    shapes = {
        id(item): item for item in flat
        if any(other is not item and abs(_ends(other)[0] - _ends(item)[0]) <= tol and abs(_ends(other)[1] - _ends(item)[1]) <= tol for other in flat)
    }
    arcs = [item for item in curves if item.u.size >= 5 and float(np.ptp(item.u)) <= stage.outline_max_span * width]
    meet = 2.0 * tol
    for upper in arcs:
        if _bulge(upper, meet) != 1:
            continue
        for lower in arcs:
            if lower is upper or _bulge(lower, meet) != -1:
                continue
            if upper.color_rgb is not None and lower.color_rgb is not None and float(np.linalg.norm(np.subtract(upper.color_rgb, lower.color_rgb, dtype=float))) > stage.outline_colour_tol:
                continue
            a, b = _ends(upper), _ends(lower)
            if all(abs(p - q) <= meet for p, q in zip(a, b)):
                shapes[id(upper)] = upper
                shapes[id(lower)] = lower
    if not shapes:
        return
    removed = [item for item in panel.series if id(item) in shapes]
    panel.series = [item for item in panel.series if id(item) not in shapes]
    ids = [item.series_id for item in removed]
    for entry in panel.legend_entries:
        if entry.get("series_id") in ids:
            entry["series_id"] = None
    panel.flags.append(
        make_flag(
            "drawn_shapes_removed",
            f"{len(removed)} traced lines were table rules, box edges or closed outlines drawn in the plot and were removed (series {', '.join(ids)}); they are not data.",
            scope="panel",
            series_ids=ids,
        )
    )


def _axis_signature(axis: Optional[Axis]) -> Optional[tuple[float, ...]]:
    """The printed values used to calibrate an axis, as a comparable key."""
    if axis is None or axis.calibration is None:
        return None
    values = sorted(round(float(tick.value), 6) for tick in axis.ticks if tick.used_in_fit and tick.value is not None)
    return tuple(values) if len(values) >= 2 else None


def _note_sibling_conflicts(panels: Sequence[Panel]) -> None:
    """Flag exported panels whose x and y scales repeat those of a sibling panel judged out of scope.

    Panels of one figure with the same printed x and y scales show the same kind of plot;
    when one of them was rejected as a plot type outside scope and another was digitized,
    one of the two judgements is wrong, and the digitized one must not be used unseen.
    """
    rejected = []
    for panel in panels:
        flag = next((f for f in panel.flags if f.code == "unsupported_plot_type"), None)
        signature = (_axis_signature(panel.axis("x")), _axis_signature(panel.axis("y")))
        if flag is not None and None not in signature:
            rejected.append((signature, panel.panel_id, flag.details.get("subtype") or "unknown"))
    if not rejected:
        return
    for panel in panels:
        if not panel.series or any(f.code == "unsupported_plot_type" for f in panel.flags):
            continue
        signature = (_axis_signature(panel.axis("x")), _axis_signature(panel.axis("y")))
        match = next((item for item in rejected if item[0] == signature), None)
        if match is not None:
            panel.flags.append(
                make_flag(
                    "sibling_plot_type_conflict",
                    f"Panel {match[1]} has the same printed x and y scales and was judged outside scope ({match[2]}); this panel may be the same kind of plot.",
                    scope="panel",
                    sibling=match[1],
                    subtype=match[2],
                )
            )


def _no_axes(result: FigureResult, cand: FigureCandidate, cfg: PipelineConfig, reason: str, unresolved: bool = False) -> None:
    """Record a figure in which no plot panel was found.

    ``unresolved`` marks the case where lines that could be axes were seen but no panel
    could be assembled from them: the figure may be a plot that was not read, so a person
    should look at it. Without such lines the figure is a drawing or an image.
    """
    result.classification = classify_figure([], cand, cfg.classify)
    result.flags.append(make_flag("no_axes_detected"))
    if unresolved:
        result.flags.append(make_flag("plot_axes_unresolved"))
    result.status, result.status_reason = "unsupported", reason
    _set_review(result)


def _out_of_scope_before_extraction(panel: Panel) -> bool:
    """True if the axes alone place a panel outside scope, so that extraction would only produce noise.

    Rule R2 (contour wording on molar-mass axes) is excluded because it depends on the
    panel having no series; it is decided by the final classification.
    """
    if not any(flag.code == "unsupported_plot_type" for flag in panel.flags):
        return False
    return panel.classification is None or "rule:R2" not in panel.classification.evidence


def _vector_paths(doc: pymupdf.Document, cand: FigureCandidate, raster: FigureRaster, cfg: PipelineConfig) -> list[VectorPath]:
    """Vector pieces of the figure; none when the raster no longer lines up with the page."""
    if cand.storage not in ("vector", "mixed") or raster.deskew_deg != 0.0:
        return []
    try:
        return collect_vector_paths(doc[cand.page_number - 1], cand, raster, cfg.vector)
    except Exception as error:
        logger.warning("%s: vector paths unavailable: %s: %s", cand.figure_key, type(error).__name__, error, exc_info=True)
        return []


def _digitize_panel(panel: Panel, panels: Sequence[Panel], raster: FigureRaster, tokens: Sequence[TextToken], paths: Sequence[VectorPath], cfg: PipelineConfig) -> None:
    """Extract and calibrate the series of one panel; an exception stops only this panel."""
    exclude = [other.bbox for other in panels if other.inset_of == panel.panel_id]
    before = (list(panel.flags), list(panel.legend_entries), panel.legend_bbox)
    series: list[Series] = []
    route_note = ""
    try:
        if paths:
            decision = assess_vector_route(paths, raster, panel, cfg.vector, exclude)
            route_note = getattr(decision, "reason", "") or ""
            if decision.suitable:
                series = extract_vector_series(paths, raster, panel, cfg.vector, tokens, exclude)
                route_note = "the vector route recognised no series" if not series else ""
    except Exception as error:
        logger.warning("panel %s: vector route failed: %s: %s", panel.panel_id, type(error).__name__, error, exc_info=True)
        series = []
        route_note = f"the vector route failed: {type(error).__name__}: {error}"
    try:
        if not series:
            panel.flags, panel.legend_entries, panel.legend_bbox = before
            series = extract_raster_series(raster, panel, tokens, cfg.raster, exclude)
    except Exception as error:
        logger.warning("panel %s: raster route failed: %s: %s", panel.panel_id, type(error).__name__, error, exc_info=True)
        panel.flags, panel.legend_entries, panel.legend_bbox = before
        panel.flags.append(make_flag("no_series_found", f"Series extraction failed: {type(error).__name__}: {error}", scope="panel"))
        series = []
    panel.series = series
    apply_calibration(series, panel)
    if not series and not any(flag.code == "no_series_found" for flag in panel.flags):
        panel.flags.append(make_flag("no_series_found", scope="panel"))
    if not series and route_note:
        for flag in panel.flags:
            if flag.code == "no_series_found":
                flag.details.setdefault("vector_route", route_note)
    relative_roles = sorted({item.y_axis_role for item in series if series_is_relative(item)})
    if relative_roles:
        why = "; ".join(relative_y_reason(panel, role)[0] for role in relative_roles)
        panel.flags.append(make_flag("y_relative_only", f"Y values are fractions of the plot height: {why}.", scope="panel"))


def _audit_panel(panel: Panel, panels: Sequence[Panel], raster: FigureRaster, tokens: Sequence[TextToken], cfg: PipelineConfig) -> None:
    """Independent check of the exported series against the ink; adds flags, never changes values.

    A warning layer (docs/DESIGN.md): its flags can make a panel doubtful, but a quiet audit
    never upgrades a status. ``raster`` must be the (possibly deskewed) raster whose pixel
    frame the series use. An audit failure is logged and flagged and never costs the figure.
    """
    if not panel.series:
        return
    try:
        result = audit_panel(raster.rgb, panel, tokens, cfg.audit, exclude=[o.bbox for o in panels if o.inset_of == panel.panel_id])
    except Exception as error:  # the audit must never cost a figure
        logger.warning("panel %s: audit failed: %s: %s", panel.panel_id, type(error).__name__, error, exc_info=True)
        panel.flags.append(make_flag("audit_failed", f"The ink audit could not run: {type(error).__name__}: {error}. The series were not checked.", scope="panel"))
        panel.audit = {"panel_id": panel.panel_id, "error": f"{type(error).__name__}: {error}"}
        return
    attach_audit(panel, result)
    panel.audit = result.to_dict()


def _extraction_method(panels: Sequence[Panel], cand: FigureCandidate) -> str:
    used = {item.extraction for panel in panels for item in panel.series}
    if not used:
        return ""
    if used == {"vector"}:
        return "vector"
    return {"raster_embedded": "raster_embedded", "scanned_page": "raster_scanned"}.get(cand.storage, "raster_rendered")


def _run_stages(doc: pymupdf.Document, work: _Work, cfg: PipelineConfig, ocr: Optional[TextReader]) -> None:
    """All stages for one figure, in order; ``work`` is updated as results become available."""
    result = work.result
    cand = result.candidate
    rendered = render_figure(doc, cand, cfg.figures)
    work.raster = rendered
    result.render_dpi = rendered.dpi
    if cand.is_scheme:
        result.classification = classify_figure([], cand, cfg.classify)
        result.status, result.status_reason = "unsupported", "the caption names a scheme, which is not a plot"
        return
    raster = rendered if cand.storage == "vector" else deskew(rendered, cfg.axes)
    if raster is not rendered:
        work.raster = raster
        result.deskew_deg = raster.deskew_deg
        result.flags.append(make_flag("deskew_applied", deskew_deg=round(raster.deskew_deg, 3)))
    if not has_axis_structure(raster, cfg.axes):
        _no_axes(result, cand, cfg, "no line with ticks or corners that could be a plot axis")
        return
    engine = _usable_ocr(ocr)
    if engine is None:
        _note_no_ocr(result, cfg)
    pdf_tokens = pdf_tokens_for_figure(doc, cand, rendered, cfg.figures)
    if raster is not rendered:
        pdf_tokens = _rotated_tokens(pdf_tokens, rendered, raster)
    tokens = pdf_tokens + (engine.figure_tokens(raster.rgb) if engine is not None else [])
    panels = detect_panels(raster, tokens, cfg.axes, engine)
    result.panels = panels
    if not panels:
        _no_axes(result, cand, cfg, "lines that could be plot axes were seen, but no plot panel could be assembled from them", unresolved=True)
        return
    classify_figure(panels, cand, cfg.classify)  # a first look, from axes and text alone
    paths = _vector_paths(doc, cand, raster, cfg)
    stage = _stage_config(cfg)
    for panel in panels:
        if not _out_of_scope_before_extraction(panel):
            _digitize_panel(panel, panels, raster, tokens, paths, cfg)
            _drop_drawn_shapes(panel, stage)
            if cfg.run_audit:  # after the final series are known, before the status is decided
                _audit_panel(panel, panels, raster, tokens, cfg)
    result.classification = classify_figure(panels, cand, cfg.classify)
    result.extraction_method = _extraction_method(panels, cand)
    # Plot-type gates run after the classification, which replaces its own unsupported_plot_type flags.
    for panel in panels:
        if not any(flag.code == "unsupported_plot_type" for flag in panel.flags):
            _note_perspective_stack(panel, stage)
    _note_stick_plots(panels, raster, stage)
    _note_sibling_conflicts(panels)
    _set_status(result, engine is not None or bool(tokens), _stage_config(cfg))


def _ocr_failures(ocr: Optional[TextReader]) -> int:
    """How many OCR reads (Tesseract or RapidOCR) have timed out or failed so far."""
    return int(getattr(ocr, "failures", 0) or 0) if ocr is not None else 0


def _digitize(doc: pymupdf.Document, cand: FigureCandidate, cfg: PipelineConfig, ocr: Optional[TextReader]) -> _Work:
    """Run a figure through the pipeline, turning any exception into a failed result."""
    start = time.perf_counter()
    work = _Work(FigureResult(candidate=cand, flags=list(cand.flags)))
    if not cfg.use_ocr:  # also for figures that stop before the text stage (schemes, no axes)
        _note_no_ocr(work.result, cfg)
    failures_before = _ocr_failures(ocr)
    try:
        _run_stages(doc, work, cfg, ocr)
    except Exception as error:
        logger.warning("%s: failed: %s: %s", cand.figure_key, type(error).__name__, error, exc_info=True)
        work.result.status = "failed"
        work.result.status_reason = f"exception: {type(error).__name__}: {error}"
        for panel in work.result.panels:  # nothing of a failed figure is exported
            panel.outcome = PanelOutcome("failed", work.result.status_reason)
    failed_reads = _ocr_failures(ocr) - failures_before
    if failed_reads > 0:
        work.result.flags.append(make_flag("ocr_reads_failed", f"{failed_reads} OCR read(s) of this figure timed out or failed; some text may be missing.", n_failed_reads=failed_reads))
    _set_review(work.result)  # after the last flag of the figure has been raised
    work.result.timing_s = time.perf_counter() - start
    return work


def process_figure(doc: pymupdf.Document, cand: FigureCandidate, cfg: Optional[PipelineConfig] = None, ocr: Optional[TextReader] = None) -> FigureResult:
    """Digitize one located figure. This function does not raise."""
    return _digitize(doc, cand, cfg or PipelineConfig(), ocr).result


# ---------------------------------------------------------------------------
# One PDF
# ---------------------------------------------------------------------------

_FIGURE_SELECTOR = re.compile(r"^(?P<word>figures?|figs?|schemes?)?\s*\.?\s*(?P<number>[sS]?\s?\d+[A-Za-z]?(?:[.\-]\d+)*)$", re.IGNORECASE)


def figure_matches(selector: str, cand: FigureCandidate) -> bool:
    """True if ``selector`` ("Fig.6", "figure 6", "Scheme 2", "S3", "6") or a figure key names this figure."""
    selector = selector.strip()
    if selector == cand.figure_key:
        return True
    match = _FIGURE_SELECTOR.match(selector)
    if match is None or cand.figure_number is None:
        return False
    word = (match.group("word") or "").lower()
    if word and word.startswith("scheme") != cand.is_scheme:
        return False
    wanted = re.sub(r"\s", "", match.group("number")).casefold()
    number = cand.figure_number.casefold()
    return number == wanted or (wanted.isdigit() and number.rstrip("abcdefghijklmnopqrstuvwxyz") == wanted)


@dataclass
class _PdfRun:
    """Everything one PDF contributes to a run."""

    pdf_path: str
    results: list[FigureResult]
    provenance: dict[str, Any] = field(default_factory=dict)
    n_candidates: int = 0
    ocr_versions: dict[str, Optional[str]] = field(default_factory=dict)  # engine name and versions (textread)
    elapsed_s: float = 0.0
    ocr_failures: int = 0  # OCR reads that timed out or failed in this PDF
    located: dict[str, Any] = field(default_factory=dict)  # what figure location could not place, MuPDF health, OCR binary


def _no_reader_versions(cfg: PipelineConfig) -> dict[str, Optional[str]]:
    """Provenance entry before (or without) a reader: the engine asked for and no versions."""
    return {"ocr_engine": cfg.ocr_engine if cfg.use_ocr else None, "tesseract": None, "rapidocr": None, "onnxruntime": None}


def _document_failure(pdf_path: str, reason: str) -> FigureResult:
    """A result standing for a PDF that could not be processed, so that it appears in the summary."""
    candidate = FigureCandidate(figure_key="document", pdf_path=pdf_path, page_number=0, page_size_pt=(0.0, 0.0), bbox_pt=(0.0, 0.0, 0.0, 0.0))
    return FigureResult(candidate=candidate, status="failed", status_reason=reason)


def _record(pdf: Path, stem: str, run: _PdfRun) -> dict[str, Any]:
    """Manifest entry of one PDF."""
    record: dict[str, Any] = dict(run.provenance) or {"path": str(pdf), "file_name": pdf.name}
    record["output_dir"] = stem
    record["n_candidates"] = run.n_candidates
    record["ocr_failures"] = run.ocr_failures
    record.update(run.located)
    return record


def _unplaced_record(item: UnplacedItem) -> dict[str, Any]:
    return {
        "kind": item.kind,
        "page_number": item.page_number,
        "bbox_pt": [round(float(v), 2) for v in item.bbox_pt],
        "reason_code": item.reason_code,
        "reason": item.reason,
        "figure_label": item.figure_label,
        "figure_number": item.figure_number,
        "caption": item.caption,
        "is_scheme": item.is_scheme,
    }


def _selected_unplaced(item: UnplacedItem, pdf: Path, pages: Optional[Collection[int]], figure: Optional[str]) -> bool:
    """True when an unplaced item falls in the user's selection (pages; a figure selector keeps only its caption)."""
    if pages is not None and item.page_number not in pages:
        return False
    if figure is None:
        return True
    if item.kind != "orphan_caption":
        return False  # an uncaptioned region cannot be the figure a selector names
    probe = FigureCandidate(figure_key="", pdf_path=str(pdf), page_number=item.page_number, page_size_pt=(0.0, 0.0), bbox_pt=item.bbox_pt,
                            figure_label=item.figure_label, figure_number=item.figure_number, is_scheme=item.is_scheme)
    return figure_matches(figure, probe)


def _located_record(report: LocateReport, pdf: Path, pages: Optional[Collection[int]], figure: Optional[str], ocr: Optional[TextReader]) -> dict[str, Any]:
    """Manifest fields from figure location: unplaced items (foundation-1), MuPDF health (foundation-3), OCR binary."""
    binary = getattr(ocr, "binary_paths", None)
    return {
        "unplaced": [_unplaced_record(item) for item in report.unplaced if _selected_unplaced(item, pdf, pages, figure)],
        "pdf_health": dict(report.pdf),
        "pdf_damaged": report.pdf_damaged,
        "ocr_binary_paths": binary() if callable(binary) else {"tesseract_path": None},
    }


def _run_pdf(
    pdf: Path,
    stem: str,
    out_dir: Path,
    cfg: PipelineConfig,
    pages: Optional[Collection[int]],
    figure: Optional[str],
    *,
    skip: Collection[int] = (),
    report: Optional[Callable[..., None]] = None,
) -> _PdfRun:
    """Process one PDF: locate, select, digitize and write the figures. Does not raise.

    ``skip`` holds positions in the selected figures that are already settled (a
    restart after a stopped worker). ``report`` receives progress in worker processes.
    """
    start = time.perf_counter()
    run = _PdfRun(str(pdf), [])
    doc: Optional[pymupdf.Document] = None
    ocr: Optional[TextReader] = None
    run.ocr_versions = _no_reader_versions(cfg)
    try:
        run.provenance = pdf_provenance(pdf)
        doc = open_pdf(pdf)
        ocr = make_reader(cfg)  # raises OcrEngineUnavailable when RapidOCR is asked for and missing
        if ocr is not None:
            run.ocr_versions = ocr.versions()
        # straight after open_pdf: MuPDF warnings. The reader is passed even when it is not available, so that
        # figure location can tell an engine that was not found (reader unavailable) from OCR switched off (None).
        report_ = locate_figures_report(doc, pdf, cfg.figures, ocr)
        candidates = report_.candidates
        run.located = _located_record(report_, pdf, pages, figure, ocr)
        for item in report_.unplaced:
            if item.kind == "orphan_caption":
                logger.warning("%s: page %d: %s has no figure region (%s)", pdf.name, item.page_number, item.figure_label or "a caption", item.reason)
    except Exception as error:
        logger.warning("%s: could not be processed: %s: %s", pdf.name, type(error).__name__, error, exc_info=True)
        run.results.append(_document_failure(str(pdf), f"exception: {type(error).__name__}: {error}"))
        if doc is not None:
            doc.close()
        run.ocr_failures = _ocr_failures(ocr)
        run.elapsed_s = time.perf_counter() - start
        return run
    run.n_candidates = len(candidates)
    selected = [
        cand for cand in candidates
        if (pages is None or cand.page_number in pages) and (figure is None or figure_matches(figure, cand))
    ]
    if len(selected) < len(candidates):
        logger.info("%s: %d of %d figures selected", pdf.name, len(selected), len(candidates))
    if report is not None:
        report("selected", len(selected), run.provenance, run.ocr_versions, run.located)
    software = software_versions(ocr=run.ocr_versions)
    try:
        for index, cand in enumerate(selected):
            if index in skip:
                continue
            if report is not None:
                report("figure_start", index, cand)
            work = _digitize(doc, cand, cfg, ocr)
            result = work.result
            try:
                write_figure_outputs(result, work.raster, out_dir, run.provenance, cfg, stem=stem, software=software)
            except Exception as error:
                logger.warning("%s: output failed: %s: %s", cand.figure_key, type(error).__name__, error, exc_info=True)
                result.status = "failed"
                result.status_reason = f"exception while writing outputs: {type(error).__name__}: {error}"
            run.results.append(result)
            if report is not None:
                report("figure_done", index, result)
            logger.info("%s %s: %s (%.1f s)%s", pdf.name, cand.figure_key, result.status, result.timing_s or 0.0, f" {result.status_reason}" if result.status_reason else "")
    finally:
        doc.close()
    run.ocr_failures = _ocr_failures(ocr)
    run.elapsed_s = time.perf_counter() - start
    return run


def process_pdf(
    pdf_path: PathLike,
    out_dir: PathLike,
    cfg: Optional[PipelineConfig] = None,
    *,
    pages: Optional[Collection[int]] = None,
    figure: Optional[str] = None,
) -> list[FigureResult]:
    """Digitize the figures of one PDF and write them under ``<out_dir>/<pdf_stem>/``.

    ``pages`` (1-based) and ``figure`` (see ``figure_matches``) restrict the figures processed.
    """
    pdf = Path(pdf_path).resolve()
    return _run_pdf(pdf, output_name(pdf.stem), Path(out_dir), cfg or PipelineConfig(), pages, figure).results


# ---------------------------------------------------------------------------
# Many PDFs
# ---------------------------------------------------------------------------


def collect_pdfs(paths: Iterable[PathLike]) -> list[Path]:
    """Resolve files and directories (their direct children) to a list of PDFs, without duplicates.

    Raises ``FileNotFoundError`` for a path that does not exist: silently skipping an
    input would look like a complete run.
    """
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            children = sorted((child for child in path.iterdir() if child.is_file() and child.suffix.lower() == ".pdf"), key=lambda p: p.name)
        elif path.is_file():
            children = [path]
        else:
            raise FileNotFoundError(f"no such file or directory: {raw}")
        for child in children:
            resolved = child.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def _output_dirs(pdfs: Sequence[Path]) -> dict[Path, str]:
    """One output folder per PDF; PDFs that would collide get a short hash of their path."""
    counts = Counter(output_name(pdf.stem).casefold() for pdf in pdfs)
    names: dict[Path, str] = {}
    for pdf in pdfs:
        name = output_name(pdf.stem)
        names[pdf] = name if counts[name.casefold()] == 1 else f"{name}__{hashlib.sha1(str(pdf).encode('utf-8')).hexdigest()[:8]}"
    return names


def _configure_worker(level: int) -> None:
    """Send the log of a worker process to stderr at the level of the parent."""
    logging.basicConfig(stream=sys.stderr, level=level, format="%(message)s")


def _pool_worker(
    connection: Connection,
    stems: dict[Path, str],
    out_dir: Path,
    cfg: PipelineConfig,
    pages: Optional[Collection[int]],
    figure: Optional[str],
    level: int,
) -> None:
    """Worker process: take PDFs from the parent one at a time and report progress on the connection."""
    _configure_worker(level)

    def report(kind: str, *payload: Any) -> None:
        connection.send((kind, *payload))

    while True:
        try:
            task = connection.recv()
        except (EOFError, OSError):
            return
        if task is None:
            return
        pdf, skip = task
        run = _run_pdf(pdf, stems[pdf], out_dir, cfg, pages, figure, skip=skip, report=report)
        leftovers = [result for result in run.results if result.candidate.figure_key == "document"]
        connection.send(("finish", replace(run, results=leftovers)))


@dataclass
class _PoolTask:
    """One PDF to process, possibly the rest of a PDF whose worker was stopped."""

    pdf: Path
    skip: set[int]


@dataclass
class _Slot:
    """A worker process and what it is doing."""

    process: Any
    connection: Connection
    task: Optional[_PoolTask] = None
    phase: str = "idle"  # idle | locating | figure | between
    since: float = 0.0  # when the current phase started (monotonic clock)
    current: Optional[tuple[int, FigureCandidate]] = None  # the figure in progress

    def stop(self) -> None:
        """End the worker; it may be stuck inside a C call, so it is killed and not merely asked to stop."""
        self.process.terminate()
        self.process.join(timeout=5.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=5.0)
        self.connection.close()


class _Pool:
    """Worker processes under a watchdog, one PDF per worker at a time.

    The parent keeps every figure result as it arrives. A worker that dies, or that
    makes no progress within a time limit, is replaced: the figure it was on gets a
    failed result and metadata, and a new worker finishes the rest of the PDF.
    """

    def __init__(
        self,
        pdfs: Sequence[Path],
        stems: dict[Path, str],
        out_dir: Path,
        cfg: PipelineConfig,
        workers: int,
        pages: Optional[Collection[int]],
        figure: Optional[str],
    ) -> None:
        self.pdfs = list(pdfs)
        self.stems = stems
        self.out_dir = out_dir
        self.cfg = cfg
        self.stage = _stage_config(cfg)
        self.size = min(workers, len(self.pdfs))
        self.context = multiprocessing.get_context("spawn")
        self.level = logging.getLogger().getEffectiveLevel()
        self.pages = pages
        self.figure = figure
        self.queue: deque[_PoolTask] = deque(_PoolTask(pdf, set()) for pdf in self.pdfs)
        self.runs: dict[Path, _PdfRun] = {}
        self.partial: dict[Path, dict[int, FigureResult]] = {pdf: {} for pdf in self.pdfs}
        self.total: dict[Path, int] = {}
        self.provenance: dict[Path, dict[str, Any]] = {}
        self.ocr_versions: dict[Path, dict[str, Optional[str]]] = {}
        self.located: dict[Path, dict[str, Any]] = {}  # kept from the "selected" message, so that a stopped worker loses none of it
        self.slots: list[_Slot] = []
        self.launches_left = self.size + 3 * len(self.pdfs) + 5  # guards against workers that cannot start at all

    # --- bookkeeping ---------------------------------------------------------------

    def _complete(self, pdf: Path, run: Optional[_PdfRun], documents: Sequence[FigureResult]) -> None:
        """Assemble and store the run of a PDF from the figure results received so far."""
        if run is None:
            run = _PdfRun(
                str(pdf), [], provenance=self.provenance.get(pdf, {}), n_candidates=self.total.get(pdf, 0),
                ocr_versions=dict(self.ocr_versions.get(pdf, _no_reader_versions(self.cfg))), located=dict(self.located.get(pdf, {})),
            )
        run.results = [self.partial[pdf][index] for index in sorted(self.partial[pdf])] + list(documents)
        self.runs[pdf] = run
        logger.info("[%d/%d] %s done", len(self.runs), len(self.pdfs), pdf.name)

    def _settle_figure(self, pdf: Path, index: int, cand: FigureCandidate, reason: str, code: str, seconds: float) -> None:
        """Record a figure whose worker was stopped: a failed result with metadata, and the flag."""
        logger.warning("%s %s: %s", pdf.name, cand.figure_key, reason)
        result = FigureResult(candidate=cand, status="failed", status_reason=reason, flags=[*cand.flags, make_flag(code, reason)], timing_s=seconds)
        try:
            write_figure_outputs(result, None, self.out_dir, self.provenance.get(pdf, {}), self.cfg, stem=self.stems[pdf], software=software_versions(ocr=self.ocr_versions.get(pdf, _no_reader_versions(self.cfg))))
        except Exception as error:  # the result itself is still reported
            logger.warning("%s: output failed: %s: %s", cand.figure_key, type(error).__name__, error, exc_info=True)
        self.partial[pdf][index] = result

    def _give_up_on(self, slot: "_Slot", reason: str, code: str) -> None:
        """Stop a worker, settle what it was doing and queue the rest of its PDF."""
        task = slot.task
        assert task is not None
        current = slot.current
        seconds = time.monotonic() - slot.since
        slot.stop()
        self.slots.remove(slot)
        pdf = task.pdf
        if current is not None:
            self._settle_figure(pdf, current[0], current[1], reason, code, seconds)
        elif pdf not in self.total:  # stopped before its figures were known: nothing of this PDF can be salvaged
            logger.warning("%s: %s", pdf.name, reason)
            self._complete(pdf, None, [_document_failure(str(pdf), reason)])
            return
        remaining = set(self.partial[pdf])
        if len(remaining) >= self.total.get(pdf, 0):
            self._complete(pdf, None, [])
        else:
            self.queue.appendleft(_PoolTask(pdf, remaining))

    # --- workers ---------------------------------------------------------------------

    def _launch(self) -> None:
        self.launches_left -= 1
        parent_end, child_end = self.context.Pipe()
        process = self.context.Process(
            target=_pool_worker, args=(child_end, self.stems, self.out_dir, self.cfg, self.pages, self.figure, self.level), daemon=True
        )
        process.start()
        child_end.close()
        self.slots.append(_Slot(process, parent_end))

    def _start_tasks(self) -> None:
        """Hand queued PDFs to idle workers."""
        for slot in list(self.slots):
            if slot.task is not None or not self.queue:
                continue
            task = self.queue[0]
            try:
                slot.connection.send((task.pdf, task.skip))
            except (OSError, ValueError):  # this worker has died; the task stays in the queue
                slot.stop()
                self.slots.remove(slot)
                continue
            self.queue.popleft()
            slot.task = task
            slot.phase = "locating"
            slot.since = time.monotonic()
            slot.current = None

    def _handle(self, slot: "_Slot", message: tuple) -> None:
        """Update the bookkeeping from one message of a worker."""
        kind = message[0]
        task = slot.task
        if task is None:  # a stray message after its task was settled
            return
        now = time.monotonic()
        if kind == "selected":
            self.total[task.pdf] = message[1]
            self.provenance[task.pdf] = message[2]
            self.ocr_versions[task.pdf] = message[3]
            self.located[task.pdf] = message[4] if len(message) > 4 else {}
            slot.phase = "between"
            slot.since = now
            slot.current = None
        elif kind == "figure_start":
            slot.phase = "figure"
            slot.since = now
            slot.current = (message[1], message[2])
        elif kind == "figure_done":
            self.partial[task.pdf][message[1]] = message[2]
            slot.phase = "between"
            slot.since = now
            slot.current = None
        elif kind == "finish":
            run = message[1]
            self._complete(task.pdf, run, run.results)
            slot.task = None
            slot.phase = "idle"
            slot.current = None

    def _poll(self) -> None:
        """Receive what workers have sent; a worker that disappeared gives up its task."""
        connections = {slot.connection: slot for slot in self.slots}
        for connection in wait_for_connections(list(connections), timeout=1.0):
            slot = connections[connection]
            try:
                message = connection.recv()
            except (EOFError, OSError):
                slot.process.join(timeout=5.0)  # so that the exit code is known
                if slot.task is not None:
                    self._give_up_on(slot, f"worker process ended unexpectedly (exit code {slot.process.exitcode})", "processing_aborted")
                else:
                    slot.stop()
                    self.slots.remove(slot)
                continue
            self._handle(slot, message)

    def _watch(self) -> None:
        """Stop workers that have made no progress within their time limit."""
        now = time.monotonic()
        for slot in list(self.slots):
            if slot.task is None:
                continue
            on_figure = slot.phase == "figure"
            limit = self.stage.figure_timeout_s if on_figure else self.stage.locate_timeout_s
            if limit <= 0.0 or now - slot.since <= limit:
                continue
            if on_figure:
                self._give_up_on(slot, f"processing this figure exceeded the time limit of {limit:.0f} s; the worker was stopped", "processing_timed_out")
            else:
                self._give_up_on(slot, f"no progress on this PDF for {limit:.0f} s; the worker was stopped", "processing_timed_out")

    def _fail_unstartable(self) -> None:
        """No more worker processes can be started: report every PDF not yet settled as failed."""
        reason = "worker processes could not be started"
        for pdf in self.pdfs:
            if pdf not in self.runs:
                logger.warning("%s: %s", pdf.name, reason)
                self.partial[pdf].clear()
                self._complete(pdf, None, [_document_failure(str(pdf), reason)])
        self.queue.clear()

    def run(self) -> dict[Path, _PdfRun]:
        for _ in range(self.size):
            self._launch()
        try:
            while len(self.runs) < len(self.pdfs):
                while len(self.slots) < self.size and self.launches_left > 0:
                    self._launch()
                if not self.slots:
                    self._fail_unstartable()
                    break
                self._start_tasks()
                self._poll()
                self._watch()
        finally:
            for slot in self.slots:
                try:
                    slot.connection.send(None)
                except (OSError, ValueError):
                    pass
            for slot in self.slots:
                slot.process.join(timeout=10.0)
                if slot.process.is_alive():
                    slot.stop()
        return self.runs


def _run_pool(
    pdfs: Sequence[Path],
    stems: dict[Path, str],
    out_dir: Path,
    cfg: PipelineConfig,
    workers: int,
    pages: Optional[Collection[int]],
    figure: Optional[str],
) -> dict[Path, _PdfRun]:
    """Run PDFs in worker processes; a stalled or crashed worker costs only one figure."""
    return _Pool(pdfs, stems, out_dir, cfg, workers, pages, figure).run()


def process_paths(
    paths: Iterable[PathLike],
    out_dir: PathLike,
    cfg: Optional[PipelineConfig] = None,
    *,
    workers: int = 1,
    pages: Optional[Collection[int]] = None,
    figure: Optional[str] = None,
    isolate: bool = False,
) -> dict[str, list[FigureResult]]:
    """Process files and directories of PDFs and write the run-level outputs under ``out_dir``.

    ``workers`` greater than 1 runs PDFs in separate processes. ``isolate`` runs a
    single-worker run in one worker process as well, so that the per-figure and per-PDF
    time limits and the protection against a crashing figure apply; without it (the
    default) ``workers`` 1 runs in this process, with neither. Returns the results per
    PDF path, in input order.
    """
    cfg = cfg or PipelineConfig()
    if cfg.use_ocr:
        # Stop before any work when RapidOCR is asked for and missing, or an explicit Tesseract path cannot run.
        require_engine(cfg.ocr_engine, cfg.ocr)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    pdfs = collect_pdfs(paths)
    stems = _output_dirs(pdfs)
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    isolated = workers > 1 or isolate
    if isolated:
        runs = _run_pool(pdfs, stems, root, cfg, workers, pages, figure)
    else:
        runs = {}
        for index, pdf in enumerate(pdfs, start=1):
            runs[pdf] = _run_pdf(pdf, stems[pdf], root, cfg, pages, figure)
            logger.info("[%d/%d] %s done", index, len(pdfs), pdf.name)
    results_by_pdf = {str(pdf): runs[pdf].results for pdf in pdfs}
    run_info = {
        "started_utc": started.isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - clock, 3),
        "workers": workers,
        # True: PDFs ran in worker processes under the time limits and crash protection; False: in this process, without them
        "isolated": isolated,
        "selection": {"pages": sorted(pages) if pages is not None else None, "figure": figure},
        "ocr_failures": sum(runs[pdf].ocr_failures for pdf in pdfs),
        "timing_s": {
            str(pdf): {
                "pdf": round(runs[pdf].elapsed_s, 3),
                "figures": {r.candidate.figure_key: round(r.timing_s or 0.0, 3) for r in runs[pdf].results},
            }
            for pdf in pdfs
        },
    }
    ocr_versions = next((runs[pdf].ocr_versions for pdf in pdfs if runs[pdf].ocr_versions.get("tesseract") or runs[pdf].ocr_versions.get("rapidocr")), None)
    binary_paths = next((runs[pdf].located["ocr_binary_paths"] for pdf in pdfs if (runs[pdf].located.get("ocr_binary_paths") or {}).get("tesseract_path")), None)
    write_run_outputs(
        results_by_pdf,
        root,
        cfg,
        pdf_records={str(pdf): _record(pdf, stems[pdf], runs[pdf]) for pdf in pdfs},
        software=software_versions(ocr=ocr_versions or _no_reader_versions(cfg)),
        run_info=run_info,
        binary_paths=binary_paths or {"tesseract_path": None},
    )
    return results_by_pdf
