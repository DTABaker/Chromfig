"""Score exported pipeline results against benchmark truth and the visual census.

The scores come from the files a user receives (``data/<figure_key>.csv`` and
``metadata/<figure_key>.json``), so that everything between pixels and those files is
under test. :func:`evaluate_benchmark` and :func:`evaluate_census` can run the real
pipeline first (give ``pdf_dir`` / ``pdf_dirs``) or score existing outputs.

Conventions
-----------
- ``working units`` are the units in which errors are measured: axis values on a linear
  axis, log10(value) on a logarithmic axis (decades), and fractions of the plot height on
  an axis with no printed scale. Percent of span is relative to the axis limits in the
  same space. On log axes the relative error of the value in percent is reported too.
- Curves are compared on the truth grid over the x range both cover, by linear
  interpolation of the found curve. A raster trace is never interpolated across a gap:
  truth grid points inside a gap are skipped and lower the coverage. RMSE, MAE and maximum
  error therefore describe only the covered part; they are always reported with
  ``coverage`` and with ``curve_hit_fraction``, which counts uncovered truth as missed.
- ``curve_hit_fraction`` is the fraction of the truth curve (sampled along its drawn length) that the found curve passes
  within ``curve_hit_tol_pct_span`` of, measured in the plane of the plot with each axis
  scaled to its span (so a steep peak flank shifted slightly in x is not a miss). Truth
  the found curve does not reach is a miss. ``curve_precision`` is the fraction of the found
  curve (sampled the same way) within the same tolerance of its truth partner; a found curve with no truth
  partner scores 0, as an unpaired marker series does in ``marker_precision``.
- Series are paired by optimal assignment, curves and markers separately. For curves the
  cost is the mean y distance over the overlapping x range, as a fraction of the axis span,
  plus a small penalty for uncovered truth. For markers it is the symmetric mean distance
  between the point sets in the plane of the plot, because series of a critical diagram
  share their molar-mass levels and can be vertical, so y distance alone cannot tell them
  apart. A pair farther apart than a ceiling (``curve_pair_max_mae_fraction``,
  ``marker_pair_max_distance_fraction``) is not formed: the truth series counts as missed
  and the found one as extra, instead of as a very bad digitization of the wrong series.
- Failed or missing cases are never dropped. In the aggregates a failure counts as an
  infinite error and as a score of zero, so medians and worst cases include them.
- ``case_not_refused`` (formerly ``case_ok``) only says that the pipeline did not report
  the figure as failed or unsupported and that a negative control was handled acceptably.
  ``case_strict_ok`` requires everything: acceptable class, right panel count, every panel
  classified right, right series count with no series missed or extra, series types right,
  scales and printed tick values right, and curve, marker and error-bar errors within the
  ``strict_*`` thresholds. Each case row lists the defects that made it fail.
- Error bars: a bar end whose cap lies wholly under its marker (truth ``errbar_end_visible``
  false) cannot be seen in the figure and is not required; one the pipeline reports anyway is
  scored. A bar end reported where the truth draws none is the defect ``error_bars_invented``
  and lowers ``errorbar_none_invented``.
- A found curve is compared as y(x): its points are cut into sub-paths at the ``gap_before_*``
  point flags, sorted by x within each sub-path and cut again at raster gaps; RMSE, coverage,
  hit fraction and precision all use these runs and never join two of them.

Reference values of the census are evidence, not ground truth: tables and text can
contradict a figure. Each value is compared in two ways. The lenient comparison takes the
nearest coordinate of any series on the axis; with many candidates it agrees by chance, so
it is reported with a chance rate: the same procedure on the printed values deliberately
falsified by the factors in ``reference_falsify_factors``. The series comparison uses only
the found series whose legend label is the series the census names. Differences are given
in percent of the value and in percent of the axis span. Rows keep the census
``correspondence``, ``source`` and ``note``.

Census splits (``validation/gold/split.json``): ``dev`` is in-sample (the pipeline was tuned
on it), ``holdout`` is out-of-sample, and ``holdout_touched`` holds papers meant for the
hold-out that were used during development, so they are not out-of-sample. One evaluation
uses exactly one split.
"""

from __future__ import annotations

import copy
import csv
import difflib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .. import __version__
from ..export import RELATIVE_Y_UNIT, series_is_relative
from ..models import FigureRaster
from ..textparse import parse_axis_title, parse_tick_label
from .census_classify import (
    PREDICTED_LABELS,
    ROW_CLASSES,
    _figure_key,
    default_gold_dir,
    default_pdf_dirs,
    expected_figure_label,
    expected_label,
)
from .generate import DEFAULT_SEED, apply_page_transform, errbar_end_visibility, generate_benchmark

__all__ = [
    "AxisMap",
    "CENSUS_SPLITS",
    "EvalConfig",
    "PanelScales",
    "SPLIT_MEANINGS",
    "Trace",
    "apex_errors",
    "compare_routes",
    "curve_errors",
    "curve_hit_fraction",
    "errorbar_errors",
    "evaluate_benchmark",
    "evaluate_census",
    "evaluate_vector_vs_raster",
    "load_census_split",
    "marker_errors",
    "read_exported_figures",
    "rescore_benchmark",
    "rescore_census",
    "run_benchmark",
    "run_census",
    "run_pipeline",
]

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


@dataclass(frozen=True)
class EvalConfig:
    """Thresholds of the evaluation."""

    min_truth_grid: int = 201  # polylines with fewer vertices are compared on at least this many points
    max_gap_px: float = 3.0  # a jump of more columns than this in a raster trace is a gap, not interpolated
    gap_factor: float = 5.0  # same rule in x when pixel columns are unavailable, relative to the median step
    min_overlap_points: int = 3  # fewer truth grid points in the common x range cannot define a mean distance
    coverage_penalty: float = 0.1  # matching cost added per unit of uncovered truth grid
    apex_prominence_fraction: float = 0.05  # peaks need this prominence, as a fraction of the curve's y range
    apex_match_fraction: float = 0.02  # an apex must lie within this fraction of the x span of its partner
    marker_match_diameters: float = 1.0  # a marker is recovered if within this many marker diameters
    default_marker_size_pt: float = 5.0  # used when the truth records no marker size
    tick_value_rel_tol: float = 1e-6  # printed tick values must agree to this relative tolerance
    title_agreement: float = 0.8  # similarity of normalized text above which two axis titles are "text close" (lenient)
    shared_frame_min_ticks: float = 0.6  # tick overlap needed to attach a lettered panel to a shared frame
    worst_series_listed: int = 15  # rows in the worst-series list of a report
    # Tolerance of curve_hit_fraction and curve_precision, in percent of each axis span. On a
    # printed plot 150-300 pt wide, 1 % of the span is 1.5-3 pt: one to three stroke widths of
    # a 0.5-1 pt line, about what a careful reader can tell apart by eye. A found curve farther
    # off than that is a different reading, not the same line.
    curve_hit_tol_pct_span: float = 1.0
    # Pairing ceilings. A found curve whose mean y distance from a truth curve over their
    # common x range is a tenth of the plot height, or a marker set whose symmetric mean
    # distance is a tenth of the plot, is not a reading of that series; it is left unpaired.
    curve_pair_max_mae_fraction: float = 0.10
    marker_pair_max_distance_fraction: float = 0.10
    # Thresholds of case_strict_ok. RMSE and marker position error use the same 1 % of span
    # as curve_hit_tol_pct_span. At least 90 % of a curve must be hit: this allows the very
    # ends to disappear under the axis frame or a tick mark, but not a curve found over a
    # fraction of its length, as happens when overlapping curves are confused.
    strict_curve_rmse_pct_span: float = 1.0
    strict_curve_hit_fraction: float = 0.9
    strict_marker_pos_err_pct_span: float = 1.0
    strict_errorbar_err_pct_span: float = 1.0
    # Census reference values: tolerances of the reported hit counts and the factors used to
    # falsify printed values for the chance rate. A falsified value is off by 13-15 %, three
    # times the 5 % tolerance, so any "hit" it scores comes from another coordinate nearby.
    reference_pct_value_tol: float = 5.0
    # 2 % of the span is about half the distance between minor ticks on a typical axis with
    # 5 major and 5 minor intervals; a reader of the printed figure could place a value that well.
    # That reasoning is for a linear axis. On a log axis the same 2 % of a span of D decades is a
    # factor 10**(0.02 * D) on the value (about 20 % over four decades); rows and reports state it
    # in decades and in percent of the value (pct_span_tol_decades, pct_span_tol_pct_value).
    reference_pct_span_tol: float = 2.0
    reference_falsify_factors: tuple[float, ...] = (0.87, 1.15)


# ---------------------------------------------------------------------------
# Reading the pipeline outputs
# ---------------------------------------------------------------------------


def _series_kind(series_type: str) -> Optional[str]:
    """Matching group of a series type; connecting lines are not data series."""
    if series_type == "connecting_line":
        return None
    return "marker" if series_type == "measured_marker" else "curve"


@dataclass
class Trace:
    """One series in axis units, from truth, an exported CSV or an extractor."""

    key: str
    series_type: str
    role: str  # primary | secondary
    x: np.ndarray
    y: np.ndarray
    x_px: Optional[np.ndarray] = None  # raster column of each point, for gap detection
    relative: bool = False  # y holds fractions of the plot height
    vector: bool = False  # vertices of a drawn path: straight runs between them are real ink
    marker_size_pt: Optional[float] = None
    has_peaks: bool = False  # truth curve built from peaks, scored for apex position and height
    label: str = ""  # legend label of an exported series (truth: series label)
    # Error-bar extents as positive distances in axis units toward lower and higher values;
    # None when the series has no error bars in that direction.
    yerr_low: Optional[np.ndarray] = None
    yerr_high: Optional[np.ndarray] = None
    xerr_low: Optional[np.ndarray] = None
    xerr_high: Optional[np.ndarray] = None
    # True where the exported point starts a new sub-path: the drawn line between it and the
    # previous point was left out (point flags ``gap_before_*``), so the two must not be joined.
    breaks: Optional[np.ndarray] = None
    # Truth only: per extent column (``yerr_low`` ...), True where the cap of the bar end shows
    # outside the marker, False where it lies wholly under it, None where there is no bar.
    errbar_visible: Optional[dict[str, Optional[list[Optional[bool]]]]] = None

    @property
    def kind(self) -> Optional[str]:
        return _series_kind(self.series_type)


@dataclass
class ExportedFigure:
    """One figure as written by the pipeline."""

    key: str
    meta: dict[str, Any]
    traces: dict[str, list[Trace]] = field(default_factory=dict)  # by panel id, sorted by series id

    @property
    def status(self) -> str:
        return str(self.meta.get("status", ""))

    @property
    def reason(self) -> str:
        return str(self.meta.get("status_reason", ""))

    @property
    def panels(self) -> list[dict[str, Any]]:
        return list(self.meta.get("panels") or [])

    @property
    def page(self) -> Optional[int]:
        return (self.meta.get("figure") or {}).get("page")

    @property
    def number_key(self) -> Optional[tuple[str, str]]:
        """Kind and printed number of the figure, comparable with ``census_classify._figure_key``."""
        block = self.meta.get("figure") or {}
        number = block.get("figure_number")
        if number in (None, ""):
            return None
        return ("scheme" if block.get("is_scheme") else "fig", str(number))

    @property
    def figure_class(self) -> Optional[str]:
        return (self.meta.get("classification") or {}).get("label")

    def panel_traces(self, panel_id: str) -> list[Trace]:
        return list(self.traces.get(panel_id, []))


def _number(text: Optional[str]) -> float:
    if text is None or not text.strip():
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def _error_column(rows: Sequence[Mapping[str, str]], name: str) -> Optional[np.ndarray]:
    """Error-bar extents of one column, or None if no point of the series has one."""
    values = np.array([_number(r.get(name)) for r in rows], dtype=float)
    return values if np.isfinite(values).any() else None


# Point-flag codes starting with this prefix mean "do not join this point to the previous one"
# (vector_series.POINT_FLAG_MEANINGS: gap_before_clipped, gap_before_hidden).
_BREAK_FLAG_PREFIX = "gap_before"


def _point_breaks(flags: Optional[Sequence[str]]) -> Optional[np.ndarray]:
    """True where a point's flags say it starts a new sub-path; None if no point does."""
    if not flags:
        return None
    breaks = np.array([any(code.startswith(_BREAK_FLAG_PREFIX) for code in (f or "").split(";")) for f in flags], dtype=bool)
    return breaks if breaks.any() else None


def _break_column(rows: Sequence[Mapping[str, str]]) -> Optional[np.ndarray]:
    return _point_breaks([r.get("point_flags") or "" for r in rows])


def _optional_array(values: Any) -> Optional[np.ndarray]:
    return None if values is None else np.asarray(values, dtype=float)


def _read_series_csv(path: Path, vector_ids: set[tuple[str, str]]) -> dict[str, list[Trace]]:
    """Group the long-format table of one figure into traces per panel."""
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault((row["panel_id"], row["series_id"]), []).append(row)
    traces: dict[str, list[Trace]] = {}
    for (panel_id, series_id), rows in sorted(grouped.items()):
        rows.sort(key=lambda r: _number(r.get("point_index")))
        x = np.array([_number(r.get("x")) for r in rows], dtype=float)
        y = np.array([_number(r.get("y")) for r in rows], dtype=float)
        px = np.array([_number(r.get("x_px")) for r in rows], dtype=float)
        trace = Trace(
            key=series_id,
            series_type=rows[0].get("series_type", ""),
            role=rows[0].get("y_axis") or "primary",
            x=x,
            y=y,
            x_px=px if np.isfinite(px).all() else None,
            relative=(rows[0].get("y_unit") or "") == RELATIVE_Y_UNIT,
            vector=(panel_id, series_id) in vector_ids,
            label=rows[0].get("series_label") or "",
            yerr_low=_error_column(rows, "y_err_low"),
            yerr_high=_error_column(rows, "y_err_high"),
            xerr_low=_error_column(rows, "x_err_low"),
            xerr_high=_error_column(rows, "x_err_high"),
            breaks=_break_column(rows),
        )
        traces.setdefault(panel_id, []).append(trace)
    return traces


def _vector_series_ids(meta: Mapping[str, Any]) -> set[tuple[str, str]]:
    """(panel id, series id) of every series that came from PDF paths."""
    ids: set[tuple[str, str]] = set()
    for panel in meta.get("panels") or []:
        for item in panel.get("series") or []:
            if item.get("extraction") == "vector":
                ids.add((str(panel.get("panel_id")), str(item.get("series_id"))))
    return ids


def read_exported_figures(pdf_output_dir: Path) -> list[ExportedFigure]:
    """All figures exported for one PDF, sorted by figure key."""
    meta_dir = pdf_output_dir / "metadata"
    if not meta_dir.is_dir():
        return []
    figures: list[ExportedFigure] = []
    for path in sorted((p for p in meta_dir.iterdir() if p.suffix == ".json"), key=lambda p: p.name):
        meta = json.loads(path.read_text(encoding="utf-8"))
        csv_path = pdf_output_dir / "data" / f"{path.stem}.csv"
        traces = _read_series_csv(csv_path, _vector_series_ids(meta)) if csv_path.is_file() else {}
        figures.append(ExportedFigure(key=path.stem, meta=meta, traces=traces))
    return figures


def _find_output_dir(pipeline_out: Path, pdf_stem: str) -> Optional[Path]:
    """Output folder of a PDF: the stem, or the entry that matches it apart from punctuation."""
    direct = pipeline_out / pdf_stem
    if direct.is_dir():
        return direct
    if not pipeline_out.is_dir():
        return None
    wanted = _alnum(pdf_stem)
    for entry in sorted(pipeline_out.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and _alnum(entry.name) == wanted:
            return entry
    return None


def _alnum(text: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _select_figure(figures: Sequence[ExportedFigure], label: Optional[str], page: Optional[int]) -> Optional[ExportedFigure]:
    """The exported figure with the wanted printed number, else one on the wanted page."""
    key = _figure_key(label)

    def score(figure: ExportedFigure) -> tuple[bool, bool]:
        return (key is not None and figure.number_key == key, page is not None and figure.page == page)

    best = max(figures, key=score, default=None)
    return best if best is not None and any(score(best)) else None


def _panel_axes(panel: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Exported axes of a panel by (orientation, role)."""
    return {(str(a.get("orientation")), str(a.get("role", "primary"))): a for a in panel.get("axes") or []}


def _panel_class(panel: Mapping[str, Any]) -> Optional[str]:
    return (panel.get("classification") or {}).get("label")


# ---------------------------------------------------------------------------
# Axis spaces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxisMap:
    """Maps axis values to working units and to fractions of the axis span."""

    space: str  # data | log10 | fraction
    lo: float  # value at the first plot edge
    hi: float  # value at the second plot edge

    def work(self, values: Any) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        if self.space == "log10":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log10(v)
        if self.space == "fraction":
            return (v - self.lo) / (self.hi - self.lo)
        return v

    @property
    def span(self) -> float:
        if self.space == "fraction":
            return 1.0
        return float(abs(self.work(self.hi) - self.work(self.lo)))

    def fraction(self, values: Any) -> np.ndarray:
        lo, hi = self.work(self.lo), self.work(self.hi)
        return (self.work(values) - lo) / (hi - lo)


@dataclass(frozen=True)
class PanelScales:
    """How the axes of one panel are measured."""

    x: AxisMap
    y: Mapping[str, AxisMap]  # by role: primary and, if present, secondary
    width_pt: float
    height_pt: float


@dataclass(frozen=True)
class _YFrame:
    """Truth and found y values expressed in one common space."""

    truth: np.ndarray
    found: np.ndarray
    span: float
    space: str
    issues: tuple[str, ...] = ()


def _y_frame(truth: Trace, found: Trace, scales: PanelScales) -> Optional[_YFrame]:
    """Put truth and found y in a common space, or None if they cannot be compared."""
    return _y_frame_values(truth, found, scales, truth.y, found.y)


def _y_frame_values(truth: Trace, found: Trace, scales: PanelScales, truth_y: Any, found_y: Any) -> Optional[_YFrame]:
    """Like ``_y_frame`` for other y values of the same two series, such as error-bar ends."""
    truth_map = scales.y.get(truth.role, scales.y["primary"])
    if found.relative:
        issues = () if truth_map.space == "fraction" else ("y_calibration_lost",)
        return _YFrame(truth_map.fraction(truth_y), np.asarray(found_y, dtype=float), 1.0, "fraction", issues)
    if truth_map.space == "fraction":
        return None  # a numeric reading of an axis that prints no numbers
    if found.role == truth.role:
        return _YFrame(truth_map.work(truth_y), truth_map.work(found_y), truth_map.span, truth_map.space)
    found_map = scales.y.get(found.role)
    if found_map is None or found_map.space == "fraction":
        return None
    return _YFrame(truth_map.fraction(truth_y), found_map.fraction(found_y), 1.0, "fraction", ("y_axis_role_mismatch",))


# ---------------------------------------------------------------------------
# Comparing one pair of traces
# ---------------------------------------------------------------------------


@dataclass
class CurveFit:
    """Errors of a found curve on the truth grid, in working units."""

    n_points: int
    coverage: float
    rmse: float
    mae: float
    max_abs: float
    delta: np.ndarray = field(repr=False)
    n_grid: int = 0  # truth grid points in all, covered or not


def _sorted_points(x: Any, y: Any, px: Any = None) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Finite points sorted by x, with duplicates of x averaged."""
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    px_arr = None if px is None else np.asarray(px, dtype=float)
    keep = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[keep], y_arr[keep]
    px_arr = None if px_arr is None else px_arr[keep]
    order = np.argsort(x_arr, kind="stable")
    x_arr, y_arr = x_arr[order], y_arr[order]
    px_arr = None if px_arr is None else px_arr[order]
    unique, inverse, counts = np.unique(x_arr, return_inverse=True, return_counts=True)
    if unique.size < x_arr.size:
        y_arr = np.bincount(inverse, weights=y_arr) / counts
        px_arr = None if px_arr is None else np.bincount(inverse, weights=px_arr) / counts
        x_arr = unique
    return x_arr, y_arr, px_arr


def _truth_grid(x: np.ndarray, y: np.ndarray, cfg: EvalConfig) -> tuple[np.ndarray, np.ndarray]:
    """Truth vertices, resampled in working units when they are too few to act as a grid."""
    x_t, y_t, _ = _sorted_points(x, y)
    if x_t.size < cfg.min_truth_grid and x_t.size >= 2:
        grid = np.union1d(x_t, np.linspace(x_t[0], x_t[-1], cfg.min_truth_grid))
        return grid, np.interp(grid, x_t, y_t)
    return x_t, y_t


def _gap_intervals(x: np.ndarray, px: Optional[np.ndarray], vector: bool, cfg: EvalConfig) -> np.ndarray:
    """True for the intervals between consecutive x-sorted found points that must not be interpolated across."""
    n = max(x.size - 1, 0)
    if vector or n == 0:
        return np.zeros(n, dtype=bool)
    if px is not None and np.isfinite(px).all():
        return np.abs(np.diff(px)) > cfg.max_gap_px
    dx = np.diff(x)
    steps = dx[dx > 0]
    if steps.size == 0:
        return np.zeros(n, dtype=bool)
    return dx > cfg.gap_factor * float(np.median(steps))


def _found_runs(
    x: Any, y: Any, px: Any, vector: bool, cfg: EvalConfig, breaks: Any = None, merge_duplicates: bool = True
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The drawn runs of a found curve, each sorted by x; no two runs may be joined.

    A curve series is compared as y(x). Its exported points are first cut into sub-paths
    where the export says the drawn line was left out (``breaks``, from the ``gap_before_*``
    point flags), in the exported point order. Each sub-path is then sorted by x, so that
    the result does not depend on the order in which points were written, and cut again at
    raster gaps (``_gap_intervals``). ``merge_duplicates`` averages points of equal x, as
    the y(x) interpolation of ``curve_errors`` needs; ``curve_hit_fraction`` keeps them, so
    that a vertical stretch of line keeps its length.
    """
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    px_arr = None if px is None else np.asarray(px, dtype=float)
    piece = np.zeros(x_arr.size, dtype=int)
    if breaks is not None:
        flags = np.asarray(breaks, dtype=bool)
        if flags.size == x_arr.size:
            piece = np.cumsum(flags)  # a break on a dropped (non-finite) point still separates its neighbours
    keep = np.isfinite(x_arr) & np.isfinite(y_arr)
    runs: list[tuple[np.ndarray, np.ndarray]] = []
    for label in np.unique(piece[keep]):
        member = keep & (piece == label)
        sub_px = None if px_arr is None else px_arr[member]
        if merge_duplicates:
            sx, sy, spx = _sorted_points(x_arr[member], y_arr[member], sub_px)
        else:
            order = np.argsort(x_arr[member], kind="stable")
            sx, sy = x_arr[member][order], y_arr[member][order]
            spx = None if sub_px is None else sub_px[order]
        gaps = _gap_intervals(sx, spx, vector, cfg)
        cuts = np.flatnonzero(gaps) + 1
        runs.extend(zip(np.split(sx, cuts), np.split(sy, cuts)))
    return [(rx, ry) for rx, ry in runs if rx.size]


def curve_errors(
    truth_x: np.ndarray,
    truth_y: np.ndarray,
    found_x: np.ndarray,
    found_y: np.ndarray,
    found_px: Optional[np.ndarray] = None,
    vector: bool = False,
    cfg: Optional[EvalConfig] = None,
    found_breaks: Optional[np.ndarray] = None,
) -> Optional[CurveFit]:
    """Compare a found curve with the truth grid over their common x range; inputs in working units.

    The found curve is taken as the runs of ``_found_runs``: each is interpolated only over
    its own x range, never across a raster gap or between sub-paths. A grid point covered by
    several runs (sub-paths overlapping in x) is compared with their mean.
    """
    cfg = cfg or EvalConfig()
    grid, truth_on_grid = _truth_grid(np.asarray(truth_x, dtype=float), np.asarray(truth_y, dtype=float), cfg)
    runs = _found_runs(found_x, found_y, found_px, vector, cfg, found_breaks)
    if grid.size == 0 or sum(rx.size for rx, _ in runs) < 2:
        return None
    total = np.zeros(grid.size)
    count = np.zeros(grid.size, dtype=int)
    for rx, ry in runs:
        cover = (grid >= rx[0]) & (grid <= rx[-1])
        total[cover] += np.interp(grid[cover], rx, ry)
        count[cover] += 1
    usable = count > 0
    if not usable.any():
        return None
    delta = total[usable] / count[usable] - truth_on_grid[usable]
    delta = delta[np.isfinite(delta)]
    if delta.size == 0:
        return None
    abs_delta = np.abs(delta)
    return CurveFit(
        n_points=int(delta.size),
        coverage=float(usable.sum() / grid.size),
        rmse=float(np.sqrt(np.mean(delta**2))),
        mae=float(np.mean(abs_delta)),
        max_abs=float(abs_delta.max()),
        delta=delta,
        n_grid=int(grid.size),
    )


def _densify(points: np.ndarray, skip: np.ndarray, step: float) -> np.ndarray:
    """Points of a polyline plus points along each segment not skipped, at most ``step`` apart."""
    if points.shape[0] < 2:
        return points
    seg = points[1:] - points[:-1]
    length = np.hypot(seg[:, 0], seg[:, 1])
    total = float(length[~skip].sum())
    step = max(step, total / 2e6)  # bounds the memory used by a pathological trace
    pieces = np.where(skip, 1, np.maximum(np.ceil(length / step).astype(int), 1))
    interior = pieces - 1
    if not interior.any():
        return points
    index = np.repeat(np.arange(seg.shape[0]), interior)
    starts = np.cumsum(interior) - interior
    local = np.arange(index.size) - np.repeat(starts, interior) + 1
    t = local / pieces[index]
    return np.vstack([points, points[index] + t[:, None] * seg[index]])


def curve_hit_fraction(
    truth_x: np.ndarray,
    truth_y: np.ndarray,
    found_x: np.ndarray,
    found_y: np.ndarray,
    x_span: float,
    y_span: float,
    found_px: Optional[np.ndarray] = None,
    vector: bool = False,
    cfg: Optional[EvalConfig] = None,
    found_breaks: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Coverage-aware agreement of a found curve with a truth curve; inputs in working units.

    Both curves are taken as polylines in the plane of the plot with each axis divided by
    its span. As in ``curve_errors``, the found curve is the runs of ``_found_runs``: sorted
    by x within each sub-path and never joined across a raster gap or between sub-paths, so
    the exported point order cannot add ink. The truth curve is taken in its point order,
    which is the order in which the generator drew it.
    Each polyline is sampled along its length at a quarter of the tolerance.
    ``curve_hit_fraction``: share of the samples of the truth curve that lie within the
    tolerance of the found curve; truth the found curve does not reach is a miss.
    ``curve_precision``: share of the samples of the found curve within the tolerance of the
    truth curve. Because of the sampling, a point counts as hit when it is within 7/8 of the
    tolerance, never when it is farther than the tolerance.
    """
    from scipy.spatial import cKDTree

    cfg = cfg or EvalConfig()
    tol = cfg.curve_hit_tol_pct_span / 100.0
    tx, ty = np.asarray(truth_x, dtype=float), np.asarray(truth_y, dtype=float)
    keep_t = np.isfinite(tx) & np.isfinite(ty)
    truth_pts = np.column_stack([tx[keep_t] / x_span, ty[keep_t] / y_span])
    row: dict[str, float] = {"curve_hit_fraction": 0.0, "curve_precision": 0.0}
    runs = _found_runs(found_x, found_y, found_px, vector, cfg, found_breaks, merge_duplicates=False)
    if truth_pts.shape[0] == 0 or not runs:
        return row
    truth_line = _densify(truth_pts, np.zeros(truth_pts.shape[0] - 1, dtype=bool), tol / 4.0)
    pieces = []
    for rx, ry in runs:
        points = np.column_stack([rx / x_span, ry / y_span])
        pieces.append(_densify(points, np.zeros(points.shape[0] - 1, dtype=bool), tol / 4.0))
    found_line = np.vstack(pieces)
    near_truth, _ = cKDTree(found_line).query(truth_line, distance_upper_bound=tol)
    near_found, _ = cKDTree(truth_line).query(found_line, distance_upper_bound=tol)
    row["curve_hit_fraction"] = float(np.isfinite(near_truth).mean())
    row["curve_precision"] = float(np.isfinite(near_found).mean())
    return row


def _percent_of_value(delta_log10: np.ndarray) -> np.ndarray:
    """Relative error of the value, in percent, from a difference of log10 values."""
    return 100.0 * np.abs(10.0**delta_log10 - 1.0)


def _apexes(x: np.ndarray, y: np.ndarray, cfg: EvalConfig, minima: bool = False) -> np.ndarray:
    """Indices of the peak apexes of a curve (troughs when ``minima``)."""
    if y.size < 3:
        return np.zeros(0, dtype=int)
    span = float(np.ptp(y))
    if span <= 0:
        return np.zeros(0, dtype=int)
    signal = -y if minima else y
    indices, _ = find_peaks(signal, prominence=cfg.apex_prominence_fraction * span)
    return indices


def _assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Optimal assignment on a cost matrix; infinite or NaN entries are forbidden pairs."""
    if cost.size == 0:
        return []
    finite = np.isfinite(cost)
    if not finite.any():
        return []
    forbidden = (float(np.abs(cost[finite]).sum()) + 1.0) * (max(cost.shape) + 1)
    rows, cols = linear_sum_assignment(np.where(finite, cost, forbidden))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if finite[i, j]]


def apex_errors(
    truth_x: np.ndarray,
    truth_y: np.ndarray,
    found_x: np.ndarray,
    found_y: np.ndarray,
    x_span: float,
    y_span: float,
    cfg: Optional[EvalConfig] = None,
) -> Optional[dict[str, float]]:
    """Peak apex position and height errors of a curve, in working units; None if the truth has no apex."""
    cfg = cfg or EvalConfig()
    tx, ty, _ = _sorted_points(truth_x, truth_y)
    fx, fy, _ = _sorted_points(found_x, found_y)
    truth_apex, found_apex = _apexes(tx, ty, cfg), _apexes(fx, fy, cfg)
    if truth_apex.size == 0:
        return None
    distance = np.abs(tx[truth_apex][:, None] - fx[found_apex][None, :]) if found_apex.size else np.zeros((truth_apex.size, 0))
    cost = np.where(distance <= cfg.apex_match_fraction * x_span, distance, np.inf)
    pairs = _assign(cost)
    row: dict[str, float] = {
        "apex_true": truth_apex.size,
        "apex_found": found_apex.size,
        "apex_matched": len(pairs),
        "apex_recall": len(pairs) / truth_apex.size,
        "apex_precision": len(pairs) / found_apex.size if found_apex.size else 0.0,
    }
    if pairs:
        i, j = map(np.array, zip(*pairs))
        dx = np.abs(fx[found_apex[j]] - tx[truth_apex[i]])
        dh = np.abs(fy[found_apex[j]] - ty[truth_apex[i]])
        row.update(
            apex_x_err_median=float(np.median(dx)),
            apex_x_err_max=float(dx.max()),
            apex_x_err_pct_span_median=100.0 * float(np.median(dx)) / x_span,
            apex_x_err_pct_span_max=100.0 * float(dx.max()) / x_span,
            apex_h_err_median=float(np.median(dh)),
            apex_h_err_max=float(dh.max()),
            apex_h_err_pct_span_median=100.0 * float(np.median(dh)) / y_span,
            apex_h_err_pct_span_max=100.0 * float(dh.max()) / y_span,
        )
    return row


def _match_markers(
    tx: np.ndarray, ty: np.ndarray, fx: np.ndarray, fy: np.ndarray, scales: PanelScales, y_span: float, marker_size_pt: float, cfg: EvalConfig
) -> list[tuple[int, int]]:
    """One-to-one pairs (truth index, found index) of finite markers within the match radius."""
    dx_pt = (fx[None, :] - tx[:, None]) / scales.x.span * scales.width_pt
    dy_pt = (fy[None, :] - ty[:, None]) / y_span * scales.height_pt
    distance = np.hypot(dx_pt, dy_pt)
    radius = cfg.marker_match_diameters * marker_size_pt
    return _assign(np.where(distance <= radius, distance, np.inf))


def _has_extent(values: Optional[np.ndarray], index: int) -> bool:
    return values is not None and math.isfinite(float(values[index]))


def errorbar_errors(truth: Trace, found: Trace, scales: PanelScales, cfg: Optional[EvalConfig] = None) -> Optional[dict[str, float]]:
    """Error-bar ends of a pair of marker series, in percent of the axis span; None if neither side has a bar.

    Matched markers are compared end by end (value minus the lower extent, value plus the
    upper extent) in working units; the larger error of the two ends of a bar is that bar's
    error, and the x and y bars of one marker count as two bars. Which ends are required follows ``truth.errbar_visible``:

    - a truth bar end whose cap shows outside the marker must be reported; one not reported
      counts as an infinite error;
    - a truth bar end wholly under its marker is invisible in the figure: not reporting it
      is not an error (counted in ``errbar_hidden_ends_unreported``), reporting it is scored
      like any other end;
    - a truth bar end that cannot be placed on its axis (non-positive on a log axis) is
      neither required nor scored;
    - a bar end reported where the truth draws none (``errbar_invented_ends``) is a value
      the figure does not contain. This includes bars on found markers that match no truth
      marker of the pair.
    """
    cfg = cfg or EvalConfig()
    frame = _y_frame(truth, found, scales)
    if frame is None:
        return None
    tx_all, fx_all = scales.x.work(truth.x), scales.x.work(found.x)
    keep_t = np.flatnonzero(np.isfinite(tx_all) & np.isfinite(frame.truth))
    keep_f = np.flatnonzero(np.isfinite(fx_all) & np.isfinite(frame.found))
    size = truth.marker_size_pt if truth.marker_size_pt else cfg.default_marker_size_pt
    pairs = _match_markers(tx_all[keep_t], frame.truth[keep_t], fx_all[keep_f], frame.found[keep_f], scales, frame.span, size, cfg)
    visible_of = truth.errbar_visible or {}
    # (axis, truth index) -> errors of the scored ends; x and y bars of a marker count separately
    per_marker: dict[tuple[str, int], list[float]] = {}
    n_true_markers: set[tuple[str, int]] = set()
    invented = hidden_unreported = hidden_reported = 0
    matched_found = {int(keep_f[b]) for _, b in pairs}
    for axis_name in ("y", "x"):
        span = frame.span if axis_name == "y" else scales.x.span
        t_val, f_val = (truth.y, found.y) if axis_name == "y" else (truth.x, found.x)
        for direction, sign in (("low", -1.0), ("high", 1.0)):
            column = f"{axis_name}err_{direction}"
            t_ext, f_ext = getattr(truth, column), getattr(found, column)
            visible = visible_of.get(column)
            # Bars on found markers with no truth partner are invented whatever the truth draws.
            if f_ext is not None:
                invented += sum(1 for j in range(f_ext.size) if j not in matched_found and math.isfinite(float(f_ext[j])))
            t_end = None if t_ext is None else t_val + sign * np.asarray(t_ext, dtype=float)
            f_end = None if f_ext is None else f_val + sign * np.asarray(f_ext, dtype=float)
            if axis_name == "y" and (t_end is not None or f_end is not None):
                end_frame = _y_frame_values(
                    truth, found, scales,
                    t_val if t_end is None else t_end, f_val if f_end is None else f_end,
                )
                t_work, f_work = end_frame.truth, end_frame.found
            else:
                t_work = None if t_end is None else scales.x.work(t_end)
                f_work = None if f_end is None else scales.x.work(f_end)
            for a, b in pairs:
                i, j = int(keep_t[a]), int(keep_f[b])
                t_has, f_has = _has_extent(t_ext, i), _has_extent(f_ext, j)
                if not t_has:
                    invented += int(f_has)
                    continue
                if not math.isfinite(float(t_work[i])):
                    continue  # the truth end cannot be placed (non-positive on a log axis): neither required nor scored
                n_true_markers.add((axis_name, i))
                shows = True if visible is None or i >= len(visible) or visible[i] is None else bool(visible[i])
                if f_has:
                    hidden_reported += int(not shows)
                    error = 100.0 * abs(float(f_work[j]) - float(t_work[i])) / span
                    per_marker.setdefault((axis_name, i), []).append(error if math.isfinite(error) else math.inf)
                elif shows:
                    per_marker.setdefault((axis_name, i), []).append(math.inf)
                else:
                    hidden_unreported += 1
    if not n_true_markers and not invented:
        return None
    row: dict[str, float] = {
        "errbar_n_true": len(n_true_markers),
        "errbar_n_scored": len(per_marker),
        "errbar_n_found": sum(1 for errors in per_marker.values() if all(math.isfinite(e) for e in errors)),
        "errbar_hidden_ends_unreported": hidden_unreported,
        "errbar_hidden_ends_reported": hidden_reported,
        "errbar_invented_ends": invented,
    }
    if per_marker:
        values = np.array([max(errors) for errors in per_marker.values()], dtype=float)
        row["errbar_end_err_pct_span_median"] = float(np.median(values))
        row["errbar_end_err_pct_span_max"] = float(values.max())
    return row


def marker_errors(
    truth_x: np.ndarray,
    truth_y: np.ndarray,
    found_x: np.ndarray,
    found_y: np.ndarray,
    scales: PanelScales,
    y_span: float,
    log_y: bool,
    marker_size_pt: float,
    cfg: Optional[EvalConfig] = None,
) -> dict[str, float]:
    """Recall, precision and position errors of found markers; x and y are in working units."""
    cfg = cfg or EvalConfig()
    keep_t = np.isfinite(truth_x) & np.isfinite(truth_y)
    keep_f = np.isfinite(found_x) & np.isfinite(found_y)
    tx, ty, fx, fy = truth_x[keep_t], truth_y[keep_t], found_x[keep_f], found_y[keep_f]
    x_span = scales.x.span
    pairs = _match_markers(tx, ty, fx, fy, scales, y_span, marker_size_pt, cfg)
    row: dict[str, float] = {
        "marker_true": tx.size,
        "marker_found": fx.size,
        "marker_matched": len(pairs),
        "marker_recall": len(pairs) / tx.size if tx.size else math.nan,
        "marker_precision": len(pairs) / fx.size if fx.size else 0.0,
    }
    if pairs:
        i, j = map(np.array, zip(*pairs))
        ex, ey = np.abs(fx[j] - tx[i]), np.abs(fy[j] - ty[i])
        position_pct = 100.0 * np.hypot(ex / x_span, ey / y_span)
        row.update(
            marker_x_err_median=float(np.median(ex)),
            marker_x_err_max=float(ex.max()),
            marker_y_err_median=float(np.median(ey)),
            marker_y_err_max=float(ey.max()),
            marker_pos_err_pct_span_median=float(np.median(position_pct)),
            marker_pos_err_pct_span_max=float(position_pct.max()),
        )
        if log_y:
            percent = _percent_of_value(fy[j] - ty[i])
            row.update(marker_y_err_pct_value_median=float(np.median(percent)), marker_y_err_pct_value_max=float(percent.max()))
    return row


# ---------------------------------------------------------------------------
# Pairing series
# ---------------------------------------------------------------------------


def _curve_fit(truth: Trace, found: Trace, frame: _YFrame, scales: PanelScales, cfg: EvalConfig) -> Optional[CurveFit]:
    return curve_errors(
        scales.x.work(truth.x), frame.truth, scales.x.work(found.x), frame.found, found.x_px, found.vector, cfg, found.breaks
    )


def _curve_cost(truth: Trace, found: Trace, scales: PanelScales, cfg: EvalConfig, ceiling: bool = True) -> float:
    """Pairing cost of two curves; infinite (not pairable) beyond the ceiling unless ``ceiling`` is False."""
    frame = _y_frame(truth, found, scales)
    if frame is None:
        return math.inf
    fit = _curve_fit(truth, found, frame, scales, cfg)
    if fit is None or fit.n_points < cfg.min_overlap_points:
        return math.inf
    distance = fit.mae / frame.span
    if ceiling and distance > cfg.curve_pair_max_mae_fraction:
        return math.inf
    return distance + cfg.coverage_penalty * (1.0 - fit.coverage)


def _marker_cost(truth: Trace, found: Trace, scales: PanelScales, cfg: EvalConfig, ceiling: bool = True) -> float:
    """Pairing cost of two marker sets; infinite (not pairable) beyond the ceiling unless ``ceiling`` is False."""
    frame = _y_frame(truth, found, scales)
    if frame is None:
        return math.inf
    tx, fx = scales.x.fraction(truth.x), scales.x.fraction(found.x)
    t_ok = np.isfinite(tx) & np.isfinite(frame.truth)
    f_ok = np.isfinite(fx) & np.isfinite(frame.found)
    if not t_ok.any() or not f_ok.any():
        return math.inf
    distance = np.hypot(
        tx[t_ok][:, None] - fx[f_ok][None, :],
        (frame.truth[t_ok][:, None] - frame.found[f_ok][None, :]) / frame.span,
    )
    cost = float(0.5 * (distance.min(axis=1).mean() + distance.min(axis=0).mean()))
    if ceiling and cost > cfg.marker_pair_max_distance_fraction:
        return math.inf
    return cost


def _pair_traces(
    truth: Sequence[Trace], found: Sequence[Trace], scales: PanelScales, cfg: EvalConfig
) -> tuple[list[tuple[Trace, Trace]], list[Trace], list[Trace]]:
    """Pair truth and found traces, curves and markers separately; return pairs, missed and extra."""
    pairs: list[tuple[Trace, Trace]] = []
    used_truth: set[int] = set()
    used_found: set[int] = set()
    for kind, cost_of in (("curve", _curve_cost), ("marker", _marker_cost)):
        truth_ids = [i for i, t in enumerate(truth) if t.kind == kind]
        found_ids = [j for j, f in enumerate(found) if f.kind == kind]
        cost = np.array([[cost_of(truth[i], found[j], scales, cfg) for j in found_ids] for i in truth_ids], dtype=float)
        for a, b in _assign(cost.reshape(len(truth_ids), len(found_ids))):
            pairs.append((truth[truth_ids[a]], found[found_ids[b]]))
            used_truth.add(truth_ids[a])
            used_found.add(found_ids[b])
    missed = [t for i, t in enumerate(truth) if t.kind is not None and i not in used_truth]
    extra = [f for j, f in enumerate(found) if f.kind is not None and j not in used_found]
    return pairs, missed, extra


# Metrics reported by the aggregates: name -> True if larger is better.
# ``case_not_refused`` was called ``case_ok`` before 2026-11-10; the values are the same.
_AGG_METRICS: dict[str, bool] = {
    "case_strict_ok": True,
    "case_not_refused": True,
    "class_correct": True,
    "figure_precision": True,
    "panel_precision": True,
    "panel_class_correct": True,
    "panel_count_correct": True,
    "series_count_correct": True,
    "series_type_correct": True,
    "scale_correct": True,
    "tick_values_correct": True,
    "tick_recall": True,
    "tick_precision": True,
    "curve_hit_fraction": True,
    "curve_precision": True,
    "curve_rmse_pct_span": False,
    "curve_mae_pct_span": False,
    "curve_max_pct_span": False,
    "curve_rmse_pct_value": False,
    "curve_coverage": True,
    "apex_recall": True,
    "apex_x_err_pct_span": False,
    "apex_height_err_pct_span": False,
    "marker_recall": True,
    "marker_precision": True,
    "marker_pos_err_pct_span": False,
    "errorbar_end_err_pct_span": False,
    "errorbar_none_invented": True,
}

# Plain definitions printed in the benchmark report.
_METRIC_DEFINITIONS: dict[str, str] = {
    "case_strict_ok": "1 if the case has no defect at all (see the defect list of the case row); the strict per-case score",
    "case_not_refused": "1 if the pipeline did not report the figure as failed or unsupported (negative control: handled acceptably); says nothing about correctness. Called case_ok before",
    "class_correct": "figure class among the acceptable classes",
    "figure_precision": "1 / number of figures exported for the case's PDF, which holds one target figure; 0 if the target was not found",
    "panel_precision": "found panels paired with a truth panel / found panels",
    "panel_class_correct": "class of each truth panel",
    "panel_count_correct": "number of found panels equals the truth",
    "series_count_correct": "number of found data series equals the truth, per x-y panel",
    "series_type_correct": "series type of each truth series (fitted line, continuous curve, measured marker); a missed series counts 0",
    "scale_correct": "linear or log scale of each numeric axis",
    "tick_values_correct": "every printed tick value read and every value used in the fit correct",
    "tick_recall": "printed tick values read / printed tick values",
    "tick_precision": "values used in the fit that are printed tick values / values used in the fit",
    "curve_hit_fraction": "share of the truth curve within curve_hit_tol_pct_span of the found curve; truth not reached is missed",
    "curve_precision": "share of the found curve within the same tolerance of its truth partner; a found curve with no partner counts 0",
    "curve_rmse_pct_span": "RMSE over the covered part only, % of y span; read it with curve_coverage and curve_hit_fraction",
    "curve_coverage": "share of the truth x grid covered by the found curve",
    "marker_recall": "truth markers found within one marker diameter",
    "marker_precision": "found markers within one marker diameter of a truth marker; an unpaired found series counts 0",
    "errorbar_end_err_pct_span": (
        "per series, median over bars of the larger error of the two bar ends, % of span; a visible bar end not reported is inf; "
        "a bar end wholly under its marker (invisible in the figure) is not required and, if not reported, is counted in "
        "errbar_hidden_ends_unreported of the series row instead; a truth bar end that cannot be placed on its axis "
        "(non-positive on a log axis) is neither required nor scored"
    ),
    "errorbar_none_invented": (
        "per found marker series paired with a truth series, or extra and reporting bars: 1 if it reports no error-bar end "
        "where the truth draws none, else 0"
    ),
}

Sample = tuple[float, str]


def _failure_value(metric: str) -> float:
    return 0.0 if _AGG_METRICS[metric] else math.inf


def _compare_curve_pair(truth: Trace, found: Trace, scales: PanelScales, cfg: EvalConfig) -> dict[str, Any]:
    """Row of metrics for one pair of curves returned by ``_pair_traces``, whose cost was finite."""
    frame = _y_frame(truth, found, scales)
    fit = _curve_fit(truth, found, frame, scales, cfg)
    row: dict[str, Any] = {
        "matched": True,
        "y_space": frame.space,
        "n_grid_points": fit.n_points,
        "coverage": fit.coverage,
        "rmse_y": fit.rmse,
        "mae_y": fit.mae,
        "max_y": fit.max_abs,
        "rmse_pct_span": 100.0 * fit.rmse / frame.span,
        "mae_pct_span": 100.0 * fit.mae / frame.span,
        "max_pct_span": 100.0 * fit.max_abs / frame.span,
        "notes": ";".join(frame.issues),
    }
    row.update(curve_hit_fraction(scales.x.work(truth.x), frame.truth, scales.x.work(found.x), frame.found, scales.x.span, frame.span, found.x_px, found.vector, cfg, found.breaks))
    if frame.space == "log10":
        percent = _percent_of_value(fit.delta)
        row.update(
            rmse_pct_value=float(np.sqrt(np.mean(percent**2))),
            mae_pct_value=float(np.mean(percent)),
            max_pct_value=float(percent.max()),
        )
    if truth.has_peaks:
        apex = apex_errors(scales.x.work(truth.x), frame.truth, scales.x.work(found.x), frame.found, scales.x.span, frame.span, cfg)
        row.update(apex or {})
    return row


def _compare_marker_pair(truth: Trace, found: Trace, scales: PanelScales, cfg: EvalConfig) -> dict[str, Any]:
    """Row of metrics for one pair of marker series returned by ``_pair_traces``."""
    frame = _y_frame(truth, found, scales)
    size = truth.marker_size_pt if truth.marker_size_pt else cfg.default_marker_size_pt
    row: dict[str, Any] = {"matched": True, "y_space": frame.space, "notes": ";".join(frame.issues)}
    row.update(marker_errors(scales.x.work(truth.x), frame.truth, scales.x.work(found.x), frame.found, scales, frame.span, frame.space == "log10", size, cfg))
    row.update(errorbar_errors(truth, found, scales, cfg) or {})
    return row


# ---------------------------------------------------------------------------
# Benchmark: one case
# ---------------------------------------------------------------------------


@dataclass
class CaseOutcome:
    """Everything one benchmark case contributes to the results."""

    case_id: str
    family: str
    delivery: str
    dpi: Optional[int]
    failed: bool
    outcome: str
    reason: str
    context: dict[str, Any]
    rows: list[dict[str, Any]] = field(default_factory=list)
    samples: dict[str, list[Sample]] = field(default_factory=dict)
    defects: list[str] = field(default_factory=list)  # reasons the case is not strictly correct, "what@where"

    def add(self, metric: str, value: float, ref: str) -> None:
        self.samples.setdefault(metric, []).append((float(value), ref))

    def add_failure(self, metric: str, ref: str) -> None:
        self.add(metric, _failure_value(metric), ref)

    def defect(self, what: str, ref: str) -> None:
        where = ref[len(self.case_id) + 1:] if ref.startswith(f"{self.case_id}/") else ""
        self.defects.append(f"{what}@{where}" if where else what)

    @property
    def strict_ok(self) -> bool:
        return not self.failed and not self.defects


def _effectively_numeric(axis: Mapping[str, Any], name: str, panels_by_id: Mapping[str, Mapping[str, Any]]) -> bool:
    """True if an axis prints numbers or shares the printed scale of another panel."""
    seen: set[str] = set()
    current: Optional[Mapping[str, Any]] = axis
    while current is not None:
        if current.get("numeric"):
            return True
        source = current.get("shared_from")
        if not source or source in seen:
            return False
        seen.add(source)
        current = (panels_by_id.get(source) or {}).get(name)
    return False


def _axis_map(axis: Mapping[str, Any], name: str, panels_by_id: Mapping[str, Mapping[str, Any]]) -> AxisMap:
    """Working space of a truth axis: fractions of the span if no printed scale applies to it."""
    lo, hi = axis["limits"]
    if not _effectively_numeric(axis, name, panels_by_id):
        return AxisMap("fraction", float(lo), float(hi))
    return AxisMap("log10" if axis.get("scale") == "log10" else "data", float(lo), float(hi))


def _truth_scales(panel: Mapping[str, Any], panels_by_id: Mapping[str, Mapping[str, Any]]) -> PanelScales:
    x0, y0, x1, y1 = panel["plot_rect_pt"]
    y = {"primary": _axis_map(panel["y"], "y", panels_by_id)}
    if panel.get("y2"):
        y["secondary"] = _axis_map(panel["y2"], "y2", panels_by_id)
    return PanelScales(x=_axis_map(panel["x"], "x", panels_by_id), y=y, width_pt=abs(x1 - x0), height_pt=abs(y1 - y0))


def _truth_traces(panel: Mapping[str, Any]) -> list[Trace]:
    """Data series of a truth panel; connecting lines join markers and are not counted.

    Which error-bar ends are visible comes from the truth's ``errbar_end_visible``; truth
    written before that field existed gets it from the same function of the generator,
    applied to the geometry the record holds.
    """
    traces = []
    for s in panel.get("series") or []:
        if _series_kind(s["type"]) is None:
            continue
        visible = s["errbar_end_visible"] if "errbar_end_visible" in s else errbar_end_visibility(dict(s), dict(panel))
        traces.append(
            Trace(
                key=str(s["series_id"]),
                series_type=str(s["type"]),
                role=str(s.get("y_axis") or "primary"),
                x=np.asarray(s["x"], dtype=float),
                y=np.asarray(s["y"], dtype=float),
                marker_size_pt=s.get("marker_size_pt"),
                has_peaks=bool(s.get("peaks")),
                label=str(s.get("label") or ""),
                yerr_low=_optional_array(s.get("yerr_low")),
                yerr_high=_optional_array(s.get("yerr_high")),
                xerr_low=_optional_array(s.get("xerr_low")),
                xerr_high=_optional_array(s.get("xerr_high")),
                errbar_visible=visible,
            )
        )
    return traces


def _panel_centre_pt(panel: Mapping[str, Any], figure: ExportedFigure) -> Optional[np.ndarray]:
    """Centre of a found plot rectangle in page points, undoing the figure's page position."""
    rect = panel.get("plot_rect_px")
    render = figure.meta.get("render") or {}
    origin, dpi = render.get("origin_pt"), render.get("dpi")
    if rect is None or origin is None or not dpi:
        return None
    rotation = int((figure.meta.get("figure") or {}).get("rotation_deg") or 0)
    raster = FigureRaster(rgb=np.zeros((1, 1, 3), dtype=np.uint8), dpi=float(dpi), origin_pt=tuple(origin), rotation=rotation)
    return np.array(raster.px_to_pt((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0))


def _pair_panels(truth: Mapping[str, Any], figure: ExportedFigure) -> list[tuple[int, int]]:
    """Pair truth and found panels by distance between plot centres; reading order without geometry."""
    truth_panels, found_panels = list(truth["panels"]), figure.panels
    if not truth_panels or not found_panels:
        return []
    centres = [_panel_centre_pt(p, figure) for p in found_panels]
    if any(c is None for c in centres):
        return [(i, i) for i in range(min(len(truth_panels), len(found_panels)))]
    truth_centres = []
    for panel in truth_panels:
        x0, y0, x1, y1 = panel["plot_rect_pt"]
        tx, ty = apply_page_transform(truth, np.array([(x0 + x1) / 2.0]), np.array([(y0 + y1) / 2.0]))
        truth_centres.append(np.array([float(tx[0]), float(ty[0])]))
    cost = np.array([[float(np.hypot(*(c - t))) for c in centres] for t in truth_centres], dtype=float)
    return _assign(cost)


def _count_matched(wanted: Sequence[Sequence[float]], found: Sequence[float], tol: float) -> int:
    """Number of wanted values (each with its alternatives) present among found values, one to one."""
    remaining = list(found)
    matched = 0
    for candidates in wanted:
        for index, value in enumerate(remaining):
            if any(abs(value - c) <= tol * max(abs(value), abs(c), 1e-12) for c in candidates):
                remaining.pop(index)
                matched += 1
                break
    return matched


def _found_tick_values(axis: Optional[Mapping[str, Any]], used_only: bool = False) -> list[float]:
    """Values read at the ticks of an exported axis; ``used_only`` keeps those the fit relied on."""
    if axis is None:
        return []
    ticks = [t for t in axis.get("ticks") or [] if t.get("value") is not None]
    if used_only:
        ticks = [t for t in ticks if t.get("used_in_fit", True)]
    return [float(t["value"]) for t in ticks]


def _score_axis(
    case: CaseOutcome,
    row_base: dict[str, Any],
    name: str,
    truth_axis: Optional[Mapping[str, Any]],
    found_axis: Optional[Mapping[str, Any]],
    panels_by_id: Mapping[str, Mapping[str, Any]],
    cfg: EvalConfig,
    ref: str,
) -> None:
    """Score the scale and printed tick values of one axis."""
    if truth_axis is None:
        if found_axis is not None:
            case.rows.append({**row_base, "level": "axis", "axis": name, "numeric": False, "scale_found": found_axis.get("scale"), "reason": "axis not in the truth"})
            case.defect("extra_axis", ref)
        return
    numeric = _effectively_numeric(truth_axis, name, panels_by_id)
    expected = [float(v) for v, label in zip(truth_axis.get("ticks") or [], truth_axis.get("tick_labels") or []) if label]
    found_scale = found_axis.get("scale") if found_axis is not None else None
    read_values = _found_tick_values(found_axis)
    used_values = _found_tick_values(found_axis, used_only=True)
    row: dict[str, Any] = {
        **row_base,
        "level": "axis",
        "axis": name,
        "numeric": numeric,
        "scale_true": truth_axis.get("scale") if numeric else None,
        "scale_found": found_scale,
    }
    if numeric:
        correct = found_scale == truth_axis.get("scale")
        row["scale_correct"] = correct
        case.add("scale_correct", float(correct), ref)
        if not correct:
            case.defect("scale", ref)
    elif found_scale is not None:
        row["invented_calibration"] = True
        case.defect("invented_calibration", ref)
    if truth_axis.get("numeric") and expected:
        n_correct = _count_matched([[v] for v in expected], read_values, cfg.tick_value_rel_tol)
        n_used_correct = _count_matched([[v] for v in expected], used_values, cfg.tick_value_rel_tol)
        recall = n_correct / len(expected)
        precision = n_used_correct / len(used_values) if used_values else 0.0
        all_correct = n_correct == len(expected) and n_used_correct == len(used_values)
        row.update(ticks_true=len(expected), ticks_read=len(read_values), ticks_used=len(used_values), ticks_correct=n_correct, tick_recall=recall, tick_precision=precision, tick_values_correct=all_correct)
        case.add("tick_recall", recall, ref)
        case.add("tick_precision", precision, ref)
        case.add("tick_values_correct", float(all_correct), ref)
        if not all_correct:
            case.defect("ticks", ref)
    case.rows.append(row)


def _axis_truths(panel: Mapping[str, Any]) -> list[tuple[str, tuple[str, str], Optional[Mapping[str, Any]]]]:
    return [
        ("x", ("x", "primary"), panel.get("x")),
        ("y", ("y", "primary"), panel.get("y")),
        ("y2", ("y", "secondary"), panel.get("y2")),
    ]


def _score_missing_panel(case: CaseOutcome, truth_panel: Mapping[str, Any], panels_by_id: Mapping[str, Mapping[str, Any]], reason: str) -> None:
    """Count everything a truth panel should have yielded as failed."""
    panel_id = str(truth_panel["panel_id"])
    ref_panel = f"{case.case_id}/{panel_id}"
    case.rows.append({**case.context, "level": "panel", "truth_panel": panel_id, "matched": False, "reason": reason, "expected_class": truth_panel.get("expected_class")})
    case.defect("panel_missing", ref_panel)
    case.add_failure("panel_class_correct", ref_panel)
    if truth_panel.get("kind") == "xy":  # a found panel adds this sample only for x-y panels, so a missed one must too
        case.add_failure("series_count_correct", ref_panel)
    for name, _, axis in _axis_truths(truth_panel):
        if axis is None:
            continue
        ref = f"{ref_panel}/{name}"
        if _effectively_numeric(axis, name, panels_by_id):
            case.add_failure("scale_correct", ref)
        if axis.get("numeric") and any(axis.get("tick_labels") or []):
            for metric in ("tick_recall", "tick_precision", "tick_values_correct"):
                case.add_failure(metric, ref)
    scales = _truth_scales(truth_panel, panels_by_id)
    for trace in _truth_traces(truth_panel):
        _score_missing_trace(case, panel_id, trace, reason, scales)


def _missed_reason(truth: Trace, found: Sequence[Trace], scales: PanelScales, cfg: Optional[EvalConfig] = None) -> str:
    """Why a truth series has no partner."""
    cfg = cfg or EvalConfig()
    same_kind = [f for f in found if f.kind == truth.kind]
    if not same_kind:
        return "no found series of this kind"
    if all(_y_frame(truth, f, scales) is None for f in same_kind):
        return "found y values cannot be compared: numeric y on an axis with no printed scale, or the wrong y axis"
    cost_of = _curve_cost if truth.kind == "curve" else _marker_cost
    if any(math.isfinite(cost_of(truth, f, scales, cfg)) for f in same_kind):
        return "every found series close enough was paired with another truth series"
    if any(math.isfinite(cost_of(truth, f, scales, cfg, ceiling=False)) for f in same_kind):
        limit = cfg.curve_pair_max_mae_fraction if truth.kind == "curve" else cfg.marker_pair_max_distance_fraction
        return f"no found series within the pairing ceiling ({100.0 * limit:g} % of the plot)"
    return "no found series in the same x range"


def _score_missing_trace(case: CaseOutcome, panel_id: str, trace: Trace, reason: str, scales: PanelScales) -> None:
    """Count one truth series that has no usable counterpart as failed."""
    ref = f"{case.case_id}/{panel_id}/{trace.key}"
    case.rows.append({**case.context, "level": "series", "group": trace.kind, "truth_panel": panel_id, "truth_series": trace.key, "truth_type": trace.series_type, "matched": False, "reason": reason})
    case.defect("series_missed", ref)
    case.add_failure("series_type_correct", ref)
    if trace.kind == "curve":
        # curve_precision gets a 0 here, as marker_precision does for a missed marker series.
        metrics = ["curve_rmse_pct_span", "curve_mae_pct_span", "curve_max_pct_span", "curve_coverage", "curve_hit_fraction", "curve_precision"]
        if scales.y.get(trace.role, scales.y["primary"]).space == "log10":
            metrics.append("curve_rmse_pct_value")
        for metric in metrics:
            case.add_failure(metric, ref)
        if trace.has_peaks:
            for metric in ("apex_recall", "apex_x_err_pct_span", "apex_height_err_pct_span"):
                case.add_failure(metric, ref)
    else:
        for metric in ("marker_recall", "marker_precision", "marker_pos_err_pct_span"):
            case.add_failure(metric, ref)
        if _has_visible_bar_end(trace):
            case.add_failure("errorbar_end_err_pct_span", ref)


def _has_visible_bar_end(trace: Trace) -> bool:
    """True if a truth series draws at least one error-bar end that shows outside its marker."""
    visible_of = trace.errbar_visible or {}
    for column in ("yerr_low", "yerr_high", "xerr_low", "xerr_high"):
        extents = getattr(trace, column)
        if extents is None:
            continue
        visible = visible_of.get(column)
        for i, extent in enumerate(extents):
            if math.isfinite(float(extent)) and (visible is None or i >= len(visible) or visible[i] is not False):
                return True
    return False


def _score_series_pair(case: CaseOutcome, panel_ids: tuple[str, str], truth: Trace, found: Trace, row: dict[str, Any], cfg: Optional[EvalConfig] = None) -> None:
    """Add the samples of one matched pair of series, and its defects against the strict thresholds."""
    cfg = cfg or EvalConfig()
    truth_panel, found_panel = panel_ids
    ref = f"{case.case_id}/{truth_panel}/{truth.key}"
    base = {
        **case.context,
        "level": "series",
        "group": truth.kind,
        "truth_panel": truth_panel,
        "found_panel": found_panel,
        "truth_series": truth.key,
        "found_series": found.key,
        "truth_type": truth.series_type,
        "found_type": found.series_type,
        "type_correct": truth.series_type == found.series_type,
        "role_match": truth.role == found.role,
    }
    case.rows.append({**base, **row})
    case.add("series_type_correct", float(base["type_correct"]), ref)
    if not base["type_correct"]:
        case.defect("series_type", ref)
    if truth.kind == "curve":
        for metric, key in (
            ("curve_rmse_pct_span", "rmse_pct_span"), ("curve_mae_pct_span", "mae_pct_span"), ("curve_max_pct_span", "max_pct_span"),
            ("curve_coverage", "coverage"), ("curve_hit_fraction", "curve_hit_fraction"), ("curve_precision", "curve_precision"),
        ):
            case.add(metric, row[key], ref)
        if "rmse_pct_value" in row:
            case.add("curve_rmse_pct_value", row["rmse_pct_value"], ref)
        if truth.has_peaks and "apex_true" in row:
            case.add("apex_recall", row["apex_recall"], ref)
            case.add("apex_x_err_pct_span", row.get("apex_x_err_pct_span_median", math.inf), ref)
            case.add("apex_height_err_pct_span", row.get("apex_h_err_pct_span_median", math.inf), ref)
        if not row["rmse_pct_span"] <= cfg.strict_curve_rmse_pct_span:
            case.defect("curve_rmse", ref)
        if not row["curve_hit_fraction"] >= cfg.strict_curve_hit_fraction:
            case.defect("curve_hit_fraction", ref)
    else:
        case.add("marker_recall", row["marker_recall"], ref)
        case.add("marker_precision", row["marker_precision"], ref)
        position = row.get("marker_pos_err_pct_span_median", math.inf)
        case.add("marker_pos_err_pct_span", position, ref)
        if row["marker_recall"] < 1.0:
            case.defect("marker_recall", ref)
        if row["marker_precision"] < 1.0:
            case.defect("marker_precision", ref)
        if not row.get("marker_pos_err_pct_span_max", math.inf) <= cfg.strict_marker_pos_err_pct_span:
            case.defect("marker_position", ref)  # every matched marker must be within the threshold
        if "errbar_end_err_pct_span_median" in row:
            case.add("errorbar_end_err_pct_span", row["errbar_end_err_pct_span_median"], ref)
            if not row["errbar_end_err_pct_span_max"] <= cfg.strict_errorbar_err_pct_span:
                case.defect("error_bars", ref)
        invented = int(row.get("errbar_invented_ends") or 0)
        case.add("errorbar_none_invented", float(invented == 0), ref)
        if invented:
            case.defect("error_bars_invented", ref)


def _evaluate_panel(
    case: CaseOutcome,
    truth_panel: Mapping[str, Any],
    found_panel: Mapping[str, Any],
    figure: ExportedFigure,
    panels_by_id: Mapping[str, Mapping[str, Any]],
    cfg: EvalConfig,
) -> None:
    """Score one matched panel: classification, series count, axes, ticks and series."""
    panel_id, found_id = str(truth_panel["panel_id"]), str(found_panel.get("panel_id"))
    ref = f"{case.case_id}/{panel_id}"
    predicted = _panel_class(found_panel)
    class_correct = predicted == truth_panel.get("expected_class")
    found_traces = [t for t in figure.panel_traces(found_id) if t.kind is not None]
    truth_traces = _truth_traces(truth_panel)
    xy = truth_panel.get("kind") == "xy"
    row_base = {**case.context, "truth_panel": panel_id, "found_panel": found_id}
    case.add("panel_class_correct", float(class_correct), ref)
    if not class_correct:
        case.defect("panel_class", ref)
    case.rows.append({
        **row_base,
        "level": "panel",
        "matched": True,
        "expected_class": truth_panel.get("expected_class"),
        "predicted_class": predicted,
        "class_correct": class_correct,
        "n_series_true": len(truth_traces),
        "n_series_found": len(found_traces),
        "series_count_correct": len(truth_traces) == len(found_traces) if xy else None,
    })
    found_axes = _panel_axes(found_panel)
    for name, key, truth_axis in _axis_truths(truth_panel):
        _score_axis(case, row_base, name, truth_axis, found_axes.get(key), panels_by_id, cfg, f"{ref}/{name}")
    if not xy:
        return
    case.add("series_count_correct", float(len(truth_traces) == len(found_traces)), ref)
    if len(truth_traces) != len(found_traces):
        case.defect("series_count", ref)
    scales = _truth_scales(truth_panel, panels_by_id)
    pairs, missed, extra = _pair_traces(truth_traces, found_traces, scales, cfg)
    for truth, found in pairs:
        compare = _compare_curve_pair if truth.kind == "curve" else _compare_marker_pair
        _score_series_pair(case, (panel_id, found_id), truth, found, compare(truth, found, scales, cfg), cfg)
    for trace in missed:
        _score_missing_trace(case, panel_id, trace, _missed_reason(trace, found_traces, scales, cfg), scales)
    for trace in extra:
        ref_extra = f"{case.case_id}/{panel_id}/extra:{trace.key}"
        case.rows.append({**row_base, "level": "series", "group": trace.kind, "found_series": trace.key, "found_type": trace.series_type, "matched": False, "reason": "no truth counterpart"})
        case.defect("series_extra", ref_extra)
        # A series with no truth partner is wholly imprecise, curve or marker.
        case.add("curve_precision" if trace.kind == "curve" else "marker_precision", 0.0, ref_extra)
        if trace.kind == "marker" and any(
            e is not None and np.isfinite(e).any() for e in (trace.yerr_low, trace.yerr_high, trace.xerr_low, trace.xerr_high)
        ):
            case.add("errorbar_none_invented", 0.0, ref_extra)  # its bars belong to no drawn marker
            case.defect("error_bars_invented", ref_extra)


def _case_context(truth: Mapping[str, Any]) -> dict[str, Any]:
    attrs = truth.get("attributes") or {}
    return {
        "case_id": truth["case_id"],
        "family": attrs.get("family"),
        "recipe": attrs.get("recipe"),
        "delivery": attrs.get("delivery"),
        "delivery_key": attrs.get("delivery_key"),
        "dpi": attrs.get("dpi"),
        "image_format": attrs.get("image_format"),
        "jpeg_quality": attrs.get("jpeg_quality"),
        "skew_deg": attrs.get("skew_deg"),
    }


def _is_negative_control(truth: Mapping[str, Any]) -> bool:
    """True if no panel of the case can be digitized as x-y data."""
    panels = truth.get("panels") or []
    return not panels or all(p.get("kind") != "xy" for p in panels)


def _evaluate_case(truth: Mapping[str, Any], pipeline_out: Path, run_error: Optional[str], cfg: EvalConfig) -> CaseOutcome:
    """Compare one truth record with what the pipeline exported for it."""
    context = _case_context(truth)
    case_id = str(truth["case_id"])
    attrs = truth.get("attributes") or {}
    case = CaseOutcome(case_id=case_id, family=str(attrs.get("family")), delivery=str(attrs.get("delivery")), dpi=attrs.get("dpi"), failed=False, outcome="evaluated", reason="", context=context)
    truth_panels = list(truth.get("panels") or [])
    panels_by_id = {str(p["panel_id"]): p for p in truth_panels}
    negative = _is_negative_control(truth)
    output_dir = _find_output_dir(pipeline_out, case_id)
    figures = read_exported_figures(output_dir) if output_dir is not None else []
    figure = _select_figure(figures, truth.get("figure_label"), truth.get("page_number"))
    if figure is None:
        case.failed, case.outcome = True, "missing"
        if run_error:
            case.reason = run_error
        elif output_dir is None:
            case.reason = "no pipeline output for this PDF"
        else:
            case.reason = "no exported figure on the expected page with the expected label"
        _finish_case_failed(case, truth, panels_by_id)
        return case

    extra_figures = len(figures) - 1
    predicted = figure.figure_class
    acceptable = list(truth.get("acceptable_classes") or [truth.get("expected_class")])
    class_correct = predicted in acceptable
    n_true, n_found = len(truth_panels), len(figure.panels)
    negative_ok = not negative or (figure.status != "failed" and (class_correct or figure.status == "unsupported"))
    if negative and not truth_panels:
        negative_ok = negative_ok and not any(figure.traces.values())
    status = figure.status
    if status == "failed" and not negative:
        case.failed, case.outcome, case.reason = True, "failed", figure.reason or "pipeline reported failure"
    elif status == "unsupported" and not negative:
        case.failed, case.outcome, case.reason = True, "rejected", figure.reason or "pipeline reported an unsupported figure"
    elif not negative_ok:
        case.failed, case.outcome = True, "negative_control_failed"
        case.reason = f"status {status}, class {predicted}, not acceptable for a negative control"

    if case.failed:
        case.defect(case.outcome, case_id)
    case.add("case_not_refused", float(not case.failed), case_id)
    case.add("class_correct", float(class_correct), case_id)
    case.add("figure_precision", 1.0 / len(figures), case_id)
    if not class_correct:
        case.defect("class", case_id)
    if extra_figures:
        case.defect("extra_figures", case_id)
    wanted = _figure_key(truth.get("figure_label"))
    figure_match = "number" if wanted is not None and figure.number_key == wanted else "page"
    if figure_match == "page" and figure.number_key is not None and wanted is not None:
        case.defect("figure_number", case_id)  # the figure on the page carries another printed number
    if not negative:
        case.add("panel_count_correct", float(n_true == n_found), case_id)
        if n_true != n_found:
            case.defect("panel_count", case_id)

    pairs = _pair_panels(truth, figure)
    paired_truth = {i for i, _ in pairs}
    for i, j in pairs:
        _evaluate_panel(case, truth_panels[i], figure.panels[j], figure, panels_by_id, cfg)
    if not negative:
        for index, panel in enumerate(truth_panels):
            if index not in paired_truth:
                _score_missing_panel(case, panel, panels_by_id, "no found panel paired with this panel")
        # Extra found panels: 0 found means nothing to be precise about, which counts as 0 as in marker_precision.
        case.add("panel_precision", len(pairs) / n_found if n_found else 0.0, case_id)
        if n_found > len(pairs):
            case.defect("extra_panels", case_id)

    n_series_true = sum(len(_truth_traces(p)) for p in truth_panels if p.get("kind") == "xy")
    n_series_found = sum(1 for traces in figure.traces.values() for t in traces if t.kind is not None)
    case.add("case_strict_ok", float(case.strict_ok), case_id)
    case.rows.insert(0, {
        **context,
        "level": "case",
        "outcome": case.outcome,
        "failed": case.failed,
        "case_not_refused": not case.failed,
        "strict_ok": case.strict_ok,
        "defects": ";".join(case.defects),
        "reason": case.reason,
        "status": status,
        "found_figure_key": figure.key,
        "figure_match": figure_match,
        "n_extra_figures": extra_figures,
        "expected_class": truth.get("expected_class"),
        "predicted_class": predicted,
        "class_correct": class_correct,
        "n_panels_true": n_true,
        "n_panels_found": n_found,
        "panel_count_correct": n_true == n_found if not negative else None,
        "n_series_true": n_series_true,
        "n_series_found": n_series_found,
        "series_count_correct": n_series_true == n_series_found if not negative else None,
    })
    return case


def _finish_case_failed(case: CaseOutcome, truth: Mapping[str, Any], panels_by_id: Mapping[str, Mapping[str, Any]]) -> None:
    """Record a case with no usable output: every expected quantity counts as failed."""
    truth_panels = list(truth.get("panels") or [])
    negative = _is_negative_control(truth)
    case.defect(case.outcome, case.case_id)
    case.add_failure("case_strict_ok", case.case_id)
    case.add_failure("case_not_refused", case.case_id)
    case.add_failure("class_correct", case.case_id)
    case.add_failure("figure_precision", case.case_id)
    if not negative:
        case.add_failure("panel_count_correct", case.case_id)
        case.add_failure("panel_precision", case.case_id)
        for panel in truth_panels:
            _score_missing_panel(case, panel, panels_by_id, case.reason)
    case.rows.insert(0, {
        **case.context,
        "level": "case",
        "outcome": case.outcome,
        "failed": True,
        "case_not_refused": False,
        "strict_ok": False,
        "defects": ";".join(case.defects),
        "reason": case.reason,
        "expected_class": truth.get("expected_class"),
        "class_correct": False,
        "n_panels_true": len(truth_panels),
        "n_panels_found": 0,
        "panel_count_correct": False if not negative else None,
        "n_series_true": sum(len(_truth_traces(p)) for p in truth_panels if p.get("kind") == "xy"),
        "n_series_found": 0,
        "series_count_correct": False if not negative else None,
    })


# ---------------------------------------------------------------------------
# Aggregation and report helpers
# ---------------------------------------------------------------------------


def _metric_summary(metric: str, samples: Sequence[Sample]) -> dict[str, Any]:
    """Count, failures, median and worst case of one metric."""
    values = np.array([v for v, _ in samples], dtype=float)
    refs = [r for _, r in samples]
    larger_is_better = _AGG_METRICS[metric]
    failed = values <= 0.0 if larger_is_better else np.isinf(values)
    worst_index = int(np.argmin(values)) if larger_is_better else int(np.argmax(values))
    summary: dict[str, Any] = {
        "n": int(values.size),
        "n_failed": int(failed.sum()),
        "median": float(np.median(values)),
        "worst": float(values[worst_index]),
        "worst_ref": refs[worst_index],
    }
    if larger_is_better:
        summary["mean"] = float(np.mean(values))
    else:
        finite = np.isfinite(values)
        if finite.any():
            index = int(np.flatnonzero(finite)[np.argmax(values[finite])])
            summary["worst_finite"] = float(values[index])
            summary["worst_finite_ref"] = refs[index]
    return summary


def _summarize_cases(cases: Sequence[CaseOutcome]) -> dict[str, Any]:
    """Aggregate metrics over a set of cases; failures are included in every metric."""
    pooled: dict[str, list[Sample]] = {}
    for case in cases:
        for metric, samples in case.samples.items():
            pooled.setdefault(metric, []).extend(samples)
    metrics = {metric: _metric_summary(metric, pooled[metric]) for metric in _AGG_METRICS if metric in pooled}
    defect_counts = Counter(d.split("@", 1)[0] for c in cases for d in dict.fromkeys(x.split("@", 1)[0] for x in c.defects))
    return {
        "n_cases": len(cases),
        "n_failed_cases": sum(1 for c in cases if c.failed),
        "n_not_refused": sum(1 for c in cases if not c.failed),
        "n_strict_ok": sum(1 for c in cases if c.strict_ok),
        "cases_with_defect": dict(sorted(defect_counts.items())),
        "failed_cases": sorted(c.case_id for c in cases if c.failed),
        "metrics": metrics,
    }


def _aggregate(cases: Sequence[CaseOutcome], key: Callable[[CaseOutcome], str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[CaseOutcome]] = {}
    for case in cases:
        groups.setdefault(key(case), []).append(case)
    return {name: _summarize_cases(members) for name, members in sorted(groups.items())}


def _cell(value: Any) -> str:
    """Text of a CSV field: 1/0 for booleans, six significant digits for numbers."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return ""
        if math.isinf(number):
            return "inf" if number > 0 else "-inf"
        return format(number, ".6g")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _write_rows(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            unknown = set(row) - set(columns)
            if unknown:
                raise ValueError(f"result row has columns not in the schema: {sorted(unknown)}")
            writer.writerow([_cell(row.get(c)) for c in columns])


def _fmt(value: Any, digits: int = 3) -> str:
    """Compact number for a Markdown table."""
    if value is None:
        return "-"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return "-"
        if math.isinf(number):
            return "inf"
        return format(number, f".{digits}g")
    return str(value)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(cell) for cell in row) + " |")
    return lines


def _config_lines(cfg: EvalConfig) -> list[str]:
    return [f"- `{key}` = {value}" for key, value in sorted(asdict(cfg).items())]


# ---------------------------------------------------------------------------
# Benchmark: reports and entry point
# ---------------------------------------------------------------------------

_BENCHMARK_COLUMNS = (
    "level", "case_id", "family", "recipe", "delivery", "delivery_key", "dpi", "image_format", "jpeg_quality", "skew_deg",
    "outcome", "failed", "case_not_refused", "strict_ok", "defects", "reason", "status", "found_figure_key", "figure_match", "n_extra_figures",
    "truth_panel", "found_panel", "matched", "expected_class", "predicted_class", "class_correct",
    "n_panels_true", "n_panels_found", "panel_count_correct",
    "n_series_true", "n_series_found", "series_count_correct",
    "axis", "numeric", "scale_true", "scale_found", "scale_correct",
    "ticks_true", "ticks_read", "ticks_used", "ticks_correct", "tick_recall", "tick_precision", "tick_values_correct", "invented_calibration",
    "group", "truth_series", "found_series", "truth_type", "found_type", "type_correct", "role_match", "notes",
    "y_space", "n_grid_points", "coverage", "curve_hit_fraction", "curve_precision",
    "rmse_y", "mae_y", "max_y", "rmse_pct_span", "mae_pct_span", "max_pct_span",
    "rmse_pct_value", "mae_pct_value", "max_pct_value",
    "apex_true", "apex_found", "apex_matched", "apex_recall", "apex_precision",
    "apex_x_err_median", "apex_x_err_max", "apex_x_err_pct_span_median", "apex_x_err_pct_span_max",
    "apex_h_err_median", "apex_h_err_max", "apex_h_err_pct_span_median", "apex_h_err_pct_span_max",
    "marker_true", "marker_found", "marker_matched", "marker_recall", "marker_precision",
    "marker_x_err_median", "marker_x_err_max", "marker_y_err_median", "marker_y_err_max",
    "marker_pos_err_pct_span_median", "marker_pos_err_pct_span_max", "marker_y_err_pct_value_median", "marker_y_err_pct_value_max",
    "errbar_n_true", "errbar_n_found", "errbar_end_err_pct_span_median", "errbar_end_err_pct_span_max",
    "errbar_n_scored", "errbar_hidden_ends_unreported", "errbar_hidden_ends_reported", "errbar_invented_ends",
)

_GROUP_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("case_strict_ok", "mean", "strict ok"),
    ("case_not_refused", "mean", "not refused"),
    ("class_correct", "mean", "class ok"),
    ("panel_count_correct", "mean", "panel count ok"),
    ("series_count_correct", "mean", "series count ok"),
    ("series_type_correct", "mean", "series type ok"),
    ("scale_correct", "mean", "scale ok"),
    ("tick_values_correct", "mean", "ticks all correct"),
    ("tick_recall", "mean", "tick recall"),
    ("curve_rmse_pct_span", "n", "curves n"),
    ("curve_hit_fraction", "mean", "curve hit fraction"),
    ("curve_precision", "mean", "curve precision"),
    ("curve_rmse_pct_span", "median", "curve RMSE %span median (covered part)"),
    ("curve_rmse_pct_span", "worst", "curve RMSE %span worst"),
    ("curve_coverage", "median", "curve coverage median"),
    ("apex_x_err_pct_span", "median", "apex x %span median"),
    ("apex_height_err_pct_span", "median", "apex height %span median"),
    ("marker_recall", "mean", "marker recall"),
    ("marker_precision", "mean", "marker precision"),
    ("marker_pos_err_pct_span", "median", "marker pos %span median"),
    ("errorbar_end_err_pct_span", "median", "error-bar end %span median"),
    ("errorbar_none_invented", "mean", "no error bars invented"),
)


def _group_table(groups: Mapping[str, Mapping[str, Any]], title: str) -> list[str]:
    headers = [title, "cases", "failed"] + [label for _, _, label in _GROUP_COLUMNS]
    rows = []
    for name, group in groups.items():
        cells: list[Any] = [name, group["n_cases"], group["n_failed_cases"]]
        for metric, stat, _ in _GROUP_COLUMNS:
            cells.append(group["metrics"].get(metric, {}).get(stat))
        rows.append(cells)
    return _md_table(headers, rows)


def _write_benchmark_report(path: Path, results: Mapping[str, Any], cases: Sequence[CaseOutcome], cfg: EvalConfig) -> None:
    """Write the Markdown report of a benchmark evaluation."""
    overall = results["aggregates"]["overall"]
    provenance = results.get("provenance") or {}
    seeds = provenance.get("seeds") or []
    seed_text = ", ".join(str(s) for s in seeds) if seeds else "not recorded in the truth files"
    lines = [
        "# Benchmark evaluation",
        "",
        f"Software: chromfig {__version__}. Truth: `{results['truth_dir']}`. Pipeline output: `{results['pipeline_out']}`.",
        "",
        "**What these numbers are.** The cases are synthetic figures drawn with matplotlib by "
        f"`{provenance.get('generator') or 'chromfig.benchmark.generate'}` (matplotlib {provenance.get('matplotlib') or 'version not recorded'}) "
        f"from a fixed seed ({seed_text}). {_seed_sample_text(seeds)} "
        "The scores are specific to this generator. They are not an estimate of accuracy on figures "
        "from papers: read that from the census evaluation of the same software.",
        "",
        f"Cases: {overall['n_cases']}. Not refused by the pipeline: {overall['n_not_refused']}. "
        f"Strictly correct (no defect at all): {overall['n_strict_ok']}. Failed or missing: {overall['n_failed_cases']}. "
        "A failed or missing case or series counts as an error of `inf` and a score of 0; it is never dropped. "
        "Errors of curves are measured on the truth grid in log10 for log axes, and in fractions of the plot height "
        "for axes with no printed scale; `%span` is percent of the axis span. See the module docstring for the method.",
        "",
        "## Definitions",
        "",
        f"- `case_strict_ok`: {_METRIC_DEFINITIONS['case_strict_ok']}. Thresholds: curve RMSE <= {cfg.strict_curve_rmse_pct_span:g} % of span "
        f"and curve hit fraction >= {cfg.strict_curve_hit_fraction:g} (tolerance {cfg.curve_hit_tol_pct_span:g} % of span); "
        f"marker recall and precision 1 and every marker within {cfg.strict_marker_pos_err_pct_span:g} % of span; "
        f"every visible error-bar end reported and every reported end within {cfg.strict_errorbar_err_pct_span:g} % of span "
        "(an end wholly under its marker, or one that cannot be placed on a log axis, is not required), and no error bar reported where the truth draws none; "
        "class, panels, series count and types, scales and ticks exact; "
        "no extra figure, panel, axis or series.",
    ]
    lines += [f"- `{name}`: {text}." for name, text in _METRIC_DEFINITIONS.items() if name != "case_strict_ok"]
    lines += ["", "Cases with each defect (a case can have several):", ""]
    defects = overall.get("cases_with_defect") or {}
    lines += _md_table(["defect", "cases"], [[name, count] for name, count in defects.items()]) if defects else ["None."]
    lines += ["", "## Overall", ""]
    rows = []
    for metric, stats in overall["metrics"].items():
        rows.append([metric, stats["n"], stats["n_failed"], stats.get("mean"), stats["median"], stats["worst"], stats.get("worst_finite"), stats["worst_ref"]])
    lines += _md_table(["metric", "n", "failed", "mean", "median", "worst", "worst finite", "worst case"], rows)
    for key, title in (("by_delivery", "delivery"), ("by_dpi", "dpi"), ("by_family", "family")):
        lines += ["", f"## By {title}", ""]
        lines += _group_table(results["aggregates"][key], title)
    lines += ["", "## Failed cases", ""]
    failed = [c for c in cases if c.failed]
    if failed:
        lines += _md_table(["case", "outcome", "reason"], [[c.case_id, c.outcome, c.reason] for c in failed])
    else:
        lines.append("None.")
    series_rows = [r for c in cases for r in c.rows if r.get("level") == "series" and r.get("group") == "curve" and r.get("truth_series")]
    ranked = sorted(series_rows, key=lambda r: (-(r.get("rmse_pct_span") if r.get("matched") else math.inf), r["case_id"], str(r.get("truth_panel")), str(r.get("truth_series"))))
    lines += ["", f"## Worst curves ({min(cfg.worst_series_listed, len(ranked))} of {len(ranked)})", ""]
    lines += _md_table(
        ["case", "panel", "series", "matched", "RMSE %span", "max %span", "coverage", "hit fraction", "y space", "note"],
        [
            [r["case_id"], r.get("truth_panel"), r.get("truth_series") or r.get("found_series"), bool(r.get("matched")), r.get("rmse_pct_span"), r.get("max_pct_span"), r.get("coverage"), r.get("curve_hit_fraction"), r.get("y_space"), r.get("reason") or r.get("notes")]
            for r in ranked[: cfg.worst_series_listed]
        ],
    )
    lines += ["", "## Evaluation settings", ""] + _config_lines(cfg) + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _read_truth_files(truth_dir: Path) -> list[dict[str, Any]]:
    truths: list[dict[str, Any]] = []
    for path in sorted((p for p in truth_dir.iterdir() if p.suffix == ".json"), key=lambda p: p.name):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "case_id" in record:
            truths.append(record)
        else:
            logger.warning("ignoring %s: it is not a truth record", path.name)
    return truths


def _seed_sample_text(seeds: Sequence[Any]) -> str:
    """Whether the drawn cases are the ones the pipeline was tuned on, said from the seed alone."""
    if not seeds:
        return ("The seed is not recorded, so it cannot be said whether these are the cases the pipeline was tuned on; "
                "treat the scores as in-sample.")
    if any(str(s) == str(DEFAULT_SEED) for s in seeds):
        return (f"Seed {DEFAULT_SEED} is the development seed: the pipeline's rules and thresholds were developed and repaired "
                "while looking at these same cases, so the scores are in-sample.")
    return (f"The seed differs from the development seed {DEFAULT_SEED}, so the drawn data, noise and page layouts are new; "
            "the recipes (kinds of figure, styles and deliveries) are the ones seen during tuning, so the scores are "
            "out-of-sample for the drawn data only, not for the kinds of figure.")


def _benchmark_provenance(truth_dir: Path, truths: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Seed and generator of the benchmark cases, from the truth files and the generator's manifest."""
    seeds = sorted({t.get("seed") for t in truths if t.get("seed") is not None}, key=str)
    provenance: dict[str, Any] = {"seeds": seeds, "generator": None, "matplotlib": None, "manifest": None}
    manifest_path = truth_dir.parent / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        provenance.update(
            manifest=str(manifest_path),
            generator=manifest.get("generator"),
            matplotlib=(manifest.get("software") or {}).get("matplotlib"),
            generator_sha256=manifest.get("generator_sha256"),
        )
        if manifest.get("seed") is not None and manifest["seed"] not in seeds:
            provenance["seeds"] = sorted({*seeds, manifest["seed"]}, key=str)
    return provenance


def run_pipeline(pdf_paths: Sequence[Path], out_dir: Path, config: Any = None, workers: int = 1) -> dict[str, str]:
    """Run the real pipeline on PDFs that exist; return an error text per PDF stem that could not be run.

    With ``workers`` above 1 this starts processes, so on Windows call it under ``if __name__ == "__main__"``.
    """
    from ..pipeline import process_paths  # imported here: heavy, and only needed when a run is requested

    errors = {Path(p).stem: "PDF not found" for p in pdf_paths if not Path(p).is_file()}
    existing = [Path(p) for p in pdf_paths if Path(p).is_file()]
    if existing:
        try:
            process_paths(existing, out_dir, config, workers=workers)
        except Exception as error:  # the evaluation still has to report these as failures
            logger.exception("pipeline run failed")
            errors.update({p.stem: f"pipeline run failed: {type(error).__name__}: {error}" for p in existing})
    return errors


def evaluate_benchmark(
    pipeline_out: PathLike,
    truth_dir: PathLike,
    *,
    pdf_dir: Optional[PathLike] = None,
    pipeline_config: Any = None,
    workers: int = 1,
    report_dir: Optional[PathLike] = None,
    cfg: Optional[EvalConfig] = None,
) -> dict[str, Any]:
    """Compare exported outputs with benchmark truth; write ``benchmark_results.csv`` and ``benchmark_report.md``.

    ``pdf_dir`` holds ``<case_id>.pdf`` files on which the real pipeline is run first, into
    ``pipeline_out``. Without it, existing outputs are scored. Reports go to ``report_dir``,
    by default ``pipeline_out``.
    """
    out, truth_path = Path(pipeline_out), Path(truth_dir)
    cfg = cfg or EvalConfig()
    truths = _read_truth_files(truth_path)
    run_errors: dict[str, str] = {}
    if pdf_dir is not None:
        pdfs = [Path(pdf_dir) / f"{t['case_id']}.pdf" for t in truths]
        run_errors = run_pipeline(pdfs, out, pipeline_config, workers)
    cases = [_evaluate_case(t, out, run_errors.get(str(t["case_id"])), cfg) for t in truths]
    results: dict[str, Any] = {
        "truth_dir": str(truth_path),
        "pipeline_out": str(out),
        "provenance": _benchmark_provenance(truth_path, truths),
        "n_cases": len(cases),
        "n_failed": sum(1 for c in cases if c.failed),
        "failed_cases": [c.case_id for c in cases if c.failed],
        "cases": [{"case_id": c.case_id, "family": c.family, "delivery": c.delivery, "dpi": c.dpi, "failed": c.failed, "outcome": c.outcome, "reason": c.reason, "rows": c.rows} for c in cases],
        "aggregates": {
            "overall": _summarize_cases(cases),
            "by_delivery": _aggregate(cases, lambda c: c.delivery),
            "by_dpi": _aggregate(cases, lambda c: str(c.dpi) if c.dpi is not None else "none (vector)"),
            "by_family": _aggregate(cases, lambda c: c.family),
        },
    }
    report = Path(report_dir) if report_dir is not None else out
    report.mkdir(parents=True, exist_ok=True)
    results["results_csv"] = str(report / "benchmark_results.csv")
    results["report_md"] = str(report / "benchmark_report.md")
    _write_rows(report / "benchmark_results.csv", _BENCHMARK_COLUMNS, (row for c in cases for row in c.rows))
    _write_benchmark_report(report / "benchmark_report.md", results, cases, cfg)
    return results


def _require_configured_engine(pipeline_config: Any) -> None:
    """Raise ``textread.OcrEngineUnavailable`` when the configured OCR engine cannot run."""
    from ..textread import require_engine

    if pipeline_config is not None and getattr(pipeline_config, "use_ocr", True):
        # the OCR settings go along so that an unusable explicit Tesseract path stops the run before any work
        require_engine(getattr(pipeline_config, "ocr_engine", "tesseract"), getattr(pipeline_config, "ocr", None))


def run_benchmark(
    out_dir: PathLike,
    subset: Optional[str] = None,
    seed: int = DEFAULT_SEED,
    *,
    pipeline_config: Any = None,
    workers: int = 1,
    cfg: Optional[EvalConfig] = None,
) -> dict[str, Any]:
    """Generate reference PDFs, run the real pipeline on them and score the outputs.

    Writes ``reference/`` (PDFs and truth), ``pipeline/`` (pipeline outputs) and the reports in ``out_dir``.
    """
    _require_configured_engine(pipeline_config)  # before generating anything
    root = Path(out_dir)
    reference = root / "reference"
    generate_benchmark(reference, seed=seed, subset=subset)
    return evaluate_benchmark(root / "pipeline", reference / "truth", pdf_dir=reference / "pdfs", pipeline_config=pipeline_config, workers=workers, report_dir=root, cfg=cfg)


def rescore_benchmark(run_dir: PathLike, report_dir: PathLike, cfg: Optional[EvalConfig] = None) -> dict[str, Any]:
    """Score the saved outputs of an earlier ``run_benchmark`` folder again, without running anything.

    Reads ``<run_dir>/reference/truth`` and ``<run_dir>/pipeline`` and writes the reports to
    ``report_dir``, which must differ from ``run_dir`` so that the saved reports are kept.
    """
    root, report = Path(run_dir), Path(report_dir)
    if report.resolve() == root.resolve():
        raise ValueError("report_dir must differ from run_dir: the saved reports of the run are kept")
    return evaluate_benchmark(root / "pipeline", root / "reference" / "truth", report_dir=report, cfg=cfg)


# ---------------------------------------------------------------------------
# Census
# ---------------------------------------------------------------------------

_CENSUS_AXES: tuple[tuple[str, tuple[str, str], str, str, Optional[str]], ...] = (
    ("x", ("x", "primary"), "x_label", "x_tick_labels", "x_scale"),
    ("y", ("y", "primary"), "y_label", "y_tick_labels", "y_scale"),
    ("y2", ("y", "secondary"), "secondary_y_label", "secondary_y_tick_labels", None),
)
_CENSUS_COLUMNS = (
    "level", "pdf", "figure_id", "page", "panel_id", "found_figure_key", "found_panel", "match_method", "status",
    "n_panels_census", "n_panels_found", "n_insets_found", "panel_count_correct",
    "census_class", "expected_label", "predicted", "class_correct",
    "n_series_census", "n_series_found", "series_count_correct",
    "axis", "census_title", "found_title", "title_similarity", "title_text_close",
    "census_quantity", "found_quantity", "quantity_agree", "census_unit", "found_unit", "unit_agree",
    "census_multiplier", "found_multiplier", "multiplier_agree", "log_agree", "title_parts_agree",
    "census_scale", "found_scale", "scale_agree",
    "ticks_census", "ticks_recovered_any_reading", "tick_recovery_any_reading",
    "ticks_recovered_intended", "tick_recall_intended", "ticks_used_found", "ticks_used_matched", "tick_precision_intended",
    "series", "value", "unit", "transform", "axis_value", "axis_span", "axis_scale", "pct_span_tol_decades", "pct_span_tol_pct_value", "digitized", "abs_diff", "pct_diff", "pct_span_diff",
    "match_kind", "match_series", "n_candidates", "compare_status", "informative",
    "chance_within_pct_value", "chance_within_pct_span",
    "named_status", "named_series_found", "named_digitized", "named_pct_diff", "named_pct_span_diff",
    "named_chance_within_pct_value", "named_chance_within_pct_span",
    "correspondence", "source", "note",
)

# The splits of validation/gold/split.json and what a measurement on each means.
CENSUS_SPLITS: tuple[str, ...] = ("dev", "holdout", "holdout_touched")
SPLIT_MEANINGS: dict[str, str] = {
    "dev": "development papers; in-sample: the pipeline was tuned and debugged while looking at them",
    "holdout": "hold-out papers, not opened during development; out-of-sample, with the limits listed in the notes of split.json",
    "holdout_touched": "used during development; not out-of-sample",
}
_PREDICTED_COLUMNS = (*PREDICTED_LABELS, "unsupported", "no_output")


def _normalized_title(value: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9%]+", "", (value or "").lower())


def _title_similarity(census: Optional[str], found: Optional[str]) -> float:
    a, b = _normalized_title(census), _normalized_title(found)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


_TITLE_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_TITLE_DASHES = re.compile("[‐‑‒–—―−﹣－]")
_TITLE_TIMES = re.compile(r"[×*·⋅∙•]|(?<![A-Za-z])[xX](?![A-Za-z])")
_TITLE_MARKUP = re.compile(r"[\s^_{}$]+")


def _title_part(text: Optional[str], kind: str) -> Optional[str]:
    """One parsed part of an axis title with typography removed but meaning kept.

    Kept: letters (case too, except in the quantity, where title case and sentence case are
    the same name), digits, signs, slashes and brackets, so that "kg/mol" differs from
    "g/mol" and "10^-3" from "10^3". Removed: spaces and the markup of a transcription
    (^ _ { } $); Unicode minus signs and superscripts become ASCII. In a unit, a product
    dot is the same as a space ("g·mol-1" is "g mol-1"); in a multiplier every times sign
    is "x".
    """
    if text is None:
        return None
    value = _TITLE_DASHES.sub("-", str(text).translate(_TITLE_SUPERSCRIPTS))
    if kind == "multiplier":
        value = _TITLE_TIMES.sub("x", value)
    elif kind == "unit":
        value = re.sub(r"[·⋅∙•]", " ", value)
    value = _TITLE_MARKUP.sub("", value)
    if kind == "quantity":
        value = value.casefold()
    return value or None


def _title_parts_agreement(census: Optional[str], found: Optional[str]) -> dict[str, Any]:
    """Exact agreement of the parsed quantity, unit, multiplier (with its sign) and log flag of two titles."""
    a = parse_axis_title(census or "")
    b = parse_axis_title(found or "") if found else None
    row: dict[str, Any] = {}
    for part in ("quantity", "unit", "multiplier"):
        wanted = _title_part(getattr(a, part), part)
        got = _title_part(getattr(b, part), part) if b is not None else None
        row[f"census_{part}"] = getattr(a, part)
        row[f"found_{part}"] = getattr(b, part) if b is not None else None
        row[f"{part}_agree"] = b is not None and wanted == got
    row["log_agree"] = b is not None and a.is_log == b.is_log
    row["title_parts_agree"] = all(row[f"{p}_agree"] for p in ("quantity", "unit", "multiplier", "log"))
    return row


def _census_tick_intended(labels: Optional[Sequence[Any]]) -> list[list[float]]:
    """The one value each printed tick label stands for (the first reading of the parser).

    The census transcribes labels as printed, so "100" means 100, not a lost superscript
    "10^0", and "2,500" means 2500.
    """
    readings: list[list[float]] = []
    for raw in labels or []:
        parsed = parse_tick_label(str(raw))
        if parsed is not None:
            readings.append([parsed.value])
    return readings


def _census_tick_values(labels: Optional[Sequence[Any]]) -> list[list[float]]:
    """Numeric readings of printed tick labels, every alternative reading accepted (lenient); non-numeric labels are left out."""
    readings: list[list[float]] = []
    for raw in labels or []:
        parsed = parse_tick_label(str(raw))
        if parsed is not None:
            readings.append(list(dict.fromkeys([parsed.value, *parsed.alternatives])))
    return readings


def _tick_overlap(census_panel: Mapping[str, Any], found_panel: Mapping[str, Any], cfg: EvalConfig) -> float:
    """Fraction of the numeric tick labels of a census panel recovered in a found panel."""
    axes = _panel_axes(found_panel)
    total = recovered = 0
    for _, key, _, tick_key, _ in _CENSUS_AXES:
        readings = _census_tick_values(census_panel.get(tick_key))
        total += len(readings)
        recovered += _count_matched(readings, _found_tick_values(axes.get(key)), cfg.tick_value_rel_tol)
    return recovered / total if total else 0.0


def _title_overlap(census_panel: Mapping[str, Any], found_panel: Mapping[str, Any]) -> float:
    axes = _panel_axes(found_panel)
    scores = [
        _title_similarity(census_panel.get(label_key), (axes.get(key) or {}).get("title_raw"))
        for _, key, label_key, _, _ in _CENSUS_AXES
        if census_panel.get(label_key)
    ]
    return float(np.mean(scores)) if scores else 0.0


def _link_census_panels(census_panels: Sequence[Mapping[str, Any]], found_panels: Sequence[Mapping[str, Any]], cfg: EvalConfig) -> dict[int, tuple[Mapping[str, Any], str]]:
    """Pair census panels with found panels: by letter, then by shared tick labels and titles.

    Frames, not letters, define panels, so a census panel left over after the one-to-one
    assignment may attach to a found panel holding most of its tick labels ("shared_frame").
    """
    if not census_panels or not found_panels:
        return {}
    n_census, n_found = len(census_panels), len(found_panels)
    ticks = np.array([[_tick_overlap(c, f, cfg) for f in found_panels] for c in census_panels], dtype=float)
    titles = np.array([[_title_overlap(c, f) for f in found_panels] for c in census_panels], dtype=float)
    same_id = np.array(
        [[bool(_alnum(c.get("panel_id"))) and _alnum(c.get("panel_id")) in (_alnum(f.get("panel_id")), _alnum(f.get("printed_label"))) for f in found_panels] for c in census_panels],
        dtype=bool,
    )
    score = 2.0 * same_id + ticks + 0.5 * titles
    links: dict[int, tuple[Mapping[str, Any], str]] = {}
    for i, j in _assign(-score):
        if score[i, j] > 0.0 or n_census == n_found:
            links[i] = (found_panels[j], "id" if same_id[i, j] else ("content" if score[i, j] > 0.0 else "order"))
    for i in range(n_census):
        if i not in links:
            j = int(np.argmax(ticks[i]))
            if ticks[i, j] >= cfg.shared_frame_min_ticks:
                links[i] = (found_panels[j], "shared_frame")
    return links


def _found_scale_name(axis: Optional[Mapping[str, Any]]) -> str:
    """Scale of a found axis in census terms."""
    scale = (axis or {}).get("scale")
    if scale == "log10":
        return "log"
    return str(scale) if scale else "none"


_MOLAR_MASS_KG = re.compile(r"kg\s*[·./]?\s*mol|kda", re.I)
_MOLAR_MASS_G = re.compile(r"(?<![a-z])g\s*[·./]?\s*mol|(?<![a-z])da(?![a-z])", re.I)
_DIVIDE_BY = re.compile(r"divide by\s*([\d.,]+)", re.I)
_MULTIPLY_BY = re.compile(r"multiply by\s*([\d.,]+)", re.I)
_FRACTION_SCALE = re.compile(r"plotted\s+(?:on\s+a\s+fraction|as\s+(?:a\s+)?fraction)", re.I)


def _molar_mass_factor(text: Optional[str]) -> Optional[float]:
    """g/mol per unit of the molar-mass unit named in ``text``."""
    if not text:
        return None
    if _MOLAR_MASS_KG.search(text):
        return 1000.0
    return 1.0 if _MOLAR_MASS_G.search(text) else None


@dataclass(frozen=True)
class _ValueTransform:
    """How a reference value becomes a coordinate on the axis."""

    factor: float
    log_quantity: bool
    description: str


def _reference_transform(ref: Mapping[str, Any], census_panel: Optional[Mapping[str, Any]], axis_name: str) -> _ValueTransform:
    """Convert census reference values to the units of the plotted axis, from the census's own reading of it."""
    note, unit = str(ref.get("note") or ""), str(ref.get("unit") or "")
    label_key = {"x": "x_label", "y": "y_label", "y2": "secondary_y_label"}[axis_name]
    scale_key = {"x": "x_scale", "y": "y_scale", "y2": None}[axis_name]
    panel = census_panel or {}
    label = panel.get(label_key)
    factor, parts = 1.0, []
    divide = _DIVIDE_BY.search(note)
    multiply = _MULTIPLY_BY.search(note)
    if divide is not None:
        factor = 1.0 / float(divide.group(1).replace(",", ""))
        parts.append(f"x*{factor:g} (census note)")
    elif multiply is not None:
        factor = float(multiply.group(1).replace(",", ""))
        parts.append(f"x*{factor:g} (census note)")
    elif _FRACTION_SCALE.search(note):
        factor = 0.01
        parts.append("x*0.01 (census note: plotted as a fraction)")
    else:
        ref_mass, axis_mass = _molar_mass_factor(unit), _molar_mass_factor(label)
        if ref_mass is not None and axis_mass is not None and ref_mass != axis_mass:
            factor = ref_mass / axis_mass
            parts.append(f"x*{factor:g} (unit: {unit} -> {label})")
    axis_scale = panel.get(scale_key) if scale_key else "linear"
    log_quantity = bool(label) and parse_axis_title(str(label)).is_log and axis_scale == "linear"
    log_quantity = log_quantity or "plotted as log" in unit.lower()
    if log_quantity:
        parts.append("log10")
    return _ValueTransform(factor, log_quantity, ", ".join(parts))


def _reference_y_role(ref: Mapping[str, Any], census_panel: Optional[Mapping[str, Any]]) -> str:
    """Which y axis a y reference belongs to, from the unit and the printed axis titles."""
    panel = census_panel or {}
    secondary = panel.get("secondary_y_label")
    if not secondary:
        return "primary"
    tokens = set(re.findall(r"[a-z0-9%]+", str(ref.get("unit") or "").lower()))
    overlap = lambda text: len(tokens & set(re.findall(r"[a-z0-9%]+", str(text or "").lower())))
    return "secondary" if overlap(secondary) > overlap(panel.get("y_label")) else "primary"


_TROUGH_WORDS = re.compile(r"negative|dip\b|trough|minimum", re.I)


def _reference_candidates(traces: Sequence[Trace], axis: str, role: str, minima: bool, cfg: EvalConfig) -> list[tuple[float, str, str]]:
    """Coordinates a printed value can be compared with: marker positions and curve apexes."""
    candidates: list[tuple[float, str, str]] = []
    for trace in traces:
        if trace.kind is None or (axis == "y" and (trace.role != role or trace.relative)):
            continue
        x, y, _ = _sorted_points(trace.x, trace.y)
        coordinates = x if axis == "x" else y
        if trace.kind == "marker":
            candidates.extend((float(v), "marker", trace.key) for v in coordinates)
            continue
        candidates.extend((float(coordinates[i]), "apex", trace.key) for i in _apexes(x, y, cfg))
        if minima:
            candidates.extend((float(coordinates[i]), "trough", trace.key) for i in _apexes(x, y, cfg, minima=True))
    return sorted(candidates)


def _dense_candidates(traces: Sequence[Trace], axis: str, role: str) -> list[tuple[float, str, str]]:
    """Every sample of the curves; a dense trace passes near almost any value, so this is uninformative."""
    candidates: list[tuple[float, str, str]] = []
    for trace in traces:
        if trace.kind != "curve" or (axis == "y" and (trace.role != role or trace.relative)):
            continue
        x, y, _ = _sorted_points(trace.x, trace.y)
        candidates.extend((float(v), "curve_sample", trace.key) for v in (x if axis == "x" else y))
    return sorted(candidates)


def _label_key(text: Optional[str]) -> str:
    """A series name for comparison: case and spacing ignored, everything else kept."""
    return re.sub(r"\s+", "", (text or "").casefold())


def _named_traces(traces: Sequence[Trace], name: Optional[str]) -> tuple[str, list[Trace]]:
    """The found series that the census names, by exact legend label; and how it was decided.

    ``no_series_named``: the census names no series. ``identified``: exactly one found
    series carries that label. ``not_identified``: none or several do; the census then gives
    no way to tell which coordinate belongs to the value, and the value is left out of the
    series comparison.
    """
    if not name or not str(name).strip():
        return "no_series_named", []
    wanted = _label_key(str(name))
    same = [t for t in traces if t.kind is not None and t.label and _label_key(t.label) == wanted]
    return ("identified", same) if len(same) == 1 else ("not_identified", [])


def _found_axis_span(found_axis: Optional[Mapping[str, Any]], log_axis: bool) -> Optional[float]:
    """Span of a found axis in working units (decades on a log axis), from its exported limits."""
    limits = (found_axis or {}).get("limits")
    if not limits or len(limits) != 2:
        return None
    lo, hi = float(limits[0]), float(limits[1])
    if log_axis:
        if lo <= 0 or hi <= 0:
            return None
        lo, hi = math.log10(lo), math.log10(hi)
    span = abs(hi - lo)
    return span if math.isfinite(span) and span > 0 else None


def _reference_rows(
    entry: Mapping[str, Any],
    census_figure: Mapping[str, Any],
    figure: Optional[ExportedFigure],
    links: Mapping[int, tuple[Mapping[str, Any], str]],
    cfg: EvalConfig,
) -> list[dict[str, Any]]:
    """One row per printed reference value, compared with the nearest coordinate of any series and of the named series."""
    panels = list(census_figure.get("panels") or [])
    by_id = {str(p.get("panel_id")): (i, p) for i, p in enumerate(panels)}
    rows: list[dict[str, Any]] = []
    for ref in census_figure.get("reference_values") or []:
        axis_letter = str(ref.get("axis"))
        panel_id = str(ref.get("panel_id"))
        index, census_panel = by_id.get(panel_id, (None, None))
        role = _reference_y_role(ref, census_panel) if axis_letter == "y" else "primary"
        axis_name = "y2" if axis_letter == "y" and role == "secondary" else axis_letter
        transform = _reference_transform(ref, census_panel, axis_name)
        found_panel = links[index][0] if index is not None and index in links else None
        traces = figure.panel_traces(str(found_panel.get("panel_id"))) if figure is not None and found_panel is not None else []
        found_axis = _panel_axes(found_panel).get(("x", "primary") if axis_letter == "x" else ("y", role)) if found_panel is not None else None
        log_axis = (found_axis or {}).get("scale") == "log10"
        span = _found_axis_span(found_axis, log_axis)
        minima = bool(_TROUGH_WORDS.search(f"{ref.get('series') or ''} {ref.get('note') or ''}"))
        candidates = _reference_candidates(traces, axis_letter, role, minima, cfg)
        dense = False
        if not candidates:
            candidates = _dense_candidates(traces, axis_letter, role)
            dense = bool(candidates)
        named_status, named = _named_traces(traces, ref.get("series"))
        named_candidates = _reference_candidates(named, axis_letter, role, minima, cfg) if named else []
        if named and not named_candidates:
            named_status = "identified_no_marker_or_apex"
        base = {
            "level": "reference",
            "pdf": entry["pdf"],
            "figure_id": census_figure.get("figure_id"),
            "page": census_figure.get("page"),
            "panel_id": panel_id,
            "found_figure_key": figure.key if figure is not None else None,
            "found_panel": found_panel.get("panel_id") if found_panel is not None else None,
            "axis": axis_name,
            "series": ref.get("series"),
            "unit": ref.get("unit"),
            "transform": transform.description,
            "correspondence": ref.get("correspondence"),
            "source": ref.get("source"),
            "note": ref.get("note"),
            "axis_span": span,
            "axis_scale": None if found_axis is None else ("log10" if log_axis else "linear"),
            # On a log axis the span tolerance is a factor on the value: 2 % of four decades is
            # 0.08 decade, a factor 10**0.08 = 1.20, so "within 2 % of span" means within about
            # +20 % of the value there. These two columns state it in the axis's own terms. The
            # same holds on a linear axis of a log10 quantity (log M), whose span is in decades too.
            "pct_span_tol_decades": cfg.reference_pct_span_tol / 100.0 * span if (log_axis or transform.log_quantity) and span else None,
            "pct_span_tol_pct_value": (
                100.0 * (10.0 ** (cfg.reference_pct_span_tol / 100.0 * span) - 1.0) if (log_axis or transform.log_quantity) and span else None
            ),
            "named_status": named_status,
            "named_series_found": named[0].key if named else None,
        }
        for value in ref.get("values") or []:
            row = _compare_reference_value(base, float(value), transform, candidates, dense, log_axis, figure, found_panel, traces, axis_letter, axis_span=span, cfg=cfg)
            if named_candidates and row.get("compare_status") == "compared":
                strict = _compare_reference_value({}, float(value), transform, named_candidates, False, log_axis, figure, found_panel, named, axis_letter, axis_span=span, cfg=cfg)
                for key in ("digitized", "pct_diff", "pct_span_diff", "chance_within_pct_value", "chance_within_pct_span"):
                    row[f"named_{key}"] = strict.get(key)
            rows.append(row)
    return rows


def _nearest_candidate(target: float, candidates: Sequence[tuple[float, str, str]], log_axis: bool, log_quantity: bool, span: Optional[float]) -> tuple[tuple[float, str, str], float, float, Optional[float]]:
    """Nearest candidate to a target in axis units; returns it, |difference|, % of value and % of span."""

    def distance(candidate: tuple[float, str, str]) -> float:
        if log_axis and candidate[0] > 0 and target > 0:
            return abs(math.log10(candidate[0]) - math.log10(target))
        return abs(candidate[0] - target)

    best = min(candidates, key=lambda c: (distance(c), c[0], c[2]))
    abs_diff = abs(best[0] - target)
    if log_quantity:  # the target is log10 of the printed value
        pct_diff = 100.0 * (10.0**abs_diff - 1.0)
    else:
        pct_diff = 100.0 * abs_diff / abs(target) if target != 0 else math.nan
    pct_span = 100.0 * distance(best) / span if span else None
    return best, abs_diff, pct_diff, pct_span


def _compare_reference_value(
    base: Mapping[str, Any],
    value: float,
    transform: _ValueTransform,
    candidates: Sequence[tuple[float, str, str]],
    dense: bool,
    log_axis: bool,
    figure: Optional[ExportedFigure],
    found_panel: Optional[Mapping[str, Any]],
    traces: Sequence[Trace],
    axis_letter: str,
    axis_span: Optional[float] = None,
    cfg: Optional[EvalConfig] = None,
) -> dict[str, Any]:
    """Compare one printed value with the nearest candidate coordinate.

    ``pct_diff`` is percent of the value (of the value itself, not its log, for a log
    quantity); ``pct_span_diff`` is the same miss in percent of the found axis span (in
    decades on a log axis), when the span is known. ``chance_within_pct_value`` and
    ``chance_within_pct_span`` are the shares of the falsified values
    (``reference_falsify_factors``) that the same procedure still counts as hits.
    """
    cfg = cfg or EvalConfig()

    def axis_target(number: float) -> float:
        target = number * transform.factor
        if transform.log_quantity:
            target = math.log10(target) if target > 0 else math.nan
        return target

    target = axis_target(value)
    row = {**base, "value": value, "axis_value": target, "n_candidates": len(candidates)}
    if figure is None:
        return {**row, "compare_status": "figure_not_found", "informative": False}
    if found_panel is None:
        return {**row, "compare_status": "panel_not_matched", "informative": False}
    if not candidates:
        status = "y_not_calibrated" if axis_letter == "y" and any(t.relative for t in traces) else "no_digitized_series"
        return {**row, "compare_status": status, "informative": False}
    if not math.isfinite(target):
        return {**row, "compare_status": "value_not_comparable", "informative": False}

    best, abs_diff, pct_diff, pct_span = _nearest_candidate(target, candidates, log_axis, transform.log_quantity, axis_span)
    hits_value, hits_span = [], []
    for factor in cfg.reference_falsify_factors:
        false_target = axis_target(value * factor)
        if not math.isfinite(false_target):
            continue
        _, _, false_pct, false_span = _nearest_candidate(false_target, candidates, log_axis, transform.log_quantity, axis_span)
        hits_value.append(math.isfinite(false_pct) and false_pct <= cfg.reference_pct_value_tol)
        if false_span is not None:
            hits_span.append(false_span <= cfg.reference_pct_span_tol)
    return {
        **row,
        "digitized": best[0],
        "abs_diff": abs_diff,
        "pct_diff": pct_diff,
        "pct_span_diff": pct_span,
        "match_kind": best[1],
        "match_series": best[2],
        "compare_status": "compared",
        "informative": not dense,
        "chance_within_pct_value": float(np.mean(hits_value)) if hits_value else None,
        "chance_within_pct_span": float(np.mean(hits_span)) if hits_span else None,
    }


def _rate(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def _score_census_axis(
    rows: list[dict[str, Any]],
    base: Mapping[str, Any],
    name: str,
    key: tuple[str, str],
    label_key: str,
    tick_key: str,
    scale_key: Optional[str],
    census_panel: Mapping[str, Any],
    found_panel: Optional[Mapping[str, Any]],
    cfg: EvalConfig,
) -> None:
    """One row per census axis that has a title, tick labels or a stated scale."""
    title = census_panel.get(label_key)
    readings = _census_tick_values(census_panel.get(tick_key))
    scale = census_panel.get(scale_key) if scale_key else None
    if not title and not readings and scale in (None, "unknown"):
        return
    axis = _panel_axes(found_panel).get(key) if found_panel is not None else None
    found_title = (axis or {}).get("title_raw")
    recovered = _count_matched(readings, _found_tick_values(axis), cfg.tick_value_rel_tol)
    intended = _census_tick_intended(census_panel.get(tick_key))
    recovered_intended = _count_matched(intended, _found_tick_values(axis), cfg.tick_value_rel_tol)
    # Precision: values the calibration relied on that are no printed label of this axis.
    used = _found_tick_values(axis, used_only=True) if intended else []
    used_matched = _count_matched([[v] for v in used], [w[0] for w in intended], cfg.tick_value_rel_tol)
    similarity = _title_similarity(title, found_title) if title else None
    found_scale = _found_scale_name(axis) if found_panel is not None else None
    scale_agree = None
    if scale in ("linear", "log", "none"):
        scale_agree = found_scale == scale
    rows.append({
        **base,
        "level": "axis",
        "axis": name,
        "census_title": title,
        "found_title": found_title,
        "title_similarity": similarity,
        "title_text_close": similarity >= cfg.title_agreement if similarity is not None else None,
        **(_title_parts_agreement(title, found_title) if title else {}),
        "census_scale": scale,
        "found_scale": found_scale,
        "scale_agree": scale_agree,
        "ticks_census": len(readings),
        "ticks_recovered_any_reading": recovered,
        "tick_recovery_any_reading": _rate(recovered, len(readings)),
        "ticks_recovered_intended": recovered_intended,
        "tick_recall_intended": _rate(recovered_intended, len(intended)),
        "ticks_used_found": len(used),
        "ticks_used_matched": used_matched,
        "tick_precision_intended": _rate(used_matched, len(used)),
    })


def _evaluate_census_figure(
    entry: Mapping[str, Any],
    census_figure: Mapping[str, Any],
    figures: Sequence[ExportedFigure],
    cfg: EvalConfig,
) -> list[dict[str, Any]]:
    """Rows for one census figure: figure, panels, axes and reference values."""
    pdf = entry["pdf"]
    figure_id, page = census_figure.get("figure_id"), census_figure.get("page")
    panels = list(census_figure.get("panels") or [])
    figure = _select_census_figure(figures, census_figure)
    found_panels = figure.panels if figure is not None else []
    links = _link_census_panels(panels, found_panels, cfg) if figure is not None else {}
    status = figure.status if figure is not None else "no_output"
    base = {"pdf": pdf, "figure_id": figure_id, "page": page, "found_figure_key": figure.key if figure is not None else None, "status": status}
    # The census lists insets inconsistently: some as lettered panels of their own, some only as a
    # flag on the panel that holds them. A count agrees with the found main panels or with their total.
    n_census = len(panels)
    n_main = sum(1 for p in found_panels if not p.get("inset_of"))
    expected_figure = expected_figure_label([p.get("class") for p in panels]) if panels else None
    predicted_figure = _predicted_figure_label(figure)
    rejected = figure is not None and figure.status == "unsupported" and all(p.get("class") == "other" for p in panels)
    rows: list[dict[str, Any]] = [{
        **base,
        "level": "figure",
        "n_panels_census": n_census,
        "n_panels_found": n_main if figure is not None else None,
        "n_insets_found": len(found_panels) - n_main,
        "panel_count_correct": None if rejected else figure is not None and n_census in (n_main, len(found_panels)),
        "census_class": expected_figure,
        "predicted": predicted_figure,
        "class_correct": _label_agrees(expected_figure, predicted_figure) if expected_figure else None,
    }]
    for i, census_panel in enumerate(panels):
        found_panel, method = links.get(i, (None, None))
        panel_base = {**base, "panel_id": census_panel.get("panel_id"), "found_panel": found_panel.get("panel_id") if found_panel is not None else None, "match_method": method}
        predicted = _predicted_label(figure, found_panel)
        expected = expected_label(str(census_panel.get("class")))
        n_census_series, n_found_series = _data_series_counts(census_panel, figure, found_panel)
        rows.append({
            **panel_base,
            "level": "panel",
            "census_class": census_panel.get("class"),
            "expected_label": expected,
            "predicted": predicted,
            "class_correct": _label_agrees(expected, predicted),
            "n_series_census": n_census_series,
            "n_series_found": n_found_series,
            "series_count_correct": None if n_census_series is None else n_census_series == n_found_series,
        })
        if rejected and found_panel is None:
            continue  # a correctly rejected figure has no axes to agree or disagree with
        for name, key, label_key, tick_key, scale_key in _CENSUS_AXES:
            _score_census_axis(rows, panel_base, name, key, label_key, tick_key, scale_key, census_panel, found_panel, cfg)
    rows.extend(_reference_rows(entry, census_figure, figure, links, cfg))
    return rows


def _data_series_counts(
    census_panel: Mapping[str, Any], figure: Optional[ExportedFigure], found_panel: Optional[Mapping[str, Any]]
) -> tuple[Optional[int], Optional[int]]:
    """Data series of a census panel and of its found panel, or ``(None, None)`` if the census has no count.

    The census counts a line drawn through markers as part of those markers, so fitted and
    connecting lines are left out on both sides; markers and continuous curves are what is
    compared. A panel with no found counterpart has zero found series.
    """
    n_series = census_panel.get("n_series")
    if n_series is None:
        return None, None
    fits = sum(1 for s in census_panel.get("series") or [] if s.get("kind") == "fitted_line")
    census = int(n_series) - fits
    if figure is None or found_panel is None:
        return census, 0
    return census, sum(1 for t in figure.panel_traces(str(found_panel.get("panel_id"))) if t.series_type in ("measured_marker", "continuous_curve"))


def _series_count_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agreement of data-series counts, with the mean signed difference (found minus census)."""
    scored = [r for r in rows if r.get("series_count_correct") is not None]
    n_agree = sum(1 for r in scored if r["series_count_correct"])
    differences = [int(r["n_series_found"]) - int(r["n_series_census"]) for r in scored]
    return {
        "n": len(scored),
        "n_agree": n_agree,
        "rate": _rate(n_agree, len(scored)),
        "mean_found_minus_census": float(np.mean(differences)) if differences else None,
    }


def _select_census_figure(figures: Sequence[ExportedFigure], census_figure: Mapping[str, Any]) -> Optional[ExportedFigure]:
    """The exported figure with the census number, nearest to the census page."""
    key = _figure_key(census_figure.get("figure_id"))
    page = census_figure.get("page")
    same = [f for f in figures if key is not None and f.number_key == key]
    if same:
        return min(same, key=lambda f: (abs((f.page or 0) - (page or 0)) if page is not None else 0, f.key))
    unlabelled = [f for f in figures if f.number_key is None and f.page == page]
    return unlabelled[0] if len(unlabelled) == 1 else None


def _predicted_figure_label(figure: Optional[ExportedFigure]) -> str:
    """Predicted class of a whole figure."""
    if figure is None:
        return "no_output"
    return "unsupported" if figure.status == "unsupported" and not figure.panels else figure.figure_class or "no_output"


def _predicted_label(figure: Optional[ExportedFigure], found_panel: Optional[Mapping[str, Any]]) -> str:
    """Predicted class of one census panel, in the columns of the confusion matrix."""
    if figure is None:
        return "no_output"
    if found_panel is None:
        return "unsupported" if figure.status == "unsupported" else "no_output"
    return _panel_class(found_panel) or ("unsupported" if figure.status == "unsupported" else "no_output")


def _label_agrees(expected: Optional[str], predicted: str) -> bool:
    """A rejected figure agrees with the census class ``other``: a plot type outside scope."""
    return predicted == expected or (expected == "other" and predicted == "unsupported")


def _census_summary(rows: Sequence[Mapping[str, Any]], split: str, entries: Sequence[Mapping[str, Any]], cfg: Optional[EvalConfig] = None) -> dict[str, Any]:
    """Summary statistics of the census comparison; rows of missing figures count against the rates."""
    figure_rows = [r for r in rows if r["level"] == "figure"]
    panel_rows = [r for r in rows if r["level"] == "panel"]
    axis_rows = [r for r in rows if r["level"] == "axis"]
    reference_rows = [r for r in rows if r["level"] == "reference"]
    found = [r for r in figure_rows if r.get("status") != "no_output"]
    confusion = {row: {col: 0 for col in _PREDICTED_COLUMNS} for row in ROW_CLASSES}
    for r in panel_rows:
        if r.get("census_class") in confusion:
            confusion[str(r["census_class"])][str(r["predicted"])] += 1
    agree_panels = sum(1 for r in panel_rows if r.get("class_correct"))
    title_axes = [r for r in axis_rows if r.get("census_title")]
    scale_axes = [r for r in axis_rows if r.get("scale_agree") is not None]
    tick_total = sum(int(r.get("ticks_census") or 0) for r in axis_rows)
    tick_found = sum(int(r.get("ticks_recovered_any_reading") or 0) for r in axis_rows)
    tick_intended = sum(int(r.get("ticks_recovered_intended") or 0) for r in axis_rows)
    used_total = sum(int(r.get("ticks_used_found") or 0) for r in axis_rows)
    used_matched = sum(int(r.get("ticks_used_matched") or 0) for r in axis_rows)

    def count(rows_: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
        n_agree = sum(1 for r in rows_ if r.get(key))
        return {"n": len(rows_), "n_agree": n_agree, "rate": _rate(n_agree, len(rows_))}

    summary: dict[str, Any] = {
        "split": split,
        "split_meaning": SPLIT_MEANINGS.get(split, ""),
        "n_pdfs": len(entries),
        "n_figures": len(figure_rows),
        "n_figures_found": len(found),
        "figure_found_rate": _rate(len(found), len(figure_rows)),
        "panel_count": {
            "n": sum(1 for r in figure_rows if r.get("panel_count_correct") is not None),
            "n_agree": sum(1 for r in figure_rows if r.get("panel_count_correct")),
            "rate": _rate(sum(1 for r in figure_rows if r.get("panel_count_correct")), sum(1 for r in figure_rows if r.get("panel_count_correct") is not None)),
        },
        "classification": {
            "n": len(panel_rows),
            "n_agree": agree_panels,
            "rate": _rate(agree_panels, len(panel_rows)),
            "confusion": confusion,
            "columns": list(_PREDICTED_COLUMNS),
            "figure_rate": _rate(sum(1 for r in figure_rows if r.get("class_correct")), sum(1 for r in figure_rows if r.get("class_correct") is not None)),
        },
        "series_count": {
            "all": _series_count_block(panel_rows),
            **{name: _series_count_block([r for r in panel_rows if r.get("census_class") == name]) for name in ("chromatogram", "critical_diagram")},
        },
        # Lenient, as reported before 2026-11-10 under "tick_labels": any reading of an ambiguous label counts.
        "tick_labels_any_reading": {"n": tick_total, "n_agree": tick_found, "rate": _rate(tick_found, tick_total)},
        "tick_labels_intended": {
            "n": tick_total,
            "n_agree": tick_intended,
            "rate": _rate(tick_intended, tick_total),
            "n_used_found": used_total,
            "n_used_matched": used_matched,
            "precision": _rate(used_matched, used_total),
        },
        # Lenient, as reported before 2026-11-10 under "axis_titles": fuzzy text similarity.
        "axis_titles_text_close": count(title_axes, "title_text_close"),
        "axis_titles_parts_exact": count(title_axes, "title_parts_agree"),
        "axis_title_quantity": count(title_axes, "quantity_agree"),
        "axis_title_unit": count(title_axes, "unit_agree"),
        "axis_title_multiplier": count(title_axes, "multiplier_agree"),
        "axis_scales": {
            "n": len(scale_axes),
            "n_agree": sum(1 for r in scale_axes if r.get("scale_agree")),
            "rate": _rate(sum(1 for r in scale_axes if r.get("scale_agree")), len(scale_axes)),
        },
        "reference_values": _reference_summary(reference_rows, cfg),
    }
    return summary


def _finite_values(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))], dtype=float)


def _mean_or_none(values: Sequence[Any]) -> Optional[float]:
    finite = [float(v) for v in values if v is not None]
    return float(np.mean(finite)) if finite else None


def _reference_summary(rows: Sequence[Mapping[str, Any]], cfg: Optional[EvalConfig] = None) -> dict[str, Any]:
    """Differences between printed values and digitized coordinates, by correspondence level.

    The lenient fields (nearest coordinate of any series) are those reported before
    2026-11-10, now with their chance rates. ``named_*`` fields cover the values whose
    census series was identified among the found series by its legend label.
    """
    cfg = cfg or EvalConfig()
    blocks: dict[str, dict[str, Any]] = {}
    for level in sorted({str(r.get("correspondence")) for r in rows}):
        members = [r for r in rows if str(r.get("correspondence")) == level]
        informative = [r for r in members if r.get("compare_status") == "compared" and r.get("informative")]
        percent = np.array([float(r["pct_diff"]) for r in informative if r.get("pct_diff") is not None and math.isfinite(float(r["pct_diff"]))], dtype=float)
        statuses = Counter(
            "dense_curve_samples_only" if r.get("compare_status") == "compared" else str(r.get("compare_status"))
            for r in members
            if not (r.get("compare_status") == "compared" and r.get("informative"))
        )
        worst = max(informative, key=lambda r: float(r["pct_diff"]) if r.get("pct_diff") is not None and math.isfinite(float(r["pct_diff"])) else -1.0, default=None)
        span_percent = _finite_values(informative, "pct_span_diff")
        named = [r for r in informative if r.get("named_pct_diff") is not None]
        named_percent = _finite_values(named, "named_pct_diff")
        named_span = _finite_values(named, "named_pct_span_diff")
        # Rows whose span is in decades: a log axis, or a linear axis of a log10 quantity (log M).
        log_rows = [r for r in informative if r.get("pct_span_tol_pct_value") is not None and r.get("pct_span_diff") is not None]
        log_tol = _finite_values(log_rows, "pct_span_tol_pct_value")
        blocks[level] = {
            "n_values": len(members),
            "n_compared": len(informative),
            "n_not_compared": len(members) - len(informative),
            "not_compared": dict(sorted(statuses.items())),
            "median_pct_diff": float(np.median(percent)) if percent.size else None,
            "p90_pct_diff": float(np.percentile(percent, 90)) if percent.size else None,
            "n_within_5_pct": int((percent <= 5.0).sum()),  # name and value as before 2026-11-10
            "n_within_pct_value": int((percent <= cfg.reference_pct_value_tol).sum()),
            "chance_within_pct_value": _mean_or_none([r.get("chance_within_pct_value") for r in informative]),
            "n_with_span": int(span_percent.size),
            "median_pct_span_diff": float(np.median(span_percent)) if span_percent.size else None,
            "n_within_pct_span": int((span_percent <= cfg.reference_pct_span_tol).sum()),
            "chance_within_pct_span": _mean_or_none([r.get("chance_within_pct_span") for r in informative]),
            # The same span tolerance where the span is in decades, so that it is a factor on the value (see _reference_rows).
            "n_with_span_log": int(log_tol.size),
            "n_within_pct_span_log": int(sum(
                1 for r in log_rows
                if math.isfinite(float(r["pct_span_diff"])) and float(r["pct_span_diff"]) <= cfg.reference_pct_span_tol
            )),
            "pct_span_tol_pct_value_log_median": float(np.median(log_tol)) if log_tol.size else None,
            "pct_span_tol_pct_value_log_max": float(log_tol.max()) if log_tol.size else None,
            "named_status": dict(sorted(Counter(str(r.get("named_status")) for r in informative).items())),
            "n_named_compared": len(named),
            "named_n_within_pct_value": int((named_percent <= cfg.reference_pct_value_tol).sum()),
            "named_chance_within_pct_value": _mean_or_none([r.get("named_chance_within_pct_value") for r in named]),
            "named_n_within_pct_span": int((named_span <= cfg.reference_pct_span_tol).sum()),
            "named_chance_within_pct_span": _mean_or_none([r.get("named_chance_within_pct_span") for r in named]),
            "worst_pct_diff": float(worst["pct_diff"]) if worst is not None and worst.get("pct_diff") is not None else None,
            "worst_ref": f"{worst['pdf']} {worst['figure_id']} {worst['panel_id']} {worst['axis']}={worst['value']}" if worst is not None else "",
        }
    return blocks


def _write_census_report(path: Path, summary: Mapping[str, Any], cfg: EvalConfig, sources: Mapping[str, Any]) -> None:
    """Write the Markdown report of a census evaluation."""
    def rate(block: Mapping[str, Any], label: str) -> list[Any]:
        return [label, block["n"], block["n_agree"], block["rate"]]

    split = summary["split"]
    lines = [
        f"# Census evaluation ({split} split)",
        "",
        f"**Split: `{split}`: {summary.get('split_meaning') or SPLIT_MEANINGS.get(split, 'unknown split')}.** "
        "Only the papers of this split were scored; census entries of other papers were discarded by their PDF name alone.",
        "",
        f"Software: chromfig {__version__}. Pipeline output: `{sources['pipeline_out']}`. Census: `{sources['census_files']}`.",
        "",
        "The census is a visual reading by a model and only partly cross-checked. "
        "Reference values are evidence, not ground truth. Figures not found or not matched count as failures. "
        "Rates marked lenient are the ones reported before 2026-11-10; read them with the strict rate beside them.",
        "",
        "## Agreement rates",
        "",
    ]
    ticks = summary["tick_labels_intended"]
    lines += _md_table(
        ["quantity", "n", "agreeing", "rate"],
        [
            ["figures located", summary["n_figures"], summary["n_figures_found"], summary["figure_found_rate"]],
            rate(summary["panel_count"], "panel count per figure"),
            rate(summary["classification"], "panel classification"),
            rate(summary["series_count"]["chromatogram"], "data series per panel, chromatograms"),
            rate(summary["series_count"]["critical_diagram"], "data series per panel, critical diagrams"),
            rate(summary["series_count"]["all"], "data series per panel, all classes"),
            rate(ticks, "tick labels recovered, intended value (recall)"),
            ["tick values used in the fit that are printed labels (precision)", ticks["n_used_found"], ticks["n_used_matched"], ticks["precision"]],
            rate(summary["tick_labels_any_reading"], "tick labels recovered, any reading of the label (lenient)"),
            rate(summary["axis_titles_parts_exact"], "axis titles: quantity, unit, multiplier and log all exact"),
            rate(summary["axis_title_quantity"], "axis titles: quantity exact"),
            rate(summary["axis_title_unit"], "axis titles: unit exact"),
            rate(summary["axis_title_multiplier"], "axis titles: multiplier with its sign exact"),
            rate(summary["axis_titles_text_close"], f"axis titles: text similarity >= {cfg.title_agreement:g} (lenient)"),
            rate(summary["axis_scales"], "axis scales agree"),
        ],
    )
    exported = summary.get("exported_figures") or {}
    if exported:
        lines += ["", f"Exported figures: {exported['n']}, of which {exported['n_unmatched']} matched no census figure "
                  "(the census may not list every figure, so this is an upper bound on extra figures)."]
    lines += [
        "",
        "Tick precision counts values the calibration relied on that match no printed label of the census axis; "
        "a census that lists only some labels lowers it. Positions of ticks are not checked: the census has none.",
    ]
    lines += ["", "## Classification confusion (rows: census class, columns: predicted)", ""]
    columns = summary["classification"]["columns"]
    lines += _md_table(["census \\ predicted", *columns], [[row, *[counts[c] for c in columns]] for row, counts in summary["classification"]["confusion"].items()])
    factors = ", ".join(f"{f:g}" for f in cfg.reference_falsify_factors)
    lines += [
        "",
        "## Reference values (printed in the same paper)",
        "",
        "Nearest coordinate of any series (lenient): each printed value is compared with the nearest marker, apex or trough of "
        "any series on that axis. With many candidates this agrees by chance. The chance rate is the same procedure applied to "
        f"the printed values multiplied by {factors}; a hit rate is evidence of accuracy only as far as it exceeds its chance rate. "
        "% of value is relative to the printed value; % of span is the same miss relative to the found axis span "
        "(decades on a log axis).",
        "",
    ]
    lines += _md_table(
        [
            "correspondence", "values", "compared", "not compared", "median %diff", "p90 %diff",
            f"within {cfg.reference_pct_value_tol:g}% of value", "chance rate",
            "with span", "median %span", f"within {cfg.reference_pct_span_tol:g}% of span", "chance rate (span)",
            "worst %diff", "worst value", "reasons not compared",
        ],
        [
            [
                level, b["n_values"], b["n_compared"], b["n_not_compared"], b["median_pct_diff"], b["p90_pct_diff"],
                b["n_within_pct_value"], b["chance_within_pct_value"], b["n_with_span"], b["median_pct_span_diff"],
                b["n_within_pct_span"], b["chance_within_pct_span"], b["worst_pct_diff"], b["worst_ref"], str(b["not_compared"]),
            ]
            for level, b in summary["reference_values"].items()
        ],
    )
    log_rows = [(level, b) for level, b in summary["reference_values"].items() if b.get("n_with_span_log")]
    lines += [
        "",
        f"On a log axis the span tolerance is a factor on the value, not {cfg.reference_pct_span_tol:g} % of it: "
        f"{cfg.reference_pct_span_tol:g} % of a span of D decades is {cfg.reference_pct_span_tol / 100.0:g} * D decades, "
        f"so over four decades a value within it may be off by about "
        f"{100.0 * (10.0 ** (cfg.reference_pct_span_tol / 100.0 * 4.0) - 1.0):.0f} % of the value. "
        "The same holds on a linear axis of a log10 quantity (such as log M), whose span is in decades too. "
        "Each row gives the tolerance on its axis in decades (`pct_span_tol_decades`) and in percent of the value "
        "(`pct_span_tol_pct_value`); read the % of value columns for accuracy on such axes.",
        "",
    ]
    if log_rows:
        lines += _md_table(
            ["correspondence", "values with span in decades (log axis or log quantity)", f"within {cfg.reference_pct_span_tol:g}% of span", "that tolerance as % of value, median", "max"],
            [[level, b["n_with_span_log"], b["n_within_pct_span_log"], b["pct_span_tol_pct_value_log_median"], b["pct_span_tol_pct_value_log_max"]] for level, b in log_rows],
        )
    lines += [
        "",
        "Named series: only values whose census series name equals the legend label of exactly one found series "
        "(case and spacing ignored) are compared, with that series' coordinates only.",
        "",
    ]
    lines += _md_table(
        [
            "correspondence", "series named / identified", "compared", f"within {cfg.reference_pct_value_tol:g}% of value", "chance rate",
            f"within {cfg.reference_pct_span_tol:g}% of span", "chance rate (span)",
        ],
        [
            [
                level, str(b["named_status"]), b["n_named_compared"], b["named_n_within_pct_value"], b["named_chance_within_pct_value"],
                b["named_n_within_pct_span"], b["named_chance_within_pct_span"],
            ]
            for level, b in summary["reference_values"].items()
        ],
    )
    lines += ["", "## Evaluation settings", ""] + _config_lines(cfg) + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def load_census_split(census_files: Sequence[PathLike], split_file: PathLike, split: str) -> list[dict[str, Any]]:
    """Census entries of one split; entries of other PDFs are discarded by their ``pdf`` key alone.

    ``split`` must be one of ``CENSUS_SPLITS`` and defined in the split file. A PDF listed in
    two splits is an error, so that no measurement can mix them.
    """
    if split not in CENSUS_SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {', '.join(CENSUS_SPLITS)}")
    assignment = json.loads(Path(split_file).read_text(encoding="utf-8"))
    if split not in assignment:
        raise ValueError(f"split {split!r} is not defined in {split_file}")
    owners: dict[str, list[str]] = {}
    for name in CENSUS_SPLITS:
        for pdf in assignment.get(name) or []:
            owners.setdefault(str(pdf), []).append(name)
    mixed = {pdf: names for pdf, names in owners.items() if len(names) > 1}
    if mixed:
        raise ValueError(f"PDFs listed in more than one split of {split_file}: {sorted(mixed)}")
    wanted = set(assignment[split])
    entries: list[dict[str, Any]] = []
    for path in census_files:
        entries.extend(e for e in json.loads(Path(path).read_text(encoding="utf-8")) if e.get("pdf") in wanted)
    return sorted(entries, key=lambda e: e["pdf"])


def evaluate_census(
    pipeline_out: PathLike,
    census_files: Sequence[PathLike],
    split_file: PathLike,
    split: str = "dev",
    *,
    pdf_dirs: Optional[Sequence[PathLike]] = None,
    pipeline_config: Any = None,
    workers: int = 1,
    report_dir: Optional[PathLike] = None,
    cfg: Optional[EvalConfig] = None,
) -> dict[str, Any]:
    """Compare exported outputs with the census of one split; write ``census_results.csv`` and ``census_report.md``.

    ``pdf_dirs`` are searched for the PDFs of the split, on which the real pipeline is run
    first, into ``pipeline_out``. Hold-out PDFs are read only when ``split`` names them.
    """
    out = Path(pipeline_out)
    cfg = cfg or EvalConfig()
    entries = load_census_split(census_files, split_file, split)
    run_errors: dict[str, str] = {}
    if pdf_dirs is not None:
        paths = []
        for entry in entries:
            located = [Path(d) / entry["pdf"] for d in pdf_dirs if (Path(d) / entry["pdf"]).is_file()]
            if located:
                paths.append(located[0])
            else:
                run_errors[Path(entry["pdf"]).stem] = "PDF not found in the given folders"
        run_errors.update(run_pipeline(paths, out, pipeline_config, workers))
        for stem, error in sorted(run_errors.items()):
            logger.warning("%s: %s", stem, error)
    rows: list[dict[str, Any]] = []
    n_exported = n_unmatched = 0
    for entry in entries:
        pdf_stem = Path(entry["pdf"]).stem
        output_dir = _find_output_dir(out, pdf_stem)
        figures = read_exported_figures(output_dir) if output_dir is not None else []
        entry_rows: list[dict[str, Any]] = []
        for census_figure in entry.get("figures") or []:
            entry_rows.extend(_evaluate_census_figure(entry, census_figure, figures, cfg))
        matched = {r.get("found_figure_key") for r in entry_rows if r["level"] == "figure"}
        n_exported += len(figures)
        n_unmatched += sum(1 for f in figures if f.key not in matched)
        rows.extend(entry_rows)
    summary = _census_summary(rows, split, entries, cfg)
    summary["exported_figures"] = {"n": n_exported, "n_unmatched": n_unmatched}
    report = Path(report_dir) if report_dir is not None else out
    report.mkdir(parents=True, exist_ok=True)
    sources = {"pipeline_out": str(out), "census_files": [str(Path(p).name) for p in census_files]}
    _write_rows(report / "census_results.csv", _CENSUS_COLUMNS, rows)
    _write_census_report(report / "census_report.md", summary, cfg, sources)
    summary.update(rows=rows, run_errors=run_errors, results_csv=str(report / "census_results.csv"), report_md=str(report / "census_report.md"))
    return summary


def _gold_census_files(gold: Path) -> list[Path]:
    return sorted((p for p in gold.iterdir() if p.name.startswith("census_") and p.suffix == ".json"), key=lambda p: p.name)


# File in a census run folder that records which split the run was made for (read by rescore_census).
CENSUS_RUN_RECORD = "census_run.json"


def _write_census_run_record(root: Path, split: str) -> None:
    """Record the split of a new census run in its folder, before anything runs."""
    root.mkdir(parents=True, exist_ok=True)
    record = {"split": split, "chromfig_version": __version__}
    (root / CENSUS_RUN_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _check_census_run_split(root: Path, split: str) -> Optional[str]:
    """The split recorded in a saved census run, after checking it is ``split``.

    Raises ``ValueError`` when the record names another split, or cannot be read (so that
    nothing is scored against a census its outputs were not made for). Returns None, after a
    warning, for an older run that has no record: its split cannot be checked.
    """
    path = root / CENSUS_RUN_RECORD
    if not path.is_file():
        logger.warning(
            "%s has no %s (a run made before the split was recorded): the split it was made for could not be checked "
            "against --split %s",
            root, CENSUS_RUN_RECORD, split,
        )
        return None
    try:
        recorded = json.loads(path.read_text(encoding="utf-8")).get("split")
    except (OSError, ValueError, AttributeError) as error:
        raise ValueError(f"{path} could not be read ({type(error).__name__}: {error}); the split of the run cannot be checked") from error
    if recorded not in CENSUS_SPLITS:  # no split named (or not one this version knows): nothing to compare, no advice to give
        raise ValueError(f"{path} names no known census split ({recorded!r}); the split of the run cannot be checked")
    if recorded != split:
        raise ValueError(
            f"the saved census run {root} was made for the split {recorded!r}, not {split!r}; "
            f"re-score it with --split {recorded}"
        )
    return recorded


def run_census(out_dir: PathLike, split: str = "dev", *, pipeline_config: Any = None, workers: int = 1, cfg: Optional[EvalConfig] = None) -> dict[str, Any]:
    """Run the real pipeline on the PDFs of a census split and score the outputs against the census.

    The split is recorded in ``<out_dir>/census_run.json`` (``CENSUS_RUN_RECORD``), so that a
    later ``rescore_census`` can refuse another split.
    """
    _require_configured_engine(pipeline_config)  # before running anything
    if split not in CENSUS_SPLITS:  # before the record is written
        raise ValueError(f"unknown split {split!r}; expected one of {', '.join(CENSUS_SPLITS)}")
    root = Path(out_dir)
    gold = default_gold_dir()
    _write_census_run_record(root, split)
    return evaluate_census(root / "pipeline", _gold_census_files(gold), gold / "split.json", split, pdf_dirs=default_pdf_dirs(), pipeline_config=pipeline_config, workers=workers, report_dir=root, cfg=cfg)


def rescore_census(run_dir: PathLike, split: str, report_dir: PathLike, cfg: Optional[EvalConfig] = None) -> dict[str, Any]:
    """Score the saved outputs of an earlier ``run_census`` folder again, without running anything.

    Reads ``<run_dir>/pipeline`` and the census of ``split`` in the gold folder, and writes the
    reports to ``report_dir``, which must differ from ``run_dir`` so that the saved reports are kept.
    Raises ``ValueError`` when the run recorded another split (``CENSUS_RUN_RECORD``); a run
    without a record is scored after a warning that its split could not be checked
    (``split_checked`` in the returned summary says which).
    """
    root, report = Path(run_dir), Path(report_dir)
    if report.resolve() == root.resolve():
        raise ValueError("report_dir must differ from run_dir: the saved reports of the run are kept")
    checked = _check_census_run_split(root, split) is not None
    gold = default_gold_dir()
    summary = evaluate_census(root / "pipeline", _gold_census_files(gold), gold / "split.json", split, report_dir=report, cfg=cfg)
    summary["split_checked"] = checked
    return summary


# ---------------------------------------------------------------------------
# Vector route against raster route on the same figure
# ---------------------------------------------------------------------------

_VECTOR_RASTER_COLUMNS = (
    "pdf", "figure_key", "panel", "group", "vector_series", "raster_series", "matched", "reason", "notes", "y_space",
    "n_grid_points", "coverage", "curve_hit_fraction", "curve_precision", "rmse_y", "mae_y", "max_y", "rmse_pct_span", "mae_pct_span", "max_pct_span",
    "rmse_pct_value", "mae_pct_value", "max_pct_value",
    "marker_true", "marker_found", "marker_matched", "marker_recall", "marker_precision",
    "marker_x_err_median", "marker_x_err_max", "marker_y_err_median", "marker_y_err_max",
    "marker_pos_err_pct_span_median", "marker_pos_err_pct_span_max", "marker_y_err_pct_value_median", "marker_y_err_pct_value_max",
    "errbar_n_true", "errbar_n_found", "errbar_end_err_pct_span_median", "errbar_end_err_pct_span_max",
    "errbar_n_scored", "errbar_hidden_ends_unreported", "errbar_hidden_ends_reported", "errbar_invented_ends",
)


def _route_trace(series: Any) -> Trace:
    return Trace(
        key=series.series_id,
        series_type=series.series_type,
        role=series.y_axis_role,
        x=np.asarray(series.x, dtype=float),
        y=np.asarray(series.y, dtype=float),
        x_px=np.asarray(series.u, dtype=float),
        relative=series_is_relative(series),
        vector=series.extraction == "vector",
        breaks=_point_breaks(series.point_flags),
    )


def _route_scales(panel: Any, raster: Any) -> PanelScales:
    """Working spaces of a panel from its axis calibrations, as measured on the shared axis reading."""
    x0, y0, x1, y1 = panel.plot_rect
    x_cal = panel.axis("x").calibration

    def axis_map(calibration: Any, a: float, b: float) -> AxisMap:
        if calibration is None:
            return AxisMap("fraction", 0.0, 1.0)
        return AxisMap("log10" if calibration.scale == "log10" else "data", float(calibration.px_to_value(a)), float(calibration.px_to_value(b)))

    y = {}
    for role in ("primary", "secondary"):
        axis = panel.axis("y", role)
        if axis is not None:
            y[role] = axis_map(axis.calibration, y1, y0)
    y.setdefault("primary", AxisMap("fraction", 0.0, 1.0))
    return PanelScales(axis_map(x_cal, x0, x1), y, abs(x1 - x0) / raster.scale, abs(y1 - y0) / raster.scale)


def compare_routes(vector: Sequence[Trace], raster: Sequence[Trace], scales: PanelScales, cfg: Optional[EvalConfig] = None) -> list[dict[str, Any]]:
    """Agreement between the two series extractions of one panel, with the vector result as the reference."""
    cfg = cfg or EvalConfig()
    pairs, missed, extra = _pair_traces(vector, raster, scales, cfg)
    rows: list[dict[str, Any]] = []
    for vec, ras in pairs:
        compare = _compare_curve_pair if vec.kind == "curve" else _compare_marker_pair
        rows.append({"group": vec.kind, "vector_series": vec.key, "raster_series": ras.key, **compare(vec, ras, scales, cfg)})
    rows.extend({"group": t.kind, "vector_series": t.key, "matched": False, "reason": "no raster-route counterpart"} for t in missed)
    rows.extend({"group": t.kind, "raster_series": t.key, "matched": False, "reason": "no vector-route counterpart"} for t in extra)
    return rows


def _route_figure(doc: Any, cand: Any, pipeline_cfg: Any, engine: Any, cfg: EvalConfig) -> tuple[list[dict[str, Any]], list[str]]:
    """Digitize one vector figure by both routes and compare panel by panel."""
    from ..axes import detect_panels, has_axis_structure
    from ..classify import classify_figure
    from ..figures import pdf_tokens_for_figure, render_figure
    from ..pipeline import apply_calibration
    from ..raster_series import extract_raster_series
    from ..vector_series import assess_vector_route, collect_vector_paths, extract_vector_series

    raster = render_figure(doc, cand, pipeline_cfg.figures)
    if not has_axis_structure(raster, pipeline_cfg.axes):
        return [], [f"{cand.figure_key}: no axis structure"]
    tokens = pdf_tokens_for_figure(doc, cand, raster) + (engine.figure_tokens(raster.rgb) if engine is not None else [])
    panels = detect_panels(raster, tokens, pipeline_cfg.axes, engine)
    if not panels:
        return [], [f"{cand.figure_key}: no plot axes found"]
    classify_figure(panels, cand, pipeline_cfg.classify)
    paths = collect_vector_paths(doc[cand.page_number - 1], cand, raster, pipeline_cfg.vector)
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for panel in panels:
        label = f"{cand.figure_key}/{panel.panel_id}"
        if any(flag.code == "unsupported_plot_type" for flag in panel.flags):
            skipped.append(f"{label}: unsupported plot type")
            continue
        if panel.axis("x") is None or panel.axis("x").calibration is None:
            skipped.append(f"{label}: x axis not calibrated")
            continue
        exclude = [other.bbox for other in panels if other.inset_of == panel.panel_id]
        if not paths or not assess_vector_route(paths, raster, panel, pipeline_cfg.vector, exclude).suitable:
            skipped.append(f"{label}: vector route not suitable")
            continue
        vector_panel, raster_panel = copy.deepcopy(panel), copy.deepcopy(panel)
        vector_series = extract_vector_series(paths, raster, vector_panel, pipeline_cfg.vector, tokens, exclude)
        raster_series = extract_raster_series(raster, raster_panel, tokens, pipeline_cfg.raster, exclude)
        apply_calibration(vector_series, vector_panel)
        apply_calibration(raster_series, raster_panel)
        vector_traces = [_route_trace(s) for s in vector_series if s.x is not None and s.y is not None]
        raster_traces = [_route_trace(s) for s in raster_series if s.x is not None and s.y is not None]
        for row in compare_routes(vector_traces, raster_traces, _route_scales(panel, raster), cfg):
            rows.append({"figure_key": cand.figure_key, "panel": panel.panel_id, **row})
    return rows, skipped


def evaluate_vector_vs_raster(
    pdf_path: PathLike,
    *,
    pages: Optional[Sequence[int]] = None,
    figure: Optional[str] = None,
    pipeline_config: Any = None,
    ocr: Any = None,
    out_dir: Optional[PathLike] = None,
    cfg: Optional[EvalConfig] = None,
) -> dict[str, Any]:
    """Digitize vector figures of a PDF by both series routes and report the agreement in data units.

    Both routes share one axis reading, so the difference comes from series extraction
    alone. Rows give RMSE, MAE and maximum error in working units with the vector result as
    the reference. Writes ``vector_vs_raster_results.csv`` when ``out_dir`` is given.
    """
    from ..config import PipelineConfig
    from ..figures import locate_figures
    from ..pdfio import open_pdf
    from ..textread import make_reader
    from ..pipeline import figure_matches

    cfg = cfg or EvalConfig()
    pipeline_cfg = pipeline_config or PipelineConfig()
    pdf = Path(pdf_path)
    doc = open_pdf(pdf)
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    n_figures = 0
    try:
        engine = ocr if ocr is not None else make_reader(pipeline_cfg)
        engine = engine if engine is not None and getattr(engine, "available", False) else None
        candidates = locate_figures(doc, pdf, pipeline_cfg.figures, engine)
        for cand in candidates:
            if cand.storage != "vector" or cand.is_scheme:
                continue
            if pages is not None and cand.page_number not in pages:
                continue
            if figure is not None and not figure_matches(figure, cand):
                continue
            n_figures += 1
            figure_rows, figure_skipped = _route_figure(doc, cand, pipeline_cfg, engine, cfg)
            rows.extend(figure_rows)
            skipped.extend(figure_skipped)
    finally:
        doc.close()
    for row in rows:
        row["pdf"] = pdf.name
    curves = [r for r in rows if r.get("group") == "curve" and r.get("matched")]
    markers = [r for r in rows if r.get("group") == "marker" and r.get("matched")]
    summary = {
        "n_figures": n_figures,
        "n_series_compared": len(curves) + len(markers),
        "n_series_unmatched": sum(1 for r in rows if not r.get("matched")),
        "curve_rmse_pct_span_median": float(np.median([r["rmse_pct_span"] for r in curves])) if curves else None,
        "curve_rmse_pct_span_worst": float(max(r["rmse_pct_span"] for r in curves)) if curves else None,
        "marker_recall_mean": float(np.mean([r["marker_recall"] for r in markers])) if markers else None,
    }
    result = {"pdf": pdf.name, "rows": rows, "skipped": skipped, "summary": summary}
    if out_dir is not None:
        target = Path(out_dir) / "vector_vs_raster_results.csv"
        _write_rows(target, _VECTOR_RASTER_COLUMNS, rows)
        result["results_csv"] = str(target)
    return result
