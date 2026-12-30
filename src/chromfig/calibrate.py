"""Robust calibration of one axis from tick positions and printed labels.

Two models are tried, both fitted in pixel space because the printed label is
exact and the pixel position carries the measurement error:

    linear:  px = alpha * value + beta
    log10:   px = alpha * log10(value) + beta

The search is deterministic: every pair of readings of two labelled ticks defines
a candidate, and the candidate with the largest consensus wins after least-squares
refinement. Tick alternatives (for example ``104`` / ``10^4``) are explored as extra
readings; the closest reading of each tick is used, the main one on a tie. An
alternative that differs from the main reading by a minor digit (2006 for 2000) is
ignored, so that it can never replace a good reading on the strength of a sub-pixel
difference.

The scale is chosen by inlier count, then residual, then extra evidence: unlabelled
ticks on the log lattice ``p0 + D * log10(m * 10**k)``, evenly spaced unlabelled
ticks, and labels that are powers of ten. An undecided choice is flagged, not hidden.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
from dataclasses import dataclass

import numpy as np

from .flags import make_flag
from .models import AxisCalibration, QualityFlag, Tick

logger = logging.getLogger(__name__)

_LOG_MANTISSAS = np.log10(np.arange(1.0, 10.0))
_LATTICE_GRID = np.append(_LOG_MANTISSAS, 1.0)  # the 1.0 is m = 1 of the next decade
_MIN_LATTICE_GAP = math.log10(10.0 / 9.0)  # 9 to 10, the narrowest gap in a decade
_NUMERIC_EPS = 1e-9


@dataclass
class CalibConfig:
    """Thresholds for axis calibration. Lengths are figure pixels unless noted."""

    # Inlier band of a labelled tick: max(floor, axis fraction), capped by a fraction
    # of the smallest labelled gap so that dense labels stay separable.
    inlier_tol_px: float = 1.5
    inlier_tol_axis_frac: float = 0.004
    inlier_tol_gap_frac: float = 0.25
    # Label centres are coarser position estimates than tick ink.
    label_center_tol_factor: float = 3.0
    max_refits: int = 8

    # With three or more labels, a fit must explain at least this fraction of them
    # (and never fewer than three, since any two labels fit exactly).
    min_inlier_fraction: float = 0.65
    # Neighbouring rejected labels whose step matches the fitted slope within this
    # fraction, after a backwards jump, are a restarted (broken) axis.
    broken_axis_slope_tol: float = 0.03
    # Inlier ticks must span this fraction of the axis; tighter clusters extrapolate badly.
    min_span_axis_frac: float = 0.02
    # A log10 fit spanning less than this value ratio cannot be told from a linear
    # fit (labels 104, 105, 106 fit log10 to under 1 px) and only counts if linear fails.
    min_log_ratio: float = 1.5

    # Residual comparison between scales: one must be this many times smaller, and
    # the larger one must exceed this fraction of the inlier band (the noise floor).
    rms_win_factor: float = 2.0
    rms_floor_tol_frac: float = 0.35
    # RMS of errors uniform in +-tol is 0.577 tol; above that the band is not concentrated.
    residual_high_rms_tol_frac: float = 0.6
    # OCR confidence (0-100) below which a used label is reported.
    low_label_conf: float = 60.0
    # An alternative this close to the main reading (fraction of it) is a minor digit misread; it is ignored.
    alternative_min_relative_gap: float = 0.02

    # Arithmetic-progression test for tick positions. Position noise does not grow
    # with the axis, so the band is the tick floor, capped at a fraction of the step.
    spacing_min_ticks: int = 3
    spacing_tol_px: float = 1.5
    spacing_tol_step_frac: float = 0.15
    spacing_min_step_px: float = 4.0
    spacing_min_fraction: float = 0.9
    spacing_min_unit_gap_fraction: float = 0.6
    # Subdivisions of a labelled interval needed before even spacing argues for linear;
    # one or two subdivisions also occur on log axes (decades, half decades).
    linear_min_subdivisions: int = 3

    # Log-lattice residual band: max(floor, decade fraction), capped absolutely and by
    # a fraction of the narrowest lattice gap so tick assignment stays unambiguous.
    lattice_tol_px: float = 1.5
    lattice_tol_decade_frac: float = 0.005
    lattice_tol_max_px: float = 6.0
    lattice_tol_gap_frac: float = 0.25
    lattice_max_rms_tol_frac: float = 0.6
    lattice_min_decade_px: float = 50.0
    lattice_max_span_factor: float = 4.0  # longest decade as a multiple of the tick span
    lattice_decade_search: int = 8  # decades searched either side of the anchor
    lattice_refine_max_change: float = 0.03  # refinement may move D by this fraction

    # Lattice evidence for a scale already fixed by labels.
    lattice_evidence_min_ticks: int = 3
    lattice_evidence_min_mantissas: int = 2
    lattice_evidence_min_fraction: float = 0.8

    # Single-label lattice calibration, where D itself is searched.
    lattice_single_min_ticks: int = 6
    lattice_single_min_mantissas: int = 4
    lattice_single_min_fraction: float = 0.85
    lattice_single_min_coverage: float = 0.5
    lattice_candidate_clusters: int = 12
    # A labelled tick may sit this many lattice bands from its value (anchor noise).
    lattice_label_tol_factor: float = 2.0


@dataclass
class LatticeCheck:
    """Result of comparing tick positions with a log lattice.

    ``p0`` is the position of a decade tick and ``decade_px`` the signed decade
    length D. ``decades`` holds log10(m * 10^k) of the nearest lattice point for
    each input position, in the input order, measured from ``p0``.
    """

    p0: float
    decade_px: float
    n_ticks: int
    n_on_lattice: int
    rms_px: float
    max_abs_px: float
    coverage: float
    n_mantissas: int
    evenly_spaced: bool
    accepted: bool
    decades: np.ndarray
    residuals_px: np.ndarray
    on_lattice: np.ndarray


@dataclass
class _Label:
    index: int  # position in the caller's tick list
    pos: float
    readings: list[float]  # main reading first, then alternatives


@dataclass
class _ReadingTable:
    owner: np.ndarray  # label number of each reading, ordered by label then preference
    reading: np.ndarray  # index into the label's readings
    coord: np.ndarray  # value (linear) or log10(value)
    pos: np.ndarray  # pixel position of the reading's tick
    is_alternative: np.ndarray
    n_labels: int


@dataclass
class _Fit:
    scale: str
    alpha: float  # pixels per model unit
    beta: float  # pixel position at model coordinate zero
    selected: list[int]  # per label, the chosen reading index or -1
    n_inliers: int
    n_forced_alternatives: int  # labels whose main reading is not an inlier of this fit
    rms_px: float
    max_abs_px: float
    spans_log_ratio: bool = True  # False for a log10 fit too narrow to tell from linear
    mixes_formats: bool = False  # some labels use forced alternatives, others keep main despite having alternatives

    @property
    def rank(self) -> tuple[int, bool, bool, int, float]:
        return (self.n_inliers, self.spans_log_ratio, not self.mixes_formats, -self.n_forced_alternatives, -self.rms_px)

    @property
    def slope(self) -> float:
        return 1.0 / self.alpha

    @property
    def intercept(self) -> float:
        return -self.beta / self.alpha


@dataclass
class _LatticeSolution:
    check: LatticeCheck
    tick_indices: list[int]  # caller's tick index of each row of the check
    anchor: _Label
    anchor_value: float


@dataclass
class _Evidence:
    lattice: LatticeCheck | None = None
    lattice_supports_log: bool = False
    spacing_supports_linear: bool = False
    powers_of_ten: bool = False
    decade_ratio: bool = False


@dataclass
class _Choice:
    fit: _Fit | None = None
    alternative_scale: str | None = None
    ambiguous: bool = False
    lattice: LatticeCheck | None = None
    solution: _LatticeSolution | None = None
    conflict: bool = False
    note: str = ""


# ---------------------------------------------------------------------------
# Spacing and lattice tests
# ---------------------------------------------------------------------------


def _line_fit(t: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Least squares p = alpha * t + beta, centred for numerical stability."""
    t_mean, p_mean = float(t.mean()), float(p.mean())
    centred = t - t_mean
    denominator = float(np.dot(centred, centred))
    if denominator == 0.0:
        return math.nan, math.nan
    alpha = float(np.dot(centred, p - p_mean)) / denominator
    return alpha, p_mean - alpha * t_mean


def _distinct_sorted(positions: np.ndarray, min_separation: float) -> np.ndarray:
    """Sorted positions with near-duplicates (same tick seen twice) removed."""
    ordered = np.sort(positions[np.isfinite(positions)])
    if ordered.size < 2:
        return ordered
    keep = np.append(True, np.diff(ordered) > min_separation)
    return ordered[keep]


def evenly_spaced_step(positions: np.ndarray, cfg: CalibConfig | None = None) -> float | None:
    """Return the step of an arithmetic progression explaining the positions, or None.

    Missing ticks are allowed: a gap may span several steps, but most gaps must
    be single steps. Steps too small to resolve (``spacing_min_step_px``) are not
    reported, and the residual band is capped at a fraction of the step so that a
    log lattice with a short decade cannot pass as a fine progression.
    """
    cfg = cfg or CalibConfig()
    x = _distinct_sorted(np.asarray(positions, dtype=float), 0.5 * cfg.spacing_tol_px)
    if x.size < cfg.spacing_min_ticks:
        return None
    gaps = np.diff(x)
    for step in np.unique(np.round(gaps, 3))[::-1]:
        if step < cfg.spacing_min_step_px:
            break
        counts = np.rint(gaps / step)
        if np.any(counts < 1):
            continue
        index = np.concatenate(([0.0], np.cumsum(counts)))
        alpha, beta = _line_fit(index, x)
        band = min(cfg.spacing_tol_px, cfg.spacing_tol_step_frac * abs(alpha))
        good = np.abs(x - (alpha * index + beta)) <= band
        if good.mean() >= cfg.spacing_min_fraction and (counts == 1).mean() >= cfg.spacing_min_unit_gap_fraction:
            return abs(alpha)
    return None


def _lattice_tol(decade_px: float | np.ndarray, cfg: CalibConfig) -> float | np.ndarray:
    """Residual band for a lattice with decade length ``decade_px`` (scalar or array)."""
    size = np.abs(decade_px)
    band = np.maximum(cfg.lattice_tol_px, cfg.lattice_tol_decade_frac * size)
    band = np.minimum(band, cfg.lattice_tol_max_px)
    return np.minimum(band, cfg.lattice_tol_gap_frac * _MIN_LATTICE_GAP * size)


def _snap_to_grid(fraction: np.ndarray) -> np.ndarray:
    """Nearest lattice value for decade fractions in [0, 1); ties go to the lower value."""
    right = np.clip(np.searchsorted(_LATTICE_GRID, fraction), 1, _LATTICE_GRID.size - 1)
    left = right - 1
    use_left = fraction - _LATTICE_GRID[left] <= _LATTICE_GRID[right] - fraction
    return np.where(use_left, _LATTICE_GRID[left], _LATTICE_GRID[right])


def _nearest_lattice(x: np.ndarray, p0: float, decade_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the lattice coordinate (decades from p0) and pixel residual per position."""
    u = (x - p0) / decade_px
    whole = np.floor(u)
    decades = whole + _snap_to_grid(u - whole)
    return decades, x - (p0 + decade_px * decades)


def _mantissas_of(decades: np.ndarray) -> np.ndarray:
    """Integer mantissa 1..9 of each lattice coordinate."""
    fraction = decades - np.floor(decades + _NUMERIC_EPS)
    return np.rint(np.power(10.0, fraction)).astype(int)


def _coverage(decades: np.ndarray) -> float:
    """Fraction of the lattice points between the extreme observed ones that were observed."""
    lo, hi = float(decades.min()), float(decades.max())
    start, stop = math.floor(lo + _NUMERIC_EPS), math.ceil(hi - _NUMERIC_EPS)
    full = np.concatenate([k + _LOG_MANTISSAS for k in range(start, stop + 1)])
    expected = int(np.count_nonzero((full >= lo - _NUMERIC_EPS) & (full <= hi + _NUMERIC_EPS)))
    observed = np.unique(np.round(decades, 6)).size
    return min(1.0, observed / max(expected, 1))


def check_log_lattice(
    positions: np.ndarray,
    p0: float,
    decade_px: float,
    cfg: CalibConfig | None = None,
    strict: bool = False,
) -> LatticeCheck:
    """Test tick positions against the lattice p0 + D * log10(m * 10**k), p0 and D given.

    ``strict`` applies the thresholds for single-label calibration, where the lattice
    is the only evidence for the axis, instead of those for a scale fixed by labels.
    Evenly spaced positions are never accepted, whatever their fit to the lattice.
    """
    cfg = cfg or CalibConfig()
    x = np.asarray(positions, dtype=float)
    if x.size == 0 or not math.isfinite(decade_px) or decade_px == 0.0:
        empty = np.zeros(0)
        return LatticeCheck(float(p0), float(decade_px), 0, 0, math.inf, math.inf, 0.0, 0, False, False, empty, empty, empty.astype(bool))
    tol = float(_lattice_tol(decade_px, cfg))
    decades, residuals = _nearest_lattice(x, float(p0), float(decade_px))
    on_lattice = np.abs(residuals) <= tol
    n_on = int(on_lattice.sum())
    rms = float(np.sqrt(np.mean(residuals[on_lattice] ** 2))) if n_on else math.inf
    max_abs = float(np.abs(residuals[on_lattice]).max()) if n_on else math.inf
    coverage = _coverage(decades[on_lattice]) if n_on else 0.0
    mantissas = {int(m) for m in _mantissas_of(decades[on_lattice])} - {1}
    evenly_spaced = evenly_spaced_step(x, cfg) is not None
    result = LatticeCheck(
        float(p0), float(decade_px), int(x.size), n_on, rms, max_abs, coverage, len(mantissas),
        evenly_spaced, False, decades, residuals, on_lattice,
    )
    result.accepted = _lattice_acceptable(result, cfg, strict)
    return result


def _lattice_acceptable(result: LatticeCheck, cfg: CalibConfig, strict: bool) -> bool:
    """Apply the acceptance thresholds to a finished lattice comparison."""
    if result.evenly_spaced or result.n_on_lattice == 0:
        return False
    if result.rms_px > cfg.lattice_max_rms_tol_frac * float(_lattice_tol(result.decade_px, cfg)):
        return False
    fraction = result.n_on_lattice / result.n_ticks
    if strict:
        return (
            result.n_on_lattice >= cfg.lattice_single_min_ticks
            and result.n_mantissas >= cfg.lattice_single_min_mantissas
            and fraction >= cfg.lattice_single_min_fraction
            and result.coverage >= cfg.lattice_single_min_coverage
        )
    return (
        result.n_on_lattice >= cfg.lattice_evidence_min_ticks
        and result.n_mantissas >= cfg.lattice_evidence_min_mantissas
        and fraction >= cfg.lattice_evidence_min_fraction
    )


def _refine_lattice(x: np.ndarray, p0: float, decade_px: float, cfg: CalibConfig) -> tuple[float, float]:
    """Re-estimate p0 and D by least squares on the ticks currently on the lattice."""
    for _ in range(cfg.max_refits):
        decades, residuals = _nearest_lattice(x, p0, decade_px)
        on = np.abs(residuals) <= _lattice_tol(decade_px, cfg)
        if on.sum() < 2:
            break
        new_decade, new_p0 = _line_fit(decades[on], x[on])
        if not math.isfinite(new_decade) or new_decade == 0.0:
            break
        converged = new_decade == decade_px and new_p0 == p0
        p0, decade_px = new_p0, new_decade
        if converged:
            break
    return p0, decade_px


def _lattice_mantissa(value: float) -> int | None:
    """Integer mantissa 1..9 of a value, or None when it is not on the lattice."""
    if value <= 0.0 or not math.isfinite(value):
        return None
    exponent = math.floor(math.log10(value) + _NUMERIC_EPS)
    mantissa = value / 10.0**exponent
    rounded = round(mantissa)
    if abs(mantissa - rounded) > 1e-6 * mantissa or not 1 <= rounded <= 9:
        return None
    return rounded


def estimate_decade_length(
    positions: np.ndarray,
    anchor_pos: float,
    anchor_value: float,
    cfg: CalibConfig | None = None,
) -> LatticeCheck | None:
    """Search for the signed decade length D that puts the ticks on a lattice through a label.

    The anchor is the labelled tick at ``anchor_pos`` with printed value ``anchor_value``.
    In the result, ``p0`` is the position of the value 1 (log10 value 0), so ``decades``
    are absolute log10 values. Returns None when the label is not a lattice value or
    no decade length is possible; otherwise the best candidate, whose ``accepted``
    field applies the single-label criteria and that the anchor sits on its own value.
    """
    cfg = cfg or CalibConfig()
    x = np.asarray(positions, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2 or _lattice_mantissa(anchor_value) is None:
        return None
    candidates = _decade_candidates(x, anchor_pos, anchor_value, cfg)
    if candidates.size == 0:
        return None
    log_anchor = math.log10(anchor_value)
    clusters = _best_decade_clusters(x, anchor_pos, log_anchor, candidates, cfg)
    checks: list[LatticeCheck] = []
    for decade_px in clusters:
        p0, refined = _refine_lattice(x, anchor_pos - decade_px * log_anchor, float(decade_px), cfg)
        checks.append(check_log_lattice(x, p0, refined, cfg, strict=True))
    best = max(checks, key=lambda c: (c.n_on_lattice, -c.rms_px))
    anchor_row = int(np.argmin(np.abs(x - anchor_pos)))
    best.accepted = (
        best.accepted
        and abs(float(best.decades[anchor_row]) - log_anchor) < 1e-6
        and abs(float(best.residuals_px[anchor_row])) <= cfg.lattice_label_tol_factor * float(_lattice_tol(best.decade_px, cfg))
    )
    return best


def _decade_candidates(x: np.ndarray, anchor_pos: float, anchor_value: float, cfg: CalibConfig) -> np.ndarray:
    """Decade lengths that put some other tick exactly on a lattice value."""
    log_anchor = math.log10(anchor_value)
    exponent = math.floor(log_anchor + _NUMERIC_EPS)
    reach = range(exponent - cfg.lattice_decade_search, exponent + cfg.lattice_decade_search + 1)
    lattice = np.concatenate([k + _LOG_MANTISSAS for k in reach])
    offsets = lattice - log_anchor
    offsets = offsets[np.abs(offsets) > 1e-9]
    others = x[np.abs(x - anchor_pos) > 1e-6] - anchor_pos
    raw = (others[:, None] / offsets[None, :]).ravel()
    span = float(np.ptp(x))
    in_range = (np.abs(raw) >= cfg.lattice_min_decade_px) & (np.abs(raw) <= cfg.lattice_max_span_factor * span)
    return np.unique(np.round(raw[in_range], 3))


def _best_decade_clusters(
    x: np.ndarray, anchor_pos: float, log_anchor: float, candidates: np.ndarray, cfg: CalibConfig
) -> list[float]:
    """Score candidate decade lengths and return the top distinct ones."""
    u = (x[None, :] - anchor_pos) / candidates[:, None] + log_anchor
    fraction = u - np.floor(u)
    residual_px = (fraction - _snap_to_grid(fraction)) * candidates[:, None]
    on = np.abs(residual_px) <= _lattice_tol(candidates, cfg)[:, None]
    n_on = on.sum(axis=1)
    sse = np.sum(np.where(on, residual_px**2, 0.0), axis=1)
    order = np.lexsort((np.abs(candidates), sse, -n_on))
    clusters: list[float] = []
    for row in order:
        decade_px = float(candidates[row])
        if any(math.copysign(1.0, decade_px) == math.copysign(1.0, c) and abs(decade_px - c) <= cfg.lattice_refine_max_change * abs(c) for c in clusters):
            continue
        clusters.append(decade_px)
        if len(clusters) == cfg.lattice_candidate_clusters:
            break
    return clusters


# ---------------------------------------------------------------------------
# Consensus search over labelled ticks
# ---------------------------------------------------------------------------


def _collect_labels(ticks: list[Tick], alternatives: dict[int, list[float]] | None, cfg: CalibConfig) -> list[_Label]:
    """Gather the finite readings of each labelled tick, sorted by position.

    An alternative within ``alternative_min_relative_gap`` of the main reading is the
    same number with a minor digit misread and is dropped.
    """
    extra = alternatives or {}
    labels: list[_Label] = []
    for index, tick in enumerate(ticks):
        if not math.isfinite(tick.pos):
            continue
        readings: list[float] = []
        for raw in [tick.value, *extra.get(index, [])]:
            if raw is None or not math.isfinite(raw):
                continue
            value = float(raw)
            if readings and readings[0] != 0.0 and abs(value - readings[0]) <= cfg.alternative_min_relative_gap * abs(readings[0]) and _lattice_mantissa(value) != 1:
                continue  # the same number with a minor digit misread; powers of ten are real alternatives (103 / 100)
            if value not in readings:
                readings.append(value)
        if readings:
            labels.append(_Label(index, float(tick.pos), readings))
    labels.sort(key=lambda label: (label.pos, label.index))
    return labels


def _inlier_tolerance(ticks: list[Tick], labels: list[_Label], length: float, cfg: CalibConfig) -> float:
    """Inlier band in pixels; it follows axis length and labelled tick spacing."""
    tol = max(cfg.inlier_tol_px, cfg.inlier_tol_axis_frac * length)
    gaps = np.diff([label.pos for label in labels])
    gaps = gaps[gaps > 0]
    if gaps.size:
        tol = min(tol, max(cfg.inlier_tol_px, cfg.inlier_tol_gap_frac * float(gaps.min())))
    if any(ticks[label.index].position_source == "label_center" for label in labels):
        tol *= cfg.label_center_tol_factor
    return tol


def _reading_table(labels: list[_Label], scale: str) -> _ReadingTable | None:
    """Flatten usable readings; log10 can only use positive values."""
    owner, reading, coord, pos = [], [], [], []
    for number, label in enumerate(labels):
        for choice, value in enumerate(label.readings):
            if scale == "log10" and value <= 0.0:
                continue
            owner.append(number)
            reading.append(choice)
            coord.append(value if scale == "linear" else math.log10(value))
            pos.append(label.pos)
    if not owner:
        return None
    return _ReadingTable(
        np.array(owner), np.array(reading), np.array(coord, dtype=float), np.array(pos, dtype=float),
        np.array(reading) > 0, len(labels),
    )


def _select_readings(table: _ReadingTable, alpha: float, beta: float, tol: float) -> np.ndarray:
    """Per label, the row of its closest inlier reading (ties to the earlier reading), or -1."""
    residuals = np.abs(table.pos - (alpha * table.coord + beta))
    hits = np.flatnonzero(residuals <= tol)
    selection = np.full(table.n_labels, -1, dtype=int)
    order = np.lexsort((residuals[hits], table.owner[hits]))  # stable: ties keep reading order
    owners, first = np.unique(table.owner[hits[order]], return_index=True)
    selection[owners] = hits[order][first]
    return selection


def _main_reading_rows(table: _ReadingTable) -> np.ndarray:
    """Per label, the row of its first usable reading, or -1."""
    selection = np.full(table.n_labels, -1, dtype=int)
    owners, first = np.unique(table.owner, return_index=True)
    selection[owners] = first
    return selection


def _fit_is_valid(table: _ReadingTable, rows: np.ndarray, alpha: float, beta: float, length: float, cfg: CalibConfig) -> bool:
    """A calibration must be finite, non-flat, monotonic and span enough of the axis."""
    if not (math.isfinite(alpha) and math.isfinite(beta)) or alpha == 0.0 or not math.isfinite(1.0 / alpha):
        return False
    if not math.isfinite(-beta / alpha):
        return False
    if length > 0.0 and float(np.ptp(table.pos[rows])) < cfg.min_span_axis_frac * length:
        return False
    along_axis = np.argsort(table.pos[rows], kind="stable")
    return not np.any(np.diff(table.coord[rows][along_axis]) * math.copysign(1.0, alpha) < 0.0)


def _refine_fit(
    table: _ReadingTable, selection: np.ndarray, scale: str, tol: float, length: float, cfg: CalibConfig
) -> _Fit | None:
    """Least-squares refit on the inliers until the inlier set stops changing."""
    for _ in range(cfg.max_refits):
        rows = selection[selection >= 0]
        if rows.size < 2:
            return None
        alpha, beta = _line_fit(table.coord[rows], table.pos[rows])
        if not (math.isfinite(alpha) and math.isfinite(beta)) or alpha == 0.0:
            return None
        updated = _select_readings(table, alpha, beta, tol)
        if np.array_equal(updated, selection):
            break
        selection = updated
    rows = selection[selection >= 0]
    if rows.size < 2:
        return None
    alpha, beta = _line_fit(table.coord[rows], table.pos[rows])
    if not _fit_is_valid(table, rows, alpha, beta, length, cfg):
        return None
    residual = table.pos[rows] - (alpha * table.coord[rows] + beta)
    selected = [int(table.reading[row]) if row >= 0 else -1 for row in selection]
    wide_enough = scale == "linear" or float(np.ptp(table.coord[rows])) >= math.log10(cfg.min_log_ratio)
    # An alternative only counts against the fit when the main reading would not have fitted.
    main_rows = np.flatnonzero(table.reading == 0)
    main_inlier = np.zeros(table.n_labels, dtype=bool)
    main_inlier[table.owner[main_rows]] = np.abs(table.pos[main_rows] - (alpha * table.coord[main_rows] + beta)) <= tol
    owners = table.owner[rows]
    alternative_chosen = table.is_alternative[rows]
    forced = alternative_chosen & ~main_inlier[owners]
    # A figure uses one label format: forcing an alternative while other labels that
    # have alternatives keep their main reading needs consensus support (more inliers).
    has_alternatives = np.bincount(table.owner, minlength=table.n_labels) > 1
    mixes_formats = bool(forced.any() and np.any(has_alternatives[owners] & ~alternative_chosen))
    return _Fit(
        scale, alpha, beta, selected, int(rows.size), int(np.count_nonzero(forced)),
        float(np.sqrt(np.mean(residual**2))), float(np.abs(residual).max()), wide_enough, mixes_formats,
    )


def _search_scale(labels: list[_Label], scale: str, tol: float, length: float, cfg: CalibConfig) -> _Fit | None:
    """Deterministic search over all reading pairs for the best consensus of one scale.

    The least-squares line through all main readings is tried first, because when
    every label is an inlier only by the full fit, no exact pair line reaches them all.
    """
    table = _reading_table(labels, scale)
    if table is None:
        return None
    best: _Fit | None = None
    seen: set[bytes] = set()

    def consider(selection: np.ndarray) -> None:
        nonlocal best
        key = selection.tobytes()
        if key in seen:
            return
        seen.add(key)
        fit = _refine_fit(table, selection, scale, tol, length, cfg)
        if fit is not None and (best is None or fit.rank > best.rank):
            best = fit

    consider(_main_reading_rows(table))
    for a, b in itertools.combinations(range(table.owner.size), 2):
        if table.owner[a] == table.owner[b]:
            continue
        dp = float(table.pos[b] - table.pos[a])
        dt = float(table.coord[b] - table.coord[a])
        if abs(dp) < tol or dt == 0.0:
            continue
        alpha = dp / dt
        consider(_select_readings(table, alpha, float(table.pos[a]) - alpha * float(table.coord[a]), tol))
    return best


def _required_inliers(n_labels: int, cfg: CalibConfig) -> int:
    """Two labels fit exactly; from three on, the fit must be confirmed by the others."""
    if n_labels == 2:
        return 2
    return max(3, math.ceil(cfg.min_inlier_fraction * n_labels))


def _is_broken_axis(labels: list[_Label], fit: _Fit, cfg: CalibConfig) -> bool:
    """True if rejected labels form a restarted axis rather than scattered OCR errors.

    A restart is a run of neighbouring rejected labels that advances with the fitted
    step and jumps backwards against an adjacent label, as in 200 400 600 200 400 600.
    A run of two only counts when it touches an end of the axis.
    """
    coords = [
        (label.readings[0] if fit.scale == "linear" else math.log10(label.readings[0]) if label.readings[0] > 0.0 else None)
        for label in labels
    ]
    direction = math.copysign(1.0, fit.alpha)
    n = len(labels)
    i = 0
    while i < n:
        if fit.selected[i] >= 0:
            i += 1
            continue
        j = i
        while j + 1 < n and fit.selected[j + 1] < 0:
            j += 1
        if _run_is_restart(coords, [label.pos for label in labels], i, j, fit.alpha, direction, cfg):
            return True
        i = j + 1
    return False


def _run_is_restart(
    coords: list[float | None], positions: list[float], i: int, j: int, alpha: float, direction: float, cfg: CalibConfig
) -> bool:
    """Test one maximal run i..j of rejected labels for the restart pattern."""
    n = len(coords)
    length = j - i + 1
    if length < 2 or (length == 2 and i != 0 and j != n - 1):
        return False
    run = coords[i : j + 1]
    if any(c is None for c in run):
        return False
    steps = [(run[k + 1] - run[k], positions[i + k + 1] - positions[i + k]) for k in range(length - 1)]
    if any(dp <= 0.0 or abs(abs(dt / dp) * abs(alpha) - 1.0) > cfg.broken_axis_slope_tol for dt, dp in steps):
        return False
    before = coords[i - 1] if i > 0 else None
    after = coords[j + 1] if j + 1 < n else None
    backward_in = before is not None and (run[0] - before) * direction < 0.0
    backward_out = after is not None and (after - run[-1]) * direction < 0.0
    return backward_in or backward_out


# ---------------------------------------------------------------------------
# Choosing between linear and log10
# ---------------------------------------------------------------------------


def _scales_equivalent(linear: _Fit, log_fit: _Fit, positions: np.ndarray, length: float, tol: float, cfg: CalibConfig) -> bool:
    """True when the two scales place every value on the axis within the noise floor."""
    reach = max(length - float(np.ptp(positions)), 0.0)
    grid = np.linspace(float(positions.min()) - reach, float(positions.max()) + reach, 33)
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.power(10.0, (grid - log_fit.beta) / log_fit.alpha)
        mismatch = np.abs(linear.alpha * values + linear.beta - grid)
    return bool(np.all(mismatch <= cfg.rms_floor_tol_frac * tol))


def _clearly_better(rms: float, other: float, tol: float, cfg: CalibConfig) -> bool:
    """True if ``rms`` is clearly smaller than ``other`` and ``other`` exceeds the noise floor."""
    return other > max(cfg.rms_win_factor * rms, cfg.rms_floor_tol_frac * tol)


def _unlabelled_positions(ticks: list[Tick], labels: list[_Label]) -> np.ndarray:
    """Positions of the ticks that carry no label."""
    labelled = {label.index for label in labels}
    return np.array([t.pos for i, t in enumerate(ticks) if i not in labelled and math.isfinite(t.pos)], dtype=float)


def _lattice_of_fit(ticks: list[Tick], labels: list[_Label], log_fit: _Fit, cfg: CalibConfig) -> LatticeCheck | None:
    """Compare the unlabelled ticks with the lattice that a labelled log10 fit implies."""
    unlabelled = _unlabelled_positions(ticks, labels)
    if unlabelled.size == 0:
        return None
    p0, decade_px = _refine_lattice(unlabelled, log_fit.beta, log_fit.alpha, cfg)
    if abs(decade_px - log_fit.alpha) > cfg.lattice_refine_max_change * abs(log_fit.alpha):
        p0, decade_px = log_fit.beta, log_fit.alpha
    return check_log_lattice(unlabelled, p0, decade_px, cfg)


def _labels_agree_with_lattice(labels: list[_Label], log_fit: _Fit, check: LatticeCheck, cfg: CalibConfig) -> bool:
    """True if every reading chosen by a labelled log10 fit lies on the searched lattice."""
    tol = cfg.lattice_label_tol_factor * float(_lattice_tol(check.decade_px, cfg))
    chosen = [(label.pos, label.readings[j]) for label, j in zip(labels, log_fit.selected) if j >= 0]
    return all(abs(pos - (check.p0 + check.decade_px * math.log10(value))) <= tol for pos, value in chosen)


def _scale_evidence(ticks: list[Tick], labels: list[_Label], log_fit: _Fit, cfg: CalibConfig) -> _Evidence:
    """Collect evidence beyond the labelled ticks for a linear-versus-log tie."""
    evidence = _Evidence()
    evidence.lattice = _lattice_of_fit(ticks, labels, log_fit, cfg)
    evidence.lattice_supports_log = evidence.lattice is not None and evidence.lattice.accepted
    if _unlabelled_positions(ticks, labels).size:
        all_positions = np.array([t.pos for t in ticks if math.isfinite(t.pos)], dtype=float)
        step = evenly_spaced_step(all_positions, cfg)
        if step is not None:
            gaps = np.diff([label.pos for label in labels])
            smallest_gap = float(gaps[gaps > 0].min()) if np.any(gaps > 0) else 0.0
            evidence.spacing_supports_linear = round(smallest_gap / step) >= cfg.linear_min_subdivisions
    values = [label.readings[j] for label, j in zip(labels, log_fit.selected) if j >= 0]
    logs = np.log10(values)
    evidence.powers_of_ten = bool(np.all(np.abs(logs - np.rint(logs)) < _NUMERIC_EPS))
    offsets = logs - logs[0]
    evidence.decade_ratio = bool(np.all(np.abs(offsets - np.rint(offsets)) < _NUMERIC_EPS))
    return evidence


def _break_tie(
    ticks: list[Tick], labels: list[_Label], linear: _Fit, log_fit: _Fit, tol: float, length: float, cfg: CalibConfig
) -> _Choice:
    """Both scales explain the labels equally well; decide from other evidence."""
    positions = np.array([t.pos for t in ticks if math.isfinite(t.pos)], dtype=float)
    if _scales_equivalent(linear, log_fit, positions, length, tol, cfg):
        return _Choice(linear, note="linear and log10 scales agree within the noise floor over this axis")
    evidence = _scale_evidence(ticks, labels, log_fit, cfg)
    if evidence.lattice_supports_log:
        return _Choice(log_fit, alternative_scale="linear", lattice=evidence.lattice, note="unlabelled ticks lie on the log lattice")
    if evidence.spacing_supports_linear:
        return _Choice(linear, alternative_scale="log10", note="unlabelled ticks are evenly spaced")
    solution, conflict = _resolve_lattice(ticks, labels, cfg)
    if conflict:
        return _Choice(conflict=True)
    if solution is not None:
        if _labels_agree_with_lattice(labels, log_fit, solution.check, cfg):
            return _Choice(log_fit, alternative_scale="linear", lattice=solution.check, note="unlabelled ticks lie on the log lattice")
        return _Choice(solution=solution)
    if evidence.powers_of_ten:
        return _Choice(log_fit, alternative_scale="linear", ambiguous=True, note="labels are powers of ten; no tick pattern confirms the scale")
    if evidence.decade_ratio or len(labels) >= 3:
        return _Choice(linear, alternative_scale="log10", ambiguous=True, note="both scales fit the labels equally well; linear assumed")
    # Two labels fit both scales exactly and nothing else on the axis decides: the scale is a guess.
    return _Choice(linear, alternative_scale="log10", ambiguous=True, note="two labels cannot determine the scale; linear assumed")


def _choose_scale(
    ticks: list[Tick],
    labels: list[_Label],
    linear: _Fit | None,
    log_fit: _Fit | None,
    tol: float,
    length: float,
    title_is_log: bool,
    cfg: CalibConfig,
) -> _Choice:
    """Pick the scale among the usable fits: inliers, then residual, then evidence."""
    if linear is None or log_fit is None:
        return _Choice(linear or log_fit)
    # A log10 fit narrower than min_log_ratio must beat linear by more than one label.
    margin = 1 if log_fit.spans_log_ratio else 2
    if title_is_log:
        # Labels already in log units are linear in position; only raw values on a
        # log axis (clearly more inliers under log10) override the title.
        return _Choice(log_fit if log_fit.n_inliers >= linear.n_inliers + margin else linear)
    if log_fit.n_inliers >= linear.n_inliers + margin:
        return _Choice(log_fit)
    if linear.n_inliers > log_fit.n_inliers:
        return _Choice(linear)
    if _clearly_better(linear.rms_px, log_fit.rms_px, tol, cfg):
        return _Choice(linear, alternative_scale="log10")
    if _clearly_better(log_fit.rms_px, linear.rms_px, tol, cfg):
        return _Choice(log_fit, alternative_scale="linear")
    if not log_fit.spans_log_ratio:
        return _Choice(linear)
    return _break_tie(ticks, labels, linear, log_fit, tol, length, cfg)


# ---------------------------------------------------------------------------
# Building the result
# ---------------------------------------------------------------------------


def _quality_flags(
    ticks: list[Tick], used: list[int], rms_px: float, max_abs_px: float, tol: float, cfg: CalibConfig
) -> list[QualityFlag]:
    """Flags that depend only on the finished fit."""
    flags: list[QualityFlag] = []
    low_conf = [i for i in used if ticks[i].label_conf is not None and ticks[i].label_conf < cfg.low_label_conf]
    if low_conf:
        flags.append(make_flag("tick_label_low_confidence", scope="axis", tick_indices=low_conf))
    if rms_px > cfg.residual_high_rms_tol_frac * tol or max_abs_px > tol:
        flags.append(make_flag("calibration_residual_high", scope="axis", rms_px=rms_px, max_abs_px=max_abs_px, tol_px=tol))
    return flags


def _rival_reading(labels: list[_Label], fit: _Fit, tol: float, length: float, cfg: CalibConfig) -> tuple[_Fit, list[_Label]] | None:
    """A fit of the same scale, equally good, in which every label that has another reading uses one.

    The consensus search prefers the main readings on a tie, so labels that all have a second
    reading ("10.000" as 10 or 10000, "1,250" as 1.25 or 1250, "- 5" as -5 or 5) win with
    their main readings although the other set fits as well. Returns that other fit and the
    labels it was searched on, or None when no such equally good fit exists.
    """
    rival_labels: list[_Label] = []
    changed = False
    for label, chosen in zip(labels, fit.selected):
        others = [value for k, value in enumerate(label.readings) if k != chosen]
        if chosen >= 0 and others:
            rival_labels.append(_Label(label.index, label.pos, others))
            changed = True
        else:
            rival_labels.append(label)
    if not changed:
        return None
    rival = _search_scale(rival_labels, fit.scale, tol, length, cfg)
    if rival is None or rival.n_inliers < max(fit.n_inliers, _required_inliers(len(labels), cfg)):
        return None
    if not rival.spans_log_ratio or _clearly_better(fit.rms_px, rival.rms_px, tol, cfg):
        return None
    return rival, rival_labels


def _chosen_values(labels: list[_Label], fit: _Fit) -> list[float]:
    return [label.readings[j] for label, j in zip(labels, fit.selected) if j >= 0]


# A label printed as a dash, a space and zero ("- 0", "– 0.0"). Nobody prints a minus zero as a value,
# so on such an axis the dash is a tick mark drawn into the label, and so are the dashes of its
# neighbours that are drawn the same way.
_DASH_BEFORE_ZERO = re.compile(r"\s*[-−–—]\s+0+(?:[.,]0+)?\s*")


def _is_unsigned_reading(chosen_values: list[float], rival_values: list[float]) -> bool:
    """True when the rival reading is the chosen one with its minus signs dropped."""
    return len(chosen_values) == len(rival_values) and all(
        math.isclose(abs(c), r, rel_tol=1e-12, abs_tol=1e-12) and r >= 0.0 for c, r in zip(chosen_values, rival_values)
    ) and any(c < 0.0 for c in chosen_values)


def _settle_reading(
    labels: list[_Label],
    choice: _Choice,
    tol: float,
    length: float,
    expected_slope_sign: int,
    cfg: CalibConfig,
    dash_before_zero: bool = False,
) -> tuple[list[_Label], _Choice, QualityFlag | None]:
    """Decide between two equally good readings of the labels, or flag that they could not be told apart.

    Two kinds of evidence from the figure are used, each only where it applies:
    the drawing convention that the caller states with ``expected_slope_sign`` (values
    growing upward on a y axis), which decides only between readings whose axes run in
    opposite directions; and a label printed as a dash before zero (``dash_before_zero``),
    which shows that the dashes are tick marks and so favours the reading without the
    minus signs. When the evidence is absent or disagrees, one reading is kept, the main
    one, and the axis gets ``tick_label_reading_ambiguous`` with both readings.
    """
    fit = choice.fit
    rival = _rival_reading(labels, fit, tol, length, cfg)
    if rival is None:
        return labels, choice, None
    rival_fit, rival_labels = rival
    chosen_sign, rival_sign = int(math.copysign(1.0, fit.alpha)), int(math.copysign(1.0, rival_fit.alpha))
    chosen_values, rival_values = _chosen_values(labels, fit), _chosen_values(rival_labels, rival_fit)

    # Each piece of evidence votes for "main" or "rival".
    votes: dict[str, str] = {}
    if expected_slope_sign and rival_sign == expected_slope_sign != chosen_sign:
        votes["axis direction"] = "rival"
    elif expected_slope_sign and chosen_sign == expected_slope_sign != rival_sign:
        votes["axis direction"] = "main"
    if dash_before_zero:
        if _is_unsigned_reading(chosen_values, rival_values):
            votes["a dash printed before 0"] = "rival"
        elif _is_unsigned_reading(rival_values, chosen_values):
            votes["a dash printed before 0"] = "main"

    def keep(which: str, flag: QualityFlag, note: str) -> tuple[list[_Label], _Choice, QualityFlag]:
        kept_labels, kept_fit = (rival_labels, rival_fit) if which == "rival" else (labels, fit)
        joined = "; ".join(n for n in (choice.note, note) if n)
        return kept_labels, _Choice(kept_fit, choice.alternative_scale, choice.ambiguous, choice.lattice, None, False, joined), flag

    if votes and len(set(votes.values())) == 1:
        which = next(iter(votes.values()))
        kept, other = (rival_values, chosen_values) if which == "rival" else (chosen_values, rival_values)
        evidence = " and ".join(votes)
        note = f"labels read as {kept} rather than {other}; evidence: {evidence}"
        flag = make_flag("tick_label_reading_chosen", scope="axis", chosen_values=kept, other_values=other, evidence=evidence)
        return keep(which, flag, note)
    if votes:
        note = (
            f"the labels also fit as {rival_values}; the evidence disagrees ({', '.join(f'{k}: {v} reading' for k, v in votes.items())}), "
            f"so the reading {chosen_values} was kept without a decision"
        )
    else:
        note = f"the labels also fit as {rival_values}; the reading {chosen_values} was kept without evidence"
    flag = make_flag(
        "tick_label_reading_ambiguous",
        scope="axis",
        chosen_values=chosen_values,
        other_values=rival_values,
        other_slope=rival_fit.slope,
        other_intercept=rival_fit.intercept,
        scale=fit.scale,
        evidence_conflict=dict(votes) if votes else None,
    )
    return keep("main", flag, note)


def _finish_fit(
    ticks: list[Tick],
    labels: list[_Label],
    choice: _Choice,
    tol: float,
    title_is_log: bool,
    cfg: CalibConfig,
    length: float = 0.0,
    expected_slope_sign: int = 0,
) -> tuple[AxisCalibration, list[QualityFlag]]:
    """Write the chosen fit back to the ticks and build the calibration and flags."""
    dash_before_zero = any(t.label is not None and _DASH_BEFORE_ZERO.fullmatch(t.label) for t in ticks)
    labels, choice, reading_flag = _settle_reading(labels, choice, tol, length, expected_slope_sign, cfg, dash_before_zero)
    fit = choice.fit
    used: list[int] = []
    rejected: list[int] = []
    for label, reading in zip(labels, fit.selected):
        tick = ticks[label.index]
        if reading >= 0:
            value = label.readings[reading]
            tick.value = value
            tick.used_in_fit = True
            coord = value if fit.scale == "linear" else math.log10(value)
            tick.residual_px = tick.pos - (fit.alpha * coord + fit.beta)
            used.append(label.index)
        else:
            main = label.readings[0]
            if fit.scale == "linear" or main > 0.0:
                coord = main if fit.scale == "linear" else math.log10(main)
                tick.residual_px = tick.pos - (fit.alpha * coord + fit.beta)
            rejected.append(label.index)
    notes = [choice.note] if choice.note else []
    if title_is_log:
        if fit.scale == "linear":
            notes.append("the title names a logarithm, so printed values are log units and were not transformed")
        else:
            notes.append("the title names a logarithm but the labels are raw values on a log10 axis")
    calibration = AxisCalibration(
        scale=fit.scale,
        slope=fit.slope,
        intercept=fit.intercept,
        method="tick_labels",
        n_ticks_used=len(used),
        n_ticks_rejected=len(rejected),
        rms_px=fit.rms_px,
        max_abs_px=fit.max_abs_px,
        alternative_scale=choice.alternative_scale,
        notes="; ".join(notes),
    )
    flags = _quality_flags(ticks, used, fit.rms_px, fit.max_abs_px, tol, cfg)
    if len(used) == 2:
        flags.append(make_flag("calibration_few_ticks", scope="axis"))
    if rejected:
        flags.append(make_flag(
            "tick_label_outliers_rejected",
            scope="axis",
            tick_indices=rejected,
            values=[ticks[i].value for i in rejected],
            residuals_px=[ticks[i].residual_px for i in rejected],
        ))
    if choice.ambiguous:
        flags.append(make_flag("scale_ambiguous", scope="axis", chosen=fit.scale, alternative=choice.alternative_scale))
    if reading_flag is not None:
        flags.append(reading_flag)
    lattice = choice.lattice
    if lattice is None and fit.scale == "log10":
        lattice = _lattice_of_fit(ticks, labels, fit, cfg)
    if lattice is not None and lattice.accepted:
        flags.append(make_flag(
            "log_scale_from_minor_ticks",
            scope="axis",
            n_on_lattice=lattice.n_on_lattice,
            n_ticks=lattice.n_ticks,
            rms_px=lattice.rms_px,
        ))
    flags.sort(key=lambda flag: flag.code)
    return calibration, flags


def _resolve_lattice(ticks: list[Tick], labels: list[_Label], cfg: CalibConfig) -> tuple[_LatticeSolution | None, bool]:
    """Find an accepted lattice anchored on a label. The bool reports contradictory anchors."""
    tick_indices = [i for i, t in enumerate(ticks) if math.isfinite(t.pos)]
    positions = np.array([ticks[i].pos for i in tick_indices], dtype=float)
    solutions: list[_LatticeSolution] = []
    for label in labels:
        for value in label.readings:
            check = estimate_decade_length(positions, label.pos, value, cfg)
            if check is not None and check.accepted:
                solutions.append(_LatticeSolution(check, tick_indices, label, value))
                break
    if not solutions:
        return None, False
    best = max(solutions, key=lambda s: (s.check.n_on_lattice, -s.check.rms_px))
    agree = all(np.allclose(s.check.decades, best.check.decades, atol=1e-6) for s in solutions)
    return (best if agree else None), not agree


def _finish_lattice(
    ticks: list[Tick], labels: list[_Label], solution: _LatticeSolution, cfg: CalibConfig
) -> tuple[AxisCalibration, list[QualityFlag]]:
    """Write a lattice solution back to the ticks and build the calibration and flags."""
    check = solution.check
    tol = float(_lattice_tol(check.decade_px, cfg))
    by_tick = {label.index: label for label in labels}
    used: list[int] = []
    rejected: list[int] = []
    n_off_lattice = 0
    for row, tick_index in enumerate(solution.tick_indices):
        tick = ticks[tick_index]
        tick.residual_px = float(check.residuals_px[row])
        label = by_tick.get(tick_index)
        if label is None:
            if check.on_lattice[row]:
                tick.used_in_fit = True
                used.append(tick_index)
            else:
                n_off_lattice += 1
            continue
        for value in label.readings:
            if value > 0.0 and abs(tick.pos - (check.p0 + check.decade_px * math.log10(value))) <= cfg.lattice_label_tol_factor * tol:
                tick.value = value
                tick.used_in_fit = True
                tick.residual_px = tick.pos - (check.p0 + check.decade_px * math.log10(value))
                used.append(tick_index)
                break
        else:
            main = label.readings[0]
            tick.residual_px = tick.pos - (check.p0 + check.decade_px * math.log10(main)) if main > 0.0 else None
            rejected.append(tick_index)
    residuals = np.array([ticks[i].residual_px for i in used], dtype=float)
    rms = float(np.sqrt(np.mean(residuals**2)))
    max_abs = float(np.abs(residuals).max())
    calibration = AxisCalibration(
        scale="log10",
        slope=1.0 / check.decade_px,
        intercept=-check.p0 / check.decade_px,
        method="log_lattice_single_label",
        n_ticks_used=len(used),
        n_ticks_rejected=len(rejected) + n_off_lattice,
        rms_px=rms,
        max_abs_px=max_abs,
        notes=(
            f"lattice anchored on the label {solution.anchor_value:g}: slope and intercept come from the unlabelled ticks "
            "on the log lattice through this one label, not from a fit of labelled ticks"
        ),
    )
    flags = _quality_flags(ticks, used, rms, max_abs, tol, cfg)
    flags.append(make_flag(
        "log_calibration_single_label",
        scope="axis",
        anchor_value=solution.anchor_value,
        decade_px=check.decade_px,
        n_on_lattice=check.n_on_lattice,
        n_ticks=check.n_ticks,
        coverage=check.coverage,
    ))
    if rejected:
        flags.append(make_flag(
            "tick_label_outliers_rejected",
            scope="axis",
            tick_indices=rejected,
            values=[ticks[i].value for i in rejected],
            residuals_px=[ticks[i].residual_px for i in rejected],
        ))
    flags.sort(key=lambda flag: flag.code)
    return calibration, flags


def _fit_without_doubtful(
    ticks: list[Tick], labels: list[_Label], tol: float, length: float, title_is_log: bool, cfg: CalibConfig, expected_slope_sign: int = 0
) -> tuple[AxisCalibration, list[QualityFlag]] | None:
    """Fit again without the labels read with low confidence, when those alone spoil the fit.

    A glyph such as a printed '%' beside the axis is read as a digit with low confidence
    and breaks an otherwise consistent set of labels. The confident labels must then
    satisfy the usual inlier rule on their own; the doubtful ones are reported as rejected.
    """
    def doubtful(label: _Label) -> bool:
        conf = ticks[label.index].label_conf
        return conf is not None and conf < cfg.low_label_conf

    confident = [label for label in labels if not doubtful(label)]
    left_out = [label for label in labels if doubtful(label)]
    if len(confident) < 2 or not left_out:
        return None
    mains = [label.readings[0] for label in labels]
    if len(set(mains)) < len(mains):
        return None  # one value at two places: the reads are fragments of longer labels ('0' of 2000 and of 3000)
    need = _required_inliers(len(confident), cfg)
    linear = _search_scale(confident, "linear", tol, length, cfg)
    log_fit = _search_scale(confident, "log10", tol, length, cfg)
    usable_linear = linear if linear is not None and linear.n_inliers >= need else None
    usable_log = log_fit if log_fit is not None and log_fit.n_inliers >= need else None
    if usable_linear is None and usable_log is None:
        return None
    choice = _choose_scale(ticks, confident, usable_linear, usable_log, tol, length, title_is_log, cfg)
    if choice.conflict or choice.solution is not None or _is_broken_axis(confident, choice.fit, cfg):
        return None
    calibration, flags = _finish_fit(ticks, confident, choice, tol, title_is_log, cfg, length, expected_slope_sign)
    fit = choice.fit
    for label in left_out:
        main = label.readings[0]
        if fit.scale == "linear" or main > 0.0:
            coord = main if fit.scale == "linear" else math.log10(main)
            ticks[label.index].residual_px = ticks[label.index].pos - (fit.alpha * coord + fit.beta)
    calibration.n_ticks_rejected += len(left_out)
    note = "low-confidence label(s) " + ", ".join(repr(ticks[label.index].label) for label in left_out) + " left out"
    calibration.notes = "; ".join(n for n in (calibration.notes, note) if n)
    flags = [flag for flag in flags if flag.code != "tick_label_outliers_rejected"]
    rejected = sorted([label.index for label in left_out] + [i for i, t in enumerate(ticks) if t.value is not None and not t.used_in_fit and any(l.index == i for l in confident)])
    flags.append(make_flag(
        "tick_label_outliers_rejected",
        scope="axis",
        tick_indices=rejected,
        values=[ticks[i].value for i in rejected],
        residuals_px=[ticks[i].residual_px for i in rejected],
    ))
    flags.sort(key=lambda flag: flag.code)
    return calibration, flags


def fit_axis(
    ticks: list[Tick],
    axis_length_px: float,
    cfg: CalibConfig | None = None,
    title_is_log: bool = False,
    alternatives: dict[int, list[float]] | None = None,
    expected_slope_sign: int = 0,
) -> tuple[AxisCalibration | None, list[QualityFlag]]:
    """Calibrate one axis from its ticks; returns the calibration (or None) and flags.

    ``alternatives`` maps a tick's index in ``ticks`` to further numeric readings of
    its label; ``tick.value`` is the main reading. The ticks are updated in place:
    ``used_in_fit`` and ``residual_px`` always, and ``value`` when another reading
    won. Unlabelled ticks never receive a value. ``title_is_log`` declares that the
    title names a logarithm, so printed values such as 3, 4, 5 stay linear.
    ``expected_slope_sign`` is the sign of d(value)/d(pixel) that the drawing convention
    leads one to expect (-1 for a y axis in image rows, whose values grow upward; 0 for
    no expectation). It is used only to choose between two readings of the labels that
    fit equally well and run in opposite directions.
    """
    cfg = cfg or CalibConfig()
    for tick in ticks:
        tick.used_in_fit = False
        tick.residual_px = None
    labels = _collect_labels(ticks, alternatives, cfg)
    if not labels:
        if any(tick.label for tick in ticks):
            return None, [make_flag("tick_labels_unreadable", scope="axis")]
        return None, []
    length = float(axis_length_px) if math.isfinite(axis_length_px) and axis_length_px > 0.0 else 0.0

    if len(labels) == 1:
        if title_is_log:
            return None, [make_flag("calibration_failed", "One label cannot calibrate an axis in log units.", scope="axis")]
        solution, _ = _resolve_lattice(ticks, labels, cfg)
        if solution is None:
            return None, [make_flag("calibration_failed", "One label and no acceptable log lattice.", scope="axis")]
        logger.debug("single-label log lattice accepted, D=%.2f px", solution.check.decade_px)
        return _finish_lattice(ticks, labels, solution, cfg)

    tol = _inlier_tolerance(ticks, labels, length, cfg)
    linear = _search_scale(labels, "linear", tol, length, cfg)
    log_fit = _search_scale(labels, "log10", tol, length, cfg)
    need = _required_inliers(len(labels), cfg)
    usable_linear = linear if linear is not None and linear.n_inliers >= need else None
    usable_log = log_fit if log_fit is not None and log_fit.n_inliers >= need else None

    if usable_linear is None and usable_log is None:
        retry = _fit_without_doubtful(ticks, labels, tol, length, title_is_log, cfg, expected_slope_sign)
        if retry is not None:
            return retry
        candidates = [fit for fit in (linear, log_fit) if fit is not None]
        if any(_is_broken_axis(labels, fit, cfg) for fit in candidates):
            return None, [make_flag("broken_axis", scope="axis", values=[label.readings[0] for label in labels])]
        solution, conflict = (None, False) if title_is_log else _resolve_lattice(ticks, labels, cfg)
        if solution is not None and not conflict:
            return _finish_lattice(ticks, labels, solution, cfg)
        return None, [make_flag(
            "calibration_failed",
            "The labels do not fit a monotonic linear or log10 scale with enough support.",
            scope="axis",
            n_labels=len(labels),
            needed=need,
            best_inliers=max((fit.n_inliers for fit in candidates), default=0),
        )]

    choice = _choose_scale(ticks, labels, usable_linear, usable_log, tol, length, title_is_log, cfg)
    if choice.conflict:
        return None, [make_flag("calibration_failed", "The labels contradict each other against the log lattice.", scope="axis")]
    if choice.solution is not None:
        return _finish_lattice(ticks, labels, choice.solution, cfg)
    if _is_broken_axis(labels, choice.fit, cfg):
        return None, [make_flag("broken_axis", scope="axis", values=[label.readings[0] for label in labels])]
    return _finish_fit(ticks, labels, choice, tol, title_is_log, cfg, length, expected_slope_sign)
