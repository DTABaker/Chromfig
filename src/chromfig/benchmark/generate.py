"""Generate reference PDFs with exactly known plotted data.

Every figure is first described as plain data (:class:`FigureSpec`). Both the
matplotlib drawing and the truth record come from that one description, so the
truth cannot drift from what is drawn. The plotted data are simulated; pages are
marked as synthetic and must not be read as measurements.

Output::

    <out_dir>/pdfs/<case_id>.pdf
    <out_dir>/truth/<case_id>.json
    <out_dir>/manifest.json

Truth conventions
-----------------
- Series ``x`` and ``y`` are the coordinates as drawn, in the units of the axes
  they belong to. For stacked traces ``y = y_true_trace + offset``.
- Series arrays are the exact vertices drawn, so linear interpolation of a curve
  reproduces the plotted polyline.
- ``n_series`` counts series a digitizer should report. A ``connecting_line`` joins
  the markers of another series (``connects``) and is not counted.
- Axis ``ticks`` are major tick values, ``tick_labels`` the text printed at them
  (``""`` when a tick has no label) and ``minor_ticks`` the unlabelled minor ticks.
  Math labels are stored as plain text, for example ``"10^4"``.
- An axis with no printed numbers has ``numeric: false``. Its ``limits`` are the
  generator's internal values at the plot edges, and evaluation should compare
  fractions of the plot height. ``shared_from`` names the panel that prints the
  labels of a shared axis.
- ``plot_rect_pt``, ``figure_bbox_pt`` and other ``*_pt`` boxes are page points, top
  left origin, *before* any scan rotation. A scan applies ``page_transform``: a
  counter-clockwise on-screen rotation about the page centre. Use
  :func:`panel_to_page` and :func:`apply_page_transform` to map data to the page.
- A figure-level ``expected_class`` for mixed multi-panel figures is
  ``critical_diagram`` if any panel is one, otherwise ``chromatogram`` if any panel is
  one, otherwise ``other``. Each panel also has its own ``expected_class``.
- The figure-text ``text_layer`` values are ``figure_and_page`` (all text is
  extractable), ``page_only`` (caption and body only), ``hidden_ocr`` (invisible, noisy
  text on a scan) and ``none``.
- ``errbar_end_visible`` of a series with error bars holds, per extent column and point,
  whether the cap of that bar end shows outside the marker (False: wholly under it, so
  invisible in the figure; null: no bar there). See :func:`errbar_end_visibility`.

Results are reproducible for a given seed and library versions, which the manifest
records. Fonts come from the machine; a missing font falls back to DejaVu and the
font actually used is recorded.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import logging
import math
import platform
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import matplotlib
import numpy as np
import PIL
import pymupdf
import scipy
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle, RegularPolygon
from matplotlib.patheffects import Normal
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
from PIL import Image
from scipy import ndimage, special

from .. import __version__

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SEED",
    "FAMILIES",
    "SERIES_TYPES",
    "apply_page_transform",
    "generate_benchmark",
    "generate_cases",
    "list_cases",
    "panel_to_page",
]

SCHEMA_VERSION = "1.0"
DEFAULT_SEED = 20261108

FAMILIES = (
    "chromatogram",
    "critical_diagram",
    "calibration",
    "secondary_axis",
    "multi_panel",
    "error_bars_fit",
    "inset_broken",
    "negative_control",
)
SERIES_TYPES = ("continuous_curve", "measured_marker", "fitted_line", "connecting_line", "other_line")

# A4 to within 0.2 mm; these sizes give an integer pixel count at 300 DPI.
PAGE_WIDTH_PT = 595.2
PAGE_HEIGHT_PT = 842.4

_LAYOUT_DPI = 200
_SIZE_EPSILON_IN = 1e-5  # keeps int(width * dpi) from rounding down to one pixel too few

_SCAN_DPI = 300
_SCAN_JPEG_QUALITY = 85

# Page geometry in points.
_MARGIN_LEFT = 48.0
_MARGIN_RIGHT = PAGE_WIDTH_PT - 48.0
_MARGIN_TOP = 66.0
_MARGIN_BOTTOM = PAGE_HEIGHT_PT - 62.0
_GUTTER = 18.0
_FULL_WIDTH = _MARGIN_RIGHT - _MARGIN_LEFT
_COLUMN_WIDTH = (_FULL_WIDTH - _GUTTER) / 2.0

_LINE_CODES: dict[str, Any] = {
    "solid": "-",
    "dashed": (0, (4.0, 2.0)),
    "dotted": (0, (1.0, 1.6)),
    "dashdot": (0, (5.0, 1.6, 1.0, 1.6)),
}
_MARKER_CODES = {
    "circle": "o",
    "square": "s",
    "triangle_up": "^",
    "triangle_down": "v",
    "diamond": "D",
    "plus": "+",
    "cross": "x",
    "star": "*",
}
_MARKER_CYCLE = ("circle", "square", "triangle_up", "diamond", "triangle_down", "star")
_LEGEND_PLACES = (
    "upper right", "lower right", "upper left", "lower left", "upper center", "lower center", "center right",
    "center left",
)
_PALETTES = {
    "origin": ("#000000", "#FF0000", "#0000FF", "#00A000", "#FF00FF", "#808000"),
    "journal": ("#000000", "#C8102E", "#1F4E9C", "#2E8B57", "#7B2D8B", "#B8860B"),
    "tab": ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"),
    "office": ("#4472C4", "#ED7D31", "#70AD47", "#7030A0", "#C00000", "#264478"),
}


# --- Figure description ------------------------------------------------------------


@dataclass(frozen=True)
class PlotStyle:
    """Visual conventions of one figure."""

    name: str
    spines: str = "box"  # box | L
    tick_dir: str = "in"  # in | out | inout
    mirror_ticks: bool = False
    minor_ticks: bool = True
    font: str = "DejaVu Sans"
    font_size: float = 8.0
    bold_titles: bool = False
    line_width: float = 1.0
    axis_width: float = 0.8
    black_only: bool = False
    palette: str = "origin"
    decimal: str = "."
    grid: bool = False


@dataclass(frozen=True)
class Title:
    """An axis title: what is printed and what it means."""

    text: str
    tex: Optional[str] = None  # mathtext used for drawing, when it differs from text
    quantity: Optional[str] = None
    unit: Optional[str] = None
    multiplier: Optional[str] = None
    is_log_quantity: bool = False


@dataclass
class AxisSpec:
    """One drawn axis; these fields are also what the truth records."""

    title: Title
    scale: str  # linear | log10
    limits: tuple[float, float]
    ticks: list[float]
    tick_labels: list[str]
    minor_ticks: list[float] = field(default_factory=list)
    numeric: bool = True
    tex_tick_labels: Optional[list[str]] = None
    line_drawn: bool = True
    color: str = "#000000"
    shared_from: Optional[str] = None


@dataclass(frozen=True)
class Peak:
    """Parameters of one exponentially modified Gaussian peak (x units)."""

    mu: float
    sigma: float
    tau: float
    height: float


@dataclass
class SeriesSpec:
    """One series as drawn."""

    series_id: str
    label: Optional[str]
    type: str  # one of SERIES_TYPES
    x: np.ndarray
    y: np.ndarray
    color: str = "#000000"
    y_axis: str = "primary"  # primary | secondary
    line_style: Optional[str] = "solid"
    line_width: float = 1.0
    marker: Optional[str] = None
    marker_filled: bool = True
    marker_size: float = 4.0
    yerr_low: Optional[np.ndarray] = None
    yerr_high: Optional[np.ndarray] = None
    xerr_low: Optional[np.ndarray] = None
    xerr_high: Optional[np.ndarray] = None
    offset: Optional[float] = None
    y_true_trace: Optional[np.ndarray] = None
    connects: Optional[str] = None  # connecting line: the marker series it joins
    connected_by: Optional[str] = None  # marker series: its connecting line
    peaks: list[Peak] = field(default_factory=list)
    elution_mode: Optional[str] = None  # SEC | critical | LAC, for critical diagrams
    path_chunks: int = 1  # how many separate vector paths carry this curve
    drawn_as: str = "line"  # line | sticks | bars


@dataclass
class Annotation:
    """Text placed in data coordinates inside a plot."""

    text: str
    x: float
    y: float
    tex: Optional[str] = None
    color: str = "#000000"
    ha: str = "left"
    va: str = "bottom"
    bold: bool = False
    size_scale: float = 1.0
    arrow_to: Optional[tuple[float, float]] = None
    role: str = "text"  # text | series_label | peak_label
    series_id: Optional[str] = None
    bbox_frac: Optional[tuple[float, float, float, float]] = None  # filled at draw time


@dataclass
class LegendSpec:
    """Where a panel's series names are given."""

    location: str = "none"  # in | out | none | direct | caption
    loc: str = "upper right"
    ncol: int = 1
    framed: bool = False
    bbox_frac: Optional[tuple[float, float, float, float]] = None  # filled at draw time


@dataclass
class PanelSpec:
    """One set of axes and its content."""

    panel_id: str
    x: AxisSpec
    y: AxisSpec
    series: list[SeriesSpec]
    expected_class: str
    y2: Optional[AxisSpec] = None
    printed_label: Optional[str] = None
    label_inside: bool = True
    kind: str = "xy"  # xy | bar | sticks | contour
    legend: LegendSpec = field(default_factory=LegendSpec)
    annotations: list[Annotation] = field(default_factory=list)
    guides: list[float] = field(default_factory=list)  # vertical dashed lines at these x
    inset_of: Optional[str] = None
    inset_rect: Optional[tuple[float, float, float, float]] = None  # axes fraction: x0, y0, w, h
    segment_of: Optional[str] = None  # segments of one broken axis share this name
    surface: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None  # x, y, z of a contour
    rect_frac: Optional[tuple[float, float, float, float]] = None  # filled at draw time
    label_bbox_frac: Optional[tuple[float, float, float, float]] = None  # filled at draw time


@dataclass(frozen=True)
class Arrangement:
    """How panels are laid out in the figure."""

    nrows: int = 1
    ncols: int = 1
    share_x: bool = False  # stacked rows with no gap
    broken: bool = False  # contiguous segments along one x axis
    break_marks: bool = False  # diagonal strokes where broken segments meet


@dataclass
class FigureSpec:
    """A complete figure: content, classification truth and caption."""

    expected_class: str
    expected_subtype: str
    description: str  # noun phrase used when the body text cites the figure
    caption: str  # caption text without the "Fig. 3." label
    width_in: float
    height_in: float
    panels: list[PanelSpec]
    arrangement: Arrangement = field(default_factory=Arrangement)
    acceptable_classes: Optional[tuple[str, ...]] = None
    label_word: str = "figure"  # figure | scheme
    drawing: Optional[Callable[[Figure], None]] = None  # free drawing with no axes


# --- Small numeric helpers ---------------------------------------------------------


def _rng(seed: int, *key: str) -> np.random.Generator:
    """Generator that depends only on the seed and a stable text key."""
    digest = hashlib.sha256("\0".join(key).encode("utf-8")).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[:16], "big")])


def _rounded(values: Any, digits: int = 6) -> np.ndarray:
    """Round to significant digits so that drawn data and JSON are the same numbers."""
    arr = np.asarray(values, dtype=float)
    with np.errstate(divide="ignore"):
        exponents = np.floor(np.log10(np.abs(arr)))
    shift = digits - 1 - np.where(np.isfinite(exponents), exponents, 0.0)
    scaled = np.where(
        shift >= 0, np.rint(arr * 10.0 ** np.maximum(shift, 0)), np.rint(arr / 10.0 ** np.maximum(-shift, 0)),
    )
    return np.where(shift >= 0, scaled / 10.0 ** np.maximum(shift, 0), scaled * 10.0 ** np.maximum(-shift, 0))


def _clean(value: float) -> float:
    """Remove binary floating-point residue from a tick value."""
    return round(float(value), 10)


def _nice_step(span: float, target: int = 5) -> float:
    """A round tick spacing giving about ``target`` intervals over ``span``."""
    raw = span / max(target, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= multiplier * magnitude * (1.0 + 1e-12):
            return multiplier * magnitude
    return 10.0 * magnitude


def _step_decimals(step: float) -> int:
    """Decimals needed to print multiples of ``step`` exactly."""
    for decimals in range(0, 8):
        if abs(round(step, decimals) - step) < 1e-9 * max(step, 1.0):
            return decimals
    return 8


def _format_number(value: float, decimals: int, separator: str) -> str:
    """Tick-label text, using a true minus sign and the chosen decimal separator."""
    text = f"{abs(value):.{decimals}f}"
    is_zero = float(text) == 0.0
    if separator != ".":
        text = text.replace(".", separator)
    return ("−" if value < 0 and not is_zero else "") + text


def _colors(style: PlotStyle, n: int) -> list[str]:
    if style.black_only:
        return ["#000000"] * n
    palette = _PALETTES[style.palette]
    return [palette[i % len(palette)] for i in range(n)]


def emg_peak(t: np.ndarray, mu: float, sigma: float, tau: float) -> np.ndarray:
    """Exponentially modified Gaussian normalised to unit apex height on grid ``t``.

    Uses the scaled complementary error function so that narrow peaks on long time
    axes neither overflow nor produce NaN.
    """
    u = (t - mu) / sigma
    r = sigma / tau
    z = (r - u) / math.sqrt(2.0)
    rising = np.exp(-0.5 * u * u) * special.erfcx(np.maximum(z, 0.0))
    tail = np.exp(np.minimum(0.5 * r * r - u * r, 0.0)) * special.erfc(np.minimum(z, 0.0))
    y = np.where(z >= 0.0, rising, tail)
    return y / y.max()


def elution_volume(molar_mass: np.ndarray, f: float, v_i: float, v_p: float, m_ref: float = 30000.0, nu: float = 0.55) -> np.ndarray:
    """Elution volume across the SEC, critical and LAC regimes.

    The partition coefficient is ``K = exp((f - 1) * (M / m_ref) ** nu)``. ``f < 1``
    gives size exclusion (K falls with M), ``f = 1`` the critical condition (K = 1,
    independent of M) and ``f > 1`` adsorption (K grows with M). This is a qualitative
    model of the three regimes, used only to obtain realistic shapes.
    """
    return v_i + v_p * np.exp((f - 1.0) * (np.asarray(molar_mass, dtype=float) / m_ref) ** nu)


# --- Axis construction -------------------------------------------------------------

T_RV = Title("Retention volume (mL)", quantity="Retention volume", unit="mL")
T_EV = Title("Elution volume (mL)", quantity="Elution volume", unit="mL")
T_VE = Title("V_e (mL)", tex=r"$\mathit{V}_{\mathrm{e}}$ (mL)", quantity="V_e", unit="mL")
T_RT = Title("Retention time (min)", quantity="Retention time", unit="min")
T_TE = Title("t_e / min", tex=r"$\mathit{t}_{\mathrm{e}}$ / min", quantity="t_e", unit="min")
T_DET = Title("Detector response (a.u.)", quantity="Detector response", unit="a.u.")
T_RI = Title("RI signal (mV)", quantity="RI signal", unit="mV")
T_UV = Title("UV absorbance (AU)", quantity="UV absorbance", unit="AU")
T_ELSD = Title("ELSD response (a.u.)", quantity="ELSD response", unit="a.u.")
T_M = Title("Molar mass (g/mol)", quantity="Molar mass", unit="g/mol")
T_M_BR = Title("Molar mass [g/mol]", quantity="Molar mass", unit="g/mol")
T_M_G = Title("M (g mol^-1)", tex=r"$\mathit{M}$ (g mol$^{-1}$)", quantity="M", unit="g mol^-1")
T_MP = Title("M_p (g/mol)", tex=r"$\mathit{M}_{\mathrm{p}}$ (g/mol)", quantity="M_p", unit="g/mol")


def _linear_axis(
    title: Title,
    limits: tuple[float, float],
    step: float,
    style: PlotStyle,
    *,
    minor: int = 1,
    numeric: bool = True,
    tick_marks: bool = True,
    line_drawn: bool = True,
    color: str = "#000000",
) -> AxisSpec:
    """A linear axis with ticks at multiples of ``step``."""
    lo, hi = limits
    first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    ticks = [_clean(k * step) for k in range(first, last + 1)] if tick_marks else []
    digits = _step_decimals(step)
    labels = [_format_number(v, digits, style.decimal) if numeric else "" for v in ticks]
    minors: list[float] = []
    if tick_marks and minor > 0 and style.minor_ticks:
        sub = step / (minor + 1)
        first_minor, last_minor = math.ceil(lo / sub - 1e-9), math.floor(hi / sub + 1e-9)
        minors = [_clean(k * sub) for k in range(first_minor, last_minor + 1) if k % (minor + 1) != 0]
    return AxisSpec(
        title=title,
        scale="linear",
        limits=(float(lo), float(hi)),
        ticks=ticks,
        tick_labels=labels,
        minor_ticks=minors,
        numeric=numeric and bool(ticks),
        line_drawn=line_drawn,
        color=color,
    )


def _log_label(value: float, fmt: str) -> tuple[str, str]:
    """Plain-text and drawn forms of a power-of-ten tick label."""
    k = round(math.log10(value))
    if fmt == "math":
        return f"10^{k}", rf"$10^{{{k}}}$"
    if fmt == "sci":
        return f"1E{k}", f"1E{k}"
    if fmt == "sci_plus":
        return f"1E+{k:02d}", f"1E+{k:02d}"
    if fmt == "thousands":
        text = f"{int(value):,}"
        return text, text
    text = f"{int(value)}"
    return text, text


def _log_axis(
    title: Title,
    limits: tuple[float, float],
    fmt: str = "plain",
    *,
    minor: bool = True,
    color: str = "#000000",
) -> AxisSpec:
    """A log10 axis with major ticks at powers of ten and optional 2..9 minor ticks."""
    lo, hi = limits
    first, last = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    ticks = [10.0**k for k in range(first, last + 1)]
    plain, drawn = zip(*(_log_label(v, fmt) for v in ticks)) if ticks else ((), ())
    minors: list[float] = []
    if minor:
        for k in range(math.floor(math.log10(lo)), last + 1):
            minors.extend(m * 10.0**k for m in range(2, 10) if lo <= m * 10.0**k <= hi)
    return AxisSpec(
        title=title,
        scale="log10",
        limits=(float(lo), float(hi)),
        ticks=ticks,
        tick_labels=list(plain),
        tex_tick_labels=list(drawn),
        minor_ticks=[_clean(v) for v in minors],
        numeric=bool(ticks),
        color=color,
    )


def _signal_axis(
    title: Title,
    data_lo: float,
    data_hi: float,
    style: PlotStyle,
    *,
    numeric: bool = True,
    tick_marks: bool = True,
    line_drawn: bool = True,
) -> AxisSpec:
    """A y axis with margins around the data; numbers only when ``numeric``."""
    span = max(data_hi - data_lo, 1e-12)
    limits = (float(_rounded(data_lo - 0.05 * span)), float(_rounded(data_hi + 0.12 * span)))
    step = _nice_step(limits[1] - limits[0], 5)
    return _linear_axis(title, limits, step, style, numeric=numeric, tick_marks=tick_marks, line_drawn=line_drawn)


def _hide_x_labels(panel: PanelSpec, source: str) -> None:
    """Make this panel's x axis unlabelled, reading its numbers from panel ``source``."""
    axis = panel.x
    panel.x = replace(
        axis, title=Title(""), tick_labels=[""] * len(axis.ticks), tex_tick_labels=None, numeric=False,
        shared_from=source
    )


def _hide_y_axis(panel: PanelSpec, source: str) -> None:
    """Remove this panel's y axis line, ticks and title (shared with panel ``source``)."""
    axis = panel.y
    panel.y = replace(
        axis, title=Title(""), ticks=[], tick_labels=[], minor_ticks=[], tex_tick_labels=None,
        numeric=False, line_drawn=False, shared_from=source,
    )


def _common_y_limits(panels: Sequence[PanelSpec]) -> None:
    """Give all panels the widest y limits among them."""
    lo = min(p.y.limits[0] for p in panels)
    hi = max(p.y.limits[1] for p in panels)
    for panel in panels:
        panel.y = replace(panel.y, limits=(lo, hi))


# --- Panel builders ----------------------------------------------------------------


def _random_peaks(
    rng: np.random.Generator,
    x_range: tuple[float, float],
    n: int,
    sigma: tuple[float, float],
    tau_ratio: tuple[float, float],
    overlap: bool,
    zone: tuple[float, float],
) -> list[Peak]:
    """Peak parameters: packed so that neighbours overlap, or evenly separated."""
    lo, hi = x_range
    span = hi - lo
    z0, z1 = lo + zone[0] * span, lo + zone[1] * span
    sigmas = rng.uniform(*sigma, n)
    taus = sigmas * rng.uniform(*tau_ratio, n)
    if overlap:
        spacing = rng.uniform(2.3, 3.4, n) * sigmas
        spacing[0] = 0.0
        start = float(rng.uniform(z0, max(z0, z1 - float(spacing.sum()) - 3.0 * float(sigmas[-1]))))
        mus = start + np.cumsum(spacing)
    else:
        slot = (z1 - z0) / n
        mus = z0 + slot * (np.arange(n) + 0.5) + rng.uniform(-0.15, 0.15, n) * slot
    heights = rng.uniform(0.35, 1.0, n)
    heights[int(np.argmax(heights))] = 1.0
    return [Peak(float(m), float(s), float(t), float(h)) for m, s, t, h in zip(mus, sigmas, taus, heights)]


def _varied_peak(rng: np.random.Generator, peak: Peak, shift: float) -> Peak:
    """The same peak in a related sample: shifted, slightly jittered and rescaled."""
    return replace(
        peak, mu=peak.mu + shift + float(rng.uniform(-0.1, 0.1)) * peak.sigma,
        height=peak.height * float(rng.uniform(0.75, 1.0)),
    )


def _chrom_panel(
    rng: np.random.Generator,
    style: PlotStyle,
    *,
    x_title: Title,
    x_range: tuple[float, float],
    x_step: float,
    y_title: Title,
    numeric_y: bool = True,
    y_tick_marks: bool = True,
    y_line: bool = True,
    n_traces: int = 1,
    n_peaks: int = 2,
    peaks: Optional[Sequence[Peak]] = None,
    sigma: tuple[float, float] = (0.2, 0.4),
    tau_ratio: tuple[float, float] = (0.3, 0.9),
    overlap: bool = False,
    peak_zone: tuple[float, float] = (0.2, 0.8),
    trace_shift: float = 0.0,
    drift: float = 0.0,
    noise: float = 0.0,
    amplitude: float = 1.0,
    stacked: bool = False,
    stack_gap: float = 1.25,
    labels: Optional[Sequence[str]] = None,
    line_styles: Optional[Sequence[str]] = None,
    legend: Optional[LegendSpec] = None,
    direct_labels: bool = False,
    path_chunks: int = 1,
    panel_id: str = "main",
    printed_label: Optional[str] = None,
) -> PanelSpec:
    """Build a chromatogram panel of EMG traces: single, overlaid or stacked."""
    base = list(peaks) if peaks is not None else _random_peaks(rng, x_range, n_peaks, sigma, tau_ratio, overlap, peak_zone)
    lo, hi = x_range
    span = hi - lo
    n_points = int(np.clip(math.ceil(span / (min(p.sigma for p in base) / 8.0)) + 1, 800, 3200))
    x = _rounded(np.linspace(lo, hi, n_points), 7)
    gap = stack_gap * amplitude
    colors = _colors(style, n_traces)
    styles = list(line_styles) if line_styles is not None else ["solid"] * n_traces
    series: list[SeriesSpec] = []
    annotations: list[Annotation] = []
    y_lo, y_hi = math.inf, -math.inf
    for i in range(n_traces):
        trace_peaks = list(base) if n_traces == 1 else [_varied_peak(rng, p, trace_shift * (i - (n_traces - 1) / 2.0)) for p in base]
        y = np.zeros_like(x)
        for peak in trace_peaks:
            y = y + peak.height * emg_peak(x, peak.mu, peak.sigma, peak.tau)
        y *= amplitude
        if drift:
            s = (x - lo) / span
            y += drift * amplitude * s * (0.6 + 0.4 * s)
        if noise:
            raw = rng.standard_normal(x.size)
            y += noise * amplitude * np.convolve(raw, np.ones(3) / 3.0, mode="same")
        true_trace = _rounded(y)
        offset = float(_rounded(i * gap)) if stacked else None
        drawn = _rounded(true_trace + offset) if stacked else true_trace
        label = labels[i] if labels is not None else None
        series.append(
            SeriesSpec(
                series_id=f"s{i + 1}",
                label=label,
                type="continuous_curve",
                x=x,
                y=drawn,
                color=colors[i],
                line_style=styles[i],
                line_width=style.line_width,
                offset=offset,
                y_true_trace=true_trace if stacked else None,
                peaks=trace_peaks,
                path_chunks=path_chunks,
            )
        )
        y_lo, y_hi = min(y_lo, float(drawn.min())), max(y_hi, float(drawn.max()))
        if direct_labels and label is not None:
            right = hi - 0.02 * span
            baseline = float(np.interp(right, x, drawn))
            annotations.append(
                Annotation(
                    label, right, baseline + 0.07 * max(gap, amplitude), color=colors[i], ha="right", va="bottom",
                    bold=style.bold_titles, role="series_label", series_id=series[-1].series_id,
                )
            )
    y_axis = _signal_axis(y_title, y_lo, y_hi, style, numeric=numeric_y, tick_marks=y_tick_marks, line_drawn=y_line)
    return PanelSpec(
        panel_id=panel_id,
        x=_linear_axis(x_title, x_range, x_step, style),
        y=y_axis,
        series=series,
        expected_class="chromatogram",
        printed_label=printed_label,
        legend=legend or (LegendSpec(location="direct") if direct_labels else LegendSpec()),
        annotations=annotations,
    )


_PS_STANDARDS = (
    580.0, 1050.0, 1990.0, 3250.0, 4920.0, 9130.0, 19600.0, 34800.0, 67500.0, 130000.0, 275000.0, 520000.0,
)
_CRITICAL_MODES: dict[int, tuple[tuple[float, str], ...]] = {
    2: ((0.0, "SEC"), (1.0, "critical")),
    3: ((0.0, "SEC"), (1.0, "critical"), (1.3, "LAC")),
    4: ((0.0, "SEC"), (0.6, "SEC"), (1.0, "critical"), (1.3, "LAC")),
    5: ((0.0, "SEC"), (0.6, "SEC"), (1.0, "critical"), (1.22, "LAC"), (1.42, "LAC")),
}


def _marker_series(
    series_id: str,
    label: Optional[str],
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    marker: str,
    *,
    filled: bool = True,
    size: float = 4.5,
) -> SeriesSpec:
    """A series of symbols with no line."""
    return SeriesSpec(
        series_id=series_id, label=label, type="measured_marker", x=x, y=y, color=color,
        line_style=None, line_width=0.0, marker=marker, marker_filled=filled, marker_size=size,
    )


def _with_connecting_line(marker: SeriesSpec, width: float, line_style: str = "solid") -> list[SeriesSpec]:
    """Return a connecting line followed by the marker series it joins."""
    line_id = f"{marker.series_id}_line"
    marker.connected_by = line_id
    line = SeriesSpec(
        series_id=line_id, label=None, type="connecting_line", x=marker.x, y=marker.y,
        color=marker.color, line_style=line_style, line_width=width, connects=marker.series_id,
    )
    return [line, marker]


def _critical_panel(
    rng: np.random.Generator,
    style: PlotStyle,
    *,
    x_title: Title = T_RV,
    y_title: Title = T_M,
    y_kind: str = "log",  # log | kg | log_m
    y_format: str = "plain",
    m_range: tuple[float, float] = (1000.0, 300000.0),
    m_limits: tuple[float, float] = (500.0, 500000.0),
    n_series: int = 5,
    eluent: tuple[str, str] = ("THF", "ACN"),
    connect: bool = True,
    line_style: str = "solid",
    marker_size: float = 4.5,
    x_factor: float = 1.0,
    x_step: Optional[float] = None,
    x_errors: bool = False,
    alternate_hollow: bool = False,
    legend: Optional[LegendSpec] = None,
    labels_override: Optional[Sequence[str]] = None,
    panel_id: str = "main",
    printed_label: Optional[str] = None,
) -> PanelSpec:
    """Build a molar mass versus elution panel showing SEC, critical and LAC behaviour."""
    critical_point = float(rng.integers(46, 54))
    v_i, v_p = float(rng.uniform(1.8, 2.3)), float(rng.uniform(1.2, 1.6))
    standards = np.array([m for m in _PS_STANDARDS if m_range[0] <= m <= m_range[1]])
    colors = _colors(style, n_series)
    series: list[SeriesSpec] = []
    x_values: list[float] = []
    for i, (f0, mode) in enumerate(_CRITICAL_MODES[n_series]):
        f = 1.0 + float(rng.uniform(-0.012, 0.012)) if mode == "critical" else f0 + float(rng.uniform(-0.03, 0.03))
        volumes = elution_volume(standards, f, v_i, v_p) + rng.normal(0.0, 0.008, standards.size)
        keep = volumes <= v_i + 3.0 * v_p
        masses, volumes = standards[keep], volumes[keep]
        strong = critical_point + (1.0 - f0) / 0.05
        strong_int = int(round(strong))
        label = f"{eluent[0]}/{eluent[1]} {strong_int}/{100 - strong_int}"
        if labels_override is not None:
            label = labels_override[i]
        volumes_plot = _rounded(volumes * x_factor, 5)
        x_values.extend(volumes_plot.tolist())
        if y_kind == "kg":
            y_data = _rounded(masses / 1000.0, 5)
        elif y_kind == "log_m":
            y_data = _rounded(np.log10(masses), 5)
        else:
            y_data = masses.copy()
        hollow = alternate_hollow and i % 2 == 1
        marker = _marker_series(
            f"s{i + 1}", label, volumes_plot, y_data, colors[i], _MARKER_CYCLE[i % len(_MARKER_CYCLE)],
            filled=not hollow, size=marker_size,
        )
        marker.elution_mode = mode
        if x_errors:
            err = _rounded(rng.uniform(0.02, 0.05, volumes.size) * x_factor, 4)
            marker.xerr_low, marker.xerr_high = err, err
        series.extend(
            _with_connecting_line(marker, max(style.line_width * 0.8, 0.5), line_style) if connect else [marker],
        )
    vmin, vmax = min(x_values), max(x_values)
    padding = 0.04 * (vmax - vmin) + (0.06 * x_factor if x_errors else 0.0)
    step = x_step or (0.5 * x_factor if (vmax - vmin) / x_factor <= 6.0 else 1.0 * x_factor)
    x_limits = (_clean(math.floor((vmin - padding) / step) * step), _clean(math.ceil((vmax + padding) / step) * step))
    if y_kind == "kg":
        top = float(np.max([s.y.max() for s in series]))
        y_step = _nice_step(top * 1.1, 5)
        y_axis = _linear_axis(y_title, (0.0, _clean(math.ceil(top * 1.1 / y_step) * y_step)), y_step, style)
    elif y_kind == "log_m":
        y_axis = _linear_axis(y_title, (2.5, 6.0), 0.5, style)
    else:
        y_axis = _log_axis(y_title, m_limits, y_format)
    x_axis = _linear_axis(x_title, x_limits, step, style)
    panel = PanelSpec(
        panel_id=panel_id, x=x_axis, y=y_axis, series=series, expected_class="critical_diagram",
        printed_label=printed_label, legend=legend or LegendSpec(location="in", loc="lower right", framed=style.grid),
    )
    return panel


def _swap_panel_axes(panel: PanelSpec) -> None:
    """Exchange x and y in a panel, for figures that plot molar mass on the x axis."""
    panel.x, panel.y = panel.y, panel.x
    for series in panel.series:
        series.x, series.y = series.y, series.x
        series.xerr_low, series.yerr_low = series.yerr_low, series.xerr_low
        series.xerr_high, series.yerr_high = series.yerr_high, series.xerr_high


# --- Text fragments for captions ---------------------------------------------------


_SEC_COLUMNS = (
    "PLgel Mixed-C, 5 µm, 300 × 7.5 mm",
    "two PSS SDV columns in series, 5 µm, 300 × 8 mm",
    "Styragel HR 4E, 5 µm, 300 × 7.8 mm",
)
_LC_COLUMNS = (
    "Nucleosil C18, 300 Å, 5 µm, 250 × 4.6 mm",
    "Jupiter C18, 300 Å, 5 µm, 250 × 4.6 mm",
    "Zorbax SB-C18, 3.5 µm, 150 × 4.6 mm",
    "plain silica, 300 Å, 5 µm, 250 × 4.6 mm",
)


def _pick(rng: np.random.Generator, options: Sequence[str]) -> str:
    return options[int(rng.integers(0, len(options)))]


def _sec_conditions(rng: np.random.Generator) -> str:
    flow = _pick(rng, ("0.5", "0.8", "1.0"))
    temp = _pick(rng, ("25", "30", "35", "40"))
    return f"column: {_pick(rng, _SEC_COLUMNS)}; eluent: THF; flow rate {flow} mL/min; column temperature {temp} °C"


def _lc_conditions(rng: np.random.Generator, eluent: tuple[str, str] = ("THF", "ACN")) -> str:
    temp = _pick(rng, ("25", "30", "35", "40", "46"))
    return f"stationary phase: {_pick(rng, _LC_COLUMNS)}; mobile phase: {eluent[0]}/{eluent[1]}; column temperature {temp} °C"


def _sample_names(rng: np.random.Generator, n: int) -> list[str]:
    masses = sorted(
        rng.choice(np.array([2.1, 5.0, 8.4, 12.5, 19.6, 23.0, 34.8, 41.0, 67.5]), size=n, replace=False).tolist(),
    )
    return [f"PS {m:g}k" for m in masses]


# --- Recipes: chromatograms --------------------------------------------------------


def _chrom_single(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RV, x_range=(10.0, 30.0), x_step=5.0, y_title=T_RI,
        n_peaks=1, sigma=(0.35, 0.6), tau_ratio=(0.4, 0.9), amplitude=float(rng.uniform(60.0, 180.0)),
        peak_zone=(0.35, 0.65),
    )
    return FigureSpec("chromatogram", "elution_profile", "the SEC elution profile of the polystyrene standard",
                      f"SEC chromatogram of a narrow polystyrene standard ({_sec_conditions(rng)}).", 3.3, 2.5, [panel])


def _chrom_overlap(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(0.0, 30.0), x_step=5.0, y_title=T_UV,
        n_peaks=3, overlap=True, sigma=(0.35, 0.6), tau_ratio=(0.4, 1.0), drift=0.09,
        amplitude=float(rng.uniform(0.3, 0.9)), peak_zone=(0.3, 0.75),
    )
    return FigureSpec("chromatogram", "elution_profile", "the partially resolved peaks of the block copolymer sample",
                      f"HPLC chromatogram of a block copolymer precursor mixture with overlapping peaks ({_lc_conditions(rng)}; detection: UV at 254 nm).", 3.3, 2.56, [panel])


def _chrom_many_peaks(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(2.0, 32.0), x_step=5.0, y_title=T_DET, numeric_y=False,
        n_peaks=5, sigma=(0.15, 0.35), tau_ratio=(0.3, 1.1), drift=0.12, peak_zone=(0.08, 0.92), path_chunks=3,
    )
    return FigureSpec("chromatogram", "elution_profile", "the separation of the five oligomer fractions",
                      f"Gradient HPLC separation of an oligomer mixture ({_lc_conditions(rng)}; detection: ELSD).", 4.4, 2.8, [panel])


def _chrom_overlay_colour(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    names = _sample_names(rng, 4)
    panel = _chrom_panel(
        rng, style, x_title=T_EV, x_range=(12.0, 26.0), x_step=2.0, y_title=T_RI,
        n_traces=4, n_peaks=1, sigma=(0.4, 0.55), tau_ratio=(0.4, 0.8), trace_shift=0.7,
        amplitude=float(rng.uniform(40.0, 120.0)),
        labels=names, peak_zone=(0.22, 0.48), legend=LegendSpec(location="in", loc="upper right", framed=False),
    )
    return FigureSpec("chromatogram", "elution_profile", "the elution profiles of the polystyrene samples",
                      f"Overlaid SEC traces of polystyrene samples of different molar mass ({_sec_conditions(rng)}).", 3.3, 2.6, [panel])


def _chrom_overlay_styles(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    labels = ["as synthesized", "after precipitation", "after fractionation"]
    panel = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(0.0, 20.0), x_step=4.0, y_title=T_UV,
        n_traces=3, n_peaks=2, sigma=(0.3, 0.5), tau_ratio=(0.3, 0.8), trace_shift=0.25,
        amplitude=float(rng.uniform(0.2, 0.7)),
        labels=labels, line_styles=("solid", "dashed", "dotted"), peak_zone=(0.25, 0.7),
        legend=LegendSpec(location="out"),
    )
    return FigureSpec("chromatogram", "elution_profile", "the effect of the purification steps on the elution profile",
                      f"HPLC traces of the crude product and of purified fractions ({_lc_conditions(rng)}).", 4.6, 2.5, [panel])


def _chrom_stacked_colour(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    labels = [
        "PEG$_{2k}$ + PMMA$_{2k}$", "PEG$_{8k}$ + PMMA$_{12k}$", "PEG$_{20k}$ + PMMA$_{23k}$",
        "PEG$_{40k}$ + PMMA$_{41k}$",
    ]
    plain = ["PEG2k + PMMA2k", "PEG8k + PMMA12k", "PEG20k + PMMA23k", "PEG40k + PMMA41k"]
    panel = _chrom_panel(
        rng, style, x_title=T_EV, x_range=(2.0, 5.0), x_step=0.5, y_title=T_DET, numeric_y=False, y_tick_marks=False,
        n_traces=4, n_peaks=2, sigma=(0.05, 0.09), tau_ratio=(0.4, 1.0), peak_zone=(0.08, 0.62), stacked=True,
        stack_gap=0.9,
        labels=plain, direct_labels=True,
    )
    for annotation, tex in zip(panel.annotations, labels):
        annotation.tex = tex
    return FigureSpec("chromatogram", "stacked_elution_profiles", "the elugrams of the PEG and PMMA blends",
                      f"Elugrams of blends of similar molar mass PEG and PMMA at the critical point of PMMA ({_lc_conditions(rng)}; detection: ELSD).", 3.3, 2.9, [panel])


def _chrom_stacked_black(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    labels = [f"{t} min" for t in (5, 15, 30, 60, 120, 240)]
    panel = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(0.0, 40.0), x_step=10.0, y_title=T_DET, numeric_y=False,
        n_traces=6, n_peaks=2, sigma=(0.4, 0.8), tau_ratio=(0.3, 0.9), peak_zone=(0.1, 0.68), trace_shift=0.8,
        stacked=True, stack_gap=0.7,
        labels=labels, direct_labels=True,
    )
    return FigureSpec("chromatogram", "stacked_elution_profiles", "the evolution of the elution profile with polymerization time",
                      f"HPLC traces of samples taken at different polymerization times; traces are offset vertically for clarity ({_lc_conditions(rng)}).", 3.3, 3.5, [panel])


def _chrom_decimal_comma(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RV, x_range=(2.8, 3.8), x_step=0.2, y_title=T_RI,
        n_peaks=2, overlap=True, sigma=(0.018, 0.03), tau_ratio=(0.4, 0.9), amplitude=float(rng.uniform(0.6, 2.4)),
        peak_zone=(0.25, 0.7),
    )
    return FigureSpec("chromatogram", "elution_profile", "the separation of the protonated and deuterated samples",
                      f"Chromatogram of a blend at critical conditions ({_lc_conditions(rng)}; detection: RI).", 3.3, 2.5, [panel])


def _chrom_annotated(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RV, x_range=(2.5, 4.5), x_step=0.5, y_title=T_ELSD, numeric_y=False, y_tick_marks=False,
        n_peaks=2, sigma=(0.05, 0.075), tau_ratio=(0.5, 1.0), peak_zone=(0.28, 0.72),
    )
    trace = panel.series[0]
    trace.color = _colors(style, 2)[1]
    for peak, name in zip(trace.peaks, ("d-PS Mp=15900", "h-PS Mp=19640")):
        window = np.abs(trace.x - peak.mu) < 2.0 * peak.sigma
        apex = int(np.argmax(trace.y[window]))
        panel.annotations.append(
            Annotation(
                name, float(trace.x[window][apex]), float(trace.y[window][apex]) + 0.03, color=trace.color,
                ha="center", va="bottom", role="peak_label", series_id=trace.series_id, size_scale=0.95,
            )
        )
    panel.annotations.append(
        Annotation("(A)", float(trace.x[20]), float(panel.y.limits[1]) * 0.93, ha="left", va="top", bold=True),
    )
    late = trace.peaks[1]
    tip = int(np.argmin(np.abs(trace.x - (late.mu + 2.2 * late.sigma))))
    panel.annotations.append(
        Annotation("PMMA", 4.05, float(trace.y[tip]) + 0.3, color=trace.color, ha="left", va="bottom",
                   arrow_to=(float(trace.x[tip]) + 0.02, float(trace.y[tip]) + 0.03), size_scale=0.95)
    )
    panel.guides.append(float(_rounded(trace.peaks[1].mu, 4)))
    return FigureSpec("chromatogram", "elution_profile", "the elution of the blend components",
                      f"HPLC chromatogram of a blend measured at the critical conditions of h-PS ({_lc_conditions(rng)}); the dashed line marks the critical elution volume.", 3.3, 2.7, [panel])


def _chrom_thin(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(0.0, 60.0), x_step=10.0,
        y_title=Title("UV signal (mAU)", quantity="UV signal", unit="mAU"),
        n_peaks=4, sigma=(0.5, 0.9), tau_ratio=(0.3, 1.0), drift=0.05, amplitude=float(rng.uniform(150.0, 900.0)),
    )
    return FigureSpec("chromatogram", "elution_profile", "the elution profile recorded with UV detection",
                      f"Chromatogram recorded at 270 nm ({_lc_conditions(rng)}).", 3.3, 2.4, [panel])


def _chrom_noisy(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_VE, x_range=(14.0, 30.0), x_step=2.0, y_title=T_RI,
        n_peaks=2, sigma=(0.45, 0.7), tau_ratio=(0.4, 0.8), noise=0.012, amplitude=float(rng.uniform(4.0, 30.0)),
        peak_zone=(0.2, 0.62),
    )
    return FigureSpec("chromatogram", "elution_profile", "the low-concentration SEC trace",
                      f"SEC trace of a dilute sample showing detector noise ({_sec_conditions(rng)}).", 3.3, 2.5, [panel])


def _chrom_x_only(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RV, x_range=(2.0, 8.0), x_step=1.0, y_title=T_ELSD, numeric_y=False, y_tick_marks=False,
        y_line=False,
        n_peaks=3, sigma=(0.08, 0.16), tau_ratio=(0.3, 0.9), peak_zone=(0.2, 0.8),
    )
    return FigureSpec("chromatogram", "elution_profile", "the elution profile of the triblock copolymer",
                      f"LCCC chromatogram of the triblock copolymer ({_lc_conditions(rng)}).", 3.3, 2.3, [panel])


# --- Recipes: critical diagrams ----------------------------------------------------


_CD_TEXT = "the dependence of molar mass on elution volume for different eluent compositions"


def _cd_caption(rng: np.random.Generator, eluent: tuple[str, str] = ("THF", "ACN")) -> str:
    return f"Critical diagram of molar mass versus retention volume at different eluent compositions, showing SEC, critical and LAC behaviour ({_lc_conditions(rng, eluent)})."


def _cd_log_plain(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(rng, style, m_limits=(500.0, 500000.0), n_series=5)
    return FigureSpec("critical_diagram", "critical_diagram_log_m", _CD_TEXT, _cd_caption(rng), 3.3, 3.0, [panel])


def _cd_log_math(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, y_title=T_M_G, y_format="math", m_limits=(1000.0, 1000000.0), n_series=4, alternate_hollow=True,
        legend=LegendSpec(location="out"),
    )
    return FigureSpec("critical_diagram", "critical_diagram_log_m", _CD_TEXT, _cd_caption(rng), 4.8, 3.0, [panel])


def _cd_few_labels(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, m_range=(4900.0, 100000.0), m_limits=(4000.0, 110000.0), n_series=3, marker_size=3.0,
        legend=LegendSpec(location="caption"),
    )
    symbols = _caption_symbols(panel)
    return FigureSpec("critical_diagram", "critical_diagram_log_m", _CD_TEXT,
                      f"Plot of molar mass versus retention volume; mobile phase: {symbols} ({_lc_conditions(rng)}).", 3.3, 2.6, [panel])


def _cd_one_label(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, m_range=(3000.0, 60000.0), m_limits=(2500.0, 70000.0), n_series=3, marker_size=3.5,
        legend=LegendSpec(location="caption"),
    )
    symbols = _caption_symbols(panel)
    return FigureSpec("critical_diagram", "critical_diagram_log_m", _CD_TEXT,
                      f"Critical diagram of molar mass versus retention volume; mobile phase: {symbols} ({_lc_conditions(rng)}).", 3.3, 2.7, [panel])


def _cd_linear_kg(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    title = Title("M (kg/mol)", tex=r"$\mathit{M}$ (kg/mol)", quantity="M", unit="kg/mol")
    panel = _critical_panel(
        rng, style, y_kind="kg", y_title=title, m_range=(5000.0, 275000.0), n_series=4,
        legend=LegendSpec(location="in", loc="upper right"),
    )
    return FigureSpec("critical_diagram", "critical_diagram_linear_m", _CD_TEXT, _cd_caption(rng), 3.3, 2.8, [panel])


def _cd_multiplier(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    title = Title(
        "M x 10^-3 (g/mol)", tex=r"$\mathit{M}$ $\times$ 10$^{-3}$ (g/mol)", quantity="M", unit="g/mol",
        multiplier="x 10^-3",
    )
    panel = _critical_panel(
        rng, style, y_kind="kg", y_title=title, m_range=(4900.0, 130000.0), n_series=3,
        legend=LegendSpec(location="out"),
    )
    return FigureSpec("critical_diagram", "critical_diagram_linear_m", _CD_TEXT, _cd_caption(rng), 4.6, 2.7, [panel])


def _cd_swapped(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, m_limits=(500.0, 500000.0), n_series=4, y_format="plain", x_title=T_VE,
        legend=LegendSpec(location="in", loc="upper center", ncol=2),
    )
    _swap_panel_axes(panel)
    return FigureSpec("critical_diagram", "critical_diagram_swapped", _CD_TEXT, _cd_caption(rng), 3.5, 2.8, [panel])


def _cd_log_m_axis(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    title = Title("log M", tex=r"log $\mathit{M}$", quantity="M", is_log_quantity=True)
    panel = _critical_panel(
        rng, style, y_kind="log_m", y_title=title,
        x_title=Title("elution volume, Ve (mL)", quantity="elution volume", unit="mL"), n_series=4,
        alternate_hollow=True, legend=LegendSpec(location="out"), line_style="dashed",
    )
    return FigureSpec("critical_diagram", "critical_diagram_log_m", _CD_TEXT, _cd_caption(rng), 5.0, 3.1, [panel])


def _cd_caption_legend(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, y_title=T_MP, m_limits=(1000.0, 1000000.0), y_format="sci", n_series=3,
        legend=LegendSpec(location="caption"),
    )
    symbols = _caption_symbols(panel)
    return FigureSpec("critical_diagram", "critical_diagram_log_m", _CD_TEXT,
                      f"Molar mass versus elution volume at {symbols} ({_lc_conditions(rng)}).", 3.3, 2.8, [panel])


def _cd_direct_labels(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, x_title=Title("RT (sec)", quantity="RT", unit="sec"), y_title=Title("M", quantity="M"),
        m_range=(19000.0, 520000.0), m_limits=(10000.0, 1000000.0), n_series=4, marker_size=1.8, x_factor=120.0,
        x_step=100.0,
        labels_override=("1", "2", "3", "4"), legend=LegendSpec(location="direct"),
    )
    for i, series in enumerate(s for s in panel.series if s.type == "measured_marker"):
        top = int(np.argmax(series.y))
        panel.annotations.append(
            Annotation(series.label or str(i + 1), float(series.x[top]), float(series.y[top]) * 1.12, ha="center",
            va="bottom", role="series_label", series_id=series.series_id),
        )
    return FigureSpec(
        "critical_diagram", "critical_diagram_log_m", _CD_TEXT,
        f"Critical diagram of molar mass, M, versus retention time; mobile phase compositions 1 to 4 span the SEC and LAC regimes ({_lc_conditions(rng)}).",
        3.3, 3.3, [panel],
    )


def _cd_comma_sci(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, m_limits=(1000.0, 1000000.0), y_format="sci_plus", n_series=4, eluent=("MEK", "cyclohexane"),
        legend=LegendSpec(location="out", framed=True),
    )
    return FigureSpec(
        "critical_diagram", "critical_diagram_log_m", _CD_TEXT, _cd_caption(rng, ("MEK", "cyclohexane")), 5.0, 2.9,
        [panel],
    )


def _cd_markers_only(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, m_limits=(500.0, 500000.0), y_title=T_M_BR, y_format="thousands", n_series=3, connect=False,
        eluent=("ACN", "water"), legend=LegendSpec(location="in", loc="upper right"),
    )
    return FigureSpec(
        "critical_diagram", "critical_diagram_log_m", _CD_TEXT, _cd_caption(rng, ("ACN", "water")), 3.3, 2.8, [panel],
    )


_SYMBOLS_FILLED = {"circle": "●", "square": "■", "triangle_up": "▲", "triangle_down": "▼", "diamond": "◆"}
_SYMBOLS_HOLLOW = {"circle": "○", "square": "□", "triangle_up": "△", "triangle_down": "▽", "diamond": "◇"}


def _caption_symbols(panel: PanelSpec) -> str:
    """Name each marker series in the caption with a Unicode symbol, as journals do."""
    parts = []
    for series in panel.series:
        if series.type == "measured_marker" and series.marker is not None:
            table = _SYMBOLS_FILLED if series.marker_filled else _SYMBOLS_HOLLOW
            parts.append(f"({table.get(series.marker, chr(0x25cf))}) {series.label}")
    return ", ".join(parts)


# --- Recipes: calibration ----------------------------------------------------------


_CAL_TEXT = "the SEC calibration curve obtained with polystyrene standards"


def _calibration_panel(rng: np.random.Generator, style: PlotStyle, y_kind: str, fmt: str, title: Title, hollow: bool) -> tuple[PanelSpec, float]:
    """Build a calibration panel: standards as markers and a fitted cubic line.

    Returns the panel and the coefficient of determination of the fit.
    """
    colors = _colors(style, 2)
    volumes = np.sort(rng.uniform(13.0, 25.5, 11))
    volumes = np.clip(volumes + np.linspace(-0.5, 0.5, volumes.size), 12.8, 25.8)
    dv = volumes - 19.2
    log_m = 4.75 - 0.30 * dv - 0.004 * dv**2 - 0.0015 * dv**3 + rng.normal(0.0, 0.012, volumes.size)
    masses = _rounded(10.0**log_m, 3)
    fit = np.polyfit(dv, np.log10(masses), 3)
    grid = _rounded(np.linspace(volumes.min(), volumes.max(), 400), 6)
    fitted_log = np.polyval(fit, grid - 19.2)
    residual = np.log10(masses) - np.polyval(fit, dv)
    r_squared = 1.0 - float(np.sum(residual**2) / np.sum((np.log10(masses) - np.log10(masses).mean()) ** 2))
    x_points, x_grid = _rounded(volumes, 5), grid
    if y_kind == "log_m":
        y_points, y_fit = _rounded(np.log10(masses), 5), _rounded(fitted_log, 5)
    else:
        y_points, y_fit = masses, _rounded(10.0**fitted_log, 6)
    markers = _marker_series(
        "s1", "PS standards", x_points, y_points, colors[0], "circle", filled=not hollow, size=5.0,
    )
    line = SeriesSpec(
        "s2", "cubic fit", "fitted_line", x_grid, y_fit, color=colors[1] if not style.black_only else "#000000",
        line_width=style.line_width, line_style="solid",
    )
    x_axis = _linear_axis(T_EV, (12.0, 27.0), 3.0, style)
    if y_kind == "log_m":
        y_axis = _linear_axis(title, (2.0, 7.0), 1.0, style)
    else:
        y_axis = _log_axis(title, (100.0, 10000000.0), fmt)
    panel = PanelSpec(
        "main", x_axis, y_axis, [line, markers], "other",
        legend=LegendSpec(location="in", loc="upper right", framed=style.grid),
    )
    return panel, r_squared


def _cal_log_plain(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel, r2 = _calibration_panel(rng, style, "log", "plain", T_M, False)
    panel.annotations.append(Annotation(f"R² = {r2:.4f}", 13.0, 500.0, ha="left", va="bottom"))
    return FigureSpec(
        "other", "sec_calibration_curve", _CAL_TEXT,
        f"SEC calibration curve of polystyrene standards with a cubic fit ({_sec_conditions(rng)}).", 3.3, 2.8,
        [panel], acceptable_classes=("other", "uncertain"),
    )


def _cal_log_math(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel, _ = _calibration_panel(rng, style, "log", "math", T_M_G, True)
    return FigureSpec(
        "other", "sec_calibration_curve", _CAL_TEXT,
        f"Conventional calibration of the SEC system ({_sec_conditions(rng)}).", 3.3, 2.7, [panel],
        acceptable_classes=("other", "uncertain"),
    )


def _cal_log_m(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    title = Title("log M", tex=r"log $\mathit{M}$", quantity="M", is_log_quantity=True)
    panel, _ = _calibration_panel(rng, style, "log_m", "plain", title, False)
    return FigureSpec(
        "other", "sec_calibration_curve", _CAL_TEXT,
        f"Log M versus elution volume with a third order polynomial fit ({_sec_conditions(rng)}).", 3.3, 2.7, [panel],
        acceptable_classes=("other", "uncertain"),
    )


# --- Recipes: secondary axes -------------------------------------------------------


def _sec_mals_log(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_EV, x_range=(12.0, 24.0), x_step=2.0, y_title=T_RI, numeric_y=False, y_tick_marks=False,
        n_peaks=1, sigma=(0.55, 0.8), tau_ratio=(0.4, 0.7), peak_zone=(0.4, 0.6),
    )
    trace = panel.series[0]
    keep = trace.y > 0.05 * trace.y.max()
    v = trace.x[keep]
    centre = trace.peaks[0].mu
    log_m = 5.3 - 0.33 * (v - centre) + 0.012 * np.cumsum(rng.normal(0.0, 0.12, v.size)) / math.sqrt(v.size)
    colour = "#0000FF" if not style.black_only else "#000000"
    panel.y2 = _log_axis(T_M, (1000.0, 10000000.0), "math", color=colour)
    panel.series.append(
        SeriesSpec("s2", "Molar mass", "continuous_curve", v, _rounded(10.0**log_m, 5), color=colour,
        y_axis="secondary", line_width=style.line_width * 1.3),
    )
    return FigureSpec("chromatogram", "sec_mals_overlay", "the RI trace together with the molar mass obtained from light scattering",
                      f"SEC-MALS analysis: RI trace (left axis) and molar mass across the peak (right axis) ({_sec_conditions(rng)}).", 3.5, 2.7, [panel])


def _sec_mals_linear(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RV, x_range=(14.0, 26.0), x_step=2.0, y_title=T_RI,
        n_peaks=1, sigma=(0.6, 0.85), tau_ratio=(0.4, 0.7), amplitude=float(rng.uniform(30.0, 120.0)),
        peak_zone=(0.4, 0.6),
    )
    trace = panel.series[0]
    centre, sigma = trace.peaks[0].mu, trace.peaks[0].sigma
    v = _rounded(np.arange(centre - 1.8 * sigma, centre + 2.6 * sigma, 0.2), 5)
    m_kg = _rounded(10.0 ** (5.0 - 0.3 * (v - centre) + rng.normal(0.0, 0.004, v.size)) / 1000.0, 4)
    colour = "#C00000" if not style.black_only else "#000000"
    top = float(m_kg.max()) * 1.2
    step = _nice_step(top, 5)
    panel.y2 = _linear_axis(
        Title("Mw (kg/mol)", tex=r"$\mathit{M}_{\mathrm{w}}$ (kg/mol)", quantity="M_w", unit="kg/mol"),
        (0.0, _clean(math.ceil(top / step) * step)), step, style, color=colour,
    )
    panel.series.append(_marker_series("s2", "Mw", v, m_kg, colour, "circle", filled=False, size=3.5))
    panel.series[-1].y_axis = "secondary"
    return FigureSpec("chromatogram", "sec_mals_overlay", "the RI trace and the weight-average molar mass across the peak",
                      f"SEC trace with Mw values from light scattering on the right axis ({_sec_conditions(rng)}).", 3.5, 2.7, [panel])


def _gradient_profile(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(0.0, 35.0), x_step=5.0, y_title=T_ELSD, numeric_y=False,
        n_peaks=3, sigma=(0.25, 0.45), tau_ratio=(0.3, 0.8), peak_zone=(0.2, 0.68),
    )
    t = panel.series[0].x
    program = np.interp(t, [0.0, 5.0, 25.0, 30.0, 30.5, 35.0], [5.0, 5.0, 95.0, 95.0, 5.0, 5.0])
    colour = "#0000FF" if not style.black_only else "#000000"
    panel.y2 = _linear_axis(Title("MTBE (wt%)", quantity="MTBE", unit="wt%"), (0.0, 100.0), 20.0, style, color=colour)
    panel.series.append(
        SeriesSpec("s2", "gradient program", "continuous_curve", t, _rounded(program, 5), color=colour,
        y_axis="secondary", line_style="dashed", line_width=style.line_width),
    )
    return FigureSpec("chromatogram", "gradient_overlay", "the gradient separation and the solvent program",
                      f"Gradient HPLC chromatogram with the solvent program on the right axis ({_lc_conditions(rng, ('n-heptane', 'MTBE'))}).", 3.5, 2.7, [panel])


# --- Recipes: multi-panel ----------------------------------------------------------


def _mixed_class(panels: Sequence[PanelSpec]) -> str:
    classes = {p.expected_class for p in panels}
    for name in ("critical_diagram", "chromatogram"):
        if name in classes:
            return name
    return "other"


def _mp_side_chrom_cd(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    names = ["PEG 2k", "PEG 8k", "PEG 20k", "PEG 40k"]
    left = _chrom_panel(
        rng, style, x_title=T_EV, x_range=(2.0, 5.0), x_step=0.5, y_title=T_DET, numeric_y=False, y_tick_marks=False,
        n_traces=4, n_peaks=2, sigma=(0.05, 0.09), tau_ratio=(0.4, 1.0), peak_zone=(0.08, 0.6), stacked=True,
        stack_gap=0.95,
        labels=names, direct_labels=True, panel_id="A", printed_label="(A)",
    )
    right = _critical_panel(
        rng, style, x_title=T_EV, y_title=T_M, m_range=(1000.0, 67500.0), m_limits=(500.0, 100000.0), n_series=2,
        marker_size=4.0, labels_override=("PEG", "PMMA"), panel_id="B", printed_label="(B)",
    )
    # Each clause describes its own panel, as a real caption does: the critical wording that makes (B) a critical
    # diagram stands in clause (B), not only in clause (A) about the chromatograms.
    return FigureSpec(_mixed_class([left, right]), "chromatogram_and_critical_diagram", "the elugrams of the blends and the elution volumes of both polymers",
                      f"(A) Elugrams of blends of similar molar mass PEG and PMMA at the critical point of PMMA; (B) molar mass versus elution volume for both polymers at the critical point of PMMA ({_lc_conditions(rng)}).", 6.9, 2.7, [left, right], Arrangement(1, 2))


def _mp_grid_stacked(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panels = []
    for i, letter in enumerate("ABCD"):
        names = [f"MeO-PEO {k}k" for k in (2, 5, 10)] + [f"SBC-{i + 1}"]
        panels.append(
            _chrom_panel(
                rng, style, x_title=T_EV, x_range=(1.0, 4.0), x_step=1.0, y_title=T_ELSD, numeric_y=False,
                y_tick_marks=False,
                n_traces=4, n_peaks=2, sigma=(0.05, 0.1), tau_ratio=(0.4, 1.0), peak_zone=(0.3, 0.75), stacked=True,
                stack_gap=0.95,
                labels=names, direct_labels=False, panel_id=letter, printed_label=f"({letter})",
            )
        )
        panel = panels[-1]
        panel.legend = LegendSpec(location="direct")
        for series, name in zip(panel.series, names):
            base = float(series.offset or 0.0)
            panel.annotations.append(
                Annotation(name, 1.05, base + 0.1, color=series.color, ha="left", va="bottom", bold=True,
                size_scale=0.9, role="series_label", series_id=series.series_id),
            )
    return FigureSpec("chromatogram", "stacked_elution_profiles", "the elugrams of the star block copolymers and their blends",
                      f"Elugrams of block copolymers and their blends at the critical conditions of MeO-PEO; panels (A) to (D) correspond to the samples in Table 1 ({_lc_conditions(rng)}; detection: ELSD).", 6.9, 5.3, panels, Arrangement(2, 2))


def _mp_shared_x(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    letters = ("a", "b", "c")
    panels = []
    for letter in letters:
        panels.append(
            _chrom_panel(
                rng, style, x_title=T_TE, x_range=(16.0, 28.0), x_step=2.0, y_title=T_RI,
                n_traces=2, n_peaks=2, sigma=(0.3, 0.45), tau_ratio=(0.4, 0.8), peak_zone=(0.2, 0.72),
                trace_shift=0.25,
                amplitude=float(rng.uniform(20.0, 80.0)), panel_id=letter, printed_label=f"({letter})",
            )
        )
    for panel in panels[:-1]:
        _hide_x_labels(panel, letters[-1])
    return FigureSpec("chromatogram", "elution_profile", "the SEC curves of the three series of polyaddition products",
                      f"SEC curves of polyaddition products prepared at different concentrations: (a) low, (b) intermediate and (c) high molar mass macromonomer ({_sec_conditions(rng)}).", 3.3, 5.0, panels, Arrangement(3, 1, share_x=True))


def _mp_grid_cd(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panels = [
        _critical_panel(rng, style, x_title=T_RV, y_title=T_M, m_limits=(1000.0, 1000000.0), n_series=3, marker_size=3.5,
                        panel_id=str(i), printed_label=f"{i})", legend=LegendSpec(location="in", loc="upper right"))
        for i in range(1, 5)
    ]
    return FigureSpec(
        "critical_diagram", "critical_diagram_log_m", _CD_TEXT,
        f"Critical diagrams for four polymers (1 to 4) on the same stationary phase ({_lc_conditions(rng)}).", 6.8,
        5.2, panels, Arrangement(2, 2),
    )


def _mp_row_three(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    first = _chrom_panel(
        rng, style, x_title=T_RV, x_range=(2.0, 6.0), x_step=1.0, y_title=T_DET, numeric_y=False, n_peaks=2,
        sigma=(0.08, 0.14), panel_id="a", printed_label="a)",
    )
    second = _critical_panel(
        rng, style, m_limits=(1000.0, 1000000.0), n_series=3, marker_size=3.5, x_step=1.0, panel_id="b",
        printed_label="b)", legend=LegendSpec(location="none"),
    )
    calibration, _ = _calibration_panel(rng, style, "log", "plain", T_M, False)
    calibration.panel_id, calibration.printed_label, calibration.legend = "c", "c)", LegendSpec()
    panels = [first, second, calibration]
    for panel in panels:
        panel.label_inside = False
    for series in second.series + calibration.series:
        series.label = None
    return FigureSpec(_mixed_class(panels), "chromatogram_and_critical_diagram", "the elution profile, the critical diagram and the calibration",
                      f"a) Elution profile at the critical point; b) critical diagram; c) SEC calibration curve ({_lc_conditions(rng)}).", 6.9, 2.4, panels, Arrangement(1, 3))


# --- Recipes: error bars and fits --------------------------------------------------


def _err_cd(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panel = _critical_panel(
        rng, style, m_limits=(1000.0, 1000000.0), n_series=3, x_errors=True,
        legend=LegendSpec(location="in", loc="upper right", framed=True),
    )
    return FigureSpec(
        "critical_diagram", "critical_diagram_log_m", _CD_TEXT,
        f"Critical diagram with error bars showing the standard deviation of three injections ({_lc_conditions(rng)}).",
        3.3, 2.9, [panel],
    )


def _err_mn_conversion(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    colors = _colors(style, 3)
    conversion = _rounded(np.sort(rng.uniform(8.0, 92.0, 8)), 4)
    slope = float(rng.uniform(0.35, 0.6))
    mn = _rounded(1.2 + slope * conversion + rng.normal(0.0, 0.5, conversion.size), 4)
    err = _rounded(rng.uniform(0.6, 1.8, conversion.size), 3)
    fit = np.polyfit(conversion, mn, 1)
    fit_x = _rounded(np.array([conversion.min(), conversion.max()]), 5)
    fit_line = _rounded(np.polyval(fit, fit_x), 6)
    points = _marker_series("s1", "experimental", conversion, mn, colors[1], "square", size=5.0)
    points.yerr_low, points.yerr_high = err, err
    line = SeriesSpec(
        "s2", "linear fit", "fitted_line", fit_x, fit_line, color=colors[0], line_width=style.line_width,
    )
    top = float((mn + err).max()) * 1.12
    step = _nice_step(top, 5)
    x_axis = _linear_axis(Title("Conversion (%)", quantity="Conversion", unit="%"), (0.0, 100.0), 20.0, style)
    y_axis = _linear_axis(
        Title("M_n (kg/mol)", tex=r"$\mathit{M}_{\mathrm{n}}$ (kg/mol)", quantity="M_n", unit="kg/mol"),
        (0.0, _clean(math.ceil(top / step) * step)), step, style,
    )
    panel = PanelSpec(
        "main", x_axis, y_axis, [line, points], "other", legend=LegendSpec(location="in", loc="lower right"),
    )
    return FigureSpec("other", "xy_markers_fit", "the linear increase of the number-average molar mass with conversion",
                      f"Evolution of Mn with monomer conversion; error bars show the standard deviation of three determinations and the line is a linear fit ({_sec_conditions(rng)}).", 3.3, 2.6, [panel])


def _fit_lss(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    colors = _colors(style, 3)
    series: list[SeriesSpec] = []
    tops: list[float] = []
    for i, name in enumerate(("oligomer 3-mer", "oligomer 5-mer", "oligomer 7-mer")):
        phi = _rounded(np.linspace(0.5, 0.9, 6), 4)
        log_kw = 1.5 + 0.55 * i + float(rng.uniform(-0.1, 0.1))
        s_value = 2.8 + 0.7 * i
        log_k = _rounded(log_kw - s_value * phi + rng.normal(0.0, 0.02, phi.size), 5)
        fit = np.polyfit(phi, log_k, 1)
        line_x = _rounded(np.array([phi.min(), phi.max()]), 4)
        line_y = _rounded(np.polyval(fit, line_x), 5)
        series.append(
            SeriesSpec(f"s{2 * i + 2}", f"fit {i + 1}", "fitted_line", line_x, line_y, color=colors[i],
            line_width=style.line_width, line_style="solid"),
        )
        series.append(_marker_series(f"s{2 * i + 1}", name, phi, log_k, colors[i], _MARKER_CYCLE[i], size=5.0))
        tops.extend([float(log_k.max()), float(log_k.min()), float(line_y.max()), float(line_y.min())])
    x_axis = _linear_axis(Title("volume fraction of THF", quantity="volume fraction of THF"), (0.4, 1.0), 0.1, style)
    hi, lo = max(tops), min(tops)
    y_step = _nice_step(hi - lo, 5)
    y_axis = _linear_axis(
        Title("log k", tex=r"log $\mathit{k}$", quantity="k", is_log_quantity=True),
        (_clean(math.floor((lo - 0.05) / y_step) * y_step), _clean(math.ceil((hi + 0.05) / y_step) * y_step)), y_step,
        style,
    )
    panel = PanelSpec("main", x_axis, y_axis, series, "other", legend=LegendSpec(location="in", loc="upper right"))
    return FigureSpec("other", "xy_markers_fit", "the linear dependence of the retention factor on the mobile phase composition",
                      f"Linear solvent strength plots for oligomers of different length ({_lc_conditions(rng)}).", 3.3, 2.7, [panel])


# --- Recipes: inset and broken axes ------------------------------------------------


def _inset_zoom(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    x_range = (2.0, 14.0)
    main_peak = Peak(float(rng.uniform(4.5, 5.4)), float(rng.uniform(0.18, 0.26)), float(rng.uniform(0.1, 0.18)), 1.0)
    small_a = Peak(float(rng.uniform(8.6, 9.0)), 0.15, 0.08, 0.06)
    small_b = Peak(float(rng.uniform(10.2, 10.6)), 0.17, 0.09, 0.045)
    main = _chrom_panel(
        rng, style, x_title=T_RT, x_range=x_range, x_step=2.0, y_title=T_DET, numeric_y=False,
        peaks=[main_peak, small_a, small_b],
    )
    trace = main.series[0]
    keep = (trace.x >= 7.5) & (trace.x <= 12.0)
    inset_y_lo, inset_y_hi = float(trace.y[keep].min()), float(trace.y[keep].max())
    inset_style = replace(style, font_size=style.font_size - 1.5, minor_ticks=False)
    inset_trace = SeriesSpec(
        "s1", None, "continuous_curve", trace.x[keep], trace.y[keep], color=trace.color, line_width=trace.line_width,
        line_style=trace.line_style,
    )
    inset = PanelSpec(
        "inset",
        _linear_axis(Title(""), (7.5, 12.0), 1.5, inset_style, numeric=True),
        _signal_axis(Title(""), inset_y_lo, inset_y_hi, inset_style, numeric=True),
        [inset_trace], "chromatogram", inset_of="main", inset_rect=(0.5, 0.42, 0.46, 0.5),
    )
    return FigureSpec("chromatogram", "elution_profile", "the main peak and an enlarged view of the minor components",
                      f"LCCC chromatogram of the crude product; the inset shows an enlarged view of the minor components eluting after the main peak ({_lc_conditions(rng)}).", 3.5, 2.8, [main, inset])


def _broken_repeated(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    panels: list[PanelSpec] = []
    letters = ("A", "B", "C")
    for letter in letters:
        panel = _chrom_panel(
            rng, style, x_title=Title("RT (sec)", quantity="RT", unit="sec"), x_range=(150.0, 700.0), x_step=200.0,
            y_title=Title("RI-Response", quantity="RI-Response"), numeric_y=False, y_tick_marks=False,
            n_traces=2, n_peaks=1, sigma=(9.0, 13.0), tau_ratio=(0.3, 0.7), peak_zone=(0.35, 0.65), stacked=True,
            stack_gap=1.1,
            panel_id=letter, printed_label=letter,
        )
        panel.segment_of = "main"
        panels.append(panel)
    _common_y_limits(panels)
    middle = panels[len(panels) // 2]
    middle.x = replace(middle.x, title=Title("RT (sec)", quantity="RT", unit="sec"))
    for side in (panels[0], panels[-1]):
        side.x = replace(side.x, title=Title(""))
    for panel in panels[1:]:
        _hide_y_axis(panel, letters[0])
    return FigureSpec("chromatogram", "stacked_elution_profiles", "the chromatograms of the three block copolymers in two chromatographic modes",
                      f"Chromatograms of the block copolymers B1 (A), B2 (B) and B3 (C) in different chromatographic modes ({_lc_conditions(rng)}).", 4.2, 3.0, panels, Arrangement(1, 3, broken=True))


def _broken_gap(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    peaks_left = [Peak(float(rng.uniform(4.0, 5.0)), 0.2, 0.12, 1.0)]
    peaks_right = [Peak(float(rng.uniform(21.0, 22.0)), 0.3, 0.2, 0.5)]
    left = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(2.0, 8.0), x_step=2.0, y_title=T_UV, peaks=peaks_left, amplitude=0.8,
        panel_id="s1",
    )
    right = _chrom_panel(
        rng, style, x_title=T_RT, x_range=(19.0, 25.0), x_step=2.0, y_title=T_UV, peaks=peaks_right, amplitude=0.8,
        panel_id="s2",
    )
    _common_y_limits([left, right])
    lo, hi = left.y.limits
    left.y = _linear_axis(T_UV, (lo, hi), _nice_step(hi - lo, 5), style)
    left.segment_of = right.segment_of = "main"
    left.x = replace(left.x, title=Title(""))
    right.x = replace(right.x, title=Title(""))
    _hide_y_axis(right, "s1")
    return FigureSpec("chromatogram", "elution_profile", "the two groups of peaks, with the empty part of the time axis removed",
                      f"Chromatogram with a broken time axis; retention times between the two segments contain no peaks ({_lc_conditions(rng)}).", 4.0, 2.5, [left, right], Arrangement(1, 2, broken=True, break_marks=True))


# --- Recipes: negative controls ----------------------------------------------------


def _neg_mwd(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    x = _rounded(np.logspace(3.0, 6.47, 1400), 7)
    colors = _colors(style, 3)
    labels = ["precursor", "copolymer", "fractionated"]
    series = []
    for i, (centre, width) in enumerate(((4.1, 0.18), (4.65, 0.22), (4.8, 0.14))):
        c = centre + float(rng.uniform(-0.05, 0.05))
        y = _rounded(np.exp(-((np.log10(x) - c) ** 2) / (2.0 * width**2)), 6)
        series.append(
            SeriesSpec(f"s{i + 1}", labels[i], "continuous_curve", x, y, color=colors[i], line_width=style.line_width,
            line_style=("solid", "dashed", "solid")[i]),
        )
    x_axis = _log_axis(Title("Molar mass (g/mol)", quantity="Molar mass", unit="g/mol"), (1000.0, 3000000.0), "math")
    y_axis = _linear_axis(
        Title("dw/dlog M", tex=r"d$\mathit{w}$/dlog $\mathit{M}$", quantity="dw/dlogM"), (0.0, 1.2), 0.2, style,
        minor=1,
    )
    panel = PanelSpec("main", x_axis, y_axis, series, "other", legend=LegendSpec(location="in", loc="upper left"))
    return FigureSpec("other", "molar_mass_distribution", "the molar mass distributions of the products",
                      f"Molar mass distributions obtained from SEC ({_sec_conditions(rng)}).", 3.3, 2.6, [panel])


def _neg_ms(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    n = np.arange(16, 58)
    mz = _rounded(n * 104.15 + 22.99, 7)
    centre = float(rng.uniform(28.0, 36.0))
    intensity = np.exp(-((n - centre) ** 2) / (2.0 * rng.uniform(7.0, 10.0) ** 2))
    intensity = _rounded(100.0 * intensity * rng.uniform(0.85, 1.0, n.size), 5)
    color = _colors(style, 1)[0]
    series = [
        SeriesSpec("s1", None, "other_line", mz, intensity, color=color, line_width=max(style.line_width * 0.7, 0.5),
        drawn_as="sticks"),
    ]
    x_axis = _linear_axis(Title("m/z", quantity="m/z"), (1500.0, 6500.0), 1000.0, style)
    y_axis = _linear_axis(
        Title("Relative intensity (%)", quantity="Relative intensity", unit="%"), (0.0, 110.0), 20.0, style,
    )
    apex = int(np.argmax(intensity))
    panel = PanelSpec("main", x_axis, y_axis, series, "other", kind="sticks",
                      annotations=[Annotation(f"{float(mz[apex]):.2f}", float(mz[apex]), float(intensity[apex]) + 2.0, ha="center", va="bottom", role="peak_label", series_id="s1")])
    return FigureSpec("other", "mass_spectrum", "the MALDI-TOF mass spectrum of the sample",
                      "MALDI-TOF mass spectrum of a polystyrene sample using dithranol as matrix and silver trifluoroacetate as salt.", 3.3, 2.5, [panel])


def _neg_bar(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    names = [f"PS-{i}" for i in range(1, 7)]
    positions = np.arange(1.0, 7.0)
    heights = _rounded(rng.uniform(55.0, 98.0, 6), 4)
    color = _colors(style, 1)[0]
    series = [SeriesSpec("s1", None, "other_line", positions, heights, color=color, line_width=0.6, drawn_as="bars")]
    x_axis = AxisSpec(
        Title("Sample", quantity="Sample"), "linear", (0.4, 6.6), positions.tolist(), names, numeric=False,
    )
    y_axis = _linear_axis(Title("Recovery (%)", quantity="Recovery", unit="%"), (0.0, 100.0), 20.0, style)
    panel = PanelSpec("main", x_axis, y_axis, series, "other", kind="bar")
    return FigureSpec("other", "bar_chart", "the recovery of the samples",
                      f"Recovery of the injected polymer samples ({_lc_conditions(rng)}).", 3.3, 2.5, [panel])


def _draw_scheme(fig: Figure) -> None:
    """A reaction scheme: rings, bonds, arrows and labels, with no plot axes."""
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 36.0)
    ax.axis("off")
    for cx, cy in ((9.0, 15.0), (43.0, 22.0), (43.0, 8.0), (81.0, 15.0)):
        ax.add_patch(
            RegularPolygon((cx, cy), 6, radius=4.5, orientation=math.pi / 6.0, fill=False, linewidth=1.0,
            edgecolor="black"),
        )
        ax.add_patch(
            RegularPolygon((cx, cy), 6, radius=3.2, orientation=math.pi / 6.0, fill=False, linewidth=0.5,
            edgecolor="black", linestyle=(0, (3, 2))),
        )
    for x0, y0, x1, y1 in ((9.0, 19.5, 9.0, 25.0), (9.0, 25.0, 14.0, 28.0), (43.0, 26.5, 43.0, 31.0), (43.0, 12.5, 43.0, 18.0), (81.0, 19.5, 81.0, 25.0)):
        ax.add_line(Line2D([x0, x1], [y0, y1], color="black", linewidth=1.0))
    for x0, x1, y in ((17.0, 33.0, 15.0), (54.0, 70.0, 15.0)):
        ax.add_patch(
            FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9.0, linewidth=1.0, color="black"),
        )
    ax.add_patch(
        Rectangle((35.0, 2.0), 16.0, 33.0, fill=False, linewidth=0.6, edgecolor="black", linestyle=(0, (4, 2))),
    )
    ax.text(25.0, 18.0, "CuBr / PMDETA\n90 °C, toluene", ha="center", va="bottom", fontsize=7)
    ax.text(62.0, 18.0, "MMA, CuCl\n70 °C", ha="center", va="bottom", fontsize=7)
    ax.text(9.0, 8.0, "styrene", ha="center", fontsize=8)
    ax.text(43.0, 0.0, "PS-Br macroinitiator", ha="center", va="bottom", fontsize=7)
    ax.text(81.0, 8.0, "PS-b-PMMA", ha="center", fontsize=8, fontweight="bold")
    ax.text(14.5, 28.5, "n", fontsize=8, fontstyle="italic")


def _neg_scheme(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    return FigureSpec("other", "scheme", "the synthetic route to the block copolymer",
                      "Synthesis of the block copolymer by sequential atom transfer radical polymerization.", 6.0, 2.2, [], label_word="scheme", drawing=_draw_scheme)


def _neg_contour(rng: np.random.Generator, style: PlotStyle) -> FigureSpec:
    x = _rounded(np.linspace(6.0, 12.0, 240), 5)
    y = _rounded(np.linspace(0.0, 5.0, 200), 5)
    grid_x, grid_y = np.meshgrid(x, y)
    z = np.zeros_like(grid_x)
    for cx, cy, sx, sy, a in ((8.8, 3.3, 0.7, 0.25, 100.0), (9.2, 2.8, 0.6, 0.2, 70.0), (10.2, 3.2, 0.5, 0.3, 25.0)):
        z += a * np.exp(
            -((grid_x - cx - float(rng.uniform(-0.1,
            0.1))) ** 2) / (2.0 * sx**2) - ((grid_y - cy - float(rng.uniform(-0.05, 0.05))) ** 2) / (2.0 * sy**2),
        )
    x_axis = _linear_axis(
        Title("SEC elution volume (mL)", quantity="SEC elution volume", unit="mL"), (6.0, 12.0), 1.0, style,
    )
    y_axis = _linear_axis(
        Title("HPLC elution volume (mL)", quantity="HPLC elution volume", unit="mL"), (0.0, 5.0), 1.0, style,
    )
    panel = PanelSpec("main", x_axis, y_axis, [], "other", kind="contour", surface=(x, y, z))
    return FigureSpec("other", "contour_2d", "the two-dimensional separation of the block copolymer",
                      f"Contour plot of the two-dimensional separation of the block copolymer ({_lc_conditions(rng)}).", 3.5, 2.7, [panel])


# --- Styles and the case design ----------------------------------------------------

_S_ORIGIN_BOX = PlotStyle(
    "origin_box", spines="box", tick_dir="in", font="Arial", font_size=8.5, line_width=1.2, axis_width=1.0,
    palette="origin",
)
_S_ORIGIN_L = PlotStyle(
    "origin_L_bold", spines="L", tick_dir="out", font="Arial", font_size=8.5, bold_titles=True, line_width=1.5,
    axis_width=1.0, palette="origin",
)
_S_TIMES_BOX = PlotStyle(
    "times_box", spines="box", tick_dir="in", mirror_ticks=True, font="Times New Roman", font_size=9.5,
    line_width=1.0, axis_width=0.75, palette="journal",
)
_S_MPL = PlotStyle(
    "mpl_box_out", spines="box", tick_dir="out", font="DejaVu Sans", font_size=7.5, line_width=1.2, axis_width=0.8,
    palette="tab", minor_ticks=False,
)
_S_SERIF_L = PlotStyle(
    "serif_L", spines="L", tick_dir="out", font="DejaVu Serif", font_size=8.0, bold_titles=True, line_width=1.0,
    axis_width=1.0, palette="journal",
)
_S_THIN_BLACK = PlotStyle(
    "thin_black", spines="box", tick_dir="inout", font="DejaVu Sans", font_size=7.0, line_width=0.5, axis_width=0.5,
    black_only=True,
)
_S_THICK_L = PlotStyle(
    "thick_L", spines="L", tick_dir="out", font="Arial", font_size=9.0, bold_titles=True, line_width=2.0,
    axis_width=1.5, palette="origin", minor_ticks=False,
)
_S_GRID = PlotStyle(
    "excel_grid", spines="L", tick_dir="out", font="Arial", font_size=8.0, line_width=1.5, axis_width=0.75,
    palette="office", grid=True, minor_ticks=False,
)
_S_COMMA = PlotStyle(
    "decimal_comma", spines="L", tick_dir="out", font="Times New Roman", font_size=9.0, bold_titles=True,
    line_width=1.0, axis_width=1.0, decimal=",", palette="journal",
)
_S_BLACK_L = PlotStyle(
    "black_L", spines="L", tick_dir="out", font="Times New Roman", font_size=9.0, line_width=1.0, axis_width=0.75,
    black_only=True, minor_ticks=False,
)


@dataclass(frozen=True)
class Recipe:
    """One figure design and the deliveries in which it appears."""

    recipe_id: str
    family: str
    builder: Callable[[np.random.Generator, PlotStyle], FigureSpec]
    style: PlotStyle
    deliveries: tuple[str, ...]


@dataclass(frozen=True)
class Delivery:
    """How a figure reaches the PDF."""

    key: str
    kind: str  # vector | vector_outlined | raster | scan
    dpi: Optional[int] = None
    image_format: Optional[str] = None  # png | jpeg
    jpeg_quality: Optional[int] = None
    text_layer: str = "page_only"


@dataclass(frozen=True)
class BenchmarkCase:
    """One PDF to generate."""

    case_id: str
    recipe: Recipe
    delivery: Delivery


def _raster_delivery(dpi: int, image_format: str, quality: Optional[int]) -> Delivery:
    suffix = "png" if image_format == "png" else f"j{quality}"
    return Delivery(f"r{dpi}{suffix}", "raster", dpi=dpi, image_format=image_format, jpeg_quality=quality)


DELIVERIES: dict[str, Delivery] = {
    d.key: d
    for d in (
        Delivery("vector", "vector", text_layer="figure_and_page"),
        Delivery("outlined", "vector_outlined"),
        *[_raster_delivery(dpi, "png", None) for dpi in (150, 300, 600)],
        *[_raster_delivery(dpi, "jpeg", q) for dpi in (150, 300, 600) for q in (75, 90)],
        Delivery("scan", "scan", dpi=_SCAN_DPI, image_format="jpeg", jpeg_quality=_SCAN_JPEG_QUALITY, text_layer="hidden_ocr"),
        Delivery("scan_notext", "scan", dpi=_SCAN_DPI, image_format="jpeg", jpeg_quality=_SCAN_JPEG_QUALITY, text_layer="none"),
    )
}

_RICH = ("vector", "outlined", "r300png", "r150j75", "scan")

RECIPES: tuple[Recipe, ...] = (
    Recipe("chrom_single", "chromatogram", _chrom_single, _S_ORIGIN_BOX, ("vector", "r150j75", "scan")),
    Recipe("chrom_overlap", "chromatogram", _chrom_overlap, replace(_S_ORIGIN_L, line_width=1.2), _RICH),
    Recipe("chrom_many_peaks", "chromatogram", _chrom_many_peaks, _S_MPL, ("vector", "outlined", "r600png", "r150j90")),
    Recipe("chrom_overlay_colour", "chromatogram", _chrom_overlay_colour, _S_ORIGIN_BOX, ("vector", "r300j90", "r150j75", "scan")),
    Recipe("chrom_overlay_styles", "chromatogram", _chrom_overlay_styles, _S_BLACK_L, ("vector", "outlined", "r300png", "r300j75")),
    Recipe("chrom_stacked_colour", "chromatogram", _chrom_stacked_colour, _S_ORIGIN_L, ("vector", "outlined", "r150j75", "scan")),
    Recipe("chrom_stacked_black", "chromatogram", _chrom_stacked_black, _S_THIN_BLACK, ("vector", "r600j90")),
    Recipe("chrom_decimal_comma", "chromatogram", _chrom_decimal_comma, _S_COMMA, ("vector", "r300png")),
    Recipe("chrom_annotated", "chromatogram", _chrom_annotated, _S_SERIF_L, ("vector", "r300j75")),
    Recipe("chrom_thin", "chromatogram", _chrom_thin, replace(_S_THIN_BLACK, name="thin_black_box_in", tick_dir="in"), ("vector", "r600png")),
    Recipe("chrom_noisy", "chromatogram", _chrom_noisy, _S_TIMES_BOX, ("vector", "r300png")),
    Recipe("chrom_x_only", "chromatogram", _chrom_x_only, _S_THICK_L, ("vector", "r150j75", "scan_notext")),
    Recipe("cd_log_plain", "critical_diagram", _cd_log_plain, _S_ORIGIN_BOX, _RICH),
    Recipe("cd_log_math", "critical_diagram", _cd_log_math, _S_TIMES_BOX, ("vector", "outlined", "r300j90", "scan")),
    Recipe("cd_few_labels", "critical_diagram", _cd_few_labels, replace(_S_SERIF_L, palette="origin"), ("vector", "outlined", "r300png", "scan_notext")),
    Recipe("cd_one_label", "critical_diagram", _cd_one_label, replace(_S_ORIGIN_L, bold_titles=False), ("vector", "r600png", "r150j75")),
    Recipe("cd_linear_kg", "critical_diagram", _cd_linear_kg, _S_MPL, ("vector", "r300j90", "scan")),
    Recipe("cd_multiplier", "critical_diagram", _cd_multiplier, replace(_S_ORIGIN_BOX, bold_titles=True), ("vector", "r300png")),
    Recipe("cd_swapped", "critical_diagram", _cd_swapped, _S_ORIGIN_BOX, ("vector", "r300png", "scan")),
    Recipe("cd_log_m_axis", "critical_diagram", _cd_log_m_axis, _S_BLACK_L, ("vector", "r150png")),
    Recipe("cd_caption_legend", "critical_diagram", _cd_caption_legend, _S_THIN_BLACK, ("vector", "scan")),
    Recipe("cd_direct_labels", "critical_diagram", _cd_direct_labels, _S_BLACK_L, ("vector", "scan_notext")),
    Recipe("cd_comma_sci", "critical_diagram", _cd_comma_sci, replace(_S_COMMA, name="comma_box", spines="box", tick_dir="in", bold_titles=False), ("vector", "r150j75")),
    Recipe("cd_markers_only", "critical_diagram", _cd_markers_only, _S_GRID, ("vector", "r600j75", "r150j90")),
    Recipe("cal_log_plain", "calibration", _cal_log_plain, _S_ORIGIN_BOX, ("vector", "outlined", "r300png", "scan")),
    Recipe("cal_log_math", "calibration", _cal_log_math, _S_BLACK_L, ("vector", "r150j75")),
    Recipe("cal_log_m", "calibration", _cal_log_m, _S_GRID, ("vector", "r300j90")),
    Recipe("sec_mals_log", "secondary_axis", _sec_mals_log, _S_ORIGIN_BOX, ("vector", "outlined", "r150j75", "scan")),
    Recipe("sec_mals_linear", "secondary_axis", _sec_mals_linear, _S_TIMES_BOX, ("vector", "r300j90")),
    Recipe("gradient_profile", "secondary_axis", _gradient_profile, replace(_S_ORIGIN_L, spines="box"), ("vector", "outlined", "scan_notext")),
    Recipe("mp_side_chrom_cd", "multi_panel", _mp_side_chrom_cd, _S_ORIGIN_L, _RICH),
    Recipe("mp_grid_stacked", "multi_panel", _mp_grid_stacked, _S_ORIGIN_L, ("vector", "r150j75", "scan")),
    Recipe("mp_shared_x", "multi_panel", _mp_shared_x, _S_TIMES_BOX, ("vector", "outlined", "scan")),
    Recipe("mp_grid_cd", "multi_panel", _mp_grid_cd, _S_SERIF_L, ("vector", "r300png")),
    Recipe("mp_row_three", "multi_panel", _mp_row_three, _S_MPL, ("vector", "r150j90")),
    Recipe("err_cd_xerr", "error_bars_fit", _err_cd, _S_ORIGIN_BOX, ("vector", "outlined", "r300png", "scan")),
    Recipe("err_mn_conversion", "error_bars_fit", _err_mn_conversion, _S_TIMES_BOX, ("vector", "r300j75")),
    Recipe("fit_lss_lines", "error_bars_fit", _fit_lss, _S_GRID, ("vector", "r300png")),
    Recipe("inset_zoom", "inset_broken", _inset_zoom, _S_ORIGIN_BOX, ("vector", "outlined", "r300png", "scan")),
    Recipe("broken_repeated", "inset_broken", _broken_repeated, _S_BLACK_L, ("vector", "outlined", "r300png", "scan_notext")),
    Recipe("broken_gap", "inset_broken", _broken_gap, _S_ORIGIN_L, ("vector", "r300j90")),
    Recipe("neg_mwd", "negative_control", _neg_mwd, _S_ORIGIN_BOX, ("vector", "scan")),
    Recipe("neg_ms", "negative_control", _neg_ms, _S_TIMES_BOX, ("vector", "r300j75")),
    Recipe("neg_bar", "negative_control", _neg_bar, _S_GRID, ("vector", "r300png")),
    Recipe("neg_scheme", "negative_control", _neg_scheme, _S_ORIGIN_BOX, ("vector", "outlined", "scan")),
    Recipe("neg_contour", "negative_control", _neg_contour, _S_TIMES_BOX, ("vector", "r300j90", "scan_notext")),
)

_SMOKE_CASES = (
    "chrom_overlap__vector",
    "cd_log_plain__outlined",
    "cal_log_plain__r300png",
    "sec_mals_log__scan",
    "mp_side_chrom_cd__r150j75",
    "err_cd_xerr__vector",
    "broken_repeated__scan_notext",
    "neg_scheme__outlined",
)


def list_cases(subset: Optional[str] = None) -> list[BenchmarkCase]:
    """All cases of the design (``subset=None``), or the small ``"smoke"`` subset."""
    cases = [
        BenchmarkCase(f"{recipe.recipe_id}__{key}", recipe, DELIVERIES[key])
        for recipe in RECIPES
        for key in recipe.deliveries
    ]
    if subset is None:
        return cases
    if subset != "smoke":
        raise ValueError(f"unknown benchmark subset {subset!r}")
    selected = set(_SMOKE_CASES)
    return [case for case in cases if case.case_id in selected]


# --- Drawing -----------------------------------------------------------------------


@lru_cache(maxsize=None)
def _resolve_font(name: str) -> str:
    """Return ``name`` if installed, otherwise the bundled DejaVu family closest to it."""
    try:
        font_manager.findfont(FontProperties(family=name), fallback_to_default=False)
    except ValueError:
        return "DejaVu Serif" if "Times" in name or "Serif" in name else "DejaVu Sans"
    return name


def _rc_params(style: PlotStyle) -> dict[str, Any]:
    """Matplotlib settings for one style. Text in PDF output stays real text (Type 42)."""
    font = _resolve_font(style.font)
    tick_major, tick_minor = 3.5, 2.0
    return {
        "font.family": [font, "DejaVu Sans"],
        "font.size": style.font_size,
        "axes.labelsize": style.font_size,
        "xtick.labelsize": style.font_size,
        "ytick.labelsize": style.font_size,
        "legend.fontsize": style.font_size - 1.0,
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.it": f"{font}:italic",
        "mathtext.bf": f"{font}:bold",
        "mathtext.default": "regular",
        "axes.linewidth": style.axis_width,
        "xtick.major.width": style.axis_width,
        "xtick.minor.width": style.axis_width * 0.7,
        "ytick.major.width": style.axis_width,
        "ytick.minor.width": style.axis_width * 0.7,
        "xtick.major.size": tick_major,
        "xtick.minor.size": tick_minor,
        "ytick.major.size": tick_major,
        "ytick.minor.size": tick_minor,
        "xtick.direction": style.tick_dir,
        "ytick.direction": style.tick_dir,
        "xtick.top": style.mirror_ticks,
        "ytick.right": style.mirror_ticks,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "axes.labelpad": 2.5,
        "legend.fancybox": False,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "black",
        "legend.borderaxespad": 0.6,
        "legend.handlelength": 2.2,
        "lines.solid_capstyle": "round",
        "patch.linewidth": style.axis_width,
        "path.simplify": False,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }


def _apply_axis(ax: Axes, which: str, spec: AxisSpec, weight: str) -> None:
    """Configure one axis exactly as specified, with explicit ticks and labels."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log" if spec.scale == "log10" else "linear")
    labels = spec.tex_tick_labels if spec.tex_tick_labels is not None else spec.tick_labels
    axis.set_major_locator(FixedLocator(spec.ticks))
    axis.set_major_formatter(FixedFormatter(labels))
    axis.set_minor_locator(FixedLocator(spec.minor_ticks))
    axis.set_minor_formatter(NullFormatter())
    (ax.set_xlim if which == "x" else ax.set_ylim)(*spec.limits)
    title = spec.title.tex or spec.title.text
    if title:
        (ax.set_xlabel if which == "x" else ax.set_ylabel)(title, fontweight=weight, color=spec.color)


def _style_spines(ax: Axes, style: PlotStyle, panel: PanelSpec) -> None:
    """Choose visible spines and tick sides."""
    box = style.spines == "box"
    ax.spines["top"].set_visible(box)
    ax.spines["right"].set_visible(box and panel.y2 is None)
    ax.spines["left"].set_visible(panel.y.line_drawn)
    ax.spines["bottom"].set_visible(panel.x.line_drawn)
    mirror = style.mirror_ticks and box
    ax.tick_params(axis="x", which="both", top=mirror, bottom=panel.x.line_drawn)
    ax.tick_params(axis="y", which="both", right=mirror and panel.y2 is None, left=panel.y.line_drawn)
    if style.grid and panel.kind == "xy":
        ax.grid(True, which="major", color="#c8c8c8", linewidth=0.5)
        ax.set_axisbelow(True)


def _style_right_axis(ax2: Axes, panel: PanelSpec, style: PlotStyle) -> None:
    """Show only the right spine of a twin axis, in the axis colour."""
    assert panel.y2 is not None
    for side in ("top", "bottom", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(panel.y2.color)
    ax2.tick_params(axis="y", which="both", colors=panel.y2.color, direction=style.tick_dir)


def _chunk_slices(n: int, chunks: int) -> list[slice]:
    """Slices that split ``n`` points into chunks sharing their end points."""
    edges = np.linspace(0, n - 1, chunks + 1).astype(int)
    return [slice(int(a), int(b) + 1) for a, b in zip(edges[:-1], edges[1:])]


def _marker_style(series: SeriesSpec) -> dict[str, Any]:
    assert series.marker is not None
    return {
        "marker": _MARKER_CODES[series.marker],
        "markersize": series.marker_size,
        "markerfacecolor": series.color if series.marker_filled else "white",
        "markeredgecolor": series.color,
        "markeredgewidth": 0.8,
    }


def _draw_series(ax: Axes, series: SeriesSpec) -> None:
    """Draw one series from its specification."""
    if series.drawn_as == "sticks":
        ax.vlines(series.x, 0.0, series.y, color=series.color, linewidth=series.line_width)
    elif series.drawn_as == "bars":
        ax.bar(
            series.x, series.y, width=0.62, color=series.color, edgecolor="black", linewidth=series.line_width,
            zorder=2,
        )
    elif series.type == "measured_marker":
        has_errors = series.yerr_low is not None or series.xerr_low is not None
        if has_errors:
            ax.errorbar(
                series.x, series.y,
                yerr=None if series.yerr_low is None else [series.yerr_low, series.yerr_high],
                xerr=None if series.xerr_low is None else [series.xerr_low, series.xerr_high],
                fmt="none", ecolor=series.color, elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=2.5,
            )
        ax.plot(series.x, series.y, linestyle="none", zorder=3, **_marker_style(series))
    else:
        for piece in _chunk_slices(series.x.size, series.path_chunks):
            ax.plot(
                series.x[piece], series.y[piece], color=series.color, linewidth=series.line_width,
                linestyle=_LINE_CODES[series.line_style or "solid"], zorder=2,
            )


def _legend_handle(series: SeriesSpec, panel: PanelSpec) -> Line2D:
    """A legend key that shows a series the way it is drawn."""
    if series.type == "measured_marker":
        line = next((s for s in panel.series if s.series_id == series.connected_by), None)
        return Line2D(
            [], [], color=series.color, linestyle=_LINE_CODES[line.line_style or "solid"] if line else "none",
            linewidth=line.line_width if line else 0.0, label=series.label, **_marker_style(series),
        )
    return Line2D(
        [], [], color=series.color, linewidth=series.line_width, linestyle=_LINE_CODES[series.line_style or "solid"],
        label=series.label,
    )


@dataclass
class _PanelArtists:
    """Matplotlib objects of one drawn panel, needed to measure and adjust the layout."""

    ax: Axes
    ax2: Optional[Axes]
    legend: Optional[Legend]
    notes: list[Text]
    label: Optional[Text]


def _draw_panel(fig: Figure, ax: Axes, panel: PanelSpec, style: PlotStyle) -> _PanelArtists:
    """Draw everything belonging to one panel."""
    weight = "bold" if style.bold_titles else "normal"
    ax2 = ax.twinx() if panel.y2 is not None else None
    _apply_axis(ax, "x", panel.x, weight)
    _apply_axis(ax, "y", panel.y, weight)
    _style_spines(ax, style, panel)
    if ax2 is not None and panel.y2 is not None:
        _apply_axis(ax2, "y", panel.y2, weight)
        _style_right_axis(ax2, panel, style)
    for series in panel.series:
        _draw_series(ax2 if series.y_axis == "secondary" and ax2 is not None else ax, series)
    if panel.surface is not None:
        x, y, z = panel.surface
        filled = ax.contourf(x, y, z, levels=14, cmap="jet")
        fig.colorbar(filled, ax=ax, pad=0.03)
    for guide in panel.guides:
        ax.axvline(guide, color="#404040", linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    host = ax2 if ax2 is not None else ax
    notes: list[Text] = []
    for note in panel.annotations:
        notes.append(
            host.annotate(
                note.tex or note.text, xy=note.arrow_to or (note.x, note.y), xytext=(note.x, note.y),
                xycoords=ax.transData, textcoords=ax.transData,
                arrowprops=dict(arrowstyle="->", color=note.color, linewidth=0.7) if note.arrow_to else None,
                color=note.color, ha=note.ha, va=note.va, fontsize=style.font_size * note.size_scale,
                fontweight="bold" if note.bold else "normal",
            )
        )
    handles = [_legend_handle(s, panel) for s in panel.series if s.label and s.type != "connecting_line"]
    legend = None
    if panel.legend.location == "in" and handles:
        legend = host.legend(
            handles=handles, loc=panel.legend.loc, ncol=panel.legend.ncol, frameon=panel.legend.framed,
        )
    elif panel.legend.location == "out" and handles:
        legend = host.legend(
            handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=panel.legend.framed,
        )
    label = None
    if panel.printed_label:
        x_pos, y_pos, va = (0.03, 0.96, "top") if panel.label_inside else (-0.14, 1.04, "bottom")
        label = ax.text(
            x_pos, y_pos, panel.printed_label, transform=ax.transAxes, fontweight="bold", va=va, ha="left",
        )
    return _PanelArtists(ax, ax2, legend, notes, label)


def _display_points(artists: _PanelArtists, series: SeriesSpec) -> np.ndarray:
    """Display coordinates along a series, dense enough that any overlap is caught."""
    host = artists.ax2 if series.y_axis == "secondary" and artists.ax2 is not None else artists.ax
    points = host.transData.transform(np.column_stack((series.x, series.y)))
    if series.type == "measured_marker" or series.drawn_as != "line":
        return points
    distance = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))))
    samples = np.arange(0.0, distance[-1] + 1.0, 1.0)
    return np.column_stack((np.interp(samples, distance, points[:, 0]), np.interp(samples, distance, points[:, 1])))


def _legend_is_clear(panel: PanelSpec, artists: _PanelArtists, renderer: Any) -> bool:
    """True when the legend box covers no series, annotation or panel label."""
    assert artists.legend is not None
    box = artists.legend.get_window_extent(renderer)
    radius = max((s.marker_size for s in panel.series if s.marker), default=0.0) * _LAYOUT_DPI / 144.0
    margin = 3.0 + radius
    for series in panel.series:
        points = _display_points(artists, series)
        if np.any(
            (points[:, 0] > box.x0 - margin) & (points[:, 0] < box.x1 + margin)
            & (points[:, 1] > box.y0 - margin) & (points[:, 1] < box.y1 + margin)
        ):
            return False
    blockers = [*artists.notes, *([artists.label] if artists.label is not None else [])]
    return not any(box.overlaps(item.get_window_extent(renderer)) for item in blockers)


def _settle_legend(panel: PanelSpec, artists: _PanelArtists, renderer: Any) -> bool:
    """Move a legend to the first place where it hides nothing; False if there is none."""
    assert artists.legend is not None
    for place in dict.fromkeys((panel.legend.loc, *_LEGEND_PLACES)):
        artists.legend.set_loc(place)
        if _legend_is_clear(panel, artists, renderer):
            panel.legend.loc = place
            return True
    return False


def _draw_break_marks(segments: Sequence[Axes]) -> None:
    """Short diagonal strokes where adjacent axis segments meet."""
    size = 0.012
    for left, right in zip(segments[:-1], segments[1:]):
        for ax, x in ((left, 1.0), (right, 0.0)):
            ax.plot(
                [x - size, x + size], [-0.02, 0.02], transform=ax.transAxes, color="black", linewidth=0.8,
                clip_on=False,
            )


def _apply_layout(fig: Figure, arrangement: Arrangement) -> None:
    """Fit the panels to the figure and render once so that all geometry is final."""
    fig.tight_layout(pad=0.5, h_pad=0.8, w_pad=1.0)
    if arrangement.share_x:
        fig.subplots_adjust(hspace=0.0)
    if arrangement.broken:
        fig.subplots_adjust(wspace=0.04)
    fig.canvas.draw()


def _box_fraction(box: Any, width: float, height: float) -> tuple[float, float, float, float]:
    return (box.x0 / width, box.y0 / height, box.x1 / width, box.y1 / height)


def _record_geometry(fig: Figure, spec: FigureSpec, drawn: dict[str, _PanelArtists]) -> None:
    """Store the final position of each panel, legend and text box in figure fractions."""
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.size
    for panel in spec.panels:
        artists = drawn[panel.panel_id]
        position = artists.ax.get_position()
        panel.rect_frac = (position.x0, position.y0, position.x1, position.y1)
        if artists.legend is not None:
            panel.legend.bbox_frac = _box_fraction(artists.legend.get_window_extent(renderer), width, height)
        if artists.label is not None:
            panel.label_bbox_frac = _box_fraction(artists.label.get_window_extent(renderer), width, height)
        for note, artist in zip(panel.annotations, artists.notes):
            note.bbox_frac = _box_fraction(artist.get_window_extent(renderer), width, height)


def _draw_figure(spec: FigureSpec, style: PlotStyle) -> Figure:
    """Draw a figure, freeze its layout and record the geometry of what was drawn."""
    fig = Figure(figsize=(spec.width_in + _SIZE_EPSILON_IN, spec.height_in + _SIZE_EPSILON_IN), dpi=_LAYOUT_DPI)
    FigureCanvasAgg(fig)
    if spec.drawing is not None:
        spec.drawing(fig)
        fig.canvas.draw()
        return fig
    arrangement = spec.arrangement
    grid = fig.add_gridspec(arrangement.nrows, arrangement.ncols)
    drawn: dict[str, _PanelArtists] = {}
    top_level = [p for p in spec.panels if p.inset_of is None]
    for index, panel in enumerate(top_level):
        drawn[panel.panel_id] = _draw_panel(fig, fig.add_subplot(grid[index]), panel, style)
    for panel in spec.panels:
        if panel.inset_of is not None and panel.inset_rect is not None:
            drawn[panel.panel_id] = _draw_panel(fig, drawn[panel.inset_of].ax.inset_axes(panel.inset_rect), panel, style)
    if arrangement.break_marks:
        _draw_break_marks([drawn[p.panel_id].ax for p in top_level])
    _apply_layout(fig, arrangement)
    renderer = fig.canvas.get_renderer()
    moved_outside = False
    for panel in spec.panels:
        artists = drawn[panel.panel_id]
        if panel.legend.location == "in" and artists.legend is not None and not _settle_legend(
            panel, artists, renderer,
        ):
            panel.legend.location = "out"
            artists.legend.set_loc("center left")
            artists.legend.set_bbox_to_anchor((1.02, 0.5), transform=artists.legend.axes.transAxes)
            moved_outside = True
    if moved_outside:
        _apply_layout(fig, arrangement)
    else:
        fig.canvas.draw()
    _record_geometry(fig, spec, drawn)
    return fig


def _validate_spec(spec: FigureSpec) -> None:
    """Refuse a figure whose truth could not be what is drawn."""
    for panel in spec.panels:
        axes = {"primary": panel.y, "secondary": panel.y2}
        for axis in (panel.x, panel.y, panel.y2):
            if axis is None:
                continue
            lo, hi = axis.limits
            if not lo < hi:
                raise ValueError(f"panel {panel.panel_id}: invalid limits {axis.limits}")
            if len(axis.ticks) != len(axis.tick_labels):
                raise ValueError(f"panel {panel.panel_id}: {len(axis.ticks)} ticks but {len(axis.tick_labels)} labels")
            for tick in (*axis.ticks, *axis.minor_ticks):
                if not lo <= tick <= hi:
                    raise ValueError(f"panel {panel.panel_id}: tick {tick} outside limits {axis.limits}")
        for series in panel.series:
            y_axis = axes[series.y_axis]
            if y_axis is None:
                raise ValueError(f"series {series.series_id} is on a missing axis")
            if series.x.size != series.y.size or series.x.size == 0:
                raise ValueError(f"series {series.series_id}: inconsistent array sizes")
            x_lo, x_hi = (series.x, series.x)
            y_lo, y_hi = (series.y, series.y)
            if series.xerr_low is not None:
                x_lo, x_hi = series.x - series.xerr_low, series.x + series.xerr_high
            if series.yerr_low is not None:
                y_lo, y_hi = series.y - series.yerr_low, series.y + series.yerr_high
            if np.min(x_lo) < panel.x.limits[0] or np.max(x_hi) > panel.x.limits[1]:
                raise ValueError(f"series {series.series_id}: x outside plot limits {panel.x.limits}")
            if np.min(y_lo) < y_axis.limits[0] or np.max(y_hi) > y_axis.limits[1]:
                raise ValueError(f"series {series.series_id}: y outside plot limits {y_axis.limits}")


# --- Page composition --------------------------------------------------------------

_SENTENCES = (
    "Samples were dissolved in the initial mobile phase at a concentration of about 2 mg/mL and passed through a 0.45 µm membrane filter before injection.",
    "The injection volume was kept at 20 µL throughout the series to avoid volume overload of the column.",
    "Mobile phases were prepared by weight because volumetric mixing introduced a measurable shift of the elution volume.",
    "The column oven was held constant to within 0.1 °C during each series of injections.",
    "The refractive index detector was purged and allowed to equilibrate before the first injection to reduce baseline drift.",
    "Retention data were recorded after the baseline had stabilised for at least ten column volumes.",
    "All separations were repeated at least three times and mean elution volumes are reported.",
    "Deviations between replicate chromatograms were small compared with the width of the peaks.",
    "Narrowly distributed standards were used to relate molar mass and elution volume.",
    "The exclusion limit of the column was determined with a high molar mass standard.",
    "The total permeation volume was determined by injecting a low molar mass marker.",
    "In size exclusion chromatography larger macromolecules elute first because they sample a smaller part of the pore volume.",
    "In adsorption chromatography retention increases with chain length because every repeat unit contributes to the interaction with the stationary phase.",
    "At the critical point of adsorption the entropic and enthalpic contributions to retention cancel for a given repeat unit.",
    "Small changes in eluent composition cause large changes in retention close to the critical point.",
    "The critical composition depends on the pore size of the stationary phase, on temperature and on the solvent pair.",
    "Chains with a different end group elute separately under critical conditions even if their length is the same.",
    "Block copolymers can be separated according to the length of the block that is not at critical conditions.",
    "Peak tailing was more pronounced for the higher molar mass samples.",
    "A small system peak appeared near the total permeation volume and was excluded from the integration.",
    "Peak areas were evaluated after subtraction of a blank injection.",
    "The detector response was assumed to be independent of chain length in the range studied.",
    "An evaporative light scattering detector was used for samples without a suitable chromophore.",
    "UV detection was carried out at 254 nm unless noted otherwise.",
    "Gradient elution was used to reduce the analysis time for the strongly retained samples.",
    "Dwell volume effects were accounted for when comparing gradient and isocratic data.",
    "Preliminary experiments indicated that recovery was close to quantitative at the temperature used.",
    "The elution order was confirmed by injecting the individual components separately.",
    "Molar masses were calculated from a third order polynomial fit of the calibration data.",
    "The calibration was repeated after each change of the mobile phase batch.",
    "No adsorption of the sample on the column frits was detected in blank runs.",
    "Column efficiency was checked periodically with a low molar mass test solute.",
    "For the two-dimensional experiments the first dimension was operated at a low flow rate.",
    "Fractions were collected manually and concentrated under reduced pressure before further analysis.",
    "A summary of the chromatographic conditions is given in Table 1 [12].",
    "Similar behaviour has been discussed for other polymer and solvent combinations [7,8].",
    "Retention in the transition region was found to be sensitive to the sample load [15].",
    "The influence of pore diameter on critical conditions has been addressed in earlier work [21].",
    "These observations are consistent with earlier reports on related stationary phases [3].",
    "Nevertheless, a quantitative interpretation requires a more detailed description of the chain dimensions.",
    "The results obtained under these conditions were reproducible over several weeks.",
    "It should be noted that the peak shape also depends on the extra-column volume of the instrument.",
    "The mobile phase was degassed continuously during the measurements.",
    "Flow rate accuracy was verified gravimetrically before the start of the series.",
)
_HEADINGS = (
    "2.3. Chromatographic conditions",
    "3.1. Retention behaviour",
    "3.2. Influence of the mobile phase",
    "3.3. Determination of critical conditions",
    "3.4. Analysis of block copolymers",
)
_CITING_TEMPLATES = (
    "{label} shows {what}.",
    "The data in {label} illustrate {what}.",
    "Typical results are given in {label}, which shows {what}.",
    "As shown in {label}, the measurements document {what}.",
    "Inspection of {label} confirms {what}.",
)
_CAPTION_STYLES = {
    "elsevier": {"word": "Fig.", "sep": ".", "font": ("tiro", "tibo"), "size": 8.0, "rule": False},
    "rsc": {"word": "Fig.", "sep": "", "font": ("helv", "hebo"), "size": 7.8, "rule": True},
    "acs": {"word": "Figure", "sep": ".", "font": ("tiro", "tibo"), "size": 8.5, "rule": False},
    "caps": {"word": "FIG.", "sep": ".", "font": ("tiro", "tibo"), "size": 8.2, "rule": False},
}
_JOURNALS = ("Synthetic Reference Journal", "Benchmark Letters in Separations", "Reference Data in Polymer Analysis")


@lru_cache(maxsize=None)
def _font(key: str) -> pymupdf.Font:
    """Cached PDF fonts: base-14 names, or the DejaVu Serif files shipped with matplotlib."""
    if key in ("dejavu", "dejavu-bold"):
        name = "DejaVuSerif.ttf" if key == "dejavu" else "DejaVuSerif-Bold.ttf"
        return pymupdf.Font(fontfile=str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name))
    return pymupdf.Font(key)


@dataclass(frozen=True)
class _Word:
    """A word positioned on a page; (x, y) is the start of its baseline."""

    x: float
    y: float
    text: str
    font: str
    size: float


@dataclass
class _PagePlan:
    """Everything on one page except the figure."""

    words: list[_Word] = field(default_factory=list)
    rules: list[tuple[float, float, float]] = field(default_factory=list)  # x0, x1, y


@dataclass
class _DocumentPlan:
    """The page content shared by every delivery of one figure design."""

    pages: list[_PagePlan]
    figure_page: int
    figure_rect: pymupdf.Rect
    caption_rect: pymupdf.Rect
    figure_label: str
    caption: str
    citing_sentences: list[str]
    layout: str
    caption_position: str


def _take_line(words: list[tuple[str, str]], size: float, width: float) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split styled words into the part that fits on a line and the rest."""
    used, count = 0.0, 0
    for text, key in words:
        font = _font(key)
        extra = font.text_length(text, fontsize=size) + (font.text_length(" ", fontsize=size) if count else 0.0)
        if count and used + extra > width:
            break
        used += extra
        count += 1
    return words[:count], words[count:]


def _place_line(out: list[_Word], line: list[tuple[str, str]], x: float, y: float, width: float, size: float, justify: bool) -> None:
    """Record a line of words, spread across ``width`` when justified."""
    lengths = [_font(key).text_length(text, fontsize=size) for text, key in line]
    natural_gap = _font(line[0][1]).text_length(" ", fontsize=size)
    gap = natural_gap
    if justify and len(line) > 1:
        gap = (width - sum(lengths)) / (len(line) - 1)
    position = x
    for (text, key), length in zip(line, lengths):
        out.append(_Word(position, y, text, key, size))
        position += length + gap


class _Flow:
    """Flows justified text through a list of rectangular regions, in order."""

    def __init__(self, regions: Sequence[pymupdf.Rect], font: str, bold: str, size: float, leading: float) -> None:
        self.regions = list(regions)
        self.font, self.bold, self.size, self.leading = font, bold, size, leading
        self.index = 0
        self.baseline: Optional[float] = None
        self.words: list[_Word] = []

    def _advance(self) -> Optional[float]:
        """Move to the next line, or next region; None when all regions are full."""
        while self.index < len(self.regions):
            region = self.regions[self.index]
            candidate = region.y0 + self.size if self.baseline is None else self.baseline + self.leading
            if candidate + 0.25 * self.size <= region.y1:
                self.baseline = candidate
                return candidate
            self.index += 1
            self.baseline = None
        return None

    def paragraph(self, text: str, indent: float = 10.0) -> bool:
        """Add a paragraph; returns False when the text no longer fits."""
        styled = [(word, self.font) for word in text.split()]
        first = True
        while styled:
            baseline = self._advance()
            if baseline is None:
                return False
            region = self.regions[self.index]
            x0 = region.x0 + (indent if first else 0.0)
            line, styled = _take_line(styled, self.size, region.x1 - x0)
            _place_line(self.words, line, x0, baseline, region.x1 - x0, self.size, justify=bool(styled))
            first = False
        return True

    def heading(self, text: str) -> bool:
        """Add a bold heading with extra space above it."""
        if self.baseline is not None:
            self.baseline += self.leading * 0.8
        baseline = self._advance()
        if baseline is None:
            return False
        region = self.regions[self.index]
        _place_line(
            self.words, [(word, self.bold) for word in text.split()], region.x0, baseline, region.width, self.size,
            justify=False,
        )
        if self.baseline is not None:
            self.baseline += self.leading * 0.3
        return True


def _single_line(out: list[_Word], text: str, font: str, size: float, x: float, y: float, align: str = "left") -> None:
    """Place a short line of text with natural word spacing."""
    styled = [(word, font) for word in text.split()]
    total = _font(font).text_length(text, fontsize=size)
    start = x if align == "left" else x - total if align == "right" else x - total / 2.0
    _place_line(out, styled, start, y, total, size, justify=False)


def _first_paragraph(rng: np.random.Generator, citing: list[str], cite_first: bool) -> str:
    """The paragraph that carries the sentences citing the figure."""
    chosen = rng.choice(len(_SENTENCES), size=int(rng.integers(2, 4)), replace=False)
    filler = [_SENTENCES[int(i)] for i in chosen]
    return " ".join([*citing, *filler] if cite_first else [*filler, *citing])


def _paragraph_stream(rng: np.random.Generator) -> Iterator[str]:
    """Endless filler paragraphs; these never contain citing sentences."""
    while True:
        order = rng.permutation(len(_SENTENCES))
        cursor = 0
        while cursor < order.size:
            count = int(rng.integers(3, 7))
            yield " ".join(_SENTENCES[int(i)] for i in order[cursor:cursor + count])
            cursor += count


def _flow_body(flow: _Flow, rng: np.random.Generator, first: Optional[str] = None) -> None:
    """Pour paragraphs and occasional headings into the regions until they are full."""
    if first is not None and not flow.paragraph(first):
        return
    stream = _paragraph_stream(rng)
    start_heading = int(rng.integers(0, len(_HEADINGS)))
    for index in itertools.count():
        if index % 3 == 0 and not flow.heading(_HEADINGS[(start_heading + index // 3) % len(_HEADINGS)]):
            return
        if not flow.paragraph(next(stream)):
            return


def _furniture(page: _PagePlan, journal: str, number: int, label: str) -> None:
    """Running header and footer, including a statement that the page is synthetic."""
    _single_line(page.words, journal, "tiit", 8.5, _MARGIN_LEFT, 44.0)
    _single_line(page.words, f"{label} {number}", "tiro", 8.5, _MARGIN_RIGHT, 44.0, align="right")
    _single_line(
        page.words, "Synthetic reference page generated for the chromfig benchmark; plotted data are simulated.",
        "tiit", 7.5, PAGE_WIDTH_PT / 2.0, PAGE_HEIGHT_PT - 34.0, align="center",
    )


def _caption_words(label: str, separator: str, caption: str, fonts: tuple[str, str]) -> list[tuple[str, str]]:
    text_font, label_font = fonts
    label_tokens = (label + separator).split()
    return [(token, label_font) for token in label_tokens] + [(token, text_font) for token in caption.split()]


def _wrapped(words: list[tuple[str, str]], size: float, width: float) -> list[list[tuple[str, str]]]:
    lines = []
    rest = words
    while rest:
        line, rest = _take_line(rest, size, width)
        lines.append(line)
    return lines


def _text_only_page(rng: np.random.Generator, journal: str, number: int, title_page: bool) -> _PagePlan:
    """A page of body text with no figure, used to vary the figure's page number."""
    page = _PagePlan()
    _furniture(page, journal, number, "Page")
    top = _MARGIN_TOP
    if title_page:
        _single_line(
            page.words, "Retention of polymers near the critical point of adsorption", "tibo", 15.0, _MARGIN_LEFT,
            top + 12.0,
        )
        _single_line(page.words, "Synthetic benchmark manuscript", "tiit", 10.0, _MARGIN_LEFT, top + 32.0)
        top += 52.0
    regions = [
        pymupdf.Rect(_MARGIN_LEFT, top, _MARGIN_LEFT + _COLUMN_WIDTH, _MARGIN_BOTTOM),
        pymupdf.Rect(_MARGIN_RIGHT - _COLUMN_WIDTH, top, _MARGIN_RIGHT, _MARGIN_BOTTOM),
    ]
    flow = _Flow(regions, "tiro", "tibo", 9.5, 11.6)
    _flow_body(flow, rng)
    page.words.extend(flow.words)
    return page


def _needs_unicode_font(text: str) -> bool:
    """True when ``text`` has characters outside what the base-14 fonts can show."""
    return any(ord(c) > 255 and c not in "–—" for c in text)


def _plan_document(rng: np.random.Generator, spec: FigureSpec) -> _DocumentPlan:
    """Choose layout, caption style and text for a figure; the same for all deliveries."""
    number = int(rng.integers(2, 10))
    style_name = _pick(rng, ("elsevier", "rsc", "acs", "caps"))
    cap = _CAPTION_STYLES[style_name]
    word = str(cap["word"]) if spec.label_word == "figure" else "Scheme"
    label = f"{word} {number}"
    separator = str(cap["sep"])
    caption_text = spec.caption
    fonts = ("dejavu", "dejavu-bold") if _needs_unicode_font(caption_text) else cap["font"]
    size, leading = float(cap["size"]), float(cap["size"]) * 1.22
    printed_caption = " ".join(f"{label}{separator} {caption_text}".split())
    journal = f"{_pick(rng, _JOURNALS)} {int(rng.integers(3, 40))} (2026) {int(rng.integers(100, 900))}"

    fig_w, fig_h = spec.width_in * 72.0, spec.height_in * 72.0
    narrow = fig_w <= _COLUMN_WIDTH
    layout = _pick(
        rng,
        ("column_top", "column_mid", "single_mid", "single_top") if narrow else ("span_top", "span_bottom", "single_mid", "single_top"),
    )
    caption_position = "above" if rng.random() < 0.12 else "below"
    words = _caption_words(label, separator, caption_text, fonts)

    if layout.startswith("column"):
        block_x0 = _MARGIN_LEFT if rng.random() < 0.5 else _MARGIN_RIGHT - _COLUMN_WIDTH
        block_w = _COLUMN_WIDTH
    else:
        block_x0, block_w = _MARGIN_LEFT, _FULL_WIDTH
    caption_lines = _wrapped(words, size, block_w)
    caption_h = len(caption_lines) * leading
    gap_figure_caption = 7.0
    block_h = fig_h + gap_figure_caption + caption_h

    if layout.endswith("bottom"):
        block_top = _MARGIN_BOTTOM - block_h
    elif layout.endswith("mid"):
        lowest = max(_MARGIN_TOP + 90.0, _MARGIN_BOTTOM - block_h - 90.0)
        block_top = float(rng.uniform(_MARGIN_TOP + 90.0, lowest))
    else:
        block_top = _MARGIN_TOP
    block_bottom = block_top + block_h

    fig_x0 = block_x0 + (block_w - fig_w) / 2.0
    if caption_position == "below":
        fig_top = block_top
        caption_top = fig_top + fig_h + gap_figure_caption
    else:
        caption_top = block_top
        fig_top = caption_top + caption_h + gap_figure_caption
    figure_rect = pymupdf.Rect(fig_x0, fig_top, fig_x0 + fig_w, fig_top + fig_h)
    caption_rect = pymupdf.Rect(block_x0, caption_top, block_x0 + block_w, caption_top + caption_h)

    page = _PagePlan()
    for i, line in enumerate(caption_lines):
        baseline = caption_top + size + i * leading
        _place_line(page.words, line, block_x0, baseline, block_w, size, justify=i + 1 < len(caption_lines))
    if cap["rule"]:
        page.rules.append((block_x0, block_x0 + block_w, block_bottom + 5.0))

    column_x = (_MARGIN_LEFT, _MARGIN_RIGHT - _COLUMN_WIDTH)
    text_gap = 15.0
    regions: list[pymupdf.Rect] = []
    if layout.startswith("single"):
        if layout == "single_mid":
            regions.append(pymupdf.Rect(_MARGIN_LEFT, _MARGIN_TOP, _MARGIN_RIGHT, block_top - text_gap))
        regions.append(pymupdf.Rect(_MARGIN_LEFT, block_bottom + text_gap, _MARGIN_RIGHT, _MARGIN_BOTTOM))
    elif layout.startswith("span"):
        top, bottom = (block_bottom + text_gap, _MARGIN_BOTTOM) if layout == "span_top" else (_MARGIN_TOP, block_top - text_gap)
        regions = [pymupdf.Rect(x, top, x + _COLUMN_WIDTH, bottom) for x in column_x]
    else:
        for x in column_x:
            if abs(x - block_x0) > 1.0:
                regions.append(pymupdf.Rect(x, _MARGIN_TOP, x + _COLUMN_WIDTH, _MARGIN_BOTTOM))
                continue
            if layout == "column_mid":
                regions.append(pymupdf.Rect(x, _MARGIN_TOP, x + _COLUMN_WIDTH, block_top - text_gap))
            regions.append(pymupdf.Rect(x, block_bottom + text_gap, x + _COLUMN_WIDTH, _MARGIN_BOTTOM))
    regions = [r for r in regions if r.height > 40.0]

    body_font = _pick(rng, ("tiro", "helv"))
    bold_font = "tibo" if body_font == "tiro" else "hebo"
    body_size = 9.5 if body_font == "tiro" else 8.8
    body_label = f"Fig. {number}" if word == "FIG." else label
    templates = list(_CITING_TEMPLATES)
    template = templates[int(rng.integers(0, len(templates)))]
    citing = [template.format(label=body_label, what=spec.description)]
    if word.startswith("Fig") or word == "FIG.":
        citing.append(f"Further details are discussed in connection with Figs. {number - 1} and {number}.")
    flow = _Flow(regions, body_font, bold_font, body_size, body_size * 1.22)
    _flow_body(flow, rng, _first_paragraph(rng, citing, bool(rng.random() < 0.5)))
    page.words.extend(flow.words)
    page_label = int(rng.integers(101, 999))
    _furniture(page, journal, page_label, "Page")

    n_pages_choice = float(rng.random())
    if n_pages_choice < 0.2:
        pages = [_text_only_page(rng, journal, page_label - 1, True), page]
        figure_page = 1
    elif n_pages_choice < 0.32:
        pages = [page, _text_only_page(rng, journal, page_label + 1, False)]
        figure_page = 0
    else:
        pages = [page]
        figure_page = 0
    return _DocumentPlan(
        pages=pages, figure_page=figure_page, figure_rect=figure_rect, caption_rect=caption_rect,
        figure_label=label, caption=printed_caption, citing_sentences=citing, layout=layout,
        caption_position=caption_position,
    )


# --- Deliveries --------------------------------------------------------------------


def _pdf_bytes(fig: Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(
        buffer, format="pdf",
        metadata={"CreationDate": None, "Creator": "chromfig benchmark", "Producer": "matplotlib"},
    )
    return buffer.getvalue()


def _outlined_pdf_bytes(fig: Figure) -> bytes:
    """PDF in which glyphs are filled paths, so that the figure has no text layer.

    The path effect makes matplotlib draw text as outlines through its normal path
    route. An SVG with path text converted by MuPDF is not used because MuPDF's SVG
    reader drops dash patterns and clip paths and fills hollow markers, so the drawing
    would no longer match the truth.
    """
    texts = fig.findobj(Text)
    for text in texts:
        text.set_path_effects([Normal()])
    try:
        return _pdf_bytes(fig)
    finally:
        for text in texts:
            text.set_path_effects([])


def _raster_bytes(fig: Figure, delivery: Delivery) -> bytes:
    """Encode the figure as PNG or JPEG at the delivery's DPI, in opaque RGB."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=delivery.dpi)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    output = io.BytesIO()
    if delivery.image_format == "jpeg":
        image.save(output, "JPEG", quality=delivery.jpeg_quality, subsampling=2)
    else:
        image.save(output, "PNG")
    return output.getvalue()


def _place_figure(page: pymupdf.Page, rect: pymupdf.Rect, fig: Figure, delivery: Delivery) -> None:
    """Put the figure on the page at ``rect``, in the delivery's storage form."""
    if delivery.kind == "raster":
        page.insert_image(rect, stream=_raster_bytes(fig, delivery), keep_proportion=False)
        return
    data = _outlined_pdf_bytes(fig) if delivery.kind == "vector_outlined" else _pdf_bytes(fig)
    source = pymupdf.open("pdf", data)
    page.show_pdf_page(rect, source, 0)
    source.close()


def _write_words(page: pymupdf.Page, words: Iterable[_Word]) -> None:
    writer = pymupdf.TextWriter(page.rect)
    for word in words:
        writer.append((word.x, word.y), word.text, font=_font(word.font), fontsize=word.size)
    writer.write_text(page, color=(0.0, 0.0, 0.0))


_OCR_CONFUSIONS = {
    "l": "1", "I": "l", "O": "0", "o": "0", "S": "5", "B": "8", "e": "c", "a": "s", "i": "l", "t": "f", "n": "r",
    ".": ",", "1": "l", "0": "O",
}


def _ocr_garble(text: str, rng: np.random.Generator, rate: float = 0.015) -> str:
    """Introduce the character confusions typical of OCR, at a low rate."""
    return "".join(_OCR_CONFUSIONS.get(c, c) if rng.random() < rate else c for c in text)


def _scan_page(page: pymupdf.Page, skew_deg: float, params: dict[str, float], rng: np.random.Generator) -> bytes:
    """Rasterize a page and degrade it like a scan: rotation, blur, noise, paper tone."""
    pixmap = page.get_pixmap(dpi=_SCAN_DPI, colorspace=pymupdf.csGRAY, alpha=False)
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    rotated = np.asarray(image.rotate(skew_deg, resample=Image.Resampling.BICUBIC, fillcolor=255), dtype=float)
    blurred = ndimage.gaussian_filter(rotated, params["blur_sigma_px"])
    noisy = blurred * params["paper_level"] / 255.0 + rng.normal(0.0, params["noise_sigma"], blurred.shape)
    data = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(data).save(buffer, "JPEG", quality=_SCAN_JPEG_QUALITY)
    return buffer.getvalue()


def _scan_document(source: pymupdf.Document, plan: _DocumentPlan, delivery: Delivery, skew_deg: float, params: dict[str, float], rng: np.random.Generator) -> pymupdf.Document:
    """Replace each page by a full-page degraded image, with an optional hidden text layer."""
    output = pymupdf.open()
    centre = pymupdf.Point(PAGE_WIDTH_PT / 2.0, PAGE_HEIGHT_PT / 2.0)
    for index in range(len(source)):
        page = output.new_page(width=PAGE_WIDTH_PT, height=PAGE_HEIGHT_PT)
        page.insert_image(page.rect, stream=_scan_page(source[index], skew_deg, params, rng), keep_proportion=False)
        if delivery.text_layer == "hidden_ocr":
            writer = pymupdf.TextWriter(page.rect)
            for word in plan.pages[index].words:
                writer.append(
                    (word.x, word.y), _ocr_garble(word.text, rng), font=_font(word.font), fontsize=word.size,
                )
            writer.write_text(page, render_mode=3, morph=(centre, pymupdf.Matrix(skew_deg)))
    return output


def _assemble(case: BenchmarkCase, fig: Figure, plan: _DocumentPlan, skew_deg: float, params: dict[str, float], rng: np.random.Generator) -> pymupdf.Document:
    """Build the document for one case."""
    doc = pymupdf.open()
    for index, page_plan in enumerate(plan.pages):
        page = doc.new_page(width=PAGE_WIDTH_PT, height=PAGE_HEIGHT_PT)
        if index == plan.figure_page:
            _place_figure(page, plan.figure_rect, fig, case.delivery)
        for x0, x1, y in page_plan.rules:
            page.draw_line((x0, y), (x1, y), color=(0.0, 0.0, 0.0), width=0.5)
        _write_words(page, page_plan.words)
    if case.delivery.kind != "scan":
        return doc
    scanned = _scan_document(doc, plan, case.delivery, skew_deg, params, rng)
    doc.close()
    return scanned


# --- Truth records -----------------------------------------------------------------


def _optional_list(values: Optional[np.ndarray]) -> Optional[list[float]]:
    return None if values is None else np.asarray(values, dtype=float).tolist()


def _axis_truth(axis: AxisSpec, side: str) -> dict[str, Any]:
    return {
        "label": axis.title.text,
        "quantity": axis.title.quantity,
        "unit": axis.title.unit,
        "multiplier": axis.title.multiplier,
        "side": side,
        "scale": axis.scale,
        "is_log_quantity": axis.title.is_log_quantity,
        "numeric": axis.numeric,
        "ticks": list(axis.ticks),
        "tick_labels": list(axis.tick_labels),
        "minor_ticks": list(axis.minor_ticks),
        "limits": list(axis.limits),
        "line_drawn": axis.line_drawn,
        "color": axis.color,
        "shared_from": axis.shared_from,
    }


# Drawing constants of error bars and markers in _draw_series and _marker_style, in points.
# The truth needs them to tell which bar ends a reader can see; a test draws a series and
# checks that matplotlib received exactly these values.
ERRBAR_CAPSIZE_PT = 2.0  # matplotlib capsize: half the length of a cap
ERRBAR_CAPTHICK_PT = 0.8  # stroke width of a cap
MARKER_EDGE_WIDTH_PT = 0.8  # stroke width of a marker outline


def _marker_cover(marker: Optional[str], size_pt: Optional[float]) -> Optional[tuple[Any, np.ndarray]]:
    """Outline of the area a marker paints over (a matplotlib Path in points, centred), or None if it paints no area."""
    from matplotlib.markers import MarkerStyle
    from matplotlib.path import Path as MplPath

    if not marker or marker not in _MARKER_CODES or not size_pt:
        return None
    style = MarkerStyle(_MARKER_CODES[marker])
    if not style.is_filled():
        return None  # "+" and "x" are strokes only: a bar end under them still shows between the strokes
    polygons = style.get_path().transformed(style.get_transform()).to_polygons()
    if not polygons:
        return None
    outline = max(polygons, key=len) * float(size_pt)
    return MplPath(outline), outline


def _inside_cover(points: np.ndarray, cover: tuple[Any, np.ndarray], grow: float) -> np.ndarray:
    """True for points inside the outline or within ``grow`` of it (the outline stroke)."""
    path, outline = cover
    inside = path.contains_points(points)
    a, b = outline, np.roll(outline, -1, axis=0)
    seg = b - a
    length2 = np.maximum((seg**2).sum(axis=1), 1e-12)
    t = np.clip(((points[:, None, :] - a[None]) * seg[None]).sum(axis=2) / length2[None], 0.0, 1.0)
    nearest = a[None] + t[..., None] * seg[None]
    distance = np.hypot(*(points[:, None, :] - nearest).transpose(2, 0, 1)).min(axis=1)
    return inside | (distance <= grow)


def _cap_hidden(offset_pt: float, along_x: bool, cover: tuple[Any, np.ndarray]) -> bool:
    """True if the whole cap of a bar end ``offset_pt`` from the marker centre lies under the marker.

    The cap is a stroke of length 2 * capsize and width capthick with butt ends, across the
    bar. Bars are drawn below markers (zorder 2.5 under 3) in the series colour, and the
    marker face (series colour or white) and its outline stroke paint over them; a cap
    entirely inside that area leaves no ink a reader could see. The test is geometric and
    does not depend on the rendering resolution.
    """
    half_w, half_l = ERRBAR_CAPTHICK_PT / 2.0, ERRBAR_CAPSIZE_PT
    along = np.linspace(offset_pt - half_w, offset_pt + half_w, 5)
    across = np.linspace(-half_l, half_l, 41)
    grid_a, grid_c = np.meshgrid(along, across)
    pts = np.column_stack([grid_a.ravel(), grid_c.ravel()])
    if not along_x:
        pts = pts[:, ::-1]
    return bool(_inside_cover(pts, cover, MARKER_EDGE_WIDTH_PT / 2.0).all())


def errbar_end_visibility(series: dict[str, Any], panel: dict[str, Any]) -> Optional[dict[str, Optional[list[Optional[bool]]]]]:
    """Which error-bar ends of a truth series a reader can see, from the truth record alone.

    Returns None for a series without error bars, else one list per extent column
    (``yerr_low``, ``yerr_high``, ``xerr_low``, ``xerr_high``; None where the column is
    None) with, per point, True if the cap at that end shows outside the marker, False if
    it lies wholly under the marker, and None where the point has no bar in that direction
    or the end cannot be placed (a non-positive end on a log axis). Distances in points
    come from the plot rectangle and axis limits; the figure is placed on the page at
    scale 1, so page points are the points of the marker size.
    """
    columns = ("yerr_low", "yerr_high", "xerr_low", "xerr_high")
    if all(series.get(c) is None for c in columns):
        return None
    x0, y0, x1, y1 = panel["plot_rect_pt"]
    y_axis = panel.get("y2") if series.get("y_axis") == "secondary" and panel.get("y2") else panel["y"]
    cover = _marker_cover(series.get("marker"), series.get("marker_size_pt"))
    result: dict[str, Optional[list[Optional[bool]]]] = {}
    for column in columns:
        extents = series.get(column)
        if extents is None:
            result[column] = None
            continue
        along_x = column.startswith("x")
        axis, length_pt = (panel["x"], abs(x1 - x0)) if along_x else (y_axis, abs(y1 - y0))
        values = series["x"] if along_x else series["y"]
        sign = -1.0 if column.endswith("low") else 1.0
        lo, hi = (float(v) for v in axis["limits"])
        log_axis = axis.get("scale") == "log10"
        flags: list[Optional[bool]] = []
        for value, extent in zip(values, extents):
            if extent is None or not math.isfinite(float(extent)) or not math.isfinite(float(value)):
                flags.append(None)
                continue
            end = float(value) + sign * float(extent)
            if log_axis:
                if end <= 0 or float(value) <= 0 or lo <= 0 or hi <= 0:
                    flags.append(None)
                    continue
                offset = abs(math.log10(end) - math.log10(float(value))) / abs(math.log10(hi) - math.log10(lo)) * length_pt
            else:
                offset = abs(float(extent)) / abs(hi - lo) * length_pt
            flags.append(True if cover is None else not _cap_hidden(sign * offset, along_x, cover))
        result[column] = flags
    return result


def _series_truth(series: SeriesSpec) -> dict[str, Any]:
    return {
        "series_id": series.series_id,
        "label": series.label,
        "type": series.type,
        "y_axis": series.y_axis,
        "n_points": int(series.x.size),
        "x": series.x.tolist(),
        "y": series.y.tolist(),
        "yerr_low": _optional_list(series.yerr_low),
        "yerr_high": _optional_list(series.yerr_high),
        "xerr_low": _optional_list(series.xerr_low),
        "xerr_high": _optional_list(series.xerr_high),
        "color": series.color,
        "line_style": series.line_style,
        "line_width_pt": series.line_width,
        "marker": series.marker,
        "marker_filled": series.marker_filled if series.marker else None,
        "marker_size_pt": series.marker_size if series.marker else None,
        "drawn_as": series.drawn_as,
        "connects": series.connects,
        "connected_by": series.connected_by,
        "offset": series.offset,
        "y_true_trace": _optional_list(series.y_true_trace),
        "peaks": [asdict(p) for p in series.peaks] or None,
        "elution_mode": series.elution_mode,
        "n_vector_paths": series.path_chunks,
    }


def _frac_to_page(frac: tuple[float, float, float, float], rect: pymupdf.Rect) -> list[float]:
    """Convert a bottom-left figure-fraction box to page points."""
    x0, y0, x1, y1 = frac
    return [
        rect.x0 + x0 * rect.width, rect.y1 - y1 * rect.height, rect.x0 + x1 * rect.width, rect.y1 - y0 * rect.height,
    ]


def _panel_truth(panel: PanelSpec, rect: pymupdf.Rect) -> dict[str, Any]:
    assert panel.rect_frac is not None
    series_truth = [_series_truth(s) for s in panel.series]
    record = {
        "panel_id": panel.panel_id,
        "printed_label": panel.printed_label,
        "printed_label_bbox_pt": _frac_to_page(panel.label_bbox_frac, rect) if panel.label_bbox_frac else None,
        "kind": panel.kind,
        "expected_class": panel.expected_class,
        "plot_rect_pt": _frac_to_page(panel.rect_frac, rect),
        "inset_of": panel.inset_of,
        "segment_of": panel.segment_of,
        "x": _axis_truth(panel.x, "bottom"),
        "y": _axis_truth(panel.y, "left"),
        "y2": _axis_truth(panel.y2, "right") if panel.y2 is not None else None,
        "n_series": sum(1 for s in panel.series if s.type != "connecting_line"),
        "series": series_truth,
        "legend": {
            "location": panel.legend.location,
            "framed": panel.legend.framed,
            "entries": [{"label": s.label, "series_id": s.series_id} for s in panel.series if s.label and s.type != "connecting_line"],
            "bbox_pt": _frac_to_page(panel.legend.bbox_frac, rect) if panel.legend.bbox_frac else None,
        },
        "annotations": [
            {
                "text": note.text,
                "x": note.x,
                "y": note.y,
                "color": note.color,
                "role": note.role,
                "arrow_to": list(note.arrow_to) if note.arrow_to else None,
                "series_id": note.series_id,
                "bbox_pt": _frac_to_page(note.bbox_frac, rect) if note.bbox_frac else None,
            }
            for note in panel.annotations
        ],
        "guides_x": list(panel.guides),
    }
    for item in series_truth:  # needs the plot rectangle and axes of the panel record
        item["errbar_end_visible"] = errbar_end_visibility(item, record)
    return record


def _truth_record(
    case: BenchmarkCase,
    spec: FigureSpec,
    plan: _DocumentPlan,
    seed: int,
    skew_deg: float,
    scan_params: Optional[dict[str, float]],
) -> dict[str, Any]:
    """Everything known about a case, in the schema documented at the top of this module."""
    delivery, recipe = case.delivery, case.recipe
    style = asdict(recipe.style)
    style["font_resolved"] = _resolve_font(recipe.style.font)
    style["legend"] = next((p.legend.location for p in spec.panels), "none")
    attributes = {
        "family": recipe.family,
        "recipe": recipe.recipe_id,
        "style": style,
        "delivery": delivery.kind,
        "delivery_key": delivery.key,
        "dpi": delivery.dpi,
        "image_format": delivery.image_format,
        "jpeg_quality": delivery.jpeg_quality,
        "skew_deg": skew_deg if delivery.kind == "scan" else None,
        "scan_params": scan_params,
        "text_layer": delivery.text_layer,
        "page_layout": plan.layout,
        "caption_position": plan.caption_position,
    }
    centre = [PAGE_WIDTH_PT / 2.0, PAGE_HEIGHT_PT / 2.0]
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": case.case_id,
        "data_status": "synthetic_reference",
        "seed": seed,
        "attributes": attributes,
        "page_number": plan.figure_page + 1,
        "n_pages": len(plan.pages),
        "page_size_pt": [PAGE_WIDTH_PT, PAGE_HEIGHT_PT],
        "page_transform": {"type": "rotation", "angle_ccw_deg": skew_deg, "center_pt": centre} if delivery.kind == "scan" else None,
        "figure_label": plan.figure_label,
        "caption": plan.caption,
        "caption_bbox_pt": list(plan.caption_rect),
        "figure_bbox_pt": list(plan.figure_rect),
        "citing_sentences": plan.citing_sentences,
        "expected_class": spec.expected_class,
        "expected_subtype": spec.expected_subtype,
        "acceptable_classes": list(spec.acceptable_classes or (spec.expected_class,)),
        "panels": [_panel_truth(panel, plan.figure_rect) for panel in spec.panels],
    }


def _dumps(value: Any, indent: int = 0) -> str:
    """JSON with one key per line and numeric arrays kept on one line."""
    pad = " " * indent
    if isinstance(value, dict):
        if not value:
            return "{}"
        body = ",\n".join(f'{pad} {json.dumps(k)}: {_dumps(v, indent + 1)}' for k, v in value.items())
        return "{\n" + body + "\n" + pad + "}"
    if isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        body = ",\n".join(f"{pad} {_dumps(v, indent + 1)}" for v in value)
        return "[\n" + body + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def panel_to_page(panel: dict[str, Any], x: Sequence[float], y: Sequence[float], y_axis: str = "primary") -> tuple[np.ndarray, np.ndarray]:
    """Map data coordinates of a truth panel to page points (before any scan rotation)."""
    x0, y0, x1, y1 = panel["plot_rect_pt"]
    fx = _axis_fraction(panel["x"], np.asarray(x, dtype=float))
    fy = _axis_fraction(panel["y2" if y_axis == "secondary" else "y"], np.asarray(y, dtype=float))
    return x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)


def _axis_fraction(axis: dict[str, Any], values: np.ndarray) -> np.ndarray:
    """Fractional position along an axis, 0 at the first limit and 1 at the second."""
    lo, hi = axis["limits"]
    if axis["scale"] == "log10":
        return (np.log10(values) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return (values - lo) / (hi - lo)


def apply_page_transform(truth: dict[str, Any], x_pt: np.ndarray, y_pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply a case's scan rotation to page points; a no-op when the case has none."""
    transform = truth.get("page_transform")
    if transform is None:
        return np.asarray(x_pt, dtype=float), np.asarray(y_pt, dtype=float)
    cx, cy = transform["center_pt"]
    theta = math.radians(transform["angle_ccw_deg"])
    dx, dy = np.asarray(x_pt, dtype=float) - cx, np.asarray(y_pt, dtype=float) - cy
    return cx + dx * math.cos(theta) + dy * math.sin(theta), cy - dx * math.sin(theta) + dy * math.cos(theta)


# --- Public entry points -----------------------------------------------------------


def _write_case(case: BenchmarkCase, spec: FigureSpec, plan: _DocumentPlan, fig: Figure, out_dir: Path, seed: int) -> dict[str, Any]:
    """Write one PDF and its truth file; return the manifest entry."""
    rng = _rng(seed, case.case_id, "delivery")
    skew_deg = 0.0
    scan_params: Optional[dict[str, float]] = None
    if case.delivery.kind == "scan":
        skew_deg = float(_rounded(rng.uniform(0.3, 1.5) * rng.choice([-1.0, 1.0]), 4))
        scan_params = {
            "blur_sigma_px": float(_rounded(rng.uniform(0.5, 0.9), 3)),
            "noise_sigma": float(_rounded(rng.uniform(2.5, 6.0), 3)),
            "paper_level": float(_rounded(rng.uniform(244.0, 252.0), 4)),
        }
    doc = _assemble(case, fig, plan, skew_deg, scan_params or {}, rng)
    doc.set_metadata({
        "title": f"chromfig benchmark {case.case_id}",
        "author": "chromfig benchmark generator",
        "subject": "Synthetic reference page with known plotted data",
        "creator": "chromfig.benchmark.generate",
        "producer": "PyMuPDF",
    })
    pdf_path = out_dir / "pdfs" / f"{case.case_id}.pdf"
    doc.save(str(pdf_path), garbage=4, deflate=True, no_new_id=True)
    doc.close()
    truth = _truth_record(case, spec, plan, seed, skew_deg, scan_params)
    truth_bytes = (_dumps(truth) + "\n").encode("utf-8")
    truth_path = out_dir / "truth" / f"{case.case_id}.json"
    truth_path.write_bytes(truth_bytes)
    logger.info("wrote benchmark case %s", case.case_id)
    return {
        "case_id": case.case_id,
        "family": case.recipe.family,
        "recipe": case.recipe.recipe_id,
        "style": truth["attributes"]["style"],
        "delivery": case.delivery.kind,
        "delivery_key": case.delivery.key,
        "dpi": case.delivery.dpi,
        "image_format": case.delivery.image_format,
        "jpeg_quality": case.delivery.jpeg_quality,
        "skew_deg": truth["attributes"]["skew_deg"],
        "text_layer": case.delivery.text_layer,
        "page_layout": plan.layout,
        "caption_position": plan.caption_position,
        "n_pages": len(plan.pages),
        "page_number": plan.figure_page + 1,
        "expected_class": spec.expected_class,
        "expected_subtype": spec.expected_subtype,
        "n_panels": len(spec.panels),
        "pdf": f"pdfs/{case.case_id}.pdf",
        "truth": f"truth/{case.case_id}.json",
        "pdf_sha256": _sha256(pdf_path.read_bytes()),
        "truth_sha256": _sha256(truth_bytes),
    }


def generate_cases(cases: Sequence[BenchmarkCase], out_dir: Path, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Generate the given cases under ``out_dir``; return one manifest entry per case."""
    out_dir = Path(out_dir)
    (out_dir / "pdfs").mkdir(parents=True, exist_ok=True)
    (out_dir / "truth").mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for recipe_id, group in itertools.groupby(cases, key=lambda case: case.recipe.recipe_id):
        members = list(group)
        recipe = members[0].recipe
        with matplotlib.rc_context(_rc_params(recipe.style)):
            spec = recipe.builder(_rng(seed, recipe_id, "data"), recipe.style)
            _validate_spec(spec)
            plan = _plan_document(_rng(seed, recipe_id, "page"), spec)
            figure = _draw_figure(spec, recipe.style)
            entries.extend(_write_case(case, spec, plan, figure, out_dir, seed) for case in members)
    return entries


def _case_matrix(entries: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Counts of cases by family and delivery key."""
    matrix: dict[str, dict[str, int]] = {}
    for entry in entries:
        row = matrix.setdefault(entry["family"], {})
        row[entry["delivery_key"]] = row.get(entry["delivery_key"], 0) + 1
    return {family: dict(sorted(row.items())) for family, row in sorted(matrix.items())}


def generate_benchmark(out_dir: Path, seed: int = DEFAULT_SEED, subset: Optional[str] = None) -> list[str]:
    """Write the reference PDFs, truth files and manifest; return the case ids.

    ``subset`` is ``None`` for the full design or ``"smoke"`` for a small fast subset.
    The same seed gives the same data and files.
    """
    out_dir = Path(out_dir)
    cases = list_cases(subset)
    entries = generate_cases(cases, out_dir, seed)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator": "chromfig.benchmark.generate",
        "chromfig_version": __version__,
        "generator_sha256": _sha256(Path(__file__).read_bytes()),
        "seed": seed,
        "subset": subset,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "pymupdf": pymupdf.__version__,
            "pillow": PIL.__version__,
        },
        "n_cases": len(entries),
        "case_matrix": _case_matrix(entries),
        "cases": entries,
    }
    (out_dir / "manifest.json").write_bytes((_dumps(manifest) + "\n").encode("utf-8"))
    return [entry["case_id"] for entry in entries]
