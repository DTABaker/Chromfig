"""Shared data model for the pipeline.

Coordinate conventions
----------------------
- ``*_pt`` values are PDF page coordinates in points (1/72 inch), origin at the
  top-left of the page as displayed (PyMuPDF convention, y increases downward).
- All other geometry is in *figure pixels*: ``u`` is the column, ``v`` is the
  row, origin at the top-left of the figure raster, and integer coordinates are
  pixel centres. ``v`` increases downward, so the data y value usually decreases
  as ``v`` increases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

SCHEMA_VERSION = "1.0"
DATA_STATUS = "digitized_estimate"

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1

FIGURE_STATUSES = ("digitized", "partial", "unsupported", "failed")
PANEL_STATES = ("digitized", "doubtful", "relative", "failed", "unsupported")
CLASS_LABELS = ("chromatogram", "critical_diagram", "other", "uncertain")
SERIES_TYPES = ("continuous_curve", "measured_marker", "fitted_line", "connecting_line", "other_line")
STORAGE_KINDS = ("raster_embedded", "vector", "mixed", "scanned_page", "unknown")


@dataclass
class QualityFlag:
    code: str
    severity: str  # info | warning | error
    message: str = ""
    scope: str = "figure"  # figure | panel | axis | series
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TextToken:
    """A word in figure pixel coordinates, from the PDF text layer or OCR."""

    text: str
    bbox: BBox
    conf: float  # 0-100; 100 for born-digital PDF text
    source: str  # "pdf_text" | "ocr"
    rotation: int = 0  # 0, 90 or 270 degrees


@dataclass
class TextLine:
    """A line of page text in page points, used for layout analysis."""

    text: str
    bbox_pt: BBox
    size: float = 0.0
    font: str = ""
    bold: bool = False
    rotation: int = 0
    source: str = "pdf_text"  # "pdf_text" | "ocr"
    block_id: int = -1
    kind: str = "unknown"  # unknown | body | caption | header_footer | other


@dataclass
class FigureCandidate:
    """A located figure region on a PDF page."""

    figure_key: str  # unique in the document, e.g. "p006_fig06" or "p006_unnumbered01"
    pdf_path: str
    page_number: int  # 1-based
    page_size_pt: tuple[float, float]
    bbox_pt: BBox
    figure_label: Optional[str] = None  # as printed, e.g. "Fig. 6"
    figure_number: Optional[str] = None  # e.g. "6" or "S3"
    caption: str = ""
    caption_bbox_pt: Optional[BBox] = None
    mentions: list[str] = field(default_factory=list)  # sentences citing the figure
    storage: str = "unknown"  # one of STORAGE_KINDS
    native_dpi: Optional[float] = None
    n_images: int = 0
    n_vector_paths: int = 0
    is_scheme: bool = False
    rotation: int = 0  # degrees the figure is rotated on the page (0, 90, 270)
    flags: list[QualityFlag] = field(default_factory=list)


@dataclass
class FigureRaster:
    """Rendered pixels for one figure and the mapping back to page points."""

    rgb: np.ndarray  # H x W x 3, uint8
    dpi: float
    origin_pt: tuple[float, float]  # page position of pixel (0, 0)
    deskew_deg: float = 0.0
    source_dpi: Optional[float] = None
    rotation: int = 0  # how the figure sits on the page (see FigureCandidate.rotation); rgb is turned upright

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def scale(self) -> float:
        """Pixels per point."""
        return self.dpi / 72.0

    def pt_to_px(self, x_pt: float, y_pt: float) -> tuple[float, float]:
        dx = (x_pt - self.origin_pt[0]) * self.scale
        dy = (y_pt - self.origin_pt[1]) * self.scale
        if self.rotation == 90:
            return (-dy, dx)
        if self.rotation == 270:
            return (dy, -dx)
        return (dx, dy)

    def px_to_pt(self, u: float, v: float) -> tuple[float, float]:
        if self.rotation == 90:
            dx, dy = v, -u
        elif self.rotation == 270:
            dx, dy = -v, u
        else:
            dx, dy = u, v
        return (dx / self.scale + self.origin_pt[0], dy / self.scale + self.origin_pt[1])


@dataclass
class Tick:
    pos: float  # column for x axes, row for y axes (sub-pixel)
    major: bool = True
    length_px: float = 0.0
    side: str = "out"  # in | out | both
    label: Optional[str] = None  # label text as read
    value: Optional[float] = None  # numeric value printed at this tick
    label_conf: Optional[float] = None
    label_source: Optional[str] = None  # pdf_text | ocr | ocr_targeted (re-read of the tick-label strip)
    used_in_fit: bool = False
    residual_px: Optional[float] = None
    position_source: str = "ink"  # ink | vector | label_center | lattice (the tick stroke is hidden; placed on the regular spacing of the labelled ticks)


@dataclass
class AxisCalibration:
    """Mapping between a pixel coordinate and the printed axis value.

    linear: value = slope * px + intercept
    log10:  log10(value) = slope * px + intercept
    """

    scale: str  # "linear" | "log10"
    slope: float
    intercept: float
    method: str  # e.g. "tick_labels", "log_lattice_single_label", "shared:<panel_id>"
    n_ticks_used: int = 0
    n_ticks_rejected: int = 0
    rms_px: float = 0.0
    max_abs_px: float = 0.0
    alternative_scale: Optional[str] = None  # the rejected scale if it was a close call
    notes: str = ""

    def px_to_value(self, px: np.ndarray | float) -> np.ndarray | float:
        out = self.slope * np.asarray(px, dtype=float) + self.intercept
        return np.power(10.0, out) if self.scale == "log10" else out

    def value_to_px(self, value: np.ndarray | float) -> np.ndarray | float:
        v = np.asarray(value, dtype=float)
        target = np.log10(v) if self.scale == "log10" else v
        return (target - self.intercept) / self.slope

    def data_units_per_px(self, px: float) -> float:
        """Absolute size of one pixel in axis units at position ``px``."""
        if self.scale == "log10":
            return abs(float(self.px_to_value(px + 0.5)) - float(self.px_to_value(px - 0.5)))
        return abs(self.slope)


@dataclass
class Axis:
    orientation: str  # "x" | "y"
    side: str  # bottom | top | left | right
    role: str = "primary"  # primary | secondary
    line_pos: float = 0.0  # row for an x axis, column for a y axis
    line_start: float = 0.0
    line_end: float = 0.0
    thickness: float = 1.0
    ticks: list[Tick] = field(default_factory=list)
    title_raw: Optional[str] = None  # as read
    title_source: Optional[str] = None  # pdf_text | ocr | ocr_targeted (re-read of the title strip) | inherited (from an aligned panel that shares the axis)
    title_conf: Optional[float] = None
    quantity: Optional[str] = None  # e.g. "Molar mass"
    unit: Optional[str] = None  # as printed, e.g. "g/mol"
    multiplier: Optional[str] = None  # printed scale factor text, never applied to values
    is_log_quantity: bool = False  # the title itself names a logarithm (e.g. "log M")
    calibration: Optional[AxisCalibration] = None
    limits: Optional[tuple[float, float]] = None  # value at line_start and line_end
    flags: list[QualityFlag] = field(default_factory=list)
    # Where the printed multiplier was found and what it says; never applied to values.
    multiplier_source: Optional[str] = None  # "title" | "axis_end" (an inherited title keeps its source)
    multiplier_factor: Optional[float] = None  # the number printed in the multiplier (1e-3 for "x 10^-3"); None if the print is ambiguous
    multiplier_value_factor: Optional[float] = None  # quantity = printed value * this; None when the direction cannot be told
    multiplier_meaning: Optional[str] = None  # plain statement of what the multiplier means for the printed values
    labelled_range: Optional[tuple[float, float]] = None  # smallest and largest printed value used in the calibration


@dataclass
class Series:
    """One recovered curve or point series.

    Extraction modules fill ``u`` and ``v``. The pipeline fills ``x`` and ``y``
    through the panel's calibration, so that the conversion lives in one place.
    """

    series_id: str
    series_type: str  # one of SERIES_TYPES
    u: np.ndarray
    v: np.ndarray
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    y_axis_role: str = "primary"  # primary | secondary
    label: Optional[str] = None
    label_source: Optional[str] = None  # legend | caption | annotation
    color_rgb: Optional[tuple[int, int, int]] = None
    line_style: Optional[str] = None  # solid | dashed | dotted
    marker_shape: Optional[str] = None  # circle | square | triangle_up | triangle_down | diamond | plus | cross | star | other
    marker_filled: Optional[bool] = None
    stroke_width_px: Optional[float] = None
    # pixel-space error bars, as positive extents from the point (NaN when absent)
    err_v_low: Optional[np.ndarray] = None   # toward larger v (lower on screen)
    err_v_high: Optional[np.ndarray] = None  # toward smaller v (higher on screen)
    err_u_low: Optional[np.ndarray] = None
    err_u_high: Optional[np.ndarray] = None
    y_err_low: Optional[np.ndarray] = None
    y_err_high: Optional[np.ndarray] = None
    x_err_low: Optional[np.ndarray] = None
    x_err_high: Optional[np.ndarray] = None
    point_flags: Optional[list[str]] = None  # same length as u; ';'-joined codes or ""
    extraction: str = "raster"  # raster | vector
    sampling: dict[str, Any] = field(default_factory=dict)
    flags: list[QualityFlag] = field(default_factory=list)


@dataclass
class Classification:
    label: str  # one of CLASS_LABELS
    subtype: Optional[str] = None
    score: float = 0.0  # rule score, not a calibrated probability
    evidence: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


@dataclass
class PanelOutcome:
    """What became of one panel. ``pipeline.panel_outcome`` is the only place that decides it.

    ``digitized``: calibrated x and y, at least one exported series, and no flag that puts
    an exported value in doubt. ``doubtful``: the same, but with such flags. ``relative``:
    exported with y as a fraction of the plot height. ``failed`` and ``unsupported``:
    nothing exported.
    """

    state: str  # one of PANEL_STATES
    reason: str = ""  # why the panel does not count as digitized; empty when it does
    review_reasons: list[str] = field(default_factory=list)  # what to check before using the exported values
    exported: bool = False  # the panel has rows in the CSV


@dataclass
class Panel:
    panel_id: str  # printed label if known ("a", "B", "1"), otherwise "p1", "p2", ... or "main"
    printed_label: Optional[str] = None
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)  # outer extent including axis labels
    plot_rect: BBox = (0.0, 0.0, 0.0, 0.0)  # the data area
    axes: list[Axis] = field(default_factory=list)
    series: list[Series] = field(default_factory=list)
    classification: Optional[Classification] = None
    inset_of: Optional[str] = None
    legend_bbox: Optional[BBox] = None
    legend_entries: list[dict[str, Any]] = field(default_factory=list)
    flags: list[QualityFlag] = field(default_factory=list)
    outcome: Optional[PanelOutcome] = None  # set by the pipeline's status step
    # Independent ink audit (chromfig.audit): metrics, flags and regions, as a plain dict. A warning
    # layer only: values are never changed, and an empty audit is not a validation.
    audit: Optional[dict[str, Any]] = None

    def axis(self, orientation: str, role: str = "primary") -> Optional[Axis]:
        for ax in self.axes:
            if ax.orientation == orientation and ax.role == role:
                return ax
        return None


@dataclass
class FigureResult:
    candidate: FigureCandidate
    status: str = "failed"  # one of FIGURE_STATUSES
    status_reason: str = ""
    extraction_method: str = ""  # vector | raster_embedded | raster_rendered | raster_scanned
    panels: list[Panel] = field(default_factory=list)
    classification: Optional[Classification] = None  # figure-level summary
    flags: list[QualityFlag] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)
    render_dpi: Optional[float] = None
    deskew_deg: float = 0.0
    timing_s: Optional[float] = None
    review_recommended: bool = False  # look at the overlay before using the exported values (derived from the flags)
    review_reasons: list[str] = field(default_factory=list)  # one entry per flag behind review_recommended
