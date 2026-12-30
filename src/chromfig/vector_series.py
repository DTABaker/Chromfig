"""Series extraction from the vector drawings of a PDF figure.

The module works in figure pixels only (``u``, ``v``); pixel-to-data conversion is
done elsewhere. ``collect_vector_paths`` turns the drawings of a page into connected
pieces, ``extract_vector_series`` recognises curves and markers among them, and
``assess_vector_route`` says whether a panel has enough stroke content to use this
route at all.

What the recognition has to cope with, all seen in real PDFs: curves stored as
several paths that must be chained head to tail; glyphs drawn as filled outlines;
markers repeated as separate drawings, or hundreds of them inside one drawing, or
built from separate spokes that all start at the marker centre; dotted connectors
emitted as tiny fills; legend keys drawn as paths; clip rectangles; axis lines and
ticks that are ordinary paths; filled regions; dash patterns.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pymupdf
from scipy.spatial import cKDTree

from .flags import make_flag
from .models import BBox, FigureCandidate, FigureRaster, Panel, Series, TextToken
from .pdfio import is_identity_rotation

log = logging.getLogger(__name__)

__all__ = [
    "VectorPath",
    "VectorRouteDecision",
    "VectorSeriesConfig",
    "assess_vector_route",
    "collect_vector_paths",
    "extract_vector_series",
]

RGB = tuple[int, int, int]
Point = tuple[float, float]
Matrix = tuple[float, float, float, float, float, float]

_SAME_POINT_PT = 1e-3  # coincident path vertices as written by a producer, in points


@dataclass
class VectorSeriesConfig:
    """Thresholds of the vector route. Lengths are in PDF points unless noted."""

    bezier_step_pt: float = 0.6  # flattening step along a Bezier control polygon
    bezier_max_points: int = 64  # upper limit of points per Bezier segment
    join_tol_pt: float = 0.05  # gap that still joins a chunk to the previous one (real joints: 0-0.004)
    join_search_chains: int = 64  # how many recent open chains are tried per piece
    axis_tol_pt: float = 1.2  # a path within this distance of an axis or frame line coincides with it
    tick_max_fraction: float = 0.08  # longest tick, as a fraction of the shorter plot side
    grid_min_fraction: float = 0.55  # straight H/V line spanning this fraction of the plot is a grid or guide line
    plot_margin_pt: float = 2.0  # margin around the plot rectangle when selecting paths
    edge_margin_pt: float = 0.5  # vertices this far outside the plot rectangle count as visible
    marker_min_pt: float = 0.9  # smallest marker extent
    marker_max_pt: float = 14.0  # largest marker extent
    marker_max_plot_fraction: float = 0.12  # largest marker extent relative to the shorter plot side
    size_ratio_tol: float = 1.25  # members of one marker series differ in size by less than this
    star_hub_tol_pt: float = 0.15  # arms of a star meet within this distance of the hub
    star_max_arms: int = 12
    star_arm_ratio: float = 1.6  # longest over shortest arm of one star (an asterisk has arms of 1 and sqrt 2)
    min_marker_points: int = 2  # smallest number of markers forming a series
    duplicate_mark_tol_pt: float = 0.1  # a series redrawn with its marks this close to the first copy is one series (pt)
    other_shape_min_points: int = 8  # a shape outside the named templates needs this many repeats (arrowheads!)
    tiny_marker_pt: float = 1.4  # markers smaller than this are only believed when repeated often (dash fragments!)
    tiny_marker_min_points: int = 8  # how often
    run_gap_markers: int = 3  # other markers drawn in between that end a run of one signature
    legend_key_max_markers: int = 3  # marker runs of at most this many members may be legend keys
    legend_tail_jump_factor: float = 2.0  # jump, in median spacings, that detaches a run's last marker
    legend_line_min_pt: float = 6.0  # shortest legend line key
    legend_line_max_pt: float = 70.0  # longest legend line key
    legend_stack_min_rows: int = 3  # regularly stacked keys of at least this many rows need no text evidence
    legend_row_tol_pt: float = 2.5  # key elements this close in v share a row
    legend_column_tol_pt: float = 2.0  # key elements this close in u share a column
    legend_gap_ratio: float = 1.7  # irregularity allowed between row spacings of a stacked legend
    text_gap_factor: float = 4.0  # maximum gap from key to label, in label heights
    text_row_factor: float = 0.8  # maximum v offset from key to label, in label heights
    text_word_gap_factor: float = 1.6  # maximum gap between words of a label, in label heights
    label_line_gap_factor: float = 0.6  # a text line starting this close below a label (in line heights) at its left edge continues it
    label_min_conf: float = 50.0  # OCR words below this confidence are not used in legend labels
    glyph_neighbour_factor: float = 1.5  # glyphs within this many heights form a text line
    errorbar_tol_pt: float = 0.3  # an error bar passes this close to the marker centre
    errorbar_min_fraction: float = 0.6  # below this fraction of markers with bars the bars are flagged unresolved
    errorbar_ignore_fraction: float = 0.1  # below this fraction the marks are stray fragments (dotted connectors): not error bars at all
    connect_vertex_tol_pt: float = 0.15  # a polyline vertex this close to a marker centre carries that marker
    connect_line_tol_pt: float = 0.18  # a marker centre this close to a polyline lies on it (spline connectors)
    connect_min_fraction: float = 0.9  # fraction of markers (or of vertices) that must coincide for a connecting line
    connect_small_run_markers: int = 8  # runs up to this size tolerate one marker off the line
    connect_small_run_fraction: float = 0.7  # the fraction required for those runs (at least three markers)
    fit_marker_fraction: float = 0.6  # fraction of markers near a smooth line for it to count as a fit
    fit_marker_tol_factor: float = 3.0  # how near, in marker sizes
    fit_marker_tol_plot_fraction: float = 0.02  # how near, in plot diagonals
    fit_max_extrema: int = 0  # a line with a turning point is a trace (a peak), not a fit
    fit_max_markers: int = 400  # markers tested per line, for speed
    straight_tol_px: float = 1.0  # polyline straight if every vertex is within this of the chord
    dense_curve_vertices: int = 20  # polylines with at least this many vertices are curve material
    dense_curve_min_extent: float = 0.04  # ... if they span this fraction of the plot
    short_line_fraction: float = 0.25  # few-vertex lines below this fraction of the plot diagonal are clutter
    sparse_vertices: int = 8  # polylines up to this many vertices are checked for shape clutter
    min_curve_extent: float = 0.08  # polylines between sparse and dense must span this fraction of the plot
    dash_chain_min_pieces: int = 8  # shortest chain of separately emitted dashes
    dash_chain_gap_factor: float = 3.0  # dash gap allowed, in dash lengths
    dash_chain_min_span_fraction: float = 0.15  # shortest span of a dash chain, as a fraction of plot width
    dash_chain_min_alignment: float = 0.0  # the step to the next dash must not turn back on a dash (cosine; 0.13 at the apex of real dashed peaks, -0.5 for sticks)
    max_line_width_pt: float = 6.0  # wider strokes are highlights or decoration, never data lines
    route_min_stroke_fraction: float = 0.5  # suitable: stroke length of at least this fraction of the plot width
    route_min_markers: int = 6  # suitable: at least this many marker-like pieces
    route_min_piece_fraction: float = 0.03  # strokes shorter than this fraction of the plot width are not counted
    keep_connecting_lines: bool = False  # also return polylines that only join markers
    stick_max_width_fraction: float = 0.006  # a polyline narrower than this fraction of the plot width is a stick
    stick_max_width_pt: float = 0.8  # ... or narrower than this, whichever is larger
    stick_min_height_fraction: float = 0.05  # and taller than this fraction of the plot height


@dataclass
class VectorPath:
    """One connected piece of a PDF drawing, in figure pixels.

    ``points`` keeps the original vertices in drawing order; Bezier segments are
    flattened, keeping their end points. A closed piece does not repeat its first
    vertex at the end.
    """

    points: np.ndarray  # N x 2 array of (u, v)
    closed: bool
    stroke_rgb: Optional[RGB]
    fill_rgb: Optional[RGB]
    stroke_width_px: float
    dash: tuple[float, ...]  # dash array as written in the PDF; empty when solid
    drawing: int  # position of the source drawing in page order
    piece: int  # position of this piece within its drawing
    n_curved: int = 0  # Bezier segments flattened into this piece
    clip_px: Optional[BBox] = None  # visible area in pixels, None when not clipped
    vertex_mask: Optional[np.ndarray] = None  # True for points written in the PDF, False for flattened points
    fill_opacity: float = 1.0  # fill alpha as written in the PDF (1 = opaque)
    emitted_pattern: tuple[float, ...] = ()  # (dash, gap) in points of a key built from separately drawn dashes
    bbox: BBox = field(init=False)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float).reshape(-1, 2)
        self.vertex_mask = np.ones(self.points.shape[0], dtype=bool) if self.vertex_mask is None else np.asarray(self.vertex_mask, dtype=bool)
        low = self.points.min(axis=0)
        high = self.points.max(axis=0)
        self.bbox = (float(low[0]), float(low[1]), float(high[0]), float(high[1]))

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_vertices(self) -> int:
        """Vertices written in the PDF; flattened Bezier points are not counted."""
        return int(np.count_nonzero(self.vertex_mask))

    @property
    def filled(self) -> bool:
        return self.fill_rgb is not None

    @property
    def stroked(self) -> bool:
        return self.stroke_rgb is not None

    @property
    def order(self) -> tuple[int, int]:
        return (self.drawing, self.piece)


@dataclass(frozen=True)
class VectorRouteDecision:
    """Whether a panel has enough non-glyph, non-axis stroke content for the vector route."""

    suitable: bool
    reason: str
    stroke_length_px: float
    n_markers: int
    n_curve_pieces: int


# ---------------------------------------------------------------------------
# Reading drawings
# ---------------------------------------------------------------------------


def _rgb(color: Optional[Sequence[float]]) -> Optional[RGB]:
    """Convert PyMuPDF colour components to 8-bit RGB."""
    if color is None:
        return None
    values = [float(c) for c in color]
    if len(values) == 1:
        values = values * 3
    if len(values) != 3:
        return None
    return (
        int(round(min(1.0, max(0.0, values[0])) * 255)),
        int(round(min(1.0, max(0.0, values[1])) * 255)),
        int(round(min(1.0, max(0.0, values[2])) * 255)),
    )


def _flatten_bezier(p0: Point, p1: Point, p2: Point, p3: Point, step: float, max_points: int) -> list[Point]:
    """Sample a cubic Bezier segment after its first point; the last point is kept exactly."""
    control = (
        math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        + math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        + math.hypot(p3[0] - p2[0], p3[1] - p2[1])
    )
    count = max(2, min(max_points, int(math.ceil(control / max(step, 1e-6)))))
    out: list[Point] = []
    for i in range(1, count):
        t = i / count
        s = 1.0 - t
        out.append(
            (
                s * s * s * p0[0] + 3 * s * s * t * p1[0] + 3 * s * t * t * p2[0] + t * t * t * p3[0],
                s * s * s * p0[1] + 3 * s * s * t * p1[1] + 3 * s * t * t * p2[1] + t * t * t * p3[1],
            )
        )
    out.append(p3)
    return out


def _subpaths(items: Sequence[tuple], step: float, max_points: int) -> list[tuple[list[Point], list[bool], int, bool]]:
    """Split drawing items into connected pieces: points, written-vertex flags, Bezier count, closed by operator."""
    pieces: list[tuple[list[Point], list[bool], int, bool]] = []
    current: list[Point] = []
    flags: list[bool] = []
    curved = 0

    def flush() -> None:
        nonlocal current, flags, curved
        if len(current) >= 2:
            pieces.append((current, flags, curved, False))
        current, flags, curved = [], [], 0

    for item in items:
        kind = item[0]
        if kind == "re":
            flush()
            x0, y0, x1, y1 = item[1][:4]
            pieces.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [True] * 4, 0, True))
        elif kind == "qu":
            flush()
            ul, ur, ll, lr = item[1]
            pieces.append(([tuple(ul), tuple(ur), tuple(lr), tuple(ll)], [True] * 4, 0, True))
        elif kind in ("l", "c"):
            p0 = (float(item[1][0]), float(item[1][1]))
            if current and (abs(current[-1][0] - p0[0]) > _SAME_POINT_PT or abs(current[-1][1] - p0[1]) > _SAME_POINT_PT):
                flush()
            if not current:
                current = [p0]
                flags = [True]
            if kind == "l":
                current.append((float(item[2][0]), float(item[2][1])))
                flags.append(True)
            else:
                sampled = _flatten_bezier(p0, tuple(item[2][:2]), tuple(item[3][:2]), tuple(item[4][:2]), step, max_points)
                current.extend(sampled)
                flags.extend([False] * (len(sampled) - 1) + [True])
                curved += 1
    flush()
    return pieces


def _parse_dash(raw: object) -> tuple[float, ...]:
    """Dash array of a PyMuPDF dash string such as ``[ 3 2 ] 0``; empty when solid."""
    if not isinstance(raw, str) or "[" not in raw or "]" not in raw:
        return ()
    inner = raw[raw.index("[") + 1 : raw.index("]")]
    values = []
    for token in inner.split():
        try:
            values.append(float(token))
        except ValueError:
            return ()
    return tuple(values) if any(v > 0 for v in values) else ()


def _intersect(a: Optional[BBox], b: BBox) -> BBox:
    """Intersection of two boxes; None stands for an unbounded box."""
    if a is None:
        return b
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _to_display(points: np.ndarray, matrix: Optional[Matrix]) -> np.ndarray:
    """Apply the page rotation matrix, when there is one, to page points."""
    if matrix is None:
        return points
    a, b, c, d, e, f = matrix
    return np.column_stack((a * points[:, 0] + c * points[:, 1] + e, b * points[:, 0] + d * points[:, 1] + f))


def _map_points(points: np.ndarray, raster: FigureRaster, matrix: Optional[Matrix]) -> np.ndarray:
    """Page points to figure pixels."""
    display = _to_display(points, matrix)
    u, v = raster.pt_to_px(display[:, 0], display[:, 1])
    return np.column_stack((u, v))


def _corners(box: Sequence[float]) -> np.ndarray:
    """The four corners of a box as an array of points."""
    return np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], dtype=float)


def _box_of(points: np.ndarray) -> BBox:
    """Bounding box of an array of points."""
    return (float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max()))


def collect_vector_paths(
    page: pymupdf.Page, cand: FigureCandidate, raster: FigureRaster, cfg: Optional[VectorSeriesConfig] = None
) -> list[VectorPath]:
    """Return the connected pieces of the page drawings touching the figure, in figure pixels.

    Nothing is classified here. Clip paths are not returned; they only limit the
    visible area recorded on each piece.
    """
    cfg = cfg or VectorSeriesConfig()
    matrix: Optional[Matrix] = None if is_identity_rotation(page) else tuple(page.rotation_matrix)
    x0, y0, x1, y1 = cand.bbox_pt
    pieces: list[VectorPath] = []
    clip_stack: list[tuple[int, BBox]] = []
    for index, drawing in enumerate(page.get_cdrawings(extended=True)):
        kind = drawing.get("type")
        level = int(drawing.get("level") or 0)
        while clip_stack and clip_stack[-1][0] >= level:
            clip_stack.pop()
        if kind == "clip":
            scissor = drawing.get("scissor")
            if scissor:
                clip_stack.append((level, _box_of(_map_points(_corners(scissor), raster, matrix))))
            continue
        if kind not in ("f", "s", "fs"):
            continue
        rect = drawing.get("rect")
        if not rect:
            continue
        display = _box_of(_to_display(_corners(rect), matrix))
        if display[2] < x0 or display[0] > x1 or display[3] < y0 or display[1] > y1:
            continue
        stroke = None
        if kind in ("s", "fs") and float(drawing.get("stroke_opacity", 1.0) or 0.0) > 0.0:
            stroke = _rgb(drawing.get("color"))
        fill = None
        fill_opacity = float(drawing.get("fill_opacity", 1.0) or 0.0)
        if kind in ("f", "fs") and fill_opacity > 0.0:
            fill = _rgb(drawing.get("fill"))
        if stroke is None and fill is None:
            continue
        width_px = float(drawing.get("width") or 0.0) * raster.scale
        dash = _parse_dash(drawing.get("dashes"))
        visible: Optional[BBox] = None
        for _, box in clip_stack:
            visible = _intersect(visible, box)
        subpaths = _subpaths(drawing.get("items") or [], cfg.bezier_step_pt, cfg.bezier_max_points)
        for piece_index, (points, written, curved, operator_closed) in enumerate(subpaths):
            array = np.asarray(points, dtype=float)
            mask = np.asarray(written, dtype=bool)
            closed = operator_closed
            if array.shape[0] >= 4 and np.abs(array[0] - array[-1]).max() <= _SAME_POINT_PT:
                array, mask = array[:-1], mask[:-1]
                closed = True
            if not closed and kind in ("f", "fs") and array.shape[0] >= 3:
                closed = True  # a fill closes its subpaths implicitly
            if not closed and drawing.get("closePath") and array.shape[0] >= 3:
                closed = True
            pieces.append(
                VectorPath(
                    points=_map_points(array, raster, matrix),
                    closed=closed,
                    stroke_rgb=stroke,
                    fill_rgb=fill,
                    stroke_width_px=width_px,
                    dash=dash,
                    drawing=index,
                    piece=piece_index,
                    n_curved=curved,
                    clip_px=visible,
                    vertex_mask=mask,
                    fill_opacity=fill_opacity,
                )
            )
    return pieces


# ---------------------------------------------------------------------------
# Panel geometry
# ---------------------------------------------------------------------------


@dataclass
class _Frame:
    """Plot area and tolerances of the panel being read, in pixels."""

    cfg: VectorSeriesConfig
    scale: float
    rect: BBox
    hlines: list[tuple[float, float, float]]  # row, start column, end column
    vlines: list[tuple[float, float, float]]  # column, start row, end row
    exclude: list[BBox]
    axis_tol: float
    tick_max: float
    marker_min: float
    marker_max: float

    @property
    def plot_width(self) -> float:
        return self.rect[2] - self.rect[0]

    @property
    def plot_height(self) -> float:
        return self.rect[3] - self.rect[1]

    @property
    def diagonal(self) -> float:
        return math.hypot(self.plot_width, self.plot_height)

    def pt(self, value: float) -> float:
        return value * self.scale


def _make_frame(raster: FigureRaster, panel: Panel, cfg: VectorSeriesConfig, exclude: Sequence[BBox]) -> _Frame:
    """Plot rectangle, axis lines and pixel tolerances of a panel; regions containing the panel are ignored."""
    x0, y0, x1, y1 = (float(v) for v in panel.plot_rect)
    hlines = [(y0, x0, x1), (y1, x0, x1)]
    vlines = [(x0, y0, y1), (x1, y0, y1)]
    for axis in panel.axes:
        start, end = sorted((float(axis.line_start), float(axis.line_end)))
        if axis.orientation == "x":
            hlines.append((float(axis.line_pos), start if end > start else x0, end if end > start else x1))
        else:
            vlines.append((float(axis.line_pos), start if end > start else y0, end if end > start else y1))
    side = max(min(x1 - x0, y1 - y0), 1.0)
    outers = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in exclude]
    return _Frame(
        cfg=cfg,
        scale=raster.scale,
        rect=(x0, y0, x1, y1),
        hlines=hlines,
        vlines=vlines,
        exclude=[b for b in outers if not _inside((x0, y0, x1, y1), b)],
        axis_tol=cfg.axis_tol_pt * raster.scale,
        tick_max=cfg.tick_max_fraction * side,
        marker_min=cfg.marker_min_pt * raster.scale,
        marker_max=min(cfg.marker_max_pt * raster.scale, cfg.marker_max_plot_fraction * side),
    )


def _inside(box: BBox, outer: BBox, tol: float = 0.0) -> bool:
    """True when ``box`` lies in ``outer``, within ``tol``."""
    return box[0] >= outer[0] - tol and box[1] >= outer[1] - tol and box[2] <= outer[2] + tol and box[3] <= outer[3] + tol


def _overlaps(box: BBox, outer: BBox, tol: float = 0.0) -> bool:
    """True when ``box`` touches ``outer``, within ``tol``."""
    return box[2] >= outer[0] - tol and box[0] <= outer[2] + tol and box[3] >= outer[1] - tol and box[1] <= outer[3] + tol


def _is_visible(path: VectorPath) -> bool:
    """False for pieces that leave no mark: white on white or wholly outside their clip."""
    colours = [c for c in (path.stroke_rgb, path.fill_rgb) if c is not None]
    if not colours or all(min(c) >= 250 for c in colours):
        return False
    if path.clip_px is not None and not _overlaps(path.bbox, path.clip_px):
        return False
    return True


def _segment_is_axis(a: Sequence[float], b: Sequence[float], frame: _Frame) -> bool:
    """True when a straight horizontal or vertical segment is an axis, frame, tick or grid part."""
    tol = frame.axis_tol
    if abs(a[1] - b[1]) <= frame.pt(0.05):  # horizontal
        row = 0.5 * (a[1] + b[1])
        low, high = min(a[0], b[0]), max(a[0], b[0])
        if any(abs(row - r) <= tol and high >= s - tol and low <= e + tol for r, s, e in frame.hlines):
            return True
        if high - low <= frame.tick_max and any(
            low - tol <= c <= high + tol and s - tol <= row <= e + tol for c, s, e in frame.vlines
        ):
            return True
        return high - low >= frame.cfg.grid_min_fraction * frame.plot_width
    if abs(a[0] - b[0]) <= frame.pt(0.05):  # vertical
        col = 0.5 * (a[0] + b[0])
        low, high = min(a[1], b[1]), max(a[1], b[1])
        if any(abs(col - c) <= tol and high >= s - tol and low <= e + tol for c, s, e in frame.vlines):
            return True
        if high - low <= frame.tick_max and any(
            low - tol <= r <= high + tol and s - tol <= col <= e + tol for r, s, e in frame.hlines
        ):
            return True
        return high - low >= frame.cfg.grid_min_fraction * frame.plot_height
    return False


def _is_axis_part(path: VectorPath, frame: _Frame) -> bool:
    """True for axis lines, ticks, frames and grid lines, also when several are drawn as one path."""
    if path.n_curved or path.n_points > 32:
        return False
    points = path.points
    if path.closed:
        if path.n_points == 4 and path.width >= 0.9 * frame.plot_width and path.height >= 0.9 * frame.plot_height:
            return True
        points = np.vstack((points, points[:1]))
    return all(_segment_is_axis(p, q, frame) for p, q in zip(points[:-1], points[1:]))


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------


def _cyclic_unique(points: np.ndarray, tol: float) -> np.ndarray:
    """Remove consecutive repeated vertices, treating the outline as cyclic."""
    keep = [points[0]]
    for point in points[1:]:
        if np.abs(point - keep[-1]).max() > tol:
            keep.append(point)
    if len(keep) > 1 and np.abs(keep[0] - keep[-1]).max() <= tol:
        keep.pop()
    return np.asarray(keep)


def _triangle_name(points: np.ndarray, tol: float) -> str:
    """triangle_up or triangle_down for a triangle with a flat side; other when it points sideways."""
    order = np.argsort(points[:, 1])
    if abs(points[order[1], 1] - points[order[2], 1]) <= tol:
        apex = points[order[0]]
        if abs(apex[0] - points[order[1:], 0].mean()) <= tol:
            return "triangle_up"
        return ""
    if abs(points[order[0], 1] - points[order[1], 1]) <= tol:
        apex = points[order[2]]
        if abs(apex[0] - points[order[:2], 0].mean()) <= tol:
            return "triangle_down"
        return ""
    order = np.argsort(points[:, 0])
    if abs(points[order[1], 0] - points[order[2], 0]) <= tol or abs(points[order[0], 0] - points[order[1], 0]) <= tol:
        return "other"
    return ""


def _polygon_shape(points: np.ndarray, unit: float) -> str:
    """Name a small closed outline; an empty string means it is no plausible marker."""
    outline = _cyclic_unique(points, 0.02 * unit)
    count = outline.shape[0]
    if count < 3:
        return ""
    low, high = outline.min(axis=0), outline.max(axis=0)
    width, height = float(high[0] - low[0]), float(high[1] - low[1])
    size = max(width, height)
    if size <= 0 or min(width, height) < 0.25 * size:
        return ""
    aspect = size / min(width, height)
    tol = 0.14 * size
    if count == 3:
        return _triangle_name(outline, tol)
    centre = 0.5 * (low + high)
    if count == 4:
        sides = np.hypot(*(np.roll(outline, -1, axis=0) - outline).T)
        if sides.max() > 1.35 * sides.min():  # a rotated rectangle, such as a dash of a dotted line, is no marker
            return ""
        corners = np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]])
        midpoints = np.array([[centre[0], low[1]], [high[0], centre[1]], [centre[0], high[1]], [low[0], centre[1]]])
        if aspect <= 1.3 and np.linalg.norm(outline[:, None, :] - corners[None, :, :], axis=2).min(axis=1).max() <= tol:
            return "square"
        if aspect <= 1.5 and np.linalg.norm(outline[:, None, :] - midpoints[None, :, :], axis=2).min(axis=1).max() <= tol:
            return "diamond"
        return ""
    radii = np.hypot(outline[:, 0] - centre[0], outline[:, 1] - centre[1])
    if count == 10 and min(radii[::2].mean(), radii[1::2].mean()) < 0.75 * max(radii[::2].mean(), radii[1::2].mean()):
        return "star"
    if radii.max() <= 1.25 * max(radii.min(), 1e-6):
        return "circle" if count >= 8 and aspect <= 1.25 else "other"
    return ""


@dataclass
class _Marker:
    """One recognised marker placement."""

    u: float
    v: float
    size: float
    shape: str
    stroke: Optional[RGB]
    fill: Optional[RGB]
    stroke_width: float
    order: tuple[int, int, int]
    bbox: BBox
    n_arms: int = 0  # arms of a cross-like marker; 0 for outlines


def _colour_of(marker: _Marker) -> Optional[RGB]:
    """The characteristic colour: a chromatic fill wins over a neutral edge."""
    if marker.fill is not None and max(marker.fill) - min(marker.fill) > 30 and (
        marker.stroke is None or max(marker.stroke) - min(marker.stroke) <= 30
    ):
        return marker.fill
    return marker.stroke if marker.stroke is not None else marker.fill


def _polygon_marker(path: VectorPath, points: np.ndarray, shape: str, sub: int) -> _Marker:
    """A marker from a closed outline; the centre of a star is the mean of its points, else the box centre."""
    low, high = points.min(axis=0), points.max(axis=0)
    centre = points.mean(axis=0) if shape == "star" else 0.5 * (low + high)
    return _Marker(
        u=float(centre[0]),
        v=float(centre[1]),
        size=float(max(high - low)),
        shape=shape,
        stroke=path.stroke_rgb,
        fill=path.fill_rgb,
        stroke_width=path.stroke_width_px,
        order=(path.drawing, path.piece, sub),
        bbox=(float(low[0]), float(low[1]), float(high[0]), float(high[1])),
    )


def _split_returns(points: np.ndarray, tol: float) -> list[np.ndarray]:
    """Cut a small path that passes through its first vertex again into closed outlines."""
    near = np.flatnonzero(np.abs(points - points[0]).max(axis=1) <= tol)
    near = near[near >= 3]
    if near.size == 0:
        return [points]
    cuts = [0, *near.tolist(), points.shape[0]]
    return [points[a:b] for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= 3]


@dataclass
class _Segment:
    """One straight segment of a short open piece."""

    a: np.ndarray
    b: np.ndarray
    path: VectorPath
    sub: int

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.a + self.b)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.b - self.a))

    @property
    def is_horizontal(self) -> bool:
        return abs(self.a[1] - self.b[1]) <= 0.02 * max(self.length, 1.0)

    @property
    def is_vertical(self) -> bool:
        return abs(self.a[0] - self.b[0]) <= 0.02 * max(self.length, 1.0)


def _same_style(a: VectorPath, b: VectorPath) -> bool:
    """True when two pieces have the same stroke colour, width and dash."""
    return a.stroke_rgb == b.stroke_rgb and abs(a.stroke_width_px - b.stroke_width_px) <= 0.02 * max(a.stroke_width_px, 1.0) and a.dash == b.dash


def _star_hub(first: _Segment, second: _Segment, tol: float) -> Optional[tuple[str, np.ndarray]]:
    """Where two consecutive segments meet, if they could be arms of one marker."""
    if np.abs(first.a - second.a).max() <= tol:
        return "start", first.a
    if np.abs(first.b - second.b).max() <= tol:
        return "end", first.b
    if np.abs(first.mid - second.mid).max() <= tol:
        return "mid", first.mid
    return None


def _star_arms(group: Sequence[_Segment], role: str, hub: np.ndarray) -> list[np.ndarray]:
    """Arm vectors of a group of segments that meet at ``hub``."""
    arms: list[np.ndarray] = []
    for segment in group:
        if role == "start":
            arms.append(segment.b - hub)
        elif role == "end":
            arms.append(segment.a - hub)
        else:
            arms.extend((segment.b - hub, segment.a - hub))
    return arms


def _star_shape(arms: Sequence[np.ndarray]) -> str:
    """plus, cross or star from the arm directions, 'other' for anything else."""
    angles = np.degrees(np.arctan2([arm[1] for arm in arms], [arm[0] for arm in arms])) % 90.0
    distance_to_axis = np.minimum(angles, 90.0 - angles)
    if len(arms) <= 4 and distance_to_axis.max() <= 15.0:
        return "plus"
    if len(arms) <= 4 and distance_to_axis.min() >= 30.0:
        return "cross"
    return "star" if len(arms) >= 5 else "other"


def _star_copies(arms: Sequence[np.ndarray]) -> tuple[int, list[np.ndarray]]:
    """How many coincident copies of one star the arms represent, and the arms of one copy."""
    bins: dict[int, list[np.ndarray]] = defaultdict(list)
    for arm in arms:
        bins[int(round(math.degrees(math.atan2(float(arm[1]), float(arm[0]))) / 15.0)) % 24].append(arm)
    counts = {len(group) for group in bins.values()}
    if len(counts) == 1 and counts != {1}:
        return counts.pop(), [group[0] for group in bins.values()]
    return 1, list(arms)


def _group_stars(segments: Sequence[_Segment], frame: _Frame) -> tuple[list[_Marker], list[_Segment]]:
    """Group consecutive segments that share a hub into cross-like markers; return the rest as loose."""
    tol = frame.pt(frame.cfg.star_hub_tol_pt)
    markers: list[_Marker] = []
    loose: list[_Segment] = []
    index = 0
    count = len(segments)
    while index < count:
        first = segments[index]
        hub_info = None
        if index + 1 < count and _same_style(first.path, segments[index + 1].path):
            hub_info = _star_hub(first, segments[index + 1], tol)
        if hub_info is None:
            loose.append(first)
            index += 1
            continue
        role, hub = hub_info
        end = index + 2
        while end < count and end - index < frame.cfg.star_max_arms and _same_style(first.path, segments[end].path):
            candidate = segments[end]
            point = {"start": candidate.a, "end": candidate.b, "mid": candidate.mid}[role]
            if np.abs(point - hub).max() > tol:
                break
            end += 1
        group = segments[index:end]
        arms = _star_arms(group, role, hub)
        lengths = [float(np.linalg.norm(arm)) for arm in arms]
        if len(arms) < 3 or max(lengths) > frame.cfg.star_arm_ratio * max(min(lengths), 1e-6):
            loose.append(first)
            index += 1
            continue
        points = np.array([hub + arm for arm in arms])
        copies, unique_arms = _star_copies(arms)
        for copy in range(copies):
            markers.append(
                _Marker(
                    u=float(hub[0]),
                    v=float(hub[1]),
                    size=2.0 * max(lengths),
                    shape=_star_shape(unique_arms),
                    stroke=first.path.stroke_rgb,
                    fill=None,
                    stroke_width=first.path.stroke_width_px,
                    order=(first.path.drawing, first.path.piece, first.sub + copy),
                    bbox=_box_of(points),
                    n_arms=len(unique_arms),
                )
            )
        index = end
    return markers, loose


# ---------------------------------------------------------------------------
# Sorting the pieces of a scene
# ---------------------------------------------------------------------------


@dataclass
class _Scene:
    """The pieces of one region, sorted by what they may be."""

    markers: list[_Marker] = field(default_factory=list)
    glyphs: list[VectorPath] = field(default_factory=list)
    loose: list[_Segment] = field(default_factory=list)
    curves: list[VectorPath] = field(default_factory=list)
    frames: list[VectorPath] = field(default_factory=list)


def _closed_group(members: Sequence[VectorPath], frame: _Frame, scene: _Scene) -> None:
    """Sort the small closed pieces of one drawing into markers and glyphs."""
    tol = frame.pt(0.02)
    outlines: list[tuple[VectorPath, np.ndarray, int]] = []
    for path in members:
        pieces = _split_returns(path.points, tol) if path.n_points >= 6 and not path.n_curved else [path.points]
        outlines.extend((path, points, sub) for sub, points in enumerate(pieces))
    fill_only = all(not path.stroked for path in members)
    shapes = [_polygon_shape(points, frame.scale) for _, points, _ in outlines]
    boxes = np.array([_box_of(points) for _, points, _ in outlines])
    union = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())
    extent = max(union[2] - union[0], union[3] - union[1])
    if extent <= frame.marker_max and len(outlines) > 1:
        # One marker when concentric (ring, dot in circle); otherwise a glyph such as i, j or a colon.
        centres = 0.5 * (boxes[:, :2] + boxes[:, 2:])
        outer = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        concentric = np.abs(centres - centres[outer]).max() <= 0.12 * extent
        path, points, sub = outlines[outer]
        if concentric and shapes[outer] and not fill_only:
            scene.markers.append(_polygon_marker(path, points, shapes[outer], sub))
        elif fill_only:
            scene.glyphs.extend(item[0] for item in outlines)
        return
    if len(outlines) > 1 and fill_only and sum(bool(s) for s in shapes) < 0.9 * len(shapes):
        scene.glyphs.extend(item[0] for item in outlines)
        return
    for (path, points, sub), shape in zip(outlines, shapes):
        if shape:
            scene.markers.append(_polygon_marker(path, points, shape, sub))
        elif fill_only:
            scene.glyphs.append(path)


def _is_box_outline(path: VectorPath) -> bool:
    """True for a closed rectangle, also with rounded corners: its outline fills its bounding box."""
    if path.n_vertices > 16:
        return False
    x, y = path.points[:, 0], path.points[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    return area >= 0.9 * path.width * path.height > 0.0


def _build_scene(paths: Iterable[VectorPath], frame: _Frame) -> _Scene:
    """Sort visible, non-axis pieces into markers, glyphs, segments, curves and frames."""
    scene = _Scene()
    grouped: dict[int, list[VectorPath]] = defaultdict(list)
    for path in paths:
        if not _is_axis_part(path, frame):
            grouped[path.drawing].append(path)
    segments: list[_Segment] = []
    for drawing in sorted(grouped):
        small_closed: list[VectorPath] = []
        for path in sorted(grouped[drawing], key=lambda p: p.piece):
            extent = max(path.width, path.height)
            if path.closed:
                if extent <= frame.marker_max:
                    if extent >= frame.marker_min:
                        small_closed.append(path)
                elif path.stroked and _is_box_outline(path):
                    scene.frames.append(path)
                elif path.stroked and not path.filled and path.n_points >= frame.cfg.dense_curve_vertices:
                    scene.curves.append(path)
            elif path.n_points <= 3 and extent <= frame.marker_max:
                segments.extend(
                    _Segment(path.points[i], path.points[i + 1], path, i) for i in range(path.n_points - 1)
                )
            else:
                scene.curves.append(path)
        if small_closed:
            _closed_group(small_closed, frame, scene)
    markers, loose = _group_stars(segments, frame)
    _complete_partial_stars(markers, frame)
    scene.markers.extend(m for m in markers if frame.marker_min <= m.size <= frame.marker_max)
    scene.loose = loose
    scene.markers = _merge_fill_and_outline(sorted(scene.markers, key=lambda m: m.order), frame)
    return scene


def _same_places(a: Sequence[_Marker], b: Sequence[_Marker], tol: float) -> bool:
    """True when two equally long marker sequences sit at the same places in the same order."""
    return len(a) == len(b) and all(abs(m.u - n.u) <= tol and abs(m.v - n.v) <= tol for m, n in zip(a, b))


def _drop_redrawn_runs(runs: list[_Run], frame: _Frame) -> list[_Run]:
    """Keep one copy of a series that the PDF draws twice (an overprinted copy of the plot).

    A run whose whole sequence of marks repeats, in the same order and at the same places
    (within ``duplicate_mark_tol_pt``), either inside the run or as an earlier run of the same
    style, is one series. A single coincident pair of marks is kept: two data points can
    have the same value.
    """
    tol = frame.pt(frame.cfg.duplicate_mark_tol_pt)
    kept: list[_Run] = []
    for run in runs:
        members = run.members
        half = len(members) // 2
        if len(members) >= 2 and len(members) % 2 == 0 and _same_places(members[:half], members[half:], tol):
            run = _Run(members[:half])
        if any(_signature(run.members[0]) == _signature(other.members[0]) and _same_places(run.members, other.members, tol) for other in kept):
            continue
        kept.append(run)
    return kept


def _complete_partial_stars(markers: Sequence[_Marker], frame: _Frame) -> None:
    """Give stars that lost arms at the plot edge the shape of the stars drawn next to them."""
    x0, y0, x1, y1 = frame.rect
    for index, marker in enumerate(markers):
        edge = min(marker.u - x0, x1 - marker.u, marker.v - y0, y1 - marker.v)
        if edge > marker.size:  # only clipping at the plot border removes arms
            continue
        neighbours = [
            m
            for m in markers[max(0, index - 4) : index + 5]
            if m is not marker and m.stroke == marker.stroke and abs(m.u - marker.u) <= 8.0 * marker.size
        ]
        if len(neighbours) < 2:
            continue
        arms = Counter(m.n_arms for m in neighbours).most_common(1)[0][0]
        same = [m for m in neighbours if m.n_arms == arms]
        if arms > marker.n_arms and 2 * len(same) >= len(neighbours):
            marker.shape = Counter(m.shape for m in same).most_common(1)[0][0]


def _merge_fill_and_outline(markers: list[_Marker], frame: _Frame) -> list[_Marker]:
    """Fuse a fill and its outline drawn as two consecutive shapes into one marker."""
    tol = frame.pt(0.2)
    merged: list[_Marker] = []
    for marker in markers:
        if merged:
            previous = merged[-1]
            one_each = (previous.stroke is None and marker.fill is None) or (previous.fill is None and marker.stroke is None)
            if one_each and previous.shape == marker.shape and max(abs(a - b) for a, b in zip(previous.bbox, marker.bbox)) <= tol:
                if previous.stroke is None:
                    previous.stroke, previous.stroke_width = marker.stroke, marker.stroke_width
                else:
                    previous.fill = marker.fill
                continue
        merged.append(marker)
    return merged


def _glyph_boxes(glyphs: Sequence[VectorPath]) -> np.ndarray:
    """Boxes of glyph-like pieces that are complex enough to be letters and not dash fragments."""
    boxes = [path.bbox for path in glyphs if path.n_curved or path.n_points >= 6]
    return np.array(boxes, dtype=float).reshape(-1, 4)


def _text_like(marker: _Marker, glyph_boxes: np.ndarray, factor: float) -> bool:
    """True when a fill-only marker sits on a text line among glyph outlines."""
    if glyph_boxes.size == 0:
        return False
    height = marker.bbox[3] - marker.bbox[1]
    tall_enough = glyph_boxes[:, 3] - glyph_boxes[:, 1] >= 0.7 * height
    same_line = np.abs(glyph_boxes[:, 3] - marker.bbox[3]) <= 0.4 * height
    gap = np.maximum(glyph_boxes[:, 0] - marker.bbox[2], marker.bbox[0] - glyph_boxes[:, 2])
    return bool(np.any(tall_enough & same_line & (gap <= factor * height)))


@dataclass
class _Run:
    """Markers of one signature drawn together."""

    members: list[_Marker]
    n_hidden: int = 0  # members left out because an opaque shape drawn later covers them

    @property
    def first(self) -> tuple[int, int, int]:
        return self.members[0].order

    @property
    def shape(self) -> str:
        return self.members[0].shape

    @property
    def size(self) -> float:
        return float(np.median([m.size for m in self.members]))

    def centres(self) -> np.ndarray:
        return np.array([[m.u, m.v] for m in self.members], dtype=float)


def _signature(marker: _Marker) -> tuple[Optional[RGB], Optional[RGB], str]:
    """What distinguishes the markers of one series from another."""
    return (marker.stroke, marker.fill, marker.shape)


def _split_by_size(members: list[_Marker], ratio: float) -> list[list[_Marker]]:
    """Split markers of one signature where their sizes jump."""
    ordered = sorted(members, key=lambda m: m.size)
    groups: list[list[_Marker]] = [[ordered[0]]]
    for marker in ordered[1:]:
        if marker.size > ratio * groups[-1][0].size:
            groups.append([marker])
        else:
            groups[-1].append(marker)
    return [sorted(group, key=lambda m: m.order) for group in groups]


def _split_resets(members: list[_Marker], plot_width: float) -> list[list[_Marker]]:
    """Split a run whose column sequence restarts, which means two series of identical style."""
    if len(members) < 6:
        return [members]
    u = np.array([m.u for m in members])
    steps = np.diff(u)
    direction = 1.0 if np.median(steps) >= 0 else -1.0
    span = float(u.max() - u.min())
    resets = np.flatnonzero(steps * direction < -max(0.4 * span, 0.2 * plot_width)) + 1
    if resets.size == 0:
        return [members]
    cuts = [0, *resets.tolist(), len(members)]
    parts = [members[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    return parts if all(len(part) >= 3 for part in parts) else [members]


def _marker_runs(markers: Sequence[_Marker], frame: _Frame) -> list[_Run]:
    """Divide markers into series by signature, size and drawing order."""
    if not markers:
        return []
    position = {id(m): i for i, m in enumerate(markers)}
    grouped: dict[tuple, list[_Marker]] = defaultdict(list)
    for marker in markers:
        grouped[_signature(marker)].append(marker)
    runs: list[_Run] = []
    for key in sorted(grouped, key=lambda k: grouped[k][0].order):
        for sized in _split_by_size(grouped[key], frame.cfg.size_ratio_tol):
            gaps = [
                i + 1
                for i, (a, b) in enumerate(zip(sized[:-1], sized[1:]))
                if position[id(b)] - position[id(a)] > frame.cfg.run_gap_markers + 1
            ]
            if len(sized) >= 6 and len(gaps) >= 0.5 * (len(sized) - 1):
                gaps = []  # series drawn alternately: drawing order carries no grouping
            cuts = [0, *gaps, len(sized)]
            for a, b in zip(cuts[:-1], cuts[1:]):
                runs.extend(_Run(part) for part in _split_resets(sized[a:b], frame.plot_width))
    runs = [run for run in _merge_edge_fragments(runs, frame) if not _is_clipped_star_fragment(run, frame)]
    cfg = frame.cfg
    # Repetition is judged per style, not per run: a legend key drawn apart from its data is a
    # run of one, but its style repeats as often as the data does.
    repeats = Counter(_signature(m) for run in runs for m in run.members)
    runs = [
        run
        for run in runs
        if (run.shape != "other" or repeats[_signature(run.members[0])] >= cfg.other_shape_min_points)
        and (run.size >= frame.pt(cfg.tiny_marker_pt) or repeats[_signature(run.members[0])] >= cfg.tiny_marker_min_points)
    ]
    runs.sort(key=lambda run: run.first)
    return _drop_redrawn_runs(runs, frame)


def _merge_edge_fragments(runs: list[_Run], frame: _Frame) -> list[_Run]:
    """Attach runs of cross-like markers cut by the plot border to the complete run of the same size beside them."""
    x0, y0, x1, y1 = frame.rect

    def at_border(marker: _Marker) -> bool:
        return min(marker.u - x0, x1 - marker.u, marker.v - y0, y1 - marker.v) <= marker.size

    def arms(run: _Run) -> int:
        return Counter(m.n_arms for m in run.members).most_common(1)[0][0]

    fragments = [run for run in runs if run.members[0].n_arms and all(at_border(m) for m in run.members)]
    complete = [run for run in runs if not any(run is f for f in fragments)]
    remaining: list[_Run] = list(complete)
    for fragment in fragments:
        best: Optional[_Run] = None
        best_gap = float("inf")
        for run in complete:
            if not run.members[0].n_arms or run.members[0].stroke != fragment.members[0].stroke:
                continue
            if arms(run) <= arms(fragment) or not 0.75 <= run.size / fragment.size <= 1.33:
                continue
            spacing = float(np.median(np.abs(np.diff(run.centres()[:, 0])))) if len(run.members) > 1 else run.size
            gap = float(np.min(np.abs(run.centres()[:, 0][:, None] - fragment.centres()[:, 0][None, :])))
            if gap <= 6.0 * max(spacing, fragment.size) and gap < best_gap:
                best, best_gap = run, gap
        if best is None:
            remaining.append(fragment)
        else:
            shape = best.shape
            for member in fragment.members:
                member.shape = shape
            best.members = sorted(best.members + fragment.members, key=lambda m: m.order)
    return remaining


def _is_clipped_star_fragment(run: _Run, frame: _Frame) -> bool:
    """True for one or two cross-like markers at the plot border: the end of a series that lost arms to clipping."""
    if len(run.members) > 2 or any(m.n_arms == 0 for m in run.members):
        return False
    x0, y0, x1, y1 = frame.rect
    return all(min(m.u - x0, x1 - m.u, m.v - y0, y1 - m.v) <= m.size for m in run.members)


# ---------------------------------------------------------------------------
# Legends
# ---------------------------------------------------------------------------


@dataclass
class _LegendEntry:
    """Key elements of one legend row, and the label next to them."""

    bbox: BBox
    lines: list[VectorPath]
    markers: list[_Marker]
    label: Optional[str] = None
    label_bbox: Optional[BBox] = None
    has_text: bool = False
    group_header: Optional[str] = None  # text printed above a group of rows that their labels complete


def _line_key(path: VectorPath, frame: _Frame) -> bool:
    """True for a plain horizontal line of legend-key length (some producers write three collinear points)."""
    if path.n_points > 4 or path.n_curved or path.closed:
        return False
    length = float(path.points[:, 0].max() - path.points[:, 0].min())
    return float(np.ptp(path.points[:, 1])) <= frame.pt(0.05) and frame.pt(frame.cfg.legend_line_min_pt) <= length <= frame.pt(frame.cfg.legend_line_max_pt)


def _text_right_of(
    key: BBox, tokens: Sequence[TextToken], glyph_boxes: np.ndarray, stop_at: float, cfg: VectorSeriesConfig
) -> tuple[Optional[str], Optional[BBox], bool]:
    """Find the label to the right of a key: its text, its box, and whether any text is there."""
    centre = 0.5 * (key[1] + key[3])
    tokens = [t for t in tokens if t.rotation == 0 and t.conf >= cfg.label_min_conf]
    candidates = []
    for token in tokens:
        height = max(token.bbox[3] - token.bbox[1], 1.0)
        if abs(0.5 * (token.bbox[1] + token.bbox[3]) - centre) > cfg.text_row_factor * height:
            continue
        if token.bbox[0] < key[2] - 0.5 * height or token.bbox[0] > key[2] + cfg.text_gap_factor * height:
            continue
        candidates.append(token)
    if candidates:
        first = min(candidates, key=lambda t: t.bbox[0])
        row = sorted(
            (
                t
                for t in tokens
                if t.bbox[0] >= first.bbox[0]
                and t.bbox[2] <= stop_at
                and abs(0.5 * (t.bbox[1] + t.bbox[3]) - centre) <= cfg.text_row_factor * max(t.bbox[3] - t.bbox[1], 1.0)
            ),
            key=lambda t: t.bbox[0],
        )
        if first.source == "pdf_text":
            row = [t for t in row if t.source == "pdf_text"]  # where the PDF has the text, OCR only adds ink read as words
        kept = [first]
        for token in row:
            if token is first:
                continue
            last = kept[-1]
            height = max(last.bbox[3] - last.bbox[1], 1.0)
            overlap = min(token.bbox[2], last.bbox[2]) - max(token.bbox[0], last.bbox[0])
            if overlap > 0.5 * min(token.bbox[2] - token.bbox[0], last.bbox[2] - last.bbox[0]):
                continue  # the same word from another source (text layer and OCR)
            if token.bbox[0] - last.bbox[2] > cfg.text_word_gap_factor * height:
                break
            kept.append(token)
        box = (min(t.bbox[0] for t in kept), min(t.bbox[1] for t in kept), max(t.bbox[2] for t in kept), max(t.bbox[3] for t in kept))
        return _clean_label(" ".join(t.text for t in kept)), box, True
    if glyph_boxes.size:
        height = max(key[3] - key[1], float(np.percentile(glyph_boxes[:, 3] - glyph_boxes[:, 1], 90)))
        row_hit = np.abs(0.5 * (glyph_boxes[:, 1] + glyph_boxes[:, 3]) - centre) <= cfg.text_row_factor * height
        gap = glyph_boxes[:, 0] - key[2]
        hits = row_hit & (gap >= -0.5 * height) & (gap <= cfg.text_gap_factor * height)
        if np.any(hits):
            row_glyphs = glyph_boxes[row_hit & (glyph_boxes[:, 0] >= key[2] - 0.5 * height) & (glyph_boxes[:, 2] <= stop_at)]
            ordered = row_glyphs[np.argsort(row_glyphs[:, 0])]
            box = ordered[0].tolist()
            for next_box in ordered[1:]:
                if next_box[0] - box[2] > cfg.text_word_gap_factor * height:
                    break
                box = [box[0], min(box[1], next_box[1]), max(box[2], next_box[2]), max(box[3], next_box[3])]
            return None, (box[0], box[1], box[2], box[3]), True
    return None, None, False


def _add_continuation_lines(
    entry: _LegendEntry, entries: Sequence[_LegendEntry], tokens: Sequence[TextToken], cfg: VectorSeriesConfig, key_boxes: Sequence[BBox] = ()
) -> None:
    """Append the further lines of a label printed on more than one line.

    A text line that starts at the left edge of a label, directly below it (the gap is less
    than ``label_line_gap_factor`` line heights), and that has no key of its own on its line
    (no legend row there and no marker or key line just left of it), continues that label.
    """
    if entry.label is None or entry.label_bbox is None:
        return
    rows = [0.5 * (other.bbox[1] + other.bbox[3]) for other in entries if other is not entry]
    words = [t for t in tokens if t.rotation == 0 and t.conf >= cfg.label_min_conf]
    if any(t.source == "pdf_text" for t in words):
        words = [t for t in words if t.source == "pdf_text"]
    while True:
        x0, _, _, y1 = entry.label_bbox
        height = max(entry.label_bbox[3] - entry.label_bbox[1], 1.0)
        line_height = min((t.bbox[3] - t.bbox[1] for t in words if abs(t.bbox[0] - x0) <= 0.5 * height and t.bbox[1] >= y1 - 0.3 * height), default=height)
        first = [
            t for t in words
            if abs(t.bbox[0] - x0) <= 0.5 * line_height and y1 - 0.3 * line_height <= t.bbox[1] <= y1 + cfg.label_line_gap_factor * line_height
        ]
        if not first:
            return
        start = min(first, key=lambda t: t.bbox[1])
        centre = 0.5 * (start.bbox[1] + start.bbox[3])
        if any(abs(centre - row) <= cfg.text_row_factor * line_height for row in rows):
            return  # the line belongs to another legend row
        if any(
            abs(0.5 * (box[1] + box[3]) - centre) <= cfg.text_row_factor * line_height
            and start.bbox[0] - cfg.text_gap_factor * line_height <= box[2] <= start.bbox[0]
            for box in key_boxes
        ):
            return  # a key-like mark stands left of the line: it starts a legend row of its own
        line = sorted((t for t in words if abs(0.5 * (t.bbox[1] + t.bbox[3]) - centre) <= 0.3 * line_height and t.bbox[0] >= start.bbox[0]), key=lambda t: t.bbox[0])
        kept = [start]
        for token in line:
            if token is start:
                continue
            if token.bbox[0] - kept[-1].bbox[2] > cfg.text_word_gap_factor * line_height:
                break
            if min(token.bbox[2], kept[-1].bbox[2]) - max(token.bbox[0], kept[-1].bbox[0]) > 0.5 * min(token.bbox[2] - token.bbox[0], kept[-1].bbox[2] - kept[-1].bbox[0]):
                continue  # the same word from another source
            kept.append(token)
        entry.label = f"{entry.label} {' '.join(t.text for t in kept)}"
        entry.label_bbox = (
            min(entry.label_bbox[0], *(t.bbox[0] for t in kept)), entry.label_bbox[1],
            max(entry.label_bbox[2], *(t.bbox[2] for t in kept)), max(t.bbox[3] for t in kept),
        )


def _clean_label(text: str) -> str:
    """Remove symbols OCR read from the key itself at the start of a legend label."""
    start = 0
    while start < len(text) and not (text[start].isalnum() or text[start] in "(["):
        start += 1
    return text[start:] if start < len(text) else text


def _credible_tail_label(entry: _LegendEntry, frame: _Frame) -> bool:
    """A detached last marker counts as a key only next to non-numeric text inside the plot."""
    if not entry.has_text or entry.label_bbox is None or not _inside(entry.label_bbox, frame.rect):
        return False
    return entry.label is None or any(ch.isalpha() for ch in entry.label)


def _drop_repeated_runs(entries: list[_LegendEntry], runs: Sequence[_Run], outer_runs: Sequence[_Run], tol: float = 0.0) -> list[_LegendEntry]:
    """Remove markers of a run that appears in several rows without text there: those are data points, not keys.

    One exception: a row with a label that stands in one column with at least one other
    labelled row of a different run is a key of a legend stack, even when a data point of
    the same style was drawn next to it (a series of a single point and its key).
    """
    owner = {id(m): index for index, run in enumerate((*runs, *outer_runs)) for m in run.members}
    rows: dict[int, list[_LegendEntry]] = defaultdict(list)
    for entry in entries:
        for run_index in {owner[id(m)] for m in entry.markers}:
            rows[run_index].append(entry)
    blocked = {run_index for run_index, members in rows.items() if len(members) >= 2 and not all(e.has_text for e in members)}

    def stacked_key(entry: _LegendEntry, run_index: int) -> bool:
        if not entry.has_text:
            return False
        centre = entry.bbox[0] + entry.bbox[2]
        return any(
            other is not entry and other.has_text and abs(other.bbox[0] + other.bbox[2] - centre) <= 2 * tol
            and any(owner[id(m)] != run_index for m in other.markers)
            for other in entries
        )

    kept: list[_LegendEntry] = []
    for entry in entries:
        entry.markers = [m for m in entry.markers if owner[id(m)] not in blocked or stacked_key(entry, owner[id(m)])]
        if entry.markers or entry.lines:
            kept.append(entry)
    return kept


def _key_rows(entries: list[_LegendEntry], tol: float) -> list[list[_LegendEntry]]:
    """Group legend entries that share a horizontal centre into columns, sorted top to bottom."""
    columns: list[list[_LegendEntry]] = []
    for entry in sorted(entries, key=lambda e: (e.bbox[0] + e.bbox[2], e.bbox[1])):
        for column in columns:
            if abs(column[0].bbox[0] + column[0].bbox[2] - entry.bbox[0] - entry.bbox[2]) <= 2 * tol:
                column.append(entry)
                break
        else:
            columns.append([entry])
    for column in columns:
        column.sort(key=lambda e: e.bbox[1])
    return columns


def _regular_stack(column: Sequence[_LegendEntry], cfg: VectorSeriesConfig) -> bool:
    """True when a column of entries is evenly spaced."""
    if len(column) < cfg.legend_stack_min_rows:
        return False
    rows = np.array([0.5 * (entry.bbox[1] + entry.bbox[3]) for entry in column])
    gaps = np.diff(rows)
    return bool(gaps.min() > 0 and gaps.max() <= cfg.legend_gap_ratio * gaps.min())


def _detached_tail(run: _Run, cfg: VectorSeriesConfig) -> Optional[_Marker]:
    """The last member of a run when it lies far from the others: a legend key drawn right after its data."""
    centres = run.centres()
    steps = np.hypot(*np.diff(centres, axis=0).T)
    if steps.size < 3:
        return None
    typical = max(float(np.median(steps[:-1])), 1e-6)
    columns = np.diff(centres[:, 0])
    reversed_direction = columns[-1] * float(np.median(columns[:-1])) < 0
    if steps[-1] > cfg.legend_tail_jump_factor * typical or (reversed_direction and steps[-1] > typical):
        return run.members[-1]
    return None


def _dash_keys(segments: Sequence[_Segment], frame: _Frame) -> list[tuple[VectorPath, list[VectorPath]]]:
    """Legend line keys drawn as separate short dashes or dots, as one synthetic key each.

    A dotted or dashed key is sometimes written as a row of short strokes instead of one
    stroke with a dash pattern. Such a row is taken as a key when it has at least three
    dashes of one style on one horizontal line, regular in length and spacing (as a dash
    pattern draws them), spans a legend-key length, and stands alone: no other dash of its
    style continues it within 1.5 dash spacings (a flat stretch of a dotted data curve does).
    Returns the synthetic key path and the pieces it stands for.
    """
    cfg = frame.cfg
    flat = frame.pt(0.05)
    slack = frame.pt(0.1)
    shortest, longest = frame.pt(cfg.legend_line_min_pt), frame.pt(cfg.legend_line_max_pt)
    groups: dict[tuple, list[_Segment]] = defaultdict(list)
    for segment in segments:
        path = segment.path
        if path.stroke_rgb is not None and segment.length < shortest:
            groups[(path.stroke_rgb, round(path.stroke_width_px / frame.scale, 2), path.dash)].append(segment)
    keys: list[tuple[VectorPath, list[VectorPath]]] = []
    for members in groups.values():
        level = [m for m in members if abs(float(m.a[1] - m.b[1])) <= flat]
        if len(level) < 3:
            continue
        level.sort(key=lambda m: (float(m.mid[1]), float(min(m.a[0], m.b[0]))))
        rows: list[list[_Segment]] = [[level[0]]]
        for segment in level[1:]:
            last = rows[-1][-1]
            dash = max(last.length, last.path.stroke_width_px, frame.pt(0.3))
            gap = float(min(segment.a[0], segment.b[0]) - max(last.a[0], last.b[0]))
            if abs(float(segment.mid[1] - last.mid[1])) <= flat and -flat <= gap <= cfg.dash_chain_gap_factor * dash:
                rows[-1].append(segment)
            else:
                rows.append([segment])
        for row in rows:
            if len(row) < 3:
                continue
            starts = np.array([min(m.a[0], m.b[0]) for m in row])
            stops = np.array([max(m.a[0], m.b[0]) for m in row])
            lengths = stops - starts
            gaps = starts[1:] - stops[:-1]
            if gaps.max() > 1.25 * gaps.min() + slack or lengths.max() > 1.25 * lengths.min() + slack:
                continue  # not the regular rhythm of a dash pattern
            span = float(stops[-1] - starts[0])
            if not shortest <= span <= longest:
                continue
            y = float(np.mean([m.mid[1] for m in row]))
            own = {id(m) for m in row}
            rest = [m for m in members if id(m) not in own]
            if rest:
                ends = np.vstack([np.vstack((m.a, m.b)) for m in rest])
                reach = 1.5 * float(gaps.max()) + slack
                near_start = np.hypot(ends[:, 0] - starts[0], ends[:, 1] - y)
                near_stop = np.hypot(ends[:, 0] - stops[-1], ends[:, 1] - y)
                if float(np.minimum(near_start, near_stop).min()) <= reach:
                    continue  # the row continues: part of a dotted curve, not a key
            first = row[0].path
            key = VectorPath(
                points=np.array([[starts[0], y], [stops[-1], y]]),
                closed=False,
                stroke_rgb=first.stroke_rgb,
                fill_rgb=None,
                stroke_width_px=first.stroke_width_px,
                dash=first.dash,
                drawing=first.drawing,
                piece=first.piece,
                clip_px=first.clip_px,
                emitted_pattern=(float(np.median(lengths)) / frame.scale, float(np.median(gaps)) / frame.scale),
            )
            keys.append((key, [m.path for m in row]))
    return keys


def _label_words(tokens: Sequence[TextToken], cfg: VectorSeriesConfig) -> list[TextToken]:
    """Upright words of usable confidence; the text layer alone where the PDF has one."""
    words = [t for t in tokens if t.rotation == 0 and t.conf >= cfg.label_min_conf]
    if any(t.source == "pdf_text" for t in words):
        words = [t for t in words if t.source == "pdf_text"]
    return words


def _text_line(words: Sequence[TextToken], start: TextToken, gap: float) -> list[TextToken]:
    """The words on the line of ``start``, from ``start`` rightwards, up to the first wide gap."""
    height = max(start.bbox[3] - start.bbox[1], 1.0)
    centre = 0.5 * (start.bbox[1] + start.bbox[3])
    line = sorted((t for t in words if abs(0.5 * (t.bbox[1] + t.bbox[3]) - centre) <= 0.3 * height and t.bbox[0] >= start.bbox[0]), key=lambda t: t.bbox[0])
    kept = [start]
    for token in line:
        if token is start:
            continue
        if token.bbox[0] - kept[-1].bbox[2] > gap * height:
            break
        if min(token.bbox[2], kept[-1].bbox[2]) - max(token.bbox[0], kept[-1].bbox[0]) > 0.5 * min(token.bbox[2] - token.bbox[0], kept[-1].bbox[2] - kept[-1].bbox[0]):
            continue  # the same word from another source
        kept.append(token)
    return kept


def _row_groups(column: Sequence[_LegendEntry], cfg: VectorSeriesConfig) -> list[list[_LegendEntry]]:
    """Split a column of rows (top to bottom) where the spacing jumps: a gap left for a group header."""
    if len(column) < 3:
        return [list(column)]
    centres = np.array([0.5 * (e.bbox[1] + e.bbox[3]) for e in column])
    gaps = np.diff(centres)
    step = float(gaps.min())
    groups: list[list[_LegendEntry]] = [[column[0]]]
    for entry, gap in zip(column[1:], gaps):
        if step > 0 and gap > cfg.legend_gap_ratio * step:
            groups.append([entry])
        else:
            groups[-1].append(entry)
    return groups


def _add_group_headers(entries: Sequence[_LegendEntry], tokens: Sequence[TextToken], frame: _Frame) -> None:
    """Prefix the labels of a group of legend rows with the header printed just above the group.

    Legends such as ``l-PSn, n =`` over rows ``48``, ``77`` and ``193`` print the shared part
    of the labels once. A header is a text line above the first row of a group, between 0.5
    and 1.6 row spacings above it, that starts left of the label column (a line starting in
    the label column is a label of its own) but not far left of the keys, reaches into the
    label column, and has no legend row on its line. The printed label follows the header text.
    """
    cfg = frame.cfg
    words = _label_words(tokens, cfg)
    if not words:
        return
    rows = [0.5 * (e.bbox[1] + e.bbox[3]) for e in entries]
    for column in _key_rows(list(entries), frame.pt(cfg.legend_column_tol_pt)):
        for group in _row_groups(column, cfg):
            labelled = [e for e in group if e.label is not None and e.label_bbox is not None]
            if not labelled:
                continue
            height = float(np.median([e.label_bbox[3] - e.label_bbox[1] for e in labelled]))
            centres = [0.5 * (e.bbox[1] + e.bbox[3]) for e in group]
            spacing = float(np.median(np.diff(centres))) if len(group) >= 2 else 1.6 * height
            top = centres[0]
            label_left = min(e.label_bbox[0] for e in labelled)
            key_left = min(e.bbox[0] for e in group)
            above = [
                t for t in words
                if 0.5 * spacing <= top - 0.5 * (t.bbox[1] + t.bbox[3]) <= 1.6 * spacing
                and key_left - cfg.text_gap_factor * height <= t.bbox[0] < label_left - 0.5 * height
            ]
            if not above:
                continue
            nearest = min(above, key=lambda t: top - 0.5 * (t.bbox[1] + t.bbox[3]))
            centre = 0.5 * (nearest.bbox[1] + nearest.bbox[3])
            same_line = [t for t in above if abs(0.5 * (t.bbox[1] + t.bbox[3]) - centre) <= 0.3 * height]
            start = min(same_line, key=lambda t: t.bbox[0])  # the header starts at its leftmost word
            line = _text_line(words, start, cfg.text_word_gap_factor)
            if line[-1].bbox[2] < label_left - 0.5 * height or any(abs(centre - row) <= cfg.text_row_factor * height for row in rows):
                continue
            header = " ".join(t.text for t in line)
            for entry in labelled:
                entry.group_header = header
                entry.label = f"{header} {entry.label}"


def _unpaired_label_rows(
    entries: Sequence[_LegendEntry], tokens: Sequence[TextToken], key_ink: Sequence[BBox], frame: _Frame
) -> list[str]:
    """Text rows in the label column of a legend, beside unused key-like ink, that no legend row took.

    These are rows whose key was not recognised (a key style this module does not read); their
    series stay unlabelled, and the caller flags the rows instead of passing over them.
    """
    cfg = frame.cfg
    words = _label_words(tokens, cfg)
    found: list[str] = []
    seen: set[int] = set()
    taken = [e.label_bbox for e in entries if e.label_bbox is not None]
    for column in _key_rows(list(entries), frame.pt(cfg.legend_column_tol_pt)):
        labelled = [e for e in column if e.label_bbox is not None]
        if not labelled:
            continue
        height = float(np.median([e.label_bbox[3] - e.label_bbox[1] for e in labelled]))
        label_left = float(np.median([e.label_bbox[0] for e in labelled]))
        centres = [0.5 * (e.bbox[1] + e.bbox[3]) for e in column]
        spacing = float(np.min(np.diff(centres))) if len(column) >= 2 else 2.0 * height
        key_left, key_right = min(e.bbox[0] for e in column), max(e.bbox[2] for e in column)
        low, high = min(centres) - 2.5 * spacing, max(centres) + 2.5 * spacing
        candidates = sorted((t for t in words if abs(t.bbox[0] - label_left) <= 0.5 * height), key=lambda t: t.bbox[1])
        grew = True
        while grew:  # a row found extends the search band by the same spacing
            grew = False
            for token in candidates:
                centre = 0.5 * (token.bbox[1] + token.bbox[3])
                if id(token) in seen or not low <= centre <= high:
                    continue
                if any(_inside(token.bbox, box, 0.5 * height) for box in taken):
                    continue
                ink = any(
                    abs(0.5 * (box[1] + box[3]) - centre) <= cfg.text_row_factor * height and box[2] >= key_left and box[0] <= key_right
                    for box in key_ink
                )
                if not ink:
                    continue
                seen.add(id(token))
                found.append(" ".join(t.text for t in _text_line(words, token, cfg.text_word_gap_factor)))
                low, high = min(low, centre - 2.5 * spacing), max(high, centre + 2.5 * spacing)
                grew = True
    return found


def _find_legend(
    runs: Sequence[_Run],
    inner: _Scene,
    outer_runs: Sequence[_Run],
    outer: _Scene,
    tokens: Sequence[TextToken],
    frame: _Frame,
) -> tuple[list[_LegendEntry], set[int], set[int]]:
    """Find legend rows among key-like pieces; return them with the ids of used markers and lines."""
    cfg = frame.cfg
    line_keys = [p for p in (*inner.curves, *outer.curves, *(s.path for s in inner.loose + outer.loose)) if _line_key(p, frame)]
    dash_keys = _dash_keys([*inner.loose, *outer.loose], frame)
    stands_for = {id(key): members for key, members in dash_keys}
    line_keys.extend(key for key, _ in dash_keys)
    marker_keys = [m for run in (*runs, *outer_runs) if len(run.members) <= cfg.legend_key_max_markers for m in run.members]
    tails = [t for run in runs if len(run.members) > cfg.legend_key_max_markers and (t := _detached_tail(run, cfg)) is not None]
    marker_keys.extend(tails)
    tail_ids = {id(t) for t in tails}
    frames = [p.bbox for p in inner.frames if max(p.bbox[2] - p.bbox[0], p.bbox[3] - p.bbox[1]) > frame.marker_max]
    seen = {id(m) for m in marker_keys}
    marker_keys.extend(
        m for run in runs for m in run.members if id(m) not in seen and any(_inside(m.bbox, box) for box in frames)
    )
    elements: list[tuple[BBox, Optional[VectorPath], Optional[_Marker]]] = [(p.bbox, p, None) for p in line_keys]
    elements.extend((m.bbox, None, m) for m in marker_keys)
    if not elements:
        return [], set(), set(), []
    tol = frame.pt(cfg.legend_row_tol_pt)
    elements.sort(key=lambda e: 0.5 * (e[0][1] + e[0][3]))
    rows: list[list[tuple[BBox, Optional[VectorPath], Optional[_Marker]]]] = [[elements[0]]]
    for element in elements[1:]:
        row_centre = float(np.mean([0.5 * (e[0][1] + e[0][3]) for e in rows[-1]]))
        if abs(0.5 * (element[0][1] + element[0][3]) - row_centre) <= tol:
            rows[-1].append(element)
        else:
            rows.append([element])
    entries: list[_LegendEntry] = []
    for row in rows:
        row.sort(key=lambda e: e[0][0])
        current = _LegendEntry(row[0][0], [], [])
        members = [current]
        for box, line, marker in row:
            if box[0] > current.bbox[2] + tol:
                current = _LegendEntry(box, [], [])
                members.append(current)
            current.bbox = (min(current.bbox[0], box[0]), min(current.bbox[1], box[1]), max(current.bbox[2], box[2]), max(current.bbox[3], box[3]))
            if line is not None:
                current.lines.append(line)
            if marker is not None:
                current.markers.append(marker)
        entries.extend(members)
    glyph_boxes = _glyph_boxes([*inner.glyphs, *outer.glyphs])
    for entry in entries:
        right_edge = min((e.bbox[0] for e in entries if e.bbox[1] <= entry.bbox[3] and e.bbox[3] >= entry.bbox[1] and e.bbox[0] > entry.bbox[2]), default=float("inf"))
        entry.label, entry.label_bbox, entry.has_text = _text_right_of(entry.bbox, tokens, glyph_boxes, right_edge, cfg)
        if any(id(m) in tail_ids for m in entry.markers) and not _credible_tail_label(entry, frame):
            entry.label, entry.label_bbox, entry.has_text = None, None, False
    key_boxes = [p.bbox for p in line_keys] + [m.bbox for run in (*runs, *outer_runs) for m in run.members]
    # short strokes that may be keys of a style not read as one (a wavy or many-vertex key line):
    # a text line with such ink at its left starts a row of its own, it does not continue a label
    strokes = [(id(s.path), s.path.bbox) for s in (*inner.loose, *outer.loose)]
    strokes += [(id(p), p.bbox) for p in (*inner.curves, *outer.curves) if max(p.width, p.height) <= frame.pt(cfg.legend_line_max_pt)]
    for entry in entries:
        _add_continuation_lines(entry, entries, tokens, cfg, key_boxes + [box for _, box in strokes])
    entries = _drop_repeated_runs(entries, runs, outer_runs, frame.pt(cfg.legend_column_tol_pt))
    accepted: list[_LegendEntry] = []
    for column in _key_rows(entries, frame.pt(cfg.legend_column_tol_pt)):
        stack_ok = _regular_stack(column, cfg)
        for entry in column:
            if entry.has_text or stack_ok or any(_inside(entry.bbox, box, tol) for box in frames):
                accepted.append(entry)
    _add_group_headers(accepted, tokens, frame)
    used_markers = {id(m) for entry in accepted for m in entry.markers}
    used_lines = {id(p) for entry in accepted for p in entry.lines}
    used_lines |= {id(m) for entry in accepted for p in entry.lines for m in stands_for.get(id(p), ())}
    unused_ink = [box for box in key_boxes if not any(_inside(box, e.bbox, tol) for e in accepted)]
    unused_ink += [box for key, box in strokes if key not in used_lines]
    unpaired = _unpaired_label_rows(accepted, tokens, unused_ink, frame)
    return accepted, used_markers, used_lines, unpaired


def _legend_box(entries: Sequence[_LegendEntry]) -> Optional[BBox]:
    """Bounding box of legend keys and labels."""
    boxes = [entry.bbox for entry in entries] + [entry.label_bbox for entry in entries if entry.label_bbox]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


# ---------------------------------------------------------------------------
# Error bars
# ---------------------------------------------------------------------------


def _bar_colour_ok(bar: Optional[RGB], marker: Optional[RGB]) -> bool:
    """An error bar has the marker colour, or a neutral colour when the marker is chromatic."""
    if bar is None or marker is None:
        return False
    if max(abs(bar[i] - marker[i]) for i in range(3)) <= 20:
        return True
    return max(marker) - min(marker) > 30 and max(bar) - min(bar) <= 30


def _bar_hits(aligned: np.ndarray, low: np.ndarray, high: np.ndarray, centre: float, size: float, colour_ok: np.ndarray) -> np.ndarray:
    """Indices of the bars of a marker: halves ending at it are united, of several whole bars only the closest counts."""
    reach = 0.6 * size
    candidates = np.flatnonzero(aligned & colour_ok & (low <= centre + reach) & (high >= centre - reach) & (high - low >= 0.5 * size))
    if candidates.size <= 1:
        return candidates
    halves = candidates[(np.abs(low[candidates] - centre) <= reach) | (np.abs(high[candidates] - centre) <= reach)]
    if halves.size:
        return halves
    return candidates[[int(np.argmin(np.abs(0.5 * (low[candidates] + high[candidates]) - centre)))]]


def _attach_error_bars(runs: Sequence[_Run], pool: Sequence[_Segment], frame: _Frame) -> tuple[dict[int, dict[str, np.ndarray]], set[int]]:
    """Measure axis-parallel bars through marker centres; return extents per run and the used segments."""
    tol = frame.pt(frame.cfg.errorbar_tol_pt)
    verticals = [s for s in pool if s.is_vertical and s.length >= frame.pt(0.5)]
    horizontals = [s for s in pool if s.is_horizontal and s.length >= frame.pt(0.5)]
    results: dict[int, dict[str, np.ndarray]] = {}
    used: set[int] = set()
    if not verticals and not horizontals:
        return results, used
    v_cols = np.array([0.5 * (s.a[0] + s.b[0]) for s in verticals], dtype=float)
    v_low = np.array([min(s.a[1], s.b[1]) for s in verticals], dtype=float)
    v_high = np.array([max(s.a[1], s.b[1]) for s in verticals], dtype=float)
    h_rows = np.array([0.5 * (s.a[1] + s.b[1]) for s in horizontals], dtype=float)
    h_low = np.array([min(s.a[0], s.b[0]) for s in horizontals], dtype=float)
    h_high = np.array([max(s.a[0], s.b[0]) for s in horizontals], dtype=float)
    caps: list[tuple[str, float, float]] = []
    for run_index, run in enumerate(runs):
        size = run.size
        n = len(run.members)
        err_v_high, err_v_low, err_u_low, err_u_high = (np.full(n, np.nan) for _ in range(4))
        found = False
        colour = _colour_of(run.members[0])
        v_ok = np.array([_bar_colour_ok(s.path.stroke_rgb, colour) for s in verticals], dtype=bool)
        h_ok = np.array([_bar_colour_ok(s.path.stroke_rgb, colour) for s in horizontals], dtype=bool)
        for i, marker in enumerate(run.members):
            if verticals:
                hits = _bar_hits(np.abs(v_cols - marker.u) <= tol, v_low, v_high, marker.v, size, v_ok)
                if hits.size:
                    top, bottom = float(v_low[hits].min()), float(v_high[hits].max())
                    if top < marker.v - tol:
                        err_v_high[i] = marker.v - top
                    if bottom > marker.v + tol:
                        err_v_low[i] = bottom - marker.v
                    used.update(id(verticals[k]) for k in hits.tolist())
                    caps.extend((("h", marker.u, top), ("h", marker.u, bottom)))
                    found = True
            if horizontals:
                hits = _bar_hits(np.abs(h_rows - marker.v) <= tol, h_low, h_high, marker.u, size, h_ok)
                if hits.size:
                    left, right = float(h_low[hits].min()), float(h_high[hits].max())
                    if left < marker.u - tol:
                        err_u_low[i] = marker.u - left
                    if right > marker.u + tol:
                        err_u_high[i] = right - marker.u
                    used.update(id(horizontals[k]) for k in hits.tolist())
                    caps.extend((("v", left, marker.v), ("v", right, marker.v)))
                    found = True
        if found:
            results[run_index] = {"err_v_high": err_v_high, "err_v_low": err_v_low, "err_u_low": err_u_low, "err_u_high": err_u_high}
    for orientation, u, v in caps:
        members = horizontals if orientation == "h" else verticals
        for segment in members:
            if id(segment) not in used and abs(segment.mid[0] - u) <= tol and abs(segment.mid[1] - v) <= tol:
                used.add(id(segment))
    return results, used


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------


def _in_clip(path: VectorPath) -> np.ndarray:
    """Mask of the points of a piece inside its own clip rectangle."""
    if path.clip_px is None:
        return np.ones(path.n_points, dtype=bool)
    x0, y0, x1, y1 = path.clip_px
    return (path.points[:, 0] >= x0) & (path.points[:, 0] <= x1) & (path.points[:, 1] >= y0) & (path.points[:, 1] <= y1)


@dataclass
class _Chain:
    """Pieces of one style joined head to tail."""

    pieces: list[VectorPath]
    points: np.ndarray
    vertex_mask: np.ndarray
    clip_mask: np.ndarray  # points inside the clip rectangle of their own piece
    emitted_dashes: bool = False
    drawing: Optional[np.ndarray] = None  # source drawing of each point (drawing order decides what covers it)

    def __post_init__(self) -> None:
        if self.drawing is None:
            self.drawing = np.full(self.points.shape[0], self.pieces[0].drawing, dtype=int)

    @classmethod
    def from_path(cls, path: VectorPath) -> "_Chain":
        return cls([path], path.points.copy(), path.vertex_mask.copy(), _in_clip(path))

    @property
    def order(self) -> tuple[int, int]:
        return self.pieces[0].order

    @property
    def tail(self) -> np.ndarray:
        return self.points[-1]

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.points, axis=0).T).sum())

    def extend(self, path: VectorPath) -> None:
        self.pieces.append(path)
        self.points = np.vstack((self.points, path.points[1:]))
        self.vertex_mask = np.concatenate((self.vertex_mask, path.vertex_mask[1:]))
        self.clip_mask = np.concatenate((self.clip_mask, _in_clip(path)[1:]))
        self.drawing = np.concatenate((self.drawing, np.full(path.n_points - 1, path.drawing, dtype=int)))


def _style_key(path: VectorPath, frame: _Frame) -> tuple:
    """Stroke colour, width in points and dash pattern of a piece."""
    return (path.stroke_rgb, round(path.stroke_width_px / frame.scale, 2), path.dash)


def _chain_pieces(paths: Sequence[VectorPath], frame: _Frame) -> list[_Chain]:
    """Join same-style pieces whose ends meet, in drawing order; the shared vertex is kept once."""
    tol = frame.pt(frame.cfg.join_tol_pt)
    chains: list[_Chain] = []
    styles: dict[tuple, list[_Chain]] = defaultdict(list)
    for path in sorted(paths, key=lambda p: p.order):
        open_chains = styles[_style_key(path, frame)]
        match: Optional[_Chain] = None
        best = tol
        for chain in reversed(open_chains[-frame.cfg.join_search_chains :]):
            gap = float(np.abs(chain.tail - path.points[0]).max())
            if gap < best or (match is None and gap <= best):
                match, best = chain, gap
        if match is None:
            chain = _Chain.from_path(path)
            open_chains.append(chain)
            chains.append(chain)
        else:
            match.extend(path)
    return chains


def _drop_duplicate_chains(chains: list[_Chain], frame: _Frame) -> list[_Chain]:
    """Remove chains that repeat an earlier chain of the same style vertex for vertex."""
    kept: list[_Chain] = []
    seen: dict[tuple, list[_Chain]] = defaultdict(list)
    tol = frame.pt(0.1)
    for chain in chains:
        key = _style_key(chain.pieces[0], frame) + (chain.points.shape[0],)
        if any(np.abs(chain.points - other.points).max() <= tol for other in seen[key]):
            continue
        seen[key].append(chain)
        kept.append(chain)
    return kept


def _join_dashes(chains: list[_Chain], frame: _Frame) -> list[_Chain]:
    """Join dashes emitted as separate short strokes into one chain per curve."""
    cfg = frame.cfg
    short = [c for c in chains if c.length <= frame.marker_max and c.points.shape[0] <= 3]
    others = [c for c in chains if not (c.length <= frame.marker_max and c.points.shape[0] <= 3)]
    if len(short) < cfg.dash_chain_min_pieces:
        return chains
    by_style: dict[tuple, list[_Chain]] = defaultdict(list)
    for chain in sorted(short, key=lambda c: c.order):
        by_style[_style_key(chain.pieces[0], frame)].append(chain)
    merged: list[_Chain] = []
    leftovers: list[_Chain] = []
    tol = frame.pt(0.5)
    for style_chains in by_style.values():
        groups: list[list[_Chain]] = [[style_chains[0]]]
        for chain in style_chains[1:]:
            group = groups[-1]
            previous = group[-1]
            step = chain.points[0] - previous.tail
            gap = float(np.linalg.norm(step))
            dash = max(previous.length, previous.pieces[0].stroke_width_px, frame.pt(0.3))
            travel = previous.tail[0] - group[0].points[0][0]
            onward = 1.0 if travel >= 0 else -1.0
            forward = step[0] * onward >= -tol and (chain.points[-1][0] - chain.points[0][0]) * onward >= -tol
            if gap <= cfg.dash_chain_gap_factor * dash and forward and _continues_dash(previous, step, gap, cfg):
                group.append(chain)
            else:
                groups.append([chain])
        for group in groups:
            points = np.vstack([c.points for c in group])
            if len(group) >= cfg.dash_chain_min_pieces and float(points[:, 0].max() - points[:, 0].min()) >= cfg.dash_chain_min_span_fraction * frame.plot_width:
                vertex_mask = np.concatenate([c.vertex_mask for c in group])
                clip_mask = np.concatenate([c.clip_mask for c in group])
                drawing = np.concatenate([c.drawing for c in group])
                merged.append(_Chain([p for c in group for p in c.pieces], points, vertex_mask, clip_mask, emitted_dashes=True, drawing=drawing))
            else:
                leftovers.extend(group)
    return others + merged + leftovers


def _continues_dash(previous: _Chain, step: np.ndarray, gap: float, cfg: VectorSeriesConfig) -> bool:
    """True when the step from one dash to the next keeps going the way the dash runs.

    Dots too short to have a direction always pass. The tips of neighbouring vertical
    sticks of a spectrum do not: their pen moves back down to the next stick's base.
    """
    dash = previous.tail - previous.points[0]
    length = float(np.linalg.norm(dash))
    if length <= 1e-6 or gap <= 1e-6:
        return True
    return float(np.dot(dash, step)) >= cfg.dash_chain_min_alignment * length * gap


def _clip_segment(a: np.ndarray, b: np.ndarray, rect: BBox) -> Optional[tuple[float, float]]:
    """Parameters t0, t1 in [0, 1] of the part of segment a-b inside ``rect`` (Liang-Barsky), or None."""
    d = b - a
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a[0] - rect[0]), (d[0], rect[2] - a[0]), (-d[1], a[1] - rect[1]), (d[1], rect[3] - a[1])):
        if p == 0.0:
            if q < 0.0:
                return None
            continue
        t = q / p
        if p < 0.0:
            if t > t1:
                return None
            t0 = max(t0, t)
        else:
            if t < t0:
                return None
            t1 = min(t1, t)
    return t0, t1


def _clip_sparse_line(points: np.ndarray, rect: BBox) -> Optional[np.ndarray]:
    """The longest part of a polyline inside ``rect``, with its end points on the rectangle.

    Used for lines with few vertices, where dropping a vertex outside the plot would lose
    a whole visible segment. The end points lie on the drawn line where the plot border
    cuts it, so they are read from the figure, not invented.
    """
    pieces: list[list[np.ndarray]] = []
    current: list[np.ndarray] = []
    for a, b in zip(points[:-1], points[1:]):
        clipped = _clip_segment(a, b, rect)
        if clipped is None:
            if current:
                pieces.append(current)
                current = []
            continue
        start = a + clipped[0] * (b - a)
        stop = a + clipped[1] * (b - a)
        if clipped[0] > 0.0 and current:
            pieces.append(current)
            current = []
        if not current:
            current.append(start)
        current.append(stop)
        if clipped[1] < 1.0:
            pieces.append(current)
            current = []
    if current:
        pieces.append(current)
    if not pieces:
        return None
    longest = max(pieces, key=lambda piece: float(np.sum(np.hypot(*np.diff(np.array(piece), axis=0).T))) if len(piece) > 1 else 0.0)
    return np.array(longest) if len(longest) >= 2 else None


@dataclass
class _Visible:
    """The points of a chain kept for export, with what is known about each of them.

    ``written`` is True for a point written in the PDF as a path vertex (False for a point
    computed on a flattened Bezier segment or on the plot border). ``gap_clipped`` and
    ``gap_hidden`` are True for a point that follows points left out because they lay
    outside the plot or the clip, or under an opaque shape drawn later.
    """

    points: np.ndarray
    written: np.ndarray
    clipped: bool
    added: Optional[np.ndarray]
    gap_clipped: np.ndarray
    gap_hidden: np.ndarray
    drawing: np.ndarray
    n_hidden: int = 0
    n_hidden_gaps: int = 0

    @property
    def vertices(self) -> np.ndarray:
        return self.points[self.written]


def _gap_after_drop(keep: np.ndarray) -> np.ndarray:
    """For the points kept by ``keep``: True where points were left out just before."""
    index = np.flatnonzero(keep)
    gap = np.zeros(index.size, dtype=bool)
    if index.size > 1:
        gap[1:] = np.diff(index) > 1
    return gap


def _visible_vertices(chain: _Chain, frame: _Frame) -> _Visible:
    """Points inside the panel and their piece's clip, which of them are written vertices, and the gaps.

    ``added`` is None, or a mask of points added on the plot border of a sparse
    line whose vertices lie outside the plot (see ``_clip_sparse_line``).
    """
    margin = frame.pt(frame.cfg.edge_margin_pt)
    x0, y0, x1, y1 = frame.rect
    mask = chain.clip_mask & (chain.points[:, 0] >= x0 - margin) & (chain.points[:, 0] <= x1 + margin) & (chain.points[:, 1] >= y0 - margin) & (chain.points[:, 1] <= y1 + margin)
    dropped = not bool(mask.all())
    if dropped and int(chain.vertex_mask.sum()) <= frame.cfg.sparse_vertices:
        rect = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
        clip = chain.pieces[0].clip_px
        if clip is not None:
            rect = _intersect(rect, clip)
        clipped = _clip_sparse_line(chain.points, rect) if rect[2] > rect[0] and rect[3] > rect[1] else None
        if clipped is not None and clipped.shape[0] >= 2:
            source = [np.flatnonzero(np.all(np.abs(chain.points - point) <= 1e-6, axis=1)) for point in clipped]
            added = np.array([hit.size == 0 for hit in source], dtype=bool)
            written = np.array([hit.size > 0 and bool(chain.vertex_mask[hit[0]]) for hit in source], dtype=bool)
            nearest = [int(hit[0]) if hit.size else int(np.argmin(np.hypot(*(chain.points - point).T))) for hit, point in zip(source, clipped)]
            none = np.zeros(clipped.shape[0], dtype=bool)
            return _Visible(clipped, written, True, added, none, none.copy(), chain.drawing[nearest])
    gap = _gap_after_drop(mask)
    return _Visible(chain.points[mask], (mask & chain.vertex_mask)[mask], dropped, None, gap, np.zeros_like(gap), chain.drawing[mask])


# A fill hides what lies under it only when it is (nearly) opaque: under a fill of opacity a,
# a line keeps 1 - a of its contrast, so below 10 % (a >= 0.9) it can no longer be checked in
# the figure. A shape no larger than a marker is a symbol or a glyph drawn on the line, not a
# box over it (a marker sitting on its own line must not cut the line into pieces).
_OPAQUE_FILL = 0.9


@dataclass
class _Occluder:
    """An opaque filled shape inside the plot that hides what was drawn before it."""

    polygon: np.ndarray
    bbox: BBox
    drawing: int


def _occluders(paths: Sequence[VectorPath], frame: _Frame) -> list[_Occluder]:
    """Opaque filled shapes larger than a marker that overlap the plot (legend boxes, insets, labels)."""
    found: list[_Occluder] = []
    # A fill made of several subpaths can leave holes (a frame drawn as a filled ring: outer and
    # inner rectangle under the even-odd rule, or with the inner one wound the other way), which a
    # test of each subpath on its own cannot see; such a shape is not taken as an occluder.
    filled_pieces = Counter(p.drawing for p in paths if p.fill_rgb is not None)
    for path in paths:
        if path.fill_rgb is None or path.fill_opacity < _OPAQUE_FILL or path.n_points < 3:
            continue
        if filled_pieces[path.drawing] > 1:
            continue
        if max(path.width, path.height) <= frame.marker_max or not _overlaps(path.bbox, frame.rect):
            continue
        box = path.bbox if path.clip_px is None else _intersect(path.bbox, path.clip_px)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        found.append(_Occluder(path.points, box, path.drawing))
    return found


def _in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test of many points against one closed polygon."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    ax, ay = polygon[:, 0][None, :], polygon[:, 1][None, :]
    bx, by = np.roll(polygon[:, 0], -1)[None, :], np.roll(polygon[:, 1], -1)[None, :]
    crosses = (ay > y) != (by > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = ax + (y - ay) * (bx - ax) / (by - ay)
    return np.count_nonzero(crosses & (x < at), axis=1) % 2 == 1


def _hidden(points: np.ndarray, drawing: np.ndarray, half_width: float, occluders: Sequence[_Occluder]) -> np.ndarray:
    """True for points under an opaque shape drawn after them.

    A point on or near the edge of the shape (within half the line width) is still partly
    visible and is kept.
    """
    hidden = np.zeros(points.shape[0], dtype=bool)
    for shape in occluders:
        x0, y0, x1, y1 = shape.bbox
        near = (drawing < shape.drawing) & (points[:, 0] > x0 + half_width) & (points[:, 0] < x1 - half_width) & (points[:, 1] > y0 + half_width) & (points[:, 1] < y1 - half_width)
        if not near.any():
            continue
        ring = np.vstack((shape.polygon, shape.polygon[:1]))
        chunk = max(1, 2_000_000 // ring.shape[0])  # bounds the points x edges work arrays (a filled area can have thousands of edges)
        for first in range(0, int(near.sum()), chunk):
            index = np.flatnonzero(near)[first : first + chunk]
            inside = _in_polygon(points[index], shape.polygon)
            if half_width > 0 and inside.any():
                inside[inside] = _distance_to_polyline(points[index[inside]], ring) > half_width
            hidden[index[inside]] = True
    return hidden


def _drop_hidden(visible: _Visible, half_width: float, occluders: Sequence[_Occluder]) -> _Visible:
    """Leave out the points of a chain that an opaque shape drawn later covers."""
    if not occluders or visible.points.shape[0] == 0:
        return visible
    hidden = _hidden(visible.points, visible.drawing, half_width, occluders)
    if not hidden.any():
        return visible
    keep = ~hidden
    gap_hidden = _gap_after_drop(keep)
    # a run of hidden points at the start or end leaves no gap between kept points, but still
    # removes part of the drawn line: count it as a hidden stretch as well
    runs = int(np.count_nonzero(np.diff(np.concatenate(([0], hidden.astype(int)))) == 1))
    return _Visible(
        visible.points[keep],
        visible.written[keep],
        visible.clipped,
        None if visible.added is None else visible.added[keep],
        visible.gap_clipped[keep],
        gap_hidden,
        visible.drawing[keep],
        n_hidden=int(hidden.sum()),
        n_hidden_gaps=runs,
    )


def _chord_error(points: np.ndarray) -> float:
    """Largest distance of a vertex from the straight line through the end points."""
    chord = points[-1] - points[0]
    length = float(np.linalg.norm(chord))
    if length <= 0:
        return float(np.linalg.norm(points - points[0], axis=1).max())
    offsets = points - points[0]
    return float(np.abs(chord[0] * offsets[:, 1] - chord[1] * offsets[:, 0]).max() / length)


def _is_stick(points: np.ndarray, frame: _Frame) -> bool:
    """True for a polyline that is essentially one vertical stroke (a stick of a mass spectrum)."""
    cfg = frame.cfg
    width = float(np.ptp(points[:, 0]))
    height = float(np.ptp(points[:, 1]))
    return width <= max(cfg.stick_max_width_fraction * frame.plot_width, frame.pt(cfg.stick_max_width_pt)) and height >= cfg.stick_min_height_fraction * frame.plot_height


def _accept_chain(points: np.ndarray, count: int, frame: _Frame) -> bool:
    """False for clutter: guide lines, brackets, arrows and fragments. ``count`` is the number of PDF vertices."""
    cfg = frame.cfg
    extent = max(float(np.ptp(points[:, 0])) / frame.plot_width, float(np.ptp(points[:, 1])) / frame.plot_height)
    if count >= cfg.dense_curve_vertices:
        return extent >= cfg.dense_curve_min_extent
    steps = np.diff(points, axis=0)
    axis_parallel = np.all(np.min(np.abs(steps), axis=1) <= frame.pt(0.05))
    if axis_parallel:
        return False
    length = float(np.hypot(steps[:, 0], steps[:, 1]).sum())
    if count <= cfg.sparse_vertices:
        return length >= cfg.short_line_fraction * frame.diagonal
    return extent >= cfg.min_curve_extent


def _distance_to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest segment of a polyline."""
    a = polyline[:-1][None, :, :]
    b = polyline[1:][None, :, :]
    p = points[:, None, :]
    ab = b - a
    denom = np.sum(ab * ab, axis=2)
    denom = np.where(denom > 0, denom, 1.0)
    t = np.clip(np.sum((p - a) * ab, axis=2) / denom, 0.0, 1.0)
    closest = a + t[:, :, None] * ab
    return np.linalg.norm(p - closest, axis=2).min(axis=1)


def _connected_run(
    points: np.ndarray, vertices: np.ndarray, runs: Sequence[_Run], trees: Sequence[cKDTree], own_legend_key: bool, frame: _Frame
) -> Optional[int]:
    """The run this polyline connects, or None.

    Either markers and vertices coincide, or (for a smoothed connector, unless the line has its own legend key)
    the marker centres lie on the line.
    """
    cfg = frame.cfg
    if vertices.shape[0] < 2:
        return None
    tol = frame.pt(cfg.connect_vertex_tol_pt)
    line_tol = frame.pt(cfg.connect_line_tol_pt)
    vertex_tree = cKDTree(vertices)
    best: Optional[int] = None
    best_score = 0.0
    for index, (run, tree) in enumerate(zip(runs, trees)):
        if len(run.members) < 2 or (vertices.shape[0] == 2 and len(run.members) != 2):
            continue
        centres = run.centres()
        needed = cfg.connect_min_fraction
        if 3 <= len(run.members) <= cfg.connect_small_run_markers:
            needed = max(cfg.connect_small_run_fraction, 3.0 / len(run.members) - 1e-6)
        markers_on_vertices = float(np.mean(vertex_tree.query(centres)[0] <= tol))
        vertices_on_markers = float(np.mean(tree.query(vertices)[0] <= tol))
        score = max(markers_on_vertices, vertices_on_markers)
        if score < needed and not own_legend_key and points.shape[0] > 2:
            score = float(np.mean(_distance_to_polyline(centres[: cfg.fit_max_markers], points) <= line_tol))
        if score >= needed and score > best_score:
            best, best_score = index, score
    return best


def _classify_line(
    points: np.ndarray, vertices: np.ndarray, runs: Sequence[_Run], trees: Sequence[cKDTree], own_legend_key: bool, frame: _Frame
) -> tuple[str, Optional[int]]:
    """Series type of a polyline from its shape and its relation to the markers."""
    cfg = frame.cfg
    count = points.shape[0]
    connected = _connected_run(points, vertices, runs, trees, own_legend_key, frame)
    if connected is not None:
        return "connecting_line", connected
    straight = count == 2 or _chord_error(points) <= cfg.straight_tol_px
    if straight and min(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1]))) <= frame.pt(0.1):
        return "other_line", None  # an exactly horizontal or vertical reference line
    if runs:
        centres = np.vstack([run.centres() for run in runs])
        if centres.shape[0] > cfg.fit_max_markers:
            centres = centres[np.linspace(0, centres.shape[0] - 1, cfg.fit_max_markers).astype(int)]
        tol = max(cfg.fit_marker_tol_factor * float(np.median([run.size for run in runs])), cfg.fit_marker_tol_plot_fraction * frame.diagonal)
        near = float(np.mean(_distance_to_polyline(centres, points) <= tol))
        dv = np.diff(points[:, 1])
        extrema = int(np.count_nonzero(np.diff(np.sign(dv[np.abs(dv) > 0.05 * frame.scale])))) if dv.size > 1 else 0
        if near >= cfg.fit_marker_fraction and (straight or extrema <= cfg.fit_max_extrema):
            return "fitted_line", None
    if straight and count <= cfg.sparse_vertices:
        return "other_line", None
    return "continuous_curve", None


def _line_style(dash: tuple[float, ...], width_px: float, scale: float) -> str:
    """solid, dashed or dotted from a dash array; a dash-dot pattern counts as dashed."""
    if not dash:
        return "solid"
    if len(dash) >= 4:
        return "dashed"
    on = dash[0]
    off = dash[1] if len(dash) > 1 else dash[0]
    return "dotted" if on < 0.8 * off or on * scale <= 1.5 * width_px else "dashed"


def _extrema_touch_edges(points: np.ndarray, frame: _Frame, tol: float) -> bool:
    """True when a vertex other than the two ends lies on a plot edge."""
    inner = points[1:-1]
    if inner.size == 0:
        return False
    x0, y0, x1, y1 = frame.rect
    return bool(np.any((inner[:, 1] <= y0 + tol) | (inner[:, 1] >= y1 - tol) | (inner[:, 0] <= x0 + tol) | (inner[:, 0] >= x1 - tol)))


# ---------------------------------------------------------------------------
# Building the output
# ---------------------------------------------------------------------------


# Per-point codes written by this module into Series.point_flags (';'-joined per point).
POINT_FLAG_MEANINGS: dict[str, str] = {
    "bezier_sample": "computed on a cubic Bezier segment of the PDF path (flattened at equal parameter steps), not a vertex written in the PDF",
    "clipped_at_plot_limit": "where the plot border cuts the drawn line, computed on the line between two PDF vertices",
    "gap_before_clipped": "the drawn path between the previous exported point and this one lies outside the plot or its clip and was left out; do not join the two points",
    "gap_before_hidden": "the drawn path between the previous exported point and this one lies under an opaque shape drawn later (a legend box, an inset) and was left out; do not join the two points",
    "marker_overlap": "the symbol of this marker overlaps the symbol of another marker in the figure (their boxes intersect); its centre comes from the PDF drawing, but in the figure it may be hard to tell apart",
}


def _point_flags(*columns: tuple[str, Optional[np.ndarray]]) -> Optional[list[str]]:
    """';'-joined point codes from boolean columns; None when no point has a code."""
    n = next((len(mask) for _, mask in columns if mask is not None), 0)
    codes = [[code for code, mask in columns if mask is not None and bool(mask[i])] for i in range(n)]
    return [";".join(c) for c in codes] if any(codes) else None


def _curve_series(chain: _Chain, visible: _Visible, series_type: str, frame: _Frame) -> Series:
    """Series object of a chain, with its sampling record, point flags and clipping and occlusion flags."""
    first = chain.pieces[0]
    points = visible.points
    cfg = frame.cfg
    series = Series(
        series_id="",
        series_type=series_type,
        u=points[:, 0].copy(),
        v=points[:, 1].copy(),
        color_rgb=first.stroke_rgb,
        line_style=_emitted_style(chain, frame) if chain.emitted_dashes else _line_style(first.dash, first.stroke_width_px, frame.scale),
        stroke_width_px=first.stroke_width_px,
        extraction="vector",
    )
    added = visible.added if visible.added is not None else np.zeros(points.shape[0], dtype=bool)
    computed = ~visible.written & ~added
    steps = np.diff(points, axis=0)
    n_bezier = int(sum(p.n_curved for p in chain.pieces))
    series.sampling = {
        # "vector_path_vertices" only when every exported point is a vertex written in the PDF
        "method": "vector_path_flattened" if computed.any() else "vector_path_vertices",
        "n_points": int(points.shape[0]),
        "n_written_vertices": int(np.count_nonzero(visible.written)),
        "n_bezier_samples": int(np.count_nonzero(computed)),
        "n_border_points": int(np.count_nonzero(added)),
        "n_path_chunks": len(chain.pieces),
        "n_bezier_segments": n_bezier,
        "median_du_px": float(np.median(np.abs(steps[:, 0]))) if steps.size else 0.0,
        "median_dv_px": float(np.median(np.abs(steps[:, 1]))) if steps.size else 0.0,
        "stroke_width_px": first.stroke_width_px,
        "dash_array": list(first.dash),
        "source_drawings": sorted({p.drawing for p in chain.pieces}),
    }
    if n_bezier:
        series.sampling["bezier_flattening"] = {
            "rule": "each cubic Bezier segment is evaluated at t = i/n, i = 1..n, n = min(max_points, max(2, ceil(control polygon length / step)))",
            "step_pt": cfg.bezier_step_pt,
            "max_points": cfg.bezier_max_points,
        }
    if visible.n_hidden:
        series.sampling["n_points_hidden"] = visible.n_hidden
    series.point_flags = _point_flags(
        ("bezier_sample", computed),
        ("clipped_at_plot_limit", added),
        ("gap_before_clipped", visible.gap_clipped),
        ("gap_before_hidden", visible.gap_hidden),
    )
    if series.point_flags is not None:
        used = {code for codes in series.point_flags for code in codes.split(";") if code}
        series.sampling["point_flag_meanings"] = {code: POINT_FLAG_MEANINGS[code] for code in sorted(used)}
    if visible.clipped:
        n_out = chain.points.shape[0] - points.shape[0] - visible.n_hidden
        series.flags.append(make_flag("curve_clipped_at_plot_limit", scope="series", n_vertices_dropped=int(max(n_out, 0)), n_gaps=int(np.count_nonzero(visible.gap_clipped))))
    elif _extrema_touch_edges(points, frame, frame.pt(0.1)):
        series.flags.append(make_flag("curve_clipped_at_plot_limit", scope="series"))
    if visible.n_hidden:
        series.flags.append(make_flag("occlusion_gap", scope="series", n_gaps=visible.n_hidden_gaps, n_points_left_out=visible.n_hidden))
    if chain.emitted_dashes:
        series.flags.append(make_flag("dashed_line_gaps", scope="series"))
    return series


def _emitted_style(chain: _Chain, frame: _Frame) -> str:
    """dotted or dashed for a line drawn as separate dashes, from the median dash and gap lengths."""
    lengths = [float(np.hypot(*np.diff(p.points, axis=0).T).sum()) for p in chain.pieces]
    gaps = [float(np.linalg.norm(b.points[0] - a.points[-1])) for a, b in zip(chain.pieces[:-1], chain.pieces[1:])]
    if not gaps:
        return "dashed"
    on = float(np.median(lengths)) / frame.scale
    off = float(np.median(gaps)) / frame.scale
    return _line_style((on, off), chain.pieces[0].stroke_width_px, frame.scale)


def _marker_series(run: _Run, errors: Optional[dict[str, np.ndarray]], frame: _Frame) -> Series:
    """Series object of a marker run, with error-bar extents when present."""
    colours = Counter(_colour_of(m) for m in run.members)
    first = run.members[0]
    fill = first.fill
    series = Series(
        series_id="",
        series_type="measured_marker",
        u=np.array([m.u for m in run.members], dtype=float),
        v=np.array([m.v for m in run.members], dtype=float),
        color_rgb=colours.most_common(1)[0][0],
        marker_shape=run.shape,
        marker_filled=None if fill is None else bool(min(fill) < 240),
        stroke_width_px=first.stroke_width,
        extraction="vector",
    )
    if errors is not None:
        measured = np.isfinite(np.vstack(list(errors.values()))).any(axis=0)
        share = float(np.mean(measured))
        if share >= frame.cfg.errorbar_ignore_fraction:
            series.err_v_low = errors["err_v_low"]
            series.err_v_high = errors["err_v_high"]
            series.err_u_low = errors["err_u_low"]
            series.err_u_high = errors["err_u_high"]
            if share < frame.cfg.errorbar_min_fraction:
                series.flags.append(make_flag("error_bars_unresolved", scope="series", markers_with_bars=int(measured.sum())))
    series.sampling = {
        "method": "vector_marker_centers",
        "n_points": len(run.members),
        "marker_size_px": run.size,
        "source_drawings": sorted({m.order[0] for m in run.members}),
    }
    if run.n_hidden:
        series.sampling["n_points_hidden"] = run.n_hidden
        series.flags.append(make_flag("occlusion_gap", scope="series", n_points_left_out=run.n_hidden))
    return series


def _drop_hidden_markers(runs: Sequence[_Run], occluders: Sequence[_Occluder]) -> list[_Run]:
    """Leave out markers wholly covered by an opaque shape drawn after them; count them on the run."""
    if not occluders:
        return list(runs)
    kept: list[_Run] = []
    for run in runs:
        members = []
        for marker in run.members:
            corners = _corners(marker.bbox)
            if _hidden(corners, np.full(4, marker.order[0]), 0.0, occluders).all():
                continue
            members.append(marker)
        if members:
            kept.append(_Run(members, n_hidden=run.n_hidden + len(run.members) - len(members)))
    return kept


def _flag_overlapping_markers(items: Sequence[Series], runs: dict[int, _Run]) -> None:
    """Point-flag markers whose symbols overlap another exported marker (of any series).

    The centres are exact (each symbol is its own drawing), but where symbols overlap the
    figure no longer shows them apart, so the values cannot be checked by eye there.
    Overlap means the two symbol boxes intersect: both centre offsets below the mean size.
    """
    if not items:
        return
    centres = np.vstack([runs[id(s)].centres() for s in items])
    sizes = np.concatenate([[m.size for m in runs[id(s)].members] for s in items])
    owner = np.concatenate([[k] * len(runs[id(s)].members) for k, s in enumerate(items)])
    tree = cKDTree(centres)
    overlap = np.zeros(centres.shape[0], dtype=bool)
    for i, j in tree.query_pairs(math.sqrt(2.0) * float(sizes.max())):
        reach = 0.5 * (sizes[i] + sizes[j])
        if abs(centres[i, 0] - centres[j, 0]) < reach and abs(centres[i, 1] - centres[j, 1]) < reach:
            overlap[i] = overlap[j] = True
    for k, item in enumerate(items):
        mine = overlap[owner == k]
        if not mine.any():
            continue
        item.point_flags = ["marker_overlap" if hit else "" for hit in mine.tolist()]
        item.sampling["point_flag_meanings"] = {"marker_overlap": POINT_FLAG_MEANINGS["marker_overlap"]}
        item.flags.append(make_flag("vector_markers_overlap", scope="series", n_points=int(mine.sum())))


def _axis_colour(paths: Sequence[VectorPath], axis_col: float, frame: _Frame) -> Optional[RGB]:
    """Most common stroke colour of the paths running along a vertical axis line."""
    colours: Counter = Counter()
    for path in paths:
        if path.stroke_rgb is None or path.n_curved or path.n_points > 32:
            continue
        if path.width <= frame.pt(0.1) and abs(0.5 * (path.bbox[0] + path.bbox[2]) - axis_col) <= frame.axis_tol and path.height >= 0.5 * frame.plot_height:
            colours[path.stroke_rgb] += 1
    return colours.most_common(1)[0][0] if colours else None


def _assign_axis_roles(series: Sequence[Series], panel: Panel, paths: Sequence[VectorPath], frame: _Frame) -> None:
    """Set the y axis role of each series from the colour of the secondary axis line."""
    secondary = panel.axis("y", "secondary")
    if secondary is None:
        return
    primary = panel.axis("y", "primary")
    second_colour = _axis_colour(paths, float(secondary.line_pos), frame)
    first_colour = _axis_colour(paths, float(primary.line_pos), frame) if primary is not None else None
    usable = second_colour is not None and max(second_colour) - min(second_colour) > 30 and second_colour != first_colour
    for item in series:
        if usable and item.color_rgb is not None and _close_colour(item.color_rgb, second_colour):
            item.y_axis_role = "secondary"
        elif not usable:
            item.flags.append(make_flag("secondary_assignment_uncertain", scope="series"))


def _close_colour(a: RGB, b: Optional[RGB]) -> bool:
    """True when two colours are practically equal."""
    return b is not None and max(abs(a[i] - b[i]) for i in range(3)) <= 12


def _stacked_traces(series: Sequence[Series], tol: float) -> bool:
    """True for two or more curves that keep their vertical order without touching."""
    curves = [s for s in series if s.series_type == "continuous_curve"]
    if len(curves) < 2:
        return False
    curves = sorted(curves, key=lambda s: float(np.median(s.v)))
    for upper, lower in zip(curves[:-1], curves[1:]):
        low = max(upper.u.min(), lower.u.min())
        high = min(upper.u.max(), lower.u.max())
        if high <= low:
            continue
        grid = np.linspace(low, high, 200)
        order_u = np.argsort(upper.u)
        order_l = np.argsort(lower.u)
        gap = np.interp(grid, lower.u[order_l], lower.v[order_l]) - np.interp(grid, upper.u[order_u], upper.v[order_u])
        if gap.min() <= tol:
            return False
    return True


def _match_legend(entries: Sequence[_LegendEntry], series_runs: dict[int, _Run], items: Sequence[Series], chains: dict[int, _Chain], frame: _Frame) -> list[dict[str, Any]]:
    """Label series from legend rows by marker signature or line style; return the entry records."""
    records: list[dict[str, Any]] = []
    for entry in entries:
        matched: Optional[Series] = None
        if entry.markers:
            key = entry.markers[0]
            hits = [
                s
                for s in items
                if id(s) in series_runs
                and _signature(series_runs[id(s)].members[0]) == _signature(key)
                and abs(series_runs[id(s)].size - key.size) <= 0.3 * key.size
            ]
            matched = hits[0] if len(hits) == 1 else None
        elif entry.lines:
            line_key = _style_key(entry.lines[0], frame)
            emitted = bool(entry.lines[0].emitted_pattern)  # a key of separate dashes pairs with a curve of separate dashes
            hits = [
                s
                for s in items
                if id(s) in chains and _style_key(chains[id(s)].pieces[0], frame) == line_key and chains[id(s)].emitted_dashes == emitted
            ]
            matched = hits[0] if len(hits) == 1 else None
        if matched is not None and entry.label:
            matched.label = entry.label
            matched.label_source = "legend"
        marker = entry.markers[0] if entry.markers else None
        line = entry.lines[0] if entry.lines else None
        colour = _colour_of(marker) if marker else (line.stroke_rgb if line else None)
        records.append(
            {
                "label": entry.label,
                "text_bbox": list(entry.label_bbox) if entry.label_bbox else None,
                "key_bbox": list(entry.bbox),
                "color_rgb": list(colour) if colour else None,
                "line_style": _line_style(line.emitted_pattern or line.dash, line.stroke_width_px, frame.scale) if line else None,
                "marker_shape": marker.shape if marker else None,
                "marker_filled": None if marker is None or marker.fill is None else bool(min(marker.fill) < 240),
                "group_header": entry.group_header,
                "_series": matched,
            }
        )
    return records


def extract_vector_series(
    paths: Sequence[VectorPath],
    raster: FigureRaster,
    panel: Panel,
    cfg: Optional[VectorSeriesConfig] = None,
    tokens: Optional[Sequence[TextToken]] = None,
    exclude: Optional[Sequence[BBox]] = None,
) -> list[Series]:
    """Recognise the data series of one panel among vector paths, in figure pixels.

    ``tokens`` (text layer or OCR) are used only to label legend keys. ``exclude``
    are figure regions belonging to other panels, such as insets inside this panel.
    ``panel.flags``, ``panel.legend_entries`` and ``panel.legend_bbox`` are updated in place.
    An empty list means that the vector route recovered nothing and the raster route should be tried.
    """
    cfg = cfg or VectorSeriesConfig()
    frame = _make_frame(raster, panel, cfg, exclude or ())
    if frame.plot_width <= 0 or frame.plot_height <= 0:
        log.warning("panel %s has a degenerate plot rectangle %s", panel.panel_id, panel.plot_rect)
        return []
    margin = frame.pt(cfg.plot_margin_pt)
    visible = [p for p in paths if _is_visible(p) and not any(_inside(p.bbox, box) for box in frame.exclude)]
    inner_paths = [p for p in visible if _overlaps(p.bbox, frame.rect, margin)]
    outer_paths = [p for p in visible if not _overlaps(p.bbox, frame.rect, margin)]
    scene = _build_scene(inner_paths, frame)
    outer = _build_scene(outer_paths, frame)
    glyph_boxes = _glyph_boxes(scene.glyphs)
    scene.markers = [
        m for m in scene.markers if m.stroke is not None or not _text_like(m, glyph_boxes, cfg.glyph_neighbour_factor)
    ]
    runs = _marker_runs(scene.markers, frame)
    outer_runs = _marker_runs(outer.markers, frame)
    entries, legend_markers, legend_lines, unpaired_rows = _find_legend(runs, scene, outer_runs, outer, list(tokens or ()), frame)
    inside = [entry for entry in entries if _overlaps(entry.bbox, frame.rect)]
    legend_bbox = panel.legend_bbox or _legend_box(inside or entries)
    frames = [p for p in scene.frames if _is_content_frame(p, frame)]
    runs = _clean_runs(runs, legend_markers, frames)
    # every opaque shape counts, also a white box without an edge, which _is_visible drops
    occluders = _occluders([p for p in paths if not any(_inside(p.bbox, box) for box in frame.exclude)], frame)
    runs = _drop_hidden_markers(runs, occluders)

    loose_pool = [s for s in scene.loose if id(s.path) not in legend_lines]
    curve_pool = [p for p in scene.curves if id(p) not in legend_lines and not _inside_frame(p, frames)]
    straight_long = [
        _Segment(p.points[0], p.points[1], p, 0) for p in curve_pool if p.n_points == 2 and not p.closed
    ]
    errors, used = _attach_error_bars(runs, [*loose_pool, *straight_long], frame)
    used_paths = {id(s.path) for s in straight_long if id(s) in used}
    curve_pool = [p for p in curve_pool if id(p) not in used_paths]
    loose_pool = [s for s in loose_pool if id(s) not in used]

    pieces = [*curve_pool, *(_two_point_path(s) for s in loose_pool if not _inside_frame(s.path, frames))]
    chains = _drop_duplicate_chains(_join_dashes(_chain_pieces(pieces, frame), frame), frame)
    trees = [cKDTree(run.centres()) for run in runs]
    line_only_keys = {_style_key(entry.lines[0], frame) for entry in entries if entry.lines and not entry.markers}
    series: list[Series] = []
    chain_of: dict[int, _Chain] = {}
    run_of: dict[int, _Run] = {}
    connected_style: dict[int, tuple[VectorPath]] = {}
    for chain in chains:
        visible = _drop_hidden(_visible_vertices(chain, frame), 0.5 * chain.pieces[0].stroke_width_px, occluders)
        points, vertices = visible.points, visible.vertices
        wide = chain.pieces[0].stroke_width_px > frame.pt(cfg.max_line_width_pt)
        if wide or points.shape[0] < 2 or not _accept_chain(points, vertices.shape[0], frame):
            continue
        own_key = _style_key(chain.pieces[0], frame) in line_only_keys
        series_type, connects = _classify_line(points, vertices, runs, trees, own_key, frame)
        if series_type in ("continuous_curve", "other_line") and _is_stick(points, frame):
            continue  # one vertical stroke of a stick spectrum is not a curve, whatever its small wiggles
        if series_type == "connecting_line":
            if connects is not None:
                connected_style[connects] = (chain.pieces[0],)
            if not cfg.keep_connecting_lines:
                continue
        item = _curve_series(chain, visible, series_type, frame)
        if series_type == "fitted_line":
            item.flags.append(make_flag("fit_vs_connect_uncertain", scope="series"))
        chain_of[id(item)] = chain
        series.append(item)
    labelled = [entry for entry in entries if entry.has_text]
    # A lone shape counts as data only beside a real legend: at least two labelled rows, one of them its style.
    key_styles = {_signature(m) for entry in labelled for m in entry.markers} if len(labelled) >= 2 else set()
    for index, run in enumerate(runs):
        if len(run.members) < cfg.min_marker_points and _signature(run.members[0]) not in key_styles:
            continue  # a lone shape is data only when a legend key of its style says so
        item = _marker_series(run, errors.get(index), frame)
        if index in connected_style:
            connector = connected_style[index][0]
            item.line_style = _line_style(connector.dash, connector.stroke_width_px, frame.scale)
        run_of[id(item)] = run
        series.append(item)
    _flag_overlapping_markers([s for s in series if id(s) in run_of], run_of)
    series.sort(key=lambda s: _first_order(s, chain_of, run_of))
    for number, item in enumerate(series, start=1):
        item.series_id = f"s{number}"
    records = _match_legend(entries, run_of, series, chain_of, frame)
    for record in records:
        matched = record.pop("_series")
        record["series_id"] = matched.series_id if matched is not None else None
    _assign_axis_roles(series, panel, inner_paths, frame)
    _finish_panel_flags(series, panel, records, legend_bbox, frame)
    for text in unpaired_rows:
        panel.flags.append(make_flag("legend_label_unmatched", scope="panel", label=text, reason="legend row whose key was not recognised"))
    log.debug("panel %s: %d vector series, %d legend rows", panel.panel_id, len(series), len(records))
    return series


def _first_order(item: Series, chains: dict[int, _Chain], runs: dict[int, _Run]) -> tuple[int, int, int]:
    """Position of the first drawing of a series, for stable ordering."""
    if id(item) in chains:
        chain = chains[id(item)]
        return (chain.order[0], chain.order[1], 0)
    return runs[id(item)].first


def _two_point_path(segment: _Segment) -> VectorPath:
    """A loose segment as its own open piece."""
    source = segment.path
    return VectorPath(
        points=np.vstack((segment.a, segment.b)),
        closed=False,
        stroke_rgb=source.stroke_rgb,
        fill_rgb=source.fill_rgb,
        stroke_width_px=source.stroke_width_px,
        dash=source.dash,
        drawing=source.drawing,
        piece=source.piece,
        clip_px=source.clip_px,
    )


def _is_content_frame(path: VectorPath, frame: _Frame) -> bool:
    """True for a stroked rectangle inside the plot with a white or empty face (legend, inset, callout)."""
    if path.fill_rgb is not None and min(path.fill_rgb) < 240:
        return False
    return path.width < 0.9 * frame.plot_width and path.height < 0.9 * frame.plot_height


def _inside_frame(path: VectorPath, frames: Sequence[VectorPath]) -> bool:
    """True when a piece lies inside a frame that was drawn before it."""
    return any(_inside(path.bbox, box.bbox) and path.drawing > box.drawing for box in frames)


def _clean_runs(runs: Sequence[_Run], legend_markers: set[int], frames: Sequence[VectorPath]) -> list[_Run]:
    """Remove legend keys and markers inside frames from the runs."""
    cleaned: list[_Run] = []
    for run in runs:
        members = [
            m
            for m in run.members
            if id(m) not in legend_markers
            and not any(_inside(m.bbox, box.bbox) and m.order[0] > box.drawing for box in frames)
        ]
        if members:
            cleaned.append(_Run(members))
    return cleaned


def _finish_panel_flags(series: Sequence[Series], panel: Panel, records: list[dict[str, Any]], legend_bbox: Optional[BBox], frame: _Frame) -> None:
    """Record legend data and panel-level flags."""
    if records:
        panel.legend_entries = records
        if panel.legend_bbox is None:
            panel.legend_bbox = legend_bbox
    elif series:
        panel.flags.append(make_flag("legend_not_found", scope="panel"))
    for record in records:
        if record["series_id"] is None:
            panel.flags.append(make_flag("legend_label_unmatched", scope="panel", label=record["label"]))
    for item in series:
        if item.label is None and item.series_type != "connecting_line":
            item.flags.append(make_flag("series_label_missing", scope="series"))
    y_axis = panel.axis("y")
    if (y_axis is None or y_axis.calibration is None) and _stacked_traces(series, frame.pt(0.5)):
        panel.flags.append(make_flag("stacked_offset_traces", scope="panel"))


def assess_vector_route(
    paths: Sequence[VectorPath],
    raster: FigureRaster,
    panel: Panel,
    cfg: Optional[VectorSeriesConfig] = None,
    exclude: Optional[Sequence[BBox]] = None,
) -> VectorRouteDecision:
    """Decide whether a panel is drawn with enough non-glyph, non-axis content for the vector route."""
    cfg = cfg or VectorSeriesConfig()
    frame = _make_frame(raster, panel, cfg, exclude or ())
    if frame.plot_width <= 0 or frame.plot_height <= 0:
        return VectorRouteDecision(False, "degenerate plot rectangle", 0.0, 0, 0)
    margin = frame.pt(cfg.plot_margin_pt)
    inner = [
        p
        for p in paths
        if _is_visible(p) and _overlaps(p.bbox, frame.rect, margin) and not any(_inside(p.bbox, box) for box in frame.exclude)
    ]
    scene = _build_scene(inner, frame)
    min_piece = cfg.route_min_piece_fraction * frame.plot_width
    length = 0.0
    count = 0
    for path in scene.curves:
        mask = (path.points[:, 0] >= frame.rect[0]) & (path.points[:, 0] <= frame.rect[2]) & (path.points[:, 1] >= frame.rect[1]) & (path.points[:, 1] <= frame.rect[3])
        points = path.points[mask]
        if points.shape[0] < 2:
            continue
        piece_length = float(np.hypot(*np.diff(points, axis=0).T).sum())
        if piece_length >= min_piece or path.n_points >= cfg.sparse_vertices:
            length += piece_length
            count += 1
    if len(scene.loose) >= cfg.dash_chain_min_pieces:  # many separate dashes also carry a curve
        length += sum(segment.length for segment in scene.loose)
        count += len(scene.loose)
    n_markers = len(scene.markers)
    if length >= cfg.route_min_stroke_fraction * frame.plot_width:
        return VectorRouteDecision(True, "stroke content inside the plot area", length, n_markers, count)
    if n_markers >= cfg.route_min_markers:
        return VectorRouteDecision(True, "marker paths inside the plot area", length, n_markers, count)
    return VectorRouteDecision(False, "too little stroke or marker content inside the plot area", length, n_markers, count)
