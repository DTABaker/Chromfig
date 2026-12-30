"""Quality-control overlays: recovered coordinates drawn over the source figure at native scale.

Everything is drawn on a transparent matplotlib canvas of exactly the raster's size and
then composited over the raster, so image pixels the overlay does not touch stay
identical to the figure crop and every drawn coordinate is in figure pixels. Sizes are
in points at the raster's DPI, so an overlay looks the same on the page at any resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from .models import Axis, FigureRaster, FigureResult, Panel, Series

__all__ = ["write_overlay"]

_PALETTE = ("#ff0000", "#00b050", "#0050ff", "#ff00ff", "#ff8000", "#00b8c8", "#a000ff", "#b89000", "#ff0080", "#006e6e")
_MIN_COLOUR_DISTANCE = 120.0  # palette colours closer than this to the traced ink would hide it
_AXIS_COLOUR = "#00d0ff"
_USED_TICK_COLOUR = "#0060ff"
_REJECTED_COLOUR = "#ff0000"
_PLOT_BOX_COLOUR = "#00c000"
_PANEL_BOX_COLOUR = "#ff9000"
_CURVE_WIDTH_PT = 0.4
_MARKER_SIZE_PT = 3.4
_LINE_WIDTH_PT = 0.45
_VALUE_FONT_PT = 3.6
_NOTE_FONT_PT = 3.8
_MIN_TICK_HALF_PX = 4.0
_COLUMN_GAP_PX = 1.5  # columns further apart than this in a column-traced curve are a real gap
# Point codes saying that the drawn path between the previous point and this one was left out
# (vector_series.POINT_FLAG_MEANINGS): the overlay must not join the two points.
GAP_BEFORE_CODES = frozenset({"gap_before_clipped", "gap_before_hidden"})
# Points that may belong to another curve of the same colour (raster_series): drawn so that a
# reviewer sees where the doubtful stretch starts.
IDENTITY_UNCERTAIN_CODE = "identity_uncertain"
_UNCERTAIN_DASH_COLOUR = "#ffffff"  # white dashes over the series colour: the stretch reads as a broken line
_NOTE_GAP_PX = 2.0  # clearance between the panel note and the plot frame (px)
_NOTE_INSIDE_ALPHA = 0.55  # opacity of the note background when it has to sit inside the plot (fraction)
# Ink-audit regions (audit.py), drawn dotted in colours outside the series palette and the axis colours
# (RGB distance to each of them at least 110): maroon = data that may be lost, brown = unexplained
# symbols, grey = points on text or a legend, dark purple = points with no ink above the audit's
# contrast threshold, black = error bars without a stroke, lime = a doubtful trace shape. The other
# region kinds (curve_remain, marker_remain, straight_remain, blob_remain) are diagnostics, not drawn.
AUDIT_COLOURS = {
    "missed_trace": "#800000", "missed_stretch": "#800000", "missed_mass": "#800000",
    "missed_markers": "#5a3200",
    "points_on_text": "#707070", "points_on_legend": "#707070",
    "points_off_ink": "#600060",
    "error_bar_no_stroke": "#000000",
    "zigzag": "#80ff00", "split": "#80ff00",
}


def write_overlay(result: FigureResult, raster: FigureRaster, path: Path) -> None:
    """Write the overlay of one figure as a PNG with exactly the raster's pixel size."""
    height, width = raster.rgb.shape[:2]
    figure = Figure(figsize=((width + 0.1) / raster.dpi, (height + 0.1) / raster.dpi), dpi=raster.dpi)
    figure.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.axis("off")
    for panel in result.panels:
        _draw_panel(ax, panel, result)
    _place_notes(ax, canvas, result, width, height)
    canvas.draw()
    layer = np.asarray(canvas.buffer_rgba(), dtype=float)[:height, :width]
    alpha = layer[..., 3:] / 255.0
    merged = layer[..., :3] * alpha + raster.rgb.astype(float) * (1.0 - alpha)
    Image.fromarray(np.rint(merged).astype(np.uint8)).save(path, format="PNG", dpi=(raster.dpi, raster.dpi))


def _draw_panel(ax: Axes, panel: Panel, result: FigureResult) -> None:
    for index, series in enumerate(panel.series):
        _draw_series(ax, series, index)
    x0, y0, x1, y1 = panel.bbox
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=_PANEL_BOX_COLOUR, linewidth=_LINE_WIDTH_PT, linestyle="--"))
    x0, y0, x1, y1 = panel.plot_rect
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=_PLOT_BOX_COLOUR, linewidth=_LINE_WIDTH_PT))
    for axis in panel.axes:
        _draw_axis(ax, axis)
    _draw_audit(ax, panel)


def _draw_audit(ax: Axes, panel: Panel) -> None:
    """Dotted outlines of the regions the ink audit flagged (a warning layer, not a validation)."""
    for region in (panel.audit or {}).get("regions", []):
        colour = AUDIT_COLOURS.get(region.get("kind"))
        if colour is None or not region.get("bbox"):
            continue
        x0, y0, x1, y1 = region["bbox"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=colour, linewidth=_LINE_WIDTH_PT * 1.5, linestyle=":"))


def _overlaps(a: tuple[float, float, float, float], b: Sequence[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _note_box(anchor: tuple[float, float], size: tuple[float, float]) -> tuple[float, float, float, float]:
    """The pixel box of a note whose top-left corner is ``anchor``."""
    return (anchor[0], anchor[1], anchor[0] + size[0], anchor[1] + size[1])


def _points_under(box: Sequence[float], panel: Panel) -> int:
    """How many traced points of a panel a box would hide."""
    total = 0
    for series in panel.series:
        u = np.asarray(series.u, dtype=float)
        v = np.asarray(series.v, dtype=float)
        total += int(np.count_nonzero((u >= box[0]) & (u <= box[2]) & (v >= box[1]) & (v <= box[3])))
    return total


def _note_anchor(
    panel: Panel, panels: Sequence[Panel], size: tuple[float, float], width: int, height: int, taken: Sequence[Sequence[float]]
) -> tuple[tuple[float, float], bool]:
    """Where the note of a panel goes (its top-left corner) and whether it lies inside the plot area.

    Rule: the note goes outside every plot area when the figure has room for it, above the
    plot frame (left- or right-aligned) or else to its right; only when none of these fits
    does it go inside the plot, in the corner that hides the fewest traced points.
    """
    w, h = size
    x0, y0, x1, y1 = panel.plot_rect
    gap = _NOTE_GAP_PX
    left = min(max(0.0, x0), max(0.0, width - 1 - w))  # left-aligned with the frame, kept inside the image
    for anchor in ((left, y0 - gap - h), (x1 + gap, y0)):
        box = _note_box(anchor, size)
        if box[0] < 0 or box[1] < 0 or box[2] > width - 1 or box[3] > height - 1:
            continue
        if any(_overlaps(box, other.plot_rect) for other in panels) or any(_overlaps(box, other) for other in taken):
            continue
        return anchor, False
    corners = [(x0 + gap, y0 + gap), (x1 - gap - w, y0 + gap), (x0 + gap, y1 - gap - h), (x1 - gap - w, y1 - gap - h)]
    best = min(range(len(corners)), key=lambda i: (_points_under(_note_box(corners[i], size), panel), i))
    return corners[best], True


def _place_notes(ax: Axes, canvas: FigureCanvasAgg, result: FigureResult, width: int, height: int) -> None:
    """Write the note of every panel where it hides the least of the plot (see ``_note_anchor``)."""
    renderer = canvas.get_renderer()
    taken: list[tuple[float, float, float, float]] = []
    for panel in result.panels:
        text = ax.text(
            0.0, 0.0, _panel_note(panel, result), fontsize=_NOTE_FONT_PT, color="#000000", ha="left", va="top",
            bbox={"facecolor": "#ffffcc", "alpha": 0.8, "edgecolor": "none", "pad": 1.0},
        )
        extent = text.get_window_extent(renderer)  # display pixels, which are raster pixels here
        pad = 2.0 * text.get_bbox_patch().get_boxstyle().pad * _NOTE_FONT_PT * ax.figure.dpi / 72.0 if text.get_bbox_patch() else 0.0
        size = (float(extent.width) + pad, float(extent.height) + pad)
        (u, v), inside = _note_anchor(panel, result.panels, size, width, height, taken)
        text.set_position((u + pad / 2.0, v + pad / 2.0))
        if inside:
            text.get_bbox_patch().set_alpha(_NOTE_INSIDE_ALPHA)
        taken.append(_note_box((u, v), size))


def _strong_colour(series: Series, index: int) -> str:
    """A palette colour that stands out against the colour of the traced ink."""
    if series.color_rgb is None:
        return _PALETTE[index % len(_PALETTE)]
    ink = np.array(series.color_rgb, dtype=float)
    for offset in range(len(_PALETTE)):
        colour = _PALETTE[(index + offset) % len(_PALETTE)]
        rgb = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
        if float(np.linalg.norm(rgb - ink)) >= _MIN_COLOUR_DISTANCE:
            return colour
    return _PALETTE[index % len(_PALETTE)]


def _point_has(series: Series, codes: frozenset[str]) -> np.ndarray:
    """Boolean per point: its point flags contain one of ``codes``."""
    n = int(np.asarray(series.u).size)
    if series.point_flags is None or len(series.point_flags) != n:
        return np.zeros(n, dtype=bool)
    return np.array([bool(codes.intersection(c.split(";"))) for c in series.point_flags], dtype=bool)


def _gap_index(series: Series) -> np.ndarray:
    """Positions before which the curve must not be joined (for ``np.insert``).

    A gap is a jump of more than ``_COLUMN_GAP_PX`` columns in a column-traced curve, or a
    point whose flags say the path before it was left out (``GAP_BEFORE_CODES``).
    """
    u = np.asarray(series.u, dtype=float)
    if u.size < 2:
        return np.array([], dtype=int)
    breaks = np.zeros(u.size, dtype=bool)
    breaks[1:] = _point_has(series, GAP_BEFORE_CODES)[1:]
    if series.sampling.get("method") == "column_centroid":
        breaks[1:] |= np.abs(np.diff(u)) > _COLUMN_GAP_PX
    return np.flatnonzero(breaks)


def _with_gaps(series: Series) -> tuple[np.ndarray, np.ndarray]:
    """Curve vertices with NaN at gaps, so that nothing is drawn across a gap in the trace."""
    u = np.asarray(series.u, dtype=float)
    v = np.asarray(series.v, dtype=float)
    index = _gap_index(series)
    return np.insert(u, index, np.nan), np.insert(v, index, np.nan)


def _uncertain_stretches(series: Series) -> tuple[np.ndarray, np.ndarray]:
    """The curve with gaps broken and every point that is not identity_uncertain set to NaN."""
    keep = _point_has(series, frozenset({IDENTITY_UNCERTAIN_CODE}))
    u = np.where(keep, np.asarray(series.u, dtype=float), np.nan)
    v = np.where(keep, np.asarray(series.v, dtype=float), np.nan)
    index = _gap_index(series)
    return np.insert(u, index, np.nan), np.insert(v, index, np.nan)


def _draw_series(ax: Axes, series: Series, index: int) -> None:
    colour = _strong_colour(series, index)
    if series.u.size == 0:
        return
    uncertain = _point_has(series, frozenset({IDENTITY_UNCERTAIN_CODE}))
    if series.series_type == "measured_marker":
        sure = ~uncertain
        ax.plot(
            series.u[sure], series.v[sure], linestyle="none", marker="o", markersize=_MARKER_SIZE_PT,
            markerfacecolor="none", markeredgecolor=colour, markeredgewidth=_LINE_WIDTH_PT,
        )
        if uncertain.any():  # squares instead of circles: these symbols may belong to another series
            ax.plot(
                series.u[uncertain], series.v[uncertain], linestyle="none", marker="s", markersize=_MARKER_SIZE_PT,
                markerfacecolor="none", markeredgecolor=colour, markeredgewidth=_LINE_WIDTH_PT,
            )
    else:
        u, v = _with_gaps(series)
        ax.plot(u, v, linestyle="-", color=colour, linewidth=_CURVE_WIDTH_PT)
        if uncertain.any():  # white dashes over the line: the stretch whose curve identity is uncertain
            du, dv = _uncertain_stretches(series)
            ax.plot(du, dv, linestyle=(0, (1.0, 1.0)), color=_UNCERTAIN_DASH_COLOUR, linewidth=_CURVE_WIDTH_PT)
    if uncertain.any():  # a '?' where each uncertain stretch starts
        starts = np.flatnonzero(uncertain & ~np.concatenate(([False], uncertain[:-1])))
        for i in starts:
            ax.text(float(series.u[i]), float(series.v[i]), "?", fontsize=_VALUE_FONT_PT, color=colour, ha="center", va="bottom")
    _draw_error_bars(ax, series, colour)
    ax.text(float(series.u[-1]), float(series.v[-1]), f" {series.series_id}", fontsize=_VALUE_FONT_PT, color=colour, ha="left", va="center")


def _draw_error_bars(ax: Axes, series: Series, colour: str) -> None:
    n = series.u.size
    if series.err_v_low is not None or series.err_v_high is not None:
        down = np.nan_to_num(series.err_v_low if series.err_v_low is not None else np.zeros(n))
        up = np.nan_to_num(series.err_v_high if series.err_v_high is not None else np.zeros(n))
        ax.vlines(series.u, series.v - up, series.v + down, colors=colour, linewidth=_CURVE_WIDTH_PT)
    if series.err_u_low is not None or series.err_u_high is not None:
        left = np.nan_to_num(series.err_u_low if series.err_u_low is not None else np.zeros(n))
        right = np.nan_to_num(series.err_u_high if series.err_u_high is not None else np.zeros(n))
        ax.hlines(series.v, series.u - left, series.u + right, colors=colour, linewidth=_CURVE_WIDTH_PT)


def _draw_axis(ax: Axes, axis: Axis) -> None:
    across = np.array([axis.line_pos, axis.line_pos], dtype=float)
    along = np.array([axis.line_start, axis.line_end], dtype=float)
    if axis.orientation == "x":
        ax.plot(along, across, color=_AXIS_COLOUR, linewidth=_LINE_WIDTH_PT)
    else:
        ax.plot(across, along, color=_AXIS_COLOUR, linewidth=_LINE_WIDTH_PT)
    for tick in axis.ticks:
        half = max(tick.length_px, _MIN_TICK_HALF_PX)
        rejected = tick.value is not None and not tick.used_in_fit
        colour = _REJECTED_COLOUR if rejected else _USED_TICK_COLOUR if tick.used_in_fit else _AXIS_COLOUR
        if axis.orientation == "x":
            ax.vlines(tick.pos, axis.line_pos - half, axis.line_pos + half, colors=colour, linewidth=_LINE_WIDTH_PT)
        else:
            ax.hlines(tick.pos, axis.line_pos - half, axis.line_pos + half, colors=colour, linewidth=_LINE_WIDTH_PT)
        if tick.value is not None:
            _draw_tick_value(ax, axis, tick.pos, f"{tick.value:g}", colour)


def _draw_tick_value(ax: Axes, axis: Axis, position: float, text: str, colour: str) -> None:
    """Write a tick value on the plot side of the axis, clear of the printed label."""
    placement = {
        "bottom": ((0.0, 3.0), "center", "bottom"),
        "top": ((0.0, -3.0), "center", "top"),
        "left": ((3.0, 0.0), "left", "center"),
        "right": ((-3.0, 0.0), "right", "center"),
    }
    offset, ha, va = placement[axis.side]
    anchor = (position, axis.line_pos) if axis.orientation == "x" else (axis.line_pos, position)
    ax.annotate(text, xy=anchor, xytext=offset, textcoords="offset points", fontsize=_VALUE_FONT_PT, color=colour, ha=ha, va=va)


def _axis_note(axis: Axis) -> str:
    """One line stating the scale and calibration residual of an axis."""
    name = f"{axis.orientation}{'' if axis.role == 'primary' else ' ' + axis.role}"
    calibration = axis.calibration
    if calibration is None:
        return f"{name}: no calibration"
    return (
        f"{name}: {calibration.scale}, ticks {calibration.n_ticks_used} used/{calibration.n_ticks_rejected} rej, "
        f"rms {calibration.rms_px:.2f} max {calibration.max_abs_px:.2f} px ({calibration.method})"
    )


def _panel_note(panel: Panel, result: FigureResult) -> str:
    kind = panel.classification.label if panel.classification is not None else "unclassified"
    lines = [f"{panel.panel_id}: {kind} | figure {result.status}{' | review' if result.review_recommended else ''}"]
    lines.extend(_axis_note(axis) for axis in panel.axes)
    if panel.axis("y") is None or panel.axis("y").calibration is None:
        lines.append("y plotted as a fraction of the plot height" if panel.series else "y: no scale")
    if any(_point_has(series, frozenset({IDENTITY_UNCERTAIN_CODE})).any() for series in panel.series):
        lines.append("? / white-dashed line / squares: curve identity uncertain")
    audit = panel.audit or {}
    if "error" in audit:
        lines.append("audit: failed (not checked)")
    else:
        n_flags = int((audit.get("metrics") or {}).get("n_flags") or 0)
        if n_flags:
            lines.append(f"audit: {n_flags} flag{'s' if n_flags != 1 else ''} (dotted boxes)")
    return "\n".join(lines)
