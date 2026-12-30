"""Independent self-check of the exported series against the ink of the figure.

The audit runs after series extraction and does not trust it. It looks at the
raster of the figure and at the exported pixel coordinates of every series and
asks six questions:

1. Unexplained ink: is there ink inside the plot area that no exported series,
   axis, tick, frame, grid line, known text or legend explains? Remains are
   sorted into curve-like (long thin), marker-like (compact blobs of a repeated
   size) and text-like (rows of glyph-sized components); only curve-like and
   marker-like remains can raise a flag, so unread annotations do not.
2. Points off ink: exported points with no ink of the series colour nearby.
3. Points on text or legend: points inside the legend box, on a legend key or
   legend text, inside a text token box, or on glyph-like ink in a text row.
4. Shapes that are not data: series lying along the plot frame, series that are
   straight rules across the plot, curves that run around closed outlines, and
   two series that occupy the same ink.
5. Counts: data series against legend entries, and marker series against the
   like symbols left unexplained in the plot.
6. Error bars: exported error extents where no stroke exists at the marker.

The audit is deterministic, uses no model and no network, and never changes the
panel or its series: it only measures and returns flags. ``attach_audit`` is the
one function that touches a panel, and it only appends flags.

All geometry is in figure pixels (``u`` column, ``v`` row, integer coordinates
are pixel centres), as in :mod:`chromfig.models`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .flags import make_flag
from .models import Panel, QualityFlag, Series, TextToken

BBox = tuple[float, float, float, float]

CURVE_TYPES = ("continuous_curve", "fitted_line", "connecting_line", "other_line")
DATA_TYPES = ("continuous_curve", "measured_marker")  # the types a legend entry normally names


@dataclass
class AuditConfig:
    """Thresholds of the audit. Units are given for each value."""

    # --- ink -----------------------------------------------------------------------
    ink_contrast: float = 80.0  # grey levels (0-255): largest channel difference from the background for a pixel to be ink
    color_match: float = 100.0  # grey levels: Euclidean RGB distance within which ink has the colour of a chromatic series
    chroma_min: float = 60.0  # grey levels: max-min channel spread above which a colour counts as chromatic
    achromatic_ink_chroma: float = 90.0  # grey levels: largest spread of ink that can belong to a black or grey series
    region_pad_px: float = 4.0  # px: margin around plot_rect that is read
    # --- what is not data ----------------------------------------------------------
    frame_margin_px: float = 2.5  # px: kept clear inside plot_rect beyond half the axis thickness
    tick_pad_px: float = 2.0  # px: padding around each tick mark
    tick_len_frac: float = 0.03  # fraction of the plot span across the axis: tick length assumed when none was measured
    rule_fill: float = 0.5  # fraction of the interior width (height) a row (column) must be ink to be a grid line or rule
    text_pad_px: float = 2.0  # px: padding around text tokens, legend box and legend entries
    legend_pad_text: float = 0.6  # fraction of the text height: padding around the legend box (its frame) when masking it
    edge_stub_factor: float = 1.6  # multiple of the tick length: remains touching the frame and this short are frame residue
    # --- explanation by the exported series -----------------------------------------
    explain_tol_px: float = 3.0  # px: tolerance beyond half the stroke width or the marker radius
    default_stroke_px: float = 2.0  # px: stroke width assumed when a series has none
    default_marker_px: float = 8.0  # px: marker diameter assumed when a marker series has none
    join_raster_px: float = 14.0  # px: largest gap between consecutive raster curve points that is drawn as a line
    join_raster_strokes: float = 5.0  # multiple of the stroke width that may also be joined (thick strokes)
    join_vector_frac: float = 0.25  # fraction of the plot diagonal: largest gap joined in a vector series
    # --- remains -------------------------------------------------------------------
    min_remain_px: int = 6  # px (area): smaller unexplained components are noise
    edge_grow_strokes: float = 1.0  # multiple of the median stroke: ink this close to explained ink is explained too
    close_gap_strokes: float = 2.0  # multiple of the median stroke: gap closed when grouping remains (dashes)
    close_gap_min_px: float = 3.0  # px: smallest closing gap
    glyph_h_min: float = 0.35  # fraction of the text height: smallest glyph height
    glyph_h_max: float = 1.6  # fraction of the text height: largest glyph height
    glyph_w_max: float = 2.2  # fraction of the text height: widest single glyph
    row_dy: float = 0.4  # fraction of the text height: largest centre offset of glyphs in one row
    row_gap: float = 0.7  # fraction of the text height: largest horizontal gap between glyphs in one row
    default_text_frac: float = 0.02  # fraction of the larger figure dimension: text height when no token is known
    curve_thin_strokes: float = 3.5  # multiple of the median stroke (+2 px): largest mean thickness of a curve-like remain
    straight_strokes: float = 2.0  # multiple of the median stroke (+3 px): width of an axis-parallel straight remain
    straight_share: float = 0.8  # fraction of a remain's pixels inside one row or column band of the straight width (arrows, rules)
    trace_min_px: float = 60.0  # px: shortest curve-like remain that is flagged
    trace_min_frac: float = 0.15  # fraction of the plot span along the remain: shortest curve-like remain that is flagged
    mass_min_area_frac: float = 0.03  # fraction of the plot area: least bounding-box area of one unexplained dense ink mass that is flagged
    mass_min_side_frac: float = 0.10  # fraction of the plot width and of the plot height: least extent of that mass in both directions
    mass_min_blob_frac: float = 0.30  # fraction of candidate ink: least share of unexplained dense ink in the panel for the flag
    stretch_touch_px: float = 6.0  # px: a remain ending this close to an end of a series is a missed stretch of it
    alongside_strokes: float = 2.0  # multiple of the median stroke: remains whose median distance to explained ink is smaller are trace edges
    stretch_min_run: int = 5  # count: least points of a run whose end can start a missed stretch
    marker_size_tol: float = 0.3  # fraction: relative size difference of blobs counted as one repeated marker size
    marker_min_px: float = 6.0  # px: smallest marker-like blob size
    marker_min_text: float = 0.3  # fraction of the text height: smallest marker-like blob size (dots of dotted lines are smaller)
    marker_aspect_max: float = 1.4  # ratio: largest bbox aspect ratio of a marker-like blob
    marker_fill_min: float = 0.25  # fraction of the bbox: least ink of a marker-like blob
    marker_elongation_max: float = 1.8  # ratio of the principal axes: largest elongation of a marker-like blob (dashes are elongated)
    markers_min_group: int = 3  # count: like blobs needed to flag missed markers
    # --- points off ink -------------------------------------------------------------
    off_ink_frac_curve: float = 0.25  # fraction of a curve's points off ink that flags it
    off_ink_min_curve: int = 10  # count: least off-ink points that flag a curve
    off_ink_frac_marker: float = 0.25  # fraction of a marker series' points off ink that flags it
    off_ink_min_marker: int = 2  # count: least off-ink markers that flag a marker series
    foreign_frac: float = 0.6  # fraction of a chromatic series' points without ink of its own colour (but other ink) that flags it
    # --- points on text or legend ---------------------------------------------------
    on_text_min_marker: int = 1  # count: markers on a legend key, in a token box or on glyph ink that flag the series
    on_text_min_curve: int = 5  # count: curve points on text that flag the series
    token_shrink_px: float = 1.0  # px: token boxes are shrunk by this before testing points (loose OCR boxes)
    token_min_conf: float = 80.0  # OCR confidence (0-100): weaker OCR tokens are not trusted inside the plot area
    text_comp_max: float = 3.0  # fraction of the text height: largest ink component a curve point in a token box may sit on to count as on text
    token_two_char_conf: float = 90.0  # OCR confidence: least confidence of a two-character OCR token to be trusted
    token_min_chars: int = 3  # count: OCR tokens with fewer letters or digits are not trusted (markers are read as 'A', 'x', 'o')
    row_free_frac: float = 0.5  # fraction of a glyph row's components that must carry no exported marker for the row to count as text
    row_free_min: int = 2  # count: least components of such a row that carry no exported marker
    legend_text_gap: float = 2.5  # fraction of the text height: largest gap between a symbol and the label right of it in a legend
    legend_row_sep: float = 0.8  # fraction of the text height: least vertical spacing of legend rows
    legend_like_min: int = 2  # count: least symbol-and-label rows stacked in one column that make a legend
    glyph_series_share: float = 0.8  # fraction of a curve's points on one letter-sized blob that marks it as a traced letter
    row_height_lo: float = 0.6  # ratio to the median height of the free letters of a row: shortest component taken as a letter
    row_height_hi: float = 1.33  # ratio: tallest component taken as a letter
    # --- shapes that are not data ---------------------------------------------------
    frame_tol_px: float = 4.0  # px (+ half stroke): distance from the frame that counts as lying on it
    flat_strokes: float = 1.5  # multiple of the stroke width (+1 px): largest spread (5th-95th percentile) of a straight series
    flat_min_px: float = 3.0  # px: the spread allowed is at least this
    flat_plot_frac: float = 0.01  # fraction of the plot height (at least 1.5 px): the spread allowed is at most this
    flat_share: float = 0.6  # fraction of the points within the flat tolerance of the median for a series to count as straight
    flat_tick_factor: float = 1.2  # multiple of the tick length: largest excursion (99th percentile) of a straight series
    flat_bump_frac: float = 0.02  # fraction of the plot height: the excursion allowed is at most this
    frame_span_frac: float = 0.5  # fraction of the plot span: least length of a series lying on the frame
    rule_span_frac_colour: float = 0.85  # fraction of the plot span: the same for a series of a chromatic colour
    rule_span_frac: float = 0.3  # fraction of the plot span: least length of an entirely flat series that is flagged as a rule or bare baseline
    straight_min_points: int = 15  # count: least points of a continuous curve tested for straightness
    straight_resid_min_px: float = 1.5  # px: residual (95th percentile) from a straight line allowed at least
    straight_resid_strokes: float = 0.75  # multiple of the stroke width: residual allowed when larger
    straight_min_frac: float = 0.08  # fraction of the plot diagonal: shortest straight segment flagged
    straight_angle_min: float = 10.0  # degrees from the horizontal and from the vertical: only oblique segments are tested (flat traces are common)
    loop_ratio: float = 1.5  # ratio: path length along u over the u span that marks a curve running round outlines
    zigzag_px: float = 4.0  # px (or 2 strokes if larger): least size of both steps of a v spike (up then down between neighbouring points)
    zigzag_min: int = 6  # count: least v spikes that flag a curve
    zigzag_density: float = 0.04  # spikes per point: least density that flags a curve
    loop_reversals: int = 6  # count: least direction reversals of u (each larger than 1 px) of such a curve
    duplicate_frac: float = 0.9  # fraction of the shorter series' points on the other series' ink
    duplicate_min_points: int = 10  # count: least points of the shorter series compared
    split_color: float = 60.0  # grey levels: largest RGB distance of two series taken as the same colour
    split_overlap: float = 0.1  # fraction of the shorter x span: largest x overlap of two pieces of one split trace
    split_gap_strokes: float = 2.0  # multiple of the stroke (+ tolerance): largest gap between the meeting ends
    # --- counts ---------------------------------------------------------------------
    legend_key_max_h: float = 1.2  # fraction of the text height: tallest legend key counted as an entry (check 5) or tested for points on it (check 3)
    connector_ink_frac: float = 0.45  # fraction of a segment between two markers that must be ink of the series colour to be a drawn connector (dashed connectors are about half ink)
    merged_area_tol: float = 0.3  # fraction: tolerance of a blob's area against a whole number of single-marker areas
    marker_count_ratio: float = 0.8  # fraction: exported markers below this share of (exported + like unexplained symbols) flag the series
    count_min_like: int = 2  # count: least like unexplained symbols (same colour and size, or merged blobs of them) that flag a marker series
    # --- error bars -----------------------------------------------------------------
    bar_min_px: float = 3.0  # px beyond the marker radius: shorter bars are not tested
    bar_ink_frac: float = 0.5  # fraction of samples along a bar that must be ink
    bar_flag_min: int = 2  # count: bars without a stroke that flag the series
    bar_flag_frac: float = 0.3  # fraction of tested bars without a stroke that flags the series
    # --- output ---------------------------------------------------------------------
    max_regions: int = 12  # count: boxes of the largest remains kept per class


@dataclass
class PanelAudit:
    """Result of the audit of one panel."""

    panel_id: str
    metrics: dict[str, Any] = field(default_factory=dict)
    panel_flags: list[QualityFlag] = field(default_factory=list)
    series_flags: dict[str, list[QualityFlag]] = field(default_factory=dict)
    regions: list[dict[str, Any]] = field(default_factory=list)  # {"kind", "bbox" (figure px), "code"?, "series_id"?}

    @property
    def flags(self) -> list[QualityFlag]:
        return list(self.panel_flags) + [f for flags in self.series_flags.values() for f in flags]

    def to_dict(self) -> dict[str, Any]:
        return _plain(
            {
                "panel_id": self.panel_id,
                "metrics": self.metrics,
                "panel_flags": [asdict(f) for f in self.panel_flags],
                "series_flags": {k: [asdict(f) for f in v] for k, v in self.series_flags.items()},
                "regions": self.regions,
            }
        )


def _plain(value: Any) -> Any:
    """JSON-safe copy: numpy scalars and arrays to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _r(value: float, nd: int = 1) -> float:
    return round(float(value), nd)


def _box(b: Sequence[float]) -> list[float]:
    return [_r(b[0]), _r(b[1]), _r(b[2]), _r(b[3])]


# ---------------------------------------------------------------------------------------
# Context: the region read, its ink and what is not data
# ---------------------------------------------------------------------------------------


@dataclass
class _Ctx:
    x0: int
    y0: int
    h: int
    w: int
    crop: np.ndarray  # h x w x 3 int16
    bg: np.ndarray
    ink: np.ndarray  # bool
    chroma: np.ndarray  # int16
    interior: np.ndarray  # bool: inside the plot area, clear of the frame
    interior_box: tuple[int, int, int, int]  # local r0, r1, c0, c1 (exclusive ends)
    not_data: np.ndarray  # bool: axis, ticks, rules, text, legend, excluded boxes
    text_mask: np.ndarray  # bool: token boxes and legend
    text_h: float
    stroke: float
    tick_len: float
    plot: BBox


def _local_box(ctx_x0: int, ctx_y0: int, h: int, w: int, b: Sequence[float], pad: float) -> Optional[tuple[int, int, int, int]]:
    r0 = int(math.floor(b[1] - pad)) - ctx_y0
    r1 = int(math.ceil(b[3] + pad)) - ctx_y0 + 1
    c0 = int(math.floor(b[0] - pad)) - ctx_x0
    c1 = int(math.ceil(b[2] + pad)) - ctx_x0 + 1
    r0, c0 = max(r0, 0), max(c0, 0)
    r1, c1 = min(r1, h), min(c1, w)
    if r1 <= r0 or c1 <= c0:
        return None
    return r0, r1, c0, c1


def _series_stroke(s: Series, cfg: AuditConfig) -> float:
    for value in (s.stroke_width_px, s.sampling.get("stroke_width_px") if isinstance(s.sampling, dict) else None):
        try:
            if value is not None and math.isfinite(float(value)) and float(value) > 0:
                return float(value)
        except (TypeError, ValueError):
            pass
    return cfg.default_stroke_px


def _marker_size(s: Series, cfg: AuditConfig) -> float:
    samp = s.sampling if isinstance(s.sampling, dict) else {}
    for key in ("marker_diameter_px", "marker_size_px"):
        value = samp.get(key)
        try:
            if value is not None and math.isfinite(float(value)) and float(value) > 0:
                return float(value)
        except (TypeError, ValueError):
            pass
    return cfg.default_marker_px


def _trusted_token(t: TextToken, cfg: AuditConfig) -> bool:
    """PDF text is trusted; OCR text only when it is confident and longer than a marker misread as a letter."""
    if t.source == "pdf_text":
        return True
    n_alnum = sum(ch.isalnum() for ch in (t.text or ""))
    conf = float(t.conf or 0.0)
    if n_alnum >= cfg.token_min_chars:
        return conf >= cfg.token_min_conf
    # two characters ('48', '77') only when OCR is very sure and a digit is present: markers are misread as
    # 'KK', 'xX' at lower confidence, and overlapping triangles and crosses as 'AL', 'AX', 'ox' at conf 92-93
    text = t.text or ""
    return n_alnum == 2 and any(ch.isdigit() for ch in text) and conf >= cfg.token_two_char_conf


def _text_height(tokens: Sequence[TextToken], panel: Panel, shape: tuple[int, int], cfg: AuditConfig) -> float:
    bx = panel.bbox if panel.bbox and panel.bbox[2] > panel.bbox[0] else panel.plot_rect
    heights = []
    for t in tokens:
        b = t.bbox
        if t.rotation not in (0, None):
            continue
        if b[2] < bx[0] - 50 or b[0] > bx[2] + 50 or b[3] < bx[1] - 50 or b[1] > bx[3] + 50:
            continue
        hh = b[3] - b[1]
        if hh > 2:
            heights.append(hh)
    if heights:
        return float(np.median(heights))
    return float(np.clip(cfg.default_text_frac * max(shape), 8.0, 60.0))


def _build_ctx(rgb: np.ndarray, panel: Panel, tokens: Sequence[TextToken], exclude: Sequence[BBox], cfg: AuditConfig) -> Optional[_Ctx]:
    H, W = rgb.shape[:2]
    px0, py0, px1, py1 = (float(v) for v in panel.plot_rect)
    if not (px1 - px0 > 4 and py1 - py0 > 4):
        return None
    pad = cfg.region_pad_px
    x0 = max(int(math.floor(px0 - pad)), 0)
    y0 = max(int(math.floor(py0 - pad)), 0)
    x1 = min(int(math.ceil(px1 + pad)) + 1, W)
    y1 = min(int(math.ceil(py1 + pad)) + 1, H)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    crop = rgb[y0:y1, x0:x1, :3].astype(np.int16)
    h, w = crop.shape[:2]
    bg = np.median(crop[::3, ::3].reshape(-1, 3), axis=0)  # background colour, from a subsample
    ink = np.abs(crop - bg[None, None, :]).max(axis=2) >= cfg.ink_contrast
    chroma = (crop.max(axis=2) - crop.min(axis=2)).astype(np.int16)

    thick = max([float(ax.thickness or 1.0) for ax in panel.axes] or [1.0])
    m = 0.5 * thick + cfg.frame_margin_px
    r0 = max(int(math.ceil(py0 + m)) - y0, 0)
    r1 = min(int(math.floor(py1 - m)) - y0 + 1, h)
    c0 = max(int(math.ceil(px0 + m)) - x0, 0)
    c1 = min(int(math.floor(px1 - m)) - x0 + 1, w)
    interior = np.zeros((h, w), bool)
    if r1 > r0 and c1 > c0:
        interior[r0:r1, c0:c1] = True
    else:
        r0, r1, c0, c1 = 0, h, 0, w

    not_data = np.zeros((h, w), bool)
    # axis lines and ticks (also mirrored on the opposite side of the frame)
    tick_lens = []
    for ax in panel.axes:
        half = 0.5 * float(ax.thickness or 1.0) + cfg.tick_pad_px
        span_across = (py1 - py0) if ax.orientation == "x" else (px1 - px0)
        lens = [float(t.length_px) for t in ax.ticks if t.length_px and t.length_px > 0]
        tlen = max(max(lens) if lens else 0.0, cfg.tick_len_frac * span_across)
        tick_lens.append(tlen)
        reach = tlen + cfg.tick_pad_px + half
        if ax.orientation == "x":
            lines = {float(ax.line_pos), py0, py1}
            for lp in lines:
                b = _local_box(x0, y0, h, w, (ax.line_start, lp - half, ax.line_end, lp + half), 0)
                if b and abs(lp - float(ax.line_pos)) < 0.5:
                    not_data[b[0] : b[1], b[2] : b[3]] = True
                for t in ax.ticks:
                    b = _local_box(x0, y0, h, w, (t.pos - half, lp - reach, t.pos + half, lp + reach), 0)
                    if b:
                        not_data[b[0] : b[1], b[2] : b[3]] = True
        else:
            lines = {float(ax.line_pos), px0, px1}
            for lp in lines:
                b = _local_box(x0, y0, h, w, (lp - half, ax.line_start, lp + half, ax.line_end), 0)
                if b and abs(lp - float(ax.line_pos)) < 0.5:
                    not_data[b[0] : b[1], b[2] : b[3]] = True
                for t in ax.ticks:
                    b = _local_box(x0, y0, h, w, (lp - reach, t.pos - half, lp + reach, t.pos + half), 0)
                    if b:
                        not_data[b[0] : b[1], b[2] : b[3]] = True
    tick_len = float(np.median(tick_lens)) if tick_lens else cfg.tick_len_frac * min(px1 - px0, py1 - py0)

    # grid lines and rules: rows / columns of the interior that are mostly ink
    sub = ink[r0:r1, c0:c1]
    if sub.size:
        row_fill = sub.mean(axis=1)
        col_fill = sub.mean(axis=0)
        for r in np.flatnonzero(row_fill >= cfg.rule_fill):
            not_data[max(r0 + r - 1, 0) : r0 + r + 2, c0:c1] = True
        for c in np.flatnonzero(col_fill >= cfg.rule_fill):
            not_data[r0:r1, max(c0 + c - 1, 0) : c0 + c + 2] = True

    text_mask = np.zeros((h, w), bool)
    for t in tokens:
        b = _local_box(x0, y0, h, w, t.bbox, cfg.text_pad_px)
        if b:
            text_mask[b[0] : b[1], b[2] : b[3]] = True
    text_h = _text_height(tokens, panel, rgb.shape[:2], cfg)
    if panel.legend_bbox:
        # legends are often framed a little outside the detected box
        b = _local_box(x0, y0, h, w, panel.legend_bbox, max(cfg.text_pad_px, cfg.legend_pad_text * text_h))
        if b:
            text_mask[b[0] : b[1], b[2] : b[3]] = True
    for entry in panel.legend_entries or []:
        for key in ("text_bbox", "key_bbox"):
            bb = entry.get(key) if isinstance(entry, dict) else None
            if bb:
                b = _local_box(x0, y0, h, w, bb, cfg.text_pad_px)
                if b:
                    text_mask[b[0] : b[1], b[2] : b[3]] = True
    for bb in exclude or ():
        b = _local_box(x0, y0, h, w, bb, cfg.text_pad_px)
        if b:
            not_data[b[0] : b[1], b[2] : b[3]] = True
    not_data |= text_mask

    strokes = [_series_stroke(s, cfg) for s in panel.series if s.series_type in CURVE_TYPES]
    stroke = float(np.median(strokes)) if strokes else cfg.default_stroke_px
    return _Ctx(
        x0=x0, y0=y0, h=h, w=w, crop=crop, bg=bg, ink=ink, chroma=chroma, interior=interior,
        interior_box=(r0, r1, c0, c1), not_data=not_data, text_mask=text_mask,
        text_h=text_h, stroke=stroke, tick_len=tick_len,
        plot=(px0, py0, px1, py1),
    )


def _colour_mask(ctx: _Ctx, color: Optional[Sequence[int]], cfg: AuditConfig) -> np.ndarray:
    """Ink that could belong to a series of this colour (any ink when the colour is unknown)."""
    if color is None:
        return ctx.ink
    c = np.asarray(color, dtype=np.int16)[:3]
    idx = np.flatnonzero(ctx.ink)
    px = ctx.crop.reshape(-1, 3)[idx]
    if int(c.max() - c.min()) >= cfg.chroma_min:
        keep = ((px - c[None, :]).astype(np.float32) ** 2).sum(axis=1) <= cfg.color_match ** 2
    else:
        keep = ctx.chroma.reshape(-1)[idx] <= cfg.achromatic_ink_chroma
    out = np.zeros(ctx.ink.size, bool)
    out[idx[keep]] = True
    return out.reshape(ctx.ink.shape)


def _any_near(mask: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: float) -> np.ndarray:
    """True where ``mask`` has a set pixel within the disc of ``radius`` px around (row, col)."""
    h, w = mask.shape
    r = max(int(math.floor(radius)), 0)
    dr, dc = np.mgrid[-r : r + 1, -r : r + 1]
    keep = dr * dr + dc * dc <= radius * radius + 1e-9
    dr, dc = dr[keep], dc[keep]
    hit = np.zeros(rows.size, bool)
    for start in range(0, rows.size, 4096):
        rr = rows[start : start + 4096, None] + dr[None, :]
        cc = cols[start : start + 4096, None] + dc[None, :]
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        vals = np.zeros(rr.shape, bool)
        vals[ok] = mask[rr[ok], cc[ok]]
        hit[start : start + 4096] = vals.any(axis=1)
    return hit


# ---------------------------------------------------------------------------------------
# Series geometry
# ---------------------------------------------------------------------------------------


@dataclass
class _Geo:
    sid: str
    stype: str
    u: np.ndarray  # local columns
    v: np.ndarray  # local rows
    ok: np.ndarray  # finite points
    radius: float  # px: explanation radius around a point
    stroke: float
    marker: float
    explained: np.ndarray  # bool mask of ink this series explains
    tight: np.ndarray  # bool mask of the series' own trace (for duplicates)
    ends: list = field(default_factory=list)  # local (u, v, step) of the ends of each drawn run of a curve
    connectors: int = 0  # count of inked lines found between neighbouring markers


def _segments(u: np.ndarray, v: np.ndarray, max_gap: float) -> list[list[tuple[float, float]]]:
    """Polylines through consecutive points closer than ``max_gap``."""
    runs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for i in range(len(u)):
        p = (float(u[i]), float(v[i]))
        if cur and math.hypot(p[0] - cur[-1][0], p[1] - cur[-1][1]) > max_gap:
            runs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        runs.append(cur)
    return runs


def _draw(h: int, w: int, polylines: list[list[tuple[float, float]]], width: float, discs: Sequence[tuple[float, float]], radius: float) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    lw = max(int(round(width)), 1)
    for line in polylines:
        if len(line) >= 2:
            d.line(line, fill=255, width=lw)
    for (cu, cv) in discs:
        d.ellipse((cu - radius, cv - radius, cu + radius, cv + radius), fill=255)
    return np.asarray(img) > 0


def _geometry(ctx: _Ctx, s: Series, cfg: AuditConfig) -> _Geo:
    u = np.asarray(s.u, dtype=float) - ctx.x0
    v = np.asarray(s.v, dtype=float) - ctx.y0
    ok = np.isfinite(u) & np.isfinite(v)
    stroke = _series_stroke(s, cfg)
    marker = _marker_size(s, cfg) if s.series_type == "measured_marker" else 0.0
    uu, vv = u[ok], v[ok]
    polys: list[list[tuple[float, float]]] = []
    tight_polys: list[list[tuple[float, float]]] = []
    if s.series_type == "measured_marker":
        radius = 0.5 * marker + cfg.explain_tol_px
        discs = list(zip(uu.tolist(), vv.tolist()))
        line_r = 0.5 * stroke + cfg.explain_tol_px
        if (s.sampling or {}).get("connected_by_line") and len(uu) >= 2:
            polys = [list(zip(uu.tolist(), vv.tolist()))]
            order = np.argsort(uu, kind="stable")
            polys.append(list(zip(uu[order].tolist(), vv[order].tolist())))
        explained = _draw(ctx.h, ctx.w, polys, 2 * line_r, discs, radius)
        tight = _draw(ctx.h, ctx.w, [], 1, discs, 0.5 * marker + 1.0)
    else:
        radius = 0.5 * stroke + cfg.explain_tol_px
        if s.extraction == "vector":
            pr = ctx.plot
            gap = cfg.join_vector_frac * math.hypot(pr[2] - pr[0], pr[3] - pr[1])
        else:
            gap = max(cfg.join_raster_px, cfg.join_raster_strokes * stroke)
        polys = _segments(uu, vv, gap)
        # wide lines cover the points of dense runs; discs at run ends, at isolated points and every 6th point (joints)
        discs = [p for line in polys for p in (line if len(line) <= 2 else [line[0], line[-1]] + line[::6])]
        explained = _draw(ctx.h, ctx.w, polys, 2 * radius, discs, radius)
        tight = _draw(ctx.h, ctx.w, polys, stroke + 3.0, discs, 0.5 * stroke + 1.5)
    # error bars explain their own ink
    bars = []
    for arr, du, dv in ((s.err_v_low, 0, 1), (s.err_v_high, 0, -1), (s.err_u_low, -1, 0), (s.err_u_high, 1, 0)):
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if a.shape != u.shape:
            continue
        for i in np.flatnonzero(ok & np.isfinite(a) & (a > 0)):
            bars.append([(u[i], v[i]), (u[i] + du * a[i], v[i] + dv * a[i])])
    if bars:
        explained |= _draw(ctx.h, ctx.w, bars, 2 * (0.5 * stroke + cfg.explain_tol_px), [], 0)
        # bar caps: a short perpendicular stroke at the end of each bar
        caps = []
        cap = max(marker, 6.0)
        for (pa, pb) in bars:
            if abs(pb[0] - pa[0]) < 1e-6:
                caps.append([(pb[0] - cap, pb[1]), (pb[0] + cap, pb[1])])
            else:
                caps.append([(pb[0], pb[1] - cap), (pb[0], pb[1] + cap)])
        explained |= _draw(ctx.h, ctx.w, caps, 2 * (0.5 * stroke + cfg.explain_tol_px), [], 0)
    ends = []
    if s.series_type in CURVE_TYPES and uu.size:
        # each end with the length of the step to its neighbour in the exported order (steep flanks step far)
        steps = np.hypot(np.diff(uu), np.diff(vv)) if uu.size > 1 else np.zeros(0)
        k = 0
        for line in polys:
            for pos in (k, k + len(line) - 1):
                nb = [steps[pos - 1]] if pos - 1 >= 0 else []
                nb += [steps[pos]] if pos < steps.size else []
                # a 'real' end closes a run of several points or the whole series (not a lone point on a steep flank)
                real = len(line) >= cfg.stretch_min_run or pos in (0, uu.size - 1)
                ends.append((float(uu[pos]), float(vv[pos]), float(min(min(nb) if nb else 0.0, 25.0)), real))
            k += len(line)
    return _Geo(s.series_id, s.series_type, u, v, ok, radius, stroke, marker, explained, tight, ends)


def _add_connectors(ctx: _Ctx, s: Series, g: _Geo, cfg: AuditConfig) -> None:
    """Lines drawn between neighbouring markers explain their own ink.

    Neighbours are taken in the exported order, by u and by v. A segment counts as a drawn
    connector only when ink of the series colour lies along most of it outside the two markers.
    """
    idx = np.flatnonzero(g.ok)
    if idx.size < 2:
        return
    mask = _colour_mask(ctx, tuple(s.color_rgb[:3]) if s.color_rgb is not None else None, cfg)
    u, v = g.u[idx], g.v[idx]
    pairs = set()
    for order in (np.arange(idx.size), np.argsort(u, kind="stable"), np.argsort(v, kind="stable")):
        for a, b in zip(order[:-1], order[1:]):
            pairs.add((int(min(a, b)), int(max(a, b))))
    r_m = 0.5 * g.marker
    lines = []
    for a, b in pairs:
        L = math.hypot(u[b] - u[a], v[b] - v[a])
        if L <= 2 * r_m + 2:
            continue
        t = np.arange(r_m + 1.0, L - r_m - 1.0, 1.0) / L
        if t.size < 3:
            continue
        rr = np.rint(v[a] + t * (v[b] - v[a])).astype(int)
        cc = np.rint(u[a] + t * (u[b] - u[a])).astype(int)
        if float(_any_near(mask, rr, cc, 1.5).mean()) >= cfg.connector_ink_frac:
            lines.append([(float(u[a]), float(v[a])), (float(u[b]), float(v[b]))])
    if lines:
        width = 2 * (0.5 * max(g.stroke, cfg.default_stroke_px) + cfg.explain_tol_px)
        g.explained |= _draw(ctx.h, ctx.w, lines, width, [], 0)
        g.connectors = len(lines)


# ---------------------------------------------------------------------------------------
# Components, glyph rows
# ---------------------------------------------------------------------------------------

_EIGHT = np.ones((3, 3), bool)


def _components(mask: np.ndarray, min_area: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    lab, n = ndi.label(mask, structure=_EIGHT)
    if n == 0:
        return lab, []
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    comps = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        a = int(areas[i])
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        comps.append({"label": i, "area": a, "r0": r0, "r1": r1, "c0": c0, "c1": c1, "h": r1 - r0, "w": c1 - c0, "small": a < min_area})
    return lab, comps


def _glyph_ok(c: dict[str, Any], text_h: float, cfg: AuditConfig) -> bool:
    return (
        cfg.glyph_h_min * text_h <= c["h"] <= cfg.glyph_h_max * text_h
        and c["w"] <= cfg.glyph_w_max * text_h
        and c["area"] >= 4
    )


def _glyph_rows(comps: list[dict[str, Any]], text_h: float, cfg: AuditConfig) -> dict[int, int]:
    """Label -> row id for glyph-sized components that sit in a row with another one."""
    cand = [c for c in comps if c.get("glyph")]
    if len(cand) < 2:
        return {}
    cy = np.array([(c["r0"] + c["r1"]) * 0.5 for c in cand])
    c0 = np.array([c["c0"] for c in cand], float)
    c1 = np.array([c["c1"] for c in cand], float)
    hh = np.array([c["h"] for c in cand], float)
    parent = list(range(len(cand)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(c0)
    max_gap = cfg.row_gap * text_h
    for a_idx in range(len(order)):
        i = order[a_idx]
        for b_idx in range(a_idx + 1, len(order)):
            j = order[b_idx]
            if c0[j] - c1[i] > max_gap:
                break
            gap = max(c0[j] - c1[i], c0[i] - c1[j], 0.0)
            if gap > max_gap:
                continue
            if abs(cy[i] - cy[j]) > cfg.row_dy * text_h:
                continue
            ratio = max(hh[i], hh[j]) / max(min(hh[i], hh[j]), 1.0)
            if ratio > 2.5:
                continue
            parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(cand)):
        groups.setdefault(find(i), []).append(i)
    rows: dict[int, int] = {}
    for gid, members in groups.items():
        if len(members) >= 2:
            for i in members:
                rows[cand[i]["label"]] = gid
    return rows


# ---------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------


def _straight_share(sub: np.ndarray, band: float) -> float:
    """Largest share of the pixels of ``sub`` inside one horizontal or vertical band ``band`` px wide."""
    total = float(sub.sum())
    if total <= 0:
        return 0.0
    k = max(int(math.ceil(band)), 1)
    best = 0.0
    for counts in (sub.sum(axis=1), sub.sum(axis=0)):
        if counts.size <= k:
            return 1.0
        c = np.concatenate([[0], np.cumsum(counts)])
        best = max(best, float((c[k:] - c[:-k]).max()))
    return best / total


def _box_share(sub: np.ndarray, band: float) -> float:
    """Share of the pixels of ``sub`` within ``band`` px of its bounding box (a rectangle outline such as a legend frame)."""
    total = float(sub.sum())
    h, w = sub.shape
    k = max(int(math.ceil(band)), 1)
    if total <= 0 or h <= 2 * k or w <= 2 * k:
        return 0.0
    inner = sub[k : h - k, k : w - k].sum()
    return float(total - inner) / total


def _oblique_width(sub: np.ndarray) -> float:
    """90th percentile of the distance of the pixels of ``sub`` from their principal axis (small for a straight stroke at any angle)."""
    rr, cc = np.nonzero(sub)
    if rr.size < 3:
        return 0.0
    pts = np.vstack([rr, cc]).astype(float)
    pts -= pts.mean(axis=1, keepdims=True)
    _, vec = np.linalg.eigh(np.cov(pts))
    perp = np.abs(vec[:, 0] @ pts)
    return float(np.percentile(perp, 90))


def _elongation(sub: np.ndarray) -> float:
    """Ratio of the long to the short axis of the pixels of ``sub`` (1 for a ring or disc, large for a bar or dash)."""
    rr, cc = np.nonzero(sub)
    if rr.size < 3:
        return 1.0
    cov = np.cov(np.vstack([rr, cc]).astype(float))
    ev = np.linalg.eigvalsh(cov)
    return float(math.sqrt(max(ev[-1], 1e-9) / max(ev[0], 1e-9)))


def _same_colour(rgb: Any, series_rgb: Optional[Sequence[int]], cfg: AuditConfig) -> bool:
    """Whether ink of colour ``rgb`` can belong to a series of colour ``series_rgb`` (unknown matches anything)."""
    if series_rgb is None:
        return True
    a = np.asarray(rgb, float)[:3]
    c = np.asarray(series_rgb, float)[:3]
    if c.max() - c.min() >= cfg.chroma_min:
        return float(np.linalg.norm(a - c)) <= cfg.color_match
    return float(a.max() - a.min()) <= cfg.achromatic_ink_chroma


def _fig_box(ctx: _Ctx, r0: float, r1: float, c0: float, c1: float) -> list[float]:
    return _box((c0 + ctx.x0, r0 + ctx.y0, c1 - 1 + ctx.x0, r1 - 1 + ctx.y0))


def _check_unexplained(ctx: _Ctx, geos: list[_Geo], panel: Panel, out: PanelAudit, cfg: AuditConfig) -> list[dict[str, Any]]:
    """Check 1. Returns the marker-like remains (used by the count check)."""
    explained = np.zeros((ctx.h, ctx.w), bool)
    for g in geos:
        explained |= g.explained
    # ink touching explained ink within one more stroke width belongs to it (antialiased edges of steep flanks)
    grow = max(int(math.ceil(cfg.edge_grow_strokes * ctx.stroke)), 1)
    explained = explained | (ndi.binary_dilation(explained, structure=_EIGHT, iterations=grow) & ctx.ink)
    ink_in = ctx.ink & ctx.interior
    candidates = ink_in & ~ctx.not_data
    remains = candidates & ~explained
    n_ink = int(ink_in.sum())
    n_cand = int(candidates.sum())

    lab, comps = _components(remains, cfg.min_remain_px)
    r0i, r1i, c0i, c1i = ctx.interior_box
    stub = cfg.edge_stub_factor * ctx.tick_len
    text_h = ctx.text_h
    for c in comps:
        c["glyph"] = (not c["small"]) and _glyph_ok(c, text_h, cfg)
        # frame residue: touching the interior border and short across it (minor ticks, frame antialiasing)
        touch_tb = c["r0"] <= r0i + 1 or c["r1"] >= r1i - 1
        touch_lr = c["c0"] <= c0i + 1 or c["c1"] >= c1i - 1
        c["edge"] = (touch_tb and c["h"] <= stub and c["w"] <= stub * 1.5) or (touch_lr and c["w"] <= stub and c["h"] <= stub * 1.5)
    rows = _glyph_rows([c for c in comps if not c["edge"]], text_h, cfg)
    # single glyphs right next to a known token or another text row are text too
    text_labels = set(rows)
    tm = ndi.binary_dilation(ctx.text_mask, iterations=max(int(round(0.6 * text_h)), 1)) if ctx.text_mask.any() else None
    for c in comps:
        if c["glyph"] and c["label"] not in text_labels and tm is not None:
            if tm[c["r0"] : c["r1"], c["c0"] : c["c1"]].any():
                text_labels.add(c["label"])
    lut = np.zeros(lab.max() + 1 if lab.size else 1, dtype=np.int8)  # 0 none, 1 text, 2 noise/edge, 3 other
    for c in comps:
        if c["small"] or c["edge"]:
            lut[c["label"]] = 2
        elif c["label"] in text_labels:
            lut[c["label"]] = 1
        else:
            lut[c["label"]] = 3
    cls = lut[lab]
    text_px = int((cls == 1).sum())
    noise_px = int((cls == 2).sum())
    other = cls == 3

    # group the rest (dashes of one line) and classify the groups
    gap = max(cfg.close_gap_min_px, cfg.close_gap_strokes * ctx.stroke)
    grown = ndi.binary_dilation(other, structure=_EIGHT, iterations=max(int(round(gap / 2.0)), 1)) if other.any() else other
    glab, ng = ndi.label(grown, structure=_EIGHT)
    glab = np.where(other, glab, 0)
    plot_w = ctx.plot[2] - ctx.plot[0]
    plot_h = ctx.plot[3] - ctx.plot[1]
    thin_max = cfg.curve_thin_strokes * ctx.stroke + 2.0
    straight_w = cfg.straight_strokes * ctx.stroke + 3.0
    curve_groups, marker_blobs, blob_groups, straight_groups = [], [], [], []
    if ng:
        areas = np.bincount(glab.ravel(), minlength=ng + 1)
        for gi, sl in enumerate(ndi.find_objects(glab), start=1):
            if sl is None or areas[gi] == 0:
                continue
            r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            hh, ww = r1 - r0, c1 - c0
            area = int(areas[gi])
            sub = glab[r0:r1, c0:c1] == gi
            # length along the remain: rows or columns it covers (a curve covers its extent)
            length = float(max(np.count_nonzero(sub.any(axis=1)), np.count_nonzero(sub.any(axis=0))))
            thickness = area / max(length, 1.0)
            rec = {"bbox": (r0, r1, c0, c1), "area": area, "length": length, "thickness": thickness, "h": hh, "w": ww, "gid": gi}
            size = max(hh, ww)
            aspect = size / max(min(hh, ww), 1)
            fill = area / float(max(hh * ww, 1))
            if max(hh, ww) > 3 * straight_w and (
                _straight_share(sub, straight_w) >= cfg.straight_share or _oblique_width(sub) <= 0.5 * straight_w or _box_share(sub, straight_w) >= cfg.straight_share
            ):
                rec["kind"] = "straight"
                straight_groups.append(rec)
            elif thickness <= thin_max and length >= max(4.0 * thin_max, 3.0 * ctx.stroke + 8):
                rec["kind"] = "curve"
                curve_groups.append(rec)
            elif size >= max(cfg.marker_min_px, cfg.marker_min_text * text_h) and aspect <= cfg.marker_aspect_max and fill >= cfg.marker_fill_min and _elongation(sub) <= cfg.marker_elongation_max:
                rec["kind"] = "marker"
                rec["size"] = float(size)
                rec["rgb"] = np.median(ctx.crop[r0:r1, c0:c1][sub], axis=0)
                # residue beside an exported trace (edges of steep flanks) touches explained ink; a missed marker need not
                rr0, rr1, cc0, cc1 = max(r0 - 2, 0), min(r1 + 2, ctx.h), max(c0 - 2, 0), min(c1 + 2, ctx.w)
                rec["touches_explained"] = bool(explained[rr0:rr1, cc0:cc1].any())
                marker_blobs.append(rec)
            else:
                rec["kind"] = "blob"
                rec["rgb"] = np.median(ctx.crop[r0:r1, c0:c1][sub], axis=0)
                blob_groups.append(rec)

    # repeated sizes among marker-like blobs
    marker_series = [g for g in geos if g.stype == "measured_marker"]
    series_rgb = {s.series_id: s.color_rgb for s in panel.series}
    sizes = np.array([b["size"] for b in marker_blobs]) if marker_blobs else np.zeros(0)
    for b in marker_blobs:
        like = np.abs(sizes - b["size"]) <= cfg.marker_size_tol * b["size"]
        b["n_like"] = int(like.sum())
        b["matches_series"] = [
            g.sid for g in marker_series
            if abs(g.marker - b["size"]) <= cfg.marker_size_tol * max(g.marker, 1.0) + 1.0 and _same_colour(b["rgb"], series_rgb.get(g.sid), cfg)
        ]
    marker_group = [b for b in marker_blobs if b["n_like"] >= cfg.markers_min_group or b["matches_series"]]

    def px_sum(recs: list[dict[str, Any]]) -> int:
        return int(sum(r["area"] for r in recs))

    denom = max(n_cand, 1)
    curve_px, marker_px = px_sum(curve_groups), px_sum(marker_blobs)
    out.metrics["ink"] = {
        "ink_px_in_plot": n_ink,
        "candidate_px": n_cand,
        "explained_frac": _r(1.0 - (int(remains.sum()) / denom), 4) if n_cand else None,
        "unexplained_frac": _r(int(remains.sum()) / denom, 4) if n_cand else None,
        "curve_like_frac": _r(curve_px / denom, 4),
        "marker_like_frac": _r(marker_px / denom, 4),
        "text_like_frac": _r(text_px / denom, 4),
        "straight_frac": _r(px_sum(straight_groups) / denom, 4),
        "blob_frac": _r(px_sum(blob_groups) / denom, 4),
        "noise_frac": _r(noise_px / denom, 4),
        "n_curve_like": len(curve_groups),
        "n_marker_like": len(marker_blobs),
        "n_straight": len(straight_groups),
        "text_height_px": _r(text_h),
        "median_stroke_px": _r(ctx.stroke, 2),
    }
    for kind_name, recs in (("curve_remain", curve_groups), ("marker_remain", marker_blobs), ("straight_remain", straight_groups), ("blob_remain", blob_groups)):
        for rec in sorted(recs, key=lambda r: -r["area"])[: cfg.max_regions]:
            r0, r1, c0, c1 = rec["bbox"]
            out.regions.append({"kind": kind_name, "bbox": _fig_box(ctx, r0, r1, c0, c1), "length_px": _r(rec["length"]), "area_px": rec["area"]})

    # --- flags: missed traces or stretches
    missed_traces, missed_stretches = [], {}
    for rec in sorted(curve_groups, key=lambda r: -r["length"]):
        r0, r1, c0, c1 = rec["bbox"]
        along = plot_h if rec["h"] > rec["w"] else plot_w
        need = max(cfg.trace_min_px, cfg.trace_min_frac * along)
        if rec["length"] < need:
            continue
        sub = glab[r0:r1, c0:c1] == rec["gid"]
        # a remain that runs alongside an exported trace, closer than a few strokes, is the edge of that
        # trace (the far flank of a narrow peak traced column by column), not a separate missed trace
        m = int(math.ceil(cfg.alongside_strokes * ctx.stroke + cfg.explain_tol_px)) + 2
        ar0, ar1, ac0, ac1 = max(r0 - m, 0), min(r1 + m, ctx.h), max(c0 - m, 0), min(c1 + m, ctx.w)
        dist = ndi.distance_transform_edt(~explained[ar0:ar1, ac0:ac1])
        d_med = float(np.median(dist[r0 - ar0 : r1 - ar0, c0 - ac0 : c1 - ac0][sub]))
        rec["median_gap_px"] = d_med
        if d_med <= cfg.alongside_strokes * ctx.stroke:
            continue
        touch = []
        pad = int(math.ceil(cfg.stretch_touch_px))
        rr0, rr1, cc0, cc1 = max(r0 - pad, 0), min(r1 + pad, ctx.h), max(c0 - pad, 0), min(c1 + pad, ctx.w)
        grown_sub = np.zeros((rr1 - rr0, cc1 - cc0), bool)
        grown_sub[r0 - rr0 : r1 - rr0, c0 - cc0 : c1 - cc0] = sub
        grown_sub = ndi.binary_dilation(grown_sub, structure=_EIGHT, iterations=pad)
        # a missed stretch continues a series: the remain reaches one of the ends of its drawn runs
        for g in geos:
            if g.stype not in CURVE_TYPES:
                continue
            reach = g.radius + cfg.stretch_touch_px
            for (eu, ev, _step, real) in g.ends:
                if not real:
                    continue
                ei, ej = int(round(ev)), int(round(eu))
                if not (rr0 - reach <= ei < rr1 + reach and cc0 - reach <= ej < cc1 + reach):
                    continue
                i0, i1 = max(int(ei - reach), rr0), min(int(ei + reach) + 1, rr1)
                j0, j1 = max(int(ej - reach), cc0), min(int(ej + reach) + 1, cc1)
                if i1 > i0 and j1 > j0 and grown_sub[i0 - rr0 : i1 - rr0, j0 - cc0 : j1 - cc0].any():
                    touch.append(g.sid)
                    break
        box = _fig_box(ctx, r0, r1, c0, c1)
        item = {"bbox": box, "length_px": _r(rec["length"]), "thickness_px": _r(rec["thickness"], 2)}
        if touch:
            for sid in touch[:1]:
                missed_stretches.setdefault(sid, []).append(item)
        else:
            missed_traces.append(item)
        out.regions.append({"kind": "missed_trace" if not touch else "missed_stretch", "bbox": box, "series_id": touch[0] if touch else None})
    if missed_traces:
        out.panel_flags.append(
            make_flag(
                "audit_trace_missed",
                f"{len(missed_traces)} curve-like stroke(s) in the plot area (longest {missed_traces[0]['length_px']:.0f} px) are not explained by any exported series, axis, grid or text. A trace may be missing; compare the overlay with the figure.",
                scope="panel",
                remains=missed_traces[: cfg.max_regions],
            )
        )
    # --- flag: a large mass of dense unexplained ink (tangled overlapping traces, a filled peak, a missed panel)
    blob_share = px_sum(blob_groups) / denom
    masses = []
    for rec in sorted(blob_groups, key=lambda r: -r["area"]):
        fw, fh = rec["w"] / max(plot_w, 1.0), rec["h"] / max(plot_h, 1.0)
        if fw >= cfg.mass_min_side_frac and fh >= cfg.mass_min_side_frac and fw * fh >= cfg.mass_min_area_frac:
            masses.append({"bbox": _fig_box(ctx, *rec["bbox"]), "width_frac": _r(fw, 3), "height_frac": _r(fh, 3), "area_px": rec["area"]})
    out.metrics["ink"]["largest_mass_box_frac"] = _r(max((m["width_frac"] * m["height_frac"] for m in masses), default=0.0), 4)
    if masses and blob_share >= cfg.mass_min_blob_frac:
        out.panel_flags.append(
            make_flag(
                "audit_ink_mass_unexplained",
                f"A dense mass of ink covering about {100 * masses[0]['width_frac']:.0f}% x {100 * masses[0]['height_frac']:.0f}% of the plot is not explained by any exported series ({100 * blob_share:.0f}% of the plot ink). Overlapping traces, a main peak or a whole panel may be missing; compare the overlay with the figure.",
                scope="panel",
                remains=masses[: cfg.max_regions],
                blob_frac=_r(blob_share, 4),
            )
        )
        for m in masses[: cfg.max_regions]:
            out.regions.append({"kind": "missed_mass", "bbox": m["bbox"], "series_id": None})
    for sid, items in missed_stretches.items():
        out.series_flags.setdefault(sid, []).append(
            make_flag(
                "audit_trace_stretch_missed",
                f"Series {sid}: {len(items)} stroke(s) joining this trace (longest {items[0]['length_px']:.0f} px) carry no exported points. Part of the trace, or a neighbouring trace, may be missing.",
                scope="series",
                remains=items[: cfg.max_regions],
            )
        )
    # --- flags: missed markers (not of an exported marker series' size)
    unmatched = [b for b in marker_group if not b["matches_series"] and b["n_like"] >= cfg.markers_min_group and not b["touches_explained"]]
    if len(unmatched) >= cfg.markers_min_group:
        boxes = [_fig_box(ctx, *b["bbox"]) for b in sorted(unmatched, key=lambda r: -r["area"])[: cfg.max_regions]]
        out.panel_flags.append(
            make_flag(
                "audit_markers_missed",
                f"{len(unmatched)} compact symbols of a repeated size (about {np.median([b['size'] for b in unmatched]):.0f} px) in the plot area are not explained by any exported series or known text. A marker series may be missing.",
                scope="panel",
                n_symbols=len(unmatched),
                boxes=boxes,
            )
        )
        for bb in boxes:
            out.regions.append({"kind": "missed_markers", "bbox": bb})
    for b in blob_groups:
        b["merged_of"] = {g.sid: 0 for g in marker_series}
        b["series_rgb_ok"] = [g.sid for g in marker_series if _same_colour(b["rgb"], series_rgb.get(g.sid), cfg)]
    return marker_blobs, blob_groups


def _check_off_ink(ctx: _Ctx, panel: Panel, geos: list[_Geo], out: PanelAudit, cfg: AuditConfig) -> None:
    """Check 2: exported points with no ink of their colour nearby."""
    cache: dict[Any, np.ndarray] = {}
    per = {}
    cover = np.zeros((ctx.h, ctx.w), np.int16)
    for g in geos:
        cover += g.explained
    for s, g in zip(panel.series, geos):
        key = tuple(s.color_rgb[:3]) if s.color_rgb is not None else None
        if key not in cache:
            cache[key] = _colour_mask(ctx, key, cfg)
        idx = np.flatnonzero(g.ok)
        if idx.size == 0:
            continue
        rr = np.rint(g.v[idx]).astype(int)
        cc = np.rint(g.u[idx]).astype(int)
        inside = (rr >= 0) & (rr < ctx.h) & (cc >= 0) & (cc < ctx.w)
        own = inside & _any_near(cache[key], rr, cc, g.radius)
        anyink = own | (inside & _any_near(ctx.ink, rr, cc, g.radius)) if key is not None else own
        no_ink = ~anyink  # nothing drawn there at all
        # only ink of another colour: excused where another exported series covers the point (occlusion, shared baseline);
        # elsewhere the trace sits on ink no series of its colour explains (it may have jumped to another curve)
        ri, ci = np.clip(rr, 0, ctx.h - 1), np.clip(cc, 0, ctx.w - 1)
        covered = (cover[ri, ci] - g.explained[ri, ci].astype(np.int16)) > 0
        foreign = anyink & ~own & ~covered
        n_no, n_for = int(no_ink.sum()), int(foreign.sum())
        n = float(idx.size)
        per[g.sid] = {"n_points": int(idx.size), "n_no_ink": n_no, "n_other_colour_only": n_for, "no_ink_frac": _r(n_no / n, 3), "own_colour_missing_frac": _r((n_no + n_for) / n, 3)}
        chromatic = key is not None and (max(key) - min(key)) >= cfg.chroma_min
        if g.stype == "measured_marker":
            fire = n_no >= cfg.off_ink_min_marker and n_no >= cfg.off_ink_frac_marker * n
        else:
            fire = n_no >= cfg.off_ink_min_curve and n_no >= cfg.off_ink_frac_curve * n
        n_off = n_no
        off = no_ink
        what = f"no ink above the contrast threshold ({cfg.ink_contrast:.0f} grey levels)"
        if not fire and chromatic and (n_no + n_for) >= cfg.foreign_frac * n and (n_no + n_for) >= cfg.off_ink_min_curve:
            fire, n_off, off, what = True, n_no + n_for, no_ink | foreign, f"no ink of the series colour above the contrast threshold ({cfg.ink_contrast:.0f} grey levels)"
        if not fire:
            continue
        frac = n_off / n
        off_idx = idx[off]
        boxes = _runs_boxes(ctx, g, off_idx, cfg)
        out.series_flags.setdefault(g.sid, []).append(
            make_flag(
                "audit_points_off_ink",
                f"Series {g.sid}: {n_off} of {idx.size} exported points ({100 * frac:.0f}%) have {what} within {g.radius:.1f} px. These values may be invented or displaced, or the ink there may be fainter than the threshold; check the boxes in the overlay.",
                scope="series",
                n_off_ink=n_off,
                n_points=int(idx.size),
                radius_px=_r(g.radius, 2),
                boxes=boxes,
            )
        )
        for bb in boxes:
            out.regions.append({"kind": "points_off_ink", "bbox": bb, "series_id": g.sid})
    out.metrics["off_ink"] = per


def _runs_boxes(ctx: _Ctx, g: _Geo, idx: np.ndarray, cfg: AuditConfig) -> list[list[float]]:
    """Boxes around runs of consecutive point indices."""
    if idx.size == 0:
        return []
    boxes = []
    start = prev = int(idx[0])
    groups = []
    for i in idx[1:].tolist():
        if i != prev + 1:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))
    groups.sort(key=lambda ab: -(ab[1] - ab[0]))
    pad = g.radius
    for a, b in groups[: cfg.max_regions]:
        uu, vv = g.u[a : b + 1], g.v[a : b + 1]
        boxes.append(_box((uu.min() - pad + ctx.x0, vv.min() - pad + ctx.y0, uu.max() + pad + ctx.x0, vv.max() + pad + ctx.y0)))
    return boxes


def _inside(u: np.ndarray, v: np.ndarray, b: Sequence[float], shrink: float = 0.0) -> np.ndarray:
    return (u >= b[0] + shrink) & (u <= b[2] - shrink) & (v >= b[1] + shrink) & (v <= b[3] - shrink)


def _labels_near(lab: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: float) -> np.ndarray:
    """Label of the ink component under each point, or the most common one within ``radius`` (0 when none)."""
    h, w = lab.shape
    r = max(int(math.floor(radius)), 0)
    out = np.zeros(rows.size, dtype=lab.dtype)
    for k in range(rows.size):
        i, j = int(rows[k]), int(cols[k])
        if 0 <= i < h and 0 <= j < w and lab[i, j]:
            out[k] = lab[i, j]
            continue
        win = lab[max(i - r, 0) : max(min(i + r + 1, h), 0), max(j - r, 0) : max(min(j + r + 1, w), 0)]
        nz = win[win > 0]
        if nz.size:
            vals, cnt = np.unique(nz, return_counts=True)
            out[k] = vals[np.argmax(cnt)]
    return out


def _credible_key(entry: dict[str, Any], ctx: _Ctx, cfg: AuditConfig) -> bool:
    """A legend symbol (a short line sample or one marker) is no taller than a line of the legend text.

    The line height is the larger of the figure's text height and the entry's own label box (a label
    in a larger font has larger symbols). A 'key' box taller than that is something the legend reader
    paired with a label by position: a vertical marker line, a peak top or a stack of curves beside an
    annotation. Points on it are not evidence that legend symbols were taken as data, so checks 3 and 5
    ignore such boxes.
    """
    kb = entry.get("key_bbox")
    if not kb:
        return False
    line_h = ctx.text_h
    tb = entry.get("text_bbox")
    if tb:
        line_h = max(line_h, float(tb[3] - tb[1]))
    return (kb[3] - kb[1]) <= cfg.legend_key_max_h * line_h


def _check_on_text(ctx: _Ctx, panel: Panel, geos: list[_Geo], tokens: Sequence[TextToken], out: PanelAudit, cfg: AuditConfig) -> None:
    """Check 3: points on the legend, on text tokens, or on glyph-like ink in a text row."""
    # glyph rows over all ink of the region (OCR misses text)
    lab, comps = _components(ctx.ink, cfg.min_remain_px)
    lb = None
    if panel.legend_bbox:
        lb = (panel.legend_bbox[0] - ctx.x0, panel.legend_bbox[1] - ctx.y0, panel.legend_bbox[2] - ctx.x0, panel.legend_bbox[3] - ctx.y0)
    for c in comps:
        c["glyph"] = (not c["small"]) and _glyph_ok(c, ctx.text_h, cfg)
        if c["glyph"] and lb is not None:
            cu, cv = 0.5 * (c["c0"] + c["c1"]), 0.5 * (c["r0"] + c["r1"])
            if lb[0] <= cu <= lb[2] and lb[1] <= cv <= lb[3]:
                c["glyph"] = False  # legend text is tested through the legend entries
    rows = _glyph_rows(comps, ctx.text_h, cfg)
    marker_hits: set[int] = set()
    point_labels: dict[str, np.ndarray] = {}
    for g in geos:
        idx = np.flatnonzero(g.ok)
        rr = np.rint(g.v[idx]).astype(int)
        cc = np.rint(g.u[idx]).astype(int)
        labels = _labels_near(lab, rr, cc, g.radius)
        point_labels[g.sid] = labels
        marker_hits.update(int(x) for x in labels[labels > 0])  # components any exported point sits on
    row_members: dict[int, list[int]] = {}
    for label, rid in rows.items():
        row_members.setdefault(rid, []).append(label)
    # a row counts as text only when it holds a component that no exported marker sits on
    # and a component counts as a letter of it only when it is as tall as the free letters of the row
    # (a marker beside a label is usually smaller or larger than the letters)
    heights = {c["label"]: c["h"] for c in comps}
    glyph_text = set()
    for rid, members in row_members.items():
        free = [m for m in members if m not in marker_hits]
        if len(free) >= cfg.row_free_min and len(free) >= cfg.row_free_frac * len(members):
            h_free = float(np.median([heights[m] for m in free]))
            for m in members:
                if cfg.row_height_lo * h_free <= heights[m] <= cfg.row_height_hi * h_free:
                    glyph_text.add(m)
    small_labels = {c["label"] for c in comps if max(c["h"], c["w"]) <= cfg.text_comp_max * ctx.text_h}
    shrink = cfg.token_shrink_px
    # tokens mostly inside the plot area (tick labels and axis titles outside it are not tested)
    plot_tokens = []
    px0, py0, px1, py1 = ctx.plot
    for t in tokens:
        b = t.bbox
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        ov = max(min(b[2], px1) - max(b[0], px0), 0.0) * max(min(b[3], py1) - max(b[1], py0), 0.0)
        if ov >= 0.5 * area:
            plot_tokens.append(t)
    per = {}
    for s, g in zip(panel.series, geos):
        idx = np.flatnonzero(g.ok)
        if idx.size == 0:
            continue
        uf, vf = g.u[idx] + ctx.x0, g.v[idx] + ctx.y0
        key = np.zeros(idx.size, bool)
        legend_text = np.zeros(idx.size, bool)
        for entry in panel.legend_entries or []:
            if not isinstance(entry, dict):
                continue
            if _credible_key(entry, ctx, cfg):
                key |= _inside(uf, vf, entry["key_bbox"], -1.0)
            if entry.get("text_bbox"):
                legend_text |= _inside(uf, vf, entry["text_bbox"], 0.0)
        in_legend = _inside(uf, vf, panel.legend_bbox, 0.0) if panel.legend_bbox else np.zeros(idx.size, bool)
        tok = np.zeros(idx.size, bool)
        in_plot = _inside(uf, vf, ctx.plot, 0.0)
        for t in plot_tokens:
            b = t.bbox
            if b[2] - b[0] <= 2 * shrink or b[3] - b[1] <= 2 * shrink:
                continue
            tok |= _inside(uf, vf, b, shrink)
        tok &= in_plot
        labels = point_labels[g.sid]
        if g.stype != "measured_marker":
            # a curve that passes under a label keeps its own large ink component; a curve traced along
            # letters sits on letter-sized components
            tok &= np.isin(labels, list(small_labels)) if small_labels else np.zeros(idx.size, bool)
        glyph = np.isin(labels, list(glyph_text)) if glyph_text else np.zeros(idx.size, bool)
        on_text = tok | glyph | legend_text
        per[g.sid] = {
            "n_on_legend_key": int(key.sum()),
            "n_in_legend_box": int(in_legend.sum()),
            "n_on_legend_text": int(legend_text.sum()),
            "n_in_token_box": int(tok.sum()),
            "n_on_glyph_ink": int(glyph.sum()),
        }
        is_marker = g.stype == "measured_marker"
        need = cfg.on_text_min_marker if is_marker else cfg.on_text_min_curve
        if key.sum() >= need:
            boxes = _runs_boxes(ctx, g, idx[key], cfg)
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_points_on_legend_key",
                    f"Series {g.sid}: {int(key.sum())} exported point(s) lie on a legend key. Legend symbols are not data; remove these points.",
                    scope="series",
                    n_points=int(key.sum()),
                    boxes=boxes,
                )
            )
            out.regions += [{"kind": "points_on_legend", "bbox": bb, "series_id": g.sid} for bb in boxes]
        rest = in_legend & ~key
        if False and rest.sum() >= need:  # legend boxes often overlap data; reported as a metric only
            boxes = _runs_boxes(ctx, g, idx[rest], cfg)
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_points_in_legend",
                    f"Series {g.sid}: {int(rest.sum())} exported point(s) lie inside the legend box. Check whether legend symbols or legend text were taken as data.",
                    scope="series",
                    n_points=int(rest.sum()),
                    boxes=boxes,
                )
            )
            out.regions += [{"kind": "points_on_legend", "bbox": bb, "series_id": g.sid} for bb in boxes]
        on_text = on_text & ~in_legend & ~key
        if on_text.sum() >= need:
            boxes = _runs_boxes(ctx, g, idx[on_text], cfg)
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_points_on_text",
                    f"Series {g.sid}: {int(on_text.sum())} exported point(s) sit on text (a text box, or glyph-like ink in a row of letters). Annotation letters or labels may have been taken as data.",
                    scope="series",
                    n_points=int(on_text.sum()),
                    n_in_token_box=int((tok & on_text).sum()),
                    n_on_glyph_ink=int((glyph & on_text).sum()),
                    boxes=boxes,
                )
            )
            out.regions += [{"kind": "points_on_text", "bbox": bb, "series_id": g.sid} for bb in boxes]
    out.metrics["on_text"] = per
    _check_legend_like(ctx, geos, comps, row_members, marker_hits, out, cfg)
    _check_glyph_series(ctx, geos, comps, lab, point_labels, out, cfg)


def _check_legend_like(ctx: _Ctx, geos: list[_Geo], comps: list[dict[str, Any]], row_members: dict[int, list[int]], marker_hits: set[int], out: PanelAudit, cfg: AuditConfig) -> None:
    """Markers that sit in a column, each with a row of letters just right of it, are an undetected legend."""
    th = ctx.text_h
    by_label = {c["label"]: c for c in comps}
    rows = []
    for rid, members in row_members.items():
        if any(m in marker_hits for m in members):
            continue
        cs = [by_label[m] for m in members]
        rows.append((min(c["c0"] for c in cs), max(c["c1"] for c in cs), 0.5 * (min(c["r0"] for c in cs) + max(c["r1"] for c in cs))))
    if not rows:
        return
    rows_arr = np.asarray(rows, float)
    cands = []  # (u, v, sid, index)
    for g in geos:
        if g.stype != "measured_marker":
            continue
        for i in np.flatnonzero(g.ok):
            u, v = g.u[i], g.v[i]
            gap = rows_arr[:, 0] - (u + 0.5 * g.marker)
            near = (gap >= -2.0) & (gap <= cfg.legend_text_gap * th) & (np.abs(rows_arr[:, 2] - v) <= cfg.row_dy * th)
            if near.any():
                cands.append((u, v, g.sid, int(i), g.marker))
    if len(cands) < cfg.legend_like_min:
        return
    cands.sort()
    groups: list[list[tuple]] = []
    for c in cands:
        if groups and abs(c[0] - groups[-1][0][0]) <= max(c[4], 0.5 * th):
            groups[-1].append(c)
        else:
            groups.append([c])
    hits: dict[str, list[tuple]] = {}
    for grp in groups:
        vs = sorted({round(c[1]) for c in grp})
        distinct = 1 + sum(1 for a, b in zip(vs, vs[1:]) if b - a >= cfg.legend_row_sep * th)
        if distinct >= cfg.legend_like_min:
            for c in grp:
                hits.setdefault(c[2], []).append(c)
    for sid, items in hits.items():
        boxes = [_box((c[0] - 0.5 * c[4] + ctx.x0, c[1] - 0.5 * c[4] + ctx.y0, c[0] + 0.5 * c[4] + ctx.x0, c[1] + 0.5 * c[4] + ctx.y0)) for c in items[: cfg.max_regions]]
        out.series_flags.setdefault(sid, []).append(
            make_flag(
                "audit_points_legend_like",
                f"Series {sid}: {len(items)} marker(s) sit in a column of symbols that each have a label written just right of them, the layout of a legend. These are probably legend symbols, not data.",
                scope="series",
                n_points=len(items),
                point_index=[c[3] for c in items],
                boxes=boxes,
            )
        )
        out.regions += [{"kind": "points_on_legend", "bbox": bb, "series_id": sid} for bb in boxes]


def _check_glyph_series(ctx: _Ctx, geos: list[_Geo], comps: list[dict[str, Any]], lab: np.ndarray, point_labels: dict[str, np.ndarray], out: PanelAudit, cfg: AuditConfig) -> None:
    """A curve whose points all lie on one letter-sized blob is a traced letter or symbol, not data."""
    by_label = {c["label"]: c for c in comps}
    for g in geos:
        if g.stype not in CURVE_TYPES:
            continue
        labels = point_labels.get(g.sid)
        if labels is None or labels.size < 3:
            continue
        vals, cnt = np.unique(labels[labels > 0], return_counts=True) if (labels > 0).any() else (np.zeros(0), np.zeros(0))
        if not cnt.size:
            continue
        top = int(vals[np.argmax(cnt)])
        share = float(cnt.max()) / labels.size
        c = by_label.get(top)
        if c is None or share < cfg.glyph_series_share:
            continue
        if max(c["h"], c["w"]) <= cfg.glyph_h_max * ctx.text_h:
            box = _fig_box(ctx, c["r0"], c["r1"], c["c0"], c["c1"])
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_points_on_text",
                    f"Series {g.sid}: {100 * share:.0f}% of its {labels.size} points lie on one letter-sized blob ({c['w']}x{c['h']} px). It is a traced letter or symbol, not a data trace.",
                    scope="series",
                    n_points=int(cnt.max()),
                    blob_box=box,
                    boxes=[box],
                )
            )
            out.regions.append({"kind": "points_on_text", "bbox": box, "series_id": g.sid})


# Axis roles (classify.title_role) of quantities whose plots against elution or eluent composition are
# straight lines by nature: log M against elution volume is a calibration line, and log M, log k or the
# chain length N against eluent composition or elution are the lines of critical diagrams.
_STRAIGHT_LINE_ROLES = frozenset({"M", "K", "N"})
# A detector response or a weight-fraction distribution on a primary axis makes the panel a trace or a
# molar-mass distribution (w(log M) against log M), whose curves are not straight by nature.
_TRACE_ROLES = frozenset({"R", "W"})


def _straight_lines_expected(panel: Panel) -> bool:
    """True when a straight fitted or measured line is a normal part of this panel.

    Decided from the roles of the printed axis titles, not from the first-look class label, which
    is often 'uncertain' for such panels; a panel already labelled critical_diagram also counts.
    A panel with a response or distribution axis is a trace and keeps the test.
    """
    label = panel.classification.label if panel.classification is not None else None
    if label == "critical_diagram":
        return True
    from .classify import title_role  # local import: the audit must not load the classifier at import time

    primary = [ax for ax in panel.axes if ax.role == "primary"]
    roles = [title_role(ax.title_raw, ax.title_conf)[0] for ax in primary]
    if any(role in _TRACE_ROLES for role in roles):
        return False
    # a title that names a logarithm ("log k", "ln K") is a quantity plotted for its straight-line law
    return any(role in _STRAIGHT_LINE_ROLES or ax.is_log_quantity for role, ax in zip(roles, primary))


def _check_shapes(ctx: _Ctx, panel: Panel, geos: list[_Geo], out: PanelAudit, cfg: AuditConfig) -> None:
    """Check 4: series along the frame, rules across the plot, curves round closed outlines, duplicates."""
    px0, py0, px1, py1 = ctx.plot
    pw, ph = px1 - px0, py1 - py0
    frame_rows = {py0, py1} | {float(a.line_pos) for a in panel.axes if a.orientation == "x"}
    frame_cols = {px0, px1} | {float(a.line_pos) for a in panel.axes if a.orientation == "y"}
    per = {}
    colours = {s.series_id: (tuple(float(c) for c in s.color_rgb[:3]) if s.color_rgb is not None else None) for s in panel.series}
    # straight data lines are normal where a molar-mass trace sits on a second y axis (SEC-MALS) and in
    # calibration or critical diagrams; the straightness test is only made on other panels
    straight_ok = panel.axis("y", "secondary") is None and not _straight_lines_expected(panel)
    for g in geos:
        uu, vv = g.u[g.ok] + ctx.x0, g.v[g.ok] + ctx.y0
        if uu.size < 2:
            continue
        rec: dict[str, Any] = {}
        # in a small plot a faint, nearly flat trace is a few pixels tall: the tolerance shrinks with the plot
        flat_tol = min(max(cfg.flat_min_px, cfg.flat_strokes * g.stroke + 1.0), max(1.5, cfg.flat_plot_frac * ph))
        u_lo, u_hi = np.percentile(uu, [5, 95])  # tick marks along a traced frame are a few columns
        v_lo, v_hi = np.percentile(vv, [5, 95])
        rec["u_span_frac"] = _r((uu.max() - uu.min()) / max(pw, 1), 3)
        rec["v_span_frac"] = _r((vv.max() - vv.min()) / max(ph, 1), 3)
        near = cfg.frame_tol_px + 0.5 * g.stroke
        col = colours.get(g.sid)
        # black or grey flat lines are often rules or axes of insets; a flat coloured trace must span the plot to count
        span_need = cfg.rule_span_frac if (col is None or max(col) - min(col) < cfg.chroma_min) else cfg.rule_span_frac_colour
        # flat: nearly all points within the tolerance of the median (tick marks along a traced frame are a few points)
        # and no excursion larger than a tick mark (a real trace with a small peak has one)
        bump = max(flat_tol, min(cfg.flat_tick_factor * ctx.tick_len, cfg.flat_bump_frac * ph))
        dv_abs, du_abs = np.abs(vv - np.median(vv)), np.abs(uu - np.median(uu))
        horiz = float(np.mean(dv_abs <= flat_tol)) >= cfg.flat_share and float(np.percentile(dv_abs, 99)) <= bump
        vert = float(np.mean(du_abs <= flat_tol)) >= cfg.flat_share and float(np.percentile(du_abs, 99)) <= bump
        on_frame = None
        if horiz and (uu.max() - uu.min()) >= cfg.frame_span_frac * pw and uu.size >= 3:
            vm = float(np.median(vv))
            if min(abs(vm - r) for r in frame_rows) <= near:
                on_frame = "horizontal"
        if vert and (vv.max() - vv.min()) >= cfg.frame_span_frac * ph and uu.size >= 3:
            um = float(np.median(uu))
            if min(abs(um - c) for c in frame_cols) <= near:
                on_frame = "vertical"
        if on_frame:
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_series_on_frame",
                    f"Series {g.sid} is a straight {on_frame} line lying on the plot frame or an axis line. It is the frame, not data.",
                    scope="series",
                    direction=on_frame,
                )
            )
        elif g.stype != "measured_marker" and ((horiz and (uu.max() - uu.min()) >= span_need * pw) or (vert and (vv.max() - vv.min()) >= span_need * ph)):
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_series_rule_like",
                    f"Series {g.sid} is entirely flat: a straight {'horizontal' if horiz else 'vertical'} line at one value over {100 * max(rec['u_span_frac'] if horiz else rec['v_span_frac'], 0):.0f}% of the plot, like a grid line, table rule, reference line or a bare baseline without its peaks. Check that it is data.",
                    scope="series",
                    direction="horizontal" if horiz else "vertical",
                )
            )
        rec["on_frame"] = on_frame
        # a measured trace is not a ruler-straight segment at an angle: that is an arrow, a box edge or a pointer
        already = any(f.code in ("audit_series_on_frame", "audit_series_rule_like") for f in out.series_flags.get(g.sid, []))
        if g.stype == "continuous_curve" and uu.size >= cfg.straight_min_points and not already and straight_ok:
            pts = np.vstack([uu, vv])
            pts = pts - pts.mean(axis=1, keepdims=True)
            _, vec = np.linalg.eigh(np.cov(pts))
            along = vec[:, 1] @ pts
            resid = float(np.percentile(np.abs(vec[:, 0] @ pts), 95))
            length = float(along.max() - along.min())
            rec["straight_resid_px"] = _r(resid, 2)
            angle = math.degrees(math.atan2(abs(vec[1, 1]), abs(vec[0, 1])))  # principal direction (du, dv): 0 = horizontal, 90 = vertical
            rec["straight_angle_deg"] = _r(angle)
            oblique = cfg.straight_angle_min <= angle <= 90.0 - cfg.straight_angle_min
            if oblique and resid <= max(cfg.straight_resid_min_px, cfg.straight_resid_strokes * g.stroke) and length >= cfg.straight_min_frac * math.hypot(pw, ph):
                out.series_flags.setdefault(g.sid, []).append(
                    make_flag(
                        "audit_series_straight",
                        f"Note (informational, not a review reason): series {g.sid} is a ruler-straight segment ({length:.0f} px long, within {resid:.1f} px of a line). A measured chromatogram trace is rarely straight: this may be an arrow, a box edge or a pointer drawn on the plot, or a fit or calibration line (for example log M from a light-scattering detector) that should be typed as such or read on a secondary axis.",
                        scope="series",
                        length_px=_r(length),
                        residual_px=_r(resid, 2),
                    )
                )
        rec["flat"] = "horizontal" if horiz else ("vertical" if vert else None)
        # curves that run round closed outlines revisit the same u many times
        if g.stype in CURVE_TYPES and uu.size >= 8:
            du = np.diff(uu)
            span = max(uu.max() - uu.min(), 1.0)
            ratio = float(np.abs(du).sum() / span)
            sig = du[np.abs(du) > 1.0]
            reversals = int(np.count_nonzero(np.diff(np.sign(sig)) != 0)) if sig.size > 1 else 0
            rec["u_path_ratio"] = _r(ratio, 3)
            rec["u_reversals"] = reversals
            # column tracing that hugs symbol outlines jumps up and down between neighbouring columns
            dv = np.diff(vv)
            big = max(cfg.zigzag_px, 2.0 * g.stroke)
            spikes = int(np.count_nonzero((np.abs(dv[:-1]) >= big) & (np.abs(dv[1:]) >= big) & (np.sign(dv[:-1]) != np.sign(dv[1:])))) if dv.size > 1 else 0
            rec["v_spikes"] = spikes
            if spikes >= cfg.zigzag_min and spikes >= cfg.zigzag_density * uu.size:
                boxes = []
                where = np.flatnonzero((np.abs(dv[:-1]) >= big) & (np.abs(dv[1:]) >= big) & (np.sign(dv[:-1]) != np.sign(dv[1:]))) + 1
                for k in where[: cfg.max_regions]:
                    boxes.append(_box((uu[k] - 6, vv[k] - 6, uu[k] + 6, vv[k] + 6)))
                out.series_flags.setdefault(g.sid, []).append(
                    make_flag(
                        "audit_series_zigzag",
                        f"Series {g.sid} jumps up and down by {big:.0f} px or more between neighbouring points {spikes} times. It probably hugs marker outlines, letters or a second curve instead of following one line.",
                        scope="series",
                        v_spikes=spikes,
                        n_points=int(uu.size),
                        boxes=boxes,
                    )
                )
                out.regions += [{"kind": "zigzag", "bbox": bb, "series_id": g.sid} for bb in boxes]
            if ratio >= cfg.loop_ratio and reversals >= cfg.loop_reversals:
                out.series_flags.setdefault(g.sid, []).append(
                    make_flag(
                        "audit_series_loops",
                        f"Series {g.sid} turns back along x {reversals} times (path {ratio:.1f}x its x span). It probably runs around marker outlines or letters rather than along one curve.",
                        scope="series",
                        u_path_ratio=_r(ratio, 2),
                        u_reversals=reversals,
                    )
                )
        per[g.sid] = rec
    # two series on the same ink
    dup = []
    for i in range(len(geos)):
        for j in range(i + 1, len(geos)):
            a, b = geos[i], geos[j]
            na, nb = int(a.ok.sum()), int(b.ok.sum())
            short, long_ = (a, b) if na <= nb else (b, a)
            n_short = min(na, nb)
            if n_short < cfg.duplicate_min_points:
                continue
            if short.stype == "measured_marker" and long_.stype != "measured_marker":
                continue  # markers sit on their connecting line by design
            if short.stype != "measured_marker" and long_.stype == "measured_marker":
                continue
            rr = np.clip(np.rint(short.v[short.ok]).astype(int), 0, ctx.h - 1)
            cc = np.clip(np.rint(short.u[short.ok]).astype(int), 0, ctx.w - 1)
            frac = float(long_.tight[rr, cc].mean())
            # differently coloured series that each sit on ink of their own colour are overlapping traces, not copies
            ca, cb = colours.get(short.sid), colours.get(long_.sid)
            if ca is not None and cb is not None and math.dist(ca, cb) > cfg.color_match:
                own_missing = (out.metrics.get("off_ink", {}).get(short.sid) or {}).get("own_colour_missing_frac", 0.0) or 0.0
                if own_missing < 0.5:
                    continue
            if frac >= cfg.duplicate_frac:
                dup.append((short.sid, long_.sid, frac))
                out.series_flags.setdefault(short.sid, []).append(
                    make_flag(
                        "audit_series_duplicate",
                        f"Series {short.sid} lies on the same ink as series {long_.sid} for {100 * frac:.0f}% of its points. One of them is probably a copy or a trace that jumped onto the other curve.",
                        scope="series",
                        other_series=long_.sid,
                        shared_frac=_r(frac, 3),
                    )
                )
    # one trace split in two: same colour, meeting end to end, x ranges side by side
    splits = []
    curves = [g for g in geos if g.stype in CURVE_TYPES and int(g.ok.sum()) >= cfg.duplicate_min_points]
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            a, b = curves[i], curves[j]
            ca, cb = colours.get(a.sid), colours.get(b.sid)
            if (ca is None) != (cb is None) or (ca is not None and math.dist(ca, cb) > cfg.split_color):
                continue
            ua, ub = a.u[a.ok], b.u[b.ok]
            overlap = min(ua.max(), ub.max()) - max(ua.min(), ub.min())
            shorter = min(ua.max() - ua.min(), ub.max() - ub.min())
            if overlap > cfg.split_overlap * max(shorter, 1.0):
                continue
            reach = cfg.split_gap_strokes * max(a.stroke, b.stroke) + cfg.explain_tol_px
            best = None
            for ea in a.ends:
                for eb in b.ends:
                    d = math.hypot(ea[0] - eb[0], ea[1] - eb[1])
                    if d <= reach + max(ea[2], eb[2]) and (best is None or d < best[0]):
                        best = (d, ea)
            if best is None:
                continue
            where = _box((best[1][0] - 8 + ctx.x0, best[1][1] - 8 + ctx.y0, best[1][0] + 8 + ctx.x0, best[1][1] + 8 + ctx.y0))
            splits.append((a.sid, b.sid))
            out.series_flags.setdefault(b.sid, []).append(
                make_flag(
                    "audit_series_split",
                    f"Series {a.sid} and {b.sid} have the same colour and meet end to end. They are probably one trace split in two, or a trace that changed curves where two curves meet.",
                    scope="series",
                    other_series=a.sid,
                    gap_px=_r(best[0]),
                    boxes=[where],
                )
            )
            out.regions.append({"kind": "split", "bbox": where, "series_id": b.sid})
    out.metrics["splits"] = [list(p) for p in splits]
    out.metrics["shapes"] = per
    out.metrics["duplicates"] = [{"series": a, "other": b, "shared_frac": _r(f, 3)} for a, b, f in dup]


def _check_counts(ctx: _Ctx, panel: Panel, geos: list[_Geo], marker_blobs: list[dict[str, Any]], blob_groups: list[dict[str, Any]], out: PanelAudit, cfg: AuditConfig) -> None:
    """Check 5: data series against legend entries; marker series against like symbols left in the plot."""
    n_data = sum(1 for s in panel.series if s.series_type != "connecting_line")  # fits have legend entries too
    # legend entries of this panel only (entries copied from other panels lie outside it), counted once per key
    bx = panel.bbox if panel.bbox and panel.bbox[2] > panel.bbox[0] else ctx.plot
    keys = set()
    for entry in panel.legend_entries or []:
        kb = entry.get("key_bbox") if isinstance(entry, dict) else None
        if not kb:
            continue
        cu, cv = 0.5 * (kb[0] + kb[2]), 0.5 * (kb[1] + kb[3])
        if not _credible_key(entry, ctx, cfg):
            continue  # a 'key' taller than a line of text is a heading or a word, not a symbol
        if bx[0] <= cu <= bx[2] and bx[1] <= cv <= bx[3]:
            keys.add(cv)
    # one entry per legend row (words of a label are sometimes read as extra keys in the same row);
    # a legend with two columns is undercounted, which only makes the check quieter
    rows_v = sorted(keys)
    n_entries = sum(1 for i, v in enumerate(rows_v) if i == 0 or v - rows_v[i - 1] > 0.5 * ctx.text_h)
    counts: dict[str, Any] = {"n_series": len(panel.series), "n_data_series": n_data, "n_legend_entries": n_entries if panel.legend_bbox or n_entries else None}
    if n_entries >= 2 and n_data < n_entries:
        out.panel_flags.append(
            make_flag(
                "audit_legend_count_mismatch",
                f"The legend has {n_entries} entries but only {n_data} series were exported. A series may be missing.",
                scope="panel",
                n_legend_entries=n_entries,
                n_data_series=n_data,
            )
        )
    per = {}
    for g in geos:
        if g.stype != "measured_marker":
            continue
        like = [b for b in marker_blobs if g.sid in b.get("matches_series", [])]
        n_exp = int(g.ok.sum())
        # touching markers of this colour merge into one blob: count them by area
        merged = 0
        merged_boxes = []
        area1 = _marker_area(ctx, panel, g, cfg)
        if area1 > 0:
            for b in blob_groups:
                if g.sid not in b.get("series_rgb_ok", []):
                    continue
                ratio = b["area"] / area1
                k = int(round(ratio))
                if k >= 2 and abs(ratio - k) <= cfg.merged_area_tol * k and max(b["h"], b["w"]) <= (k + 0.5) * g.marker + 2:
                    merged += k
                    merged_boxes.append(_fig_box(ctx, *b["bbox"]))
        n_like = len(like) + merged
        total = n_exp + n_like
        per[g.sid] = {"exported": n_exp, "like_symbols_unexplained": len(like), "in_merged_blobs": merged, "single_marker_area_px": _r(area1)}
        if n_like >= cfg.count_min_like and n_exp < cfg.marker_count_ratio * total:
            boxes = ([_fig_box(ctx, *b["bbox"]) for b in like] + merged_boxes)[: cfg.max_regions]
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_marker_count_low",
                    f"Series {g.sid} exports {n_exp} markers, but about {n_like} more symbols of the same size and colour are in the plot and are not explained by any series. Markers may be missed.",
                    scope="series",
                    exported=n_exp,
                    like_symbols=n_like,
                    boxes=boxes,
                )
            )
            out.regions += [{"kind": "missed_markers", "bbox": bb, "series_id": g.sid} for bb in boxes]
    counts["markers"] = per
    out.metrics["counts"] = counts


def _marker_area(ctx: _Ctx, panel: Panel, g: _Geo, cfg: AuditConfig) -> float:
    """Median ink area (px) of one exported marker of this series, in its colour."""
    s = next(x for x in panel.series if x.series_id == g.sid)
    mask = _colour_mask(ctx, tuple(s.color_rgb[:3]) if s.color_rgb is not None else None, cfg)
    r = 0.5 * g.marker + 1.0
    areas = []
    for i in np.flatnonzero(g.ok)[:50]:
        ci, cj = int(round(g.v[i])), int(round(g.u[i]))
        r0, r1 = max(int(ci - r), 0), min(int(ci + r) + 1, ctx.h)
        c0, c1 = max(int(cj - r), 0), min(int(cj + r) + 1, ctx.w)
        if r1 > r0 and c1 > c0:
            areas.append(int(mask[r0:r1, c0:c1].sum()))
    return float(np.median(areas)) if areas else 0.0


def _check_error_bars(ctx: _Ctx, panel: Panel, geos: list[_Geo], out: PanelAudit, cfg: AuditConfig) -> None:
    """Check 6: exported error extents with no stroke at the marker in the bar direction."""
    per = {}
    for s, g in zip(panel.series, geos):
        arrays = [(s.err_v_low, 0, 1), (s.err_v_high, 0, -1), (s.err_u_low, -1, 0), (s.err_u_high, 1, 0)]
        if all(a is None for a, _, _ in arrays):
            continue
        mask = _colour_mask(ctx, tuple(s.color_rgb[:3]) if s.color_rgb is not None else None, cfg)
        ii = mask  # tested with a one-pixel margin across the bar
        r_m = 0.5 * (g.marker or 0.0)
        tested = missing = 0
        bad_boxes = []
        for arr, du, dv in arrays:
            if arr is None:
                continue
            a = np.asarray(arr, dtype=float)
            if a.shape != g.u.shape:
                continue
            for i in np.flatnonzero(g.ok & np.isfinite(a)):
                ext = float(a[i])
                if ext <= r_m + cfg.bar_min_px:
                    continue
                tested += 1
                t = np.arange(r_m + 1.0, ext + 0.01, 1.0)
                uu = np.rint(g.u[i] + du * t).astype(int)
                vv = np.rint(g.v[i] + dv * t).astype(int)
                ok = (uu >= 0) & (uu < ctx.w) & (vv >= 0) & (vv < ctx.h)
                if not ok.any():
                    continue
                share = float(_any_near(ii, vv[ok], uu[ok], 1.0).mean())
                if share < cfg.bar_ink_frac:
                    missing += 1
                    if len(bad_boxes) < cfg.max_regions:
                        bad_boxes.append(_box((min(g.u[i], g.u[i] + du * ext) - 2 + ctx.x0, min(g.v[i], g.v[i] + dv * ext) - 2 + ctx.y0,
                                               max(g.u[i], g.u[i] + du * ext) + 2 + ctx.x0, max(g.v[i], g.v[i] + dv * ext) + 2 + ctx.y0)))
        per[g.sid] = {"bars_tested": tested, "bars_without_stroke": missing}
        if missing >= cfg.bar_flag_min and missing >= cfg.bar_flag_frac * max(tested, 1):
            out.series_flags.setdefault(g.sid, []).append(
                make_flag(
                    "audit_error_bar_no_stroke",
                    f"Series {g.sid}: {missing} of {tested} exported error bars have no drawn stroke along them. These error extents are probably invented; do not use them.",
                    scope="series",
                    bars_tested=tested,
                    bars_without_stroke=missing,
                    boxes=bad_boxes,
                )
            )
            out.regions += [{"kind": "error_bar_no_stroke", "bbox": bb, "series_id": g.sid} for bb in bad_boxes]
    out.metrics["error_bars"] = per


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------


def audit_panel(
    rgb: np.ndarray,
    panel: Panel,
    tokens: Sequence[TextToken] = (),
    cfg: Optional[AuditConfig] = None,
    exclude: Sequence[BBox] = (),
) -> PanelAudit:
    """Compare the exported series of ``panel`` with the ink of ``rgb`` and return metrics and flags.

    ``rgb`` is the H x W x 3 uint8 figure raster the series were extracted from;
    ``tokens`` are the known text tokens of the figure (incomplete); ``exclude``
    are boxes (figure px) that belong to other panels, such as insets of this one.
    The panel and its series are not modified.
    """
    cfg = cfg or AuditConfig()
    out = PanelAudit(panel_id=panel.panel_id)
    tokens = [t for t in (tokens or ()) if _trusted_token(t, cfg)]
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    ctx = _build_ctx(arr, panel, tokens, exclude, cfg)
    out.metrics["n_series"] = len(panel.series)
    if ctx is None:
        out.metrics["skipped"] = "plot area too small or missing"
        return out
    geos = [_geometry(ctx, s, cfg) for s in panel.series]
    for s, g in zip(panel.series, geos):
        if g.stype == "measured_marker":
            _add_connectors(ctx, s, g, cfg)
    marker_blobs, blob_groups = _check_unexplained(ctx, geos, panel, out, cfg)
    if geos:
        _check_off_ink(ctx, panel, geos, out, cfg)
        _check_on_text(ctx, panel, geos, tokens, out, cfg)
        _check_shapes(ctx, panel, geos, out, cfg)
        _check_error_bars(ctx, panel, geos, out, cfg)
    _check_counts(ctx, panel, geos, marker_blobs, blob_groups, out, cfg)
    out.metrics["n_flags"] = len(out.flags)
    return out


def attach_audit(panel: Panel, audit: PanelAudit) -> None:
    """Append the audit flags to the panel and its series (values are not touched)."""
    panel.flags.extend(audit.panel_flags)
    by_id = {s.series_id: s for s in panel.series}
    for sid, flags in audit.series_flags.items():
        if sid in by_id:
            by_id[sid].flags.extend(flags)
        else:
            panel.flags.extend(flags)


def summarise(audits: Sequence[Any]) -> dict[str, Any]:
    """Counts and a short list of reasons for one figure, to fill a 'look at the overlay first' field.

    Accepts PanelAudit objects or their ``to_dict()`` form (as stored in the metadata).
    """
    counts: dict[str, int] = {}
    reasons: list[str] = []
    n_flagged = n_errors = n_notes = 0
    for a in audits:
        if isinstance(a, PanelAudit):
            pid, flags = a.panel_id, [(f.code, f.severity, f.message) for f in a.flags]
        else:
            pid = a.get("panel_id")
            flags = [(f["code"], f["severity"], f.get("message", "")) for f in a.get("panel_flags", [])]
            flags += [(f["code"], f["severity"], f.get("message", "")) for fl in a.get("series_flags", {}).values() for f in fl]
        # informational notes (audit_series_straight) are counted but are no reason to look first
        if any(severity in ("warning", "error") for _, severity, _ in flags):
            n_flagged += 1
        for code, severity, message in flags:
            counts[code] = counts.get(code, 0) + 1
            n_errors += severity == "error"
            n_notes += severity == "info"
            if severity in ("warning", "error"):
                reasons.append(f"panel {pid}: {message.split('. ')[0]}")
    # errors first, then the rest in panel order
    reasons.sort(key=lambda text: 0 if any(k in text for k in ("legend key", "plot frame")) else 1)
    return {
        "look_at_overlay_first": n_flagged > 0,
        "n_panels": len(audits),
        "n_panels_flagged": n_flagged,
        "n_errors": n_errors,
        "n_notes": n_notes,
        "flag_counts": dict(sorted(counts.items())),
        "reasons": reasons[:8],
    }
