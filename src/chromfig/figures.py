"""Locate figures in a PDF: captions, figure regions, citing sentences and rendering.

The pipeline is caption-driven. Text lines are rebuilt from the text layer (or
OCR), then classified as page furniture, body text, captions or other text. A
low-resolution ink mask of the page with body text and captions removed yields
graphic components, which are matched to captions by a page-wide assignment.
Components nobody claims can still become figures, flagged ``no_caption_found``.
All page geometry is in display coordinates (see ``pdfio.py``).
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pymupdf
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from .flags import make_flag
from .models import BBox, FigureCandidate, FigureRaster, TextLine, TextToken
from .pdfio import (
    PagePath,
    PageImage,
    PdfIoConfig,
    from_reading_frame,
    page_images,
    page_is_scanned,
    page_paths,
    page_text_lines,
    page_words,
    pdf_health,
    render_gray,
    render_rgb,
    take_mupdf_warnings,
    text_layer_usable,
    to_reading_frame,
)

log = logging.getLogger(__name__)

KIND_FIGURE = "figure"
KIND_SCHEME = "scheme"
KIND_TABLE = "table"

_INFINITY = 1e9


@dataclass
class StageConfig:
    """Thresholds of the pipeline orchestration around each figure.

    A stick plot is recognised on the rendered panel: narrow vertical runs of ink rising
    from the x axis that hold nearly all the ink of a panel from which no series was
    recovered. Time limits apply to worker processes only (``workers`` above 1); they
    do not change digitized values, only whether a stuck figure is given up on.
    """

    stick_min_count: int = 8  # sticks needed before a panel can be called a stick plot
    stick_min_ink_share: float = 0.6  # share of the panel's ink lying in stick columns
    stick_min_ink_share_with_series: float = 0.12  # the same share for a panel from which series were traced (dev chromatograms: at most 0.035; mass spectra: 0.13-0.66) (fraction)
    stick_min_span: float = 0.2  # fraction of the plot width covered by the sticks
    stick_min_narrow_fraction: float = 0.6  # share of column groups that are narrow enough to be single sticks
    stick_anchor_fraction: float = 0.04  # a stick starts within this fraction of the plot height above the x axis
    stick_min_height_fraction: float = 0.05  # a stick is at least this tall, as a fraction of the plot height
    stick_max_width_factor: float = 2.5  # a stick is at most this many median stroke widths wide
    stick_min_contrast: float = 40.0  # grey levels between paper and ink below which ink is not trusted
    stick_roi_margin_px: int = 3  # columns and rows next to the axes that are left out of the check
    stick_min_height_px: int = 5  # shortest stick, in pixels (guard at low resolution)
    stick_min_width_floor_px: float = 4.0  # the width limit of a stick is at least this wide
    stick_row_gap_px: int = 2  # gaps this small inside a stick are bridged (anti-aliasing and JPEG noise)
    figure_timeout_s: float = 300.0  # a worker that has made no progress on one figure for this long is stopped (0 disables)
    locate_timeout_s: float = 600.0  # the same limit for finding the figures of one PDF (0 disables)
    # Status and review rule (pipeline.panel_outcome)
    trusted_fit_min_ticks: int = 4  # labelled ticks in a fit from which a single misread label would show as an outlier (count)
    review_low_confidence_share: float = 0.5  # share of a series' points flagged low_confidence that asks for review (fraction)
    # Plots that are not single-valued x-y plots (pipeline._note_perspective_stack, _drop_drawn_shapes)
    perspective_min_traces: int = 6  # curves needed before a stack can be judged a perspective (3D) drawing (count)
    perspective_min_rank_corr: float = 0.85  # |Spearman rho| between a curve's baseline height and its start (or end) column (dimensionless)
    perspective_min_shift: float = 0.05  # sideways shift of the stack from the lowest to the highest baseline (fraction of plot width)
    perspective_min_rise: float = 0.15  # spread of the baselines (fraction of plot height)
    perspective_end_tol: float = 0.03  # a whole trace starts and ends this close to its own baseline (fraction of plot height)
    ruled_line_flat_px: float = 1.5  # a curve whose rows vary by no more than this is a straight horizontal rule (px)
    ruled_line_min_length_px: float = 30.0  # shorter flat pieces are not considered (px)
    ruled_line_end_tol_px: float = 3.0  # rules sharing both ends within this distance belong to one table or box (px)
    ruled_line_max_span: float = 0.9  # rules spanning more of the plot width than this may be baselines and are kept (fraction of plot width)
    outline_max_span: float = 0.3  # closed outlines (ellipses drawn round a feature) are sought among traces at most this wide (fraction of plot width)
    outline_colour_tol: float = 60.0  # the two arcs of one outline differ in colour by at most this (RGB distance)


@dataclass
class FigureConfig:
    """Thresholds for figure location. Lengths in em are relative to the document's body text size."""

    pdfio: PdfIoConfig = field(default_factory=PdfIoConfig)
    stage: StageConfig = field(default_factory=StageConfig)  # orchestration around each figure (see pipeline.py)

    # Page furniture
    furniture_band_fraction: float = 0.085  # outer fraction of the page height searched for running heads and folios
    furniture_side_fraction: float = 0.05  # outer fraction of the page width searched for rotated side strips
    repeat_min_pages_short: int = 2  # pages a line must repeat on to be furniture, short documents
    repeat_min_pages_long: int = 3  # same, for documents of at least long_document_pages pages
    long_document_pages: int = 10
    furniture_image_repeat: int = 3  # an image placed on at least this many pages is furniture

    # Body text recognition
    body_long_line_fraction: float = 0.68  # a line at least this fraction of the column width is "long"
    body_single_line_min_words: int = 8  # words a lone long line needs to count as body text
    body_min_chars_for_column_stats: int = 40  # lines with fewer characters do not inform the column width
    heading_min_size_ratio: float = 0.93  # headings are at least this large relative to the body size
    body_size_min_ratio: float = 0.65  # a lone line this much smaller than the body size is not body text
    body_size_max_ratio: float = 1.6  # or this much larger

    # Captions
    caption_gap_em: float = 0.75  # vertical gap between successive caption lines
    caption_size_tolerance: float = 0.22  # relative font size change that ends a caption
    caption_indent_tolerance_em: float = 3.5  # horizontal drift allowed for caption continuation lines
    fuzzy_label_distance: int = 1  # edit distance allowed for OCR-damaged caption words on noisy pages
    caption_min_text_chars: int = 3  # a caption on a clean page needs this much text after its label
    caption_body_lines: int = 8  # with at least this many lines in body type, a "caption" is a paragraph
    caption_body_size_ratio: float = 0.96

    # Low-resolution layout analysis
    layout_dpi: float = 100.0
    ink_contrast: float = 0.2  # fraction below the paper level that counts as ink
    mask_pad_pt: float = 1.0  # padding around masked text lines
    page_margin_blank_fraction: float = 0.012  # outer page strip ignored (scan edges)
    atom_dilate_pt: float = 2.5  # dilation radius that fuses glyphs, ticks and strokes into components
    big_long_side_pt: float = 34.0  # one connected stroke at least this long on one side is graphic evidence
    big_short_side_pt: float = 7.0  # and at least this long on the other (rules fail this test)
    core_max_text_fraction: float = 0.85  # components that are this much known text are not graphics
    min_image_side_pt: float = 30.0  # images smaller than this on either side are inline symbols
    min_image_side_px: int = 30  # likewise in stored pixels
    image_edge_blank_px: int = 2

    # Pairing captions and components
    min_x_overlap_fraction: float = 0.3  # horizontal overlap of a caption and a component
    caption_max_gap_em: float = 22.0  # farthest component a caption can claim
    table_max_gap_em: float = 7.0  # tables are text; a table caption only claims nearby components
    table_row_gap_em: float = 2.2  # vertical gap that ends the text rows of a table body
    table_cell_graphic_max_em: float = 7.0  # a graphic up to this tall in a row gap is a table cell (a drawn structure), not a figure
    table_stop_core_height_em: float = 7.0  # a graphic at least this tall ends a table walking downward
    unmatched_cost_em: float = 10.0  # price of leaving a component or a caption unpaired
    figure_below_penalty_em: float = 2.5  # extra cost when a figure's component is below its caption
    table_above_penalty_em: float = 4.0  # extra cost when a table's component is above its caption
    side_caption_penalty_em: float = 7.0  # extra cost when the caption sits beside the component
    side_caption_max_gap_em: float = 3.5
    side_caption_max_overlap_em: float = 4.0  # a side caption may overlap the component by this much
    side_caption_min_y_overlap: float = 0.3  # fraction of the shorter item's height
    panel_max_gap_em: float = 4.0  # components this close with nothing in between form one figure
    side_panel_gap_fraction: float = 0.5  # a panel beside a captioned region and under its caption joins across a gap up to this share of the narrower panel's width
    side_panel_min_caption_overlap: float = 0.8  # share of that panel's width lying under the caption's span
    label_attach_em: float = 1.6  # labels this close to a figure belong to it
    rotated_label_attach_em: float = 4.0  # rotated labels (y-axis titles) may sit further out
    label_attach_rounds: int = 3
    rule_max_thickness_pt: float = 2.5  # thinner components can be layout rules
    rule_max_overhang_pt: float = 6.0  # thin lines reaching further than this past a figure are layout rules
    bbox_pad_pt: float = 2.0
    image_pad_pt: float = 0.25  # image rectangles need no padding beyond rounding
    max_trim_fraction: float = 0.3  # a blocking line never trims away more than this share of a region

    # Figures without captions
    free_min_width_pt: float = 110.0
    free_min_height_pt: float = 70.0
    free_min_page_fraction: float = 0.03
    free_min_paths: int = 25  # vector paths needed for an uncaptioned vector figure
    free_max_rule_fraction: float = 0.8  # higher shares of rules mean a table, not a figure
    free_scan_min_page_fraction: float = 0.05
    banner_pages: int = 3  # mastheads occur on this many leading pages (cover pages are common)
    banner_top_fraction: float = 0.3  # graphics centred above this page fraction can be mastheads
    banner_max_height_fraction: float = 0.24  # banners are shorter than this fraction of the page height
    cross_page_min_page_fraction: float = 0.35  # orphan captions may claim a region this large on a facing page

    # Storage and rendering
    scan_cover_fraction: float = 0.85
    raster_cover_fraction: float = 0.6  # image coverage above which a region is stored as a raster
    mixed_cover_fraction: float = 0.08
    render_floor_dpi: float = 300.0
    render_vector_dpi: float = 600.0
    render_max_dpi: float = 800.0
    # Largest figure raster (pixels). A whole A4 or Letter page at the 800 dpi ceiling is 60-62 Mpx, so
    # journal figures never reach it; a 2000 x 2000 pt poster page at 600 dpi (278 Mpx, 0.8 GB per RGB
    # copy) is rendered at about 288 dpi instead, with the flag render_resolution_reduced.
    render_max_pixels: float = 64e6
    low_res_floor_dpi: float = 150.0
    rotated_text_min_lines: int = 4  # rotated lines needed to call a figure landscape from its text
    max_mentions_per_figure: int = 40


# ---------------------------------------------------------------------------
# Rectangle helpers
# ---------------------------------------------------------------------------


def _width(b: BBox) -> float:
    return b[2] - b[0]


def _height(b: BBox) -> float:
    return b[3] - b[1]


def _area(b: BBox) -> float:
    return max(0.0, _width(b)) * max(0.0, _height(b))


def _union(boxes: Iterable[BBox]) -> BBox:
    items = list(boxes)
    return (
        min(b[0] for b in items),
        min(b[1] for b in items),
        max(b[2] for b in items),
        max(b[3] for b in items),
    )


def _intersection(a: BBox, b: BBox) -> BBox:
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _overlap_area(a: BBox, b: BBox) -> float:
    return _area(_intersection(a, b))


def _pad(b: BBox, pad: float) -> BBox:
    return (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)


def _x_overlap(a: BBox, b: BBox) -> float:
    return min(a[2], b[2]) - max(a[0], b[0])


def _y_overlap(a: BBox, b: BBox) -> float:
    return min(a[3], b[3]) - max(a[1], b[1])


def _center(b: BBox) -> tuple[float, float]:
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


def _gap(a: BBox, b: BBox) -> float:
    """Euclidean-style separation of two boxes (0 when they touch or overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


# ---------------------------------------------------------------------------
# Internal page model
# ---------------------------------------------------------------------------


@dataclass
class _DocStats:
    body_size: float
    column_width: float


@dataclass
class _Caption:
    kind: str  # figure | scheme | table
    number: str  # as normalised for keys: "6", "S3", "6a"
    label: str  # as printed: "Fig. 6"
    text: str  # complete, whitespace-normalised
    lines: list[TextLine]
    bbox: BBox
    rotation: int
    repaired: bool  # True when the label had to be repaired from OCR noise


@dataclass
class _Page:
    index: int
    page: pymupdf.Page
    size: tuple[float, float]
    lines: list[TextLine]
    images: list[PageImage]
    scanned: bool
    usable_text: bool
    ocr_attempted: bool = False
    ocr_failed: bool = False
    ocr_switched_off: bool = False  # with ocr_failed: no reader was given at all (OCR off), not an engine that was not found
    column_width: float = 0.0
    content: BBox = (0.0, 0.0, 0.0, 0.0)  # page area without running heads and folios
    captions: list[_Caption] = field(default_factory=list)
    table_lines: set[int] = field(default_factory=set)  # ids of text lines belonging to table bodies
    table_extents: list[BBox] = field(default_factory=list)  # regions occupied by tables
    _paths: Optional[list[PagePath]] = None

    @property
    def ocr_used(self) -> bool:
        return any(line.source == "ocr" for line in self.lines)

    @property
    def noisy_text(self) -> bool:
        """True when the text layer comes from a scan or OCR and may contain recognition errors."""
        return self.scanned or self.ocr_used

    @property
    def paths(self) -> list[PagePath]:
        if self._paths is None:
            self._paths = page_paths(self.page)
        return self._paths


@dataclass
class _Atom:
    """A connected group of page ink."""

    bbox: BBox
    core: bool  # holds an embedded image or a long connected stroke
    has_image: bool
    ink: int
    text_ink: int
    image_bbox: Optional[BBox] = None  # union of the embedded images inside this atom
    rotated_text: bool = False  # holds a text line printed sideways, for example a y-axis title


@dataclass
class _Region:
    atoms: list[_Atom]
    caption: Optional[_Caption] = None

    @property
    def bbox(self) -> BBox:
        return _union(a.bbox for a in self.atoms)

    @property
    def has_image(self) -> bool:
        return any(a.has_image for a in self.atoms)

    @property
    def image_bbox(self) -> Optional[BBox]:
        boxes = [a.image_bbox for a in self.atoms if a.image_bbox is not None]
        return _union(boxes) if boxes else None


# ---------------------------------------------------------------------------
# Loading pages and document statistics
# ---------------------------------------------------------------------------


def _load_page(page: pymupdf.Page, cfg: FigureConfig) -> _Page:
    """Collect the cheap per-page facts: text lines, images and the scan test."""
    size = (page.rect.width, page.rect.height)
    images = page_images(page)
    scanned = page_is_scanned(images, page.rect, cfg.scan_cover_fraction)
    lines = page_text_lines(page, None, cfg.pdfio)
    usable = text_layer_usable(lines, scanned, cfg.pdfio)
    return _Page(page.number, page, size, lines, images, scanned, usable, content=(0.0, 0.0, size[0], size[1]))


def _document_stats(pages: Sequence[_Page], cfg: FigureConfig) -> _DocStats:
    """Estimate the body font size and the usual column width across the document."""
    sizes: list[tuple[float, int]] = []
    widths: list[float] = []
    for info in pages:
        for line in info.lines:
            if line.rotation != 0 or len(line.text) < cfg.body_min_chars_for_column_stats:
                continue
            sizes.append((round(line.size, 1), len(line.text)))
            widths.append(_width(line.bbox_pt))
    if not sizes:
        return _DocStats(body_size=10.0, column_width=240.0)
    tally: dict[float, int] = {}
    for size, weight in sizes:
        tally[size] = tally.get(size, 0) + weight
    body_size = max(sorted(tally), key=lambda s: tally[s])
    return _DocStats(body_size=float(body_size), column_width=float(np.percentile(widths, 60)))


def _mark_furniture(pages: Sequence[_Page], cfg: FigureConfig) -> None:
    """Mark repeated running heads, folios and side strips as header_footer lines."""
    min_pages = cfg.repeat_min_pages_long if len(pages) >= cfg.long_document_pages else cfg.repeat_min_pages_short
    seen: dict[str, set[int]] = {}
    keyed: list[tuple[_Page, TextLine, str]] = []
    for info in pages:
        for line in info.lines:
            key = _furniture_key(line, info, cfg)
            if key is not None:
                seen.setdefault(key, set()).add(info.index)
                keyed.append((info, line, key))
    for info, line, key in keyed:
        if len(seen[key]) >= min_pages:
            line.kind = "header_footer"
    for info in pages:
        if info.noisy_text:
            _mark_furniture_by_position(info, cfg)
        info.content = _content_box(info, cfg)


def _furniture_key(line: TextLine, info: _Page, cfg: FigureConfig) -> Optional[str]:
    """Key identifying a line that sits in a page margin band, or None."""
    frame = to_reading_frame(line.bbox_pt, line.rotation, info.size)
    if line.rotation == 0:
        frame_height, band = info.size[1], cfg.furniture_band_fraction * info.size[1]
    else:
        frame_height, band = info.size[0], cfg.furniture_side_fraction * info.size[0]
    if frame[3] <= band:
        side = "top"
    elif frame[1] >= frame_height - band:
        side = "bottom"
    else:
        return None
    if _LABEL_RE.match(line.text):
        return None
    letters = "".join(ch for ch in line.text.lower() if ch.isalpha())
    if len(letters) >= 3:
        return f"{line.rotation}|{side}|{letters}"
    if any(ch.isdigit() for ch in line.text) and len(line.text) <= 8:
        return f"{line.rotation}|{side}|#{round(frame[1] / 8.0)}"
    return None


def _mark_furniture_by_position(info: _Page, cfg: FigureConfig) -> None:
    """On scans the same running head reads differently per page; use position alone."""
    upright = [ln for ln in info.lines if ln.rotation == 0]
    if not upright:
        return
    height = info.size[1]
    band = cfg.furniture_band_fraction * height
    top_y = min(ln.bbox_pt[1] for ln in upright)
    bottom_y = max(ln.bbox_pt[3] for ln in upright)
    for line in upright:
        y0, y1 = line.bbox_pt[1], line.bbox_pt[3]
        first_row = y0 <= top_y + 0.6 * line.size and y1 <= band
        last_row = y1 >= bottom_y - 0.6 * line.size and y0 >= height - band
        if (first_row or last_row) and line.kind == "unknown":
            line.kind = "header_footer"


def _content_box(info: _Page, cfg: FigureConfig) -> BBox:
    """The page area inside the running heads and folios."""
    width, height = info.size
    x0, y0, x1, y1 = 0.0, 0.0, width, height
    for line in info.lines:
        if line.kind != "header_footer":
            continue
        b = line.bbox_pt
        if line.rotation == 0:
            if b[3] <= 0.5 * height:
                y0 = max(y0, b[3])
            else:
                y1 = min(y1, b[1])
        elif b[2] <= 0.5 * width:
            x0 = max(x0, b[2])
        else:
            x1 = min(x1, b[0])
    return (x0, y0, x1, y1)


def _is_figure_image(image: PageImage, cfg: FigureConfig) -> bool:
    """True for images large enough to be figure content rather than inline symbols."""
    return (
        min(_width(image.bbox), _height(image.bbox)) >= cfg.min_image_side_pt
        and max(image.width_px, image.height_px) >= cfg.min_image_side_px
    )


def _repeated_image_xrefs(pages: Sequence[_Page], cfg: FigureConfig) -> set[int]:
    """Image xrefs drawn on many pages: logos and side strips."""
    counts: dict[int, int] = {}
    for info in pages:
        for xref in {im.xref for im in info.images if im.xref}:
            counts[xref] = counts.get(xref, 0) + 1
    return {xref for xref, count in counts.items() if count >= cfg.furniture_image_repeat}


# ---------------------------------------------------------------------------
# Body text and captions
# ---------------------------------------------------------------------------

_SECTION_WORDS = re.compile(
    r"^(abstract|introduction|experimental|materials and methods|results|results and discussion|discussion|"
    r"conclusions?|acknowledge?ments?|references|summary)\b",
    re.I,
)
_NUMBER_WORD = re.compile(r"^[-−–]?\d+(?:[.,]\d+)*%?$")
_NUMBERED_HEADING = re.compile(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][a-z]")
_ALL_CAPS_HEADING = re.compile(r"^[A-Z][A-Z ,\-]{9,}$")


def _is_heading(line: TextLine, stats: _DocStats, cfg: FigureConfig) -> bool:
    """Recognise a section heading on a single line."""
    if line.size < cfg.heading_min_size_ratio * stats.body_size:
        return False
    text = line.text
    return bool(_SECTION_WORDS.match(text) or _NUMBERED_HEADING.match(text) or _ALL_CAPS_HEADING.match(text))


def _inside_figure_image(line: TextLine, info: _Page, cfg: FigureConfig) -> bool:
    """True when a text line lies on a figure-sized image of a born-digital page."""
    area = max(_area(line.bbox_pt), 1e-6)
    for image in info.images:
        if not _is_figure_image(image, cfg):
            continue
        if _area(image.bbox) >= cfg.scan_cover_fraction * info.size[0] * info.size[1]:
            continue
        if _overlap_area(line.bbox_pt, image.bbox) / area >= 0.6:
            return True
    return False


def _mark_body(info: _Page, stats: _DocStats, cfg: FigureConfig) -> None:
    """Assign kind "body" (or "other") to text lines, block by block."""
    widths = [
        _width(ln.bbox_pt)
        for ln in info.lines
        if ln.rotation == 0 and len(ln.text) >= cfg.body_min_chars_for_column_stats
    ]
    info.column_width = float(np.percentile(widths, 60)) if len(widths) >= 8 else stats.column_width
    blocks: dict[int, list[TextLine]] = {}
    for line in info.lines:
        if line.kind in ("header_footer", "caption"):
            continue
        if _inside_figure_image(line, info, cfg):
            line.kind = "other"
            continue
        blocks.setdefault(line.block_id, []).append(line)
    for block_lines in blocks.values():
        long_lines = [
            ln for ln in block_lines
            if _reading_length(ln) >= cfg.body_long_line_fraction * info.column_width and not _is_number_row(ln)
        ]
        n_lines = len(block_lines)
        if n_lines >= 2:
            is_body = len(long_lines) >= max(1, 0.5 * n_lines)
        else:
            is_body = (
                bool(long_lines)
                and len(block_lines[0].text.split()) >= cfg.body_single_line_min_words
                and _has_body_size(block_lines[0], stats, cfg)
            )
        if not is_body and n_lines == 1 and _is_heading(block_lines[0], stats, cfg):
            is_body = True
        for line in block_lines:
            line.kind = "body" if is_body else "other"


def _has_body_size(line: TextLine, stats: _DocStats, cfg: FigureConfig) -> bool:
    """True when a line's font size is near the body size (OCR noise can report wild sizes)."""
    return cfg.body_size_min_ratio <= line.size / max(stats.body_size, 1e-3) <= cfg.body_size_max_ratio


def _reading_length(line: TextLine) -> float:
    """Length of a line along its reading direction."""
    return _width(line.bbox_pt) if line.rotation == 0 else _height(line.bbox_pt)


def _is_number_row(line: TextLine) -> bool:
    """True for a row of bare numbers, such as the tick labels of an x axis, which is not prose."""
    words = line.text.split()
    return len(words) >= 3 and all(_NUMBER_WORD.match(word) is not None for word in words)


_FIGURE_WORDS = {"figure": KIND_FIGURE, "fig": KIND_FIGURE, "abbildung": KIND_FIGURE, "abb": KIND_FIGURE, "bild": KIND_FIGURE}
_SCHEME_WORDS = {"scheme": KIND_SCHEME, "schema": KIND_SCHEME}
_TABLE_WORDS = {"table": KIND_TABLE, "tab": KIND_TABLE, "tabelle": KIND_TABLE}
_LABEL_WORDS = {**_FIGURE_WORDS, **_SCHEME_WORDS, **_TABLE_WORDS}

_NUMBER_PATTERN = r"(?:[Ss]\s?)?(?:\d{1,3}(?:[.\-–]\d{1,3})+|\d{1,3}[A-Za-z]?)"
_LABEL_RE = re.compile(
    r"^[^\w(]{0,3}(?P<word>figure|fig|abbildung|abb|bild|scheme|schema|table|tabelle|tab)(?P<dot>\s?\.)?\s*"
    r"(?P<num>" + _NUMBER_PATTERN + r"|(?-i:[lIO][lIO0-9]{0,2})|(?-i:[IVXLC]{1,5}))(?![\w])",
    re.I,
)
_FUZZY_HEAD_RE = re.compile(r"^[^\w(]{0,3}(?P<word>[A-Za-z~'`!|]{3,9})(?P<dot>\s?\.)?\s*(?P<num>[\dlIOoSZ|!]{1,3}[a-zA-Z]?)(?![\w])")
_LEADER_RE = re.compile(r"\.{3,}\s*\d+\s*$")
_OCR_DIGITS = str.maketrans({"l": "1", "I": "1", "|": "1", "!": "1", "O": "0", "o": "0", "S": "5", "Z": "2"})
_CONFUSABLE_NUMBER = re.compile(r"[0-9lIO]+")

_MENTION_WORDS = (
    "and|or|to|in|of|for|on|at|with|by|from|as|is|are|was|were|be|been|has|have|had|can|could|may|might|will|would|"
    "should|shows?|showed|shown|depict\\w*|present\\w*|illustrat\\w*|display\\w*|demonstrat\\w*|reveal\\w*|indicat\\w*|"
    "summari[sz]\\w*|compar\\w*|contain\\w*|represent\\w*|gives?|gave|plots?|reports?|confirm\\w*|suggest\\w*|provid\\w*|"
    "also|clearly|that|which|where|when|while|but|the|an|we|it|this|these|above|below|left|right|top|bottom|then|thus|however"
)
_MENTION_NEXT = re.compile(r"^(?:[,;)\]]|a\s+[a-z]{3,}|(?:" + _MENTION_WORDS + r")\b)")
_PANEL_PREFIX = re.compile(r"^\(?[a-zA-Z]\)\s+")
_SENTENCE_END = (".", ":", ";", "!", "?")


@dataclass
class _Label:
    kind: str
    number: str
    label: str
    rest: str
    repaired: bool


def _levenshtein(a: str, b: str, limit: int) -> int:
    """Edit distance, cut off above ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        current = [i]
        for j, ch_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ch_a != ch_b)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _normalise_number(raw: str) -> str:
    """Canonical form of a caption number: no spaces, supplementary ``S`` in upper case."""
    compact = re.sub(r"\s", "", raw).replace("–", "-")
    return "S" + compact[1:] if compact[:1] in "sS" else compact


def _repair_number(raw: str, noisy: bool) -> tuple[str, bool]:
    """Caption number with I/l read as 1 and O as 0, and whether a misreading was repaired.

    A lone "I" means 1 as a misread digit and as a Roman numeral, so it is converted
    on any page but counts as a repair only on noisy pages. "II" is a misread 11 only
    on a noisy page; "III" and other Roman numerals stay as printed.
    """
    number = _normalise_number(raw)
    if number.isdigit() or _CONFUSABLE_NUMBER.fullmatch(number) is None:
        return number, False
    if set(number) == {"I"}:
        if len(number) == 1:
            return "1", noisy
        if len(number) > 2 or not noisy:
            return number, False
    return number.translate(_OCR_DIGITS), True


def _parse_label(text: str, noisy: bool, cfg: FigureConfig) -> Optional[_Label]:
    """Parse a caption label at the start of a line, tolerating OCR damage on noisy pages."""
    match = _LABEL_RE.match(text)
    if match is not None and match.group("num")[:1] in "sS" and match.start("num") == match.end("word"):
        # "Figs 3" or "Figures 3": the "s" ends a plural word and is not the supplementary prefix of
        # "Fig. S3" / "Figure S3", which is set off by a dot or a space. A plural never starts a caption.
        return None
    if match is not None:
        word = match.group("word").lower()
        kind = _LABEL_WORDS[word]
        number, repaired = _repair_number(match.group("num"), noisy)
        return _Label(kind, number, text[: match.end("num")].strip(), text[match.end("num") :], repaired)
    if not noisy:
        return None
    match = _FUZZY_HEAD_RE.match(text)
    if match is None:
        return None
    word = re.sub(r"[^a-z]", "", match.group("word").lower())
    for target in ("figure", "scheme", "table"):
        if len(word) >= len(target) - 1 and _levenshtein(word, target, cfg.fuzzy_label_distance) <= cfg.fuzzy_label_distance:
            raw = match.group("num").translate(_OCR_DIGITS)
            if not raw[:1].isdigit():
                return None
            canonical = "Figure" if target == "figure" else target.capitalize()
            return _Label(_LABEL_WORDS[target], _normalise_number(raw), f"{canonical} {raw}", text[match.end("num") :], True)
    return None


def _line_above(line: TextLine, info: _Page) -> Optional[TextLine]:
    """The closest line directly above ``line`` in its reading frame, if near enough."""
    frame = to_reading_frame(line.bbox_pt, line.rotation, info.size)
    best: Optional[TextLine] = None
    best_gap = math.inf
    for other in info.lines:
        if other is line or other.rotation != line.rotation:
            continue
        candidate = to_reading_frame(other.bbox_pt, other.rotation, info.size)
        gap = frame[1] - candidate[3]
        if gap > 0.8 * max(line.size, other.size) or gap < -0.75 * max(line.size, other.size):
            continue
        overlap = _x_overlap(frame, candidate)
        if overlap < 0.3 * min(_width(frame), _width(candidate)):
            continue
        if gap < best_gap:
            best_gap = gap
            best = other
    return best


def _is_mention(label: _Label, line: TextLine, info: _Page) -> bool:
    """Reject in-text references that happen to start a line ("Fig. 3 shows ...")."""
    rest = label.rest.strip()
    head = _PANEL_PREFIX.sub("", rest)
    if _MENTION_NEXT.match(rest) or _MENTION_NEXT.match(head):
        return True
    if _LEADER_RE.search(rest):
        return True
    previous = _line_above(line, info)
    if previous is None or previous.kind != "body":
        return False
    if previous.text.rstrip().endswith(_SENTENCE_END):
        return False
    # Caption text is usually smaller than body text; equal size and shared alignment mean running text.
    same_size = abs(previous.size - line.size) <= 0.06 * max(previous.size, line.size)
    frame = to_reading_frame(line.bbox_pt, line.rotation, info.size)
    above = to_reading_frame(previous.bbox_pt, previous.rotation, info.size)
    aligned = abs(frame[0] - above[0]) <= 1.5 * line.size
    return same_size and aligned


def _lines_below(line: TextLine, info: _Page) -> list[TextLine]:
    """Lines of the same rotation below ``line``, nearest first."""
    frame = to_reading_frame(line.bbox_pt, line.rotation, info.size)
    below: list[tuple[float, float, TextLine]] = []
    for other in info.lines:
        if other is line or other.rotation != line.rotation:
            continue
        candidate = to_reading_frame(other.bbox_pt, other.rotation, info.size)
        if candidate[1] >= frame[1] + 0.3 * line.size:
            below.append((candidate[1], candidate[0], other))
    below.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in below]


def _caption_lines(first: TextLine, info: _Page, label: _Label, stats: _DocStats, cfg: FigureConfig) -> list[TextLine]:
    """Follow a caption from its first line through the lines that continue it."""
    members = [first]
    frame_first = to_reading_frame(first.bbox_pt, first.rotation, info.size)
    x0, x1 = frame_first[0], frame_first[2]
    indent = cfg.caption_indent_tolerance_em * stats.body_size
    size_ref = first.size
    while True:
        current = members[-1]
        frame_current = to_reading_frame(current.bbox_pt, current.rotation, info.size)
        chosen: Optional[TextLine] = None
        for other in _lines_below(current, info):
            frame_other = to_reading_frame(other.bbox_pt, other.rotation, info.size)
            gap = frame_other[1] - frame_current[3]
            if gap > cfg.caption_gap_em * max(current.size, other.size):
                break
            if _x_overlap(frame_other, (x0, 0.0, max(x1, frame_current[2]), 0.0)) <= 0:
                continue
            if frame_other[0] < x0 - indent:
                continue
            chosen = other
            break
        if chosen is None or chosen.kind == "header_footer":
            break
        if abs(chosen.size - size_ref) > cfg.caption_size_tolerance * size_ref:
            break
        if _parse_label(chosen.text, info.noisy_text, cfg) is not None:
            parsed = _parse_label(chosen.text, info.noisy_text, cfg)
            if parsed is not None and not _is_mention(parsed, chosen, info):
                break
        frame_chosen = to_reading_frame(chosen.bbox_pt, chosen.rotation, info.size)
        x0 = min(x0, frame_chosen[0])
        x1 = max(x1, frame_chosen[2])
        members.append(chosen)
        if len(members) > 40:
            break
    return members


def join_wrapped_lines(texts: Sequence[str]) -> str:
    """Join text lines into one string, repairing words hyphenated at line ends."""
    out = ""
    for text in texts:
        piece = " ".join(text.split())
        if not piece:
            continue
        if not out:
            out = piece
            continue
        if out.endswith("-") and piece[:1].islower():
            head_match = re.search(r"([A-Za-z]+)-$", out)
            head = head_match.group(1) if head_match else ""
            if len(head) >= 3 and head.islower():
                out = out[:-1] + piece
            else:
                out += piece
        elif out.endswith("-") and piece[:1].isalnum():
            out += piece
        else:
            out += " " + piece
    return out


def _detect_captions(info: _Page, stats: _DocStats, cfg: FigureConfig) -> None:
    """Find caption lines on a page, resolve their extent and mark them."""
    ordered = sorted(info.lines, key=lambda ln: (ln.rotation, ln.bbox_pt[1], ln.bbox_pt[0]))
    noisy = info.noisy_text
    consumed: set[int] = set()
    for line in ordered:
        if id(line) in consumed or line.kind == "header_footer":
            continue
        if not noisy and _inside_figure_image(line, info, cfg):
            continue
        label = _parse_label(line.text, noisy, cfg)
        if label is None or _is_mention(label, line, info):
            continue
        members = _caption_lines(line, info, label, stats, cfg)
        if len(members) == 1 and not noisy and sum(ch.isalnum() for ch in label.rest) < cfg.caption_min_text_chars:
            continue  # a bare "Fig. 3" is a table cell or stray reference, not a caption
        if len(members) >= cfg.caption_body_lines and line.size >= cfg.caption_body_size_ratio * stats.body_size:
            continue  # a long passage in body type is a paragraph that happens to start with the label
        for member in members:
            member.kind = "caption"
            consumed.add(id(member))
        info.captions.append(
            _Caption(
                kind=label.kind,
                number=label.number,
                label=label.label,
                text=join_wrapped_lines([m.text for m in members]),
                lines=members,
                bbox=_union(m.bbox_pt for m in members),
                rotation=line.rotation,
                repaired=label.repaired,
            )
        )
    _resolve_duplicate_captions(info)


def _mark_table_bodies(info: _Page, atoms: Sequence[_Atom], em: float, cfg: FigureConfig) -> None:
    """Record the text rows under each table caption and the extent of the whole table.

    Walking down from the caption stops at a gap, or at a large graphic: a figure
    placed directly below a table is not table content.
    """
    info.table_lines = set()
    info.table_extents = []
    large_cores = [a for a in atoms if a.core and _height(a.bbox) >= cfg.table_stop_core_height_em * em]
    cell_graphics = [a for a in atoms if a.core and _height(a.bbox) < cfg.table_cell_graphic_max_em * em]
    for caption in info.captions:
        if caption.kind != KIND_TABLE:
            continue
        cap = to_reading_frame(caption.bbox, caption.rotation, info.size)
        below = [
            (to_reading_frame(ln.bbox_pt, caption.rotation, info.size), ln)
            for ln in info.lines
            if ln.rotation == caption.rotation and ln.kind in ("other", "unknown") and id(ln) not in info.table_lines
        ]
        below = sorted(
            (item for item in below if item[0][1] >= cap[3] - 0.5 * em), key=lambda item: (item[0][1], item[0][0])
        )
        extent = list(cap)
        for frame, line in below:
            if frame[1] - extent[3] > cfg.table_row_gap_em * em and not _gap_holds_table_cell(extent, frame, cell_graphics, caption.rotation, info.size, em):
                break
            if any(_contains_center(a.bbox, line.bbox_pt) for a in large_cores):
                break
            if frame[2] < extent[0] - 3.0 * em:
                continue
            info.table_lines.add(id(line))
            extent = [min(extent[0], frame[0]), extent[1], max(extent[2], frame[2]), max(extent[3], frame[3])]
        info.table_extents.append(from_reading_frame(tuple(extent), caption.rotation, info.size))


def _gap_holds_table_cell(extent: Sequence[float], next_row: BBox, cell_graphics: Sequence[_Atom], rotation: int, page_size: tuple[float, float], em: float) -> bool:
    """True when a small graphic fills the vertical gap below ``extent`` above the next text row.

    Tables whose rows hold drawn structures have row gaps as tall as the structure. The
    graphic must lie under the table's columns; a figure below the table is taller
    than the limit and has already ended the walk.
    """
    gap_top, gap_bottom = extent[3], next_row[1]
    for atom in cell_graphics:
        frame = to_reading_frame(atom.bbox, rotation, page_size)
        overlaps_gap = frame[3] > gap_top + 0.25 * em and frame[1] < gap_bottom - 0.25 * em
        under_table = frame[0] >= extent[0] - 3.0 * em and frame[2] <= extent[2] + 3.0 * em
        if overlaps_gap and under_table:
            return True
    return False


def _caption_body(caption: _Caption) -> str:
    """The caption text after its label, without the label's own punctuation."""
    return caption.text[len(caption.label) :].strip(" .:;")


def _resolve_duplicate_captions(info: _Page) -> None:
    """Merge a bare caption label with the full caption of the same number on the page.

    A few layouts print "Fig. 5" under the figure and the full caption further
    down. The bare label, sitting at the figure, stays the anchor for pairing and
    takes over the full text. Genuine repeats keep both captions.
    """
    groups: dict[tuple[str, str], list[_Caption]] = {}
    for caption in info.captions:
        groups.setdefault((caption.kind, _base_number(caption.number)), []).append(caption)
    dropped: set[int] = set()
    for group in groups.values():
        if len(group) < 2:
            continue
        full = [c for c in group if _caption_body(c)]
        bare = [c for c in group if not _caption_body(c)]
        if bare and full:
            source = max(full, key=lambda c: len(_caption_body(c)))
            bare[0].text = f"{bare[0].label} {_caption_body(source)}"
            dropped.add(id(source))  # its lines stay marked as caption text
            dropped.update(id(c) for c in bare[1:])
    info.captions = [c for c in info.captions if id(c) not in dropped]


# ---------------------------------------------------------------------------
# Low-resolution layout analysis
# ---------------------------------------------------------------------------


def _page_needs_layout(info: _Page, repeated: set[int], cfg: FigureConfig) -> bool:
    """Skip rendering for pages that have neither captions nor graphic content."""
    if info.captions or info.scanned:
        return True
    if any(_is_figure_image(im, cfg) and im.xref not in repeated for im in info.images):
        return True
    return len(info.paths) >= cfg.free_min_paths


def _blank_text(ink: np.ndarray, boxes: Iterable[BBox], scale: float, pad_pt: float) -> None:
    """Clear ink under the given boxes (points) in place."""
    height, width = ink.shape
    for box in boxes:
        x0 = max(0, int(math.floor((box[0] - pad_pt) * scale)))
        y0 = max(0, int(math.floor((box[1] - pad_pt) * scale)))
        x1 = min(width, int(math.ceil((box[2] + pad_pt) * scale)))
        y1 = min(height, int(math.ceil((box[3] + pad_pt) * scale)))
        if x1 > x0 and y1 > y0:
            ink[y0:y1, x0:x1] = False


def _page_ink(info: _Page, repeated: set[int], cfg: FigureConfig) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Return a page ink mask without text furniture, plus the image rectangles to paint (pixels)."""
    gray = render_gray(info.page, cfg.layout_dpi)
    paper = float(np.percentile(gray, 92))
    ink = gray.astype(np.float32) < paper * (1.0 - cfg.ink_contrast)
    scale = cfg.layout_dpi / 72.0
    margin = int(round(cfg.page_margin_blank_fraction * min(ink.shape)))
    if margin > 0:
        ink[:margin, :] = ink[-margin:, :] = False
        ink[:, :margin] = ink[:, -margin:] = False
    keep = [ln.bbox_pt for ln in info.lines if ln.kind in ("body", "caption", "header_footer")]
    _blank_text(ink, keep, scale, cfg.mask_pad_pt)
    x0, y0, x1, y1 = info.content
    ink[: int(math.floor(y0 * scale)), :] = False
    ink[int(math.ceil(y1 * scale)) :, :] = False
    ink[:, : int(math.floor(x0 * scale))] = False
    ink[:, int(math.ceil(x1 * scale)) :] = False
    painted: list[tuple[int, int, int, int]] = []
    for image in info.images:
        if not _is_figure_image(image, cfg) or image.xref in repeated:
            continue
        if info.scanned and image.xref == 0:
            continue  # transparent overlays such as highlights on a scanned page
        if _area(image.bbox) >= cfg.scan_cover_fraction * info.size[0] * info.size[1]:
            continue
        cx, cy = _center(image.bbox)
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        ix0, iy0 = int(round(image.bbox[0] * scale)), int(round(image.bbox[1] * scale))
        ix1, iy1 = int(round(image.bbox[2] * scale)), int(round(image.bbox[3] * scale))
        painted.append((ix0, iy0, ix1, iy1))
    return ink, painted


def _merge_rects(rects: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Merge overlapping pixel rectangles (image placements of one figure)."""
    merged: list[tuple[int, int, int, int]] = []
    for rect in sorted(rects):
        x0, y0, x1, y1 = rect
        keep: list[tuple[int, int, int, int]] = []
        for other in merged:
            if min(x1, other[2]) > max(x0, other[0]) and min(y1, other[3]) > max(y0, other[1]):
                x0, y0, x1, y1 = min(x0, other[0]), min(y0, other[1]), max(x1, other[2]), max(y1, other[3])
            else:
                keep.append(other)
        merged = keep + [(x0, y0, x1, y1)]
    return sorted(merged)


def _find_atoms(info: _Page, repeated: set[int], cfg: FigureConfig) -> list[_Atom]:
    """Group page ink into atoms: components after a small dilation, plus one per embedded image."""
    ink, painted = _page_ink(info, repeated, cfg)
    scale = cfg.layout_dpi / 72.0
    atoms: list[_Atom] = []
    image_rects = _merge_rects(painted)
    for x0, y0, x1, y1 in image_rects:
        rect = (x0 / scale, y0 / scale, x1 / scale, y1 / scale)
        atoms.append(_Atom(rect, True, True, (x1 - x0) * (y1 - y0), 0, image_bbox=rect))
        ring = cfg.image_edge_blank_px  # anti-aliased image edges must not become separate components
        ink[max(0, y0 - ring) : y1 + ring, max(0, x0 - ring) : x1 + ring] = False
    if not ink.any():
        atoms.sort(key=lambda a: (a.bbox[1], a.bbox[0], a.bbox[3], a.bbox[2]))
        return atoms
    radius = max(1, int(round(cfg.atom_dilate_pt * scale)))
    fused = ndi.maximum_filter(ink.astype(np.uint8), size=2 * radius + 1) > 0
    atom_labels, n_atoms = ndi.label(fused, structure=np.ones((3, 3), dtype=int))
    connected, n_connected = ndi.label(ink, structure=np.ones((3, 3), dtype=int))
    long_side = cfg.big_long_side_pt * scale
    short_side = cfg.big_short_side_pt * scale
    has_big = np.zeros(n_atoms + 1, dtype=bool)
    objects = ndi.find_objects(connected)
    atom_of_component = ndi.maximum(atom_labels, connected, index=np.arange(1, n_connected + 1)).astype(int)
    for index, slices in enumerate(objects):
        h = slices[0].stop - slices[0].start
        w = slices[1].stop - slices[1].start
        if max(h, w) >= long_side and min(h, w) >= short_side:
            has_big[atom_of_component[index]] = True
    text_mask = np.zeros_like(ink)
    text_boxes = [ln.bbox_pt for ln in info.lines if ln.kind not in ("body", "caption", "header_footer")]
    _mark_boxes(text_mask, text_boxes, scale, cfg.mask_pad_pt)
    rotated_lines = [ln for ln in info.lines if ln.rotation != 0 and ln.kind not in ("body", "caption", "header_footer")]
    ink_labels = atom_labels * ink
    atom_slices = ndi.find_objects(ink_labels, max_label=n_atoms)
    ink_counts = np.bincount(ink_labels.ravel(), minlength=n_atoms + 1)
    text_counts = np.bincount(ink_labels[text_mask].ravel(), minlength=n_atoms + 1)
    for index, slices in enumerate(atom_slices, start=1):
        if slices is None:
            continue
        y0, y1 = slices[0].start, slices[0].stop
        x0, x1 = slices[1].start, slices[1].stop
        bbox = (x0 / scale, y0 / scale, x1 / scale, y1 / scale)
        text_share = text_counts[index] / max(1, ink_counts[index])
        core = bool(has_big[index]) and text_share < cfg.core_max_text_fraction
        rotated = any(_contains_center(_pad(bbox, 2.0), line.bbox_pt) for line in rotated_lines)
        atoms.append(_Atom(bbox, core, False, int(ink_counts[index]), int(text_counts[index]), rotated_text=rotated))
    atoms.sort(key=lambda a: (a.bbox[1], a.bbox[0], a.bbox[3], a.bbox[2]))
    return atoms


def _mark_boxes(mask: np.ndarray, boxes: Iterable[BBox], scale: float, pad_pt: float) -> None:
    """Set the mask under the given boxes (points) in place."""
    height, width = mask.shape
    for box in boxes:
        x0 = max(0, int(math.floor((box[0] - pad_pt) * scale)))
        y0 = max(0, int(math.floor((box[1] - pad_pt) * scale)))
        x1 = min(width, int(math.ceil((box[2] + pad_pt) * scale)))
        y1 = min(height, int(math.ceil((box[3] + pad_pt) * scale)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True


class _Blockers:
    """Lines that end a figure region: body text and captions."""

    def __init__(self, lines: Sequence[TextLine]) -> None:
        self.lines = list(lines)
        self.boxes = np.array([ln.bbox_pt for ln in lines], dtype=float).reshape(-1, 4)

    def between(self, a: BBox, b: BBox, ignore: Sequence[TextLine] = ()) -> bool:
        """True when a blocking line lies in the gap between two boxes."""
        if len(self.lines) == 0:
            return False
        gap = _gap_rect(a, b)
        if gap is None:
            return False
        x0, y0, x1, y1 = gap
        boxes = self.boxes
        hits = (boxes[:, 0] < x1) & (boxes[:, 2] > x0) & (boxes[:, 1] < y1) & (boxes[:, 3] > y0)
        if not hits.any():
            return False
        ignored = {id(line) for line in ignore}
        return any(hits[i] and id(self.lines[i]) not in ignored for i in range(len(self.lines)))


def _gap_rect(a: BBox, b: BBox) -> Optional[BBox]:
    """The rectangle between two boxes, narrowed to their common span when they overlap on an axis."""
    x_overlap = _x_overlap(a, b)
    y_overlap = _y_overlap(a, b)
    if x_overlap > 0 and y_overlap > 0:
        return None
    if x_overlap > 0:
        x0, x1 = max(a[0], b[0]), min(a[2], b[2])
    else:
        x0, x1 = min(a[2], b[2]), max(a[0], b[0])
    if y_overlap > 0:
        y0, y1 = max(a[1], b[1]), min(a[3], b[3])
    else:
        y0, y1 = min(a[3], b[3]), max(a[1], b[1])
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Assigning components to captions
# ---------------------------------------------------------------------------


def _pair_cost(
    bbox: BBox, caption: _Caption, info: _Page, blockers: _Blockers, em: float, cfg: FigureConfig
) -> float:
    """Cost of pairing a graphic component with a caption; infinity when impossible."""
    rotation = caption.rotation
    frame = to_reading_frame(bbox, rotation, info.size)
    cap = to_reading_frame(caption.bbox, rotation, info.size)
    x_overlap = _x_overlap(frame, cap)
    narrower = min(_width(frame), _width(cap))
    tolerance = 0.6 * em
    max_gap = (cfg.table_max_gap_em if caption.kind == KIND_TABLE else cfg.caption_max_gap_em) * em
    if x_overlap >= cfg.min_x_overlap_fraction * narrower and x_overlap > 0:
        above = frame[3] <= cap[1] + tolerance
        below = frame[1] >= cap[3] - tolerance
        if not above and not below:
            # An image rectangle can run under its caption; only trust its centre for the side.
            above = _center(frame)[1] < _center(cap)[1]
            below = not above
        if above:
            gap = max(0.0, cap[1] - frame[3])
            penalty = cfg.table_above_penalty_em * em if caption.kind == KIND_TABLE else 0.0
        else:
            gap = max(0.0, frame[1] - cap[3])
            penalty = cfg.figure_below_penalty_em * em if caption.kind == KIND_FIGURE else 0.0
        if gap > max_gap or blockers.between(bbox, caption.bbox, caption.lines):
            return _INFINITY
        return gap + penalty
    y_overlap = _y_overlap(frame, cap)
    if caption.kind != KIND_TABLE and y_overlap >= cfg.side_caption_min_y_overlap * min(_height(frame), _height(cap)):
        gap = max(cap[0] - frame[2], frame[0] - cap[2])
        # Legends can overlap the caption's column slightly, hence the negative lower limit.
        if -cfg.side_caption_max_overlap_em * em <= gap <= cfg.side_caption_max_gap_em * em and not blockers.between(
            bbox, caption.bbox, caption.lines
        ):
            return max(0.0, gap) + cfg.side_caption_penalty_em * em
    return _INFINITY


def _can_join(
    atom: _Atom, region: _Region, info: _Page, blockers: _Blockers, em: float, cfg: FigureConfig
) -> bool:
    """Decide whether a loose core component is another piece of a captioned figure.

    Pieces within ``panel_max_gap_em`` join when nothing blocks them. A piece further
    away still joins when the layout says it is a side-by-side panel of the same figure:
    it stands beside the region at the same height (in the caption's reading frame), lies
    mostly under the caption's span, and the gap is at most ``side_panel_gap_fraction`` of
    the narrower of the two (gutters between panels of one figure are narrower than the
    panels; the gap between two separate figures in two columns is ruled out by the
    caption span, because each of those figures has its own, narrower caption).
    """
    bbox = region.bbox
    gap = _gap(atom.bbox, bbox)
    caption = region.caption
    if gap > cfg.panel_max_gap_em * em and (caption is None or not _side_panel(atom, region, info, em, cfg, gap)):
        return False
    ignore = caption.lines if caption is not None else ()
    if blockers.between(atom.bbox, bbox, ignore):
        return False
    if caption is None:
        return True
    rotation = caption.rotation
    frame = to_reading_frame(atom.bbox, rotation, info.size)
    cap = to_reading_frame(caption.bbox, rotation, info.size)
    region_frame = to_reading_frame(bbox, rotation, info.size)
    # A piece on the other side of the caption belongs to something else.
    if (_center(region_frame)[1] < _center(cap)[1]) != (_center(frame)[1] < _center(cap)[1]):
        return False
    # The piece must lie under the caption's span, or beside the region it extends.
    corridor = (cap[0] - 0.6 * em, cap[2] + 0.6 * em)
    in_corridor = min(frame[2], corridor[1]) - max(frame[0], corridor[0]) >= 0.2 * _width(frame)
    beside_region = _y_overlap(frame, region_frame) >= 0.5 * min(_height(frame), _height(region_frame))
    # Table captions are often much narrower than their tables, so their pieces need no corridor.
    return in_corridor or beside_region or caption.kind == KIND_TABLE


def _side_panel(atom: _Atom, region: _Region, info: _Page, em: float, cfg: FigureConfig, gap: float) -> bool:
    """True when a component further than the panel gap is a side-by-side panel of a captioned region."""
    caption = region.caption
    if caption is None or caption.kind == KIND_TABLE:
        return False
    rotation = caption.rotation
    frame = to_reading_frame(atom.bbox, rotation, info.size)
    region_frame = to_reading_frame(region.bbox, rotation, info.size)
    cap = to_reading_frame(caption.bbox, rotation, info.size)
    if _x_overlap(frame, region_frame) > 0:
        return False  # above or below the region, not beside it
    if _y_overlap(frame, region_frame) < 0.5 * min(_height(frame), _height(region_frame)):
        return False
    corridor = (cap[0] - 0.6 * em, cap[2] + 0.6 * em)
    under_caption = min(frame[2], corridor[1]) - max(frame[0], corridor[0])
    if _caption_names_panels(caption.text):
        # The caption itself says the figure has several panels; it need only reach over this one.
        if under_caption <= 0:
            return False
    elif under_caption < cfg.side_panel_min_caption_overlap * _width(frame):
        return False
    return gap <= cfg.side_panel_gap_fraction * min(_width(frame), _width(region_frame))


def _solve_assignment(cost: np.ndarray, unmatched_cost: float) -> list[tuple[int, int]]:
    """Minimum-cost matching in which any row or column may stay unmatched at a fixed price."""
    n_rows, n_cols = cost.shape
    size = n_rows + n_cols
    full = np.full((size, size), _INFINITY * 2.0)
    full[:n_rows, :n_cols] = np.minimum(cost, _INFINITY)
    full[:n_rows, n_cols:] = np.where(np.eye(n_rows, dtype=bool), unmatched_cost, _INFINITY * 2.0)
    full[n_rows:, :n_cols] = np.where(np.eye(n_cols, dtype=bool), unmatched_cost, _INFINITY * 2.0)
    full[n_rows:, n_cols:] = 0.0
    rows, cols = linear_sum_assignment(full)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if r < n_rows and c < n_cols and cost[r, c] < _INFINITY]


def _assign_regions(
    atoms: list[_Atom], info: _Page, blockers: _Blockers, pair_blockers: _Blockers, cfg: FigureConfig, em: float
) -> tuple[list[_Region], list[_Atom]]:
    """Match core components to captions and grow captions over related components."""
    cores = [a for a in atoms if a.core]
    regions: list[_Region] = []
    used: set[int] = set()
    if cores and info.captions:
        cost = np.array(
            [[_pair_cost(a.bbox, cap, info, pair_blockers, em, cfg) for cap in info.captions] for a in cores],
            dtype=float,
        )
        by_caption: dict[int, _Region] = {}
        for row, col in _solve_assignment(cost, cfg.unmatched_cost_em * em):
            region = _Region([cores[row]], info.captions[col])
            by_caption[col] = region
            used.add(id(cores[row]))
        regions = [by_caption[k] for k in sorted(by_caption)]
        changed = True
        while changed:
            changed = False
            for atom in cores:
                if id(atom) in used:
                    continue
                joinable = [r for r in regions if _can_join(atom, r, info, blockers, em, cfg)]
                if joinable:
                    best = min(joinable, key=lambda r: _gap(atom.bbox, r.bbox))
                    best.atoms.append(atom)
                    used.add(id(atom))
                    changed = True
    return regions, [a for a in cores if id(a) not in used]


def _attach_labels(
    atoms: list[_Atom], regions: list[_Region], blockers: _Blockers, em: float, page_size: tuple[float, float], cfg: FigureConfig
) -> None:
    """Attach small nearby components (tick labels, axis titles, legends) to regions."""
    loose = [a for a in atoms if not a.core]
    for _ in range(cfg.label_attach_rounds):
        attached_any = False
        for atom in list(loose):
            best: Optional[_Region] = None
            best_gap = math.inf
            reach = (cfg.rotated_label_attach_em if atom.rotated_text else cfg.label_attach_em) * em
            for region in regions:
                if not _label_side_allowed(atom.bbox, region, page_size) or _is_decorative_rule(atom.bbox, region.bbox, cfg):
                    continue
                gap = _gap(atom.bbox, region.bbox)
                if gap <= best_gap and gap <= reach:
                    ignore = region.caption.lines if region.caption is not None else ()
                    if not blockers.between(atom.bbox, region.bbox, ignore):
                        best = region
                        best_gap = gap
            if best is not None:
                best.atoms.append(atom)
                loose.remove(atom)
                attached_any = True
        if not attached_any:
            break


def _is_decorative_rule(bbox: BBox, region_bbox: BBox, cfg: FigureConfig) -> bool:
    """True for a thin straight line that sticks out past the figure: a layout rule, not an axis."""
    thickness = min(_width(bbox), _height(bbox))
    if thickness > cfg.rule_max_thickness_pt:
        return False
    if _width(bbox) >= _height(bbox):
        overhang = max(region_bbox[0] - bbox[0], bbox[2] - region_bbox[2])
    else:
        overhang = max(region_bbox[1] - bbox[1], bbox[3] - region_bbox[3])
    return overhang > cfg.rule_max_overhang_pt


def _label_side_allowed(bbox: BBox, region: _Region, page_size: tuple[float, float]) -> bool:
    """A label must lie on the same side of the region's caption as the region itself."""
    caption = region.caption
    if caption is None:
        return True
    rotation = caption.rotation
    cap = to_reading_frame(caption.bbox, rotation, page_size)
    atom = to_reading_frame(bbox, rotation, page_size)
    reg = to_reading_frame(region.bbox, rotation, page_size)
    cap_centre = _center(cap)[1]
    return (_center(atom)[1] < cap_centre) == (_center(reg)[1] < cap_centre)


def _group_free_atoms(atoms: list[_Atom], blockers: _Blockers, em: float, cfg: FigureConfig) -> list[_Region]:
    """Merge leftover core components into uncaptioned regions."""
    regions: list[_Region] = []
    for atom in atoms:
        joined: Optional[_Region] = None
        for region in regions:
            if _gap(atom.bbox, region.bbox) <= cfg.panel_max_gap_em * em and not blockers.between(atom.bbox, region.bbox):
                joined = region
                break
        if joined is None:
            regions.append(_Region([atom]))
        else:
            joined.atoms.append(atom)
    return regions


def _free_region_box(region: _Region) -> BBox:
    """The box of an uncaptioned region; embedded images are trusted over surrounding page text."""
    return region.image_bbox if region.has_image and region.image_bbox is not None else region.bbox


@dataclass(frozen=True)
class _FreeVerdict:
    """Why an uncaptioned region was accepted or rejected."""

    accepted: bool
    plot_sized: bool  # large enough to be a plot (passes the size limits)
    code: str = ""  # reason code when rejected (see UnplacedItem.reason_code)
    reason: str = ""


def _is_table_rule(path: PagePath, em: float) -> bool:
    """A thin, straight, axis-parallel path at least one text height long.

    Tick marks are drawn shorter than the text of their labels (typically 2-6 pt, below
    one body em of 8.5-10.5 pt); every table rule borders a cell that holds at least one
    line of text, so it is at least one em long. Counting ticks as rules made plots with
    many ticks look like tables.
    """
    if path.has_curve or path.has_diagonal:
        return False
    thin = min(_width(path.bbox), _height(path.bbox))
    long_side = max(_width(path.bbox), _height(path.bbox))
    return thin <= 1.5 and long_side >= em


def _free_region_verdict(region: _Region, info: _Page, cfg: FigureConfig, em: float) -> _FreeVerdict:
    """Decide whether an uncaptioned region is a real figure (not a logo, banner or table)."""
    bbox = _free_region_box(region)
    width, height = _width(bbox), _height(bbox)
    page_area = info.size[0] * info.size[1]
    if width < cfg.free_min_width_pt or height < cfg.free_min_height_pt:
        return _FreeVerdict(False, False, "too_small", "smaller than the minimum size of an uncaptioned figure")
    if _area(bbox) < cfg.free_min_page_fraction * page_area:
        return _FreeVerdict(False, False, "too_small", "smaller than the minimum page share of an uncaptioned figure")
    is_top_band = _center(bbox)[1] < cfg.banner_top_fraction * info.size[1]
    if info.index < cfg.banner_pages and is_top_band and height < cfg.banner_max_height_fraction * info.size[1]:
        # journal mastheads and title blocks on the first pages
        return _FreeVerdict(False, True, "masthead_band", "a short graphic at the top of one of the first pages, taken for a journal masthead or title block")
    if region.has_image:
        return _FreeVerdict(True, True)
    if info.scanned:
        if _area(bbox) >= cfg.free_scan_min_page_fraction * page_area:
            return _FreeVerdict(True, True)
        return _FreeVerdict(False, True, "scan_region_small", "a graphic on a scanned page smaller than the minimum page share for scanned figures")
    inside = [p for p in info.paths if _contains_center(bbox, p.bbox)]
    if len(inside) < cfg.free_min_paths:
        return _FreeVerdict(False, True, "few_vector_paths", f"only {len(inside)} vector paths, fewer than the {cfg.free_min_paths} required for an uncaptioned vector figure")
    rules = sum(1 for p in inside if _is_table_rule(p, em))
    if rules >= cfg.free_max_rule_fraction * len(inside):
        return _FreeVerdict(False, True, "table_like_rules", f"{rules} of {len(inside)} vector paths are long thin rules, as in a table")
    return _FreeVerdict(True, True)


def _accept_free_region(region: _Region, info: _Page, cfg: FigureConfig, em: float = 10.0) -> bool:
    """Decide whether an uncaptioned region is a real figure (not a logo, banner or table)."""
    return _free_region_verdict(region, info, cfg, em).accepted


def _contains_center(outer: BBox, inner: BBox) -> bool:
    cx, cy = _center(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _clip_region(region: _Region, info: _Page, cfg: FigureConfig) -> BBox:
    """Pad a region and trim it so that it excludes body text, captions and furniture."""
    only_images = all(atom.has_image for atom in region.atoms)
    x0, y0, x1, y1 = _pad(_free_region_box(region), cfg.image_pad_pt if only_images else cfg.bbox_pad_pt)
    cx0, cy0, cx1, cy1 = info.content
    box: list[float] = [max(x0, cx0), max(y0, cy0), min(x1, cx1), min(y1, cy1)]
    for line in info.lines:
        if line.kind not in ("body", "caption", "header_footer"):
            continue
        b = line.bbox_pt
        overlap_x = min(box[2], b[2]) - max(box[0], b[0])
        overlap_y = min(box[3], b[3]) - max(box[1], b[1])
        if overlap_x <= 0 or overlap_y <= 0:
            continue
        options = [
            (b[3] - box[1], 1, b[3]),  # move the top edge down past the line
            (box[3] - b[1], 3, b[1]),  # move the bottom edge up
            (b[2] - box[0], 0, b[2]),  # move the left edge right
            (box[2] - b[0], 2, b[0]),  # move the right edge left
        ]
        lengths = [box[3] - box[1], box[3] - box[1], box[2] - box[0], box[2] - box[0]]
        best = min(zip(options, lengths), key=lambda item: item[0][0] / max(item[1], 1e-6))
        (removed, side, value), length = best
        if removed <= cfg.max_trim_fraction * length:
            box[side] = value
    return (box[0], box[1], box[2], box[3])


# ---------------------------------------------------------------------------
# Building candidates
# ---------------------------------------------------------------------------


def _storage_facts(bbox: BBox, info: _Page, cfg: FigureConfig) -> tuple[str, Optional[float], int, int]:
    """Return (storage, native_dpi, n_images, n_vector_paths) for a region."""
    region_area = max(_area(bbox), 1e-6)
    page_area = info.size[0] * info.size[1]
    placed: list[PageImage] = []
    for image in info.images:
        if not _is_figure_image(image, cfg):
            continue
        if _area(image.bbox) >= cfg.scan_cover_fraction * page_area:
            continue
        if _overlap_area(bbox, image.bbox) >= 0.5 * _area(image.bbox):
            placed.append(image)
    n_paths = sum(1 for p in info.paths if _contains_center(bbox, p.bbox))
    cover = min(1.0, sum(_overlap_area(bbox, im.bbox) for im in placed) / region_area)
    if cover >= cfg.raster_cover_fraction:
        dominant = max(placed, key=lambda im: (_overlap_area(bbox, im.bbox), im.xref))
        return "raster_embedded", _dpi_or_none(dominant), len(placed), n_paths
    if info.scanned:
        page_image = max(info.images, key=lambda im: (_area(im.bbox), im.xref))
        return "scanned_page", _dpi_or_none(page_image), 1 + len(placed), n_paths
    if cover >= cfg.mixed_cover_fraction:
        dominant = max(placed, key=lambda im: (_overlap_area(bbox, im.bbox), im.xref))
        return "mixed", _dpi_or_none(dominant), len(placed), n_paths
    if n_paths > 0:
        return "vector", None, len(placed), n_paths
    return "unknown", None, len(placed), n_paths


def _dpi_or_none(image: PageImage) -> Optional[float]:
    return image.dpi if image.dpi > 0 else None


def _figure_rotation(bbox: BBox, info: _Page, caption: Optional[_Caption], cfg: FigureConfig) -> int:
    """The rotation of a figure on the page, from its caption or the text inside it."""
    if caption is not None and caption.rotation in (90, 270):
        return caption.rotation
    counts = {0: 0, 90: 0, 270: 0}
    for line in info.lines:
        if _contains_center(bbox, line.bbox_pt):
            counts[line.rotation] += 1
    rotated = max((90, 270), key=lambda r: (counts[r], r))
    if counts[rotated] >= cfg.rotated_text_min_lines and counts[rotated] >= 2 * counts[0]:
        return rotated
    return 0


def _make_candidate(
    bbox: BBox,
    info: _Page,
    pdf_path: str,
    caption: Optional[_Caption],
    cfg: FigureConfig,
    extra_flags: Sequence[Any] = (),
) -> FigureCandidate:
    """Create a FigureCandidate with storage details and quality flags."""
    storage, native_dpi, n_images, n_paths = _storage_facts(bbox, info, cfg)
    rotation = _figure_rotation(bbox, info, caption, cfg)
    flags = list(extra_flags)
    if caption is None:
        flags.append(make_flag("no_caption_found"))
    if storage == "scanned_page":
        flags.append(make_flag("scanned_source"))
    if native_dpi is not None and native_dpi < cfg.low_res_floor_dpi:
        flags.append(make_flag("low_resolution_source", dpi=round(native_dpi, 1)))
    if rotation:
        flags.append(make_flag("rotated_figure", rotation=rotation))
    if info.ocr_used:
        flags.append(make_flag("page_ocr_used"))
    if info.ocr_failed:
        # Say only what is known: without a reader OCR was switched off; with a reader that is not
        # available, its engine was not found. Either way the page's text could not be read.
        if info.ocr_switched_off:
            flags.append(make_flag(
                "ocr_disabled",
                "OCR was switched off (no OCR reader was used); this page has no usable text layer, so its text could not be read.",
            ))
        else:
            flags.append(make_flag(
                "ocr_unavailable",
                "The OCR engine was not found; this page has no usable text layer, so its text could not be read.",
            ))
    if caption is not None and caption.repaired:
        flags.append(make_flag("caption_match_uncertain", "The caption label was repaired from OCR noise."))
    cand = FigureCandidate(
        figure_key="",
        pdf_path=pdf_path,
        page_number=info.index + 1,
        page_size_pt=info.size,
        bbox_pt=bbox,
        figure_label=caption.label if caption is not None else None,
        figure_number=caption.number if caption is not None else None,
        caption=caption.text if caption is not None else "",
        caption_bbox_pt=caption.bbox if caption is not None else None,
        storage=storage,
        native_dpi=native_dpi,
        n_images=n_images,
        n_vector_paths=n_paths,
        is_scheme=caption is not None and caption.kind == KIND_SCHEME,
        rotation=rotation,
        flags=flags,
    )
    cap_flag = _render_cap_flag(cand, cfg)  # decided here so that the flag travels with the candidate
    if cap_flag is not None:
        cand.flags.append(cap_flag)
    return cand


def _assign_keys(candidates: list[FigureCandidate]) -> None:
    """Give each candidate a unique, file-name-safe key."""
    used: set[str] = set()
    unnumbered: dict[int, int] = {}
    for cand in candidates:
        page_prefix = f"p{cand.page_number:03d}"
        if cand.figure_number is None:
            unnumbered[cand.page_number] = unnumbered.get(cand.page_number, 0) + 1
            base = f"{page_prefix}_unnumbered{unnumbered[cand.page_number]:02d}"
        else:
            number = cand.figure_number.lower().replace(".", "_")
            match = re.fullmatch(r"(s?)(\d+)(.*)", number)
            if match:
                number = f"{match.group(1)}{int(match.group(2)):02d}{match.group(3)}"
            base = f"{page_prefix}_{'scheme' if cand.is_scheme else 'fig'}{number}"
        key, suffix = base, 2
        while key in used:
            key = f"{base}_{suffix}"
            suffix += 1
        used.add(key)
        cand.figure_key = key


# ---------------------------------------------------------------------------
# Mentions
# ---------------------------------------------------------------------------

_ABBREVIATIONS = {
    "fig", "figs", "eq", "eqs", "ref", "refs", "no", "nos", "vol", "vols", "pp", "ca", "approx", "cf", "vs", "al",
    "etc", "dr", "prof", "mr", "mrs", "sect", "sec", "chap", "tab", "e.g", "i.e", "resp", "ed", "eds",
}
_SENTENCE_BREAK = re.compile(r"[.!?]+[\"')\]]*\s+(?=[A-Z(\[\d])")
_CITATION_RE = re.compile(
    r"\b(?P<word>figs?|figures?|schemes?)\b\.?\s*"
    r"(?P<list>(?:s\s?)?\d+(?:\.\d+)*[a-z]?"
    r"(?:\s*(?:,|and|&|to|-|–|—)\s*(?:(?:s\s?)?\d+(?:\.\d+)*[a-z]?|[a-z]\b))*)",
    re.I,
)
_LIST_TOKEN = re.compile(r"((?:[sS]\s?)?\d+(?:\.\d+)*[a-zA-Z]?)|(\s*(?:-|–|—|to)\s*)", re.I)


def _body_text(pages: Sequence[_Page]) -> str:
    """Concatenate body lines of the document in reading order."""
    texts: list[str] = []
    for info in pages:
        lines = [ln for ln in info.lines if ln.kind == "body" and ln.rotation == 0]
        mid = 0.5 * info.size[0]
        def column(line: TextLine) -> int:
            return 1 if line.bbox_pt[0] >= mid - 0.05 * info.size[0] else 0
        lines.sort(key=lambda ln: (column(ln), ln.bbox_pt[1], ln.bbox_pt[0]))
        texts.extend(ln.text for ln in lines)
    return join_wrapped_lines(texts)


def _split_sentences(text: str) -> list[str]:
    """Split running text into sentences, respecting common abbreviations."""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        tail = text[start : match.start() + 1]
        words = tail.rstrip(".!?\"')]").split()
        last = words[-1].lower().strip("([") if words else ""
        if last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha()):
            continue
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def _base_number(number: str) -> str:
    """Strip a panel letter from a figure number: "6a" -> "6", "S3" stays "S3"."""
    match = re.fullmatch(r"([Ss]?\d+(?:[.\-]\d+)*)[A-Za-z]?", number)
    return match.group(1) if match else number


def _parse_citation_list(raw: str) -> list[str]:
    """Expand "2, 3 and 5" or "2-4" into individual base figure numbers."""
    numbers: list[str] = []
    previous: Optional[str] = None
    pending_range = False
    for match in _LIST_TOKEN.finditer(raw):
        if match.group(2):
            pending_range = previous is not None
            continue
        token = _normalise_number(match.group(1))
        base = _base_number(token)
        if pending_range and previous is not None and previous.isdigit() and base.isdigit():
            low, high = int(previous), int(base)
            if low < high <= low + 50:
                numbers.extend(str(v) for v in range(low + 1, high + 1))
                previous = base
                pending_range = False
                continue
        numbers.append(base)
        previous = base
        pending_range = False
    return numbers


def _attach_mentions(candidates: Sequence[FigureCandidate], pages: Sequence[_Page], cfg: FigureConfig) -> None:
    """Fill ``mentions`` with sentences citing each numbered figure or scheme."""
    numbered = [c for c in candidates if c.figure_number is not None]
    if not numbered:
        return
    by_key: dict[tuple[bool, str], list[FigureCandidate]] = {}
    for cand in numbered:
        by_key.setdefault((cand.is_scheme, _base_number(cand.figure_number)), []).append(cand)
    for sentence in _split_sentences(_body_text(pages)):
        cited: set[tuple[bool, str]] = set()
        for match in _CITATION_RE.finditer(sentence):
            is_scheme = match.group("word").lower().startswith("scheme")
            for number in _parse_citation_list(match.group("list")):
                cited.add((is_scheme, number))
        for key in sorted(cited):
            for cand in by_key.get(key, ()):
                if sentence not in cand.mentions and len(cand.mentions) < cfg.max_mentions_per_figure:
                    cand.mentions.append(sentence)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _ocr_if_needed(info: _Page, repeated: set[int], ocr: Any, cfg: FigureConfig) -> None:
    """Run OCR on a page without a usable text layer, but only if it holds graphics."""
    info.ocr_attempted = True
    if ocr is None or not getattr(ocr, "available", False):
        info.ocr_failed = True
        info.ocr_switched_off = ocr is None  # no reader given: OCR is off; a reader that is not available: engine not found
        return
    for atom in _find_atoms(info, repeated, cfg):
        if atom.core:
            break
    else:
        return
    lines = page_text_lines(info.page, ocr, cfg.pdfio)
    if any(line.source == "ocr" for line in lines):
        info.lines = lines
        info.usable_text = True


def _fuse_labels(atoms: list[_Atom], blockers: _Blockers, em: float, page_size: tuple[float, float], cfg: FigureConfig) -> list[_Atom]:
    """Grow every core over its surrounding labels, so that pairing sees the whole figure."""
    clusters = [_Region([a]) for a in atoms if a.core]
    _attach_labels(atoms, clusters, blockers, em, page_size, cfg)
    taken = {id(a) for cluster in clusters for a in cluster.atoms}
    fused = [
        _Atom(c.bbox, True, c.has_image, sum(a.ink for a in c.atoms), sum(a.text_ink for a in c.atoms), c.image_bbox)
        for c in clusters
    ]
    return fused + [a for a in atoms if id(a) not in taken]


@dataclass
class UnplacedItem:
    """Something the locator found but could not turn into a figure candidate.

    ``kind`` is ``"orphan_caption"`` (a figure or scheme caption for which no figure
    region was found on its page or a neighbouring page) or ``"rejected_region"`` (an
    uncaptioned graphic of at least plot size that was not accepted as a figure).
    ``reason_code`` is one of ``no_figure_region`` (orphan captions), ``masthead_band``,
    ``scan_region_small``, ``few_vector_paths`` and ``table_like_rules`` (rejected regions);
    ``reason`` says the same in a sentence. Geometry is in display points; ``page_number``
    is 1-based. Caption fields are filled for orphan captions only.
    """

    kind: str
    page_number: int
    bbox_pt: BBox
    reason_code: str
    reason: str
    figure_label: Optional[str] = None
    figure_number: Optional[str] = None
    caption: str = ""
    is_scheme: bool = False


@dataclass
class LocateReport:
    """Everything ``locate_figures_report`` found in one document.

    ``candidates`` is exactly what ``locate_figures`` returns. ``unplaced`` lists what
    could not be placed, so that nothing disappears without a record. ``pdf`` is what
    MuPDF reported while reading the document (``pdfio.PdfHealth.as_dict``: whether it
    was repaired, how many content streams could not be loaded, and the messages).
    """

    candidates: list[FigureCandidate]
    unplaced: list[UnplacedItem] = field(default_factory=list)
    pdf: dict[str, Any] = field(default_factory=dict)

    @property
    def pdf_damaged(self) -> bool:
        return bool(self.pdf.get("repaired")) or int(self.pdf.get("content_errors", 0) or 0) > 0


# Panel letters as captions print them: "(a)", "(B)", "a)" at a word start.
_PANEL_NAME_RE = re.compile(r"(?:^|[\s(,;])\(?([a-hA-H])\)")


def _caption_names_panels(text: str) -> bool:
    """True when a caption names at least two panels, e.g. "(a) ... (b) ..."."""
    return len({m.group(1).lower() for m in _PANEL_NAME_RE.finditer(text)}) >= 2


def _locate_on_page(
    info: _Page, repeated: set[int], pdf_path: str, stats: _DocStats, cfg: FigureConfig
) -> tuple[list[FigureCandidate], list[tuple[_Region, BBox]], list[_Caption], list[tuple[UnplacedItem, BBox]]]:
    """Find figures on one page; returns candidates, loose regions, unmatched captions and rejected regions."""
    em = stats.body_size
    found = _find_atoms(info, repeated, cfg)
    _mark_table_bodies(info, found, em, cfg)
    found = [a for a in found if not any(_contains_center(_pad(ext, 0.5 * em), a.bbox) for ext in info.table_extents)]
    blockers = _Blockers([ln for ln in info.lines if ln.kind in ("body", "caption") or id(ln) in info.table_lines])
    atoms = _fuse_labels(found, blockers, em, info.size, cfg)
    pair_blockers = _Blockers([ln for ln in info.lines if ln.kind == "body" or id(ln) in info.table_lines])
    regions, free_atoms = _assign_regions(atoms, info, blockers, pair_blockers, cfg, em)
    free_regions = _group_free_atoms(free_atoms, blockers, em, cfg)
    _attach_labels(atoms, regions + free_regions, blockers, em, info.size, cfg)
    loose: list[tuple[_Region, BBox]] = []
    rejected: list[tuple[UnplacedItem, BBox]] = []  # with the clipped box a facing-page caption could claim
    for region in free_regions:
        verdict = _free_region_verdict(region, info, cfg, em)
        if verdict.accepted:
            loose.append((region, _clip_region(region, info, cfg)))
        elif verdict.plot_sized:
            item = UnplacedItem("rejected_region", info.index + 1, _free_region_box(region), verdict.code, verdict.reason)
            rejected.append((item, _clip_region(region, info, cfg)))
    candidates: list[FigureCandidate] = []
    claimed = {id(r.caption) for r in regions if r.caption is not None}
    for region in regions:
        caption = region.caption
        if caption is None or caption.kind == KIND_TABLE:
            continue
        extra = []
        if rejected and caption.kind == KIND_FIGURE and _caption_names_panels(caption.text):
            boxes = [tuple(round(v, 1) for v in item.bbox_pt) for item, _ in rejected]
            extra.append(
                make_flag(
                    "possible_missing_panel",
                    "The caption names several panels, and a plot-sized graphic on this page was not "
                    "included in any figure; a panel of this figure may be missing.",
                    discarded_regions_pt=boxes,
                )
            )
        candidates.append(_make_candidate(_clip_region(region, info, cfg), info, pdf_path, caption, cfg, extra))
    orphans = [c for c in info.captions if id(c) not in claimed and c.kind != KIND_TABLE]
    return candidates, loose, orphans, rejected


def locate_figures(doc: pymupdf.Document, pdf_path: Any, cfg: Optional[FigureConfig] = None, ocr: Any = None) -> list[FigureCandidate]:
    """Return every figure located in the document, sorted by page and position.

    The same as ``locate_figures_report(...).candidates``; use that function to also
    learn which captions and graphics could not be placed and whether the PDF was damaged.
    """
    return locate_figures_report(doc, pdf_path, cfg, ocr).candidates


def locate_figures_report(doc: pymupdf.Document, pdf_path: Any, cfg: Optional[FigureConfig] = None, ocr: Any = None) -> LocateReport:
    """Locate the figures of a document and report what could not be placed.

    MuPDF warnings are collected from the process-wide store, which ``pdfio.open_pdf``
    clears; open the document with ``open_pdf`` right before calling this function.
    """
    cfg = cfg or FigureConfig()
    pdf_name = str(pdf_path)
    warnings = take_mupdf_warnings()  # raised while opening, since open_pdf cleared the store
    pages = [_load_page(doc[i], cfg) for i in range(doc.page_count)]  # reading the text parses every content stream
    warnings += take_mupdf_warnings()
    health = pdf_health(doc, warnings)
    repeated = _repeated_image_xrefs(pages, cfg)
    _mark_furniture(pages, cfg)
    for info in pages:
        if not info.usable_text:
            _ocr_if_needed(info, repeated, ocr, cfg)
    _mark_furniture(pages, cfg)
    stats = _document_stats(pages, cfg)
    for info in pages:
        _mark_body(info, stats, cfg)
        _detect_captions(info, stats, cfg)
        _mark_body(info, stats, cfg)  # short labels that only blocked with a caption are no longer body text
    candidates: list[FigureCandidate] = []
    all_loose: dict[int, list[tuple[_Region, BBox]]] = {}
    all_orphans: list[tuple[_Page, _Caption]] = []
    all_rejected: dict[int, list[tuple[UnplacedItem, BBox]]] = {}
    laid_out: set[int] = set()

    def lay_out(info: _Page) -> None:
        found, loose, orphans, rejected = _locate_on_page(info, repeated, pdf_name, stats, cfg)
        laid_out.add(info.index)
        candidates.extend(found)
        all_loose[info.index] = loose
        all_orphans.extend((info, c) for c in orphans)
        all_rejected[info.index] = rejected

    for info in pages:
        if _page_needs_layout(info, repeated, cfg):
            lay_out(info)
    # A page next to a caption without a figure is examined even when it looked empty of graphics:
    # the figure the caption belongs to may be a plot drawn with few vector paths.
    for index in sorted({i for info, _ in all_orphans for i in (info.index - 1, info.index + 1)}):
        if 0 <= index < len(pages) and index not in laid_out:
            lay_out(pages[index])
    unplaced: list[UnplacedItem] = _pair_across_pages(all_orphans, all_loose, all_rejected, pages, pdf_name, candidates, cfg)
    unplaced.extend(item for index in sorted(all_rejected) for item, _ in all_rejected[index])
    for index, loose in sorted(all_loose.items()):
        info = pages[index]
        for _, bbox in loose:
            candidates.append(_make_candidate(bbox, info, pdf_name, None, cfg))
    if health.damaged:
        for cand in candidates:
            cand.flags.append(
                make_flag(
                    "pdf_damaged",
                    repaired=health.repaired,
                    content_errors=health.content_errors,
                    mupdf_messages=list(health.warnings[:5]),
                )
            )
    candidates.sort(key=lambda c: (c.page_number, round(c.bbox_pt[1]), round(c.bbox_pt[0]), c.bbox_pt))
    _assign_keys(candidates)
    _attach_mentions(candidates, pages, cfg)
    unplaced.sort(key=lambda u: (u.page_number, u.kind, round(u.bbox_pt[1]), round(u.bbox_pt[0]), u.bbox_pt))
    return LocateReport(candidates, unplaced, health.as_dict())


def _pair_across_pages(
    orphans: Sequence[tuple[_Page, _Caption]],
    loose: dict[int, list[tuple[_Region, BBox]]],
    rejected: dict[int, list[tuple[UnplacedItem, BBox]]],
    pages: Sequence[_Page],
    pdf_path: str,
    candidates: list[FigureCandidate],
    cfg: FigureConfig,
) -> list[UnplacedItem]:
    """Let a caption with no figure claim a page-sized figure on a neighbouring page.

    The figure is an accepted uncaptioned region or, failing that, a plot-sized region
    rejected only for having few vector paths (the path minimum guards against uncaptioned
    decorations; here a caption names a figure). Claimed rejected regions are removed from
    ``rejected``. A caption in the upper half of its page looks at the previous page first
    (the figure filled that page and the caption was pushed over); one in the lower half
    looks at the next page first. Captions that find nothing are returned as unplaced items.
    """
    unplaced: list[UnplacedItem] = []
    for info, caption in orphans:
        upper_half = _center(caption.bbox)[1] < 0.5 * info.size[1]
        order = (info.index - 1, info.index + 1) if upper_half else (info.index + 1, info.index - 1)
        for index in order:
            if not 0 <= index < len(pages):
                continue
            neighbour = pages[index]
            page_area = neighbour.size[0] * neighbour.size[1]
            big = cfg.cross_page_min_page_fraction * page_area
            entries = loose.get(index) or []
            spare = [e for e in rejected.get(index) or [] if e[0].reason_code == "few_vector_paths"]
            usable = [e for e in entries if _area(e[1]) >= big]
            usable_spare = [e for e in spare if _area(e[1]) >= big]
            if usable:
                best = max(usable, key=lambda e: (_area(e[1]), e[1]))
                entries.remove(best)
            elif usable_spare:
                best = max(usable_spare, key=lambda e: (_area(e[1]), e[1]))
                rejected[index].remove(best)
            else:
                continue
            flag = make_flag("caption_match_uncertain", "The caption is on a different page from the figure.")
            candidates.append(_make_candidate(best[1], neighbour, pdf_path, caption, cfg, [flag]))
            break
        else:
            log.warning("no figure region found for %s on page %d", caption.label, info.index + 1)
            reason = "caption found, but no figure region was located on its page or a neighbouring page"
            nearby = [index + 1 for index in sorted(order) if loose.get(index)]
            if nearby:
                pages_text = " and ".join(str(n) for n in nearby)
                reason += f"; an uncaptioned figure on page {pages_text} may be this figure (too small to be paired across pages)"
            unplaced.append(
                UnplacedItem(
                    "orphan_caption",
                    info.index + 1,
                    caption.bbox,
                    "no_figure_region",
                    reason,
                    figure_label=caption.label,
                    figure_number=caption.number,
                    caption=caption.text,
                    is_scheme=caption.kind == KIND_SCHEME,
                )
            )
    return unplaced


def _wanted_render_dpi(cand: FigureCandidate, cfg: FigureConfig) -> float:
    """The render resolution chosen from the storage alone, before the pixel cap."""
    if cand.storage == "vector":
        dpi = cfg.render_vector_dpi
    elif cand.native_dpi:
        dpi = max(cand.native_dpi, cfg.render_floor_dpi)
    elif cand.storage == "mixed":
        dpi = cfg.render_vector_dpi
    else:
        dpi = cfg.render_floor_dpi
    return min(dpi, cfg.render_max_dpi)


def _render_area_pt2(cand: FigureCandidate) -> float:
    """Area of the rendered region (the figure box clipped to the page), in square points."""
    width, height = cand.page_size_pt
    box = _intersection(cand.bbox_pt, (0.0, 0.0, width, height)) if width > 0 and height > 0 else cand.bbox_pt
    return _area(box)


def _render_dpi(cand: FigureCandidate, cfg: FigureConfig) -> float:
    """Choose the render resolution for a candidate, lowered when the raster would exceed the pixel cap."""
    dpi = _wanted_render_dpi(cand, cfg)
    area = _render_area_pt2(cand)
    if cfg.render_max_pixels > 0 and area > 0:
        capped = 72.0 * math.sqrt(cfg.render_max_pixels / area)
        if capped < dpi:
            return math.floor(capped * 10.0) / 10.0  # one decimal, rounded down so the cap holds
    return dpi


def _render_cap_flag(cand: FigureCandidate, cfg: FigureConfig) -> Optional[Any]:
    """A flag recording that the pixel cap lowered the render resolution, or None."""
    wanted = _wanted_render_dpi(cand, cfg)
    used = _render_dpi(cand, cfg)
    if used >= wanted:
        return None
    message = (
        f"The figure is rendered at {used:g} dpi instead of {wanted:g} dpi, because the raster would "
        f"exceed {cfg.render_max_pixels / 1e6:g} million pixels; fine detail may be lost."
    )
    return make_flag("render_resolution_reduced", message, wanted_dpi=wanted, render_dpi=used, max_pixels=cfg.render_max_pixels)


def render_figure(doc: pymupdf.Document, cand: FigureCandidate, cfg: Optional[FigureConfig] = None) -> FigureRaster:
    """Render a candidate at its working resolution, turned upright if the figure is rotated."""
    cfg = cfg or FigureConfig()
    page = doc[cand.page_number - 1]
    dpi = _render_dpi(cand, cfg)
    clip = pymupdf.Rect(cand.bbox_pt) & page.rect
    rgb, pix = render_rgb(page, dpi, clip)
    zoom = dpi / 72.0
    origin = ((pix.x + 0.5) / zoom, (pix.y + 0.5) / zoom)
    if cand.rotation == 90:
        origin = ((pix.x + 0.5) / zoom, (pix.y + pix.height - 0.5) / zoom)
        rgb = np.rot90(rgb, k=-1).copy()
    elif cand.rotation == 270:
        origin = ((pix.x + pix.width - 0.5) / zoom, (pix.y + 0.5) / zoom)
        rgb = np.rot90(rgb, k=1).copy()
    return FigureRaster(rgb=rgb, dpi=dpi, origin_pt=origin, source_dpi=cand.native_dpi, rotation=cand.rotation)


def pdf_tokens_for_figure(
    doc: pymupdf.Document, cand: FigureCandidate, raster: FigureRaster, cfg: Optional[FigureConfig] = None
) -> list[TextToken]:
    """Return the born-digital words inside a figure, as tokens in figure pixels.

    Words are rebuilt with ``cfg.pdfio`` (the same text-line settings as figure location,
    and the ones the configuration hash records); without ``cfg`` the defaults are used.
    Scanned pages return nothing: their hidden text is OCR of unknown quality and
    must not be presented as text printed in the PDF.
    """
    if cand.storage == "scanned_page":
        return []
    cfg = cfg or FigureConfig()
    page = doc[cand.page_number - 1]
    tokens: list[TextToken] = []
    for word in page_words(page, cfg.pdfio):
        if not _contains_center(cand.bbox_pt, word.bbox):
            continue
        u0, v0 = raster.pt_to_px(word.bbox[0], word.bbox[1])
        u1, v1 = raster.pt_to_px(word.bbox[2], word.bbox[3])
        rotation = (word.rotation - cand.rotation) % 360
        tokens.append(
            TextToken(
                text=word.text,
                bbox=(min(u0, u1), min(v0, v1), max(u0, u1), max(v0, v1)),
                conf=100.0,
                source="pdf_text",
                rotation=rotation,
            )
        )
    tokens.sort(key=lambda t: (t.bbox[1], t.bbox[0], t.text))
    return tokens
