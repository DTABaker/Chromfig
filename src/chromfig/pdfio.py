"""PDF access: opening, provenance, page text lines, images and vector paths.

Every geometric result is in *display* page coordinates: points, origin at the
top-left of the page as shown, y downward (see ``models.py``). PyMuPDF reports
text, images and drawings in unrotated page space on pages with a ``/Rotate``
entry, while ``page.rect`` and ``get_pixmap`` use display space, so this module
converts through ``page.rotation_matrix`` before anything else sees the numbers.

Rotation codes (``TextLine.rotation``) are the counter-clockwise rotation of the
text as displayed: 0 upright, 90 reading bottom-to-top, 270 reading top-to-bottom.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import pymupdf

from .models import BBox, TextLine

log = logging.getLogger(__name__)

# Ligatures are preserved and expanded here: without the flag this MuPDF build drops
# some of them outright (for example "confirm" came back as "conrm").
_TEXT_FLAGS = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP | pymupdf.TEXT_PRESERVE_LIGATURES
_BOLD_FLAG = 16
_LABEL_START_RE = re.compile(r"^\W{0,3}(?:fig(?:ure)?|scheme|table|tab)\b", re.IGNORECASE)
_LABEL_ONLY_RE = re.compile(r"^\W{0,3}(?:fig(?:ure)?|scheme|table|tab)\.?\s*[Ss]?\d+[A-Za-z]?[.:]?$", re.IGNORECASE)
_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}


@dataclass
class PdfIoConfig:
    """Thresholds for rebuilding text lines. Lengths in em are relative to the text size."""

    word_gap_em: float = 0.16  # pieces further apart than this are separated by a space
    spaced_word_gap_em: float = 0.05  # gap that counts as a word break when a space character lies between
    script_word_gap_em: float = 0.4  # a sub/superscript this far from its base starts a new word
    span_split_gap_em: float = 0.6  # a gap this wide inside one span separates words
    row_tolerance_em: float = 0.3  # baseline difference within one row for pieces of similar size
    script_tolerance_em: float = 0.6  # baseline offset allowed for a sub- or superscript
    script_size_ratio: float = 0.85  # a piece this much smaller than its row is a script
    script_gap_em: float = 0.8  # a script must lie this close to the larger text it belongs to
    script_max_base_ratio: float = 3.0  # text this many times larger than a piece cannot be its base (stray oversized glyphs in hidden OCR layers)
    column_gap_em: float = 1.6  # a gap at least this wide always splits a row into separate lines
    gutter_gap_em: float = 0.65  # a gap this wide splits a row when it coincides with a page gutter
    gutter_min_width_em: float = 0.55  # narrowest whitespace channel accepted as a column gutter
    gutter_max_dip: float = 0.35  # channel coverage must fall below this fraction of the flanking coverage
    gutter_min_rows: int = 8  # fewer rows than this cannot establish a gutter
    block_gap_em: float = 0.9  # vertical gap between lines of one block
    block_min_overlap: float = 0.4  # horizontal overlap (fraction of the narrower line) within a block
    block_max_size_ratio: float = 1.35  # font size ratio beyond which lines are not one block
    rotation_tolerance_deg: float = 12.0  # text this close to a multiple of 90 degrees is snapped to it
    min_usable_chars: int = 30  # alphanumeric characters below which a text layer is not usable
    min_usable_chars_scanned: int = 120  # same limit for pages that are one big scanned image
    min_good_char_fraction: float = 0.6  # lower fractions of plausible characters mean a garbled layer
    scan_cover_fraction: float = 0.85  # an image covering this much of the page makes it a page scan
    ocr_dpi: float = 300.0  # render resolution for full-page OCR
    ocr_psm: int = 3  # Tesseract page segmentation mode for full-page OCR
    ocr_min_conf: float = 25.0  # OCR words below this confidence are ignored for layout
    ocr_rotated_min_words: int = 25  # fewer upright words than this triggers rotated OCR passes


@dataclass(frozen=True)
class PageImage:
    """One placement of an embedded image, in display coordinates."""

    xref: int  # 0 for inline images
    bbox: BBox
    width_px: int
    height_px: int
    dpi: float  # pixels per inch along the image's longer axis; 0 when undefined
    transform: tuple[float, float, float, float, float, float]  # image-to-display matrix


@dataclass(frozen=True)
class PagePath:
    """Bounding box and a coarse shape description of one vector path."""

    bbox: BBox  # display coordinates
    n_items: int
    has_curve: bool  # true for any Bezier or quadrilateral segment
    has_diagonal: bool  # true for a straight segment that is neither horizontal nor vertical


# ---------------------------------------------------------------------------
# Opening and provenance
# ---------------------------------------------------------------------------


MAX_RECORDED_WARNINGS = 20  # MuPDF messages kept in provenance; a broken file can emit thousands
# MuPDF messages that mean page content was lost (not just a cosmetic font or annotation issue).
_CONTENT_LOSS_RE = re.compile(r"cannot load content stream|syntax error in content stream", re.IGNORECASE)


def take_mupdf_warnings() -> list[str]:
    """Return and clear the MuPDF warnings collected in this process since the last call.

    MuPDF keeps one warning store per process. ``open_pdf`` clears it before opening a
    file, so the messages read afterwards belong to the document opened last (as long as
    no other document is read in between).
    """
    text = pymupdf.TOOLS.mupdf_warnings(reset=True) or ""
    return [line.strip() for line in text.splitlines() if line.strip()]


@dataclass(frozen=True)
class PdfHealth:
    """What MuPDF reported while reading a document.

    ``repaired`` is MuPDF's own ``is_repaired``: the cross-reference table was broken
    (for example a truncated download) and was rebuilt, so content may be missing.
    ``content_errors`` counts messages saying that page content could not be loaded.
    """

    repaired: bool
    warnings: tuple[str, ...]
    content_errors: int

    @property
    def damaged(self) -> bool:
        return self.repaired or self.content_errors > 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "repaired": self.repaired,
            "content_errors": self.content_errors,
            "n_warnings": len(self.warnings),
            "warnings": list(self.warnings[:MAX_RECORDED_WARNINGS]),
        }


def pdf_health(doc: pymupdf.Document, warnings: Sequence[str]) -> PdfHealth:
    """Combine ``doc.is_repaired`` with MuPDF warnings collected while reading ``doc``."""
    return PdfHealth(
        repaired=bool(getattr(doc, "is_repaired", False)),
        warnings=tuple(warnings),
        content_errors=sum(1 for line in warnings if _CONTENT_LOSS_RE.search(line)),
    )


def open_pdf(path: str | Path) -> pymupdf.Document:
    """Open a PDF for reading. The source file is never modified.

    MuPDF's warning store is cleared first, so that warnings raised while opening and
    reading this document can be collected with ``take_mupdf_warnings``.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    pymupdf.TOOLS.mupdf_display_errors(False)
    take_mupdf_warnings()
    doc = pymupdf.open(filename=str(file_path), filetype="pdf")
    if doc.needs_pass and not doc.authenticate(""):
        doc.close()
        raise ValueError(f"PDF is password protected: {file_path}")
    return doc


def pdf_provenance(path: str | Path) -> dict[str, Any]:
    """Return the SHA-256, size, page count, document metadata and MuPDF repair state of a PDF.

    ``mupdf`` records whether MuPDF had to repair the file and the warnings it gave while
    opening it and reading each page's content (``PdfHealth.as_dict``).
    """
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    doc = open_pdf(file_path)
    try:
        metadata = {key: value for key, value in sorted((doc.metadata or {}).items()) if value}
        page_count = doc.page_count
        if doc.is_repaired:
            # Content streams are parsed lazily; reading them raises the warnings that say what was lost.
            # Intact files skip this (figure location reads every page anyway and collects its own warnings).
            for page in doc:
                page.get_cdrawings()
                page.get_text("text")
        health = pdf_health(doc, take_mupdf_warnings())
    finally:
        doc.close()
    return {
        "path": str(file_path),
        "file_name": file_path.name,
        "sha256": digest.hexdigest(),
        "size_bytes": file_path.stat().st_size,
        "page_count": page_count,
        "metadata": metadata,
        "mupdf": health.as_dict(),
    }


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------


def to_reading_frame(bbox: BBox, rotation: int, page_size: tuple[float, float]) -> BBox:
    """Express a display-space box in the frame where text of ``rotation`` reads upright."""
    x0, y0, x1, y1 = bbox
    width, height = page_size
    if rotation == 90:
        return (height - y1, x0, height - y0, x1)
    if rotation == 270:
        return (y0, width - x1, y1, width - x0)
    return bbox


def from_reading_frame(bbox: BBox, rotation: int, page_size: tuple[float, float]) -> BBox:
    """Inverse of :func:`to_reading_frame`."""
    fx0, fy0, fx1, fy1 = bbox
    width, height = page_size
    if rotation == 90:
        return (fy0, height - fx1, fy1, height - fx0)
    if rotation == 270:
        return (width - fy1, fx0, width - fy0, fx1)
    return bbox


def _rotate_bbox(bbox: Sequence[float], matrix: pymupdf.Matrix) -> BBox:
    """Apply a 90-degree page rotation matrix to a box and return it normalised."""
    corners = [
        (matrix.a * x + matrix.c * y + matrix.e, matrix.b * x + matrix.d * y + matrix.f)
        for x, y in ((bbox[0], bbox[1]), (bbox[2], bbox[3]))
    ]
    return (
        min(corners[0][0], corners[1][0]),
        min(corners[0][1], corners[1][1]),
        max(corners[0][0], corners[1][0]),
        max(corners[0][1], corners[1][1]),
    )


def _mostly_inside(inner: Sequence[float], outer: BBox, fraction: float = 0.9) -> bool:
    """True when at least ``fraction`` of the area of ``inner`` lies inside ``outer``."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return width > 0 and height > 0 and area > 0 and width * height >= fraction * area


def _rotation_code(dx: float, dy: float, tolerance_deg: float) -> Optional[int]:
    """Snap a display-space writing direction to 0, 90 or 270 degrees, or None."""
    angle = math.degrees(math.atan2(-dy, dx)) % 360.0
    for code in (0, 90, 270, 360):
        if abs(angle - code) <= tolerance_deg:
            return code % 360
    return None


def is_identity_rotation(page: pymupdf.Page) -> bool:
    """True when the page has no display rotation."""
    return page.rotation % 360 == 0


# ---------------------------------------------------------------------------
# Images and vector paths
# ---------------------------------------------------------------------------


def _annotation_boxes(page: pymupdf.Page) -> list[BBox]:
    """Display-space rectangles of the page's annotations (stamps and highlights added by readers)."""
    matrix = page.rotation_matrix
    rotated = not is_identity_rotation(page)
    boxes: list[BBox] = []
    for annot in page.annots() or ():
        rect = annot.rect
        bbox = (rect.x0, rect.y0, rect.x1, rect.y1)
        boxes.append(_rotate_bbox(bbox, matrix) if rotated else bbox)
    return boxes


def page_images(page: pymupdf.Page) -> list[PageImage]:
    """List image placements on the page, sorted, in display coordinates.

    Inline images in annotation appearances (reader stamps) are left out: they are
    not page content, and renders are made without annotations.
    """
    matrix = page.rotation_matrix
    rotated = not is_identity_rotation(page)
    page_rect = page.rect
    annotations = _annotation_boxes(page)
    images: list[PageImage] = []
    for info in page.get_image_info(xrefs=True):
        bbox = _rotate_bbox(info["bbox"], matrix) if rotated else tuple(float(v) for v in info["bbox"])
        if int(info.get("xref") or 0) == 0 and any(_mostly_inside(bbox, box) for box in annotations):
            continue
        clipped = (
            max(bbox[0], page_rect.x0),
            max(bbox[1], page_rect.y0),
            min(bbox[2], page_rect.x1),
            min(bbox[3], page_rect.y1),
        )
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            continue
        a, b, c, d, e, f = (float(v) for v in info["transform"])
        if rotated:
            placed = pymupdf.Matrix(a, b, c, d, e, f) * matrix
            a, b, c, d, e, f = placed.a, placed.b, placed.c, placed.d, placed.e, placed.f
        width_px = int(info.get("width") or 0)
        height_px = int(info.get("height") or 0)
        side_pt = max(math.hypot(a, b), math.hypot(c, d))
        dpi = max(width_px, height_px) * 72.0 / side_pt if side_pt > 0 else 0.0
        images.append(
            PageImage(int(info.get("xref") or 0), clipped, width_px, height_px, dpi, (a, b, c, d, e, f))
        )
    images.sort(key=lambda im: (im.bbox, im.xref, im.width_px, im.height_px))
    return images


def page_is_scanned(images: Sequence[PageImage], page_rect: pymupdf.Rect, cover_fraction: float) -> bool:
    """True when one image covers nearly the whole page."""
    page_area = abs(page_rect)
    if page_area <= 0:
        return False
    return any(
        (im.bbox[2] - im.bbox[0]) * (im.bbox[3] - im.bbox[1]) >= cover_fraction * page_area for im in images
    )


def page_paths(page: pymupdf.Page) -> list[PagePath]:
    """List vector paths on the page (position and coarse shape), in display coordinates."""
    matrix = page.rotation_matrix
    rotated = not is_identity_rotation(page)
    paths: list[PagePath] = []
    for drawing in page.get_cdrawings():
        rect = drawing.get("rect")
        if not rect:
            continue
        bbox = _rotate_bbox(rect, matrix) if rotated else (rect[0], rect[1], rect[2], rect[3])
        items = drawing.get("items") or []
        has_curve = False
        has_diagonal = False
        for item in items:
            kind = item[0]
            if kind in ("c", "qu"):
                has_curve = True
            elif kind == "l":
                x0, y0 = item[1][:2]
                x1, y1 = item[2][:2]
                if abs(x1 - x0) > 0.2 and abs(y1 - y0) > 0.2:
                    has_diagonal = True
        paths.append(PagePath(bbox, len(items), has_curve, has_diagonal))
    paths.sort(key=lambda p: (p.bbox, p.n_items))
    return paths


# ---------------------------------------------------------------------------
# Text lines
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Piece:
    """A run of text with uniform style, in the reading frame of its rotation."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    baseline: float
    size: float
    font: str
    bold: bool
    rotation: int
    space_before: bool = False  # a whitespace character separated this piece from the previous one


def _clean_text(text: str) -> str:
    """Replace control characters and spacing variants; keep everything else unchanged."""
    out = []
    for ch in text:
        if ch in "           \t\r\n":
            out.append(" ")
        elif ch == "­":
            out.append("-")
        elif ch in _LIGATURES:
            out.append(_LIGATURES[ch])
        elif ord(ch) < 32:
            out.append("�")
        else:
            out.append(ch)
    return "".join(out)


def _iter_spans(page: pymupdf.Page, cfg: PdfIoConfig) -> Iterator[list[_Piece]]:
    """Yield each text span as a list of single-character pieces in the reading frame."""
    data = page.get_text("rawdict", flags=_TEXT_FLAGS)
    matrix = page.rotation_matrix
    rotated = not is_identity_rotation(page)
    page_size = (page.rect.width, page.rect.height)
    for block in data.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            if rotated:
                dx, dy = matrix.a * dx + matrix.c * dy, matrix.b * dx + matrix.d * dy
            rotation = _rotation_code(dx, dy, cfg.rotation_tolerance_deg)
            if rotation is None:
                continue
            for span in line.get("spans", []):
                size = float(span.get("size") or 0.0)
                font = str(span.get("font") or "")
                bold = bool(int(span.get("flags") or 0) & _BOLD_FLAG) or "bold" in font.lower()
                chars: list[_Piece] = []
                for char in span.get("chars", []):
                    bbox = tuple(float(v) for v in char["bbox"])
                    ox, oy = char.get("origin", (bbox[0], bbox[3]))
                    if rotated:
                        bbox = _rotate_bbox(bbox, matrix)
                        ox, oy = matrix.a * ox + matrix.c * oy + matrix.e, matrix.b * ox + matrix.d * oy + matrix.f
                    fx0, fy0, fx1, fy1 = to_reading_frame(bbox, rotation, page_size)
                    _, baseline, _, _ = to_reading_frame((ox, oy, ox, oy), rotation, page_size)
                    chars.append(_Piece(_clean_text(char.get("c", "")), fx0, fy0, fx1, fy1, baseline, size, font, bold, rotation))
                if chars:
                    yield chars


def _chars_to_pieces(chars: list[_Piece], cfg: PdfIoConfig, space_before: bool = False) -> tuple[list[_Piece], bool]:
    """Merge the characters of one span into word pieces, breaking at spaces and wide gaps.

    Returns the pieces and whether the span ended in whitespace, which some PDFs
    store as a separate zero-width span between every pair of words.
    """
    pieces: list[_Piece] = []
    current: list[_Piece] = []
    pending_space = space_before

    def flush() -> None:
        nonlocal current, pending_space
        if not current:
            return
        first = current[0]
        pieces.append(
            _Piece(
                "".join(c.text for c in current),
                min(c.x0 for c in current),
                min(c.y0 for c in current),
                max(c.x1 for c in current),
                max(c.y1 for c in current),
                float(np.median([c.baseline for c in current])),
                first.size,
                first.font,
                first.bold,
                first.rotation,
                pending_space,
            )
        )
        current = []
        pending_space = False

    for char in chars:
        if char.text.isspace():
            flush()
            pending_space = True
            continue
        if current and char.x0 - current[-1].x1 > cfg.span_split_gap_em * max(char.size, current[-1].size):
            flush()
            pending_space = True
        current.append(char)
    trailing_space = chars[-1].text.isspace()
    flush()
    return pieces, trailing_space


def _text_layer_pieces(page: pymupdf.Page, cfg: PdfIoConfig) -> list[_Piece]:
    """Collect text as word pieces in their reading frames (display orientation)."""
    pieces: list[_Piece] = []
    space_before = False
    for chars in _iter_spans(page, cfg):
        new_pieces, space_before = _chars_to_pieces(chars, cfg, space_before)
        pieces.extend(new_pieces)
    return pieces


def _cluster_rows(pieces: list[_Piece], cfg: PdfIoConfig) -> list[list[_Piece]]:
    """Group pieces of one rotation into rows of shared baseline.

    Main rows need near-equal size and baseline, so pieces in other columns or
    other font sizes cannot chain rows together. Sub/superscripts are attached
    afterwards to the row of a larger piece they directly follow.
    """
    rows: list[list[_Piece]] = []
    references: list[tuple[float, float]] = []  # (baseline, size) of the first piece per row
    for piece in sorted(pieces, key=lambda p: (p.baseline, p.x0, p.x1, p.text)):
        for index in range(len(rows) - 1, max(-1, len(rows) - 9), -1):
            ref_size = references[index][1]
            similar_size = min(piece.size, ref_size) >= cfg.script_size_ratio * max(piece.size, ref_size)
            # Compare with the nearest word of the row: on a skewed scan a row's baseline drifts across the page.
            neighbour = min(rows[index], key=lambda other: abs(other.x0 - piece.x0))
            if similar_size and abs(piece.baseline - neighbour.baseline) <= cfg.row_tolerance_em * max(piece.size, ref_size):
                rows[index].append(piece)
                break
        else:
            rows.append([piece])
            references.append((piece.baseline, piece.size))
    _attach_scripts(rows, references, cfg)
    rows = [row for row in rows if row]
    for row in rows:
        row.sort(key=lambda p: (p.x0, p.x1, p.text))
    return rows


def _attach_scripts(rows: list[list[_Piece]], references: list[tuple[float, float]], cfg: PdfIoConfig) -> None:
    """Move sub/superscript pieces into the row of the larger text they sit against (in place)."""
    if not rows:
        return
    max_size = max(size for _, size in references)
    for index, row in enumerate(rows):
        _, row_size = references[index]
        if row_size >= cfg.script_size_ratio * max_size:
            continue
        keep: list[_Piece] = []
        for piece in row:
            best: Optional[int] = None
            best_shift = math.inf
            for other, other_row in enumerate(rows):
                other_baseline, other_size = references[other]
                if other == index or not other_row or row_size >= cfg.script_size_ratio * other_size:
                    continue
                if other_size > cfg.script_max_base_ratio * max(row_size, 1e-3):
                    continue  # a glyph many times larger than this piece is an artefact of the text layer, not its base
                shift = abs(piece.baseline - other_baseline)
                if shift > cfg.script_tolerance_em * other_size or shift >= best_shift:
                    continue
                # Text on the same baseline in a smaller size (often an OCR artefact) may sit further away.
                on_baseline = shift <= cfg.row_tolerance_em * other_size
                reach = (cfg.column_gap_em if on_baseline else cfg.script_gap_em) * other_size
                if any(q.x0 - reach <= piece.x1 and piece.x0 <= q.x1 + reach for q in other_row):
                    best, best_shift = other, shift
            if best is None:
                keep.append(piece)
            else:
                rows[best].append(piece)
        rows[index] = keep


def _find_gutters(rows: list[list[_Piece]], cfg: PdfIoConfig) -> list[tuple[float, float]]:
    """Find vertical whitespace channels that separate text columns.

    A channel is a run of columns crossed by at most a few rows, flanked on both
    sides by columns that many rows use; full-width lines crossing a gutter are
    therefore tolerated, while word gaps, which do not line up, are not channels.
    """
    if len(rows) < cfg.gutter_min_rows:
        return []
    left = min(p.x0 for row in rows for p in row)
    right = max(p.x1 for row in rows for p in row)
    n_bins = int(math.ceil(right - left)) + 1
    if n_bins < 40:
        return []
    coverage = np.zeros(n_bins)
    sizes = []
    for row in rows:
        for piece in row:
            start = max(0, int(piece.x0 - left))
            stop = min(n_bins, int(piece.x1 - left) + 1)
            coverage[start:stop] += 1
            sizes.append(piece.size)
    em = float(np.median(sizes))
    min_width = max(4, int(round(cfg.gutter_min_width_em * em)))
    flank = max(3, int(round(2.5 * em)))
    gutters: list[tuple[float, float]] = []
    index = flank
    while index < n_bins - flank:
        left_level = float(np.median(coverage[index - flank : index]))
        limit = max(1.0, cfg.gutter_max_dip * left_level)
        if coverage[index] > limit:
            index += 1
            continue
        stop = index
        while stop < n_bins and coverage[stop] <= limit:
            stop += 1
        if stop - index >= min_width and stop < n_bins - flank:
            right_level = float(np.median(coverage[stop : stop + flank]))
            if left_level >= 2 and right_level >= 2 and float(coverage[index:stop].max()) <= max(
                1.0, cfg.gutter_max_dip * min(left_level, right_level)
            ):
                gutters.append((left + index, left + stop))
        index = max(stop, index + 1)
    return gutters


def _ends_with_caption_label(pieces: list[_Piece], cfg: PdfIoConfig) -> bool:
    """True when the row so far is just a caption label, printed with a wide gap before its text."""
    return bool(pieces) and _LABEL_ONLY_RE.match(_join_pieces(pieces, cfg)) is not None


def _split_row(row: list[_Piece], gutters: list[tuple[float, float]], cfg: PdfIoConfig) -> list[list[_Piece]]:
    """Split one row into separate lines at wide gaps and at column gutters."""
    segments: list[list[_Piece]] = [[]]
    previous: Optional[_Piece] = None
    reach = -math.inf
    for piece in row:
        if previous is not None:
            gap = piece.x0 - reach
            em = max(previous.size, piece.size)
            starts_label = _LABEL_START_RE.match(piece.text) is not None
            split = gap >= cfg.column_gap_em * em and (starts_label or not _ends_with_caption_label(segments[-1], cfg))
            if not split and gap >= cfg.gutter_gap_em * em:
                for start, stop in gutters:
                    overlap = min(piece.x0, stop) - max(reach, start)
                    if overlap >= 0.5 * (stop - start):
                        split = True
                        break
            if split:
                segments.append([])
        segments[-1].append(piece)
        previous = piece
        reach = max(reach, piece.x1)
    return segments


def _word_boundary(previous: _Piece, piece: _Piece, had_space: bool, cfg: PdfIoConfig) -> bool:
    """True when two adjacent pieces are separate words, not sub/superscripts of one word."""
    gap = piece.x0 - previous.x1
    larger = max(previous.size, piece.size)
    if min(previous.size, piece.size) < cfg.script_size_ratio * larger:
        return gap > cfg.script_word_gap_em * larger
    if had_space:
        return gap > cfg.spaced_word_gap_em * larger
    return gap > cfg.word_gap_em * larger


def _join_pieces(pieces: list[_Piece], cfg: PdfIoConfig) -> str:
    """Join pieces into one whitespace-normalised string, inserting spaces at real gaps."""
    parts: list[str] = []
    previous: Optional[_Piece] = None
    for piece in pieces:
        if previous is not None and _word_boundary(previous, piece, piece.space_before, cfg):
            parts.append(" ")
        parts.append(piece.text)
        previous = piece
    return " ".join("".join(parts).split())


def _line_from_pieces(
    pieces: list[_Piece], page_size: tuple[float, float], source: str, cfg: PdfIoConfig
) -> Optional[TextLine]:
    """Build a TextLine from the pieces of one line."""
    unique: list[_Piece] = []
    for piece in pieces:
        duplicate = any(
            other.text == piece.text and abs(other.x0 - piece.x0) < 0.5 and abs(other.y0 - piece.y0) < 0.5
            for other in unique[-3:]
        )
        if not duplicate:
            unique.append(piece)
    text = _join_pieces(unique, cfg)
    if not text:
        return None
    frame_bbox = (
        min(p.x0 for p in unique),
        min(p.y0 for p in unique),
        max(p.x1 for p in unique),
        max(p.y1 for p in unique),
    )
    rotation = unique[0].rotation
    weights: Counter[tuple[float, str, bool]] = Counter()
    for piece in unique:
        weights[(round(piece.size, 1), piece.font, piece.bold)] += max(1, len(piece.text.strip()))
    (size, font, bold), _ = max(weights.items(), key=lambda kv: (kv[1], kv[0]))
    return TextLine(
        text=text,
        bbox_pt=from_reading_frame(frame_bbox, rotation, page_size),
        size=float(size),
        font=font,
        bold=bold,
        rotation=rotation,
        source=source,
    )


def _pieces_to_lines(
    pieces: list[_Piece], page_size: tuple[float, float], source: str, cfg: PdfIoConfig
) -> list[TextLine]:
    """Rebuild reading lines from loose pieces; MuPDF's own lines are too fragmented to trust."""
    lines: list[TextLine] = []
    for rotation in (0, 90, 270):
        group = [p for p in pieces if p.rotation == rotation]
        if not group:
            continue
        rows = _cluster_rows(group, cfg)
        gutters = _find_gutters(rows, cfg)
        for row in rows:
            for segment in _split_row(row, gutters, cfg):
                line = _line_from_pieces(segment, page_size, source, cfg)
                if line is not None:
                    lines.append(line)
    _assign_blocks(lines, page_size, cfg)
    lines.sort(key=lambda ln: (ln.rotation, ln.block_id, ln.bbox_pt[1], ln.bbox_pt[0]))
    return lines


def _assign_blocks(lines: list[TextLine], page_size: tuple[float, float], cfg: PdfIoConfig) -> None:
    """Group lines into text blocks by vertical proximity, overlap and font size (in place)."""
    next_id = 0
    for rotation in (0, 90, 270):
        group = [ln for ln in lines if ln.rotation == rotation]
        frames = {id(ln): to_reading_frame(ln.bbox_pt, rotation, page_size) for ln in group}
        group.sort(key=lambda ln: (frames[id(ln)][1], frames[id(ln)][0]))
        for position, line in enumerate(group):
            fx0, fy0, fx1, _ = frames[id(line)]
            best_gap = math.inf
            best: Optional[TextLine] = None
            for other in group[max(0, position - 25) : position]:
                ox0, _, ox1, oy1 = frames[id(other)]
                em = max(line.size, other.size)
                gap = fy0 - oy1
                if gap > cfg.block_gap_em * em or gap < -0.75 * em:
                    continue
                overlap = min(fx1, ox1) - max(fx0, ox0)
                narrower = min(fx1 - fx0, ox1 - ox0)
                if narrower <= 0 or overlap < cfg.block_min_overlap * narrower:
                    continue
                if max(line.size, other.size) > cfg.block_max_size_ratio * max(min(line.size, other.size), 1e-3):
                    continue
                if gap < best_gap:
                    best_gap = gap
                    best = other
            if best is not None:
                line.block_id = best.block_id
            else:
                line.block_id = next_id
                next_id += 1


@dataclass(frozen=True)
class PageWord:
    """A word of the text layer in display coordinates."""

    text: str  # raised characters are marked "^" and lowered characters "_", e.g. "10^4", "M_w"
    bbox: BBox
    rotation: int


def _word_text(chars: Sequence[_Piece]) -> str:
    """Spell a word, marking superscript and subscript runs."""
    main_size = max(c.size for c in chars)
    main_baseline = float(np.median([c.baseline for c in chars if c.size >= 0.95 * main_size]))
    parts: list[str] = []
    state = 0  # -1 subscript, 0 normal, 1 superscript
    for char in chars:
        shift = main_baseline - char.baseline
        new_state = 0
        if char.size <= 0.9 * main_size and abs(shift) >= 0.15 * main_size:
            new_state = 1 if shift > 0 else -1
        if new_state != state and new_state != 0:
            parts.append("^" if new_state > 0 else "_")
        parts.append(char.text)
        state = new_state
    return "".join(parts)


def page_words(page: pymupdf.Page, cfg: Optional[PdfIoConfig] = None) -> list[PageWord]:
    """Return the words of the text layer with their display-space boxes and rotation."""
    cfg = cfg or PdfIoConfig()
    page_size = (page.rect.width, page.rect.height)
    pieces = [char for chars in _iter_spans(page, cfg) for char in chars]
    words: list[PageWord] = []
    for rotation in (0, 90, 270):
        group = [p for p in pieces if p.rotation == rotation]
        for row in _cluster_rows(group, cfg):
            current: list[_Piece] = []
            had_space = False
            for piece in [*row, None]:
                if piece is not None and piece.text.isspace():
                    had_space = True
                    continue
                split = piece is None or (bool(current) and _word_boundary(current[-1], piece, had_space, cfg))
                if split and current:
                    frame_bbox = (
                        min(c.x0 for c in current),
                        min(c.y0 for c in current),
                        max(c.x1 for c in current),
                        max(c.y1 for c in current),
                    )
                    words.append(PageWord(_word_text(current), from_reading_frame(frame_bbox, rotation, page_size), rotation))
                    current = []
                had_space = False
                if piece is not None:
                    current.append(piece)
    words.sort(key=lambda w: (w.rotation, w.bbox[1], w.bbox[0], w.text))
    return words


def text_layer_usable(lines: Sequence[TextLine], scanned: bool, cfg: PdfIoConfig) -> bool:
    """Decide whether a page's text layer can be trusted for layout analysis."""
    text = "".join(line.text for line in lines if line.rotation == 0 or not scanned)
    n_alnum = sum(ch.isalnum() for ch in text)
    if n_alnum < (cfg.min_usable_chars_scanned if scanned else cfg.min_usable_chars):
        return False
    n_good = sum(ch.isalnum() and ord(ch) < 0x250 or ch in " .,;:()[]-/%+'\"" for ch in text)
    return n_good >= cfg.min_good_char_fraction * max(len(text), 1)


def render_rgb(page: pymupdf.Page, dpi: float, clip: Optional[pymupdf.Rect] = None) -> tuple[np.ndarray, pymupdf.Pixmap]:
    """Render a page region to an RGB array without annotations; returns (array, pixmap)."""
    zoom = dpi / 72.0
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csRGB, alpha=False, annots=False
    )
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width * 3]
    return rgb.reshape(pix.height, pix.width, 3).copy(), pix


def render_gray(page: pymupdf.Page, dpi: float) -> np.ndarray:
    """Render a full page to a grayscale array without annotations."""
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False, annots=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width].copy()


# Neighbouring OCR words of one printed line are at most this many line heights apart. Word
# spaces are about 0.25-0.5 of the text height; column gutters of journal pages are 1.5-2.5.
_OCR_LINE_WORD_GAP = 1.2


def _ocr_line_heights(frames: Sequence[BBox]) -> list[float]:
    """Height of the printed line each OCR word sits on, in the reading frame.

    An OCR box is tight around a word's ink, so its height depends on the letters:
    "a" or "standard" (x-height only) is about 0.6-0.8 of "polystyrene" (ascenders and
    descenders). Used as a font size, that difference makes whole words look like sub- or
    superscripts. Words whose vertical centre lies inside each other's box and that follow
    each other within ``_OCR_LINE_WORD_GAP`` line heights are chained into one line, and
    every word of the chain gets the tallest box height of the chain.
    """
    n = len(frames)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(n), key=lambda i: (frames[i][0], frames[i][1]))
    for position, i in enumerate(order):
        a = frames[i]
        ca = 0.5 * (a[1] + a[3])
        for j in order[position + 1 :]:
            b = frames[j]
            tall = max(a[3] - a[1], b[3] - b[1], 1e-6)
            if b[0] - a[2] > _OCR_LINE_WORD_GAP * tall:
                continue
            cb = 0.5 * (b[1] + b[3])
            if a[1] <= cb <= a[3] or b[1] <= ca <= b[3]:
                parent[find(j)] = find(i)
    tallest: dict[int, float] = {}
    for i, frame in enumerate(frames):
        root = find(i)
        tallest[root] = max(tallest.get(root, 0.0), frame[3] - frame[1])
    return [tallest[find(i)] for i in range(n)]


def _ocr_pieces(tokens: Sequence[Any], scale: float, page_size: tuple[float, float], rotation: int) -> list[_Piece]:
    """Convert OCR word tokens (page-render pixels) to pieces in the reading frame.

    Every OCR token is a whole word, so each piece is marked as preceded by a space,
    and its size is the height of its printed line (``_ocr_line_heights``), measured in
    the reading frame: on a page read sideways the display-frame box height is the
    length of the word, not the height of its text.
    """
    kept: list[tuple[str, BBox]] = []
    for token in tokens:
        text = _clean_text(token.text).strip()
        if not text:
            continue
        bbox = tuple(value / scale for value in token.bbox)
        kept.append((text, to_reading_frame(bbox, rotation, page_size)))
    if not kept:
        return []
    frames = [frame for _, frame in kept]
    heights = sorted(max(1.0, f[3] - f[1]) for f in frames)
    median_height = heights[len(heights) // 2]
    line_heights = _ocr_line_heights(frames)
    pieces: list[_Piece] = []
    for (text, (fx0, fy0, fx1, fy1)), line_height in zip(kept, line_heights):
        height = max(line_height, 0.8 * median_height)
        pieces.append(_Piece(text, fx0, fy0, fx1, fy1, 0.5 * (fy0 + fy1), height, "", False, rotation, True))
    return pieces


def _lines_from_ocr(page: pymupdf.Page, ocr: Any, cfg: PdfIoConfig) -> list[TextLine]:
    """Run full-page OCR and rebuild reading lines from the recognised words."""
    rgb, _ = render_rgb(page, cfg.ocr_dpi)
    scale = cfg.ocr_dpi / 72.0
    page_size = (page.rect.width, page.rect.height)
    tokens = list(ocr.words(rgb, psm=cfg.ocr_psm, min_conf=cfg.ocr_min_conf))
    rotation = 0
    if len(tokens) < cfg.ocr_rotated_min_words:
        for candidate in (90, 270):
            turned = list(ocr.words(rgb, psm=cfg.ocr_psm, min_conf=cfg.ocr_min_conf, rotate=candidate))
            if len(turned) > max(len(tokens), cfg.ocr_rotated_min_words):
                tokens, rotation = turned, candidate
    pieces = _ocr_pieces(tokens, scale, page_size, rotation)
    return _pieces_to_lines(pieces, page_size, "ocr", cfg) if pieces else []


def page_text_lines(page: pymupdf.Page, ocr: Any = None, cfg: Optional[PdfIoConfig] = None) -> list[TextLine]:
    """Return the page's reading lines; pages without a usable text layer fall back to OCR.

    OCR runs only when ``ocr`` is given and reports ``available``. The returned
    lines have ``kind == "unknown"``; layout roles are assigned by ``figures.py``.
    """
    cfg = cfg or PdfIoConfig()
    page_size = (page.rect.width, page.rect.height)
    lines = _pieces_to_lines(_text_layer_pieces(page, cfg), page_size, "pdf_text", cfg)
    scanned = page_is_scanned(page_images(page), page.rect, cfg.scan_cover_fraction)
    if text_layer_usable(lines, scanned, cfg) or ocr is None or not getattr(ocr, "available", False):
        return lines
    ocr_lines = _lines_from_ocr(page, ocr, cfg)
    if not ocr_lines:
        log.warning("OCR found no text on page %d", page.number + 1)
        return lines
    return ocr_lines
