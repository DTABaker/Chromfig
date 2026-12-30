"""Find plot panels in a rendered figure: axes, ticks, labels, titles and calibrations.

The module works in figure pixels on the raster that the pipeline rendered. The
order of work is deskew (optional, by the caller), an ink mask, long straight
lines, tick strokes on each line, numeric labels next to each line, assembly of
lines into panels, and then per-axis annotation (labels matched to ticks, targeted
re-OCR for missing labels, titles, multipliers and calibration).

Conventions used inside this module: a horizontal line has ``along`` = column and
``across`` = row; a vertical line has ``along`` = row and ``across`` = column. The
``side`` of a line is -1 toward smaller ``across`` (up or left) and +1 toward larger
``across`` (down or right).
"""

from __future__ import annotations

import difflib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence

import numpy as np
from scipy import ndimage

from .calibrate import CalibConfig, fit_axis
from .flags import FLAG_DEFINITIONS, make_flag
from .models import Axis, BBox, FigureRaster, Panel, TextToken, Tick
from .ocr import DIGIT_WHITELIST, separator_evidence
from .textparse import (
    ParsedMultiplier,
    ParsedNumber,
    axis_vocabulary_hits,
    decimal_mark_evidence,
    looks_like_end_multiplier,
    parse_axis_end_multiplier,
    parse_axis_title,
    parse_tick_label,
    separator_readings,
)

logger = logging.getLogger(__name__)

# Text that can stand for a panel: "(a)", "A", "a)", "1)". Bare digits are only accepted outside the plot.
_PANEL_LABEL = re.compile(r"^(?:\(([A-Za-z0-9]{1,2})\)|([A-Za-z0-9]{1,2})\)|([A-Za-z]))\.?$")


class _EndMultiplierGrammar:
    """``_MULTIPLIER.match(text)``: the axis-end multiplier grammar of ``textparse`` (one grammar for titles and axis ends).

    It needs a times sign, a slash or brackets round an explicit power, and reads Unicode
    superscripts; a bare number such as "1000", "10^3" or "103" is never a multiplier.
    """

    @staticmethod
    def match(text: str) -> Optional[ParsedMultiplier]:
        return parse_axis_end_multiplier(text)


_MULTIPLIER = _EndMultiplierGrammar()
# The base of a raised exponent: "10", "2x10", or a lone times sign before 10 ("×10" of an axis-end "×10³").
_RAISED_BASE = re.compile(r"^(?:(?:\d+(?:[.,]\d+)?\s*)?[xX×*·]\s*)?10$")
_RAISED_EXPONENT = re.compile(r"^[-+−–]?\d{1,2}$")
_FLATTENED_POWER_FORM = re.compile(r"^10[^0-9]?\S?$|^10\d$")


@dataclass
class AxisConfig:
    """Thresholds for axis analysis. Lengths are figure pixels unless noted."""

    # Deskew: projection-profile search over +-deskew_max_deg.
    deskew_max_deg: float = 3.0
    deskew_coarse_step_deg: float = 0.25
    deskew_fine_step_deg: float = 0.02
    deskew_min_deg: float = 0.1  # do not resample for less skew than this
    deskew_max_points: int = 400_000

    # Ink: pixels whose strongest channel is this far below the background.
    ink_relative_threshold: float = 0.25  # of the 99.9th percentile of darkness
    ink_min_threshold: float = 40.0
    ink_max_threshold: float = 100.0
    soft_ink_fraction: float = 0.5  # of the ink threshold, for finding thin or light lines
    soft_ink_min_threshold: float = 22.0
    faint_line_factor: float = 1.3  # a line darker than this many ink thresholds is not faint

    # Text height: confident OCR words set the yardstick; garbage read on plot clutter is much smaller.
    text_height_min_conf: float = 75.0
    # Text height used when the figure has no readable tokens, in points of type size.
    fallback_type_size_pt: float = 8.0
    fallback_digit_height_fraction: float = 0.7
    pdf_token_ink_fraction: float = 0.68  # digit height as a fraction of a PDF text box height

    # Long straight lines (axes, frames). Sizes are relative to the text height.
    fragment_text_heights: float = 0.6  # opening length for line fragments
    fragment_min_px: int = 12
    gap_close_text_heights: float = 0.12  # gaps closed along a line before opening
    gap_close_min_px: int = 2
    min_line_shorter_side: float = 0.06  # of the shorter figure side
    min_line_text_heights: float = 3.0
    max_tilt_deg: float = 3.0
    line_max_thickness_text_heights: float = 0.8
    line_max_thickness_min_px: float = 6.0
    line_fit_tol_px: float = 1.2
    line_min_straight_fraction: float = 0.3  # inlier columns of the fit, of the component extent
    line_refine_iterations: int = 3  # refits of a line over its extended stretch
    line_ink_tolerance_px: int = 2  # ink this close to the fitted line counts as on the line
    line_thickness_percentile: float = 30.0  # thickness from the cleanest columns (data can run along a line)
    line_min_coverage: float = 0.85
    line_merge_gap_text_heights: float = 0.5
    line_merge_across_px: float = 2.0
    twin_min_overlap_fraction: float = 0.8  # of the shorter line: parallel lines with touching ink bands are one line
    stub_text_heights: float = 4.0  # a line running past a perpendicular line by less than this is cut there

    # Tick strokes attached to a line.
    tick_min_length_px: float = 2.5
    tick_min_length_thickness: float = 0.7
    tick_max_length_text_heights: float = 2.2
    tick_max_width_px: float = 4.0
    tick_max_width_thickness: float = 2.5
    tick_contact_gap_px: int = 1  # blank pixels allowed between line edge and tick
    tick_end_tolerance_px: float = 2.0  # how far beyond the line ends a tick may sit
    tick_both_tolerance_px: float = 1.5  # strokes on two sides closer than this are one tick
    major_min_length_ratio: float = 1.3
    major_min_length_gap_px: float = 1.5
    min_regular_ticks: int = 3
    # Regularity of a set of strokes (spacing, shape); rejects rough curves along a line.
    regular_min_strokes: int = 4
    regular_min_class: int = 3  # strokes of one length class needed to judge its spacing
    regular_class_ratio: float = 1.4  # lengths differing by this factor are separate classes
    regular_width_high: float = 2.0  # of the median stroke width
    regular_min_gap_px: float = 8.0  # median spacing below this is not a tick pattern
    regular_min_gap_text_heights: float = 0.25
    regular_gap_tolerance: float = 0.25  # of the base period, on a spacing
    regular_multiple_min_fraction: float = 0.75  # spacings that are multiples of the base period
    regular_smooth_ratio: float = 1.75  # adjacent spacings of a log axis differ by at most this
    regular_smooth_min_fraction: float = 0.7

    # Numeric labels next to a line.
    label_reach_text_heights: float = 3.5  # from the line edge to the near edge of a label
    label_end_margin_text_heights: float = 1.0  # along an x line, beyond its ends
    label_end_margin_y_text_heights: float = 0.5  # along a y line (x labels sit just below its end)
    label_max_height_text_heights: float = 1.8  # taller or smaller "numbers" are OCR artefacts
    label_min_height_text_heights: float = 0.35
    end_tick_text_heights: float = 0.6  # a label this close to a line end sits on the corner
    min_labels_for_fit: int = 3  # below this, labels without a tick mark join the fit at their centres
    lattice_ticks_min_labelled: int = 3  # labelled ticks needed to predict a hidden tick on their equal spacing
    lattice_ticks_gap_tol_px: float = 2.5  # spacings of the labelled ticks must be multiples of one step within this
    lattice_ticks_label_tol_step: float = 0.15  # a label may sit this far from a lattice position, as a fraction of the step
    lattice_ticks_label_tol_text_heights: float = 0.6  # ... and in text heights
    labels_off_ticks_min_fraction: float = 0.2  # of the labels of an axis, unmatched to any tick
    rounded_min_labels: int = 5
    rounded_min_pairs: int = 2  # adjacent repeated labels needed to treat labels as rounded
    rounded_max_spacing_ratio: float = 1.4  # kept ticks must stay evenly spaced within this ratio
    out_of_true_min_deg: float = 0.15  # tilt of an axis line worth reporting
    # Lost decimal separators, from the ink between digits (see ocr.separator_evidence).
    decimal_min_votes: int = 2  # labels that must show the same separator position
    decimal_min_vote_fraction: float = 0.3  # of the labels that could be examined
    decimal_crop_pad_text_heights: float = 0.15
    sibling_title_min_similarity: float = 0.8  # titles this close name the same quantity
    sibling_min_digit_overlap: float = 0.6  # of the labels, digits shared with a decimal sibling axis
    label_cluster_text_heights: float = 0.7
    # A word spanning two major ticks is taken as two labels read together only when the ticks
    # are at least this fraction of the word's length apart (fraction, no unit).
    merged_label_min_spacing_fraction: float = 0.3
    label_match_step_fraction: float = 0.4
    label_match_min_text_heights: float = 0.5
    label_match_max_text_heights: float = 1.6
    blocking_line_fraction: float = 0.3  # of this line's length: other lines that hide tokens

    # Targeted re-OCR of label slots.
    targeted_low_conf: float = 60.0
    targeted_quick_accept_conf: float = 85.0  # a single whitelist pass this confident is accepted
    targeted_override_margin: float = 15.0  # a targeted read replaces a word read this much more confident
    targeted_max_per_axis: int = 24
    targeted_max_per_figure: int = 60
    targeted_y_half_height_text_heights: float = 0.85
    targeted_x_half_width_text_heights: float = 2.2
    targeted_pad_px: int = 3
    targeted_max_center_offset: float = 0.6  # of the slot half-width: ink further off the tick is a neighbour's
    targeted_min_ink_px: int = 6
    targeted_min_ink_fraction: float = 0.6  # of major ticks, to search an axis with no labels read
    targeted_rotated_aspect: float = 1.4

    # Axis titles.
    title_reach_text_heights: float = 5.0  # beyond the labels
    title_gap_text_heights: float = 2.5  # largest word gap inside a title
    title_along_margin_text_heights: float = 4.0
    title_line_gap_text_heights: float = 0.8  # words this close across the reading direction form one line
    title_neighbor_band_text_heights: float = 2.5  # text this close to another panel's frame is that panel's
    title_neighbor_ratio: float = 0.6  # ...when it is also this much closer to that frame than to this axis's labels
    title_single_letter_centre_fraction: float = 0.2  # a one-letter title must sit this close to the axis middle
    title_strong_conf: float = 75.0  # a reading this confident needs no re-reading when it has enough letters or axis words
    title_strong_letters: int = 5
    title_vocabulary_bonus: float = 0.25  # score added per word of the axis vocabulary
    title_vocabulary_max_hits: int = 2
    title_margin_score: float = 0.02  # another reading must beat the current one by this score
    title_target_height_px: float = 34.0  # strip reads scale the text height to about this
    title_ocr_scales: tuple[float, ...] = (1.0, 1.5)
    title_ocr_psms: tuple[int, ...] = (7, 6, 11)
    title_min_word_conf: float = 30.0
    title_min_line_conf: float = 45.0  # a strip reading below this is not used
    title_single_letter_min_conf: float = 70.0
    title_accept_conf: float = 85.0  # stop trying once a strong reading is this confident
    title_edge_word_conf: float = 70.0  # short words at the ends of a strip reading below this are dropped
    title_max_ocr_per_figure: int = 40
    title_y_min_donors: int = 2  # a labelled y axis inherits a title only when this many aligned axes agree
    end_title_inside_text_heights: float = 3.0  # a title at the axis end, in line with the labels
    end_title_outside_text_heights: float = 8.0

    # Panel assembly.
    corner_tol_text_heights: float = 1.5
    corner_tol_axis_fraction: float = 0.1
    corner_min_px: float = 3.0
    axis_like_min_ticks: int = 4  # regular ticks that identify a line as an axis without labels
    frame_extent_overlap: float = 0.7  # top/right lines must overlap the opposite line this much
    y_axis_min_x_fraction: float = 0.12  # a y axis must be at least this long relative to its x axis
    partner_min_height_fraction: float = 0.5  # a bare corner line shorter than this fraction of the opposite one is data, not frame
    min_axis_ticks: int = 3
    min_axis_labels: int = 2
    # A label counts as a tick label of a line (evidence that the line is an axis) when its
    # centre is this close to a tick stroke, in text heights; annotation numbers beside a
    # peak stick sit near its leader lines but rarely this close.
    scale_label_tick_tol_text_heights: float = 0.25
    x_only_min_labels: int = 3
    x_only_label_center_min_labels: int = 4  # without ticks, this many labels in progression identify an axis
    supported_min_regular_labels: int = 3  # with a corner partner, a shorter clean progression is enough
    label_arithmetic_tolerance: float = 0.25
    label_arithmetic_min_fraction: float = 0.7
    restart_min_steps: float = 1.5  # a backward jump of this many label steps restarts the axis
    restart_value_tolerance_steps: float = 1.5  # the restart must return this close to the previous run's first value
    restart_max_run_ratio: float = 2.0  # label runs of a repeated axis have similar lengths
    restart_step_tolerance: float = 0.25  # steps within a run match the typical step this closely
    min_panel_text_heights: float = 3.0  # a plot area smaller than this is not a panel
    label_center_min_labels: int = 3
    shared_tick_match_fraction: float = 0.6
    shared_extent_tolerance_fraction: float = 0.02
    shared_title_min_similarity: float = 0.6  # axes whose titles match less than this are not assumed to share a scale

    # Panel labels.
    panel_label_outside_text_heights: float = 3.0
    panel_label_inside_fraction: float = 0.2
    single_panel_id: str = "main"

    calib: CalibConfig = field(default_factory=CalibConfig)


# --- Deskew ---------------------------------------------------------------------------------


def _background_level(rgb: np.ndarray) -> np.ndarray:
    """Per-channel background level: the most common value of each channel."""
    return np.array([np.bincount(rgb[..., c].ravel(), minlength=256).argmax() for c in range(3)], dtype=float)


def _darkness(rgb: np.ndarray) -> np.ndarray:
    """How far each pixel departs from the background, in its strongest channel (0-255)."""
    return np.clip(_background_level(rgb) - rgb.astype(np.float32), 0.0, 255.0).max(axis=2)


def _ink_threshold(dark: np.ndarray, cfg: AxisConfig) -> float:
    """Darkness above which a pixel counts as ink, relative to the strongest ink present."""
    return float(np.clip(cfg.ink_relative_threshold * np.percentile(dark, 99.9), cfg.ink_min_threshold, cfg.ink_max_threshold))


def _ink_mask(dark: np.ndarray, cfg: AxisConfig) -> np.ndarray:
    return dark >= _ink_threshold(dark, cfg)


def _shear_score(rows: np.ndarray, cols: np.ndarray, angle_deg: float) -> float:
    """Projection-profile sharpness of ink along horizontal and vertical lines skewed by ``angle_deg``."""
    slope = np.tan(np.deg2rad(angle_deg))
    score = 0.0
    for offsets in (rows - cols * slope, cols + rows * slope):
        bins = np.rint(offsets).astype(np.int64)
        histogram = np.bincount(bins - bins.min())
        score += float(np.square(histogram.astype(np.float64)).sum())
    return score


def _estimate_skew(rgb: np.ndarray, cfg: AxisConfig) -> float:
    """Return the skew of the page content in degrees (positive means clockwise as displayed)."""
    rows, cols = np.nonzero(_ink_mask(_darkness(rgb), cfg))
    if rows.size == 0:
        return 0.0
    step = rows.size // cfg.deskew_max_points + 1
    rows, cols = rows[::step].astype(np.float64), cols[::step].astype(np.float64)
    coarse = np.arange(-cfg.deskew_max_deg, cfg.deskew_max_deg + 1e-9, cfg.deskew_coarse_step_deg)
    best = float(coarse[np.argmax([_shear_score(rows, cols, a) for a in coarse])])
    span = cfg.deskew_coarse_step_deg
    fine = np.arange(best - span, best + span + 1e-9, cfg.deskew_fine_step_deg)
    scores = np.array([_shear_score(rows, cols, a) for a in fine])
    k = int(np.argmax(scores))
    if 0 < k < len(fine) - 1:  # parabolic refinement of the peak
        denom = scores[k - 1] - 2.0 * scores[k] + scores[k + 1]
        if denom < 0.0:
            return float(fine[k] + 0.5 * (scores[k - 1] - scores[k + 1]) / denom * cfg.deskew_fine_step_deg)
    return float(fine[k])


def deskew(raster: FigureRaster, cfg: Optional[AxisConfig] = None) -> FigureRaster:
    """Rotate a skewed raster straight and record the rotation in ``deskew_deg``.

    ``deskew_deg`` is the rotation applied to the image, counter-clockwise as
    displayed. The raster is returned unchanged when the skew is below
    ``cfg.deskew_min_deg``. The canvas is padded so that no content is cut off;
    ``origin_pt`` follows the padding, and ``px_to_pt`` remains approximate after
    rotation (the error is at most the skew angle times the distance from the centre).
    """
    cfg = cfg or AxisConfig()
    skew = _estimate_skew(raster.rgb, cfg)
    if abs(skew) < cfg.deskew_min_deg:
        return raster
    height, width = raster.rgb.shape[:2]
    pad = int(np.ceil(np.sin(np.deg2rad(abs(skew))) * max(height, width) / 2.0)) + 2
    background = _background_level(raster.rgb)
    padded = np.stack(
        [np.pad(raster.rgb[..., c], pad, constant_values=int(background[c])) for c in range(3)], axis=2
    )
    cos, sin = np.cos(np.deg2rad(skew)), np.sin(np.deg2rad(skew))
    centre = (np.array(padded.shape[:2], dtype=float) - 1.0) / 2.0
    matrix = np.array([[cos, sin], [-sin, cos]])
    offset = centre - matrix @ centre
    rotated = np.stack(
        [
            ndimage.affine_transform(padded[..., c], matrix, offset=offset, order=1, cval=float(background[c]))
            for c in range(3)
        ],
        axis=2,
    )
    origin = raster.px_to_pt(-float(pad), -float(pad))
    return replace(raster, rgb=rotated, origin_pt=origin, deskew_deg=raster.deskew_deg + skew)


# --- Tokens and context ---------------------------------------------------------------------


@dataclass
class _Token:
    """A text token with its parsed number and geometry."""

    token: TextToken
    parsed: Optional[ParsedNumber]
    x0: float
    y0: float
    x1: float
    y1: float
    used: bool = False

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def rotated(self) -> bool:
        return self.token.rotation != 0

    @property
    def text(self) -> str:
        return self.token.text


def _overlap_of_smaller(a: BBox, b: BBox) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0.0 or h <= 0.0:
        return 0.0
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    return w * h / min(area_a, area_b)


def _undoubled(text: str) -> Optional[str]:
    """``text`` with each character doubled reduced to one, or None if it is not doubled ("880000" -> "800")."""
    if len(text) < 2 or len(text) % 2:
        return None
    if all(text[i] == text[i + 1] for i in range(0, len(text), 2)):
        return text[::2]
    return None


def _dedupe_tokens(tokens: Sequence[TextToken]) -> list[TextToken]:
    """Keep born-digital tokens over OCR readings of the same ink.

    Some PDFs overprint each glyph, so the text layer repeats every character: a tick
    label "800" extracts as "880000" while OCR reads "800" with confidence. Such a word
    is dropped when OCR on the same ink reads the undoubled text.
    """
    ocr_tokens = [t for t in tokens if t.source != "pdf_text"]

    def doubled(token: TextToken) -> bool:
        single = _undoubled(token.text)
        return single is not None and any(o.text == single and _overlap_of_smaller(o.bbox, token.bbox) > 0.5 for o in ocr_tokens)

    pdf_tokens = [t for t in tokens if t.source == "pdf_text" and not doubled(t)]
    kept = list(pdf_tokens)
    for token in tokens:
        if token.source == "pdf_text":
            continue
        if any(_overlap_of_smaller(token.bbox, other.bbox) > 0.5 for other in pdf_tokens):
            continue
        kept.append(token)
    return kept


def _merge_raised_exponents(tokens: list[_Token], text_h: float) -> list[_Token]:
    """Join a base "10" (or "2x10") with a small raised group just right of it into "10^n"."""
    merged: list[_Token] = []
    consumed: set[int] = set()
    for i, base in enumerate(tokens):
        if i in consumed:
            continue
        if base.rotated or not _RAISED_BASE.match(base.text):
            merged.append(base)
            continue
        partner: Optional[int] = None
        for j, other in enumerate(tokens):
            if j == i or j in consumed or other.rotated or not _RAISED_EXPONENT.match(other.text):
                continue
            gap = other.x0 - base.x1
            if -0.2 * base.height <= gap <= 0.8 * base.height and other.height <= 0.8 * base.height and other.y1 <= base.cy + 0.3 * base.height:
                partner = j
                break
        if partner is None:
            merged.append(base)
            continue
        other = tokens[partner]
        consumed.add(partner)
        text = f"{base.text}^{other.text}"
        joined = TextToken(
            text=text,
            bbox=(min(base.x0, other.x0), min(base.y0, other.y0), max(base.x1, other.x1), max(base.y1, other.y1)),
            conf=min(base.token.conf, other.token.conf),
            source=base.token.source,
            rotation=0,
        )
        merged.append(_Token(joined, parse_tick_label(text), *joined.bbox))
    return merged


def _prepare_tokens(tokens: Sequence[TextToken], text_h: float) -> list[_Token]:
    prepared = [
        _Token(t, parse_tick_label(t.text), float(t.bbox[0]), float(t.bbox[1]), float(t.bbox[2]), float(t.bbox[3]))
        for t in _dedupe_tokens(tokens)
    ]
    prepared.sort(key=lambda t: (t.y0, t.x0, t.text))
    return _merge_raised_exponents(prepared, text_h)


def _estimate_text_height(tokens: Sequence[TextToken], raster: FigureRaster, cfg: AxisConfig) -> float:
    """Median height of the ink of upright tokens, falling back on the render resolution.

    Boxes from the PDF text layer span the font's ascent and descent, so they are
    scaled to the size of the digits that OCR boxes measure.
    """
    ocr_tokens = [t for t in tokens if t.rotation == 0 and t.source == "ocr" and sum(c.isalnum() for c in t.text) >= 2]
    # Small boxes that OCR hallucinates on plot clutter must not set the yardstick for real text.
    confident = [t.bbox[3] - t.bbox[1] for t in ocr_tokens if t.conf >= cfg.text_height_min_conf]
    if len(confident) >= 3:
        return float(np.median(confident))
    if len(ocr_tokens) >= 3:
        return float(np.median([t.bbox[3] - t.bbox[1] for t in ocr_tokens]))
    pdf_heights = [t.bbox[3] - t.bbox[1] for t in tokens if t.rotation == 0 and t.source == "pdf_text" and sum(c.isalnum() for c in t.text) >= 2]
    if len(pdf_heights) >= 3:
        return cfg.pdf_token_ink_fraction * float(np.median(pdf_heights))
    return cfg.fallback_digit_height_fraction * cfg.fallback_type_size_pt * raster.dpi / 72.0


@dataclass
class _Context:
    raster: FigureRaster
    dark: np.ndarray
    mask: np.ndarray
    soft_mask: np.ndarray  # lower threshold, for finding thin or light lines
    text_h: float
    tokens: list[_Token]
    ocr: Any
    cfg: AxisConfig
    ocr_budget: int
    title_budget: int = 0
    panel_rects: list[BBox] = field(default_factory=list)  # frames of all panels, for telling annotations from titles
    tick_tokens: dict[int, _Token] = field(default_factory=dict)  # id(tick) -> the word read at that tick
    slot_crops: dict[int, np.ndarray] = field(default_factory=dict)  # id(tick) -> the crop of a targeted read
    separator_votes: dict[int, tuple[Counter, int]] = field(default_factory=dict)  # id(axis) -> votes and labels examined
    primary_labels: dict[int, list[tuple[int, float]]] = field(default_factory=dict)  # id(token) -> (id(panel draft), distance) on primary axes
    label_token_ids: set[int] = field(default_factory=set)  # id(token) of every word collected as a tick label of any line
    decimal_mark: Optional[tuple[Optional[str], list[str]]] = None  # the figure's decimal mark and the words that show it (computed once)
    title_remainder_flags: dict[int, tuple[str, Any]] = field(default_factory=dict)  # id(axis) -> (strip title, axis_title_partly_unread flag)

    def view(self, orient: str, soft: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return (mask, darkness) indexed as [across, along] for a line orientation."""
        mask = self.soft_mask if soft else self.mask
        return (mask, self.dark) if orient == "h" else (mask.T, self.dark.T)


# --- Long straight lines ---------------------------------------------------------------------


@dataclass
class _Stroke:
    """A short perpendicular stroke attached to a line."""

    pos: float  # sub-pixel position along the line
    length: float
    width: float
    side: int


@dataclass
class _Label:
    """A numeric token next to a line."""

    pos: float  # along the line
    near: float  # distance from the line edge to the near edge of the token
    token: _Token
    suspect: bool = False  # the token box overlaps the line, so its text may include tick marks


@dataclass
class _Segment:
    """A straight line; across = a * along + b."""

    orient: str
    a: float
    b: float
    start: float
    end: float
    thickness: float
    coverage: float
    strokes: dict[int, list[_Stroke]] = field(default_factory=lambda: {-1: [], 1: []})
    labels: dict[int, list[_Label]] = field(default_factory=lambda: {-1: [], 1: []})

    @property
    def length(self) -> float:
        return self.end - self.start

    def across(self, along: float) -> float:
        return self.a * along + self.b

    @property
    def mid_across(self) -> float:
        return self.across(0.5 * (self.start + self.end))

    def tick_count(self, side: int) -> int:
        return len(self.strokes[side])


def _robust_line(x: np.ndarray, y: np.ndarray, tol_floor: float) -> tuple[float, float, np.ndarray]:
    """Deterministic robust fit of y = a x + b; returns a, b and the inlier mask."""
    n = x.size
    step = max(n // 2, 1)
    if n <= step:
        return 0.0, float(np.median(y)), np.ones(n, dtype=bool)
    a = float(np.median((y[step:] - y[:-step]) / (x[step:] - x[:-step])))
    b = float(np.median(y - a * x))
    inliers = np.ones(n, dtype=bool)
    for _ in range(8):
        residual = np.abs(y - (a * x + b))
        tol = max(tol_floor, 3.0 * float(np.median(residual[inliers])))
        updated = residual <= tol
        if updated.sum() < 2:
            break
        a, b = np.polyfit(x[updated], y[updated], 1)
        a, b = float(a), float(b)
        if np.array_equal(updated, inliers):
            break
        inliers = updated
    return a, b, inliers


def _longest_stretch(values: np.ndarray, max_gap: float) -> tuple[int, int]:
    """Return the first and last index of the longest stretch of sorted values without a gap."""
    splits = np.nonzero(np.diff(values) > max_gap)[0]
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [values.size - 1]))
    k = int(np.argmax(values[ends] - values[starts]))
    return int(starts[k]), int(ends[k])


def _sample(view: np.ndarray, rows: np.ndarray, cols: np.ndarray, fill: Any) -> np.ndarray:
    """Sample ``view`` at integer rows and cols; outside the image returns ``fill``."""
    out = np.full(rows.shape, fill, dtype=view.dtype)
    valid = (rows >= 0) & (rows < view.shape[0]) & (cols >= 0) & (cols < view.shape[1])
    out[valid] = view[rows[valid], cols[valid]]
    return out


def _measure_segment(
    mask: np.ndarray, dark: np.ndarray, a: float, b: float, along: np.ndarray, cfg: AxisConfig
) -> tuple[float, float, float, float]:
    """Refine a line with darkness centroids; returns (a, b, thickness, coverage)."""
    rows = np.rint(a * along + b).astype(int)
    half_window = 4
    offsets = np.arange(-half_window, half_window + 1)
    grid_rows = rows[:, None] + offsets[None, :]
    grid_cols = np.repeat(along[:, None], offsets.size, axis=1)
    ink = _sample(mask, grid_rows, grid_cols, False)
    counts = ink.sum(axis=1)
    centre_ink = ink[:, half_window - 1 : half_window + 2].any(axis=1)
    coverage = float(centre_ink.mean())
    thickness = float(np.percentile(counts[centre_ink], cfg.line_thickness_percentile)) if centre_ink.any() else 1.0
    darkness = _sample(dark, grid_rows, grid_cols, 0.0).astype(np.float64)
    darkness[~ink] = 0.0
    total = darkness.sum(axis=1)
    keep = centre_ink & (total > 0.0) & (counts <= thickness + 1)
    if keep.sum() >= 2:
        centroid = rows[keep] + (darkness[keep] * offsets).sum(axis=1) / total[keep]
        a, b, _ = _robust_line(along[keep].astype(float), centroid, cfg.line_fit_tol_px)
    return a, b, max(thickness, 1.0), coverage


def _ink_stretch(mask: np.ndarray, a: float, b: float, span: np.ndarray, frag: int, cfg: AxisConfig) -> Optional[tuple[float, float]]:
    """Return the longest stretch of a fitted line (start, end) that has ink along it."""
    rows = np.rint(a * span + b).astype(int)
    tol = cfg.line_ink_tolerance_px
    ink_near = _sample(mask, rows[:, None] + np.arange(-tol, tol + 1)[None, :], np.repeat(span[:, None], 2 * tol + 1, axis=1), False).any(axis=1)
    if not ink_near.any():
        return None
    columns = span[ink_near].astype(float)
    first, last = _longest_stretch(columns, 2.0 * frag)
    return float(columns[first]), float(columns[last])


def _refine_line(
    mask: np.ndarray,
    dark: np.ndarray,
    a: float,
    b: float,
    span: np.ndarray,
    frag: int,
    min_length: float,
    max_thick: float,
    tilt_limit: float,
    orient: str,
    cfg: AxisConfig,
) -> Optional[_Segment]:
    """Grow and refit a line from a first estimate; None when it is too short, thick or tilted.

    The extent is judged on ink along the fitted line, so that clutter touching the
    line (markers, a curve running along it) does not split it. Refit on the extended
    stretch, because a fit from one part drifts by a pixel or two over a long line.
    """
    start, end = None, None
    stretch = None
    thickness, coverage = 1.0, 0.0
    for _ in range(cfg.line_refine_iterations):
        stretch = _ink_stretch(mask, a, b, span, frag, cfg)
        if stretch is None:
            break
        start, end = stretch
        if end - start < min_length / 3.0:
            stretch = None
            break
        whole = np.arange(int(start), int(end) + 1)
        a, b, thickness, coverage = _measure_segment(mask, dark, a, b, whole, cfg)
    if start is None or end is None or stretch is None:
        return None
    if thickness > max_thick or abs(a) > tilt_limit:
        return None
    return _Segment(orient, a, b, start, end, thickness, coverage)


def _drop_overlapping_twins(segments: list[_Segment], ctx: _Context) -> list[_Segment]:
    """Keep one line of a set of parallel lines whose ink bands overlap: they are one thick line.

    A thick axis drawn over a noisy baseline yields several fits a few pixels apart. The
    line kept is the one with the most labels, then the most tick strokes, then the longest.
    """
    cfg = ctx.cfg

    def score(seg: _Segment) -> tuple[int, int, float]:
        return (max(len(seg.labels[-1]), len(seg.labels[1])), max(seg.tick_count(-1), seg.tick_count(1)), seg.length)

    ordered = sorted(segments, key=score, reverse=True)
    kept: list[_Segment] = []
    for seg in ordered:
        twin = False
        for other in kept:
            overlap = min(seg.end, other.end) - max(seg.start, other.start)
            if overlap < cfg.twin_min_overlap_fraction * min(seg.length, other.length):
                continue
            mid = 0.5 * (max(seg.start, other.start) + min(seg.end, other.end))
            if abs(seg.across(mid) - other.across(mid)) <= 0.5 * (seg.thickness + other.thickness):
                twin = True
                break
        if not twin:
            kept.append(seg)
    return sorted(kept, key=lambda s: (s.mid_across, s.start))


def _parallel_runs(component: np.ndarray, min_length: float, cfg: AxisConfig) -> list[int]:
    """Rows (across positions) of a wide component that each hold a long straight run of ink."""
    profile = component.sum(axis=1).astype(float)
    if profile.size < 3:
        return []
    smooth = np.convolve(profile, np.ones(3), mode="same")  # a line one or two pixels off a row
    need = max(min_length, cfg.line_min_straight_fraction * component.shape[1])
    rows: list[int] = []
    for r in range(profile.size):
        if profile[r] < need:
            continue
        lo, hi = max(r - 1, 0), min(r + 2, profile.size)
        if smooth[r] >= smooth[lo:hi].max() and (not rows or r - rows[-1] > 2):
            rows.append(r)
    return rows


def _find_segments(ctx: _Context, orient: str) -> list[_Segment]:
    """Find long, straight, thin lines of one orientation."""
    cfg = ctx.cfg
    mask, dark = ctx.view(orient, soft=True)
    text_h = ctx.text_h
    gap = max(cfg.gap_close_min_px, int(round(cfg.gap_close_text_heights * text_h)))
    frag = max(cfg.fragment_min_px, int(round(cfg.fragment_text_heights * text_h)))
    min_length = max(cfg.min_line_shorter_side * min(mask.shape), cfg.min_line_text_heights * text_h)
    max_thick = max(cfg.line_max_thickness_min_px, cfg.line_max_thickness_text_heights * text_h)
    tilt_limit = np.tan(np.deg2rad(cfg.max_tilt_deg))
    work = mask.astype(np.uint8)
    closed = ndimage.minimum_filter1d(ndimage.maximum_filter1d(work, gap, axis=1), gap, axis=1)
    opened = ndimage.maximum_filter1d(ndimage.minimum_filter1d(closed, frag, axis=1), frag, axis=1).astype(bool)
    labels, count = ndimage.label(opened, structure=np.ones((3, 3), dtype=bool))
    found: list[_Segment] = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        across_slice, along_slice = slices
        extent = along_slice.stop - along_slice.start
        if extent < min_length / 3.0:
            continue
        component = labels[slices] == index
        counts = component.sum(axis=0)
        cols = np.nonzero(counts)[0]
        rows_mean = (component * np.arange(component.shape[0])[:, None]).sum(axis=0)[cols] / counts[cols]
        along = cols.astype(float) + along_slice.start
        across = rows_mean + across_slice.start
        span = np.arange(along_slice.start, along_slice.stop)
        starts: list[tuple[float, float]] = []
        a, b, inliers = _robust_line(along, across, cfg.line_fit_tol_px)
        if abs(a) <= tilt_limit and inliers.sum() >= cfg.line_min_straight_fraction * extent:
            starts.append((a, b))
        # Parallel lines joined by clutter (an axis and the peak sticks beside it, bridged by a
        # noisy baseline) form one wide component whose mean row fits none of them. Each long
        # straight run inside it is tried as a line of its own.
        if component.shape[0] > max_thick:
            starts.extend((0.0, float(row + across_slice.start)) for row in _parallel_runs(component, min_length, cfg))
        for a0, b0 in starts:
            seg = _refine_line(mask, dark, a0, b0, span, frag, min_length, max_thick, tilt_limit, orient, cfg)
            if seg is not None:
                found.append(seg)
    merged = _merge_collinear(found, ctx)
    result = []
    for seg in merged:
        if seg.length < min_length or seg.coverage < cfg.line_min_coverage:
            continue
        result.append(seg)
    return sorted(result, key=lambda s: (s.mid_across, s.start))


def _merge_collinear(segments: list[_Segment], ctx: _Context) -> list[_Segment]:
    """Join collinear pieces of one line separated by a small gap."""
    cfg = ctx.cfg
    merge_gap = cfg.line_merge_gap_text_heights * ctx.text_h
    ordered = sorted(segments, key=lambda s: (s.start, s.mid_across))
    result: list[_Segment] = []
    for seg in ordered:
        joined = False
        for host in reversed(result):
            gap = seg.start - host.end
            if gap > merge_gap:
                continue
            tol = max(cfg.line_merge_across_px, 0.5 * max(seg.thickness, host.thickness))
            if abs(host.across(seg.start) - seg.across(seg.start)) <= tol and abs(host.across(seg.end) - seg.across(seg.end)) <= tol:
                host.end = max(host.end, seg.end)
                joined = True
                break
        if not joined:
            result.append(seg)
    # Re-measure merged lines over their full extent.
    return result


# --- Ticks -----------------------------------------------------------------------------------


def _is_faint_line(seg: _Segment, ctx: _Context) -> bool:
    """True when a line is so light that the normal ink mask only partly covers it."""
    cfg = ctx.cfg
    mask, dark = ctx.view(seg.orient)
    along = np.arange(int(seg.start), int(seg.end) + 1)
    rows = np.rint(seg.a * along + seg.b).astype(int)
    line_darkness = float(np.median(_sample(dark, rows, along, 0.0)))
    return line_darkness < cfg.faint_line_factor * _ink_threshold(ctx.dark, cfg)


def _scan_strokes(seg: _Segment, ctx: _Context) -> None:
    """Find tick-like strokes attached to a line, on each side, in place."""
    cfg = ctx.cfg
    # Ticks of a faint line are as faint as the line itself: use the soft mask for those.
    mask, dark = ctx.view(seg.orient, soft=_is_faint_line(seg, ctx))
    along_size = mask.shape[1]
    lo = int(max(np.floor(seg.start - cfg.tick_end_tolerance_px), 0))
    hi = int(min(np.ceil(seg.end + cfg.tick_end_tolerance_px), along_size - 1))
    if hi - lo < 3:
        return
    along = np.arange(lo, hi + 1)
    centre = seg.a * along + seg.b
    half = seg.thickness / 2.0
    max_len = max(int(round(cfg.tick_max_length_text_heights * ctx.text_h)), 4)
    min_len = max(cfg.tick_min_length_px, cfg.tick_min_length_thickness * seg.thickness)
    max_width = max(cfg.tick_max_width_px, cfg.tick_max_width_thickness * seg.thickness)
    contact = cfg.tick_contact_gap_px
    for side in (-1, 1):
        edge = centre + side * half
        first = (np.ceil(edge - 0.2) if side > 0 else np.floor(edge + 0.2)).astype(int)
        k = np.arange(0, max_len + contact + 2)
        rows = first[None, :] + side * k[:, None]
        cols = np.repeat(along[None, :], k.size, axis=0)
        strip = _sample(mask, rows, cols, False)
        # Run length from the first ink pixel within the contact gap.
        sentinel = np.vstack([strip, np.zeros((1, along.size), dtype=bool)])
        runs = np.zeros(along.size, dtype=int)
        started = np.zeros(along.size, dtype=bool)
        for offset in range(contact + 1):
            starts_here = strip[offset] & ~started
            if starts_here.any():
                runs[starts_here] = np.argmin(sentinel[offset:, starts_here], axis=0)
                started |= starts_here
        hit = runs >= min_len
        edges = np.diff(np.concatenate(([0], hit.astype(int), [0])))
        starts_idx, stops_idx = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0] - 1
        strokes: list[_Stroke] = []
        dark_strip = _sample(dark, rows, cols, 0.0).astype(np.float64)
        for a0, a1 in zip(starts_idx, stops_idx):
            width = float(a1 - a0 + 1)
            length = float(np.median(runs[a0 : a1 + 1]))
            if width > max_width or length >= max_len or length < min_len:
                continue
            stem = max(2, int(0.6 * length))
            low = max(a0 - 1, 0)
            high = min(a1 + 1, along.size - 1)
            profile = dark_strip[:stem, low : high + 1].mean(axis=0)
            weight = profile - profile.min()
            pos = float(along[low] + (weight * np.arange(weight.size)).sum() / weight.sum()) if weight.sum() > 0.0 else 0.5 * float(along[a0] + along[a1])
            strokes.append(_Stroke(pos, length, width, side))
        seg.strokes[side] = _filter_regular_strokes(strokes, ctx)


def _gaps_look_regular(gaps: np.ndarray, cfg: AxisConfig) -> bool:
    """True when spacings look like tick marks: multiples of one period, or the shrinking gaps of a log axis."""
    if gaps.size == 0:
        return False
    positive = gaps[gaps > 0.0]
    if positive.size == 0:
        return False
    period = float(np.percentile(positive, 25))
    multiples = gaps / period
    on_lattice = np.abs(multiples - np.round(multiples)) * period <= cfg.regular_gap_tolerance * period
    if float(np.mean(on_lattice & (np.round(multiples) >= 1.0))) >= cfg.regular_multiple_min_fraction:
        return True
    if gaps.size < 3:
        return False
    ratios = gaps[1:] / gaps[:-1]
    smooth = np.mean((ratios >= 1.0 / cfg.regular_smooth_ratio) & (ratios <= cfg.regular_smooth_ratio))
    return bool(smooth >= cfg.regular_smooth_min_fraction)


def _length_classes(strokes: list[_Stroke], cfg: AxisConfig) -> list[list[_Stroke]]:
    """Group strokes into classes of similar length (major and minor ticks form separate classes)."""
    ordered = sorted(strokes, key=lambda s: s.length)
    classes: list[list[_Stroke]] = [[ordered[0]]]
    for stroke in ordered[1:]:
        previous = classes[-1][-1].length
        if stroke.length - previous >= cfg.major_min_length_gap_px and stroke.length >= cfg.regular_class_ratio * previous:
            classes.append([stroke])
        else:
            classes[-1].append(stroke)
    return classes


def _filter_regular_strokes(strokes: list[_Stroke], ctx: _Context) -> list[_Stroke]:
    """Keep the stroke classes that look like tick marks: similar shape and regular spacing.

    A rough curve running along a line produces many short strokes of random length
    at random positions; such a set has no regular class and is rejected as a whole,
    so that the line does not pass for an axis.
    """
    cfg = ctx.cfg
    if len(strokes) < cfg.regular_min_strokes:
        return strokes
    min_gap = max(cfg.regular_min_gap_px, cfg.regular_min_gap_text_heights * ctx.text_h)
    all_widths = np.array([s.width for s in strokes])
    global_limit = cfg.regular_width_high * float(np.median(all_widths)) + 1.0
    regular: list[_Stroke] = []
    small: list[_Stroke] = []
    # Width is judged within a length class: major ticks can be several times wider than minor ticks.
    for group in _length_classes(strokes, cfg):
        widths = np.array([s.width for s in group])
        limit = cfg.regular_width_high * float(np.median(widths)) + 1.0
        kept = [s for s in group if s.width <= limit]
        if len(kept) < cfg.regular_min_class:
            small.extend(s for s in kept if s.width <= global_limit)
            continue
        gaps = np.diff(np.array(sorted(s.pos for s in kept)))
        if float(np.median(gaps)) >= min_gap and _gaps_look_regular(gaps, cfg):
            regular.extend(kept)
    if not regular:
        return []
    return sorted(regular + small, key=lambda s: s.pos)


def _tick_list(seg: _Segment, outer: int, ctx: _Context) -> list[Tick]:
    """Build the ticks of an axis from strokes on both sides."""
    cfg = ctx.cfg
    outer_strokes = seg.strokes[outer]
    inner_strokes = seg.strokes[-outer]
    tol = cfg.tick_both_tolerance_px
    merged: list[tuple[float, float, str]] = []
    used_inner = np.zeros(len(inner_strokes), dtype=bool)
    for stroke in outer_strokes:
        best: Optional[int] = None
        best_dist = tol
        for i, other in enumerate(inner_strokes):
            if not used_inner[i] and abs(other.pos - stroke.pos) <= best_dist:
                best_dist = abs(other.pos - stroke.pos)
                best = i
        if best is not None:
            used_inner[best] = True
            merged.append((0.5 * (stroke.pos + inner_strokes[best].pos), stroke.length + inner_strokes[best].length, "both"))
        else:
            merged.append((stroke.pos, stroke.length, "out"))
    leftovers = [s for i, s in enumerate(inner_strokes) if not used_inner[i]]
    # Inner strokes alone count as ticks only when there are enough of them or no outer ticks.
    if len(outer_strokes) < cfg.min_regular_ticks or len(leftovers) >= cfg.min_regular_ticks:
        merged.extend((s.pos, s.length, "in") for s in leftovers)
    merged.sort(key=lambda m: m[0])
    if not merged:
        return []
    lengths = np.array([m[1] for m in merged])
    majors = _major_flags(lengths, cfg)
    return [Tick(pos=m[0], major=bool(majors[i]), length_px=m[1], side=m[2], position_source="ink") for i, m in enumerate(merged)]


def _major_flags(lengths: np.ndarray, cfg: AxisConfig) -> np.ndarray:
    """Split tick lengths into major (long) and minor (short) by the largest gap."""
    majors = np.ones(lengths.size, dtype=bool)
    if lengths.size < 4:
        return majors
    values = np.sort(lengths)
    gaps = values[1:] - values[:-1]
    ratios = values[1:] / np.maximum(values[:-1], 1e-9)
    candidates = np.nonzero((gaps >= cfg.major_min_length_gap_px) & (ratios >= cfg.major_min_length_ratio))[0]
    if candidates.size == 0:
        return majors
    # Use the largest gap among the acceptable ones.
    split = int(candidates[np.argmax(gaps[candidates])])
    threshold = 0.5 * (values[split] + values[split + 1])
    return lengths >= threshold


# --- Labels ----------------------------------------------------------------------------------


def _collect_labels(seg: _Segment, others: Sequence[_Segment], ctx: _Context) -> None:
    """Find the numeric tokens adjacent to a line, on each side, in place."""
    cfg = ctx.cfg
    th = ctx.text_h
    margin = cfg.label_end_margin_text_heights * th
    reach = cfg.label_reach_text_heights * th
    cluster = cfg.label_cluster_text_heights * th
    half = seg.thickness / 2.0
    for side in (-1, 1):
        found: list[_Label] = []
        for tok in ctx.tokens:
            if tok.parsed is None:
                continue
            size = tok.width if tok.rotated else tok.height  # height across the reading direction
            if tok.token.source == "pdf_text":
                size *= cfg.pdf_token_ink_fraction
            if size > cfg.label_max_height_text_heights * th or size < cfg.label_min_height_text_heights * th:
                continue
            if seg.orient == "h":
                if tok.rotated:
                    continue
                along, near_edge = tok.cx, (tok.y0 if side > 0 else tok.y1)
                end_margin = margin
            else:
                along, near_edge = tok.cy, (tok.x0 if side > 0 else tok.x1)
                end_margin = cfg.label_end_margin_y_text_heights * th
            if along < seg.start - end_margin or along > seg.end + end_margin:
                continue
            distance = side * (near_edge - seg.across(along)) - half
            if distance < -th or distance > reach:
                continue
            if _blocked(seg, side, along, max(distance, 0.0), others, ctx):
                continue
            # A box reaching over the line edge has absorbed a tick mark: its text is suspect.
            found.append(_Label(along, max(distance, 0.0), tok, suspect=distance < 0.0))
        seg.labels[side] = _select_label_group(found, seg, cluster, ctx)


def _blocked(seg: _Segment, side: int, along: float, distance: float, others: Sequence[_Segment], ctx: _Context) -> bool:
    """True when another line lies between this line and a token at ``distance``."""
    cfg = ctx.cfg
    here = seg.across(along)
    for other in others:
        if other is seg or other.length < cfg.blocking_line_fraction * seg.length:
            continue
        if not (other.start - ctx.text_h <= along <= other.end + ctx.text_h):
            continue
        gap = side * (other.across(along) - here) - other.thickness
        if 0.0 < gap < distance:
            return True
    return False


def _select_label_group(found: list[_Label], seg: _Segment, cluster: float, ctx: _Context) -> list[_Label]:
    """Pick the row (or column) of labels that best explains the ticks of this line.

    Groups are compared by how many of their tokens sit on a tick, then how many
    distinct numbers they hold, then their size, then their distance from the line.
    """
    if not found:
        return []
    found = sorted(found, key=lambda lab: (lab.near, lab.pos))
    groups: list[list[_Label]] = []
    for label in found:
        if groups and label.near - groups[-1][0].near <= cluster:
            groups[-1].append(label)
        else:
            groups.append([label])
    tick_positions = np.array([s.pos for strokes in seg.strokes.values() for s in strokes])
    tol = ctx.cfg.label_match_min_text_heights * ctx.text_h

    def rank(group: list[_Label]) -> tuple[int, int, int, float]:
        positions = np.array([lab.pos for lab in group])
        aligned = int(np.sum(np.abs(positions[:, None] - tick_positions[None, :]).min(axis=1) <= tol)) if tick_positions.size else 0
        distinct = len({lab.token.parsed.value for lab in group if lab.token.parsed is not None})
        return (aligned, distinct, len(group), -group[0].near)

    best = max(groups, key=rank)
    unique: list[_Label] = []
    for label in sorted(best, key=lambda lab: (-lab.token.token.conf, lab.pos)):
        if not any(abs(label.pos - other.pos) < cluster for other in unique):
            unique.append(label)
    return sorted(unique, key=lambda lab: lab.pos)


# --- Panel assembly --------------------------------------------------------------------------


@dataclass
class _Corner:
    h: int  # index into horizontal lines
    v: int  # index into vertical lines
    h_end: str  # "start" (left end) or "end" (right end)
    v_end: str  # "start" (top end) or "end" (bottom end)
    gap: float


@dataclass
class _PanelDraft:
    """Lines chosen for a panel before annotation."""

    x_seg: _Segment
    x_side: str  # bottom | top
    y_seg: Optional[_Segment] = None
    y_side: str = "left"
    other_h: Optional[_Segment] = None  # the frame line opposite the x axis
    other_v: Optional[_Segment] = None  # the frame line opposite the y axis
    x_range: Optional[tuple[float, float]] = None  # sub-range when the line is split
    broken: bool = False


def _corners(hs: Sequence[_Segment], vs: Sequence[_Segment], ctx: _Context) -> list[_Corner]:
    """Find line ends that meet, within a tolerance scaled to text size and axis length.

    One of the two lines may run on past the junction by a short stub (a permissive
    mask can extend a line through adjoining text); the corner is still recorded.
    """
    cfg = ctx.cfg
    stub_limit = cfg.stub_text_heights * ctx.text_h
    found: list[_Corner] = []
    for ih, h in enumerate(hs):
        for iv, v in enumerate(vs):
            tol = max(
                cfg.corner_min_px + max(h.thickness, v.thickness),
                min(cfg.corner_tol_text_heights * ctx.text_h, cfg.corner_tol_axis_fraction * min(h.length, v.length)),
            )
            row = h.across(v.across(0.5 * (v.start + v.end)))
            col = v.across(row)
            row = h.across(col)
            for h_end, h_pos in (("start", h.start), ("end", h.end)):
                h_offset = (col - h_pos) if h_end == "start" else (h_pos - col)  # positive inside the line
                if abs(h_offset) > tol and not (0.0 < h_offset <= stub_limit):
                    continue
                for v_end, v_pos in (("start", v.start), ("end", v.end)):
                    v_offset = (row - v_pos) if v_end == "start" else (v_pos - row)
                    if abs(v_offset) > tol and not (0.0 < v_offset <= stub_limit):
                        continue
                    if abs(h_offset) > tol and abs(v_offset) > tol:
                        continue  # a true crossing, not a corner
                    found.append(_Corner(ih, iv, h_end, v_end, abs(h_offset) + abs(v_offset)))
    found.sort(key=lambda c: c.gap)
    return found


def _has_tick_evidence(seg: _Segment, cfg: AxisConfig) -> bool:
    return max(seg.tick_count(-1), seg.tick_count(1)) >= cfg.min_axis_ticks


def _is_axis_like(seg: _Segment, cfg: AxisConfig) -> bool:
    """A line with labels, or with enough regular ticks to pass for an axis without labels."""
    return max(seg.tick_count(-1), seg.tick_count(1)) >= cfg.axis_like_min_ticks or max(len(seg.labels[-1]), len(seg.labels[1])) >= cfg.min_axis_labels


def _labels_on_ticks(seg: _Segment, side: int, ctx: _Context) -> int:
    """Labels on one side of a line that sit at one of its tick strokes or at one of its ends.

    A tick label is printed at its tick mark; the ends count because a frame corner hides
    the end tick. Annotation numbers beside a peak stick sit at neither.
    """
    tol = ctx.cfg.scale_label_tick_tol_text_heights * ctx.text_h
    end_tol = ctx.cfg.end_tick_text_heights * ctx.text_h
    strokes = np.array([s.pos for both in seg.strokes.values() for s in both])
    count = 0
    for label in seg.labels[side]:
        if label.suspect:
            continue  # text lying across the line is an annotation crossing it, not a label beside it
        at_stroke = strokes.size > 0 and float(np.min(np.abs(strokes - label.pos))) <= tol
        at_end = abs(label.pos - seg.start) <= end_tol or abs(label.pos - seg.end) <= end_tol
        count += bool(at_stroke or at_end)
    return count


def _carries_scale(seg: _Segment, side: int, ctx: _Context) -> bool:
    """True when the labels on one side of a line are tick labels: at tick marks, or a clean progression."""
    cfg = ctx.cfg
    return _labels_on_ticks(seg, side, ctx) >= cfg.min_axis_labels or _labels_are_regular(seg.labels[side], cfg, cfg.supported_min_regular_labels)


def _clip_segment(seg: _Segment, low: float, high: float, label_margin: float = 0.0) -> _Segment:
    """A copy of a line limited to [low, high]; labels may sit ``label_margin`` beyond its ends."""
    clipped = _Segment(seg.orient, seg.a, seg.b, low, high, seg.thickness, seg.coverage)
    for side in (-1, 1):
        clipped.strokes[side] = [s for s in seg.strokes[side] if low - 2.0 <= s.pos <= high + 2.0]
        clipped.labels[side] = [lab for lab in seg.labels[side] if low - label_margin <= lab.pos <= high + label_margin]
    return clipped


def _spans_to_far_side(other: _Segment, seg: _Segment, vertical: Sequence[_Segment], tol: float) -> bool:
    """True when ``other`` (horizontal) runs from vertical line ``seg`` to another vertical line."""
    row = other.mid_across
    near_here = abs(seg.across(row) - other.start) <= tol or abs(seg.across(row) - other.end) <= tol
    if not near_here:
        return False
    for v in vertical:
        if v is seg or not (v.start - tol <= row <= v.end + tol):
            continue
        far = v.across(row)
        if (abs(far - other.start) <= tol or abs(far - other.end) <= tol) and abs(far - seg.across(row)) > 0.5 * other.length:
            return True
    return False


def _split_at_junctions(lines: list[_Segment], crossing: Sequence[_Segment], ctx: _Context, need_labels: bool) -> list[_Segment]:
    """Split lines where an axis-like perpendicular line ends on them (T-junction).

    With ``need_labels`` the perpendicular line must carry numeric labels of its own,
    because a long straight data line can look like an axis with a few strokes on it.
    """
    cfg = ctx.cfg
    result: list[_Segment] = []
    for seg in lines:
        cuts: list[float] = []
        for other in crossing:
            tol = max(cfg.corner_min_px + max(seg.thickness, other.thickness), cfg.corner_tol_text_heights * ctx.text_h)
            along = other.across(seg.across(0.5 * (other.start + other.end)))  # where the other line crosses this one
            across = seg.across(along)
            if not (seg.start + 2.0 * tol < along < seg.end - 2.0 * tol):
                continue
            if abs(across - other.start) > tol and abs(across - other.end) > tol:
                continue
            if need_labels:
                # The labels must be tick labels (at tick marks or in a progression): numbers
                # printed beside a tall peak stick are annotations, and the stick is no axis.
                evidence = _carries_scale(other, -1, ctx) or _carries_scale(other, 1, ctx)
            else:
                # A horizontal line cuts a vertical axis only when it spans the plot from this axis
                # to the far side and is an axis itself; grid lines and offset baselines must not.
                evidence = _spans_to_far_side(other, seg, lines, tol) and _is_axis_like(other, cfg)
            if evidence:
                cuts.append(along)
        pieces = [seg.start, *_distinct_positions(cuts, cfg.corner_min_px), seg.end]
        if len(pieces) == 2:
            result.append(seg)
            continue
        for low, high in zip(pieces[:-1], pieces[1:]):
            if high - low >= 2.0 * cfg.corner_min_px:
                result.append(_clip_segment(seg, low, high))
    return sorted(result, key=lambda s: (s.mid_across, s.start))


def _restart_cuts(labels: Sequence[_Label], cfg: AxisConfig) -> list[float]:
    """Positions where numeric labels restart along one line (a repeated axis).

    A restart is a backward jump of at least ``restart_min_steps`` label steps that
    returns to about the first value of the previous run, with runs of similar length.
    Single misread labels (a lost decimal point) do not satisfy this.
    """
    values = [lab.token.parsed.value for lab in labels if lab.token.parsed is not None]
    positions = [lab.pos for lab in labels if lab.token.parsed is not None]
    if len(values) < 4:
        return []
    steps = np.diff(values)
    positive = steps[steps > 0]
    negative = steps[steps < 0]
    if positive.size == 0 or negative.size == 0:
        return []
    direction = 1.0 if positive.size >= negative.size else -1.0
    typical = float(np.median(np.abs(steps[steps * direction > 0])))
    cuts: list[int] = []
    run_start = 0
    for i, step in enumerate(steps):
        if step * direction < 0.0 and abs(step) >= cfg.restart_min_steps * typical:
            if abs(values[i + 1] - values[run_start]) > cfg.restart_value_tolerance_steps * typical:
                return []
            cuts.append(i)
            run_start = i + 1
    if not cuts:
        return []
    edges = [-1, *cuts, len(values) - 1]
    runs = [end - start for start, end in zip(edges[:-1], edges[1:])]
    if min(runs) < 2 or max(runs) > cfg.restart_max_run_ratio * min(runs):
        return []
    # Every run must be a clean arithmetic progression with the same step; garbled labels are not.
    for start, end in zip(edges[:-1], edges[1:]):
        run_values = np.array(values[start + 1 : end + 1])
        run_steps = np.diff(run_values)
        if np.any(run_steps * direction <= 0.0) or np.any(np.abs(np.abs(run_steps) - typical) > cfg.restart_step_tolerance * typical):
            return []
    return [0.5 * (positions[i] + positions[i + 1]) for i in cuts]


def _expand_broken(draft: _PanelDraft, ctx: _Context) -> list[_PanelDraft]:
    """Split a panel whose x labels restart into one panel per run of labels."""
    cfg = ctx.cfg
    outer = 1 if draft.x_side == "bottom" else -1
    cuts = _restart_cuts(draft.x_seg.labels[outer], cfg)
    if not cuts:
        return [draft]
    bounds = [draft.x_seg.start, *cuts, draft.x_seg.end]
    pieces: list[_PanelDraft] = []
    for i, (low, high) in enumerate(zip(bounds[:-1], bounds[1:])):
        seg = _clip_segment(draft.x_seg, low, high)
        piece = _PanelDraft(x_seg=seg, x_side=draft.x_side, broken=True)
        if i == 0 and draft.y_side == "left":
            piece.y_seg, piece.y_side = draft.y_seg, draft.y_side
        if i == len(bounds) - 2 and draft.y_side == "right":
            piece.y_seg, piece.y_side = draft.y_seg, draft.y_side
        piece.other_h = _clip_segment(draft.other_h, low, high) if draft.other_h is not None else None
        pieces.append(piece)
    return pieces


def _axis_supported(labels: Sequence[_Label], has_ticks: bool, cfg: AxisConfig) -> bool:
    """True when a line carries a printed scale: labels on ticks, or labels in a clean progression."""
    return (has_ticks and len(labels) >= cfg.min_axis_labels) or _labels_are_regular(labels, cfg, cfg.supported_min_regular_labels)


def _extents_aligned(a: _Segment, b: _Segment, cfg: AxisConfig) -> bool:
    """True when two parallel lines span the same range."""
    tol = max(cfg.shared_extent_tolerance_fraction * max(a.length, b.length), cfg.corner_min_px)
    return abs(a.start - b.start) <= tol and abs(a.end - b.end) <= tol


def _labels_increase(labels: Sequence[_Label], cfg: AxisConfig) -> bool:
    """True for at least ``min_axis_labels`` distinct numbers that increase from left to right."""
    values = [lab.token.parsed.value for lab in sorted(labels, key=lambda lab: lab.pos) if lab.token.parsed is not None and not lab.suspect]
    return len(values) >= cfg.min_axis_labels and all(b > a for a, b in zip(values[:-1], values[1:]))


def _labels_are_regular(labels: Sequence[_Label], cfg: AxisConfig, min_labels: Optional[int] = None) -> bool:
    """True for enough labels that form an arithmetic or a geometric progression."""
    values = np.array([lab.token.parsed.value for lab in labels if lab.token.parsed is not None])
    positions = np.array([lab.pos for lab in labels if lab.token.parsed is not None])
    if values.size < (cfg.x_only_label_center_min_labels if min_labels is None else min_labels):
        return False
    order = np.argsort(positions)
    values, positions = values[order], positions[order]
    steps = np.diff(values)
    if np.any(steps == 0.0):
        return False
    if np.mean(np.abs(steps / np.median(steps) - 1.0) <= cfg.label_arithmetic_tolerance) >= cfg.label_arithmetic_min_fraction:
        return True
    if np.all(values > 0.0):
        ratios = values[1:] / values[:-1]
        return bool(np.mean(np.abs(ratios / np.median(ratios) - 1.0) <= cfg.label_arithmetic_tolerance) >= cfg.label_arithmetic_min_fraction and abs(np.median(ratios) - 1.0) > 0.1)
    return False


def _assemble(hs: list[_Segment], vs: list[_Segment], ctx: _Context) -> list[_PanelDraft]:
    """Turn lines into panels: corners first, then x-axis-only panels."""
    cfg = ctx.cfg
    corners = _corners(hs, vs, ctx)
    # A vertical end meets at most one horizontal line on each of its sides.
    bottom_left: dict[int, _Corner] = {}
    bottom_right: dict[int, _Corner] = {}
    top_left: dict[int, _Corner] = {}
    top_right: dict[int, _Corner] = {}
    used_v_ends: set[tuple[int, str, str]] = set()
    for corner in corners:
        key = (corner.v, corner.v_end, corner.h_end)
        if key in used_v_ends:
            continue
        table = {
            ("start", "end"): bottom_left,
            ("end", "end"): bottom_right,
            ("start", "start"): top_left,
            ("end", "start"): top_right,
        }[(corner.h_end, corner.v_end)]
        if corner.h in table:
            continue
        table[corner.h] = corner
        used_v_ends.add(key)

    drafts: list[_PanelDraft] = []
    tick_only: list[_PanelDraft] = []
    for ih, h in enumerate(hs):
        left = vs[bottom_left[ih].v] if ih in bottom_left else None
        right = vs[bottom_right[ih].v] if ih in bottom_right else None
        left = left if left is not None and left.length >= cfg.y_axis_min_x_fraction * h.length else None
        right = right if right is not None and right.length >= cfg.y_axis_min_x_fraction * h.length else None
        n_below = len(h.labels[1])
        has_ticks = _has_tick_evidence(h, cfg)
        if left is None and right is None:
            enough_labels = n_below >= cfg.x_only_min_labels and has_ticks
            if not has_ticks and _labels_are_regular(h.labels[1], cfg):
                enough_labels = True  # a dense series may hide the ticks; the printed scale identifies the axis
            if enough_labels:
                drafts.append(_PanelDraft(x_seg=h, x_side="bottom"))
            continue
        stub_side = _short_bare_partner(left, right, ctx)
        if stub_side == "left":
            left = None
        elif stub_side == "right":
            right = None
        if stub_side == "left" and right is not None:
            # The left partner was a data line (a fraction marker, a peak stick), not the frame:
            # the primary y axis has no line here, and the right line stays a secondary axis.
            y_seg, y_side, other_v = None, "left", right
        else:
            y_seg, y_side, other_v = _choose_y(left, right, ctx)
        other_h = _find_top_line(h, left, right, hs, ctx)
        draft = _PanelDraft(x_seg=h, x_side="bottom", y_seg=y_seg, y_side=y_side, other_h=other_h, other_v=other_v)
        x_supported = _axis_supported(h.labels[1], has_ticks, cfg)
        top_supported = other_h is not None and _axis_supported(other_h.labels[-1], _has_tick_evidence(other_h, cfg), cfg)
        y_supported = y_seg is not None and _axis_supported(
            y_seg.labels[1 if y_side == "right" else -1], _has_tick_evidence(y_seg, cfg), cfg
        )
        # A closed frame (four lines at corners) with increasing numbers under its bottom line
        # is a plot even when its ticks are hidden by the curves (typically an inset).
        closed_frame = left is not None and right is not None and other_h is not None and _labels_increase(h.labels[1], cfg)
        tick_axis_count = max(h.tick_count(-1), h.tick_count(1))
        y_ticks = 0 if y_seg is None else max(y_seg.tick_count(-1), y_seg.tick_count(1))
        if closed_frame or x_supported or top_supported or y_supported or (tick_axis_count >= cfg.axis_like_min_ticks and y_ticks >= cfg.axis_like_min_ticks):
            drafts.append(draft)
        elif tick_axis_count >= cfg.axis_like_min_ticks and y_seg is not None:
            tick_only.append(draft)  # kept only if it is aligned with a labelled x axis (shared axis)
    labelled = [d for d in drafts if len(d.x_seg.labels[1]) >= cfg.min_axis_labels]
    for draft in tick_only:
        if any(_extents_aligned(draft.x_seg, other.x_seg, cfg) for other in labelled):
            drafts.append(draft)
    # Frames whose bottom line has no labels but whose top line does read the x axis from the top.
    for draft in drafts:
        if draft.other_h is not None and not draft.x_seg.labels[1] and len(draft.other_h.labels[-1]) >= cfg.min_axis_labels:
            draft.x_seg, draft.other_h = draft.other_h, draft.x_seg
            draft.x_side = "top"
    expanded: list[_PanelDraft] = []
    for draft in drafts:
        _clip_draft(draft, ctx)
        expanded.extend(_expand_broken(draft, ctx))
    min_extent = cfg.min_panel_text_heights * ctx.text_h
    return [d for d in expanded if d.x_seg.length >= min_extent and (d.y_seg is None or d.y_seg.length >= min_extent)]


def _clip_draft(draft: _PanelDraft, ctx: _Context) -> None:
    """Cut the lines of a panel where they run past their corner partners by a short stub."""
    stub = ctx.cfg.stub_text_heights * ctx.text_h

    def clipped(seg: _Segment, cuts: Sequence[float]) -> _Segment:
        low, high = seg.start, seg.end
        for cut in cuts:
            if seg.start < cut <= seg.start + stub:
                low = max(low, cut)
            elif seg.end - stub <= cut < seg.end:
                high = min(high, cut)
        if low == seg.start and high == seg.end:
            return seg
        margin_fraction = ctx.cfg.label_end_margin_text_heights if seg.orient == "h" else ctx.cfg.label_end_margin_y_text_heights
        return _clip_segment(seg, low, high, label_margin=margin_fraction * ctx.text_h)

    row = draft.x_seg.mid_across
    verticals = [v for v in (draft.y_seg, draft.other_v) if v is not None]
    horizontals = [h for h in (draft.x_seg, draft.other_h) if h is not None]
    col_cuts = [v.across(row) for v in verticals]
    draft.x_seg = clipped(draft.x_seg, col_cuts)
    if draft.other_h is not None:
        draft.other_h = clipped(draft.other_h, col_cuts)
    if draft.y_seg is not None:
        draft.y_seg = clipped(draft.y_seg, [h.across(draft.y_seg.mid_across) for h in horizontals])
    if draft.other_v is not None:
        draft.other_v = clipped(draft.other_v, [h.across(draft.other_v.mid_across) for h in horizontals])


def _outer_labels(seg: _Segment, side: str) -> int:
    return len(seg.labels[1 if side in ("bottom", "right") else -1])


def _short_bare_partner(left: Optional[_Segment], right: Optional[_Segment], ctx: _Context) -> Optional[str]:
    """Which of two vertical corner partners is a short bare line rather than a frame line.

    A frame or axis line spans the plot; a line at a corner that carries no labels and no
    tick pattern and is much shorter than the line at the other end of the same x axis is
    a data line standing on the axis (a fraction marker, a peak stick).
    """
    if left is None or right is None:
        return None
    cfg = ctx.cfg

    def bare(seg: _Segment) -> bool:
        return max(len(seg.labels[-1]), len(seg.labels[1])) == 0 and max(seg.tick_count(-1), seg.tick_count(1)) < cfg.min_axis_ticks

    if left.length < cfg.partner_min_height_fraction * right.length and bare(left):
        return "left"
    if right.length < cfg.partner_min_height_fraction * left.length and bare(right):
        return "right"
    return None


def _choose_y(
    left: Optional[_Segment], right: Optional[_Segment], ctx: _Context
) -> tuple[Optional[_Segment], str, Optional[_Segment]]:
    """Choose the primary y line of a panel from its left and right partners.

    The left line is primary whenever it carries anything of an axis (ticks, labels
    or a title). The right line is primary only when the left one is a bare frame
    line and the right one has labels of its own (a y axis on the right only).
    """
    cfg = ctx.cfg
    if left is not None and right is not None:
        left_is_bare = len(left.labels[-1]) < cfg.min_axis_labels and left.tick_count(-1) + left.tick_count(1) < cfg.min_axis_ticks and not _has_title_beside(left, -1, ctx)
        if left_is_bare and len(right.labels[1]) >= cfg.min_axis_labels:
            return right, "right", left
        return left, "left", right
    if left is not None:
        return left, "left", None
    if right is not None:
        return right, "right", None
    return None, "left", None


def _has_title_beside(seg: _Segment, side: int, ctx: _Context) -> bool:
    """True when text with letters sits beside a vertical line on the given side."""
    th = ctx.text_h
    reach = (ctx.cfg.label_reach_text_heights + ctx.cfg.title_reach_text_heights) * th
    for tok in ctx.tokens:
        if sum(c.isalpha() for c in tok.text) < 2:
            continue
        if not (seg.start <= tok.cy <= seg.end):
            continue
        distance = side * ((tok.x0 if side > 0 else tok.x1) - seg.across(tok.cy))
        if 0.0 <= distance <= reach:
            return True
    return False


def _find_top_line(
    h: _Segment, left: Optional[_Segment], right: Optional[_Segment], hs: Sequence[_Segment], ctx: _Context
) -> Optional[_Segment]:
    """Find the frame line opposite the x axis, connected to the tops of the vertical lines."""
    cfg = ctx.cfg
    vertical = left if left is not None else right
    if vertical is None:
        return None
    top_row = vertical.start
    best: Optional[_Segment] = None
    best_gap = max(cfg.corner_min_px, cfg.corner_tol_text_heights * ctx.text_h)
    for other in hs:
        if other is h:
            continue
        overlap = min(other.end, h.end) - max(other.start, h.start)
        if overlap < cfg.frame_extent_overlap * h.length:
            continue
        gap = abs(other.mid_across - top_row)
        if gap <= best_gap:
            best, best_gap = other, gap
    return best


# --- Annotation -------------------------------------------------------------------------------


@dataclass
class _AxisDraft:
    axis: Axis
    seg: _Segment
    outer: int
    end_positions: tuple[Optional[float], Optional[float]] = (None, None)  # exact positions of the line ends, from partner lines
    readings: dict[int, list[float]] = field(default_factory=dict)  # further numeric readings per tick index
    title_boxes: list[BBox] = field(default_factory=list)
    own_rect: Optional[BBox] = None  # plot rectangle of this axis's panel


def _distinct_positions(positions: Sequence[float], tol: float) -> list[float]:
    out: list[float] = []
    for p in sorted(positions):
        if not out or p - out[-1] > tol:
            out.append(p)
    return out


def _major_step(ticks: Sequence[Tick]) -> Optional[float]:
    """Median spacing of major ticks (all ticks when only a few are major)."""
    positions = [t.pos for t in ticks if t.major]
    if len(positions) < 2:
        positions = [t.pos for t in ticks]
    if len(positions) < 2:
        return None
    return float(np.median(np.diff(sorted(positions))))


def _match_labels(ticks: list[Tick], labels: Sequence[_Label], draft_orient: str, ctx: _Context) -> list[_Label]:
    """Assign labels to the nearest ticks, majors first; returns the labels left unmatched."""
    cfg = ctx.cfg
    th = ctx.text_h
    step = _major_step(ticks)
    tol = cfg.label_match_max_text_heights * th
    if step is not None:
        tol = min(tol, max(cfg.label_match_step_fraction * step, cfg.label_match_min_text_heights * th))
    unmatched: list[_Label] = []
    pairs: list[tuple[float, int, int]] = []
    major_positions = np.array([t.pos for t in ticks if t.major])
    merged: set[int] = set()
    for il, label in enumerate(labels):
        extent = (label.token.x0, label.token.x1) if draft_orient == "h" else (label.token.y0, label.token.y1)
        inside = np.sort(major_positions[(major_positions >= extent[0]) & (major_positions <= extent[1])]) if major_positions.size else major_positions
        # One word spanning two ticks is two labels read together, each centred on its tick, so
        # the ticks are about half the word apart. A long number over dense minor ticks is not.
        if inside.size >= 2 and float(np.min(np.diff(inside))) >= cfg.merged_label_min_spacing_fraction * (extent[1] - extent[0]):
            merged.add(il)
            continue
        for it, tick in enumerate(ticks):
            distance = abs(tick.pos - label.pos)
            if distance <= tol:
                # A major tick wins over a minor tick unless the minor one is clearly closer.
                pairs.append((distance if tick.major else distance + 0.25 * tol, il, it))
    pairs.sort()
    taken_labels: set[int] = set()
    taken_ticks: set[int] = set()
    for _, il, it in pairs:
        if il in taken_labels or it in taken_ticks:
            continue
        taken_labels.add(il)
        taken_ticks.add(it)
        _set_label(ticks[it], labels[il], ctx.cfg)
        ctx.tick_tokens[id(ticks[it])] = labels[il].token
    for il, label in enumerate(labels):
        if il not in taken_labels and il not in merged:
            unmatched.append(label)
    return unmatched


def _set_label(tick: Tick, label: _Label, cfg: AxisConfig) -> None:
    token = label.token
    tick.label = token.text
    tick.value = token.parsed.value if token.parsed is not None else None
    tick.label_conf = min(token.token.conf, cfg.targeted_low_conf - 1.0) if label.suspect else token.token.conf
    tick.label_source = token.token.source
    tick.major = True
    token.used = True


def _label_center_ticks(labels: Sequence[_Label], ctx: _Context) -> list[Tick]:
    ordered = sorted(labels, key=lambda lab: lab.pos)
    ticks = [Tick(pos=label.pos, major=True, side="out", position_source="label_center") for label in ordered]
    for tick, label in zip(ticks, ordered):
        _set_label(tick, label, ctx.cfg)
        ctx.tick_tokens[id(tick)] = label.token
    return ticks


def _add_end_ticks(draft: _AxisDraft, labels: Sequence[_Label], ctx: _Context) -> None:
    """Add ticks at line ends that carry a label: frame corners hide the tick stroke."""
    cfg = ctx.cfg
    axis, seg = draft.axis, draft.seg
    tol = cfg.end_tick_text_heights * ctx.text_h
    ends = (
        draft.end_positions[0] if draft.end_positions[0] is not None else seg.start + 0.5 * seg.thickness,
        draft.end_positions[1] if draft.end_positions[1] is not None else seg.end - 0.5 * seg.thickness,
    )
    for end in ends:
        has_tick = any(abs(t.pos - end) <= tol for t in axis.ticks)
        has_label = any(abs(label.pos - end) <= tol for label in labels)
        if has_label and not has_tick:
            axis.ticks.append(Tick(pos=float(end), major=True, length_px=0.0, side=_dominant_side(axis.ticks), position_source="ink"))
    axis.ticks.sort(key=lambda t: t.pos)


def _add_lattice_ticks(draft: _AxisDraft, unmatched: list[_Label], ctx: _Context) -> list[_Label]:
    """Give a label a tick on the regular lattice of the labelled ticks when its own stroke is hidden.

    On a chromatogram the baseline often runs along the y axis at the zero level, so the
    tick stroke disappears into the trace. Such a label still sits exactly where the
    equal spacing of the other labelled ticks puts a tick. The position comes from that
    lattice, not from the label, and the tick is recorded with ``position_source="lattice"``.
    """
    cfg = ctx.cfg
    ticks = draft.axis.ticks
    labelled = sorted(t.pos for t in ticks if t.value is not None and t.position_source == "ink")
    if not unmatched or len(labelled) < cfg.lattice_ticks_min_labelled:
        return unmatched
    gaps = np.diff(labelled)
    step = float(np.median(gaps))
    if step <= 0.0 or np.any(np.abs(gaps / step - np.rint(gaps / step)) * step > cfg.lattice_ticks_gap_tol_px):
        return unmatched
    tolerance = min(cfg.lattice_ticks_label_tol_step * step, cfg.lattice_ticks_label_tol_text_heights * ctx.text_h)
    remaining: list[_Label] = []
    for label in unmatched:
        predicted = labelled[0] + round((label.pos - labelled[0]) / step) * step
        inside = draft.seg.start - cfg.tick_end_tolerance_px <= predicted <= draft.seg.end + cfg.tick_end_tolerance_px
        if abs(label.pos - predicted) <= tolerance and inside and all(abs(t.pos - predicted) > tolerance for t in ticks):
            tick = Tick(pos=predicted, major=True, length_px=0.0, side=_dominant_side(ticks), position_source="lattice")
            _set_label(tick, label, cfg)
            ctx.tick_tokens[id(tick)] = label.token
            ticks.append(tick)
        else:
            remaining.append(label)
    ticks.sort(key=lambda t: t.pos)
    return remaining


def _add_label_center_ticks(draft: _AxisDraft, unmatched: Sequence[_Label], ctx: _Context) -> list[Tick]:
    """Give labels without a visible tick a tick at their own centre, only when labels are scarce."""
    ticks = draft.axis.ticks
    matched = sum(t.value is not None for t in ticks)
    if not unmatched or (matched >= ctx.cfg.min_labels_for_fit and len(unmatched) < matched):
        return []
    added = [Tick(pos=label.pos, major=True, side=_dominant_side(ticks), position_source="label_center") for label in unmatched]
    for tick, label in zip(added, unmatched):
        _set_label(tick, label, ctx.cfg)
        ctx.tick_tokens[id(tick)] = label.token
    # Keep the tick list sorted and the per-index readings aligned with it.
    old_readings = {id(ticks[i]): vals for i, vals in draft.readings.items()}
    ticks.extend(added)
    ticks.sort(key=lambda t: t.pos)
    draft.readings = {i: old_readings[id(t)] for i, t in enumerate(ticks) if id(t) in old_readings}
    for index, tick in enumerate(ticks):
        if any(tick is new_tick for new_tick in added) and tick.label is not None:
            _record_alternatives(draft, index, tick.label)
    return added


def _dominant_side(ticks: Sequence[Tick]) -> str:
    sides = [t.side for t in ticks]
    return max(sorted(set(sides)), key=sides.count) if sides else "out"


def _record_alternatives(draft: _AxisDraft, index: int, text: str) -> None:
    """Remember every numeric reading of a tick label, for calibration to choose among."""
    parsed = parse_tick_label(text)
    if parsed is None:
        return
    readings = draft.readings.setdefault(index, [])
    readings.extend(v for v in parsed.alternatives if v not in readings)


def _initial_readings(draft: _AxisDraft) -> None:
    for index, tick in enumerate(draft.axis.ticks):
        if tick.label is not None and tick.value is not None:
            _record_alternatives(draft, index, tick.label)


def _add_decimal_alternatives(draft: _AxisDraft) -> list[int]:
    """Offer a decimal-point reading for labels that lack one in a group where others have it.

    OCR often loses the point ("3.0" read as "30"). When some labels of an axis
    show a decimal separator and others do not, each bare integer also gets the
    reading with the group's number of decimals, and the calibration consensus
    decides. Returns the tick indices that received such an alternative.
    """
    ticks = draft.axis.ticks
    decimals: list[int] = []
    lost_point_places: list[int] = []  # "05" or "00": a leading zero betrays a lost decimal point
    for tick in ticks:
        if tick.label is None:
            continue
        match = re.fullmatch(r"\s*[-+]?\d+[.,](\d+)\s*\.?", tick.label)
        if match:
            decimals.append(len(match.group(1)))
            continue
        digits = re.fullmatch(r"\s*0(\d+)\s*", tick.label)
        if digits:
            lost_point_places.append(len(digits.group(1)))
    leading_zero = not decimals and bool(lost_point_places)
    decimals = decimals or lost_point_places
    if not decimals:
        return []
    places = max(sorted(set(decimals)), key=decimals.count)
    changed: list[int] = []
    for index, tick in enumerate(ticks):
        if tick.label is None or tick.value is None:
            continue
        digits = re.fullmatch(r"\s*(\d{2,})\s*", tick.label)
        if digits is None or len(digits.group(1)) <= places:
            continue
        text = digits.group(1)
        value = float(f"{text[:-places]}.{text[-places:]}")
        readings = draft.readings.setdefault(index, [])
        if value not in readings:
            readings.append(value)
            changed.append(index)
        if leading_zero and tick.value not in (0.0, value):
            # Integer tick labels are never printed as "05": the point-less reading is the alternative.
            if tick.value not in readings:
                readings.append(tick.value)
            tick.value = value
    return changed


_SEPARATED_LABEL = re.compile(r"\s*[-+]?\d+[.,](\d+)\s*\.?\s*")
_BARE_INTEGER_LABEL = re.compile(r"\s*[-+]?\d{2,}\s*")
_LEADING_ZERO_LABEL = re.compile(r"\s*0(\d+)\s*")


def _tick_crop(tick: Tick, ctx: _Context) -> Optional[np.ndarray]:
    """The image of the printed label of a tick: its word box with a small margin, or a targeted-read crop."""
    crop = ctx.slot_crops.get(id(tick))
    if crop is not None:
        return crop
    token = ctx.tick_tokens.get(id(tick))
    if token is None or token.rotated or ctx.raster is None:
        return None
    pad = max(1, int(round(ctx.cfg.decimal_crop_pad_text_heights * ctx.text_h)))
    rgb = ctx.raster.rgb
    return rgb[
        max(int(np.floor(token.y0)) - pad, 0) : min(int(np.ceil(token.y1)) + pad + 1, rgb.shape[0]),
        max(int(np.floor(token.x0)) - pad, 0) : min(int(np.ceil(token.x1)) + pad + 1, rgb.shape[1]),
    ]


def _separator_votes(draft: _AxisDraft, ctx: _Context) -> tuple[Counter, int, int]:
    """Count, per decimal position, the labels of an axis whose image or form shows a separator.

    Returns (votes per number of decimals, labels that could be examined, bare integer labels).
    A label read with a separator counts only when its image confirms one, so that a
    speck OCR took for a point cannot turn an integer axis into a decimal one. Marks three
    digits from the right are thousands separators, not decimals.
    """
    votes: Counter = Counter()
    examined = bare = 0
    engine_cfg = getattr(ctx.ocr, "cfg", None)
    for tick in draft.axis.ticks:
        text = (tick.label or "").strip()
        if tick.label is None or tick.value is None or tick.label_source == "pdf_text":
            continue
        digits = re.sub(r"\D", "", text)
        separated = _SEPARATED_LABEL.fullmatch(text)
        if len(digits) < 2 or not (separated or _BARE_INTEGER_LABEL.fullmatch(text)):
            continue
        if separated is None:
            bare += 1
        crop = _tick_crop(tick, ctx)
        evidence = separator_evidence(crop, len(digits), engine_cfg) if crop is not None and crop.size else None
        if evidence is None or not evidence.known:
            leading = _LEADING_ZERO_LABEL.fullmatch(text) if separated is None else None
            if leading is not None:  # "05" can only be a lost decimal point when the ink cannot be examined
                votes[len(leading.group(1))] += 1
            continue
        examined += 1
        if evidence.places in (1, 2):
            votes[evidence.places] += 1
    return votes, examined, bare


def _infer_lost_separators(draft: _AxisDraft, ctx: _Context) -> None:
    """Read bare integer labels as decimals when the ink shows their separator was lost.

    The labels of an axis keep one number format, so an axis where the image shows a
    separator at the same digit position on enough labels (``decimal_min_votes``, and
    ``decimal_min_vote_fraction`` of those examined) is a decimal axis, and its bare
    integers are the misreads. ``Tick.label`` keeps the text as read and the integer
    reading stays available to the calibration as an alternative, so a wrong inference
    cannot beat a consistent fit. Weak evidence only sets a flag and leaves the values.
    """
    cfg = ctx.cfg
    votes, examined, bare = _separator_votes(draft, ctx)
    ctx.separator_votes[id(draft.axis)] = (votes, examined)
    if not votes:
        return
    places, count = min(votes.items(), key=lambda item: (-item[1], item[0]))
    if count >= cfg.decimal_min_votes and count >= cfg.decimal_min_vote_fraction * max(examined, 1):
        _apply_decimal_places(draft, places)
    elif bare and not any(f.code == "tick_label_power_of_ten_suspected" for f in draft.axis.flags):
        draft.axis.flags.append(make_flag(
            "tick_label_power_of_ten_suspected",
            "Some tick labels show a decimal separator in the image, but too few to change the values.",
            scope="axis",
            votes={str(k): v for k, v in sorted(votes.items())},
            n_examined=examined,
        ))


def _apply_decimal_places(draft: _AxisDraft, places: int) -> list[int]:
    """Give bare integer labels of an axis the reading with ``places`` decimals; the integer stays as an alternative."""
    changed: list[int] = []
    for index, tick in enumerate(draft.axis.ticks):
        if tick.label is None or tick.value is None or tick.label_source == "pdf_text":
            continue
        text = tick.label.strip()
        if _BARE_INTEGER_LABEL.fullmatch(text) is None or len(text.lstrip("+-")) <= places:
            continue
        if abs(tick.value - float(text)) > 1e-9:
            continue  # already moved to another reading
        value = float(f"{text[:-places]}.{text[-places:]}")
        readings = draft.readings.setdefault(index, [])
        for candidate in (value, float(text)):
            if candidate not in readings:
                readings.append(candidate)
        tick.value = value
        changed.append(index)
    return changed


def _strip_bounds(draft: _AxisDraft, ctx: _Context) -> tuple[float, float]:
    """Across-distance range (near, far) of the label strip, from existing labels or defaults."""
    th = ctx.text_h
    seg, outer = draft.seg, draft.outer
    labels = seg.labels[outer]
    ticks = [t for t in draft.axis.ticks if t.side in ("out", "both")]
    start = max((t.length_px for t in ticks), default=0.0) + 2.0  # beyond the tick marks
    if labels:
        nears = [label.near for label in labels]
        fars = [
            outer * ((label.token.y1 if outer > 0 else label.token.y0) if seg.orient == "h" else (label.token.x1 if outer > 0 else label.token.x0))
            - outer * seg.across(label.pos)
            - seg.thickness / 2.0
            for label in labels
        ]
        return max(min(nears) - 2.0, start), max(fars) + 2.0
    extent = (1.5 if seg.orient == "h" else 5.5) * th
    return start, start + extent


def _slot_crop(draft: _AxisDraft, tick: Tick, near: float, far: float, ctx: _Context) -> Optional[tuple[np.ndarray, int]]:
    """Crop the label slot of a tick; returns (RGB crop, rotation) when the slot holds ink."""
    cfg = ctx.cfg
    th = ctx.text_h
    seg, outer = draft.seg, draft.outer
    across_line = seg.across(tick.pos) + outer * seg.thickness / 2.0
    a0, a1 = sorted((across_line + outer * near, across_line + outer * far))
    if seg.orient == "h":
        step = _major_step(draft.axis.ticks) or (4.0 * th)
        half = min(cfg.targeted_x_half_width_text_heights * th, 0.48 * step)
        u0, u1, v0, v1 = tick.pos - half, tick.pos + half, a0, a1
    else:
        half = cfg.targeted_y_half_height_text_heights * th
        u0, u1, v0, v1 = a0, a1, tick.pos - half, tick.pos + half
    rgb = ctx.raster.rgb
    u0i, v0i = max(int(np.floor(u0)), 0), max(int(np.floor(v0)), 0)
    u1i, v1i = min(int(np.ceil(u1)) + 1, rgb.shape[1]), min(int(np.ceil(v1)) + 1, rgb.shape[0])
    if u1i - u0i < 4 or v1i - v0i < 4:
        return None
    ink = ctx.mask[v0i:v1i, u0i:u1i]
    if ink.sum() < cfg.targeted_min_ink_px:
        return None
    rows = np.nonzero(ink.any(axis=1))[0]
    cols = np.nonzero(ink.any(axis=0))[0]
    if seg.orient == "h":
        offset = abs(0.5 * (cols[0] + cols[-1]) + u0i - tick.pos)
        slot_half = half
    else:
        offset = abs(0.5 * (rows[0] + rows[-1]) + v0i - tick.pos)
        slot_half = half
    if offset > cfg.targeted_max_center_offset * slot_half:
        return None  # the ink belongs to a neighbouring label; this tick has no label of its own
    pad = cfg.targeted_pad_px
    crop = rgb[max(v0i + rows[0] - pad, 0) : min(v0i + rows[-1] + pad + 1, rgb.shape[0]),
               max(u0i + cols[0] - pad, 0) : min(u0i + cols[-1] + pad + 1, rgb.shape[1])]
    height, width = crop.shape[:2]
    rotate = 0
    if seg.orient == "v" and height >= cfg.targeted_rotated_aspect * width:
        rotate = 90
    return crop, rotate


def _read_slot(crop: np.ndarray, rotate: int, ctx: _Context) -> tuple[str, float]:
    """Read one number crop: a single quick pass, or all variants when the quick pass is doubtful.

    A result that could be a flattened power of ten goes through the full reader,
    which looks for raised exponents.
    """
    text, conf = ctx.ocr.read_line(crop, whitelist=DIGIT_WHITELIST, psm=7, rotate=rotate)
    parsed = parse_tick_label(text) if text else None
    if parsed is not None and conf >= ctx.cfg.targeted_quick_accept_conf and _FLATTENED_POWER_FORM.match(text.strip()) is None:
        return text, conf
    return ctx.ocr.targeted_number(crop, rotate=rotate)


def _rescue_labels(draft: _AxisDraft, indices: Sequence[int], ctx: _Context) -> int:
    """Read label slots of the given ticks with targeted OCR; returns how many readings are new."""
    if ctx.ocr is None or not getattr(ctx.ocr, "available", False):
        return 0
    cfg = ctx.cfg
    near, far = _strip_bounds(draft, ctx)
    count = 0
    for index in indices[: cfg.targeted_max_per_axis]:
        if ctx.ocr_budget <= 0:
            break
        tick = draft.axis.ticks[index]
        if _under_other_label(draft, tick, ctx):
            continue  # the slot shows part of a long label that belongs to a neighbouring tick
        slot = _slot_crop(draft, tick, near, far, ctx)
        if slot is None:
            continue
        crop, rotate = slot
        ctx.ocr_budget -= 1
        text, conf = _read_slot(crop, rotate, ctx)
        parsed = parse_tick_label(text) if text else None
        if parsed is None:
            continue
        if id(tick) not in ctx.tick_tokens and rotate == 0:
            ctx.slot_crops[id(tick)] = crop
        if tick.label is not None and _is_truncated_read(tick.label, text):
            continue  # the slot cut a long label: its digits are part of the word already read
        known = draft.readings.get(index, [])
        is_new = parsed.value not in known
        if not is_new and tick.value is not None:
            continue  # the same reading again; the calibration has already weighed it
        if tick.label is not None and _gained_separator(tick.label, text):
            # The word read lost a decimal point that the isolated read sees: drop the wrong reading.
            draft.readings[index] = []
        _record_alternatives(draft, index, text)
        # The targeted read becomes the main reading when it is at least as confident.
        if tick.value is None or conf >= (tick.label_conf or 0.0) - cfg.targeted_override_margin:
            tick.label = text
            tick.value = parsed.value
            tick.label_conf = conf
            tick.label_source = "ocr_targeted"
            tick.major = True
        count += 1
    return count


def _under_other_label(draft: _AxisDraft, tick: Tick, ctx: _Context) -> bool:
    """True when a tick lies under a label word already assigned to another tick of the axis."""
    horizontal = draft.seg.orient == "h"
    for other in draft.axis.ticks:
        if other is tick:
            continue
        token = ctx.tick_tokens.get(id(other))
        if token is None:
            continue
        low, high = (token.x0, token.x1) if horizontal else (token.y0, token.y1)
        if low < tick.pos < high:
            return True
    return False


def _is_truncated_read(old: str, new: str) -> bool:
    """True when the digits of ``new`` are a shorter run inside the digits of ``old`` (a cropped read)."""
    old_digits, new_digits = re.sub(r"\D", "", old), re.sub(r"\D", "", new)
    if re.search(r"[.,^]", new) or re.search(r"[.,^]", old):
        return False  # a separator or a raised exponent read in isolation is new information (1055 -> 10^5)
    return bool(new_digits) and len(new_digits) < len(old_digits) and new_digits in old_digits


def _gained_separator(old: str, new: str) -> bool:
    """True when ``new`` is ``old`` with a decimal separator added."""
    digits = re.sub(r"\D", "", old)
    return digits != "" and digits == re.sub(r"\D", "", new) and not re.search(r"[.,]", old) and re.search(r"[.,]", new) is not None


def _label_needs_rereading(tick: Tick, ticks: Sequence[Tick], cfg: AxisConfig) -> bool:
    """True when a printed label should be read again in isolation."""
    if tick.value is None or tick.label_source == "pdf_text":
        return False
    if (tick.label_conf or 0.0) < cfg.targeted_low_conf:
        return True
    text = (tick.label or "").strip()
    if _FLATTENED_POWER_FORM.match(text) or any(ord(c) > 127 for c in text):
        return True  # a raised exponent may have been flattened or garbled
    has_separator = [any(c in t.label for c in ".,") for t in ticks if t.label]
    return any(has_separator) and not all(has_separator)  # dropped decimal points


def _rescue_plan(draft: _AxisDraft, ctx: _Context) -> list[int]:
    """Tick indices worth reading again: missing, doubtful or rejected labels.

    Missing labels are only searched for when the axis has labels at all, or when
    the strip beside most ticks holds ink (an axis whose labels OCR did not see).
    """
    cfg = ctx.cfg
    ticks = draft.axis.ticks
    plan: list[int] = []
    has_labels = any(t.value is not None for t in ticks)
    near, far = _strip_bounds(draft, ctx)
    majors = [t for t in ticks if t.major and t.position_source == "ink"]
    slots_with_ink = sum(_slot_crop(draft, t, near, far, ctx) is not None for t in majors) if majors and not has_labels else 0
    search_missing = has_labels or (majors and slots_with_ink >= cfg.targeted_min_ink_fraction * len(majors))
    for index, tick in enumerate(ticks):
        if tick.position_source != "ink" and tick.value is None:
            continue
        if tick.value is None:
            if tick.major and search_missing:
                plan.append(index)
        elif _label_needs_rereading(tick, ticks, cfg) or not tick.used_in_fit:
            plan.append(index)
    return plan


def _sample_plan(draft: _AxisDraft, plan: Sequence[int]) -> list[int]:
    """First and last OCR-read labelled ticks not already scheduled for re-reading."""
    labelled = [i for i, t in enumerate(draft.axis.ticks) if t.value is not None and t.label_source == "ocr" and i not in plan]
    if len(labelled) < 2:
        return []
    return sorted({labelled[0], labelled[-1]})


# A figure prints its numbers with one decimal mark. Two words that show the same mark, and none
# that shows the other, settle it; one word alone could be an OCR misread of a comma as a point.
_DECIMAL_MARK_MIN_WORDS = 2


def _figure_decimal_mark(ctx: _Context) -> tuple[Optional[str], list[str]]:
    """The decimal mark that the figure's tick labels show without contradiction, and those labels.

    Only words collected as tick labels of an axis line count: legend entries and annotations
    ("1,2", "25,30") are not printed by the axis formatter and may follow another convention, or
    not be numbers at all (a list, a range). Without such evidence the mark stays undecided.
    """
    if ctx.decimal_mark is None:
        shown: dict[str, list[str]] = {",": [], ".": []}
        label_ids = ctx.label_token_ids
        for tok in ctx.tokens:
            if id(tok) not in label_ids:
                continue
            mark = decimal_mark_evidence(tok.text.strip())
            if mark is not None:
                shown[mark].append(tok.text.strip())
        commas, points = shown[","], shown["."]
        if len(commas) >= _DECIMAL_MARK_MIN_WORDS and not points:
            ctx.decimal_mark = (",", commas[:5])
        elif len(points) >= _DECIMAL_MARK_MIN_WORDS and not commas:
            ctx.decimal_mark = (".", points[:5])
        else:
            ctx.decimal_mark = (None, (commas + points)[:5])
    return ctx.decimal_mark


def _apply_decimal_mark(draft: _AxisDraft, ctx: _Context) -> Optional[Any]:
    """Settle labels such as "1,250" or "10.000" with the decimal mark the rest of the figure shows.

    Such a label is a three-place decimal or a grouped integer, and both readings fit an axis
    equally well. When the figure's other numbers show its decimal mark, the reading that
    disagrees with it is removed. Returns an info flag naming the evidence, or None.
    """
    mark, words = _figure_decimal_mark(ctx)
    if mark is None:
        return None
    other = "," if mark == "." else "."
    changed: list[int] = []
    for index, tick in enumerate(draft.axis.ticks):
        if tick.label is None or tick.value is None:
            continue
        readings = separator_readings(tick.label)
        if readings is None:
            continue
        keep, drop = readings[mark], readings[other]
        if abs(tick.value - drop) <= 1e-9 * max(abs(drop), 1.0):
            tick.value = keep
        known = [v for v in draft.readings.get(index, []) if abs(v - drop) > 1e-9 * max(abs(drop), 1.0)]
        draft.readings[index] = known if keep in known else [keep, *known]
        changed.append(index)
    if not changed:
        return None
    return make_flag(
        "tick_label_reading_chosen",
        f"Labels such as {draft.axis.ticks[changed[0]].label!r} were read with '{mark}' as the decimal mark, which other numbers in the figure show.",
        scope="axis",
        evidence="decimal mark",
        decimal_mark=mark,
        shown_by=words,
        tick_indices=changed,
        values=[draft.axis.ticks[i].value for i in changed],
    )


def _fit(draft: _AxisDraft, title_is_log: bool, ctx: _Context) -> tuple[Any, list[Any]]:
    ticks = draft.axis.ticks
    if ctx.raster is not None:
        _infer_lost_separators(draft, ctx)
    _add_decimal_alternatives(draft)
    mark_flag = _apply_decimal_mark(draft, ctx)
    alternatives = {index: [v for v in vals if v != ticks[index].value] for index, vals in draft.readings.items()}
    # Values grow upward on a y axis (rows grow downward); this decides only between two equally good
    # readings of the labels that run in opposite directions, such as a tick mark read as a minus sign.
    expected_slope_sign = -1 if draft.seg.orient == "v" else 0
    calibration, flags = fit_axis(ticks, draft.seg.length, ctx.cfg.calib, title_is_log, alternatives, expected_slope_sign)
    if mark_flag is not None:
        flags = [*flags, mark_flag]
    return calibration, flags


def _annotate_axis(draft: _AxisDraft, ctx: _Context) -> None:
    """Read tick labels, the title, and fit the calibration of one axis, in place."""
    cfg = ctx.cfg
    axis, seg = draft.axis, draft.seg
    labels = seg.labels[draft.outer]
    if labels and not axis.ticks:
        if len(labels) >= cfg.label_center_min_labels:
            axis.ticks = _label_center_ticks(labels, ctx)
            axis.flags.append(make_flag("label_center_calibration", scope="axis"))
    unmatched: list[_Label] = []
    if labels and axis.ticks:
        _add_end_ticks(draft, labels, ctx)
        unmatched = _match_labels(axis.ticks, labels, seg.orient, ctx)
        unmatched = _add_lattice_ticks(draft, unmatched, ctx)
    _initial_readings(draft)
    _read_title(draft, ctx)
    title_is_log = axis.is_log_quantity

    calibration, flags = _fit(draft, title_is_log, ctx)
    plan = _rescue_plan(draft, ctx)
    changed = _rescue_labels(draft, plan, ctx) if plan else 0
    # Sample the first and last labels: whole-figure OCR can lose decimal points on every label.
    sample = _sample_plan(draft, plan)
    if sample and _rescue_labels(draft, sample, ctx):
        changed += _rescue_labels(draft, [i for i, t in enumerate(axis.ticks) if t.value is not None and i not in sample and i not in plan], ctx) + 1
    # Labels with no tick mark join the fit at their centres only when labels are scarce.
    added = _add_label_center_ticks(draft, unmatched, ctx)
    if added:
        changed += len(added)
        axis.flags.append(make_flag(
            "label_center_calibration",
            f"{len(added)} label(s) have no visible tick mark; their centres were used.",
            scope="axis",
            n_labels=len(added),
        ))
    if not any(t.value is not None for t in axis.ticks) and _has_unread_numbers(draft, ctx):
        axis.flags.append(make_flag("tick_labels_unreadable", scope="axis"))
    rounded = _drop_rounded_duplicates(draft, ctx)
    if changed or rounded:
        calibration, flags = _fit(draft, title_is_log, ctx)
    if calibration is not None and _rests_on_untied_labels(axis, cfg):
        # Two labels with no tick mark under them cannot be told from annotation numbers,
        # and two points cannot expose a wrong one: this is not reported as a calibration.
        used = [t for t in axis.ticks if t.used_in_fit]
        axis.flags.append(make_flag(
            "calibration_labels_off_ticks",
            scope="axis",
            labels=[t.label for t in used],
        ))
        flags = [f for f in flags if f.code != "calibration_few_ticks"]
        calibration = None
        for tick in axis.ticks:
            tick.used_in_fit = False
            tick.residual_px = None
    axis.calibration = calibration
    axis.flags.extend(flags)
    if calibration is not None:
        axis.limits = (float(calibration.px_to_value(axis.line_start)), float(calibration.px_to_value(axis.line_end)))
        axis.labelled_range = _labelled_range(axis)
    if rounded:
        axis.flags.append(make_flag("tick_labels_rounded", scope="axis", n_dropped=rounded))
    _flag_label_issues(draft, unmatched, ctx)


def _labelled_range(axis: Axis) -> Optional[tuple[float, float]]:
    """Smallest and largest printed value among the labelled ticks the calibration used."""
    values = [t.value for t in axis.ticks if t.used_in_fit and t.value is not None and t.label is not None]
    return (float(min(values)), float(max(values))) if values else None


def _rests_on_untied_labels(axis: Axis, cfg: AxisConfig) -> bool:
    """True for a calibration from fewer than ``min_labels_for_fit`` labels, one of them placed at its own centre."""
    used = [t for t in axis.ticks if t.used_in_fit and t.value is not None]
    return len(used) < cfg.min_labels_for_fit and any(t.position_source == "label_center" for t in used)


def _has_unread_numbers(draft: _AxisDraft, ctx: _Context) -> bool:
    """True when text with digits that could not be read as a number sits in the label strip."""
    seg, outer = draft.seg, draft.outer
    near, far = _strip_bounds(draft, ctx)
    for tok in ctx.tokens:
        if tok.parsed is not None or not any(c.isdigit() for c in tok.text):
            continue
        along, near_edge = (tok.cx, tok.y0 if outer > 0 else tok.y1) if seg.orient == "h" else (tok.cy, tok.x0 if outer > 0 else tok.x1)
        distance = outer * (near_edge - seg.across(along)) - seg.thickness / 2.0
        if seg.start - ctx.text_h <= along <= seg.end + ctx.text_h and near - ctx.text_h <= distance <= far:
            return True
    return False


def _drop_rounded_duplicates(draft: _AxisDraft, ctx: _Context) -> int:
    """Handle rounded repeating labels such as 0,1,1,2,2,3,3 on evenly spaced ticks.

    Rounded labels repeat in adjacent pairs. Keeping the same member of every pair
    (first or second) leaves ticks at equal spacing with an exact arithmetic series;
    the other ticks keep their printed text but lose their value. Returns the number
    of ticks whose value was dropped.
    """
    cfg = ctx.cfg
    ticks = draft.axis.ticks
    indices = [i for i, t in enumerate(ticks) if t.value is not None]
    if len(indices) < cfg.rounded_min_labels:
        return 0
    pairs = [(a, b) for a, b in zip(indices[:-1], indices[1:]) if ticks[a].value == ticks[b].value]
    if len(pairs) < cfg.rounded_min_pairs:
        return 0
    in_pair = {i for pair in pairs for i in pair}
    if sum(i not in in_pair for i in indices) > 2:  # only series ends may stand alone
        return 0
    gaps = np.diff([ticks[i].pos for i in indices])
    if np.max(gaps) > cfg.rounded_max_spacing_ratio * np.min(gaps):
        return 0
    best: Optional[set[int]] = None
    for keep_later in (True, False):
        dropped = {(a if keep_later else b) for a, b in pairs}
        kept = [i for i in indices if i not in dropped]
        if len(kept) < cfg.min_labels_for_fit:
            continue
        kept_values = np.array([ticks[i].value for i in kept], dtype=float)
        steps = np.diff(kept_values)
        kept_gaps = np.diff([ticks[i].pos for i in kept])
        if steps.size == 0 or np.any(steps == 0.0) or np.ptp(steps) > 1e-9 * np.max(np.abs(steps)):
            continue
        if np.max(kept_gaps) > cfg.rounded_max_spacing_ratio * np.min(kept_gaps):
            continue
        if best is None or len(dropped) < len(best):
            best = dropped
    if best is None:
        return 0
    for index in sorted(best):
        ticks[index].value = None
        ticks[index].used_in_fit = False
        draft.readings.pop(index, None)
    return len(best)


def _flag_label_issues(draft: _AxisDraft, unmatched: Sequence[_Label], ctx: _Context) -> None:
    """Report labels that do not sit on ticks and values taken from inferred decimal points."""
    cfg = ctx.cfg
    axis = draft.axis
    labels = draft.seg.labels[draft.outer]
    if unmatched and labels and len(unmatched) >= cfg.labels_off_ticks_min_fraction * len(labels):
        axis.flags.append(make_flag(
            "labels_off_ticks",
            scope="axis",
            n_unmatched=len(unmatched),
            labels=[lab.token.text for lab in unmatched],
        ))
    other_readings = [
        i for i, t in enumerate(axis.ticks)
        if t.value is not None and t.label is not None and t.used_in_fit and not _reading_of_label(t)
    ]
    inferred = [i for i in other_readings if _is_decimal_shift(axis.ticks[i])]
    if inferred:
        axis.flags.append(make_flag(
            "tick_label_decimal_inferred",
            scope="axis",
            tick_indices=inferred,
            labels=[axis.ticks[i].label for i in inferred],
        ))
    replaced = [i for i in other_readings if i not in inferred]
    if replaced:
        axis.flags.append(make_flag(
            "tick_label_alternative_used",
            scope="axis",
            tick_indices=replaced,
            labels=[axis.ticks[i].label for i in replaced],
            values=[axis.ticks[i].value for i in replaced],
        ))
    slope = abs(draft.seg.a)
    if slope >= np.tan(np.deg2rad(cfg.out_of_true_min_deg)):
        axis.flags.append(make_flag("axis_out_of_true", scope="axis", tilt_deg=round(float(np.rad2deg(np.arctan(slope))), 3)))


def _is_decimal_shift(tick: Tick) -> bool:
    """True when a tick's value is its printed digits with the decimal point moved."""
    digits = re.sub(r"\D", "", tick.label or "")
    if not digits or tick.value is None or tick.value == 0.0:
        return False
    plain = float(digits)
    return any(abs(plain - tick.value * 10.0 ** k) <= 1e-9 * max(plain, 1.0) for k in range(1, 7))


def _reading_of_label(tick: Tick) -> bool:
    """True when the tick's value is a plausible reading of its printed text."""
    parsed = parse_tick_label(tick.label or "")
    if parsed is None or tick.value is None:
        return False
    return any(abs(v - tick.value) <= 1e-9 * max(abs(v), 1.0) for v in parsed.alternatives)


def _read_title(draft: _AxisDraft, ctx: _Context) -> None:
    """Find and parse the axis title, and detect printed multipliers near the axis end.

    The title is the first line of text beyond the tick labels within the panel's span.
    Text inside another panel's frame, or nearer to it than to this axis, is an
    annotation of that panel and is never a title. A weak or missing reading is
    re-read from the image strip beyond the tick labels (see ``_read_title_strip``).
    """
    cfg = ctx.cfg
    axis, seg, outer = draft.axis, draft.seg, draft.outer
    near, far = _strip_bounds(draft, ctx)
    start = far if len(seg.labels[outer]) >= cfg.min_axis_labels else near
    strip_start = far if seg.labels[outer] else near  # one label is enough to place the strip beyond the label column
    candidates = _title_candidates(draft, start, ctx)
    title = _join_title(candidates, seg.orient, start, draft, ctx)
    if title is None:
        title = _end_title(draft, ctx)
    if not _title_is_strong(title, cfg) or _title_may_be_partial(title):
        title = _better_title(title, _read_title_strip(draft, strip_start, ctx), cfg)
    pending = ctx.title_remainder_flags.pop(id(axis), None)
    if title is not None and pending is not None and pending[0] == title[0]:
        axis.flags.append(pending[1])
    if title is not None:
        raw, conf, source = title
        parsed = parse_axis_title(raw)
        axis.title_raw = raw
        axis.title_source = source
        axis.title_conf = conf
        axis.quantity = parsed.quantity
        axis.unit = parsed.unit
        axis.is_log_quantity = parsed.is_log
        if parsed.multiplier is not None:
            _set_multiplier(axis, parsed.multiplier, parsed.multiplier_detail, "title")
        if parsed.multiplier_suspected:
            axis.flags.append(make_flag(
                "axis_multiplier_suspected",
                f"The title {raw!r} still prints a power of ten in its quantity or unit ({parsed.quantity!r}, {parsed.unit!r}).",
                scope="axis",
                title=raw,
            ))
    # Multipliers printed at the end of the axis are looked for in _annotate_panel, once every
    # axis of the panel has its labels, so that a neighbouring axis's label is never taken for one.
    if axis.title_raw is None:
        axis.flags.append(make_flag("axis_title_unreadable", scope="axis"))
    elif axis.unit is None:
        axis.flags.append(make_flag("axis_unit_missing", scope="axis"))


_Title = tuple[str, float, str]  # text, confidence, source


def _title_candidates(draft: _AxisDraft, start: float, ctx: _Context) -> list[_Token]:
    """Words beyond the tick labels within the panel's span, minus those belonging to other panels."""
    cfg = ctx.cfg
    seg, outer = draft.seg, draft.outer
    th = ctx.text_h
    reach = cfg.title_reach_text_heights * th
    margin = cfg.title_along_margin_text_heights * th
    candidates: list[_Token] = []
    for tok in ctx.tokens:
        if tok.used:
            continue
        if seg.orient == "h":
            if tok.rotated or tok.cx < seg.start - margin or tok.cx > seg.end + margin:
                continue
            distance = outer * ((tok.y0 if outer > 0 else tok.y1) - seg.across(tok.cx)) - seg.thickness / 2.0
        else:
            if tok.cy < seg.start - margin or tok.cy > seg.end + margin:
                continue
            if not tok.rotated and not (seg.start <= tok.cy <= seg.end):
                continue  # upright words past the end of a y line are the x axis's labels or title
            distance = outer * ((tok.x0 if outer > 0 else tok.x1) - seg.across(tok.cy)) - seg.thickness / 2.0
        if distance < start - 0.5 * th or distance > start + reach:
            continue
        if _inside_other_panel(tok, draft, ctx):
            continue
        candidates.append(tok)
    return candidates


def _other_rects(draft: _AxisDraft, ctx: _Context) -> list[BBox]:
    """Frames of the other panels, leaving out the panel this inset sits inside."""
    own = draft.own_rect
    rects = []
    for rect in ctx.panel_rects:
        if own is not None and rect == own:
            continue
        if own is not None and rect[0] <= own[0] + 1.0 and rect[1] <= own[1] + 1.0 and rect[2] >= own[2] - 1.0 and rect[3] >= own[3] - 1.0:
            continue  # the parent of an inset
        rects.append(rect)
    return rects


def _over_other_panel_span(tok: _Token, draft: _AxisDraft, ctx: _Context) -> bool:
    """True when a word's centre lies across another panel's plot: over its columns (y axis) or beside its rows (x axis)."""
    for rect in _other_rects(draft, ctx):
        if draft.seg.orient == "v" and rect[0] < tok.cx < rect[2]:
            return True
        if draft.seg.orient == "h" and rect[1] < tok.cy < rect[3]:
            return True
    return False


def _inside_other_panel(tok: _Token, draft: _AxisDraft, ctx: _Context) -> bool:
    """True when a word sits inside another panel's frame."""
    pad = 0.3 * ctx.text_h
    return any(rect[0] - pad <= tok.cx <= rect[2] + pad and rect[1] - pad <= tok.cy <= rect[3] + pad for rect in _other_rects(draft, ctx))


def _line_near_other_panel(line: Sequence[_Token], start: float, draft: _AxisDraft, ctx: _Context) -> bool:
    """True when a line of words is nearer to another panel's frame than to this axis's labels.

    Text printed just above the next panel (a panel title such as "MALDI-TOF of ...")
    belongs to that panel. The comparison uses the whole line, since one low word
    of a title with a subscript can sit close to the frame below it.
    """
    cfg = ctx.cfg
    th = ctx.text_h
    seg, outer = draft.seg, draft.outer
    if seg.orient == "h":
        spans = [(t.y0, t.y1) for t in line]
        centre = float(np.mean([t.cx for t in line]))
    else:
        spans = [(t.x0, t.x1) for t in line]
        centre = float(np.mean([t.cy for t in line]))
    near_edge = min(s[0] for s in spans) if outer > 0 else max(s[1] for s in spans)
    far_edge = max(s[1] for s in spans) if outer > 0 else min(s[0] for s in spans)
    line_pos = seg.across(centre) + outer * seg.thickness / 2.0
    gap_to_own = outer * (near_edge - line_pos) - start
    for rect in _other_rects(draft, ctx):
        if seg.orient == "h":
            if not (rect[0] - th <= centre <= rect[2] + th):
                continue
            rect_near = rect[1] if outer > 0 else rect[3]
        else:
            if not (rect[1] - th <= centre <= rect[3] + th):
                continue
            rect_near = rect[0] if outer > 0 else rect[2]
        gap_to_other = (rect_near - far_edge) if outer > 0 else (far_edge - rect_near)
        if gap_to_other < 0.0:
            continue
        if gap_to_other <= cfg.title_neighbor_ratio * max(gap_to_own, 0.0) and gap_to_other <= cfg.title_neighbor_band_text_heights * th:
            return True
    return False


# Lone letters that are axis quantities in this literature (M molar mass, K distribution coefficient, N chain length ...).
_AXIS_SYMBOLS = frozenset("MmNnKkTtrRVvPxwy")
_PERCENT_TITLE = re.compile(r"\(?\s*%\s*\)?")


def _title_text_stats(text: str) -> tuple[int, bool]:
    """Number of letters in a title reading and whether it is only a printed panel label like "(a)"."""
    letters = sum(c.isalpha() for c in text)
    stripped = text.strip()
    panel = letters <= 2 and stripped != "" and _PANEL_LABEL.match(stripped) is not None and not stripped.isalpha()
    return letters, panel


def _line_is_title(line: Sequence[_Token], orient: str, draft: _AxisDraft, ctx: _Context) -> bool:
    """True when a line of words can be a title: two or more letters, or a lone centred letter."""
    cfg = ctx.cfg
    text = " ".join(t.text for t in line)
    letters, panel = _title_text_stats(text)
    if panel:
        return False
    if letters >= 2:
        return True
    seg = draft.seg
    centre = float(np.mean([(t.cx if orient == "h" else t.cy) for t in line]))
    if abs(centre - 0.5 * (seg.start + seg.end)) > cfg.title_single_letter_centre_fraction * seg.length or not all(t.parsed is None for t in line):
        return False
    return (letters == 1 and text.strip() in _AXIS_SYMBOLS) or _PERCENT_TITLE.fullmatch(text.strip()) is not None


def _join_title(tokens: Sequence[_Token], orient: str, start: float, draft: _AxisDraft, ctx: _Context) -> Optional[_Title]:
    """Join words into a title line: the first line beyond the labels that can be a title."""
    if not tokens:
        return None
    cfg = ctx.cfg
    th = ctx.text_h
    seg = draft.seg
    rotated = [t for t in tokens if t.rotated]
    upright = [t for t in tokens if not t.rotated]
    chosen = rotated if orient == "v" and rotated else upright if orient == "h" else (rotated or upright)
    if not chosen:
        return None
    # Words of the title sit in one line: same row for x, same column for y.
    key = (lambda t: t.cy) if (orient == "h" or not chosen[0].rotated) else (lambda t: t.cx)
    chosen = sorted(chosen, key=key)
    lines: list[list[_Token]] = []
    for tok in chosen:
        if lines and key(tok) - key(lines[-1][0]) <= cfg.title_line_gap_text_heights * th:
            lines[-1].append(tok)
        else:
            lines.append([tok])
    lines.sort(key=lambda g: abs(key(g[0]) - seg.mid_across))
    for line in lines:
        if not _line_is_title(line, orient, draft, ctx) or _line_near_other_panel(line, start, draft, ctx):
            continue
        if chosen[0].rotated:
            # Bottom-to-top text (rotation 90) reads upward; rotation 270 reads downward.
            reverse = line[0].token.rotation == 90
            line = sorted(line, key=lambda t: t.cy, reverse=reverse)
        else:
            line = sorted(line, key=lambda t: t.cx)
        # Keep words within a plausible gap of the line's centre word group.
        kept = [line[0]]
        for tok in line[1:]:
            gap = abs(tok.cy - kept[-1].cy) - 0.5 * (tok.height + kept[-1].height) if chosen[0].rotated else tok.x0 - kept[-1].x1
            if gap <= cfg.title_gap_text_heights * th:
                kept.append(tok)
            else:
                break
        text = " ".join(t.text for t in kept)
        if sum(c.isalpha() for c in text) == 0:
            continue
        for tok in kept:
            tok.used = True
            draft.title_boxes.append((tok.x0, tok.y0, tok.x1, tok.y1))
        conf = float(np.mean([t.token.conf for t in kept]))
        source = "pdf_text" if all(t.token.source == "pdf_text" for t in kept) else "ocr"
        return text, conf, source
    return None


def _end_title(draft: _AxisDraft, ctx: _Context) -> Optional[_Title]:
    """A short title placed at the end of an axis, in line with its labels ("ppm", "m/z", "min")."""
    cfg = ctx.cfg
    seg, outer = draft.seg, draft.outer
    th = ctx.text_h
    _, far = _strip_bounds(draft, ctx)
    best: Optional[_Token] = None
    best_score = float("inf")
    for tok in ctx.tokens:
        if tok.used or tok.rotated or tok.parsed is not None or sum(c.isalpha() for c in tok.text) == 0:
            continue
        if _PANEL_LABEL.match(tok.text.strip()):
            continue  # a printed panel letter, not a title
        if seg.orient == "h":
            along, near_edge, end, low, high = tok.cx, (tok.y0 if outer > 0 else tok.y1), seg.end, seg.end - cfg.end_title_inside_text_heights * th, seg.end + cfg.end_title_outside_text_heights * th
        else:
            along, near_edge, end, low, high = tok.cy, (tok.x0 if outer > 0 else tok.x1), seg.start, seg.start - cfg.end_title_outside_text_heights * th, seg.start + cfg.end_title_inside_text_heights * th
        distance = outer * (near_edge - seg.across(along)) - seg.thickness / 2.0
        if low <= along <= high and -th <= distance <= far + 2.0 * th and abs(along - end) < best_score:
            if _over_other_panel_span(tok, draft, ctx):
                continue  # a header over the neighbouring plot, not this axis's title
            best, best_score = tok, abs(along - end)
    if best is None:
        return None
    best.used = True
    draft.title_boxes.append((best.x0, best.y0, best.x1, best.y1))
    return best.text, best.token.conf, best.token.source


def _title_score(title: _Title, cfg: AxisConfig) -> float:
    """Score a title reading: confidence, words of the axis vocabulary, and enough letters."""
    text, conf, _ = title
    letters = sum(c.isalpha() for c in text)
    if letters == 0:
        return -1.0
    score = min(conf, 100.0) / 100.0
    score += cfg.title_vocabulary_bonus * min(axis_vocabulary_hits(text), cfg.title_vocabulary_max_hits)
    if letters >= cfg.title_strong_letters:
        score += 0.1
    return score


def _title_is_strong(title: Optional[_Title], cfg: AxisConfig) -> bool:
    """True for a reading good enough to keep without re-reading the strip."""
    if title is None:
        return False
    text, conf, source = title
    letters = sum(c.isalpha() for c in text)
    if source == "pdf_text":
        return letters >= 2
    hits = axis_vocabulary_hits(text)
    return conf >= cfg.title_strong_conf and (hits >= 1 or letters >= cfg.title_strong_letters) and not (hits <= 1 and letters <= 3)


def _title_may_be_partial(title: Optional[_Title]) -> bool:
    """True for a one-word reading from OCR, which may have lost the rest of the title or its unit."""
    if title is None or title[2] == "pdf_text":
        return False
    words = title[0].split()
    return len(words) == 1 and "(" not in title[0] and sum(c.isalpha() for c in title[0]) >= 3


def _better_title(current: Optional[_Title], other: Optional[_Title], cfg: AxisConfig) -> Optional[_Title]:
    """Keep the better of two readings of one title."""
    if other is None:
        return current
    if current is None:
        return other
    if _extends(other[0], current[0]) and other[1] >= cfg.title_min_line_conf:
        return other  # the same words and more: a one-word reading had lost the rest of the title
    letters, new_letters = (sum(c.isalpha() for c in t[0]) for t in (current, other))
    hits, new_hits = axis_vocabulary_hits(current[0]), axis_vocabulary_hits(other[0])
    if new_hits < hits or (new_letters < letters and new_hits <= hits):
        return current  # a re-reading must not lose words that were read
    return other if _title_score(other, cfg) > _title_score(current, cfg) + cfg.title_margin_score else current


def _extends(text: str, other: str) -> bool:
    """True when ``text`` holds every word of ``other`` (ignoring case and punctuation) and more."""
    own = re.findall(r"[a-z0-9]+", text.lower())
    theirs = re.findall(r"[a-z0-9]+", other.lower())
    return bool(theirs) and all(word in own for word in theirs) and len(own) > len(theirs)


def _strip_rect(draft: _AxisDraft, start: float, ctx: _Context) -> Optional[tuple[int, int, int, int]]:
    """Pixel box of the strip beyond the tick labels, stopping at the frames of other panels."""
    cfg = ctx.cfg
    seg, outer = draft.seg, draft.outer
    th = ctx.text_h
    line = seg.mid_across + outer * seg.thickness / 2.0
    a0, a1 = sorted((line + outer * start, line + outer * (start + cfg.title_reach_text_heights * th)))
    span_margin = 0.05 * seg.length
    along0, along1 = seg.start - span_margin, seg.end + span_margin
    for rect in _other_rects(draft, ctx):
        if seg.orient == "h":
            if rect[2] < along0 or rect[0] > along1:
                continue
            r0, r1 = rect[1], rect[3]
        else:
            if rect[3] < along0 or rect[1] > along1:
                continue
            r0, r1 = rect[0], rect[2]
        if outer > 0 and r0 >= line and r0 < a1:
            a1 = r0 - th * 0.2
        if outer < 0 and r1 <= line and r1 > a0:
            a0 = r1 + th * 0.2
    if a1 - a0 < 0.5 * th:
        return None
    if seg.orient == "h":
        box = (int(along0), int(a0), int(along1) + 1, int(a1) + 1)
    else:
        box = (int(a0), int(along0), int(a1) + 1, int(along1) + 1)
    return max(box[0], 0), max(box[1], 0), min(box[2], ctx.raster.width), min(box[3], ctx.raster.height)


def _is_junk_word(word: TextToken, cfg: AxisConfig) -> bool:
    """A short, doubtful word at the end of a strip reading: tick marks or specks, not part of the title."""
    return sum(c.isalnum() for c in word.text) <= 2 and word.conf < cfg.title_edge_word_conf and axis_vocabulary_hits(word.text) == 0


# A word of three or more characters printed sideways (a rotated y title) is taller than wide in
# the figure: about half a line height of width per glyph gives height/width >= 1.5 at three
# glyphs. The same word printed upright is wider than tall by about the same ratio. Width
# against height (ratio 1) lies midway, so an upright word read in a rotated pass is told
# from a sideways one without a fitted threshold. Shorter words ("M", "Mw") are not judged.
_UPRIGHT_MIN_CHARS = 3


def _words_are_upright(words: Sequence[TextToken]) -> bool:
    """True when every word long enough to judge is wider than tall in the figure (and one is).

    A reader that finds text in any direction (RapidOCR) returns upright words from a pass
    turned for sideways text, with boxes in figure coordinates; their order along a
    rotated line is then meaningless.
    """
    judged = [w for w in words if sum(c.isalnum() for c in w.text) >= _UPRIGHT_MIN_CHARS]
    return bool(judged) and all((w.bbox[2] - w.bbox[0]) > (w.bbox[3] - w.bbox[1]) for w in judged)


def _upright_lines_to_title(words: Sequence[TextToken], draft: _AxisDraft, ctx: _Context, offset: tuple[int, int]) -> Optional[_Title]:
    """Join upright words beside a y axis: lines top to bottom, words left to right.

    An upright y title printed on several lines ("Signal" over "Intensity") stacks along
    the axis. Lines whose centres lie within ``title_line_gap_text_heights`` text heights
    belong to one line; lines that follow within two text heights belong to one block, and
    the block nearest the middle of the axis is the title.
    """
    th = max(ctx.text_h, 1.0)
    seg = draft.seg
    centre_y = lambda w: 0.5 * (w.bbox[1] + w.bbox[3]) + offset[1]
    lines: list[list[TextToken]] = []
    for word in sorted(words, key=centre_y):
        if lines and centre_y(word) - float(np.mean([centre_y(w) for w in lines[-1]])) <= ctx.cfg.title_line_gap_text_heights * th:
            lines[-1].append(word)
        else:
            lines.append([word])
    lines = [line for line in lines if any(c.isalpha() or c == "%" for w in line for c in w.text)]
    if not lines:
        return None
    # Consecutive printed lines are about one line height apart (1 to 1.5 text heights with
    # leading); a gap of more than two text heights separates unrelated text.
    blocks: list[list[list[TextToken]]] = [[lines[0]]]
    for line in lines[1:]:
        previous = blocks[-1][-1]
        gap = min(w.bbox[1] for w in line) - max(w.bbox[3] for w in previous)
        if gap <= 2.0 * th:
            blocks[-1].append(line)
        else:
            blocks.append([line])
    middle = 0.5 * (seg.start + seg.end)
    block = min(blocks, key=lambda b: abs(float(np.mean([centre_y(w) for line in b for w in line])) - middle))
    ordered = [w for line in block for w in sorted(_drop_overlapping_reads(line, along_x=True), key=lambda w: w.bbox[0])]
    while len(ordered) > 1 and _is_junk_word(ordered[0], ctx.cfg):
        ordered = ordered[1:]
    while len(ordered) > 1 and _is_junk_word(ordered[-1], ctx.cfg):
        ordered = ordered[:-1]
    text = " ".join(w.text for w in ordered)
    if sum(c.isalpha() for c in text) <= 1:
        return None
    return text, float(np.mean([w.conf for w in ordered])), "ocr_targeted"


# Printed words on one line do not share ink: neighbours overlap along the line by a kerning
# sliver at most, and a subscript or superscript sits beside its symbol (less than half of the
# smaller box). Two reads that share more than half of the smaller one are one piece of ink read
# twice (RapidOCR returns such fragments for "M_p": 'p', '4µ', 'M'); only the more confident stays.
_SAME_INK_OVERLAP = 0.5


def _drop_overlapping_reads(line: Sequence[TextToken], along_x: bool) -> list[TextToken]:
    """Keep one word of each group of words that cover the same stretch of a line, the most confident."""
    lo, hi = (0, 2) if along_x else (1, 3)
    kept: list[TextToken] = []
    for word in sorted(line, key=lambda w: -w.conf):
        size = word.bbox[hi] - word.bbox[lo]
        clash = False
        for other in kept:
            overlap = min(word.bbox[hi], other.bbox[hi]) - max(word.bbox[lo], other.bbox[lo])
            if overlap > _SAME_INK_OVERLAP * max(min(size, other.bbox[hi] - other.bbox[lo]), 1e-9):
                clash = True
                break
        if not clash:
            kept.append(word)
    return [w for w in line if any(w is k for k in kept)]


def _words_to_title(words: Sequence[TextToken], orient: str, rotate: int, draft: _AxisDraft, ctx: _Context, offset: tuple[int, int]) -> Optional[_Title]:
    """Join the words read from a strip into the nearest line; returns None without a readable line."""
    th = ctx.text_h
    seg = draft.seg
    usable = [w for w in words if sum(c.isalnum() for c in w.text) > 0 or "%" in w.text]
    if not usable:
        return None
    if (rotate != 0 and _words_are_upright(usable)) or (orient == "v" and rotate == 0):
        return _upright_lines_to_title(usable, draft, ctx, offset)
    centre_across =(lambda w: 0.5 * (w.bbox[1] + w.bbox[3]) + offset[1]) if rotate == 0 else (lambda w: 0.5 * (w.bbox[0] + w.bbox[2]) + offset[0])
    groups: list[list[TextToken]] = []
    for word in sorted(usable, key=centre_across):
        if groups and centre_across(word) - centre_across(groups[-1][-1]) <= ctx.cfg.title_line_gap_text_heights * th:
            groups[-1].append(word)
        else:
            groups.append([word])
    groups.sort(key=lambda g: abs(centre_across(g[0]) - seg.mid_across))
    readable = [g for g in groups if any(c.isalpha() or c == "%" for w in g for c in w.text)]
    if not readable:
        return None
    line = readable[0]  # the nearest line with letters: digits read in the strip are tick labels
    if rotate == 0:
        line = sorted(line, key=lambda w: w.bbox[0])
    else:
        line = sorted(line, key=lambda w: w.bbox[1], reverse=rotate == 90)
    line = _drop_overlapping_reads(line, along_x=rotate == 0)
    while len(line) > 1 and _is_junk_word(line[0], ctx.cfg):
        line = line[1:]
    while len(line) > 1 and _is_junk_word(line[-1], ctx.cfg):
        line = line[:-1]
    deduped =[w for i, w in enumerate(line) if i == 0 or w.text.lower() != line[i - 1].text.lower()]
    text = " ".join(w.text for w in deduped)
    conf = float(np.mean([w.conf for w in deduped]))
    if sum(c.isalpha() for c in text) <= 1:
        # A lone letter or sign is a title only near the middle of the axis, where titles are printed.
        along = [0.5 * (w.bbox[0] + w.bbox[2]) + offset[0] if rotate == 0 else 0.5 * (w.bbox[1] + w.bbox[3]) + offset[1] for w in line]
        if abs(float(np.mean(along)) - 0.5 * (seg.start + seg.end)) > ctx.cfg.title_single_letter_centre_fraction * seg.length:
            return None
    return text, conf, "ocr_targeted"


def _read_title_strip(draft: _AxisDraft, start: float, ctx: _Context) -> Optional[_Title]:
    """Read the title directly from the image strip beyond the tick labels.

    Tries a few scales and page segmentation modes, rotated for a y axis, and keeps the
    reading with the best confidence and agreement with the vocabulary of axis words.
    The tick labels stay outside the strip, and the strip stops at other panels' frames,
    so annotations in neighbouring plots cannot be read as the title.
    """
    if ctx.ocr is None or not getattr(ctx.ocr, "available", False):
        return None
    cfg = ctx.cfg
    seg = draft.seg
    box = _strip_rect(draft, start, ctx)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    ink = ctx.mask[y0:y1, x0:x1]
    if ink.sum() < 10 * cfg.targeted_min_ink_px:
        return None
    rows = np.nonzero(ink.any(axis=1))[0]
    cols = np.nonzero(ink.any(axis=0))[0]
    pad = cfg.targeted_pad_px
    top, bottom = max(y0 + rows[0] - pad, 0), min(y0 + rows[-1] + pad + 1, ctx.raster.height)
    left, right = max(x0 + cols[0] - pad, 0), min(x0 + cols[-1] + pad + 1, ctx.raster.width)
    crop = ctx.raster.rgb[top:bottom, left:right]
    th = max(ctx.text_h, 1.0)
    rotate = 0 if seg.orient == "h" else 90
    best: Optional[_Title] = None
    best_words: Optional[tuple[list[TextToken], int]] = None
    psms =cfg.title_ocr_psms if _reader_uses_psm(ctx.ocr) else cfg.title_ocr_psms[:1]
    rotations = [rotate] if seg.orient == "h" else [90, 270]
    upright_seen = False
    for rotation in rotations:
        if rotation != rotate and rotation != 0 and _title_is_strong(best, cfg):
            continue
        for factor in cfg.title_ocr_scales:
            scale = factor * cfg.title_target_height_px / th
            for psm in psms:
                if ctx.title_budget <= 0:
                    return _complete_title(best, best_words, draft, (top, bottom, left, right), ctx)
                ctx.title_budget -= 1
                words = ctx.ocr.title_words(crop, psm=psm, scale=scale, rotate=rotation, min_conf=cfg.title_min_word_conf)
                if rotation != 0 and not upright_seen and _words_are_upright(words):
                    # The reader found upright text in a pass turned for sideways text: the title is
                    # printed upright, so it is read once more the way it is printed.
                    upright_seen = True
                    rotations.append(0)
                reading = _words_to_title(words, seg.orient, rotation, draft, ctx, (left, top))
                if reading is None:
                    continue
                if not _strip_reading_is_title(reading, draft, ctx):
                    continue
                best = _better_title(best, reading, cfg)
                if best is reading:
                    best_words = (list(words), rotation)
                # After upright words were seen in a turned pass, the upright reread must still run.
                if _title_is_strong(best, cfg) and best[1] >= cfg.title_accept_conf and (not upright_seen or rotation == 0):
                    return _complete_title(best, best_words, draft, (top, bottom, left, right), ctx)
    return _complete_title(best, best_words, draft, (top, bottom, left, right), ctx)


# Title remainders. Ink beside the words of a title reading, on the same line and closer than
# one text height (a word space is a third to half of one), is more of the title that the
# reader did not return, typically a bracketed multiplier with a superscript ("MW (×10³)").
_REMAINDER_GAP_TEXT_HEIGHTS = 1.0
_REMAINDER_MIN_TEXT_HEIGHTS = 0.4  # shorter ink along the line is a speck or a stroke end
# A multiplier read without an exponent mark ("x10") may have lost a superscript: not trusted.
_BARE_TEN_MULTIPLIER = re.compile(r"[(\[]?\s*[xX×*·⋅]?\s*10\s*[)\]]?")


def _complete_title(
    best: Optional[_Title],
    best_words: Optional[tuple[list[TextToken], int]],
    draft: _AxisDraft,
    crop_box: tuple[int, int, int, int],
    ctx: _Context,
) -> Optional[_Title]:
    """Read ink left over beside a strip reading; add it to the title only when it reads as a unit or multiplier.

    When the leftover ink cannot be read so, the title is kept as read and the axis gets
    ``axis_title_partly_unread``: a missed multiplier would leave the printed numbers
    scaled with nothing to say so.
    """
    if best is None or best_words is None or ctx.mask is None:
        return best
    words, rotation = best_words
    title_text = best[0]
    used = [w for w in words if w.text in title_text.split()]
    if not used:
        return best
    th = max(ctx.text_h, 1.0)
    top, bottom, left, right = crop_box
    mask = ctx.mask[top:bottom, left:right]
    along_axis = 1 if rotation == 0 else 0  # mask axis along the reading direction
    lo_a = int(min(w.bbox[0 if along_axis == 1 else 1] for w in used))
    hi_a = int(np.ceil(max(w.bbox[2 if along_axis == 1 else 3] for w in used)))
    lo_x = int(min(w.bbox[1 if along_axis == 1 else 0] for w in used))
    hi_x = int(np.ceil(max(w.bbox[3 if along_axis == 1 else 2] for w in used)))
    band = mask[lo_x : hi_x + 1, :] if along_axis == 1 else mask[:, lo_x : hi_x + 1]
    profile = band.any(axis=0) if along_axis == 1 else band.any(axis=1)
    covered = np.zeros(profile.shape, dtype=bool)
    margin = int(round(0.25 * th))
    for w in used:
        a0 = int(w.bbox[0 if along_axis == 1 else 1]) - margin
        a1 = int(np.ceil(w.bbox[2 if along_axis == 1 else 3])) + margin
        covered[max(a0, 0) : max(a1 + 1, 0)] = True
    leftover = profile & ~covered
    gap = _REMAINDER_GAP_TEXT_HEIGHTS * th
    # Walk outward from the reading on both sides, keeping ink that continues the line.
    pieces: list[tuple[int, int]] = []
    for direction in (-1, 1):
        edge = lo_a if direction < 0 else hi_a
        idx = edge + direction * (margin + 1)
        last_ink = edge
        start = None
        while 0 <= idx < profile.size and abs(idx - last_ink) <= gap:
            if leftover[idx]:
                start = idx if start is None else start
                last_ink = idx
            idx += direction
        if start is not None and abs(last_ink - start) + 1 >= _REMAINDER_MIN_TEXT_HEIGHTS * th:
            pieces.append((min(start, last_ink), max(start, last_ink)))
    if not pieces:
        return best
    flag_details: dict = {"pieces_px": len(pieces)}
    for a0, a1 in pieces:
        if ctx.title_budget <= 0:
            flag_details["read"] = None
            break
        ctx.title_budget -= 1
        pad = ctx.cfg.targeted_pad_px
        if along_axis == 1:
            sub = ctx.raster.rgb[top + max(lo_x - pad, 0) : top + hi_x + pad + 1, left + max(a0 - pad, 0) : left + a1 + pad + 1]
        else:
            sub = ctx.raster.rgb[top + max(a0 - pad, 0) : top + a1 + pad + 1, left + max(lo_x - pad, 0) : left + hi_x + pad + 1]
        scale = ctx.cfg.title_ocr_scales[0] * ctx.cfg.title_target_height_px / th
        found = ctx.ocr.title_words(sub, psm=7, scale=scale, rotate=rotation, min_conf=ctx.cfg.title_min_word_conf)
        if rotation == 0:
            found = sorted(found, key=lambda w: w.bbox[0])
        else:
            found = sorted(found, key=lambda w: w.bbox[1], reverse=rotation == 90)
        text = " ".join(w.text for w in found).strip()
        conf = float(np.mean([w.conf for w in found])) if found else 0.0
        flag_details.setdefault("read", []).append(text)
        if not text or conf < ctx.cfg.title_min_line_conf:
            continue
        # Reading order: left to right; bottom to top at 90 degrees; top to bottom at 270.
        after = (a0 > hi_a) if rotation in (0, 270) else (a1 < lo_a)
        joined = f"{title_text} {text}" if after else f"{text} {title_text}"
        before, now = parse_axis_title(title_text), parse_axis_title(joined)
        bracketed = text[:1] in "([" and text[-1:] in ")]"
        new_multiplier = now.multiplier_detail is not None and before.multiplier_detail is None
        if new_multiplier and (now.multiplier_detail.factor is None or _BARE_TEN_MULTIPLIER.fullmatch(now.multiplier or "")):
            continue  # "x10" may be "x10^3" with its exponent lost: not added
        new_unit = now.unit is not None and before.unit is None
        if (new_multiplier or (new_unit and bracketed)) and not now.multiplier_suspected:
            title_text = joined
            best = (joined, min(best[1], conf), best[2])
            flag_details.setdefault("added", []).append(text)
    if "added" not in flag_details:
        # Raised by the caller only if this reading becomes the title.
        ctx.title_remainder_flags[id(draft.axis)] = (best[0], make_flag("axis_title_partly_unread", scope="axis", title=best[0], **flag_details))
    return best


def _reader_uses_psm(reader: object) -> bool:
    """False for a text reader that ignores Tesseract's page segmentation modes (RapidOCR).

    Reading the same strip once per mode then repeats one identical read and spends the
    per-figure title budget. A reader may say so with ``title_psm_matters``; otherwise the
    shared reader's documented contract applies: only the "tesseract" engine uses ``psm``
    (``textread.TextReader.title_words``). A reader without a name is taken to use it.
    """
    declared = getattr(reader, "title_psm_matters", None)
    if isinstance(declared, bool):
        return declared
    name = getattr(reader, "name", None)
    return not isinstance(name, str) or name == "tesseract"


def _strip_reading_is_title(reading: _Title, draft: _AxisDraft, ctx: _Context) -> bool:
    """A reading from the strip must look like a title: at least one letter and not a panel label."""
    cfg = ctx.cfg
    text, conf, _ = reading
    text = text.strip()
    letters, panel = _title_text_stats(text)
    if panel:
        return False
    if _PERCENT_TITLE.fullmatch(text) is not None:
        return conf >= cfg.title_single_letter_min_conf
    if letters == 0:
        return False
    if letters == 1:
        return conf >= cfg.title_single_letter_min_conf and text in _AXIS_SYMBOLS
    if axis_vocabulary_hits(text) >= 1:
        return conf >= cfg.title_min_line_conf
    return (letters >= 3 and conf >= cfg.title_strong_conf) or conf >= cfg.title_accept_conf


def _set_multiplier(axis: Axis, text: str, detail: Optional[ParsedMultiplier], source: str) -> None:
    """Record a printed multiplier on an axis with where it was found and what it means; it is never applied."""
    axis.multiplier = text
    axis.multiplier_source = source
    axis.multiplier_factor = detail.factor if detail is not None else None
    axis.multiplier_value_factor = detail.value_factor if detail is not None else None
    axis.multiplier_meaning = detail.meaning if detail is not None else None
    axis.flags.append(make_flag(
        "axis_multiplier_not_applied",
        scope="axis",
        multiplier=text,
        source=source,
        form=detail.form if detail is not None else None,
        factor=axis.multiplier_factor,
        value_factor=axis.multiplier_value_factor,
        meaning=axis.multiplier_meaning,
    ))


def _end_window_gap(tok: _Token, seg: _Segment, ctx: _Context) -> Optional[float]:
    """Distance of a word from the far end of an axis line, or None when it lies outside the end window."""
    th = ctx.text_h
    if seg.orient == "v":
        across_gap = abs(tok.cx - seg.mid_across)
        along_gap = seg.start - tok.cy
        if -1.0 * th <= along_gap <= 3.5 * th and across_gap <= 8.0 * th:
            return abs(along_gap) + across_gap
        return None
    along_gap = tok.cx - seg.end
    across_gap = abs(tok.cy - seg.mid_across)
    if -5.0 * th <= along_gap <= 8.0 * th and across_gap <= 4.0 * th:
        return abs(along_gap) + across_gap
    return None


def _end_multiplier_token(seg: _Segment, outer: int, ctx: _Context) -> Optional[tuple[_Token, ParsedMultiplier]]:
    """Find a printed multiplier such as x10^3 near the far end of an axis; returns the word and its reading.

    Only explicit multiplier forms count (a times sign, a slash, or brackets round an explicit
    power; see ``textparse.parse_axis_end_multiplier``), never a word that was collected as a
    tick label of any line, and never a word already used.
    """
    label_ids = getattr(ctx, "label_token_ids", None) or set()
    candidates: list[tuple[float, _Token, ParsedMultiplier]] = []
    for tok in ctx.tokens:
        if tok.used or id(tok) in label_ids:
            continue
        reading = _MULTIPLIER.match(tok.text)
        if reading is None:
            continue
        gap = _end_window_gap(tok, seg, ctx)
        if gap is not None:
            candidates.append((gap, tok, reading))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, best, reading = candidates[0]
    best.used = True
    return best, reading


def _suspected_end_multiplier_token(seg: _Segment, ctx: _Context) -> Optional[_Token]:
    """A word at the far end of an axis that looks like a printed factor but cannot be read ("x10^{-2", "+1e3").

    A word collected as a tick label of any line is excluded: e-notation labels ("1e3") of a
    neighbouring axis would otherwise be taken for an offset of this one. The word is not marked used.
    """
    label_ids = getattr(ctx, "label_token_ids", None) or set()
    candidates: list[tuple[float, _Token]] = []
    for tok in ctx.tokens:
        if tok.used or id(tok) in label_ids or not looks_like_end_multiplier(tok.text):
            continue
        gap = _end_window_gap(tok, seg, ctx)
        if gap is not None:
            candidates.append((gap, tok))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _end_multiplier(seg: _Segment, outer: int, ctx: _Context) -> Optional[str]:
    """Find a printed multiplier such as x10^3 near the far end of an axis; returns its text as printed."""
    found = _end_multiplier_token(seg, outer, ctx)
    return found[0].text if found is not None else None


def _read_end_multipliers(axes_drafts: Sequence[_AxisDraft], ctx: _Context) -> None:
    """Record multipliers printed at axis ends, for axes whose title has none; run after all labels are matched."""
    for draft in axes_drafts:
        if draft.axis.multiplier is not None:
            continue
        found = _end_multiplier_token(draft.seg, draft.outer, ctx)
        if found is not None:
            _set_multiplier(draft.axis, found[0].text, found[1], "axis_end")
            continue
        suspect = _suspected_end_multiplier_token(draft.seg, ctx)
        if suspect is not None:
            draft.axis.flags.append(make_flag(
                "axis_multiplier_suspected",
                f"The word {suspect.text!r} at the end of the axis looks like a printed scale factor but could not be read as one.",
                scope="axis",
                source="axis_end",
                printed=suspect.text,
            ))


def _make_axis(orientation: str, side: str, role: str, seg: _Segment, ctx: _Context) -> _AxisDraft:
    outer = 1 if side in ("bottom", "right") else -1
    axis = Axis(
        orientation=orientation,
        side=side,
        role=role,
        line_pos=seg.mid_across,
        line_start=seg.start,
        line_end=seg.end,
        thickness=seg.thickness,
        ticks=_tick_list(seg, outer, ctx),
    )
    return _AxisDraft(axis=axis, seg=seg, outer=outer)


def _x_end_positions(h: _Segment, draft: _PanelDraft) -> tuple[Optional[float], Optional[float]]:
    """Columns of the vertical lines at the two ends of a horizontal line."""
    row = h.mid_across
    verticals = [seg for seg in (draft.y_seg, draft.other_v) if seg is not None]
    start = next((v.across(row) for v in verticals if abs(v.across(row) - h.start) <= 0.5 * h.length), None)
    end = next((v.across(row) for v in verticals if abs(v.across(row) - h.end) <= 0.5 * h.length), None)
    return start, end


def _y_end_positions(v: _Segment, draft: _PanelDraft) -> tuple[Optional[float], Optional[float]]:
    """Rows of the horizontal lines at the two ends of a vertical line."""
    col = v.mid_across
    horizontals = [seg for seg in (draft.x_seg, draft.other_h) if seg is not None]
    start = next((h.across(col) for h in horizontals if abs(h.across(col) - v.start) <= 0.5 * v.length), None)
    end = next((h.across(col) for h in horizontals if abs(h.across(col) - v.end) <= 0.5 * v.length), None)
    return start, end


def _panel_rect(draft: _PanelDraft, ctx: _Context) -> BBox:
    """The plot rectangle of a panel from the lines chosen for it."""
    h, v = draft.x_seg, draft.y_seg
    x0, x1 = h.start, h.end
    y_bottom = h.mid_across
    if v is not None:
        if draft.y_side == "left":
            x0 = v.across(y_bottom)
        else:
            x1 = v.across(y_bottom)
    if draft.other_v is not None:
        if draft.y_side == "left":
            x1 = draft.other_v.across(y_bottom)
        else:
            x0 = draft.other_v.across(y_bottom)
    if v is not None:
        y0, y1 = (v.start, y_bottom) if draft.x_side == "bottom" else (y_bottom, v.end)
    elif draft.other_v is not None:
        y0, y1 = (draft.other_v.start, y_bottom) if draft.x_side == "bottom" else (y_bottom, draft.other_v.end)
    else:
        y0, y1 = _x_only_vertical_range(h, ctx), y_bottom
    if draft.other_h is not None:
        if draft.x_side == "bottom":
            y0 = draft.other_h.mid_across
        else:
            y1 = draft.other_h.mid_across
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _annotate_panel(draft: _PanelDraft, ctx: _Context) -> Panel:
    """Annotate a panel draft into a Panel with axes, flags, and geometry."""
    cfg = ctx.cfg
    axes_drafts: list[_AxisDraft] = []
    x_draft = _make_axis("x", draft.x_side, "primary", draft.x_seg, ctx)
    x_draft.end_positions = _x_end_positions(draft.x_seg, draft)
    axes_drafts.append(x_draft)
    y_draft: Optional[_AxisDraft] = None
    if draft.y_seg is not None:
        y_draft = _make_axis("y", draft.y_side, "primary", draft.y_seg, ctx)
        y_draft.end_positions = _y_end_positions(draft.y_seg, draft)
        axes_drafts.append(y_draft)
    # Secondary axes: the opposite frame line with ticks and numeric labels of its own. Labels
    # that sit closer to a primary axis of another panel are that panel's labels.
    if draft.other_h is not None:
        side = "top" if draft.x_side == "bottom" else "bottom"
        other_h = _without_foreign_labels(draft.other_h, side, draft, ctx)
        if _outer_labels(other_h, side) >= cfg.min_axis_labels:
            sec_x = _make_axis("x", side, "secondary", other_h, ctx)
            sec_x.end_positions = _x_end_positions(other_h, draft)
            axes_drafts.append(sec_x)
    if draft.other_v is not None:
        side = "right" if draft.y_side == "left" else "left"
        other_v = _without_foreign_labels(draft.other_v, side, draft, ctx)
        if _outer_labels(other_v, side) >= cfg.min_axis_labels:
            sec_y = _make_axis("y", side, "secondary", other_v, ctx)
            sec_y.end_positions = _y_end_positions(other_v, draft)
            axes_drafts.append(sec_y)
    rect = _panel_rect(draft, ctx)
    for axis_draft in axes_drafts:
        axis_draft.own_rect = rect
        _annotate_axis(axis_draft, ctx)
    _read_end_multipliers(axes_drafts, ctx)
    axes_drafts, promoted = _promote_lone_secondary_y(axes_drafts)

    panel = Panel(panel_id="", plot_rect=rect, axes=[d.axis for d in axes_drafts])
    if promoted is not None:
        panel.flags.append(make_flag("secondary_y_promoted", scope="panel", side=promoted.side))
    elif draft.y_seg is None:
        panel.flags.append(make_flag("axis_y_missing", scope="panel"))
    if any(d.axis.orientation == "y" and d.axis.role == "secondary" for d in axes_drafts):
        panel.flags.append(make_flag("secondary_y_present", scope="panel"))
    for d in axes_drafts:
        if draft.broken and d.axis.orientation == "x" and d.axis.role == "primary":
            d.axis.flags.append(make_flag("broken_axis", scope="axis"))
        if d.axis.calibration is None:
            code = "x_axis_uncalibrated" if d.axis.orientation == "x" else "y_axis_uncalibrated"
            d.axis.flags.append(make_flag(code, scope="axis"))
            if _printed_scale_seen(d.axis):
                d.axis.flags.append(make_flag(
                    "printed_scale_unrecovered",
                    scope="axis",
                    labels=[t.label for t in d.axis.ticks if t.label is not None],
                ))
    panel.bbox = _panel_bbox(panel, axes_drafts, ctx)
    return panel


def _promote_lone_secondary_y(axes_drafts: list[_AxisDraft]) -> tuple[list[_AxisDraft], Optional[Axis]]:
    """Make a calibrated secondary y axis primary when the panel has no other y scale.

    Series are read against the primary y axis unless they are matched to the secondary
    one, so a panel whose only numbered y axis is the secondary line would export y as a
    fraction of the plot height. When the primary y line is missing, or carries neither
    a calibration, nor printed numbers, nor a title (a bare or tick-only frame line), the
    secondary axis is the only y scale: it becomes primary and the scale-less line is
    dropped. A primary line with a title names a quantity of its own (the detector trace
    of an overlay), so it is kept. The caller flags the promotion as a warning, since a
    series drawn against an unnumbered scale would now get values of this axis.
    """
    primary = next((d for d in axes_drafts if d.axis.orientation == "y" and d.axis.role == "primary"), None)
    secondary = next((d for d in axes_drafts if d.axis.orientation == "y" and d.axis.role == "secondary"), None)
    if secondary is None or secondary.axis.calibration is None:
        return axes_drafts, None
    if primary is not None and (primary.axis.calibration is not None or _printed_scale_seen(primary.axis) or primary.axis.title_raw):
        return axes_drafts, None
    secondary.axis.role = "primary"
    kept = [d for d in axes_drafts if d is not primary]
    return kept, secondary.axis


def _register_primary_labels(drafts: Sequence[_PanelDraft], ctx: _Context) -> None:
    """Remember which labels the primary axes of all panels carry, with their distance from the line."""
    for draft in drafts:
        lines = [(draft.x_seg, 1 if draft.x_side == "bottom" else -1)]
        if draft.y_seg is not None:
            lines.append((draft.y_seg, 1 if draft.y_side == "right" else -1))
        for seg, outer in lines:
            for label in seg.labels[outer]:
                ctx.primary_labels.setdefault(id(label.token), []).append((id(draft), label.near))


def _without_foreign_labels(seg: _Segment, side: str, draft: _PanelDraft, ctx: _Context) -> _Segment:
    """A copy of a frame line without the outer labels that sit closer to another panel's primary axis."""
    outer = 1 if side in ("bottom", "right") else -1
    kept = [
        label for label in seg.labels[outer]
        if not any(owner != id(draft) and near < label.near for owner, near in ctx.primary_labels.get(id(label.token), []))
    ]
    if len(kept) == len(seg.labels[outer]):
        return seg
    copy = _clip_segment(seg, seg.start, seg.end, label_margin=float("inf"))
    copy.labels[outer] = kept
    return copy


def _printed_scale_seen(axis: Axis) -> bool:
    """True when numbers are printed along an axis that got no calibration (as opposed to an axis with no scale)."""
    if any(t.value is not None or t.label is not None for t in axis.ticks):
        return True
    return any(f.code in ("tick_labels_unreadable", "calibration_failed", "calibration_labels_off_ticks") for f in axis.flags)


def _x_only_vertical_range(h: _Segment, ctx: _Context) -> float:
    """Top of the ink above a line that has no y axis."""
    u0, u1 = max(int(h.start), 0), min(int(h.end) + 1, ctx.mask.shape[1])
    row = max(int(h.mid_across) - 2, 0)
    profile = ctx.mask[: row, u0:u1].any(axis=1)
    # Walk upward until a blank band of about two text heights.
    blank = int(2.0 * ctx.text_h)
    empty = 0
    top = row
    for r in range(row - 1, -1, -1):
        if profile[r]:
            empty = 0
            top = r
        else:
            empty += 1
            if empty >= blank:
                break
    return float(top)


def _panel_bbox(panel: Panel, drafts: Sequence[_AxisDraft], ctx: _Context) -> BBox:
    x0, y0, x1, y1 = panel.plot_rect
    for d in drafts:
        for label in d.seg.labels[d.outer]:
            t = label.token
            x0, y0, x1, y1 = min(x0, t.x0), min(y0, t.y0), max(x1, t.x1), max(y1, t.y1)
        for box in d.title_boxes:
            x0, y0, x1, y1 = min(x0, box[0]), min(y0, box[1]), max(x1, box[2]), max(y1, box[3])
    return (float(x0), float(y0), float(x1), float(y1))


# --- Panels: ids, order, sharing --------------------------------------------------------------


def _assign_printed_labels(panels: list[Panel], ctx: _Context) -> None:
    """Attach printed panel labels such as (a), A or 1) found near each panel's top-left corner."""
    cfg = ctx.cfg
    th = ctx.text_h
    for panel in panels:
        x0, y0, x1, y1 = panel.plot_rect
        width, height = x1 - x0, y1 - y0
        outside = cfg.panel_label_outside_text_heights * th
        best: Optional[tuple[float, str, _Token]] = None
        hits_inside = 0
        for tok in ctx.tokens:
            if tok.used:
                continue
            match = _PANEL_LABEL.match(tok.text.strip())
            if match is None:
                continue
            value = next(g for g in match.groups() if g)
            inside = x0 <= tok.cx <= x1 and y0 <= tok.cy <= y1
            if inside:
                if tok.cx > x0 + cfg.panel_label_inside_fraction * width or tok.cy > y0 + cfg.panel_label_inside_fraction * height:
                    continue
                hits_inside += 1
            else:
                if not (x0 - outside <= tok.cx <= x0 + 0.5 * width and y0 - outside <= tok.cy <= y0 + 0.3 * height):
                    continue
            if value.isdigit() and inside:
                continue
            distance = abs(tok.cx - x0) + abs(tok.cy - y0)
            if best is None or distance < best[0]:
                best = (distance, value, tok)
        if best is not None and hits_inside <= 1:
            panel.printed_label = best[1]
            best[2].used = True


def _reading_order(panels: list[Panel], text_h: float) -> list[Panel]:
    """Sort panels into rows (by vertical overlap) and left to right within a row."""
    remaining = sorted(panels, key=lambda p: p.plot_rect[1])
    ordered: list[Panel] = []
    while remaining:
        anchor = remaining[0]
        row = [
            p for p in remaining
            if p is anchor or (p.plot_rect[1] < anchor.plot_rect[3] - text_h and p.plot_rect[3] > anchor.plot_rect[1] + text_h)
        ]
        row.sort(key=lambda p: p.plot_rect[0])
        ordered.extend(row)
        remaining = [p for p in remaining if p not in row]
    return ordered


def _assign_ids(panels: list[Panel], cfg: AxisConfig) -> None:
    if len(panels) == 1:
        panels[0].panel_id = cfg.single_panel_id
        return
    used: set[str] = set()
    for i, panel in enumerate(panels, start=1):
        candidate = panel.printed_label or f"p{i}"
        pid = candidate
        suffix = 2
        while pid in used:
            pid = f"{candidate}_{suffix}"
            suffix += 1
        panel.panel_id = pid
        used.add(pid)


def _tick_support(axis: Axis, other: Axis, tol: float) -> Optional[float]:
    """Fraction of this axis's ticks matched by the other's, or None without ticks to compare."""
    mine = np.array([t.pos for t in axis.ticks if t.position_source == "ink"])
    theirs = np.array([t.pos for t in other.ticks if t.position_source == "ink"])
    if mine.size == 0 or theirs.size == 0:
        return None
    distance = np.abs(mine[:, None] - theirs[None, :]).min(axis=1)
    return float(np.mean(distance <= tol))


def _titles_differ(axis: Axis, other: Axis, cfg: AxisConfig) -> bool:
    """True when both axes have titles and those titles name different things."""
    own, theirs = (" ".join((a.title_raw or "").lower().split()) for a in (axis, other))
    if not own or not theirs:
        return False
    if not (_axis_title_trusted(axis, cfg) and _axis_title_trusted(other, cfg)):
        return False  # a garbled reading cannot veto a shared axis
    return difflib.SequenceMatcher(None, own, theirs).ratio() < cfg.shared_title_min_similarity


def _axis_title_trusted(axis: Axis, cfg: AxisConfig) -> bool:
    """False for a weak title reading; a title of unknown confidence (not read here) counts as trusted."""
    if axis.title_conf is None:
        return True
    return _title_is_strong((axis.title_raw or "", axis.title_conf, axis.title_source or "ocr"), cfg)


def _aligned_axis(axis: Axis, panels: Sequence[Panel], panel: Panel, ctx: _Context) -> Optional[tuple[Panel, Axis]]:
    """Find a calibrated axis of the same orientation that spans the same range and does not name another quantity."""
    tol = max(ctx.cfg.shared_extent_tolerance_fraction * abs(axis.line_end - axis.line_start), ctx.cfg.corner_min_px)
    best: Optional[tuple[Panel, Axis]] = None
    best_dist = float("inf")
    for other in panels:
        if other is panel or other.inset_of is not None:
            continue  # an inset shows its own window, so it never lends its scale
        candidate = other.axis(axis.orientation)
        if candidate is None or candidate.calibration is None or candidate.calibration.method.startswith("shared:"):
            continue
        if abs(candidate.line_start - axis.line_start) > tol or abs(candidate.line_end - axis.line_end) > tol:
            continue
        if _titles_differ(axis, candidate, ctx.cfg):
            continue
        distance = abs(candidate.line_pos - axis.line_pos)
        if distance < best_dist:
            best, best_dist = (other, candidate), distance
    return best


def _normalized_title_text(title: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _same_quantity_title(a: Axis, b: Axis, cfg: AxisConfig) -> bool:
    """True when both axes have titles and those titles name the same thing."""
    own, theirs = _normalized_title_text(a.title_raw), _normalized_title_text(b.title_raw)
    if not own or not theirs:
        return False
    return difflib.SequenceMatcher(None, own, theirs, autojunk=False).ratio() >= cfg.sibling_title_min_similarity


def _decimal_places_of(axis: Axis) -> Optional[int]:
    """The decimal places printed on an axis, or None when most labels show none."""
    places = [len(m.group(1)) for t in axis.ticks if t.label is not None and (m := _SEPARATED_LABEL.fullmatch(t.label.strip())) is not None]
    # Labels whose decimal point this axis already inferred count with the places of their value.
    for t in axis.ticks:
        if t.label is None or t.value is None or not t.used_in_fit or _SEPARATED_LABEL.fullmatch(t.label.strip()):
            continue
        digits = re.sub(r"\D", "", t.label)
        if digits and t.value != 0.0:
            shift = next((k for k in (1, 2) if abs(float(digits) - abs(t.value) * 10.0 ** k) <= 1e-6 * max(float(digits), 1.0)), None)
            if shift is not None:
                places.append(shift)
    if not places or len(places) < 0.6 * sum(t.label is not None for t in axis.ticks):
        return None
    most_common = min(Counter(places).items(), key=lambda item: (-item[1], item[0]))[0]
    return most_common if most_common in (1, 2) else None


def _decimal_sibling(axis: Axis, panel: Panel, panels: Sequence[Panel], ctx: _Context) -> Optional[tuple[str, int, bool]]:
    """A decimal axis of another panel with the same digits, that suggests this axis lost its points.

    Returns (panel id, decimal places, titles agree). When the titles are not both read and
    alike, the sibling is only evidence for a warning, never for changing values.
    """
    cfg = ctx.cfg
    # Reads the fit rejected are misreads, not evidence of the number format: compare the
    # labels the calibration used (all labels only when none is marked as used).
    used = [t for t in axis.ticks if t.label is not None and t.used_in_fit]
    own_digits = {re.sub(r"\D", "", t.label) for t in (used or [t for t in axis.ticks if t.label is not None])}
    weak: Optional[tuple[str, int, bool]] = None
    for other in panels:
        if other is panel:
            continue
        for candidate in other.axes:
            if candidate.orientation != axis.orientation or candidate.role != "primary" or candidate.calibration is None:
                continue
            places = _decimal_places_of(candidate)
            if places is None:
                continue
            their_digits = {re.sub(r"\D", "", t.label) for t in candidate.ticks if t.label is not None}
            if len(own_digits & their_digits) < cfg.sibling_min_digit_overlap * len(own_digits):
                continue
            if _same_quantity_title(axis, candidate, cfg):
                return other.panel_id, places, True
            if weak is None and not _titles_differ(axis, candidate, cfg):
                weak = (other.panel_id, places, False)
    return weak


def _cross_check_decimals(panels: list[Panel], ctx: _Context) -> None:
    """Axes that share a title and digits with a decimal sibling axis have lost their decimal points.

    Only axes printed entirely as bare integers qualify, and the correction needs the
    image of the labels not to contradict it. The calibration scales analytically, so
    the fit itself is untouched; otherwise the disagreement is flagged and values stay.
    """
    for panel in panels:
        for axis in panel.axes:
            if axis.role != "primary" or axis.calibration is None:
                continue
            labelled = [t for t in axis.ticks if t.label is not None and t.value is not None and t.label_source != "pdf_text"]
            if len(labelled) < 3 or not all(_BARE_INTEGER_LABEL.fullmatch(t.label.strip()) for t in labelled):
                continue
            if any(abs(t.value - float(t.label)) > 1e-9 for t in labelled):
                continue  # already moved to another reading
            sibling = _decimal_sibling(axis, panel, panels, ctx)
            if sibling is None:
                continue
            donor, places, titles_agree = sibling
            votes, examined = ctx.separator_votes.get(id(axis), (Counter(), 0))
            if not titles_agree:
                axis.flags.append(make_flag(
                    "tick_label_power_of_ten_suspected",
                    f"These labels are bare integers, but panel {donor} prints the same digits with {places} decimal place(s); the titles could not confirm that both axes show one quantity, so the values were not changed.",
                    scope="axis",
                    sibling_panel=donor,
                    places=places,
                ))
                continue
            if examined >= 3 and not votes:
                axis.flags.append(make_flag(
                    "tick_label_power_of_ten_suspected",
                    f"These labels are bare integers, but panel {donor} with the same title and digits prints them with decimals.",
                    scope="axis",
                    sibling_panel=donor,
                    places=places,
                ))
                continue
            _scale_axis_decimals(axis, places)
            axis.flags.append(make_flag("tick_label_decimal_inferred", f"Decimal point inferred from panel {donor}, which has the same title and digits.", scope="axis", sibling_panel=donor, places=places))


def _scale_axis_decimals(axis: Axis, places: int) -> None:
    """Divide the values and the calibration of an axis by 10**places; the printed labels stay as read."""
    factor = 10.0 ** places
    for tick in axis.ticks:
        if tick.value is not None:
            tick.value = tick.value / factor
    calibration = axis.calibration
    note = f"fitted on the printed integers, then divided by 10^{places} because the decimal point was inferred"
    method = f"{calibration.method}+decimal_shift:{places}"
    notes = "; ".join(n for n in (calibration.notes, note) if n)
    if calibration.scale == "log10":
        axis.calibration = replace(calibration, intercept=calibration.intercept - places, method=method, notes=notes)
    else:
        axis.calibration = replace(calibration, slope=calibration.slope / factor, intercept=calibration.intercept / factor, method=method, notes=notes)
    axis.limits = (float(axis.calibration.px_to_value(axis.line_start)), float(axis.calibration.px_to_value(axis.line_end)))
    if axis.labelled_range is not None:
        axis.labelled_range = (axis.labelled_range[0] / factor, axis.labelled_range[1] / factor)


def _inherit_titles(panels: list[Panel], ctx: _Context) -> None:
    """Axes with no readable title inherit a good title from an axis of their stack or row."""
    cfg = ctx.cfg
    for panel in panels:
        if panel.inset_of is not None:
            continue
        for axis in panel.axes:
            if axis.role != "primary" or axis.title_raw:
                continue
            tol = max(cfg.shared_extent_tolerance_fraction * abs(axis.line_end - axis.line_start), cfg.corner_min_px)
            donors = [
                (other, candidate)
                for other in panels
                if other is not panel and other.inset_of is None and (candidate := other.axis(axis.orientation)) is not None
                and candidate.title_raw and candidate.title_source != "inherited"
                and abs(candidate.line_start - axis.line_start) <= tol and abs(candidate.line_end - axis.line_end) <= tol
                and _title_is_strong((candidate.title_raw, candidate.title_conf or 0.0, candidate.title_source or "ocr"), cfg)
            ]
            if not donors:
                continue
            # The nearest aligned panel lends its title when all donors agree on the quantity. A y axis
            # lends only to a panel without numbers of its own or when the title is clearly the common one.
            donors.sort(key=lambda item: abs(item[1].line_pos - axis.line_pos))
            source_panel, source_axis = donors[0]
            if not all(_same_quantity_title(source_axis, other_axis, cfg) for _, other_axis in donors):
                continue
            labelled = any(t.value is not None for t in axis.ticks)
            if axis.orientation == "y" and labelled and len(donors) < cfg.title_y_min_donors:
                continue
            axis.title_raw = source_axis.title_raw
            axis.title_source = "inherited"
            axis.title_conf = source_axis.title_conf
            axis.quantity, axis.unit, axis.is_log_quantity = source_axis.quantity, source_axis.unit, source_axis.is_log_quantity
            if axis.multiplier is None and source_axis.multiplier is not None and source_axis.multiplier_source == "title":
                # The donor's title multiplier comes with the title; a multiplier printed at the end of
                # the donor's axis belongs to the donor's labels, and one at this axis's own end is kept.
                axis.multiplier = source_axis.multiplier
                axis.multiplier_source = source_axis.multiplier_source
                axis.multiplier_factor = source_axis.multiplier_factor
                axis.multiplier_value_factor = source_axis.multiplier_value_factor
                axis.multiplier_meaning = source_axis.multiplier_meaning
                axis.flags.append(make_flag(
                    "axis_multiplier_not_applied",
                    f"The inherited title of panel {source_panel.panel_id} has a scale multiplier. Values are reported as printed on the ticks and were not rescaled.",
                    scope="axis",
                    multiplier=axis.multiplier,
                    source=axis.multiplier_source,
                    inherited_from=source_panel.panel_id,
                    factor=axis.multiplier_factor,
                    value_factor=axis.multiplier_value_factor,
                    meaning=axis.multiplier_meaning,
                ))
            axis.flags = [f for f in axis.flags if f.code != "axis_title_unreadable"]
            axis.flags.append(make_flag("axis_title_inherited", f"Title inherited from panel {source_panel.panel_id}, which shares this axis.", scope="axis", source_panel=source_panel.panel_id))
            if axis.unit is None and not any(f.code == "axis_unit_missing" for f in axis.flags):
                axis.flags.append(make_flag("axis_unit_missing", scope="axis"))


def _share_calibrations(panels: list[Panel], ctx: _Context) -> None:
    """Give axes with no labels of their own the calibration of an aligned axis in another panel."""
    cfg = ctx.cfg
    for panel in panels:
        if panel.inset_of is not None:
            continue  # insets are drawn alike but show their own windows, so nothing here supports sharing
        for axis in panel.axes:
            if axis.role != "primary" or axis.calibration is not None or any(t.value is not None for t in axis.ticks):
                continue
            source = _aligned_axis(axis, panels, panel, ctx)
            if source is None:
                continue
            source_panel, source_axis = source
            support = _tick_support(axis, source_axis, 2.0 * cfg.tick_both_tolerance_px)
            calibration = _shared_calibration(source_axis, source_panel.panel_id)
            axis.calibration = calibration
            axis.limits = (float(calibration.px_to_value(axis.line_start)), float(calibration.px_to_value(axis.line_end)))
            axis.labelled_range = source_axis.labelled_range
            for tick in axis.ticks:
                tick.used_in_fit = False
            code = "x_axis_uncalibrated" if axis.orientation == "x" else "y_axis_uncalibrated"
            axis.flags = [f for f in axis.flags if f.code not in (code, "printed_scale_unrecovered")]
            axis.flags.append(make_flag(
                "shared_axis_calibration",
                f"No labels of its own: the scale comes from the aligned axis of panel {source_panel.panel_id}; tick support {support if support is None else round(support, 2)}.",
                scope="axis",
                source_panel=source_panel.panel_id,
                tick_support=support,
            ))
            if support is None or support < cfg.shared_tick_match_fraction:
                axis.flags.append(make_flag("shared_axes_unverified", scope="axis", tick_support=support))
            _carry_calibration_flags(axis, source_axis, source_panel.panel_id)


# Flags of an axis that question its calibration itself (how its printed numbers were read, which
# ticks the fit rests on, the scale it chose, or a printed scale factor that applies to its labels).
# An axis that copies that calibration (``_share_calibrations``) reports values that rest on the
# same numbers, so these flags are carried to it, naming the source panel; the copy then goes to
# review exactly when the source does for its calibration. Info-level codes among them are carried
# for provenance only (they describe how the copied scale was obtained) and never count for review.
_CALIBRATION_DOUBT_CODES = frozenset({
    "log_calibration_single_label",  # one label plus the minor-tick lattice fix the whole scale
    "log_scale_from_minor_ticks",  # info: the log scale was chosen from the tick pattern
    "calibration_few_ticks",  # two labels, so the residual shows nothing
    "calibration_residual_high",
    "scale_ambiguous",  # linear and log fit equally well
    "label_center_calibration",  # label centres stand in for tick positions
    "labels_off_ticks",
    "tick_labels_rounded",  # only some of the printed labels were used
    "tick_label_low_confidence",  # these four count for review below StageConfig.trusted_fit_min_ticks;
    "tick_label_outliers_rejected",  # the copy keeps n_ticks_used, so it is judged as the source is
    "tick_label_decimal_inferred",
    "tick_label_alternative_used",
    "tick_label_power_of_ten_suspected",
    "tick_label_reading_ambiguous",
    "tick_label_reading_chosen",  # info: which of two readings of the labels was kept
    "axis_multiplier_not_applied",  # a printed factor may scale the copied labels' values
    "axis_multiplier_suspected",
    "axis_title_partly_unread",  # a factor printed in the unread rest of the title would be missing
    "cropped_axis",  # labels cut by the figure edge may have been misread
})
# Not carried, because they say nothing about the copied numbers: titles and units of the source
# (axis_title_unreadable, axis_unit_missing, axis_title_inherited), the drawing of the source line
# (axis_out_of_true, broken_axis: the source is one piece of a repeated axis row, which describes
# the row and is read by the classifier as a fact about the axis it sits on), and the source's own
# sharing flags. Codes that only occur on an axis without a calibration cannot reach a copy.


def _carry_calibration_flags(axis: Axis, source_axis: Axis, source_id: str) -> None:
    """Give an axis that copied a calibration the flags that question that calibration on its source."""
    for flag in source_axis.flags:
        if flag.code not in _CALIBRATION_DOUBT_CODES:
            continue
        if any(
            own.code == flag.code and source_id in (own.details.get("source_panel"), own.details.get("inherited_from"))
            for own in axis.flags
        ):
            continue  # already said for this source (a title multiplier inherited with the title)
        what = (flag.message or FLAG_DEFINITIONS[flag.code][1]).rstrip(".")
        details = {k: v for k, v in flag.details.items() if k not in ("source_panel", "carried_from_source", "code", "message", "scope")}
        axis.flags.append(make_flag(
            flag.code,
            f"Carried from the {source_axis.orientation} axis of panel {source_id}, whose calibration this axis copies: {what}.",
            scope="axis",
            source_panel=source_id,
            carried_from_source=True,
            **details,
        ))


def _complete_broken_rows(panels: list[Panel], ctx: _Context) -> None:
    """Panels cut from one repeated axis share the y range and y axis of the first piece."""
    th = ctx.text_h
    for panel in panels:
        if panel.axis("y") is not None:
            continue
        x_axis = panel.axis("x")
        if x_axis is None:
            continue
        mates = [
            p for p in panels
            if p is not panel and p.axis("y") is not None and p.axis("x") is not None and abs(p.axis("x").line_pos - x_axis.line_pos) <= 1.5 * th
        ]
        if not mates:
            continue
        mate = min(mates, key=lambda p: abs(p.plot_rect[0] - panel.plot_rect[0]))
        x0, _, x1, y1 = panel.plot_rect
        panel.plot_rect = (x0, mate.plot_rect[1], x1, y1)
        y_axis = _shared_copy(mate.axis("y"), mate.panel_id)
        panel.axes.append(y_axis)
        panel.flags = [f for f in panel.flags if f.code != "axis_y_missing"]
        panel.bbox = (min(panel.bbox[0], x0), min(panel.bbox[1], panel.plot_rect[1]), panel.bbox[2], panel.bbox[3])


def _shared_calibration(source_axis: Axis, source_id: str) -> Any:
    """The calibration of another panel's axis, marked as copied: it was not fitted on this axis's ticks."""
    calibration = source_axis.calibration
    note = (
        f"copied from the {source_axis.orientation} axis of panel {source_id} (method there: {calibration.method}); "
        "not fitted on this axis's own ticks"
    )
    return replace(calibration, method=f"shared:{source_id}", notes="; ".join(n for n in (calibration.notes, note) if n))


def _shared_copy(axis: Axis, source_id: str) -> Axis:
    """A copy of an axis marked as shared from another panel."""
    copied = replace(
        axis,
        ticks=[replace(t) for t in axis.ticks],
        flags=[f for f in axis.flags if f.code != "y_axis_uncalibrated"],
    )
    if copied.calibration is not None:
        copied.calibration = _shared_calibration(axis, source_id)
    else:
        copied.flags.append(make_flag("y_axis_uncalibrated", scope="axis"))
    copied.flags.append(make_flag("shared_axis_calibration", scope="axis", source_panel=source_id))
    return copied


def _mark_insets_and_layout(panels: list[Panel], ctx: _Context) -> None:
    """Set inset relations and the multi-panel flags."""
    for panel in panels:
        x0, y0, x1, y1 = panel.plot_rect
        for other in panels:
            if other is panel:
                continue
            ox0, oy0, ox1, oy1 = other.plot_rect
            area = (x1 - x0) * (y1 - y0)
            other_area = (ox1 - ox0) * (oy1 - oy0)
            if area < other_area and x0 >= ox0 - ctx.text_h and x1 <= ox1 + ctx.text_h and y0 >= oy0 - ctx.text_h and y1 <= oy1 + ctx.text_h:
                panel.inset_of = other.panel_id
                other.flags.append(make_flag("inset_present", scope="panel", inset=panel.panel_id))
                break
    if len([p for p in panels if p.inset_of is None]) > 1:
        for panel in panels:
            if panel.inset_of is None:
                panel.flags.append(make_flag("multi_panel", scope="panel"))


def has_axis_structure(raster: FigureRaster, cfg: Optional[AxisConfig] = None) -> bool:
    """Cheap test that needs no text: could this figure hold a plot axis?

    True when a long horizontal line carries tick marks or meets a vertical line at a
    corner, the two shapes that panel assembly builds on. A figure failing this test
    is not sent to OCR. The only panel it could still hold is a tick-less, cornerless
    line recognised purely by its printed labels.
    """
    cfg = cfg or AxisConfig()
    dark = _darkness(raster.rgb)
    ctx = _Context(
        raster=raster,
        dark=dark,
        mask=_ink_mask(dark, cfg),
        soft_mask=dark >= max(cfg.soft_ink_min_threshold, cfg.soft_ink_fraction * _ink_threshold(dark, cfg)),
        text_h=_estimate_text_height((), raster, cfg),
        tokens=[],
        ocr=None,
        cfg=cfg,
        ocr_budget=0,
    )
    hs = _find_segments(ctx, "h")
    for seg in hs:
        _scan_strokes(seg, ctx)
    if any(_has_tick_evidence(seg, cfg) for seg in hs):
        return True
    return bool(_corners(hs, _find_segments(ctx, "v"), ctx))


def detect_panels(
    raster: FigureRaster,
    tokens: Sequence[TextToken],
    cfg: Optional[AxisConfig] = None,
    ocr: Any = None,
) -> list[Panel]:
    """Find the plot panels of a figure; an empty list means no plot axes were found."""
    cfg = cfg or AxisConfig()
    text_h = _estimate_text_height(tokens, raster, cfg)
    dark = _darkness(raster.rgb)
    mask = _ink_mask(dark, cfg)
    soft = dark >= max(cfg.soft_ink_min_threshold, cfg.soft_ink_fraction * _ink_threshold(dark, cfg))
    ctx = _Context(
        raster=raster,
        dark=dark,
        mask=mask,
        soft_mask=soft,
        text_h=text_h,
        tokens=_prepare_tokens(tokens, text_h),
        ocr=ocr,
        cfg=cfg,
        ocr_budget=cfg.targeted_max_per_figure,
        title_budget=cfg.title_max_ocr_per_figure,
    )
    hs = _find_segments(ctx, "h")
    vs = _find_segments(ctx, "v")
    for seg in [*hs, *vs]:
        _scan_strokes(seg, ctx)
    for seg in hs:
        _collect_labels(seg, hs, ctx)
    for seg in vs:
        _collect_labels(seg, vs, ctx)
    hs = _drop_overlapping_twins(hs, ctx)
    vs = _drop_overlapping_twins(vs, ctx)
    ctx.label_token_ids = {id(label.token) for seg in [*hs, *vs] for side in (-1, 1) for label in seg.labels[side]}
    vs = _split_at_junctions(vs, hs, ctx, need_labels=False)
    hs = _split_at_junctions(hs, vs, ctx, need_labels=True)
    drafts = _assemble(hs, vs, ctx)
    ctx.panel_rects = [_panel_rect(draft, ctx) for draft in drafts]
    _register_primary_labels(drafts, ctx)
    panels = [_annotate_panel(draft, ctx) for draft in drafts]
    panels = _reading_order(panels, text_h)
    _assign_printed_labels(panels, ctx)
    _assign_ids(panels, cfg)
    _complete_broken_rows(panels, ctx)
    _mark_insets_and_layout(panels, ctx)
    _inherit_titles(panels, ctx)
    _cross_check_decimals(panels, ctx)
    _share_calibrations(panels, ctx)
    logger.debug("detected %d panels from %d horizontal and %d vertical lines", len(panels), len(hs), len(vs))
    return panels
