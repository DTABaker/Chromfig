"""Tesseract wrapper: whole-figure sparse text, rotated text and targeted reads.

Tesseract runs locally through ``subprocess`` with TSV output; pytesseract is not
used. Every bounding box is returned in the coordinates of the image passed in,
following ``models.py``: integer coordinates are pixel centres, so a box around
columns ``a`` to ``b`` inclusive runs from ``a - 0.5`` to ``b + 0.5``.

``TextToken.rotation`` is the direction the text reads on screen, counter-clockwise
from left-to-right: 0 reads left to right, 90 bottom to top (a normal y-axis title,
found by rotating the image 90 degrees clockwise), 270 top to bottom.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
from PIL import Image
from scipy import ndimage

from .models import BBox, TextToken
from .textparse import parse_tick_label

logger = logging.getLogger(__name__)

ImageInput = Union[np.ndarray, Image.Image]

DIGIT_WHITELIST = "0123456789.,-"
_COMMON_INSTALL_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)
_CLOCKWISE_TURNS = {0: 0, 90: -1, 270: 1}  # numpy.rot90 ``k`` for a clockwise rotation
_EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


@dataclass
class OcrConfig:
    """Settings for ``OcrEngine``. Sizes in px refer to the image sent to Tesseract."""

    cmd: Optional[str] = None
    lang: str = "eng"
    # Folder holding the traineddata files, passed as --tessdata-dir when set (for example a
    # folder with the 'best' English model); None uses the installation's own models.
    tessdata_dir: Optional[str] = None
    timeout_s: float = 60.0
    dpi: int = 300  # stated to Tesseract, because arrays carry no resolution
    # Automatic scaling: glyph height from connected components.
    target_text_height_px: float = 35.0
    fallback_scale: float = 2.0
    min_scale: float = 0.5
    max_scale: float = 4.0
    max_side_px: int = 16000
    min_glyph_height_px: int = 5
    min_glyph_aspect: float = 1.25  # height / width of digit-shaped components
    max_glyph_aspect: float = 4.5
    pad_px: int = 20
    # Whole-figure reading. Each upright pass is (image variant, factor on the automatic scale,
    # page segmentation mode); the PSM 6 pass finds isolated single-digit tick labels.
    upright_passes: tuple[tuple[str, float, int], ...] = (
        ("raw", 1.5, 11),
        ("no_large", 1.0, 11),
        ("no_large_binary", 1.0, 11),
        ("no_large", 1.5, 6),
    )
    rotated_psm: int = 11
    large_component_factor: float = 6.0  # components longer than this many text heights are not text
    large_component_margin_px: int = 2
    figure_min_conf: float = 30.0
    min_token_size_factor: float = 0.45  # of the text height, across the reading direction
    nms_overlap: float = 0.5  # intersection over the smaller box
    upright_number_bonus: float = 1.5  # an upright number outranks sideways garbage on the same ink
    # Rotated text.
    rotated_min_word_conf: float = 30.0
    rotated_min_line_conf: float = 60.0
    rotated_min_line_chars: int = 3
    rotated_aspect: float = 1.2  # line height / width required in the input image
    rotated_long_chars: int = 6
    rotated_long_conf: float = 85.0  # also protects a confident word from the repetition test
    rotated_repeat_min_chars: int = 3
    rotated_repeat_max_distinct: int = 2
    # Targeted number reads.
    digit_whitelist: str = DIGIT_WHITELIST
    number_scale_factors: tuple[float, ...] = (1.0, 1.5)
    number_accept_conf: float = 90.0  # stop trying variants once two agree at this confidence
    number_min_conf: float = 30.0  # below this a read is forced by the whitelist, not seen
    # Raised exponents, as fractions of the height of the base digits.
    exponent_max_height: float = 0.8
    exponent_min_raise: float = 0.25  # how far the exponent's bottom sits above the base line
    exponent_min_size: float = 0.15  # smaller specks are ignored
    exponent_minus_max_aspect: float = 0.4  # height / width of a minus sign in the exponent
    exponent_psms: tuple[int, ...] = (8, 10)  # a lone small digit reads best as a word or character
    cache_max_entries: int = 20000
    # Decimal separators found from the image of a number when OCR dropped them.
    # Heights and widths are fractions of the digit height of the label.
    separator_min_darkness: float = 60.0  # below this contrast the crop holds no readable ink
    separator_otsu_floor: float = 0.45  # of the strongest ink, for the lowest threshold tried
    separator_ink_levels: tuple[float, ...] = (0.55, 0.65, 0.75, 0.85)  # further thresholds, to separate touching glyphs
    separator_digit_min_height: float = 0.6  # of the tallest component: taller components are digits
    separator_min_digit_height_px: int = 6
    separator_max_height: float = 0.5  # a separator is a small mark
    separator_max_width: float = 0.55
    separator_max_rise: float = 0.2  # the bottom of a point sits at most this far above the digit baseline
    separator_top_rise: float = 0.45  # its top stays at most this far above the baseline
    separator_max_drop: float = 0.45  # a comma tail reaches at most this far below the baseline
    separator_min_ink_area: float = 0.008  # ink pixels, of the digit height squared
    separator_min_ink_px: int = 2


@dataclass(frozen=True)
class _Transform:
    """Maps a box from the image sent to Tesseract back to the input image."""

    width: int
    height: int
    rotate: int
    scale_x: float
    scale_y: float
    pad: int

    def to_input(self, left: float, top: float, width: float, height: float) -> BBox:
        """Convert a Tesseract box (pixel edges) to input-image pixel-centre coordinates."""
        x0 = (left - self.pad) / self.scale_x
        x1 = (left + width - self.pad) / self.scale_x
        y0 = (top - self.pad) / self.scale_y
        y1 = (top + height - self.pad) / self.scale_y
        if self.rotate == 90:
            x0, y0, x1, y1 = y0, self.height - x1, y1, self.height - x0
        elif self.rotate == 270:
            x0, y0, x1, y1 = self.width - y1, x0, self.width - y0, x1
        return (
            float(np.clip(x0, 0, self.width)) - 0.5,
            float(np.clip(y0, 0, self.height)) - 0.5,
            float(np.clip(x1, 0, self.width)) - 0.5,
            float(np.clip(y1, 0, self.height)) - 0.5,
        )


@dataclass(frozen=True)
class _Word:
    """A recognised word with the identity of its Tesseract line."""

    token: TextToken
    line: tuple[str, str, str]


def _to_gray(image: ImageInput) -> np.ndarray:
    """Return a uint8 grayscale array in which coloured text stays dark.

    The darkest channel is used instead of luma: on real figures it reads more tick
    labels, because thin coloured strokes and JPEG-tinted text keep their contrast.
    """
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGBA") if "A" in image.getbands() else image.convert("RGB"))
    array = np.asarray(image)
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    elif array.dtype != np.uint8:
        scale = 255.0 if array.size and np.nanmax(array) <= 1.0 else 1.0
        array = np.clip(np.nan_to_num(array.astype(float)) * scale, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[2] == 4:
        alpha = array[..., 3:4].astype(float) / 255.0
        array = (array[..., :3].astype(float) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 3:
        return array.min(axis=2)
    raise ValueError(f"unsupported image shape {array.shape}")


def otsu_threshold(gray: np.ndarray) -> int:
    """Return the Otsu threshold of a uint8 image; values below it are ink."""
    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    total = histogram.sum()
    cumulative = np.cumsum(histogram)
    cumulative_mean = np.cumsum(histogram * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (cumulative_mean[-1] * cumulative - total * cumulative_mean) ** 2 / (cumulative * (total - cumulative))
    return int(np.nanargmax(np.nan_to_num(between))) + 1


def _binarized(gray: np.ndarray) -> np.ndarray:
    """Return a two-level Otsu version of a grayscale image."""
    return np.where(gray < otsu_threshold(gray), 0, 255).astype(np.uint8)


def estimate_text_height(gray: np.ndarray, cfg: Optional[OcrConfig] = None) -> Optional[float]:
    """Return the median height of digit-shaped ink components, or None if there are none."""
    cfg = cfg or OcrConfig()
    if gray.size == 0 or gray.min() == gray.max():
        return None
    labels, count = ndimage.label(gray < otsu_threshold(gray), structure=_EIGHT_CONNECTED)
    if count == 0:
        return None
    boxes = ndimage.find_objects(labels)
    heights = np.array([b[0].stop - b[0].start for b in boxes], dtype=float)
    widths = np.array([b[1].stop - b[1].start for b in boxes], dtype=float)
    aspect = heights / widths
    digit_like = (heights >= cfg.min_glyph_height_px) & (aspect >= cfg.min_glyph_aspect) & (aspect <= cfg.max_glyph_aspect)
    return float(np.median(heights[digit_like])) if digit_like.any() else None


def _without_large_components(gray: np.ndarray, text_height: float, cfg: OcrConfig) -> np.ndarray:
    """Blank connected ink much longer than a glyph: axes with their ticks, curves and frames."""
    labels, count = ndimage.label(gray < otsu_threshold(gray), structure=_EIGHT_CONNECTED)
    limit = cfg.large_component_factor * text_height
    large = [
        index
        for index, box in enumerate(ndimage.find_objects(labels), start=1)
        if max(box[0].stop - box[0].start, box[1].stop - box[1].start) > limit
    ]
    if count == 0 or not large:
        return gray
    mask = ndimage.binary_dilation(np.isin(labels, large), structure=_EIGHT_CONNECTED, iterations=cfg.large_component_margin_px)
    cleaned = gray.copy()
    cleaned[mask] = int(np.median(gray))
    return cleaned


def parse_tsv(tsv: str) -> list[dict[str, object]]:
    """Parse Tesseract TSV into word records, skipping layout rows and malformed lines."""
    lines = tsv.split("\n")
    columns = {name: i for i, name in enumerate(lines[0].rstrip("\r").split("\t"))}
    required = ("level", "block_num", "par_num", "line_num", "left", "top", "width", "height", "conf", "text")
    if any(name not in columns for name in required):
        return []
    words: list[dict[str, object]] = []
    for line in lines[1:]:
        fields = line.rstrip("\r").split("\t", len(columns) - 1)
        if len(fields) < len(columns) or fields[columns["level"]] != "5":
            continue
        text = fields[columns["text"]].strip()
        try:
            conf = float(fields[columns["conf"]])
            left, top, width, height = (int(fields[columns[k]]) for k in ("left", "top", "width", "height"))
        except ValueError:
            continue
        if text and conf >= 0 and width > 0 and height > 0:
            line_id = (fields[columns["block_num"]], fields[columns["par_num"]], fields[columns["line_num"]])
            words.append({"text": text, "conf": conf, "left": left, "top": top, "width": width, "height": height, "line": line_id})
    return words


def _token_key(token: TextToken) -> tuple[float, float, str, int]:
    return (token.bbox[1], token.bbox[0], token.text, token.rotation)


def _alnum_count(text: str) -> int:
    return sum(c.isalnum() for c in text)


def _overlap_of_smaller(a: BBox, b: BBox) -> float:
    """Return the intersection area as a fraction of the smaller box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / smaller if smaller > 0 else 0.0


def _is_repetitive(text: str, cfg: OcrConfig) -> bool:
    """Return True for strings like "WwW" or "aaa" that tick marks and hatching produce."""
    characters = [c.lower() for c in text if c.isalnum()]
    return len(characters) >= cfg.rotated_repeat_min_chars and len(set(characters)) <= cfg.rotated_repeat_max_distinct


def _rank_score(token: TextToken, cfg: OcrConfig) -> float:
    """Score a token for non-maximum suppression: confident, longer words rank higher."""
    score = token.conf * float(np.sqrt(max(_alnum_count(token.text), 1)))
    if token.rotation == 0 and parse_tick_label(token.text) is not None:
        score *= cfg.upright_number_bonus
    return score


def _non_max_suppression(tokens: Iterable[TextToken], cfg: OcrConfig) -> list[TextToken]:
    """Keep the best-ranked token of each group of tokens overlapping on the same ink."""
    ranked = sorted(tokens, key=lambda t: (-_rank_score(t, cfg), *_token_key(t)))
    kept: list[TextToken] = []
    for token in ranked:
        if all(_overlap_of_smaller(token.bbox, other.bbox) <= cfg.nms_overlap for other in kept):
            kept.append(token)
    return sorted(kept, key=_token_key)


@dataclass(frozen=True)
class SeparatorEvidence:
    """What the image of a number says about a decimal separator between its digits."""

    known: bool  # False when the digits could not be segmented; the absence of a mark then proves nothing
    places: Optional[int]  # decimal places implied by a mark found between digits, None when no mark is seen


_NO_SEPARATOR_EVIDENCE = SeparatorEvidence(False, None)


def separator_evidence(image: ImageInput, n_digits: int, cfg: Optional[OcrConfig] = None) -> SeparatorEvidence:
    """Look for a small baseline mark between the digit glyphs of a number crop.

    Works on the ink itself, not on OCR, because OCR drops a point or comma that is
    blurred into its neighbours at confidence 90 or more. ``n_digits`` is the number of
    digits the OCR text holds: the crop is thresholded at increasing levels until exactly
    that many digit-sized components stand apart, so that glyphs touching at the base
    threshold still separate. Any small mark that sits on the baseline between two digits
    counts as a separator. Evidence is reported only when the digits could be segmented.
    """
    cfg = cfg or OcrConfig()
    if n_digits < 2:
        return _NO_SEPARATOR_EVIDENCE
    gray = _to_gray(image)
    if gray.size == 0:
        return _NO_SEPARATOR_EVIDENCE
    background = np.bincount(gray.ravel(), minlength=256).argmax()
    darkness = np.clip(background.astype(float) - gray.astype(float), 0.0, 255.0)
    if darkness.max() < cfg.separator_min_darkness:
        return _NO_SEPARATOR_EVIDENCE
    base = max(float(otsu_threshold(darkness.astype(np.uint8))), cfg.separator_otsu_floor * float(darkness.max()))
    strength = float(np.percentile(darkness[darkness >= base], 90))
    levels = [base] + [level * strength for level in cfg.separator_ink_levels if level * strength > base]
    segmented = False
    for level in levels:
        labels, count = ndimage.label(darkness >= level, structure=_EIGHT_CONNECTED)
        if count == 0:
            continue
        boxes = ndimage.find_objects(labels)
        heights = np.array([b[0].stop - b[0].start for b in boxes])
        tallest = int(heights.max())
        if tallest < cfg.separator_min_digit_height_px:
            continue
        tall = [i for i, height in enumerate(heights) if height >= cfg.separator_digit_min_height * tallest]
        if len(tall) != n_digits:
            continue
        digits = sorted((boxes[i] for i in tall), key=lambda b: b[1].start)
        if any(digits[k + 1][1].start <= digits[k][1].stop - 1 for k in range(n_digits - 1)):
            continue  # digits overlap in columns, so a gap cannot be measured here
        segmented = True
        digit_height = float(np.median([b[0].stop - b[0].start for b in digits]))
        baseline = float(np.median([b[0].stop - 1 for b in digits]))
        marks: list[tuple[int, int]] = []
        for index, box in enumerate(boxes):
            if index in tall:
                continue
            found = _separator_gap(labels, index, box, digits, digit_height, baseline, cfg)
            if found is not None:
                marks.append(found)
        if marks:
            left = max(marks, key=lambda mark: mark[1])[0]
            return SeparatorEvidence(True, n_digits - 1 - left)
        return SeparatorEvidence(True, None)
    return SeparatorEvidence(segmented, None)


def _separator_gap(
    labels: np.ndarray,
    index: int,
    box: tuple[slice, slice],
    digits: list[tuple[slice, slice]],
    digit_height: float,
    baseline: float,
    cfg: OcrConfig,
) -> Optional[tuple[int, int]]:
    """Return (index of the digit left of the mark, ink area) when a component is a separator."""
    height, width = box[0].stop - box[0].start, box[1].stop - box[1].start
    top, bottom = box[0].start, box[0].stop - 1
    left, right = box[1].start, box[1].stop - 1
    if height > cfg.separator_max_height * digit_height or width > cfg.separator_max_width * digit_height:
        return None
    if bottom < baseline - cfg.separator_max_rise * digit_height or top < baseline - cfg.separator_top_rise * digit_height:
        return None
    if bottom > baseline + cfg.separator_max_drop * digit_height:
        return None
    ink = int(np.count_nonzero(labels[box] == index + 1))
    if ink < max(cfg.separator_min_ink_px, cfg.separator_min_ink_area * digit_height * digit_height):
        return None
    for k in range(len(digits) - 1):
        if digits[k][1].stop - 1 <= left + 1 and right - 1 <= digits[k + 1][1].start:
            return k, ink
    return None


def _creation_flags() -> int:
    """Keep Windows from opening a console window for each Tesseract call."""
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


TEMP_PREFIX = "chromfig_ocr_"
# A Tesseract temp folder lives for one call, which is stopped after OcrConfig.timeout_s (60 s by
# default). A folder older than this many call limits (and at least an hour) belongs to no running
# call: it was left by a worker that was killed or interrupted before it could clean up.
STALE_TEMP_TIMEOUTS = 10.0
STALE_TEMP_MIN_AGE_S = 3600.0
_stale_cleanup_done = False


def clean_stale_temp_dirs(max_age_s: float, root: Optional[Union[str, Path]] = None) -> int:
    """Remove ``chromfig_ocr_*`` folders older than ``max_age_s`` under ``root`` (the system temp folder).

    Returns how many were removed. Folders that cannot be removed (in use) are left alone.
    """
    base = Path(root) if root is not None else Path(tempfile.gettempdir())
    now = time.time()
    removed = 0
    try:
        entries = sorted(base.glob(TEMP_PREFIX + "*"))
    except OSError:
        return 0
    for entry in entries:
        try:
            if not entry.is_dir() or now - entry.stat().st_mtime < max_age_s:
                continue
        except OSError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        if not entry.exists():
            removed += 1
    if removed:
        logger.info("removed %d leftover Tesseract temp folder(s) from %s", removed, base)
    return removed


class _KillOnCloseJob:
    """A Windows Job Object that kills its processes when the last handle to it closes.

    Each Tesseract child is assigned to the job of the process that started it. When that
    process ends in any way, including TerminateProcess from the pipeline's watchdog or
    Ctrl+C, Windows closes the handle and kills the Tesseract child with it, which a plain
    subprocess call does not (Windows does not end children with their parent). On other
    platforms nothing is done; an orphaned child there finishes its one image and exits.
    """

    _KILL_ON_JOB_CLOSE = 0x2000
    _EXTENDED_LIMIT_INFORMATION = 9

    def __init__(self) -> None:
        self.handle = None
        self._kernel32 = None
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            class _Basic(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _Io(ctypes.Structure):
                _fields_ = [(name, ctypes.c_uint64) for name in ("r_ops", "w_ops", "o_ops", "r_bytes", "w_bytes", "o_bytes")]

            class _Extended(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _Basic),
                    ("IoInfo", _Io),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _Extended()
            info.BasicLimitInformation.LimitFlags = self._KILL_ON_JOB_CLOSE
            if not kernel32.SetInformationJobObject(handle, self._EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)):
                kernel32.CloseHandle(handle)
                return
            self._kernel32 = kernel32
            self.handle = handle  # deliberately kept open for the life of this process
        except (OSError, AttributeError, ImportError, ValueError) as error:
            logger.debug("no job object for Tesseract children: %s", error)

    def assign(self, process: subprocess.Popen) -> bool:
        """Put a started child into the job; False when that is not possible."""
        process_handle = getattr(process, "_handle", None)
        if self.handle is None or process_handle is None:
            return False
        return bool(self._kernel32.AssignProcessToJobObject(self.handle, int(process_handle)))


_job: Optional[_KillOnCloseJob] = None


def _child_job() -> _KillOnCloseJob:
    global _job
    if _job is None:
        _job = _KillOnCloseJob()
    return _job


def run_child(command: list[str], timeout_s: float, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    """``subprocess.run(command, capture_output=True, timeout=timeout_s)`` with the child tied to this process.

    On Windows the child joins a kill-on-close job (``_KillOnCloseJob``), so it does not
    outlive a worker that is terminated. Raises ``subprocess.TimeoutExpired`` (after
    killing the child) and ``OSError`` as ``subprocess.run`` does.
    """
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, creationflags=_creation_flags())
    _child_job().assign(process)
    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
    except BaseException:
        process.kill()
        process.communicate()
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _absolute(candidate: str) -> Optional[str]:
    """The absolute path a command name or path resolves to, or None."""
    resolved = shutil.which(candidate)
    return str(Path(resolved).resolve()) if resolved else None


class OcrEngine:
    """Runs Tesseract and caches results by image content for the life of the engine.

    ``available`` is False when no working binary is found, and every read then
    returns an empty result. ``runs`` and ``failures`` count Tesseract invocations
    and those that timed out or errored; a failed read returns an empty result.

    ``path`` is the absolute path of the binary in use. When ``cfg.cmd`` names a binary
    explicitly, or (without ``cfg.cmd``) the environment variable ``TESSERACT_CMD`` does,
    only that binary is tried: if it cannot run, the engine is unavailable and ``cmd_error``
    says why. It never falls back to another Tesseract, which could be a different version
    from the one asked for.
    """

    def __init__(self, cfg: Optional[OcrConfig] = None) -> None:
        global _stale_cleanup_done
        self.cfg = cfg or OcrConfig()
        self.cmd: Optional[str] = None
        self.path: Optional[str] = None
        self.version: Optional[str] = None
        self.cmd_error: Optional[str] = None
        self.runs = 0
        self.failures = 0
        self._cache: dict[tuple, tuple[_Word, ...]] = {}
        if not _stale_cleanup_done:  # once per process
            _stale_cleanup_done = True
            clean_stale_temp_dirs(max(STALE_TEMP_MIN_AGE_S, STALE_TEMP_TIMEOUTS * self.cfg.timeout_s))
        self._locate_binary()

    @property
    def available(self) -> bool:
        return self.cmd is not None

    def _locate_binary(self) -> None:
        """Use cfg.cmd when it is set, else TESSERACT_CMD when it is set (and nothing else in
        either case); otherwise the first working binary on PATH or in the usual install dirs."""
        explicit = [(self.cfg.cmd, "given explicitly")]
        explicit.append((os.environ.get("TESSERACT_CMD", "").strip(), "named by the TESSERACT_CMD environment variable"))
        for cmd, source in explicit:
            if not cmd:
                continue
            version = self._probe(cmd)
            if version is not None:
                self.cmd, self.version, self.path = cmd, version, _absolute(cmd)
                return
            self.cmd_error = f"the Tesseract binary {source} cannot be run: {cmd}"
            logger.error("%s; OCR is unavailable (no other Tesseract is used in its place)", self.cmd_error)
            return
        candidates = [shutil.which("tesseract"), *_COMMON_INSTALL_PATHS]
        for candidate in candidates:
            if not candidate:
                continue
            version = self._probe(candidate)
            if version is not None:
                self.cmd, self.version, self.path = candidate, version, _absolute(candidate)
                return
            logger.warning("Tesseract candidate is not usable: %s", candidate)
        logger.warning("Tesseract was not found; OCR is unavailable")

    def _probe(self, candidate: str) -> Optional[str]:
        """Return the version line of a Tesseract binary, or None if it cannot run."""
        resolved = shutil.which(candidate)
        if resolved is None:
            return None
        try:
            done = run_child([resolved, "--version"], self.cfg.timeout_s)
        except (OSError, subprocess.SubprocessError):
            return None
        if done.returncode != 0:
            return None
        output = (done.stdout or done.stderr).decode("utf-8", "replace").strip()
        return output.splitlines()[0] if output else ""

    def _run_tesseract(self, gray: np.ndarray, psm: int, whitelist: Optional[str]) -> Optional[str]:
        """Run Tesseract on one image in a private temporary directory; return TSV or None."""
        self.runs += 1
        with tempfile.TemporaryDirectory(prefix=TEMP_PREFIX) as tmp:
            source, base = Path(tmp) / "in.png", Path(tmp) / "out"
            Image.fromarray(gray).save(source, compress_level=1)
            command = [
                str(self.cmd), str(source), str(base),
                "--psm", str(psm), "-l", self.cfg.lang, "--dpi", str(self.cfg.dpi),
                "-c", "tessedit_create_tsv=1",
            ]
            if self.cfg.tessdata_dir:
                command[3:3] = ["--tessdata-dir", str(self.cfg.tessdata_dir)]
            if whitelist:
                command += ["-c", f"tessedit_char_whitelist={whitelist}"]
            environment = dict(os.environ, OMP_THREAD_LIMIT="1")
            try:
                done = run_child(command, self.cfg.timeout_s, environment)
            except subprocess.TimeoutExpired:
                logger.warning("Tesseract timed out after %.0f s on a %s image", self.cfg.timeout_s, gray.shape)
                self.failures += 1
                return None
            except OSError as error:
                logger.warning("Tesseract could not be run: %s", error)
                self.failures += 1
                return None
            output = base.with_suffix(".tsv")
            if done.returncode != 0 or not output.is_file():
                logger.warning("Tesseract failed (exit %s): %s", done.returncode, done.stderr.decode("utf-8", "replace")[:300])
                self.failures += 1
                return None
            return output.read_bytes().decode("utf-8", "replace")

    def _auto_scale(self, gray: np.ndarray) -> float:
        """Choose a scale that brings digit height near the target, or the fixed fallback."""
        height = estimate_text_height(gray, self.cfg)
        if height is None:
            return self.cfg.fallback_scale
        return float(np.clip(self.cfg.target_text_height_px / height, self.cfg.min_scale, self.cfg.max_scale))

    def _prepare(self, gray: np.ndarray, scale: Optional[float], rotate: int) -> tuple[np.ndarray, _Transform]:
        """Rotate, rescale and pad an image for Tesseract, and record the inverse mapping."""
        turned = np.rot90(gray, k=_CLOCKWISE_TURNS[rotate])
        turned_height, turned_width = turned.shape
        chosen = self._auto_scale(turned) if scale is None else float(scale)
        chosen = min(chosen, self.cfg.max_side_px / max(turned_height, turned_width))
        new_size = (max(1, round(turned_width * chosen)), max(1, round(turned_height * chosen)))
        if new_size != (turned_width, turned_height):
            resized = np.asarray(Image.fromarray(turned).resize(new_size, Image.Resampling.LANCZOS))
        else:
            resized = turned
        border = np.concatenate([resized[0], resized[-1], resized[:, 0], resized[:, -1]])
        padded = np.pad(resized, self.cfg.pad_px, constant_values=int(np.median(border)))
        transform = _Transform(
            width=gray.shape[1],
            height=gray.shape[0],
            rotate=rotate,
            scale_x=new_size[0] / turned_width,
            scale_y=new_size[1] / turned_height,
            pad=self.cfg.pad_px,
        )
        return padded, transform

    def _read(
        self, image: ImageInput, psm: int, scale: Optional[float], whitelist: Optional[str], rotate: int
    ) -> tuple[_Word, ...]:
        """Return the words of one Tesseract pass, in Tesseract's reading order, using the cache."""
        if rotate not in _CLOCKWISE_TURNS:
            raise ValueError(f"rotate must be 0, 90 or 270, not {rotate}")
        if not self.available:
            return ()
        gray = _to_gray(image)
        if gray.size == 0:
            return ()
        digest = hashlib.blake2b(gray.tobytes(), digest_size=16).hexdigest()
        key = (digest, gray.shape, psm, scale, whitelist, rotate)
        if key in self._cache:
            return self._cache[key]
        prepared, transform = self._prepare(gray, scale, rotate)
        tsv = self._run_tesseract(prepared, psm, whitelist)
        if tsv is None:
            return ()
        result = tuple(
            _Word(
                token=TextToken(
                    text=str(record["text"]),
                    bbox=transform.to_input(record["left"], record["top"], record["width"], record["height"]),
                    conf=float(record["conf"]),
                    source="ocr",
                    rotation=rotate,
                ),
                line=record["line"],
            )
            for record in parse_tsv(tsv)
        )
        if len(self._cache) >= self.cfg.cache_max_entries:
            self._cache.clear()
        self._cache[key] = result
        return result

    def words(
        self,
        image: ImageInput,
        psm: int = 11,
        scale: Optional[float] = None,
        whitelist: Optional[str] = None,
        rotate: int = 0,
        min_conf: float = 0,
    ) -> list[TextToken]:
        """Read words from an image; boxes are in input-image coordinates, sorted top to bottom.

        ``rotate`` is the clockwise rotation applied before OCR (0, 90 or 270). With
        ``scale=None`` the image is scaled so that digit height is near the target.
        """
        found = self._read(image, psm, scale, whitelist, rotate)
        return sorted((replace(w.token) for w in found if w.token.conf >= min_conf), key=_token_key)

    def title_words(
        self, image: ImageInput, psm: int = 7, scale: Optional[float] = None, rotate: int = 0, min_conf: float = 0
    ) -> list[TextToken]:
        """Words of an axis-title strip (the ``textread.TextReader`` role); the same as ``words`` here."""
        return self.words(image, psm=psm, scale=scale, rotate=rotate, min_conf=min_conf)

    def read_line(
        self,
        image: ImageInput,
        whitelist: Optional[str] = None,
        psm: int = 7,
        scale: Optional[float] = None,
        rotate: int = 0,
    ) -> tuple[str, float]:
        """Read one line of text; return it with the character-weighted mean confidence.

        Words at confidence zero are discarded: Tesseract emits them for blank input
        and when a whitelist forces a character it cannot see.
        """
        found = [w for w in self._read(image, psm, scale, whitelist, rotate) if w.token.conf > 0]
        if not found:
            return "", 0.0
        confidence = np.average([w.token.conf for w in found], weights=[len(w.token.text) for w in found])
        return " ".join(w.token.text for w in found), float(confidence)

    def targeted_number(self, image: ImageInput, rotate: int = 0) -> tuple[str, float]:
        """Read one number from a small crop with several preprocessing variants.

        Returns the parse with the highest summed confidence over the variants, with
        the raw text and confidence of its best read, or ``("", 0.0)`` if nothing
        parses confidently. A power of ten with a raised exponent is read from its
        geometry and returned as ``"10^n"``, because reading it whole loses the exponent.
        """
        if not self.available:
            return "", 0.0
        gray = _to_gray(image)
        if gray.size == 0:
            return "", 0.0
        raised = self._read_raised_exponent(gray, rotate)
        if raised is not None:
            return raised
        readings: dict[float, list[tuple[float, str]]] = {}
        for variant, scale, whitelist in self._number_variants(gray, rotate):
            text, conf = self.read_line(variant, whitelist=whitelist, psm=7, scale=scale, rotate=rotate)
            parsed = parse_tick_label(text)
            if parsed is None:
                continue
            readings.setdefault(parsed.value, []).append((conf, text))
            if sum(c >= self.cfg.number_accept_conf for c, _ in readings[parsed.value]) >= 2:
                break
        if not readings:
            return "", 0.0
        best_value = max(sorted(readings), key=lambda value: sum(c for c, _ in readings[value]))
        conf, text = max(readings[best_value])
        return (text, conf) if conf >= self.cfg.number_min_conf else ("", 0.0)

    def _number_variants(self, gray: np.ndarray, rotate: int) -> list[tuple[np.ndarray, float, Optional[str]]]:
        """Return (image, scale, whitelist) reads to try on one number crop.

        The last read has no whitelist: forms with letters such as "10k" or "1E5"
        are otherwise forced into digits ("10", "15"), at a confidence near zero.
        """
        cfg = self.cfg
        base_scale = self._auto_scale(np.rot90(gray, k=_CLOCKWISE_TURNS[rotate]))
        binary = _binarized(gray)
        variants = [(image, base_scale * f, cfg.digit_whitelist) for f in cfg.number_scale_factors for image in (gray, binary)]
        return [*variants, (gray, base_scale, None)]

    def _read_raised_exponent(self, gray: np.ndarray, rotate: int) -> Optional[tuple[str, float]]:
        """Read a label like 10^5 from its geometry: a base "10" and a smaller, raised group."""
        cfg = self.cfg
        turned = np.rot90(gray, k=_CLOCKWISE_TURNS[rotate])
        labels, count = ndimage.label(turned < otsu_threshold(turned), structure=_EIGHT_CONNECTED)
        if count < 3:
            return None
        boxes = sorted((b[1].start, b[0].start, b[1].stop, b[0].stop) for b in ndimage.find_objects(labels))
        tallest = max(y1 - y0 for _, y0, _, y1 in boxes)
        marks = [b for b in boxes if max(b[2] - b[0], b[3] - b[1]) >= cfg.exponent_min_size * tallest]
        base = [b for b in marks if b[3] - b[1] >= cfg.exponent_max_height * tallest]
        raised = [b for b in marks if b not in base]
        if len(base) != 2 or not raised:
            return None
        base_bottom = max(b[3] for b in base)
        base_right = max(b[2] for b in base)
        if any(b[0] < base_right or b[3] > base_bottom - cfg.exponent_min_raise * tallest for b in raised):
            return None
        first = raised[0]
        negative = (
            len(raised) > 1
            and first[3] - first[1] <= cfg.exponent_minus_max_aspect * (first[2] - first[0])
            and first[2] <= raised[1][0]
        )
        digits = raised[1:] if negative else raised
        base_crop = turned[min(b[1] for b in base) : base_bottom, min(b[0] for b in base) : base_right]
        digit_crop = turned[min(b[1] for b in digits) : max(b[3] for b in digits), min(b[0] for b in digits) : max(b[2] for b in digits)]
        base_text, base_conf = self.read_line(base_crop, DIGIT_WHITELIST, 7, cfg.target_text_height_px / tallest)
        exponent, exponent_conf = self._read_small_digits(digit_crop)
        conf = min(base_conf, exponent_conf)
        if base_text != "10" or not exponent or conf < cfg.number_min_conf:
            return None
        return f"10^{'-' if negative else ''}{exponent}", conf

    def _read_small_digits(self, crop: np.ndarray) -> tuple[str, float]:
        """Read a small group of digits, voting over page modes and binarization."""
        cfg = self.cfg
        votes: dict[str, list[float]] = {}
        scale = float(np.clip(cfg.target_text_height_px / crop.shape[0], cfg.min_scale, cfg.max_scale))
        for image in (crop, _binarized(crop)):
            for psm in cfg.exponent_psms:
                text, conf = self.read_line(image, "0123456789", psm, scale)
                if text.isdigit():
                    votes.setdefault(text, []).append(conf)
        if not votes:
            return "", 0.0
        best = max(sorted(votes), key=lambda text: sum(votes[text]))
        return best, max(votes[best])

    def _keep_rotated(self, words: Iterable[_Word]) -> list[_Word]:
        """Drop rotated-pass words that are garbage from horizontal text or plot lines."""
        cfg = self.cfg
        lines: dict[tuple[str, str, str], list[_Word]] = {}
        for word in words:
            lines.setdefault(word.line, []).append(word)
        kept: list[_Word] = []
        for line in lines.values():
            boxes = np.array([w.token.bbox for w in line])
            width = boxes[:, 2].max() - boxes[:, 0].min()
            height = boxes[:, 3].max() - boxes[:, 1].min()
            n_chars = sum(_alnum_count(w.token.text) for w in line)
            mean_conf = float(np.average([w.token.conf for w in line], weights=[max(len(w.token.text), 1) for w in line]))
            line_is_rotated_text = (
                height >= cfg.rotated_aspect * width
                and n_chars >= cfg.rotated_min_line_chars
                and mean_conf >= cfg.rotated_min_line_conf
            )
            for word in line:
                strong = _alnum_count(word.token.text) >= cfg.rotated_long_chars and word.token.conf >= cfg.rotated_long_conf
                not_a_pattern = word.token.conf >= cfg.rotated_long_conf or not _is_repetitive(word.token.text, cfg)
                if strong or (line_is_rotated_text and word.token.conf >= cfg.rotated_min_word_conf and not_a_pattern):
                    kept.append(word)
        return kept

    def figure_tokens(self, rgb: ImageInput) -> list[TextToken]:
        """Read a whole figure: sparse upright passes and rotated passes, merged by overlap."""
        if not self.available:
            return []
        gray = _to_gray(rgb)
        if gray.size == 0:
            return []
        cfg = self.cfg
        text_height = estimate_text_height(gray, cfg)
        scale = self._auto_scale(gray)
        found: list[_Word] = []
        for variant, factor, psm in cfg.upright_passes:
            found += self._read(self._figure_variant(gray, variant, text_height), psm, scale * factor, None, 0)
        for rotate in (90, 270):
            found += self._keep_rotated(self._read(gray, cfg.rotated_psm, scale, None, rotate))
        tokens = [replace(w.token) for w in found if self._is_plausible(w.token, text_height)]
        return _non_max_suppression(tokens, cfg)

    def _figure_variant(self, gray: np.ndarray, variant: str, text_height: Optional[float]) -> np.ndarray:
        """Return the image for one upright pass: raw, or with long ink components removed."""
        if variant == "raw" or text_height is None:
            return gray
        cleaned = _without_large_components(gray, text_height, self.cfg)
        return _binarized(cleaned) if variant == "no_large_binary" else cleaned

    def _is_plausible(self, token: TextToken, text_height: Optional[float]) -> bool:
        """Reject low-confidence tokens, punctuation-only tokens and marks too small to be text."""
        if token.conf < self.cfg.figure_min_conf or _alnum_count(token.text) == 0:
            return False
        across_reading_direction = token.bbox[2] - token.bbox[0] if token.rotation else token.bbox[3] - token.bbox[1]
        return text_height is None or across_reading_direction >= self.cfg.min_token_size_factor * text_height
