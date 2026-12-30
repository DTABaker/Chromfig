"""RapidOCR (PP-OCR, ONNX Runtime) reader with chromfig's token conventions.

Written to be dropped into chromfig as ``src/chromfig/ocr_rapid.py``. It returns
``TextToken`` objects exactly as ``ocr.OcrEngine`` does:

- boxes are in the coordinates of the image passed in, with integer coordinates at
  pixel centres (a box around columns ``a`` to ``b`` inclusive runs from ``a - 0.5``
  to ``b + 0.5``);
- ``conf`` is on a 0-100 scale (RapidOCR's 0-1 score times 100);
- ``rotation`` is the direction the text reads: 0 left to right, 90 bottom to top
  (found by turning the image 90 degrees clockwise), 270 top to bottom;
- one token per word: RapidOCR detects lines, which are split into words with the
  recogniser's own word boxes.

RapidOCR's own angle classifier is not used (it only knows 0 and 180 degrees);
sideways text is read in explicit passes on images rotated here.

Only the models bundled in the ``rapidocr`` wheel are used. ``RapidOcrEngine``
refuses to run if RapidOCR tries to fetch a file (``allow_download=False``).

Box tightening (added at integration): the detector polygon is expanded on every side
(``unclip_ratio``), so RapidOCR boxes are about twice the ink height across the text
line. Token boxes are also used to mask ink before series extraction, so every token
box is shrunk to the ink inside it (``tighten_box``) before it leaves this module.

The reads take the same arguments as ``ocr.OcrEngine`` (``psm`` is accepted and
ignored), so that ``chromfig.textread`` can route any read to either engine.
"""

from __future__ import annotations

import hashlib
import logging
import unicodedata
from dataclasses import dataclass, replace
from typing import Iterable, Optional, Sequence, Union

import numpy as np
from PIL import Image

from scipy import ndimage

from .models import BBox, TextToken
from .ocr import _to_gray, estimate_text_height, OcrEngine
from .textparse import parse_tick_label

logger = logging.getLogger(__name__)

ImageInput = Union[np.ndarray, Image.Image]
_CLOCKWISE_TURNS = {0: 0, 90: -1, 270: 1}  # numpy.rot90 ``k`` for a clockwise rotation


@dataclass
class RapidOcrConfig:
    """Settings for ``RapidOcrEngine``; sizes in px refer to the input image unless stated."""

    # Upscaling: the image is scaled so that the median digit height (connected components,
    # as in ocr.estimate_text_height) is near this value; None disables scaling.
    target_text_height_px: Optional[float] = 30.0
    min_scale: float = 1.0  # never shrink: the detector loses small text first
    max_scale: float = 3.0
    max_side_px: int = 4000  # of the scaled image; RapidOCR's own limit is raised to match
    pad_px: int = 16  # background border added before detection, in scaled pixels
    # RapidOCR thresholds (0-1, its own scale).
    text_score: float = 0.5
    box_thresh: float = 0.5
    unclip_ratio: float = 1.6
    intra_op_threads: int = -1  # ONNX Runtime threads; -1 lets it choose
    # Token filters (conf on 0-100).
    min_conf: float = 50.0
    rotations: tuple[int, ...] = (90, 270)
    rotated_min_line_conf: float = 80.0
    rotated_min_line_chars: int = 2
    rotated_aspect: float = 1.2  # line height / width required in the input image
    strong_rotated_conf: float = 90.0  # a sideways line this confident (3+ characters) owns its ink
    upright_max_aspect: float = 1.5  # an upright line of 2+ characters taller than this is sideways text
    repeat_min_chars: int = 3
    repeat_max_distinct: int = 2
    marker_letters: str = "OoQ"  # a lone letter of these is how circle markers are read
    # Added after inspecting the development figures (post hoc): words that are mostly CJK ideographs
    # are markers or dashes read by the Chinese-English model, not text of these papers.
    drop_cjk_words: bool = True
    nms_overlap: float = 0.5  # intersection over the smaller box
    upright_number_bonus: float = 1.5
    # Recognition-only reads.
    rec_pad_frac: float = 0.25  # of the crop height, added on every side
    cache_max_entries: int = 20000
    allow_download: bool = False
    # Box tightening (integration): every token box is shrunk to the ink inside it. Ink is a pixel that
    # differs from the box's border median by more than max(min contrast, rel contrast * strongest ink),
    # grey levels on the darkest channel. Only components reaching the central band across the text line
    # (this fraction of the box size on each side of its middle) count as the token's ink, so a curve or
    # marker in the loose margin above or below the text does not keep the box loose.
    tighten_boxes: bool = True
    tighten_min_contrast: float = 40.0
    tighten_rel_contrast: float = 0.35
    tighten_band: float = 0.25
    tighten_margin_px: float = 1.0  # added on every side of the ink, then clipped to the original box


def _alnum_count(text: str) -> int:
    return sum(c.isalnum() for c in text)


def _is_symbol(c: str) -> bool:
    """Geometric shapes, arrows and other pictographs that markers are read as."""
    return unicodedata.category(c) in ("So", "Sm", "Sk") and c not in "+-<>=±×÷−^%°~"


def strip_symbols(text: str) -> str:
    """Remove marker-like symbols (e.g. '■', '●', '▲') from the ends of a word."""
    start, end = 0, len(text)
    while start < end and (_is_symbol(text[start]) or text[start].isspace()):
        start += 1
    while end > start and (_is_symbol(text[end - 1]) or text[end - 1].isspace()):
        end -= 1
    return text[start:end]


_CJK_PREFIXES = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "IDEOGRAPHIC")


def _cjk_count(text: str) -> int:
    """Characters of East Asian scripts. The bundled PP-OCR model is a Chinese-English model and reads
    square, diamond and dash markers as ideographs such as '日', '口', '一', '中'."""
    return sum(unicodedata.name(c, "").startswith(_CJK_PREFIXES) for c in text)


def is_cjk_marker(text: str) -> bool:
    """True when at least half of the letters and digits of a word are East Asian ideographs."""
    core = strip_symbols(text.strip())
    n = _alnum_count(core)
    return n > 0 and 2 * _cjk_count(core) >= n


def is_marker_text(text: str, marker_letters: str = "OoQ") -> bool:
    """True when a detection is a data marker rather than text: no letter or digit, or a lone 'O'."""
    core = strip_symbols(text.strip())
    if _alnum_count(core) == 0:
        return True
    return len(core) == 1 and core in marker_letters


def _is_repetitive(text: str, cfg: RapidOcrConfig) -> bool:
    characters = [c.lower() for c in text if c.isalnum()]
    return len(characters) >= cfg.repeat_min_chars and len(set(characters)) <= cfg.repeat_max_distinct


def _overlap_of_smaller(a: BBox, b: BBox) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / smaller if smaller > 0 else 0.0


def _inside_fraction(a: BBox, b: BBox) -> float:
    """Fraction of box a's area that lies inside box b."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return width * height / area if width > 0 and height > 0 and area > 0 else 0.0


def _token_key(token: TextToken) -> tuple[float, float, str, int]:
    return (token.bbox[1], token.bbox[0], token.text, token.rotation)


def rank_score(token: TextToken, bonus: float = 1.5) -> float:
    score = token.conf * float(np.sqrt(max(_alnum_count(token.text), 1)))
    if token.rotation == 0 and parse_tick_label(token.text) is not None:
        score *= bonus
    return score


def non_max_suppression(tokens: Iterable[TextToken], overlap: float, score=rank_score) -> list[TextToken]:
    """Keep the best-scored token of each group overlapping on the same ink."""
    ranked = sorted(tokens, key=lambda t: (-score(t), *_token_key(t)))
    kept: list[TextToken] = []
    for token in ranked:
        if all(_overlap_of_smaller(token.bbox, other.bbox) <= overlap for other in kept):
            kept.append(token)
    return sorted(kept, key=_token_key)


@dataclass(frozen=True)
class _Pass:
    """Maps points of a pass image (rotated, scaled, padded) back to the input image."""

    width: int
    height: int
    rotate: int
    scale: float
    pad: int

    def to_input(self, points: np.ndarray) -> BBox:
        """Polygon in pass-image pixel-edge coordinates -> input pixel-centre bbox."""
        p = (np.asarray(points, dtype=float) - self.pad) / self.scale
        xr, yr = p[:, 0], p[:, 1]
        if self.rotate == 90:
            x, y = yr, self.height - xr
        elif self.rotate == 270:
            x, y = self.width - yr, xr
        else:
            x, y = xr, yr
        x0, x1 = np.clip([x.min(), x.max()], 0, self.width)
        y0, y1 = np.clip([y.min(), y.max()], 0, self.height)
        return (float(x0) - 0.5, float(y0) - 0.5, float(x1) - 0.5, float(y1) - 0.5)


def _to_rgb(image: ImageInput) -> np.ndarray:
    """uint8 RGB array; grey input is replicated, alpha is composited on white."""
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = _to_gray(array)
    if array.ndim == 2:
        return np.repeat(array[..., None], 3, axis=2)
    if array.shape[2] == 4:
        alpha = array[..., 3:4].astype(float) / 255.0
        return (array[..., :3].astype(float) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return array[..., :3]


def _background(rgb: np.ndarray) -> tuple[int, int, int]:
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return tuple(int(v) for v in np.median(border, axis=0))


class RapidOcrEngine:
    """RapidOCR with explicit rotated passes, word splitting and marker filtering.

    ``available`` is False when rapidocr or onnxruntime cannot be imported; every
    read then returns an empty result. Results are cached by image content.
    """

    def __init__(self, cfg: Optional[RapidOcrConfig] = None) -> None:
        self.cfg = cfg or RapidOcrConfig()
        self._engine = None
        self.version: Optional[str] = None
        self.runs = 0
        self._cache: dict[tuple, tuple] = {}
        try:
            self._engine = self._build()
        except ImportError as error:
            logger.warning("RapidOCR is not available: %s", error)

    @property
    def available(self) -> bool:
        return self._engine is not None

    @property
    def title_psm_matters(self) -> bool:
        """False: RapidOCR has no page segmentation modes, so ``words(psm=...)`` reads the same way for every psm."""
        return False

    def _build(self):
        from rapidocr import RapidOCR  # optional dependency
        if not self.cfg.allow_download:
            import rapidocr.utils.download_file as download_file

            def refuse(cls, url, logger_=None):
                raise RuntimeError(f"RapidOCR tried to download {url}; only bundled models are allowed")

            download_file.DownloadFile._make_http_request = classmethod(refuse)
        try:
            from importlib.metadata import version
            self.version = "rapidocr " + version("rapidocr") + ", onnxruntime " + version("onnxruntime")
        except Exception:  # pragma: no cover - metadata missing
            self.version = "rapidocr"
        params = {
            "Global.use_cls": False,
            "Global.log_level": "error",
            "Global.text_score": self.cfg.text_score,
            "Global.max_side_len": max(self.cfg.max_side_px + 2 * self.cfg.pad_px, 2000),
            "Det.box_thresh": self.cfg.box_thresh,
            "Det.unclip_ratio": self.cfg.unclip_ratio,
            "EngineConfig.onnxruntime.intra_op_num_threads": self.cfg.intra_op_threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1 if self.cfg.intra_op_threads > 0 else -1,
        }
        return RapidOCR(params=params)

    # -- low level -----------------------------------------------------------------

    def _scale_for(self, gray: np.ndarray) -> float:
        cfg = self.cfg
        if cfg.target_text_height_px is None:
            scale = 1.0
        else:
            height = estimate_text_height(gray)
            scale = 1.0 if height is None else float(np.clip(cfg.target_text_height_px / height, cfg.min_scale, cfg.max_scale))
        return min(scale, cfg.max_side_px / max(gray.shape))

    def _prepare(self, rgb: np.ndarray, rotate: int, scale: float, pad: int) -> tuple[np.ndarray, _Pass]:
        turned = np.ascontiguousarray(np.rot90(rgb, k=_CLOCKWISE_TURNS[rotate]))
        h, w = turned.shape[:2]
        if abs(scale - 1.0) > 1e-6:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            turned = np.asarray(Image.fromarray(turned).resize(size, Image.Resampling.LANCZOS))
        fill = _background(turned)
        padded = np.empty((turned.shape[0] + 2 * pad, turned.shape[1] + 2 * pad, 3), dtype=np.uint8)
        padded[...] = fill
        padded[pad : pad + turned.shape[0], pad : pad + turned.shape[1]] = turned
        real_scale = turned.shape[1] / w
        return padded, _Pass(rgb.shape[1], rgb.shape[0], rotate, real_scale, pad)

    def _detect_lines(self, rgb: np.ndarray, rotate: int, scale: float) -> tuple:
        """Return ((line_text, line_score, line_bbox, ((word, score, bbox), ...)), ...) in input coords."""
        digest = hashlib.blake2b(rgb.tobytes(), digest_size=16).hexdigest()
        key = ("det", digest, rgb.shape, rotate, round(scale, 4))
        if key in self._cache:
            return self._cache[key]
        image, transform = self._prepare(rgb, rotate, scale, self.cfg.pad_px)
        self.runs += 1
        result = self._engine(image[:, :, ::-1].copy(), use_det=True, use_cls=False, use_rec=True, return_word_box=True)
        lines = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None and getattr(result, "txts", None):
            words_all = result.word_results or [()] * len(result.txts)
            for box, text, score, words in zip(boxes, result.txts, result.scores, words_all):
                parts = []
                for w in words or ():
                    if len(w) >= 3 and w[0].strip():
                        parts.append((str(w[0]), float(w[1]), transform.to_input(np.asarray(w[2]))))
                if not parts:
                    parts = [(str(text), float(score), transform.to_input(np.asarray(box)))]
                lines.append((str(text), float(score), transform.to_input(np.asarray(box)), tuple(parts)))
        lines = tuple(lines)
        if len(self._cache) >= self.cfg.cache_max_entries:
            self._cache.clear()
        self._cache[key] = lines
        return lines

    def raw_lines(self, rgb: ImageInput, rotate: int = 0, scale: Optional[float] = None) -> tuple:
        """Unfiltered RapidOCR lines of one pass, in input-image coordinates (for diagnostics)."""
        if not self.available:
            return ()
        array = _to_rgb(rgb)
        return self._detect_lines(array, rotate, self._scale_for(_to_gray(array)) if scale is None else scale)

    # -- public reads --------------------------------------------------------------

    def figure_tokens(self, rgb: ImageInput) -> list[TextToken]:
        """Read a whole figure: one upright pass and explicit 90/270 degree passes, merged by overlap."""
        if not self.available:
            return []
        array = _to_rgb(rgb)
        if array.size == 0:
            return []
        gray = _to_gray(array)
        scale = self._scale_for(gray)
        passes = {rotate: self._detect_lines(array, rotate, scale) for rotate in (0, *self.cfg.rotations)}
        return self._tightened(gray, self.tokens_from_passes(passes))

    def _tightened(self, gray: np.ndarray, tokens: Sequence[TextToken]) -> list[TextToken]:
        """Shrink every token box to its ink (see ``tighten_box``); text, conf and rotation are kept."""
        if not self.cfg.tighten_boxes:
            return list(tokens)
        return [replace(t, bbox=tighten_box(gray, t.bbox, t.rotation, self.cfg)) for t in tokens]

    def tokens_from_passes(self, passes: dict) -> list[TextToken]:
        """Filter and merge raw pass lines ({rotate: lines}) into figure tokens."""
        cfg = self.cfg
        tokens: list[TextToken] = []
        for rotate, lines in passes.items():
            if rotate == 0 or rotate in cfg.rotations:
                tokens += self._pass_tokens(lines, rotate)
        # Ink covered by a long, confident sideways line belongs to that line: upright reads of its
        # letters ("M" of a rotated "log M", "601" of "log M" read upright) are dropped.
        strong = [l[2] for r, lines in passes.items() if r in cfg.rotations for l in lines
                  if 100 * l[1] >= cfg.strong_rotated_conf and _alnum_count(l[0]) >= 3
                  and l[2][3] - l[2][1] >= cfg.rotated_aspect * (l[2][2] - l[2][0])]
        if strong:
            tokens = [t for t in tokens if t.rotation != 0 or _alnum_count(t.text) >= 3 and t.conf >= cfg.strong_rotated_conf
                      or not any(_inside_fraction(t.bbox, b) >= 0.6 for b in strong)]
        return non_max_suppression(tokens, self.cfg.nms_overlap, lambda t: rank_score(t, self.cfg.upright_number_bonus))

    def _pass_tokens(self, lines: Sequence, rotate: int) -> list[TextToken]:
        cfg = self.cfg
        out: list[TextToken] = []
        accepted, doubtful = [], []
        for line in lines:
            text, score, bbox, words = line
            width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
            n_chars = _alnum_count(text)
            if rotate == 0:
                if n_chars >= 2 and height >= cfg.upright_max_aspect * width:
                    continue  # sideways text read upright
                accepted.append(line)
            else:
                if score * 100 < cfg.rotated_min_line_conf or _is_repetitive(text, cfg):
                    continue
                if height < cfg.rotated_aspect * width or n_chars < cfg.rotated_min_line_chars:
                    doubtful.append(line)  # upright text or a plot line read sideways, unless it continues a sideways line
                    continue
                accepted.append(line)
        if rotate != 0:
            # A short piece (e.g. the italic "M" of "log M", detected on its own) is kept when it lies on
            # the same column as an accepted sideways line and close to its end.
            for line in doubtful:
                b = line[2]
                for other in list(accepted):
                    o = other[2]
                    w = min(b[2] - b[0], o[2] - o[0])
                    overlap = min(b[2], o[2]) - max(b[0], o[0])
                    gap = max(b[1] - o[3], o[1] - b[3])
                    if w > 0 and overlap >= 0.6 * w and gap <= 1.0 * max(b[2] - b[0], o[2] - o[0]) and b[2] - b[0] <= 1.4 * (o[2] - o[0]):
                        accepted.append(line)
                        break
        for text, score, bbox, words in accepted:
            lone = len(words) == 1
            for word, word_score, word_box in words:
                conf = 100.0 * word_score
                core = strip_symbols(word)
                if conf < cfg.min_conf or _alnum_count(core) == 0:
                    continue
                if lone and is_marker_text(word, cfg.marker_letters):
                    continue
                if cfg.drop_cjk_words and is_cjk_marker(core):
                    continue
                if core != word.strip():
                    word_box = _shrink_to(word.strip(), core, word_box, rotate)
                out.append(TextToken(text=core, bbox=word_box, conf=conf, source="ocr", rotation=rotate))
        return out

    def words(
        self,
        image: ImageInput,
        psm: Optional[int] = None,
        scale: Optional[float] = None,
        whitelist: Optional[str] = None,
        rotate: int = 0,
        min_conf: float = 0.0,
    ) -> list[TextToken]:
        """Words of one pass at ``rotate`` (clockwise turn before reading), without the figure filters.

        Same arguments as ``OcrEngine.words``: ``psm`` is ignored (RapidOCR has no page
        segmentation modes), ``scale`` replaces the automatic scale, and ``whitelist``
        drops other characters from each word afterwards. Boxes are tightened to the ink.
        """
        if not self.available:
            return []
        array = _to_rgb(image)
        if array.size == 0:
            return []
        gray = _to_gray(array)
        chosen = self._scale_for(gray) if scale is None else float(scale)
        chosen = min(chosen, self.cfg.max_side_px / max(gray.shape))
        out = []
        for _, _, _, words in self._detect_lines(array, rotate, chosen):
            for word, score, box in words:
                if whitelist is not None:
                    word = "".join(c for c in word if c in whitelist)
                if word.strip() and 100 * score >= min_conf:
                    out.append(TextToken(word, box, 100.0 * score, "ocr", rotate))
        return sorted(self._tightened(gray, out), key=_token_key)

    def read_line(
        self,
        image: ImageInput,
        whitelist: Optional[str] = None,
        psm: Optional[int] = None,
        scale: Optional[float] = None,
        rotate: int = 0,
    ) -> tuple[str, float]:
        """Recognise one line of text on a crop (no detection); return (text, conf 0-100).

        ``rotate`` is the clockwise turn applied first, as in ``OcrEngine.read_line``
        (90 reads a normal y-axis title). With ``whitelist`` the characters outside it
        are dropped from the result (the recogniser itself cannot be constrained).
        ``psm`` and ``scale`` are accepted for the shared interface and ignored: the
        recogniser rescales the trimmed crop to its own input height.
        """
        if not self.available:
            return "", 0.0
        array = _to_rgb(image)
        if array.size == 0 or min(array.shape[:2]) < 2:
            return "", 0.0
        digest = hashlib.blake2b(array.tobytes(), digest_size=16).hexdigest()
        key = ("rec", digest, array.shape, rotate)
        if key not in self._cache:
            turned = _trim_to_ink(np.ascontiguousarray(np.rot90(array, k=_CLOCKWISE_TURNS[rotate])))
            pad = max(2, int(round(self.cfg.rec_pad_frac * turned.shape[0])))
            fill = _background(turned)
            padded = np.empty((turned.shape[0] + 2 * pad, turned.shape[1] + 2 * pad, 3), dtype=np.uint8)
            padded[...] = fill
            padded[pad:-pad, pad:-pad] = turned
            self.runs += 1
            result = self._engine(padded[:, :, ::-1].copy(), use_det=False, use_cls=False, use_rec=True)
            txts = getattr(result, "txts", None) or ("",)
            scores = getattr(result, "scores", None) or (0.0,)
            self._cache[key] = (str(txts[0]), float(scores[0]) * 100.0)
        text, conf = self._cache[key]
        if whitelist is not None:
            text = "".join(c for c in text if c in whitelist)
        if not text.strip():
            return "", 0.0
        return text, conf


_EIGHT = np.ones((3, 3), dtype=int)


def tighten_box(gray: np.ndarray, box: BBox, rotation: int, cfg: Optional[RapidOcrConfig] = None) -> BBox:
    """Shrink a token box (pixel-centre convention) to the ink of its text; never grows it.

    The detector's polygon is expanded on every side, so a RapidOCR box holds about half a
    line height of margin above and below the text (left and right for sideways text), where
    a curve or marker may lie. Ink is found against the median of the box border. Only ink
    components that reach the central band across the text line count; a component that
    spans the whole box across the line (a curve crossing it) is ignored when glyphs remain.
    The box is returned unchanged when it holds no ink.
    """
    cfg = cfg or RapidOcrConfig()
    height, width = gray.shape[:2]
    c0, c1 = max(0, int(np.floor(box[0] + 0.5))), min(width - 1, int(np.ceil(box[2] - 0.5)))
    r0, r1 = max(0, int(np.floor(box[1] + 0.5))), min(height - 1, int(np.ceil(box[3] - 0.5)))
    if c1 - c0 < 1 or r1 - r0 < 1:
        return box
    crop = gray[r0 : r1 + 1, c0 : c1 + 1].astype(float)
    background = float(np.median(np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])))
    contrast = np.abs(crop - background)
    strongest = float(contrast.max())
    if strongest < cfg.tighten_min_contrast:
        return box
    ink = contrast >= max(cfg.tighten_min_contrast, cfg.tighten_rel_contrast * strongest)
    labels, count = ndimage.label(ink, structure=_EIGHT)
    if count == 0:
        return box
    across = 0 if rotation == 0 else 1  # array axis across the reading direction
    size = crop.shape[across]
    middle, band = (size - 1) / 2.0, cfg.tighten_band * size
    glyphs, crossing = [], []
    for found in ndimage.find_objects(labels):
        lo, hi = found[across].start, found[across].stop - 1
        if hi < middle - band or lo > middle + band:
            continue  # wholly in the margin: not this text
        (crossing if hi - lo + 1 >= 0.9 * size else glyphs).append(found)
    kept = glyphs or crossing
    if not kept:
        return box
    m = cfg.tighten_margin_px
    tight = (
        c0 + min(k[1].start for k in kept) - 0.5 - m,
        r0 + min(k[0].start for k in kept) - 0.5 - m,
        c0 + max(k[1].stop for k in kept) - 1 + 0.5 + m,
        r0 + max(k[0].stop for k in kept) - 1 + 0.5 + m,
    )
    return (max(tight[0], box[0]), max(tight[1], box[1]), min(tight[2], box[2]), min(tight[3], box[3]))


def _trim_to_ink(rgb: np.ndarray) -> np.ndarray:
    """Cut blank margins: the recogniser scales the crop to a fixed height, so margins shrink the text."""
    gray = _to_gray(rgb)
    if gray.size == 0 or int(gray.max()) - int(gray.min()) < 40:
        return rgb
    background = float(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])))
    ink = np.abs(gray.astype(float) - background) > 0.35 * (gray.max() - float(gray.min()))
    rows, cols = np.nonzero(ink.any(axis=1))[0], np.nonzero(ink.any(axis=0))[0]
    if len(rows) == 0:
        return rgb
    return rgb[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _shrink_to(full: str, core: str, box: BBox, rotate: int) -> BBox:
    """Shrink a word box to the characters left after stripping symbols, by character count."""
    start = full.find(core)
    if start < 0 or not full:
        return box
    a, b = start / len(full), (start + len(core)) / len(full)
    x0, y0, x1, y1 = box
    if rotate == 0:
        return (x0 + a * (x1 - x0), y0, x0 + b * (x1 - x0), y1)
    if rotate == 90:  # reads bottom to top
        return (x0, y1 - b * (y1 - y0), x1, y1 - a * (y1 - y0))
    return (x0, y0 + a * (y1 - y0), x1, y0 + b * (y1 - y0))


# -- combined reader -------------------------------------------------------------------


@dataclass
class CombinedConfig:
    """Conflict rule for tokens of the two engines on the same ink.

    All tokens of both engines enter one non-maximum suppression (overlap of the
    smaller box above ``nms_overlap``). A token's score is ``conf * sqrt(alnum
    characters)``, times ``upright_number_bonus`` for an upright number (as in
    chromfig), times the weight of its engine for its orientation. With the
    defaults RapidOCR wins conflicts on upright text (weight 2) and sideways
    conflicts go to the better-scored word (weights 1). A word that only one
    engine found is kept, except a Tesseract word of one or two characters below
    ``tess_only_short_min_conf`` that no RapidOCR box touches.
    """

    rapid_upright_weight: float = 2.0
    rapid_rotated_weight: float = 1.0
    tess_upright_weight: float = 1.0
    tess_rotated_weight: float = 1.0
    nms_overlap: float = 0.5
    upright_number_bonus: float = 1.5
    tess_only_short_min_conf: float = 80.0  # Tesseract-only words of 1-2 characters below this are dropped


class CombinedReader:
    """Tesseract (chromfig.ocr.OcrEngine.figure_tokens) and RapidOCR tokens merged by a stated rule."""

    def __init__(self, tesseract: Optional[OcrEngine] = None, rapid: Optional[RapidOcrEngine] = None,
                 cfg: Optional[CombinedConfig] = None) -> None:
        self.tesseract = tesseract or OcrEngine()
        self.rapid = rapid or RapidOcrEngine()
        self.cfg = cfg or CombinedConfig()

    @property
    def title_psm_matters(self) -> bool:
        """False: under the "combined" route axis titles are read by RapidOCR (textread.ENGINE_ROUTES)."""
        return False

    def merge(self, tess_tokens: Sequence[TextToken], rapid_tokens: Sequence[TextToken]) -> list[TextToken]:
        cfg = self.cfg
        weight: dict[int, float] = {}
        for t in tess_tokens:
            weight[id(t)] = cfg.tess_upright_weight if t.rotation == 0 else cfg.tess_rotated_weight
        for t in rapid_tokens:
            weight[id(t)] = cfg.rapid_upright_weight if t.rotation == 0 else cfg.rapid_rotated_weight
        # A short Tesseract word that RapidOCR did not see at all is usually a tick mark or marker read
        # as "1" or "7": it needs a high confidence to be kept.
        kept_tess = [t for t in tess_tokens
                     if _alnum_count(t.text) >= 3 or t.conf >= cfg.tess_only_short_min_conf
                     or any(_overlap_of_smaller(t.bbox, r.bbox) > 0.3 for r in rapid_tokens)]
        pool = [*kept_tess, *rapid_tokens]
        return non_max_suppression(pool, cfg.nms_overlap, lambda t: rank_score(t, cfg.upright_number_bonus) * weight[id(t)])

    def figure_tokens(self, rgb: ImageInput) -> list[TextToken]:
        tess = self.tesseract.figure_tokens(rgb) if self.tesseract.available else []
        rapid = self.rapid.figure_tokens(rgb) if self.rapid.available else []
        return self.merge([replace(t) for t in tess], [replace(t) for t in rapid])
