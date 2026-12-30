"""One text reader for the whole pipeline, built from the configured OCR engine(s).

``PipelineConfig.ocr_engine`` selects the engine:

- ``"tesseract"`` (default): every read goes to Tesseract (``ocr.OcrEngine``), as before.
- ``"rapid"``: RapidOCR (``ocr_rapid.RapidOcrEngine``, optional dependency) for every read,
  except the targeted number re-read (``targeted_number``), whose raised-exponent geometry
  and whitelisted multi-variant voting exist only on the Tesseract path. That read uses
  Tesseract when it is installed; when it is not, a RapidOCR line read parsed as a number
  is used and a warning is logged once.
- ``"combined"``: following the engine comparison (rapid_report.json), whole-figure
  tokens come from the combined reader (``ocr_rapid.CombinedReader.merge`` of both
  engines); axis titles, upright and rotated (``title_words``), are read with RapidOCR;
  the quick targeted line read and ``targeted_number`` (single-number re-reads with
  exponent geometry) and page text for figure location (``words``) stay with Tesseract.
- ``"tesseract_rapid_titles"``: Tesseract for every read except the axis-title re-reads
  (``title_words``), which RapidOCR makes first. On the development papers RapidOCR read axis
  titles better than Tesseract, while its tick labels and legend words cost calibrations;
  this route takes only the titles from it. When RapidOCR returns no usable word for a
  title read (no word with a letter, digit or "%"), the same call is answered by Tesseract
  with the same arguments, exactly as the ``"tesseract"`` reader answers it (route value
  ``"rapid_else_tesseract"``). A RapidOCR error is a failed read and is not replaced.
  The caller (axes) asks this route for one page segmentation mode per strip and scale
  (``title_psm_matters`` is False), so a title that the default reader finds only with a
  second or third Tesseract mode is not recovered by this fallback. Whole-figure tokens,
  tick labels, legends and page text are Tesseract's, exactly as under ``"tesseract"``.

``EngineReader.title_reads`` counts, per reader, which engine supplied the words each
``title_words`` call returned ("tesseract", "rapid", or "none" when no engine returned a
usable word), so that a title is never credited to an engine that did not read it.

Every caller uses the same small interface (``TextReader``) and never branches on the
engine. When any engine other than ``tesseract`` is asked for and RapidOCR cannot be imported,
``make_reader`` raises ``OcrEngineUnavailable``; it never falls back silently.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable, Optional, Protocol, Union, runtime_checkable

import numpy as np
from PIL import Image

from .models import TextToken
from .ocr import OcrConfig, OcrEngine
from .ocr_rapid import CombinedReader, RapidOcrEngine
from .textparse import parse_tick_label

__all__ = ["OcrEngineUnavailable", "TextReader", "EngineReader", "make_reader", "require_engine", "rapid_versions", "ENGINE_ROUTES", "RAPID_ELSE_TESSERACT"]

logger = logging.getLogger(__name__)

ImageInput = Union[np.ndarray, Image.Image]

# Which engine serves each kind of read, per ocr_engine. "tesseract*" means Tesseract when it is
# installed, otherwise RapidOCR (documented above for "rapid"). "rapid_else_tesseract" means
# RapidOCR, and Tesseract for the same call when RapidOCR returns no usable word.
RAPID_ELSE_TESSERACT = "rapid_else_tesseract"
ENGINE_ROUTES: dict[str, dict[str, str]] = {
    "tesseract": {"figure_tokens": "tesseract", "title_words": "tesseract", "words": "tesseract", "read_line": "tesseract", "targeted_number": "tesseract"},
    "rapid": {"figure_tokens": "rapid", "title_words": "rapid", "words": "rapid", "read_line": "rapid", "targeted_number": "tesseract*"},
    "combined": {"figure_tokens": "combined", "title_words": "rapid", "words": "tesseract", "read_line": "tesseract", "targeted_number": "tesseract"},
    "tesseract_rapid_titles": {"figure_tokens": "tesseract", "title_words": RAPID_ELSE_TESSERACT, "words": "tesseract", "read_line": "tesseract", "targeted_number": "tesseract"},
}


class OcrEngineUnavailable(RuntimeError):
    """The configured OCR engine cannot be built (RapidOCR is not installed)."""


@runtime_checkable
class TextReader(Protocol):
    """What the pipeline asks of a text reader. Boxes are in input-image pixel-centre coordinates."""

    name: str
    cfg: OcrConfig  # Tesseract settings; axes.separator_evidence reads its separator thresholds

    @property
    def available(self) -> bool: ...

    @property
    def failures(self) -> int: ...

    @property
    def title_psm_matters(self) -> bool:
        """True when ``title_words`` honours Tesseract's ``psm`` (reading a strip once per mode differs)."""
        ...

    def versions(self) -> dict[str, Optional[str]]: ...

    def figure_tokens(self, rgb: ImageInput) -> list[TextToken]: ...

    def title_words(self, image: ImageInput, psm: int = 7, scale: Optional[float] = None, rotate: int = 0, min_conf: float = 0) -> list[TextToken]: ...

    def words(self, image: ImageInput, psm: int = 11, scale: Optional[float] = None, whitelist: Optional[str] = None, rotate: int = 0, min_conf: float = 0) -> list[TextToken]: ...

    def read_line(self, image: ImageInput, whitelist: Optional[str] = None, psm: int = 7, scale: Optional[float] = None, rotate: int = 0) -> tuple[str, float]: ...

    def targeted_number(self, image: ImageInput, rotate: int = 0) -> tuple[str, float]: ...


def rapid_versions() -> dict[str, Optional[str]]:
    """Installed versions of rapidocr and onnxruntime, None when a package is missing."""
    found: dict[str, Optional[str]] = {}
    for name in ("rapidocr", "onnxruntime"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


class EngineReader:
    """Routes each kind of read to the engine ``ENGINE_ROUTES`` names for ``name``."""

    def __init__(
        self,
        name: str,
        tesseract: Optional[OcrEngine] = None,
        rapid: Optional[RapidOcrEngine] = None,
        combined: Optional[CombinedReader] = None,
        tesseract_cfg: Optional[OcrConfig] = None,
    ) -> None:
        if name not in ENGINE_ROUTES:
            raise ValueError(f"unknown OCR engine {name!r}")
        self.name = name
        self.tesseract = tesseract
        self.rapid = rapid
        self.combined = combined
        self.cfg = tesseract.cfg if tesseract is not None else (tesseract_cfg or OcrConfig())
        self.rapid_failures = 0
        self._warned_targeted = False
        # Which engine supplied the words of each title_words call (provenance; see the module docstring).
        self.title_reads: dict[str, int] = {"tesseract": 0, "rapid": 0, "none": 0}

    # -- state ----------------------------------------------------------------------

    def _tess_ok(self) -> bool:
        return self.tesseract is not None and self.tesseract.available

    def _rapid_ok(self) -> bool:
        return self.rapid is not None and self.rapid.available

    def _route(self, read: str) -> str:
        return ENGINE_ROUTES[self.name][read]

    @property
    def available(self) -> bool:
        """The engine of the whole-figure read can run (make_reader refuses a route whose RapidOCR is missing)."""
        if self._route("figure_tokens") == "tesseract":
            return self._tess_ok()
        return self._rapid_ok()

    @property
    def title_psm_matters(self) -> bool:
        """True only when Tesseract reads the axis titles; RapidOCR ignores ``psm``."""
        return self._route("title_words") == "tesseract"

    @property
    def failures(self) -> int:
        """Reads that timed out or raised, in either engine."""
        tess = int(getattr(self.tesseract, "failures", 0) or 0) if self.tesseract is not None else 0
        return tess + self.rapid_failures

    @property
    def version(self) -> Optional[str]:
        """One line naming the engine and versions (kept for callers of OcrEngine.version)."""
        parts = [f"{key} {value}" for key, value in self.versions().items() if value and key != "ocr_engine"]
        return f"{self.name}: " + ", ".join(parts) if parts else None

    def versions(self) -> dict[str, Optional[str]]:
        """Engine name and the versions of everything that read text, for provenance."""
        found: dict[str, Optional[str]] = {"ocr_engine": self.name, "tesseract": self.tesseract.version if self.tesseract is not None else None}
        found.update(rapid_versions() if self.name != "tesseract" else {"rapidocr": None, "onnxruntime": None})
        return found

    def binary_paths(self) -> dict[str, Optional[str]]:
        """Absolute path of the Tesseract binary in use (None when there is none), for provenance.

        Kept apart from ``versions`` so that the version record keeps its fixed keys.
        """
        return {"tesseract_path": self.tesseract.path if self.tesseract is not None else None}

    # -- guarded RapidOCR calls -------------------------------------------------------

    def _rapid_call(self, what: str, call: Callable[[], Any], empty: Any) -> Any:
        """A RapidOCR read that raises counts as a failed read and returns an empty result."""
        try:
            return call()
        except Exception as error:  # an engine error must not cost the figure
            self.rapid_failures += 1
            logger.warning("RapidOCR %s failed: %s: %s", what, type(error).__name__, error)
            return empty

    # -- reads ------------------------------------------------------------------------

    def figure_tokens(self, rgb: ImageInput) -> list[TextToken]:
        """Whole-figure tokens: Tesseract, RapidOCR, or both merged by the combined rule."""
        route = self._route("figure_tokens")
        if route == "tesseract":
            return self.tesseract.figure_tokens(rgb) if self._tess_ok() else []
        rapid = self._rapid_call("figure read", lambda: self.rapid.figure_tokens(rgb), []) if self._rapid_ok() else []
        if route == "rapid":
            return rapid
        tess = self.tesseract.figure_tokens(rgb) if self._tess_ok() else []
        return self.combined.merge([replace(t) for t in tess], [replace(t) for t in rapid])

    def title_words(self, image: ImageInput, psm: int = 7, scale: Optional[float] = None, rotate: int = 0, min_conf: float = 0) -> list[TextToken]:
        """Words of an axis-title strip; RapidOCR where the route says so (psm is then ignored by it).

        Under "rapid_else_tesseract" a RapidOCR read without a usable word is answered by
        Tesseract with the same arguments; ``title_reads`` records which engine supplied the words.
        """
        route = self._route("title_words")
        if route == "tesseract":
            words = self._tesseract_title_words(image, psm, scale, rotate, min_conf)
            return self._credit(words, "tesseract")
        if not self._rapid_ok():
            return self._credit([], "rapid")
        failures_before = self.rapid_failures
        words = self._rapid_call("title read", lambda: self.rapid.words(image, psm=psm, scale=scale, rotate=rotate, min_conf=min_conf), [])
        if route != RAPID_ELSE_TESSERACT or _has_usable_word(words) or self.rapid_failures != failures_before:
            # An engine error stays a failed read: replacing it would hide a broken RapidOCR.
            return self._credit(words, "rapid")
        fallback = self._tesseract_title_words(image, psm, scale, rotate, min_conf)
        logger.debug("RapidOCR found no usable title word; Tesseract read %d word(s) from the same strip", len(fallback))
        return self._credit(fallback, "tesseract")

    def _tesseract_title_words(self, image: ImageInput, psm: int, scale: Optional[float], rotate: int, min_conf: float) -> list[TextToken]:
        """The title read of the "tesseract" reader: Tesseract's words with the caller's arguments."""
        return self.tesseract.words(image, psm=psm, scale=scale, rotate=rotate, min_conf=min_conf) if self._tess_ok() else []

    def _credit(self, words: list[TextToken], engine: str) -> list[TextToken]:
        """Record which engine supplied a title read ("none" when nothing usable came back) and pass the words on."""
        self.title_reads[engine if _has_usable_word(words) else "none"] += 1
        return words

    def words(self, image: ImageInput, psm: int = 11, scale: Optional[float] = None, whitelist: Optional[str] = None, rotate: int = 0, min_conf: float = 0) -> list[TextToken]:
        """General words (page text for figure location); RapidOCR only under "rapid"."""
        if self._route("words") == "rapid":
            if not self._rapid_ok():
                return []
            return self._rapid_call("word read", lambda: self.rapid.words(image, psm=psm, scale=scale, whitelist=whitelist, rotate=rotate, min_conf=min_conf), [])
        return self.tesseract.words(image, psm=psm, scale=scale, whitelist=whitelist, rotate=rotate, min_conf=min_conf) if self._tess_ok() else []

    def read_line(self, image: ImageInput, whitelist: Optional[str] = None, psm: int = 7, scale: Optional[float] = None, rotate: int = 0) -> tuple[str, float]:
        """One line on a crop (the quick targeted tick read); RapidOCR only under "rapid"."""
        if self._route("read_line") == "rapid":
            if not self._rapid_ok():
                return "", 0.0
            return self._rapid_call("line read", lambda: self.rapid.read_line(image, whitelist=whitelist, psm=psm, scale=scale, rotate=rotate), ("", 0.0))
        return self.tesseract.read_line(image, whitelist=whitelist, psm=psm, scale=scale, rotate=rotate) if self._tess_ok() else ("", 0.0)

    def targeted_number(self, image: ImageInput, rotate: int = 0) -> tuple[str, float]:
        """One number from a small crop, with Tesseract's raised-exponent geometry when Tesseract is installed."""
        if self._tess_ok():
            return self.tesseract.targeted_number(image, rotate=rotate)
        if self.name != "rapid" or not self._rapid_ok():
            return "", 0.0
        if not self._warned_targeted:
            logger.warning("Tesseract is not installed: targeted number reads use RapidOCR without raised-exponent geometry")
            self._warned_targeted = True
        text, conf = self._rapid_call("number read", lambda: self.rapid.read_line(image, rotate=rotate), ("", 0.0))
        return (text, conf) if parse_tick_label(text) is not None else ("", 0.0)


def _has_usable_word(words: list[TextToken]) -> bool:
    """True when a word holds a letter, a digit or "%": the words a title can be made of.

    The same test axes applies to title-strip words before joining them (``_words_to_title``);
    anything else (an empty read, stray punctuation or rules) cannot become a title.
    """
    return any(any(c.isalnum() for c in w.text) or "%" in w.text for w in words)


_CMD_FIX = (
    "Fix the path given with --tesseract, ocr.cmd or the TESSERACT_CMD environment variable, "
    "or leave it unset to search PATH and the usual install places."
)


def require_engine(name: str, ocr_cfg: Optional[OcrConfig] = None) -> None:
    """Raise ``OcrEngineUnavailable`` when ``name`` needs RapidOCR and it cannot be imported,
    or when ``ocr_cfg`` is given and ``ocr_cfg.cmd`` or the TESSERACT_CMD environment variable
    names a Tesseract binary that cannot be run."""
    if name not in ENGINE_ROUTES:
        raise OcrEngineUnavailable(f"unknown OCR engine {name!r}; choose one of {', '.join(ENGINE_ROUTES)}")
    if ocr_cfg is not None and (ocr_cfg.cmd or os.environ.get("TESSERACT_CMD", "").strip()):
        probe = OcrEngine(ocr_cfg)
        if probe.cmd_error is not None:
            raise OcrEngineUnavailable(f"{probe.cmd_error}. {_CMD_FIX}")
    if name == "tesseract":
        return
    try:
        import onnxruntime  # noqa: F401
        import rapidocr  # noqa: F401
    except ImportError as error:
        raise OcrEngineUnavailable(
            f"OCR engine {name!r} needs RapidOCR, which is not installed ({error}). "
            "Install the optional dependencies with: pip install \"chromfig[rapid]\" "
            "(rapidocr 3.10.0, onnxruntime 1.31.1), or choose --ocr-engine tesseract."
        ) from error


def make_reader(cfg: Any) -> Optional[EngineReader]:
    """Build the reader ``cfg.ocr_engine`` names; None when ``cfg.use_ocr`` is False.

    Raises ``OcrEngineUnavailable`` when RapidOCR is needed and not installed, or did not
    load, and when ``cfg.ocr.cmd`` names a Tesseract binary that cannot be run (another
    Tesseract is never used in its place). A Tesseract that is merely not installed is not
    an error here: the pipeline flags it per figure.
    """
    if not cfg.use_ocr:
        return None
    name = cfg.ocr_engine
    require_engine(name)
    tesseract = OcrEngine(cfg.ocr)
    if tesseract.cmd_error is not None:
        raise OcrEngineUnavailable(f"{tesseract.cmd_error}. {_CMD_FIX}")
    if name == "tesseract":
        return EngineReader(name, tesseract=tesseract)
    rapid = RapidOcrEngine(cfg.rapid)
    if not rapid.available:
        raise OcrEngineUnavailable(f"OCR engine {name!r}: RapidOCR is installed but could not be started; see the log above.")
    combined = CombinedReader(tesseract, rapid, cfg.combined) if name == "combined" else None
    return EngineReader(name, tesseract=tesseract, rapid=rapid, combined=combined)
