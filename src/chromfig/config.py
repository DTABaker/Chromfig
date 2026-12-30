"""One configuration object for the whole pipeline, with a stable hash.

``PipelineConfig`` holds the config dataclass of each module. Overrides come from a
nested dict or a JSON file, for example ``{"axes": {"calib": {"min_ticks": 3}}}``.
Unknown keys and values of the wrong type raise ``ConfigError`` so that a typing
mistake cannot silently leave a threshold at its default.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Union

from .audit import AuditConfig
from .axes import AxisConfig
from .classify import ClassifyConfig
from .figures import FigureConfig
from .ocr import OcrConfig
from .ocr_rapid import CombinedConfig, RapidOcrConfig
from .raster_series import RasterSeriesConfig
from .vector_series import VectorSeriesConfig

__all__ = ["ConfigError", "OCR_ENGINES", "PipelineConfig", "load_config"]

# Text readers that ``ocr_engine`` can name (see chromfig.textread and docs/DESIGN.md).
OCR_ENGINES = ("tesseract", "rapid", "combined", "tesseract_rapid_titles")  # the last: Tesseract; axis titles by RapidOCR first, Tesseract where it finds no text

# Where Tesseract is installed does not affect results; its version is recorded separately.
_NOT_HASHED = (("ocr", "cmd"),)


class ConfigError(ValueError):
    """A configuration override names an unknown setting or has the wrong type."""


@dataclass
class PipelineConfig:
    """Configuration of every pipeline stage; each field is the config of one module."""

    figures: FigureConfig = field(default_factory=FigureConfig)  # includes figures.pdfio
    ocr: OcrConfig = field(default_factory=OcrConfig)  # Tesseract
    # Which reader produces text from figure pixels: "tesseract" (default), "rapid" (RapidOCR, optional
    # dependency) or "combined" (both; see textread.py for what each engine reads). Enters the hash.
    ocr_engine: str = "tesseract"
    rapid: RapidOcrConfig = field(default_factory=RapidOcrConfig)  # used by "rapid" and "combined"
    combined: CombinedConfig = field(default_factory=CombinedConfig)  # merge rule of "combined"
    axes: AxisConfig = field(default_factory=AxisConfig)  # includes axes.calib
    raster: RasterSeriesConfig = field(default_factory=RasterSeriesConfig)
    vector: VectorSeriesConfig = field(default_factory=VectorSeriesConfig)
    classify: ClassifyConfig = field(default_factory=ClassifyConfig)
    use_ocr: bool = True  # False reads only text embedded in the PDF
    # Independent ink audit of the exported series (audit.py). A warning layer: it only adds flags, never
    # changes values, and a quiet audit never upgrades a status. On by default.
    run_audit: bool = True
    audit: AuditConfig = field(default_factory=AuditConfig)
    write_overlays: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Every setting as a plain nested dict."""
        return asdict(self)

    def stable_hash(self) -> str:
        """SHA-256 of the settings that can change results, independent of platform and key order."""
        settings = self.to_dict()
        for section, name in _NOT_HASHED:
            settings[section].pop(name, None)
        canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def with_overrides(self, overrides: Mapping[str, Any]) -> "PipelineConfig":
        """Return a copy with the nested ``overrides`` applied; raises ``ConfigError`` on a bad key or type."""
        updated = copy.deepcopy(self)
        _apply(updated, overrides, "")
        if updated.ocr_engine not in OCR_ENGINES:
            raise ConfigError(f"ocr_engine must be one of {', '.join(OCR_ENGINES)}, got {updated.ocr_engine!r}")
        return updated


def load_config(source: Union[None, str, Path, Mapping[str, Any]] = None) -> PipelineConfig:
    """Build a config from defaults, an override dict, or the path of a JSON override file."""
    if source is None:
        return PipelineConfig()
    if isinstance(source, Mapping):
        return PipelineConfig().with_overrides(source)
    path = Path(source)
    try:
        overrides = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConfigError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(overrides, Mapping):
        raise ConfigError(f"{path} must hold one JSON object of settings")
    return PipelineConfig().with_overrides(overrides)


def _apply(target: Any, overrides: Mapping[str, Any], prefix: str) -> None:
    """Merge ``overrides`` into the dataclass ``target``, in place."""
    names = {f.name for f in fields(target)}
    for key, value in overrides.items():
        dotted = f"{prefix}{key}"
        if key not in names:
            raise ConfigError(f"unknown configuration key: {dotted}")
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, Mapping):
                raise ConfigError(f"{dotted} must be an object of settings, got {value!r}")
            _apply(current, value, f"{dotted}.")
        else:
            setattr(target, key, _coerce(current, value, dotted))


def _coerce(current: Any, value: Any, dotted: str) -> Any:
    """Convert an override to the type of the current value, or raise ``ConfigError``."""
    if isinstance(current, bool):
        if isinstance(value, bool):
            return value
    elif isinstance(current, int):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif isinstance(current, float):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif isinstance(current, str):
        if isinstance(value, str):
            return value
    elif isinstance(current, tuple):
        if isinstance(value, (list, tuple)):
            return _as_tuple(value)
    elif current is None:
        return _as_tuple(value) if isinstance(value, list) else value
    raise ConfigError(f"{dotted} expects {type(current).__name__}, got {value!r}")


def _as_tuple(value: Any) -> tuple:
    """Turn JSON arrays, at any depth, into the tuples the configs use."""
    return tuple(_as_tuple(item) if isinstance(item, (list, tuple)) else item for item in value)
