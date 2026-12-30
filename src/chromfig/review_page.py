"""A single offline HTML page for reviewing a finished run, figure by figure.

``write_review_page(run_dir)`` reads the files a run wrote (``summary.csv``,
``run_manifest.json`` and the per-figure metadata, crop, overlay and CSV) and writes
``review.html`` at the run root. It never re-runs any analysis: everything on the page
comes from those files, and a missing or unreadable file is reported on the page instead
of stopping it.

The page is self-contained (inline CSS and a few lines of inline JavaScript, no external
resource of any kind), links to the run's files by paths relative to the page so the run
folder can be moved or zipped, and is byte-identical for the same run folder.

When ``chromfig vlm apply`` was run on the folder (``vlm/vlm_manifest.json`` exists), each
card also shows the figure's vision-model cross-check block and the page gets a filter by
the model's outcome; without that stage the page is exactly what it was before the stage
existed.
"""

from __future__ import annotations

import csv
import html
import json
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Optional, Sequence, Union
from urllib.parse import quote

from .flags import FLAG_DEFINITIONS
from .models import FIGURE_STATUSES
from .overlay import (
    _AXIS_COLOUR,
    _PALETTE,
    _PANEL_BOX_COLOUR,
    _PLOT_BOX_COLOUR,
    _REJECTED_COLOUR,
    _USED_TICK_COLOUR,
    AUDIT_COLOURS,
)
from .vlm import STATEMENT_OF_LIMITS
from .vlm.apply import BLOCK_KEY, MANIFEST_PATH
from .vlm.vlmflags import VLM_FLAG_DEFINITIONS

__all__ = ["AUDIT_SENTENCE", "NUMBERS_SENTENCE", "PAGE_NAME", "write_review_page"]

PAGE_NAME = "review.html"
NUMBERS_SENTENCE = (
    "The numbers in this run are digitized estimates of what is drawn in the published figures, "
    "not the original measurements."
)
AUDIT_SENTENCE = (
    "The self-check (ink audit) is a warning layer: when it says nothing about a figure, "
    "that does not mean the figure is correct."
)

_CAPTION_CHARS = 280  # caption text shown before "show the full caption"
_WITH_DATA = ("digitized", "partial")
_GROUPS = (
    ("review", "Review recommended", "Look at the overlay of these figures before using their values. Most serious first: figures with the most error flags, then the most warnings."),
    ("clean", "Data exported, no review reason", "The pipeline found nothing that puts these values in doubt. That is not a proof that they are right; a quick look at the overlay is still worthwhile. A partial figure here still has limits that its status line states, for example y given only as a fraction of the plot height."),
    ("nodata", "Nothing exported: unsupported or failed", "No values were exported for these figures. The reason is given on each card."),
)
_STATUS_WORDS = {
    "digitized": "every plot panel was read with numeric axes and nothing flagged puts a value in doubt",
    "partial": "some values were exported, but at least one panel is doubtful, has no numeric y scale, failed or is out of scope",
    "unsupported": "every panel is a plot type (or a picture) this pipeline does not digitize",
    "failed": "no values could be exported",
}
_PANEL_STATE_WORDS = {
    "digitized": "digitized",
    "doubtful": "values exported, with review reasons",
    "relative": "values exported; y is a fraction of the plot height (no numeric y scale)",
    "failed": "not digitized (failed)",
    "unsupported": "not digitized (plot type out of scope)",
}
_CLASS_WORDS = {
    "chromatogram": "chromatogram",
    "critical_diagram": "critical diagram",
    "other": "other plot type",
    "uncertain": "class uncertain",
}
# Review reasons that are not flag codes (pipeline._review_reasons writes these as plain text).
_EXTRA_REASONS = {
    "printed labels not calibrated": "Numbers are printed along this axis, but they were not turned into a numeric scale.",
    "low_confidence": "Many points of this series are marked low confidence.",
}
# What each dotted box of the ink audit means (overlay.AUDIT_COLOURS gives the colours).
_AUDIT_KIND_WORDS = {
    "missed_trace": "ink that looks like data but no exported series explains it (a trace, a stretch of a trace or a dense mass of ink may be missing)",
    "missed_markers": "symbols of a repeated size that no exported series explains (a marker series may be missing)",
    "points_on_text": "exported points that sit on text or inside the legend",
    "points_off_ink": "exported points with no ink near them (values may be invented or displaced, or the ink is very faint)",
    "error_bar_no_stroke": "exported error bars with no drawn stroke along them",
    "zigzag": "a trace with a doubtful shape (zig-zagging, or one trace split in two)",
}
_AUDIT_KIND_ORDER = ("missed_trace", "missed_markers", "points_on_text", "points_off_ink", "error_bar_no_stroke", "zigzag")
# The vision-model cross-check (chromfig vlm apply); shown only when the run has that stage.
_VLM_BAD_BLOCK = "Vision-model cross-check block has an unexpected structure"
_VLM_NO_BLOCK = "no answer was applied to this figure"
_VLM_SILENT = "The vision model raised nothing. This is not a verification."  # verdict ok, no flag, no finding
_VLM_NO_WARNING = "The vision model raised no warning flag. This is not a verification."
_VLM_PARTLY = "Checked only in part: {what}. That part of the figure was not looked at; this is not a verification."
_VLM_PARTS = ("reader", "checker")
_VLM_FINDING_KINDS = ("problems", "series_captured", "wrong_type", "axis_problems", "panel_problems")

PathLike = Union[str, "os.PathLike[str]"]

# Unicode bidirectional embedding, override and isolate controls (U+202A-U+202E, U+2066-U+2069).
# Text taken from a PDF (captions, labels, file names, flag messages quoting legend text) can carry
# them; on the page they would reorder the text around them, so that what is shown is not what was
# read. They are removed from every text the page shows; the run's own files keep them as read.
_BIDI_CONTROLS = dict.fromkeys([*range(0x202A, 0x202F), *range(0x2066, 0x206A)])
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2, "": 3}


# ---------------------------------------------------------------------------
# Reading the run
# ---------------------------------------------------------------------------


@dataclass
class _Figure:
    output_dir: str
    figure_key: str
    pdf_file: str = ""
    page: Optional[int] = None
    label: str = ""
    caption: str = ""
    status: str = ""
    status_reason: str = ""
    review: bool = False
    reasons: list[str] = field(default_factory=list)
    n_error: int = 0
    n_warning: int = 0
    flag_codes: list[str] = field(default_factory=list)
    flag_items: list[tuple[str, str, str, str]] = field(default_factory=list)  # (where, code, severity, message) of every flag in the metadata
    class_label: str = ""
    class_subtype: str = ""
    panels: list[dict[str, Any]] = field(default_factory=list)
    audit_enabled: Optional[bool] = None
    has_metadata: bool = False
    has_summary_row: bool = False
    files: dict[str, Optional[str]] = field(default_factory=dict)  # kind -> path relative to the run root
    notes: list[str] = field(default_factory=list)  # what is missing or could not be read
    vlm: Optional[Mapping[str, Any]] = None  # the vision-model cross-check block; {} when it could not be read

    @property
    def group(self) -> str:
        if self.review:
            return "review"
        return "clean" if self.status in _WITH_DATA else "nodata"


def _read_json(path: Path, notes: list[str], what: str) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        notes.append(f"{what} not found ({path.name}).")
    except (OSError, ValueError) as error:
        notes.append(f"{what} could not be read ({path.name}: {type(error).__name__}: {error}).")
    return None


def _read_summary(path: Path, notes: list[str]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except FileNotFoundError:
        notes.append("summary.csv not found: the figure list was rebuilt from the metadata files.")
    except (OSError, ValueError, csv.Error) as error:
        notes.append(f"summary.csv could not be read ({type(error).__name__}: {error}): the figure list was rebuilt from the metadata files.")
    return []


def _int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_relative(text: Any) -> Optional[str]:
    """A run-relative POSIX path, or None when the text is empty, absolute or climbs out of the run."""
    if not isinstance(text, str) or not text.strip():
        return None
    path = PurePosixPath(text.replace("\\", "/"))
    if path.is_absolute() or (path.parts and (":" in path.parts[0] or path.parts[0] == "")) or ".." in path.parts:
        return None
    return path.as_posix()


def _map(value: Any) -> Mapping[str, Any]:
    """``value`` when it is a JSON object, else an empty one (a hand-edited or foreign file)."""
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    """``value`` when it is a JSON array, else an empty list."""
    return list(value) if isinstance(value, list) else []


def _all_flags(meta: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [flag for _, flag in _placed_flags(meta)]


def _axis_place(axis: Mapping[str, Any]) -> str:
    """The name pipeline._review_reasons gives an axis: 'x axis', 'y axis', 'secondary y axis'."""
    orientation = str(axis.get("orientation") or "?")
    role = str(axis.get("role") or "primary")
    return f"{orientation} axis" if role == "primary" else f"{role} {orientation} axis"


def _placed_flags(meta: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Every flag of a figure's metadata with its place, named as in the review reasons ('panel a, series s1')."""
    placed: list[tuple[str, Any]] = [("figure", flag) for flag in _list(meta.get("flags"))]
    for panel in _list(meta.get("panels")):
        panel = _map(panel)
        name = f"panel {panel.get('panel_id') or '?'}"
        placed.extend((name, flag) for flag in _list(panel.get("flags")))
        for axis in _list(panel.get("axes")):
            axis = _map(axis)
            placed.extend((f"{name}, {_axis_place(axis)}", flag) for flag in _list(axis.get("flags")))
        for series in _list(panel.get("series")):
            series = _map(series)
            placed.extend((f"{name}, series {series.get('series_id') or '?'}", flag) for flag in _list(series.get("flags")))
    return [(where, flag) for where, flag in placed if isinstance(flag, Mapping)]


def _apply_summary(fig: _Figure, row: Mapping[str, str]) -> None:
    fig.has_summary_row = True
    fig.pdf_file = row.get("pdf_file") or fig.pdf_file
    fig.page = _int(row.get("page"))
    fig.label = row.get("figure_label") or ""
    fig.status = row.get("status") or ""
    fig.status_reason = row.get("status_reason") or ""
    fig.review = (row.get("review_recommended") or "").strip().lower() == "yes"
    fig.reasons = [code for code in (row.get("review_reasons") or "").split(";") if code]
    fig.n_error = _int(row.get("n_error_flags")) or 0
    fig.n_warning = _int(row.get("n_warning_flags")) or 0
    fig.flag_codes = [code for code in (row.get("flags") or "").split(";") if code]
    fig.class_label = row.get("class_label") or ""
    fig.class_subtype = row.get("class_subtype") or ""
    for kind in ("figure_png", "overlay", "csv", "metadata"):
        fig.files.setdefault(kind, row.get(kind) or None)


def _apply_metadata(fig: _Figure, meta: Mapping[str, Any], summary_seen: bool) -> None:
    fig.has_metadata = True
    figure = _map(meta.get("figure"))
    source = _map(meta.get("source"))
    fig.pdf_file = fig.pdf_file or str(source.get("pdf_file_name") or "")
    if fig.page is None:
        fig.page = _int(figure.get("page"))
    fig.label = fig.label or str(figure.get("figure_label") or "")
    fig.caption = str(figure.get("caption") or "")
    fig.status = str(meta.get("status") or fig.status)
    fig.status_reason = str(meta.get("status_reason") or fig.status_reason)
    if "review_recommended" in meta:
        fig.review = bool(meta.get("review_recommended"))
    if _list(meta.get("review_reasons")):
        fig.reasons = [str(reason) for reason in meta["review_reasons"]]
    classification = _map(meta.get("classification"))
    fig.class_label = fig.class_label or str(classification.get("label") or "")
    fig.class_subtype = fig.class_subtype or str(classification.get("subtype") or "")
    flags = _all_flags(meta)
    if not summary_seen:  # the same counts as summary.csv: distinct (severity, code) pairs at any level
        pairs = {(str(f.get("severity")), str(f.get("code"))) for f in flags}
        fig.n_error = sum(severity == "error" for severity, _ in pairs)
        fig.n_warning = sum(severity == "warning" for severity, _ in pairs)
    fig.flag_codes = sorted(set(fig.flag_codes) | {str(f.get("code")) for f in flags if f.get("code")})
    fig.flag_items = [
        (where, str(f.get("code")), str(f.get("severity") or _describe(str(f.get("code")))[0]), str(f.get("message") or ""))
        for where, f in _placed_flags(meta)
        if f.get("code")
    ]
    fig.panels = [panel for panel in _list(meta.get("panels")) if isinstance(panel, Mapping)]
    audit = meta.get("audit") or {}
    fig.audit_enabled = audit.get("enabled") if isinstance(audit, Mapping) else None
    outputs = _map(meta.get("outputs"))
    for kind in ("figure_png", "overlay", "csv"):
        if outputs.get(kind) and not fig.files.get(kind):
            fig.files[kind] = outputs[kind]
    if outputs.get("overlay_error"):
        fig.notes.append(f"The overlay could not be drawn: {outputs['overlay_error']}")
    if BLOCK_KEY in meta:  # read last, so that a bad block cannot cost the card anything else
        try:
            block = meta[BLOCK_KEY]
            if not isinstance(block, Mapping):
                raise TypeError(f"{BLOCK_KEY} is a {type(block).__name__}, not an object")
            fig.vlm = block
        except (AttributeError, TypeError, ValueError):
            fig.vlm = {}
            fig.notes.append(_VLM_BAD_BLOCK)


def _default_path(fig: _Figure, kind: str) -> str:
    sub, suffix = {"figure_png": ("figures", ".png"), "overlay": ("overlays", "_overlay.png"), "csv": ("data", ".csv"), "metadata": ("metadata", ".json")}[kind]
    return f"{fig.output_dir}/{sub}/{fig.figure_key}{suffix}"


def _resolve_files(fig: _Figure, run_dir: Path) -> None:
    """Keep only file paths that exist inside the run folder; say what is missing."""
    root = run_dir.resolve()
    names = {"figure_png": "Figure crop", "overlay": "Overlay image", "csv": "CSV of values", "metadata": "Metadata JSON"}
    for kind in ("figure_png", "overlay", "csv", "metadata"):
        listed = fig.files.get(kind)
        found = None
        for candidate in (_safe_relative(listed), _default_path(fig, kind)):
            if candidate is None:
                continue
            target = (run_dir / candidate).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                continue
            if target.is_file():
                found = candidate
                break
        fig.files[kind] = found
        if found is not None:
            continue
        expected = kind in ("figure_png", "metadata") or (kind == "csv" and fig.status in _WITH_DATA) or (kind == "overlay" and bool(listed))
        if expected:
            shown = listed if listed else _default_path(fig, kind)
            fig.notes.append(f"{names[kind]} not found: {shown}")


def _load(run_dir: Path) -> tuple[list[_Figure], Optional[Mapping[str, Any]], list[str]]:
    notes: list[str] = []
    manifest = _read_json(run_dir / "run_manifest.json", notes, "run_manifest.json")
    if manifest is not None and not isinstance(manifest, Mapping):
        notes.append("run_manifest.json does not hold the expected fields.")
        manifest = None
    rows = _read_summary(run_dir / "summary.csv", notes)
    figures: dict[tuple[str, str], _Figure] = {}
    for row in rows:
        key = (row.get("output_dir") or "", row.get("figure_key") or "")
        if not key[1]:
            continue
        fig = figures.setdefault(key, _Figure(output_dir=key[0], figure_key=key[1]))
        _apply_summary(fig, row)
    metadata_files = sorted(run_dir.glob("*/metadata/*.json"), key=lambda p: (p.parent.parent.name, p.name))
    by_key: dict[tuple[str, str], Path] = {(p.parent.parent.name, p.stem): p for p in metadata_files}
    if not rows and metadata_files and (run_dir / "summary.csv").is_file():
        notes.append("summary.csv holds no figure rows: the figure list was rebuilt from the metadata files.")
    for fig in figures.values():  # a metadata path listed in summary.csv wins over the conventional one
        listed = _safe_relative(fig.files.get("metadata"))
        if listed and (run_dir / listed).is_file():
            by_key[(fig.output_dir, fig.figure_key)] = run_dir / listed
    for key in sorted(by_key):
        path = by_key[key]
        fig_notes: list[str] = []
        meta = _read_json(path, fig_notes, "Metadata JSON")
        if meta is None or not isinstance(meta, Mapping) or not isinstance(meta.get("figure"), Mapping):
            if key in figures:
                figures[key].notes.extend(fig_notes or [f"Metadata JSON {path.name} does not hold the expected fields."])
            else:
                notes.append(f"{key[0]}/metadata/{path.name} could not be used: {' '.join(fig_notes) or 'it does not hold the expected fields.'}")
            continue
        fig = figures.get(key)
        if fig is None:
            fig = figures.setdefault(key, _Figure(output_dir=key[0], figure_key=key[1]))
            if rows:
                fig.notes.append("This figure has a metadata file but no row in summary.csv.")
        fig.files["metadata"] = path.relative_to(run_dir).as_posix()
        try:
            _apply_metadata(fig, meta, fig.has_summary_row)
        except (AttributeError, TypeError, ValueError) as error:  # valid JSON with an unexpected structure
            fig.notes.append(f"Metadata JSON {path.name} has an unexpected structure ({type(error).__name__}: {error}); some details may be missing from this card.")
    for fig in figures.values():
        if not fig.has_metadata:
            fig.notes.append("Metadata JSON missing or unreadable: the caption, the panels and the full review reasons are not available.")
        _resolve_files(fig, run_dir)
    return list(figures.values()), manifest, notes


def _sort_key(fig: _Figure) -> tuple[Any, ...]:
    place = (fig.pdf_file.casefold(), fig.output_dir.casefold(), fig.page if fig.page is not None else 10**9, fig.figure_key)
    if fig.group == "review":
        return (-fig.n_error, -fig.n_warning, *place)
    if fig.group == "nodata":
        return (fig.status != "failed", *place)  # failed before unsupported
    return place


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


def _clean(text: Any) -> str:
    """Text as shown on the page: bidirectional controls removed (see ``_BIDI_CONTROLS``)."""
    return ("" if text is None else str(text)).translate(_BIDI_CONTROLS)


def _e(text: Any) -> str:
    return html.escape(_clean(text), quote=True)


def _href(rel: str, run_dir: Path, page_dir: Path) -> Optional[str]:
    """URL of a run file relative to the page, percent-encoded (brackets, spaces) and HTML-escaped."""
    try:
        relative = os.path.relpath(run_dir / rel, page_dir)
    except ValueError:  # another drive on Windows: no relative path exists
        return None
    return _e(quote(Path(relative).as_posix(), safe="/"))


def _reason_parts(reason: str) -> tuple[str, str, str]:
    """(where, code, extra) of a review reason such as 'panel a, series s1: low_confidence points (3 of 9)'."""
    where, sep, what = reason.rpartition(": ")
    if not sep:
        where, what = "", reason
    code, sep, rest = what.partition(" points (")
    extra = f"{rest[:-1] if rest.endswith(')') else rest} points" if sep else ""  # '3 of 9 points'
    return where, code.strip(), extra


def _describe(code: str) -> tuple[str, str]:
    """(severity, plain description) of a flag code."""
    if code in FLAG_DEFINITIONS:
        return FLAG_DEFINITIONS[code]
    if code in _EXTRA_REASONS:
        return "warning", _EXTRA_REASONS[code]
    return "", code


def _code(code: str, severity: str = "") -> str:
    cls = f"code sev-{severity}" if severity in ("info", "warning", "error") else "code"
    title = f' title="{_e(severity)}"' if severity else ""
    return f'<code class="{cls}"{title}>{_e(code)}</code>'


def _image(rel: Optional[str], run_dir: Path, page_dir: Path, title: str, alt: str) -> str:
    href = _href(rel, run_dir, page_dir) if rel else None
    if href is None:
        return f'<figure class="shot"><div class="noimg">{_e(title)} not available</div><figcaption>{_e(title)}</figcaption></figure>'
    return (
        f'<figure class="shot"><a href="{href}" title="Open the full-size image">'
        f'<img src="{href}" loading="lazy" decoding="async" alt="{_e(alt)}"></a>'
        f"<figcaption>{_e(title)} (click for full size)</figcaption></figure>"
    )


def _group_by_code(entries: Iterable[tuple[str, str, str]]) -> list[tuple[str, list[str]]]:
    """Group (where, code, extra) by code, in order of first appearance: (code, places)."""
    groups: dict[str, list[str]] = {}
    for where, code, extra in entries:
        places = groups.setdefault(code, [])
        place = f"{where} ({extra})" if extra and where else (extra or where)
        if place and place not in places:
            places.append(place)
    return list(groups.items())


def _compact_places(places: Sequence[str]) -> str:
    """'panel a, series s1', 'panel a, series s3', 'panel c' -> 'panel a: series s1, s3; panel c'."""
    by_panel: dict[str, list[str]] = {}
    for place in places:
        head, sep, rest = place.partition(", ") if place.startswith("panel ") else (place, "", "")
        by_panel.setdefault(head, []).append(rest if sep else "")
    out = []
    for head, rests in by_panel.items():
        parts = ["whole panel" if not rest and len(rests) > 1 and head.startswith("panel ") else rest for rest in rests]
        series = [p[len("series "):] for p in parts if p.startswith("series ")]
        other = [p for p in parts if p and not p.startswith("series ")]
        named = other + ([f"series {', '.join(series)}"] if series else [])
        out.append(f"{head}: {', '.join(named)}" if named else head)
    return "; ".join(out)


def _messages(fig: _Figure, code: str, places: Optional[set[str]] = None) -> list[str]:
    """Distinct flag messages of ``code`` (at ``places`` when given), in the order they were recorded."""
    found = [message for where, c, _, message in fig.flag_items if c == code and message and (places is None or where in places)]
    return list(dict.fromkeys(found))


def _group_html(code: str, places: Sequence[str], messages: Sequence[str], severity: str = "") -> str:
    known_severity, words = _describe(code)
    severity = severity or known_severity
    where = f'<span class="where">{_e(_compact_places(places))}:</span> ' if places else ""
    shown = [m for m in messages if _clean(m).strip() and _clean(m).strip() != _clean(words).strip()]
    detail = '<ul class="msgs">' + "".join(f"<li>{_e(m)}</li>" for m in shown) + "</ul>" if shown else ""
    return f"<li>{where}{_e(words)} {_code(code, severity)}{detail}</li>"


def _reasons_html(fig: _Figure) -> str:
    """The review reasons grouped by flag code, each with its places and the recorded flag messages."""
    if not fig.reasons:
        return ""
    items = []
    for code, places in _group_by_code(_reason_parts(reason) for reason in fig.reasons):
        bare = {place.split(" (", 1)[0] for place in places}
        items.append(_group_html(code, places, _messages(fig, code, bare)))
    return '<div class="block"><h4>Why review is recommended</h4><ul class="reasons">' + "".join(items) + "</ul></div>"


def _other_warnings_html(fig: _Figure) -> str:
    """Warnings and errors of the figure that are not among its review reasons, grouped by code.

    These include caveats that say how to read the values (for example a curve that ends at the
    plot frame) and flags on parts that were not exported. Without metadata only the codes from
    summary.csv are known, so no places or messages can be shown.
    """
    reason_pairs = {(where, code) for where, code, _ in (_reason_parts(r) for r in fig.reasons)}
    reason_codes = {code for _, code in reason_pairs}
    entries: list[tuple[str, str, str]] = []
    severities: dict[str, str] = {}
    if fig.flag_items:
        for where, code, severity, _ in fig.flag_items:
            if severity not in ("warning", "error") or (where, code) in reason_pairs:
                continue  # notes, and flags already listed as a review reason at this place
            entries.append((where, code, ""))
            severities[code] = min(severities.get(code, severity), severity, key=lambda s: _SEVERITY_ORDER.get(s, 3))
    else:
        for code in fig.flag_codes:
            severity = _describe(code)[0]
            if severity in ("warning", "error") and code not in reason_codes:
                entries.append(("", code, ""))
                severities[code] = severity
    if not entries:
        return ""
    groups = sorted(_group_by_code(entries), key=lambda g: _SEVERITY_ORDER.get(severities.get(g[0], ""), 3))
    items = [_group_html(code, places, _messages(fig, code, set(places)), severities.get(code, "")) for code, places in groups]
    head = "Other warnings on this figure" if fig.reasons else "Warnings on this figure"
    note = (
        '<p class="muted">Recorded on this figure but not counted as review reasons, for example notes on how to '
        "read the values (such as a curve that ends at the plot frame), tick-label notes on an axis whose "
        "calibration rests on enough ticks, or flags on parts that were not exported.</p>"
    )
    return f'<div class="block"><h4>{head}</h4>{note}<ul class="reasons">' + "".join(items) + "</ul></div>"


def _audit_html(panel: Mapping[str, Any], audit_enabled: Optional[bool]) -> str:
    audit = panel.get("audit")
    if audit_enabled is False:
        return '<p class="audit muted">Self-check: switched off for this run.</p>'
    if not isinstance(audit, Mapping):
        return ""
    if "error" in audit:
        return f'<p class="audit">Self-check: could not run on this panel, so its series were not checked ({_e(audit.get("error"))}).</p>'
    found: list[tuple[str, Mapping[str, Any]]] = [("", flag) for flag in audit.get("panel_flags") or [] if isinstance(flag, Mapping)]
    series_flags = audit.get("series_flags") or {}
    if isinstance(series_flags, Mapping):
        for series_id in sorted(series_flags, key=str):
            found.extend((str(series_id), flag) for flag in _list(series_flags[series_id]) if isinstance(flag, Mapping))
    if not found:
        return '<p class="audit muted">Self-check: no findings on this panel (not a proof that it is correct).</p>'
    items = []
    for series_id, flag in found:
        code = str(flag.get("code") or "")
        severity = str(flag.get("severity") or _describe(code)[0])
        words = str(flag.get("message") or _describe(code)[1])
        place = f'<span class="where">series {_e(series_id)}:</span> ' if series_id else ""
        items.append(f"<li>{place}{_e(words)} {_code(code, severity)}</li>")
    return '<div class="audit"><p>Self-check findings (dotted boxes on the overlay):</p><ul>' + "".join(items) + "</ul></div>"


def _panels_html(fig: _Figure) -> str:
    if not fig.panels:
        return ""
    items = []
    for panel in fig.panels:
        name = str(panel.get("panel_id") or "?")
        printed = panel.get("printed_label")
        title = f"Panel {_e(name)}" + (f" (printed label {_e(printed)})" if printed else "")
        if panel.get("inset_of"):
            title += f", inset of {_e(panel.get('inset_of'))}"
        classification = panel.get("classification") or {}
        label = str(classification.get("label") or "") if isinstance(classification, Mapping) else ""
        subtype = str(classification.get("subtype") or "") if isinstance(classification, Mapping) else ""
        kind = _CLASS_WORDS.get(label, label or "not classified") + (f" ({subtype})" if subtype else "")
        outcome = panel.get("outcome") or {}
        state = str(outcome.get("state") or "") if isinstance(outcome, Mapping) else ""
        reason = str(outcome.get("reason") or "") if isinstance(outcome, Mapping) else ""
        state_text = _PANEL_STATE_WORDS.get(state, state or "outcome not recorded")
        line = f'<li><strong>{title}</strong>: {_e(kind)}; {_e(state_text)}'
        if reason:
            line += f'<span class="muted"> ({_e(reason)})</span>'
        line += _audit_html(panel, fig.audit_enabled) + "</li>"
        items.append(line)
    head = "Panels" if len(fig.panels) > 1 else "Panel"
    return f'<div class="block"><h4>{head}</h4><ul class="panels">' + "".join(items) + "</ul></div>"


def _vlm_flags(block: Mapping[str, Any]) -> list[tuple[str, str, Mapping[str, Any]]]:
    """(code, severity, flag) of every flag of the block that has a code."""
    out = []
    for flag in _list(block.get("flags")):
        flag = _map(flag)
        code = str(flag.get("code") or "")
        if code:
            out.append((code, str(flag.get("severity") or VLM_FLAG_DEFINITIONS.get(code, ("",))[0]), flag))
    return out


def _vlm_missing_parts(block: Mapping[str, Any]) -> list[str]:
    """The parts (reader, checker) whose answer was not applied to the figure."""
    parts = _map(block.get("parts"))
    return [mode for mode in _VLM_PARTS if _map(parts.get(mode)).get("state") != "applied"]


def _vlm_state(fig: _Figure) -> str:
    """'flagged' (checked, a warning raised), 'partly' (checked, no warning, but a part was not applied or a
    panel not paired), 'silent' (both parts applied, every panel paired, no warning) or 'unchecked'."""
    block = _map(fig.vlm)
    if block.get("checked") != "yes":
        return "unchecked"
    if any(severity == "warning" for _, severity, _ in _vlm_flags(block)):
        return "flagged"
    if _vlm_missing_parts(block) or _list(block.get("unpaired")):
        return "partly"
    return "silent"


def _vlm_partly_sentence(block: Mapping[str, Any]) -> Optional[str]:
    """The sentence that says which part of the figure the vision model did not look at (None: none)."""
    what = [f"the {mode}'s answer was not applied" for mode in _vlm_missing_parts(block)]
    n_unpaired = len(_list(block.get("unpaired")))
    if n_unpaired:
        what.append("a panel could not be paired with the model's reading" if n_unpaired == 1
                    else f"{n_unpaired} panels could not be paired with the model's reading")
    return _VLM_PARTLY.format(what="; ".join(what)) if what else None


def _vlm_not_applied(fig: _Figure) -> str:
    """Why the model's answers (or one of its two parts) were not applied to this figure, in words."""
    if fig.vlm is None:
        return _VLM_NO_BLOCK
    if not fig.vlm:
        return "the cross-check block could not be read"
    parts = _map(fig.vlm.get("parts"))
    reasons = []
    for mode in _VLM_PARTS:
        part = _map(parts.get(mode))
        if part.get("state") != "applied":
            reasons.append(f"{mode}: {part.get('reason') or part.get('state') or 'not recorded'}")
    return "; ".join(reasons)


def _vlm_record(block: Mapping[str, Any], run_dir: Path) -> tuple[Optional[str], Optional[list[Mapping[str, Any]]]]:
    """(run-relative path of the figure's full record when it is a file inside the run, its comparison items when readable)."""
    rel = _safe_relative(block.get("record"))
    if rel is None:
        return None, None
    path = run_dir / rel
    try:
        path.resolve().relative_to(run_dir.resolve())
    except ValueError:
        return None, None
    if not path.is_file():
        return None, None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return rel, None
    comparison = _map(record).get("comparison")
    return rel, ([_map(item) for item in comparison] if isinstance(comparison, list) else None)


def _vlm_value(value: Any) -> str:
    """A compared value as shown in the differences table."""
    if value is None:
        return "(none)"
    if isinstance(value, (list, tuple)):
        return ", ".join(_vlm_value(v) for v in value) or "(none)"
    return str(value)


def _vlm_html(fig: _Figure, run_dir: Path, page_dir: Path) -> str:
    """The card's vision-model cross-check block. Every text that came from the model goes through ``_e``."""
    state = _vlm_state(fig)
    out = ['<div class="block vlm"><h4>Vision-model cross-check</h4>']
    if state == "unchecked":
        out.append(f"<p>Not checked by the vision model: {_e(_vlm_not_applied(fig))}</p></div>")
        return "".join(out)
    block = _map(fig.vlm)
    verdict = block.get("verdict")
    if verdict:
        out.append(f'<p><span class="muted">Checker verdict:</span> <strong>{_e(verdict)}</strong></p>')
    else:
        out.append('<p><span class="muted">Checker verdict:</span> none</p>')
    not_applied = _vlm_not_applied(fig)
    if not_applied:
        out.append(f'<p class="muted">Not applied: {_e(not_applied)}</p>')
    record_rel, comparison = _vlm_record(block, run_dir)
    if comparison is not None:
        rows = [item for item in comparison if item.get("agree") is False]
        if rows:
            out.append("<p>Where the model's reading differs from the pipeline's:</p>")
            out.append(
                "<table><thead><tr><th>place</th><th>pipeline value</th><th>model value</th></tr></thead><tbody>"
                + "".join(
                    f"<tr><td>{_e(item.get('place'))}: {_e(item.get('what'))}</td>"
                    f"<td>{_e(_vlm_value(item.get('pipeline')))}</td><td>{_e(_vlm_value(item.get('model')))}</td></tr>"
                    for item in rows
                )
                + "</tbody></table>"
            )
    else:
        sentences = [str(s) for s in _list(block.get("differences"))]
        if sentences:
            out.append("<p>Where the model's reading differs from the pipeline's:</p>")
            out.append('<ul class="reasons">' + "".join(f"<li>{_e(s)}</li>" for s in sentences) + "</ul>")
    unpaired = [str(text) for text in _list(block.get("unpaired"))]
    if unpaired:
        out.append("<p>Panels not paired, so nothing was compared for them:</p>"
                   '<ul class="reasons">' + "".join(f"<li>{_e(t)}</li>" for t in unpaired) + "</ul>")
    items = []
    flags = _vlm_flags(block)
    for code, severity, flag in flags:
        words = VLM_FLAG_DEFINITIONS.get(code, ("", str(flag.get("message") or code)))[1]
        place = f'<span class="where">{_e(flag.get("place"))}:</span> ' if flag.get("place") else ""
        items.append(f"<li>{place}{_e(words)} {_code(code, severity)}</li>")
    if items:
        out.append('<p>Vision-model flags:</p><ul class="reasons">' + "".join(items) + "</ul>")
    findings = _map(block.get("checker_findings"))
    named = [str(text) for kind in _VLM_FINDING_KINDS for text in _list(findings.get(kind))]
    if named:
        out.append("<p>Problems the checker named:</p><ul class=\"reasons\">" + "".join(f"<li>{_e(t)}</li>" for t in named) + "</ul>")
    partly = _vlm_partly_sentence(block)
    if partly:
        out.append(f"<p><strong>{_e(partly)}</strong></p>")
    if state == "silent":
        nothing = verdict == "ok" and not flags and not named
        out.append(f"<p><strong>{_e(_VLM_SILENT if nothing else _VLM_NO_WARNING)}</strong></p>")
    out.append(f'<p class="limits">{_e(STATEMENT_OF_LIMITS)}</p>')
    href = _href(record_rel, run_dir, page_dir) if record_rel else None
    if href is not None:
        out.append(f'<p class="links"><a href="{href}">vision-model record (JSON)</a></p>')
    out.append("</div>")
    return "".join(out)


def _caption_html(caption: str) -> str:
    text = " ".join(caption.split())
    if not text:
        return '<p class="caption muted">No caption was found.</p>'
    if len(text) <= _CAPTION_CHARS:
        return f'<p class="caption">{_e(text)}</p>'
    cut = text[:_CAPTION_CHARS].rsplit(" ", 1)[0]
    return f'<details class="caption"><summary>{_e(cut)} …</summary><p>{_e(text)}</p></details>'


def _card(fig: _Figure, index: int, run_dir: Path, page_dir: Path, vlm_applied: bool = False) -> str:
    search = " ".join([fig.pdf_file, fig.output_dir, fig.figure_key, fig.label, fig.status, *fig.flag_codes, *(_reason_parts(r)[1] for r in fig.reasons)]).lower()
    title = fig.label or fig.figure_key
    badges = f'<span class="status st-{_e(fig.status or "unknown")}">{_e(fig.status or "status unknown")}</span>'
    if fig.review:
        badges += ' <span class="status st-review">review recommended</span>'
    page = f"page {fig.page}" if fig.page is not None else "page unknown"
    figure_class = _CLASS_WORDS.get(fig.class_label, fig.class_label) + (f" ({fig.class_subtype})" if fig.class_subtype else "") if fig.class_label else ""
    source = f'{_e(fig.pdf_file or fig.output_dir)} · {_e(page)} · <span class="muted">{_e(fig.figure_key)}</span>'
    vlm_attribute = f' data-vlm="{_vlm_state(fig)}"' if vlm_applied else ""
    parts = [
        f'<article class="card" id="fig{index}" data-group="{fig.group}"{vlm_attribute} data-search="{_e(search)}">',
        f'<header><h3><a class="anchor" href="#fig{index}">{_e(title)}</a> {badges}</h3><p class="src">{source}</p></header>',
        _caption_html(fig.caption) if fig.has_metadata else "",
    ]
    status_line = _STATUS_WORDS.get(fig.status, "")
    detail = f"{_e(fig.status_reason)}" if fig.status_reason else _e(status_line)
    if detail:
        parts.append(f'<p class="reason"><span class="muted">Status:</span> {detail}</p>')
    if figure_class:
        parts.append(f'<p class="reason"><span class="muted">Figure class:</span> {_e(figure_class)}</p>')
    parts.append(
        '<div class="shots">'
        + _image(fig.files.get("figure_png"), run_dir, page_dir, "Figure crop", f"Figure crop of {title}")
        + _image(fig.files.get("overlay"), run_dir, page_dir, "Overlay", f"Overlay of what was read from {title}")
        + "</div>"
    )
    parts.append(_reasons_html(fig))
    parts.append(_other_warnings_html(fig))
    parts.append(_panels_html(fig))
    if vlm_applied:
        parts.append(_vlm_html(fig, run_dir, page_dir))
    links = []
    for kind, words in (("csv", "CSV of values"), ("metadata", "metadata JSON")):
        href = _href(fig.files[kind], run_dir, page_dir) if fig.files.get(kind) else None
        if href is not None:
            links.append(f'<a href="{href}">{words}</a>')
    if links:
        parts.append('<p class="links">' + " · ".join(links) + "</p>")
    notes = fig.notes if vlm_applied else [note for note in fig.notes if note != _VLM_BAD_BLOCK]  # nothing of the stage without it
    if notes:
        parts.append('<ul class="missing">' + "".join(f"<li>{_e(note)}</li>" for note in notes) + "</ul>")
    parts.append("</article>")
    return "\n".join(part for part in parts if part)


def _swatch(colour: str, style: str = "solid", kind: str = "box") -> str:
    if kind == "line":
        return f'<span class="sw line" style="border-top:2px {style} {colour}"></span>'
    return f'<span class="sw" style="border:2px {style} {colour}"></span>'


def _key_html() -> str:
    series = "".join(f'<span class="dot" style="background:{c}"></span>' for c in _PALETTE[:6])
    audit_rows = []
    for kind in _AUDIT_KIND_ORDER:
        audit_rows.append(f"<li>{_swatch(AUDIT_COLOURS[kind], 'dotted')} {_e(_AUDIT_KIND_WORDS[kind])}</li>")
    return (
        '<details class="key" open><summary>How to read the overlay</summary><div class="keygrid"><ul>'
        f"<li>{_swatch(_PLOT_BOX_COLOUR)} green box: the plot area, the region inside the axes where values were read</li>"
        f"<li>{_swatch(_PANEL_BOX_COLOUR, 'dashed')} orange dashed box: the whole panel, with its labels</li>"
        f"<li>{_swatch(_AXIS_COLOUR, 'solid', 'line')} cyan: the axis lines found, and tick marks without a usable number</li>"
        f"<li>{_swatch(_USED_TICK_COLOUR, 'solid', 'line')} blue tick with its number: a tick label used to calibrate the axis (the number is what was read)</li>"
        f"<li>{_swatch(_REJECTED_COLOUR, 'solid', 'line')} red tick with its number: a label that was read but not used in the calibration of this axis (it disagreed with the other ticks, the labels could not be trusted for a calibration, or the scale was taken from an aligned panel)</li>"
        f"<li>{series} series: each exported series is redrawn in a strong colour chosen to differ from the printed ink, as a thin line (curves) or open circles (markers), "
        "with its id (s1, s2, …) at its end; short strokes across points are error bars</li>"
        '<li><span class="sw note"></span> pale yellow note: panel id, class, figure status, and for each axis its scale, the ticks used and rejected '
        "and the calibration residual in pixels (rms and max); “audit: n flags” counts the self-check findings</li>"
        "</ul><ul><li><strong>Dotted boxes</strong> mark places the self-check (ink audit) questions. It compares the exported series with the ink of the figure, "
        "can only add warnings and never changes a value:</li>"
        + "".join(audit_rows)
        + "</ul></div></details>"
    )


def _counts_html(figures: Sequence[_Figure], manifest: Optional[Mapping[str, Any]]) -> str:
    counts = {status: sum(f.status == status for f in figures) for status in FIGURE_STATUSES}
    other = sum(f.status not in FIGURE_STATUSES for f in figures)
    review = sum(f.review for f in figures)
    pdfs = len({f.output_dir for f in figures})
    if manifest is not None and isinstance(manifest.get("n_pdfs"), int):
        pdfs = manifest["n_pdfs"]
    cells = [("PDFs", pdfs), ("figures found", len(figures))]
    cells += [(status, counts[status]) for status in FIGURE_STATUSES]
    if other:
        cells.append(("other status", other))
    cells.append(("review recommended", review))
    html_cells = "".join(f'<div class="tot"><span class="n">{n}</span><span class="l">{_e(label)}</span></div>' for label, n in cells)
    note = ""
    if manifest is not None and isinstance(manifest.get("n_figures"), int) and manifest["n_figures"] != len(figures):
        note = f'<p class="warnbox">run_manifest.json lists {manifest["n_figures"]} figures, but {len(figures)} were found in the run folder. Some figure files may be missing.</p>'
    return f'<div class="totals">{html_cells}</div>{note}'


def _pdf_table(manifest: Optional[Mapping[str, Any]]) -> str:
    """Per-PDF counts from the manifest, shown for folder runs and for PDFs without figures."""
    records = [r for r in (manifest or {}).get("pdfs") or [] if isinstance(r, Mapping)]
    if not records or (len(records) == 1 and records[0].get("n_figures") and not records[0].get("error")):
        return ""
    rows = []
    for record in records:
        name = record.get("file_name") or record.get("output_dir") or record.get("path") or "?"
        counts = record.get("status_counts") or {}
        cells = "".join(f"<td>{_e(counts.get(status, ''))}</td>" for status in FIGURE_STATUSES)
        error = f' <span class="muted">({_e(record["error"])})</span>' if record.get("error") else ""
        rows.append(f"<tr><td>{_e(name)}{error}</td><td>{_e(record.get('n_figures', ''))}</td>{cells}</tr>")
    head = "".join(f"<th>{_e(s)}</th>" for s in FIGURE_STATUSES)
    return f'<details class="pdfs"><summary>Per PDF ({len(records)})</summary><table><thead><tr><th>PDF</th><th>figures</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></details>'


_CSS = """
:root{color-scheme:light dark;--bg:#fbfbf9;--fg:#1d1d1b;--muted:#66645e;--card:#ffffff;--line:#d9d7d0;--accent:#2b5f8a;
--rev:#9a3412;--rev-bg:#fdebd8;--ok:#1f6b3a;--ok-bg:#e1f2e6;--part:#5b4a00;--part-bg:#f3ecc8;--no:#4b5563;--no-bg:#eceae5;--err:#b42318;--warn:#a15c00;--note:#fff8c5}
@media (prefers-color-scheme:dark){:root{--bg:#18191b;--fg:#e6e4df;--muted:#a3a19b;--card:#222326;--line:#3a3b3f;--accent:#8fbbe0;
--rev:#f6ad7b;--rev-bg:#4a2a17;--ok:#8fd6a5;--ok-bg:#1c3a27;--part:#e8d68a;--part-bg:#3d3714;--no:#c4c7cc;--no-bg:#33353a;--err:#ff9b8f;--warn:#f0c060;--note:#5a5320}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 60px;overflow-wrap:anywhere}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.2rem;margin:28px 0 4px}h3{font-size:1.05rem;margin:0}h4{font-size:.92rem;margin:10px 0 4px}
a{color:var(--accent)}code{font:12px/1.4 ui-monospace,Consolas,monospace}
.muted{color:var(--muted)}.lead{max-width:62em}
.must{border-left:4px solid var(--warn);padding:6px 12px;background:var(--card);max-width:62em}
.must p{margin:4px 0}
.totals{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
.tot{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 12px;min-width:90px}
.tot .n{display:block;font-size:1.3rem;font-weight:600}.tot .l{font-size:.82rem;color:var(--muted)}
.warnbox,.runnotes{border:1px solid var(--warn);border-radius:6px;padding:6px 12px;background:var(--card)}
details.key,details.pdfs{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:12px 0}
details summary{cursor:pointer;font-weight:600}
.keygrid{display:grid;grid-template-columns:1fr 1fr;gap:4px 24px}.keygrid ul{margin:6px 0;padding-left:0;list-style:none}.keygrid li{margin:4px 0}
.sw{display:inline-block;width:22px;height:12px;vertical-align:middle;margin-right:4px;background:#fff;box-shadow:0 0 0 2px #fff}.sw.line{height:0;margin-bottom:3px}
.sw.note{background:#ffffcc;border:1px solid #d6d08a}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:2px;vertical-align:middle}
table{border-collapse:collapse;margin-top:6px;font-size:.9rem}td,th{border-bottom:1px solid var(--line);padding:3px 10px;text-align:left}
#filters{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 0;display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center}
#filters label{white-space:nowrap}#filters input[type=search]{font:inherit;padding:3px 8px;min-width:16em;border:1px solid var(--line);border-radius:4px;background:var(--card);color:var(--fg)}
[hidden]{display:none!important}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:12px 0;scroll-margin-top:150px}
details.pdfs{overflow-x:auto}
.card .src{margin:2px 0 6px;color:var(--fg);font-size:.9rem}.anchor{color:inherit;text-decoration:none}
.status{display:inline-block;font-size:.75rem;font-weight:600;border-radius:10px;padding:1px 8px;vertical-align:middle;background:var(--no-bg);color:var(--no)}
.st-digitized{background:var(--ok-bg);color:var(--ok)}.st-partial{background:var(--part-bg);color:var(--part)}.st-review{background:var(--rev-bg);color:var(--rev)}
.caption{margin:4px 0;max-width:70em;font-size:.92rem}.caption summary{font-weight:400;cursor:pointer}
.reason{margin:2px 0;font-size:.9rem}
.shots{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:8px 0}
.shot{margin:0}.shot img{display:block;width:100%;height:auto;max-height:440px;object-fit:contain;background:#fff;border:1px solid var(--line)}
.shot figcaption{font-size:.8rem;color:var(--muted)}
.noimg{display:flex;align-items:center;justify-content:center;min-height:120px;border:1px dashed var(--line);color:var(--muted)}
ul.reasons,ul.panels{margin:2px 0;padding-left:20px}ul.reasons li,ul.panels li{margin:2px 0}ul.msgs{margin:0;padding-left:18px;font-size:.88rem;color:var(--muted)}
.where{color:var(--muted)}
.code{color:var(--muted);font-size:11px;border:1px solid var(--line);border-radius:3px;padding:0 3px;margin-left:2px}
.sev-error{color:var(--err);border-color:var(--err)}.sev-warning{color:var(--warn)}
.audit{margin:2px 0 4px;font-size:.88rem}.audit p{margin:2px 0}.audit ul{margin:0;padding-left:18px}
.links{margin:6px 0 0}.missing{margin:6px 0 0;padding-left:20px;color:var(--err);font-size:.88rem}
@media (max-width:760px){.shots,.keygrid{grid-template-columns:1fr}}
"""

_JS = """
(function(){
var bar=document.getElementById('filters');if(!bar)return;bar.hidden=false;
var cards=[].slice.call(document.querySelectorAll('article.card'));
var groups=[].slice.call(document.querySelectorAll('section.group'));
var box=document.getElementById('q'),shown=document.getElementById('shown');
function apply(){
var pick=bar.querySelector('input[name=show]:checked'),want=pick?pick.value:'all',q=box.value.trim().toLowerCase(),n=0;
cards.forEach(function(c){var ok=(want==='all'||c.getAttribute('data-group')===want)&&(!q||c.getAttribute('data-search').indexOf(q)>=0);c.hidden=!ok;if(ok)n++;});
groups.forEach(function(g){g.hidden=!g.querySelector('article.card:not([hidden])');});
shown.textContent=n+' of '+cards.length+' figures shown';}
bar.addEventListener('change',apply);box.addEventListener('input',apply);apply();
})();
"""

# Only on a run with the vision-model stage: the block of each card and the second filter.
_CSS_VLM = """
.vlm{border-top:1px solid var(--line);margin-top:8px}
.vlm p{margin:2px 0;font-size:.9rem}.vlm table{margin:2px 0 6px}.vlm td{vertical-align:top}
.vlm .limits{color:var(--muted);font-size:.85rem;max-width:62em}
.card[data-vlm=flagged] .vlm h4{color:var(--warn)}
"""
_VLM_FILTER = (
    "<strong>Vision model:</strong>"
    '<label><input type="radio" name="vlm" value="all" checked> all</label>'
    '<label><input type="radio" name="vlm" value="flagged"> model flagged</label>'
    '<label><input type="radio" name="vlm" value="partly"> checked only in part</label>'
    '<label><input type="radio" name="vlm" value="silent"> model raised no warning flag, not verified</label>'
    '<label><input type="radio" name="vlm" value="unchecked"> not checked</label>'
)


def _with_vlm_filter(script: str) -> str:
    """``script`` with the card visibility test also asking for the picked vision-model state."""
    anchor = "var ok=(want==='all'||c.getAttribute('data-group')===want)&&(!q||c.getAttribute('data-search').indexOf(q)>=0);"
    if script.count(anchor) != 1:
        raise RuntimeError("review page script: the visibility test to extend was not found exactly once")
    extended = (
        "var vp=bar.querySelector('input[name=vlm]:checked'),wantVlm=vp?vp.value:'all',ok="
        + anchor[len("var ok="):-1]
        + " && (wantVlm === 'all' || c.getAttribute('data-vlm') === wantVlm);"
    )
    return script.replace(anchor, extended)


_JS_VLM = _with_vlm_filter(_JS)


def _page(
    run_dir: Path, page_dir: Path, figures: list[_Figure], manifest: Optional[Mapping[str, Any]], notes: list[str], vlm_applied: bool = False
) -> str:
    name = run_dir.resolve().name or "run"
    out: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Figure review: {_e(name)}</title>",
        f"<style>{_CSS}</style>",
        f"<style>{_CSS_VLM}</style>" if vlm_applied else None,
        "</head>",
        "<body>",
        "<main>",
        f"<h1>Figure review: {_e(name)}</h1>",
        '<p class="lead">This page lists every figure that chromfig found in this run, with the image it read, an overlay of what it read, '
        "and the reasons to check it. It was made from the files in this folder only; nothing was re-computed. "
        "Click an image to open it at full size.</p>",
        f'<div class="must"><p><strong>{_e(NUMBERS_SENTENCE)}</strong></p><p><strong>{_e(AUDIT_SENTENCE)}</strong></p>'
        + (f"<p><strong>{_e(STATEMENT_OF_LIMITS)}</strong></p>" if vlm_applied else "")
        + "</div>",
        _counts_html(figures, manifest),
    ]
    selection = ((manifest or {}).get("run") or {}).get("selection") if isinstance((manifest or {}).get("run"), Mapping) else None
    if isinstance(selection, Mapping) and (selection.get("pages") or selection.get("figure")):
        out.append(f'<p class="muted">This run was limited to pages {_e(selection.get("pages") or "all")}, figure {_e(selection.get("figure") or "all")}.</p>')
    if notes:
        out.append('<div class="runnotes"><strong>Missing or unreadable run files</strong><ul>' + "".join(f"<li>{_e(n)}</li>" for n in notes) + "</ul></div>")
    out.append(_pdf_table(manifest))
    out.append(
        '<details class="key"><summary>What the statuses mean</summary><ul>'
        + "".join(f"<li><strong>{_e(s)}</strong>: {_e(_STATUS_WORDS[s])}</li>" for s in FIGURE_STATUSES if s in _STATUS_WORDS)
        + "<li><strong>review recommended</strong>: a warning or error puts an exported value in doubt, or a plot may have been missed; "
        "look at the overlay before using the values</li></ul></details>"
    )
    out.append(_key_html())
    if not figures:
        out.append("<h2>No figures</h2><p>No figure was found in this run folder (no summary rows and no metadata files).</p>")
    else:
        out.append(
            '<div id="filters" hidden><strong>Show:</strong>'
            '<label><input type="radio" name="show" value="all" checked> all</label>'
            '<label><input type="radio" name="show" value="review"> needs review</label>'
            '<label><input type="radio" name="show" value="clean"> no review reason</label>'
            '<label><input type="radio" name="show" value="nodata"> unsupported or failed</label>'
            + (_VLM_FILTER if vlm_applied else "")
            + '<label>Filter: <input type="search" id="q" placeholder="PDF name or flag code"></label>'
            '<span id="shown" class="muted"></span></div>'
            '<noscript><p class="muted">JavaScript is off: all figures are shown, without filtering.</p></noscript>'
        )
        ordered = sorted(figures, key=lambda f: ({"review": 0, "clean": 1, "nodata": 2}[f.group], _sort_key(f)))
        index = 0
        for group, heading, explain in _GROUPS:
            members = [f for f in ordered if f.group == group]
            if not members:
                continue
            out.append(f'<section class="group" data-group="{group}"><h2>{_e(heading)} ({len(members)})</h2><p class="muted">{_e(explain)}</p>')
            for fig in members:
                index += 1
                out.append(_card(fig, index, run_dir, page_dir, vlm_applied))
            out.append("</section>")
    out += ["</main>", f"<script>{_JS_VLM if vlm_applied else _JS}</script>", "</body>", "</html>", ""]
    return "\n".join(part for part in out if part is not None)


def write_review_page(run_dir: PathLike, output: Optional[PathLike] = None) -> Path:
    """Write the review page of a finished run and return its path.

    ``run_dir`` is the output folder of ``chromfig run`` (one PDF or a folder of PDFs).
    ``output`` defaults to ``<run_dir>/review.html``. Raises ``FileNotFoundError`` only
    when ``run_dir`` is not a directory; missing files inside it are reported on the page.
    """
    run = Path(run_dir)
    if not run.is_dir():
        raise FileNotFoundError(f"run folder not found: {run}")
    target = Path(output) if output is not None else run / PAGE_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    figures, manifest, notes = _load(run)
    vlm_applied = (run / MANIFEST_PATH).is_file()  # vlm/vlm_manifest.json: chromfig vlm apply was run here
    text = _page(run, target.parent, figures, manifest, notes, vlm_applied)
    target.write_bytes(text.encode("utf-8"))
    return target
