"""Score the figure-type rules against the visual census in ``validation/gold``.

The census records, per panel, the axis titles, printed tick labels, scales, series kinds and a
class, as read by a model from rendered pages. ``simulated_panel`` builds the ``Panel`` that a
perfect axis reader and series extractor would produce from that reading. The census class,
subtype, notes and difficulties are never given to the classifier, and captions come from the
PDF through ``locate_figures``. Series carry no coordinates, so slope evidence and the peak-shape
test of a chromatographic trace are unavailable: a census kind of ``continuous`` stands for a trace
by its type alone (``classify._is_trace``), and no marker series counts as dense. A ``dashed_or_dotted``
line counts as a trace too, unless the panel also has marker series: it is then taken as a fitted line.
A score therefore measures the axis and text rules, not OCR, axis detection or series extraction.

``split`` selects the PDFs and is required. Only the entries of that split are returned to the
caller: tuning and debugging must use ``dev``, and ``holdout`` is for the final measurement
(``holdout_touched`` holds papers used during development, not out-of-sample). The split names and
checks are those of ``evaluate.load_census_split``; a PDF listed in two splits is refused.

Run::

    python -m chromfig.benchmark.census_classify --split dev

Without ``--pdf-dir`` the folders from ``default_pdf_dirs`` are used. Figures whose PDF is not
found are classified from their census axes alone and are reported as having no caption.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pymupdf

from ..classify import classify_figure
from ..figures import locate_figures
from ..models import Axis, AxisCalibration, FigureCandidate, Panel, Series, Tick
from ..ocr import OcrEngine
from ..textparse import parse_axis_title, parse_tick_label

# ``SPLITS`` is ``evaluate.CENSUS_SPLITS`` itself, read on first use (module ``__getattr__`` below): ``evaluate``
# imports this module, so it cannot be imported here while this module loads.
ROW_CLASSES = ("chromatogram", "critical_diagram", "calibration_curve", "other")
PREDICTED_LABELS = ("chromatogram", "critical_diagram", "other", "uncertain")

_SERIES_TYPES = {
    "continuous": "continuous_curve",
    "dashed_or_dotted": "continuous_curve",
    "markers_with_line": "measured_marker",
    "markers_only": "measured_marker",
    "fitted_line": "fitted_line",
    "other": "other_line",
}
_FIGURE_NUMBER = re.compile(r"S?\d+[A-Za-z]?")


def _splits() -> tuple[str, ...]:
    from .evaluate import CENSUS_SPLITS

    return CENSUS_SPLITS


def __getattr__(name: str) -> Any:
    if name == "SPLITS":
        return _splits()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def default_gold_dir() -> Path:
    """``validation/gold`` of the source tree."""
    return Path(__file__).resolve().parents[3] / "validation" / "gold"


def default_pdf_dirs() -> list[Path]:
    """The test PDFs and the wider corpus, for a repository checkout or a worktree of it.

    The environment variable ``CHROMFIG_PDF_DIRS`` (``os.pathsep``-separated) replaces
    the search, for copies of the project that live outside the repository.
    """
    override = os.environ.get("CHROMFIG_PDF_DIRS")
    if override:
        return [Path(part) for part in override.split(os.pathsep) if part and Path(part).is_dir()]
    package_root = Path(__file__).resolve().parents[3].parent
    full_set = Path("Dataset Papers") / "Full-Set"
    candidates = [package_root / "data", package_root / full_set, package_root.parents[2] / full_set]
    return [path for path in candidates if path.is_dir()]


def load_census(split: str, gold_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """Return the census entries of one split, sorted by PDF name.

    ``split.json`` is read first; entries of PDFs outside the requested split are discarded
    by their ``pdf`` key alone, and nothing else in them is examined.
    The split names and the checks are those of ``evaluate.load_census_split``: an unknown split, or a PDF
    listed in more than one split of ``split.json``, is refused with ``ValueError``.
    """
    from .evaluate import load_census_split

    gold = Path(gold_dir) if gold_dir is not None else default_gold_dir()
    census_files = [path for path in sorted(gold.iterdir()) if path.name.startswith("census_") and path.suffix == ".json"]
    return load_census_split(census_files, gold / "split.json", split)


def _simulated_axis(
    orientation: str, side: str, title: Optional[str], scale: Optional[str], tick_labels: Optional[Sequence[Any]], role: str = "primary"
) -> Axis:
    """An axis as printed: title, tick labels parsed to numbers, and the scale when it is numeric."""
    ticks: list[Tick] = []
    for index, raw in enumerate(tick_labels or []):
        parsed = parse_tick_label(str(raw))
        ticks.append(Tick(pos=float(index), label=str(raw), value=None if parsed is None else parsed.value, label_source="census"))
    axis = Axis(orientation=orientation, side=side, role=role, ticks=ticks, title_raw=title, title_source="census" if title else None)
    if title:
        parsed_title = parse_axis_title(title)
        axis.quantity, axis.unit, axis.multiplier, axis.is_log_quantity = (
            parsed_title.quantity,
            parsed_title.unit,
            parsed_title.multiplier,
            parsed_title.is_log,
        )
    if any(t.value is not None for t in ticks) and scale in ("linear", "log"):
        axis.calibration = AxisCalibration(scale="log10" if scale == "log" else "linear", slope=1.0, intercept=0.0, method="census_simulated")
    return axis


def simulated_panel(census_panel: Mapping[str, Any], use_series_labels: bool = True) -> Panel:
    """Build the panel a perfect reader would produce, using printed information only.

    Set ``use_series_labels`` to False to withhold the census's series identities, which is
    closer to a run where legends were not found.
    """
    x_title, y_title = census_panel.get("x_label"), census_panel.get("y_label")
    x_ticks, y_ticks = census_panel.get("x_tick_labels") or [], census_panel.get("y_tick_labels") or []
    second_title, second_ticks = census_panel.get("secondary_y_label"), census_panel.get("secondary_y_tick_labels") or []
    panel_id = str(census_panel.get("panel_id") or "main")
    panel = Panel(panel_id=panel_id, printed_label=None if panel_id == "main" else panel_id)
    if x_title or x_ticks or census_panel.get("x_scale") not in (None, "none", "unknown"):
        panel.axes.append(_simulated_axis("x", "bottom", x_title, census_panel.get("x_scale"), x_ticks))
    if y_title or y_ticks or census_panel.get("y_scale") not in (None, "none", "unknown"):
        panel.axes.append(_simulated_axis("y", "left", y_title, census_panel.get("y_scale"), y_ticks))
    if second_title or second_ticks:
        panel.axes.append(_simulated_axis("y", "right", second_title, "linear", second_ticks, role="secondary"))
    entries = census_panel.get("series") or []
    # A dashed or dotted line beside data markers is a fit or a guide to the eye, not a trace: without
    # coordinates it would otherwise count as a chromatographic trace by its type (classify._is_trace).
    with_markers = any(str(e.get("kind")) in ("markers_only", "markers_with_line") for e in entries)
    for index, entry in enumerate(entries, start=1):
        label = entry.get("label") if use_series_labels else None
        kind = _SERIES_TYPES.get(str(entry.get("kind")), "other_line")
        if entry.get("kind") == "dashed_or_dotted" and with_markers:
            kind = "fitted_line"
        panel.series.append(Series(series_id=f"s{index}", series_type=kind, u=np.zeros(0), v=np.zeros(0), label=label))
    panel.legend_entries = [{"label": s.label, "series_id": s.series_id} for s in panel.series if s.label]
    return panel


def _figure_key(label: Optional[str]) -> Optional[tuple[str, str]]:
    """Kind and number of a figure label, e.g. ``("fig", "3")`` for "FIGURE 3"."""
    if not label:
        return None
    number = _FIGURE_NUMBER.search(label)
    return None if number is None else ("scheme" if "scheme" in label.lower() else "fig", number.group(0))


def match_candidate(candidates: Sequence[FigureCandidate], census_figure: Mapping[str, Any]) -> Optional[FigureCandidate]:
    """The located figure with the census figure's label, on the census page if possible."""
    key = _figure_key(census_figure.get("figure_id"))
    if key is None:
        return None
    hits = [c for c in candidates if c.figure_number and ("scheme" if c.is_scheme else "fig", c.figure_number) == key]
    if not hits:
        return None
    page = census_figure.get("page")
    return min(hits, key=lambda c: (abs(c.page_number - page) if page is not None else 0, c.bbox_pt[1], c.bbox_pt[0]))


def _unlocated_candidate(pdf_name: str, census_figure: Mapping[str, Any]) -> FigureCandidate:
    """A candidate without caption for a census figure that was not located in the PDF."""
    figure_id = str(census_figure["figure_id"])
    return FigureCandidate(
        figure_key=figure_id,
        pdf_path=pdf_name,
        page_number=census_figure.get("page", 0),
        page_size_pt=(0.0, 0.0),
        bbox_pt=(0.0, 0.0, 0.0, 0.0),
        is_scheme="scheme" in figure_id.lower(),
    )


def locate_candidates(name: str, pdf_dirs: Sequence[Path], ocr: Any = None) -> Optional[list[FigureCandidate]]:
    """``locate_figures`` for a PDF found by name in ``pdf_dirs``, or None if it is missing."""
    for directory in pdf_dirs:
        path = Path(directory) / name
        if path.is_file():
            doc = pymupdf.open(str(path))
            try:
                return locate_figures(doc, path, None, ocr=ocr)
            finally:
                doc.close()
    return None


@dataclass
class PanelOutcome:
    pdf: str
    figure_id: str
    page: int
    panel_id: str
    census_class: str
    expected: str  # census class mapped to models.CLASS_LABELS
    predicted: str
    predicted_subtype: Optional[str]
    x_label: Optional[str]
    y_label: Optional[str]
    evidence: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected


@dataclass
class FigureOutcome:
    pdf: str
    figure_id: str
    page: int
    expected: str
    predicted: str
    predicted_subtype: Optional[str]
    caption_found: bool


@dataclass
class CensusEvaluation:
    split: str
    use_series_labels: bool
    panels: list[PanelOutcome] = field(default_factory=list)
    figures: list[FigureOutcome] = field(default_factory=list)
    missing_pdfs: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


def expected_label(census_class: str) -> str:
    """Map a census class to an output label; a calibration curve is ``other``."""
    return "other" if census_class == "calibration_curve" else census_class


def expected_figure_label(census_classes: Sequence[str]) -> str:
    """Figure label by the convention of benchmark/generate.py and docs/DEFINITIONS.md."""
    labels = {expected_label(c) for c in census_classes}
    for name in ("critical_diagram", "chromatogram"):
        if name in labels:
            return name
    return "other" if labels <= {"other"} else "uncertain"


def _provenance(gold_dir: Optional[Path], pdf_dirs: Sequence[Path], ocr: Any, candidates: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Inputs that a reader needs to reproduce a run."""
    try:
        package_version = version("chromfig")
    except PackageNotFoundError:
        package_version = "unknown"
    return {
        "chromfig_version": package_version,
        "gold_dir": str(Path(gold_dir) if gold_dir is not None else default_gold_dir()),
        "pdf_dirs": [str(path) for path in pdf_dirs],
        "ocr_used": ocr is not None,
        "candidates_supplied": candidates is not None,
    }


def evaluate_census(
    split: str,
    pdf_dirs: Sequence[Path],
    gold_dir: Optional[Path] = None,
    ocr: Any = None,
    use_series_labels: bool = True,
    candidates_by_pdf: Optional[Mapping[str, list[FigureCandidate]]] = None,
) -> CensusEvaluation:
    """Classify every census panel of ``split`` and compare with the census class.

    ``candidates_by_pdf`` may supply located figures per PDF name instead of locating them again.
    A figure with no located counterpart is classified without a caption and is counted as such.
    """
    provenance = _provenance(gold_dir, pdf_dirs, ocr, candidates_by_pdf)
    result = CensusEvaluation(split=split, use_series_labels=use_series_labels, provenance=provenance)
    for entry in load_census(split, gold_dir):
        name = entry["pdf"]
        if candidates_by_pdf is not None and name in candidates_by_pdf:
            candidates: Optional[list[FigureCandidate]] = candidates_by_pdf[name]
        else:
            candidates = locate_candidates(name, pdf_dirs, ocr)
        if candidates is None:
            result.missing_pdfs.append(name)
            candidates = []
        for figure in entry["figures"]:
            census_panels = figure.get("panels") or []
            if not census_panels:
                continue
            cand = match_candidate(candidates, figure)
            caption_found = cand is not None and bool(cand.caption.strip())
            if cand is None:
                cand = _unlocated_candidate(name, figure)
            panels = [simulated_panel(p, use_series_labels) for p in census_panels]
            summary = classify_figure(panels, cand)
            for panel, census in zip(panels, census_panels):
                got = panel.classification
                result.panels.append(
                    PanelOutcome(
                        pdf=name,
                        figure_id=str(figure["figure_id"]),
                        page=figure.get("page", 0),
                        panel_id=panel.panel_id,
                        census_class=census["class"],
                        expected=expected_label(census["class"]),
                        predicted=got.label,
                        predicted_subtype=got.subtype,
                        x_label=census.get("x_label"),
                        y_label=census.get("y_label"),
                        evidence=got.evidence,
                        conflicts=got.conflicts,
                    )
                )
            result.figures.append(
                FigureOutcome(
                    pdf=name,
                    figure_id=str(figure["figure_id"]),
                    page=figure.get("page", 0),
                    expected=expected_figure_label([p["class"] for p in census_panels]),
                    predicted=summary.label,
                    predicted_subtype=summary.subtype,
                    caption_found=caption_found,
                )
            )
    return result


def confusion_matrix(evaluation: CensusEvaluation) -> dict[str, dict[str, int]]:
    """Panel counts, rows by census class and columns by predicted label."""
    counts = Counter((p.census_class, p.predicted) for p in evaluation.panels)
    return {row: {col: counts[(row, col)] for col in PREDICTED_LABELS} for row in ROW_CLASSES}


def _rate(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} = {numerator / denominator:.3f}" if denominator else f"{numerator}/0"


def _format_matrix(rows: Sequence[str], columns: Sequence[str], counts: Mapping[tuple[str, str], int]) -> list[str]:
    width = max(len(r) for r in rows) + 2
    cell = max(len(c) for c in columns) + 2
    lines = [" " * width + "".join(c.rjust(cell) for c in columns)]
    for row in rows:
        lines.append(row.ljust(width) + "".join(str(counts[(row, col)]).rjust(cell) for col in columns))
    return lines


def _describe(outcome: PanelOutcome) -> str:
    subtype = f"/{outcome.predicted_subtype}" if outcome.predicted_subtype else ""
    decisive = [e for e in outcome.evidence if not e.startswith(("x_title", "y_title"))][:4]
    return (
        f"{outcome.pdf[:24]} | {outcome.figure_id} p{outcome.page} [{outcome.panel_id}] | census={outcome.census_class} -> {outcome.predicted}{subtype} "
        f"| x={outcome.x_label!r} y={outcome.y_label!r} | {'; '.join(decisive)}"
    )


def format_report(evaluation: CensusEvaluation, max_listed: Optional[int] = None) -> str:
    """Confusion matrices, rates and the list of panels that were not classified correctly."""
    panels, figures = evaluation.panels, evaluation.figures
    n_pdfs = len({p.pdf for p in panels})
    n_captions = sum(f.caption_found for f in figures)
    lines = [
        f"Census classification, split={evaluation.split}, series labels={'census' if evaluation.use_series_labels else 'withheld'}",
        f"{n_pdfs} PDFs, {len(figures)} figures, {len(panels)} panels; captions found for {n_captions}/{len(figures)} figures",
        f"Provenance: {json.dumps(evaluation.provenance, ensure_ascii=False)}",
    ]
    if evaluation.missing_pdfs:
        lines.append(f"PDFs not found (no captions used): {', '.join(evaluation.missing_pdfs)}")
    lines.extend(["", "Panel level: rows = census class, columns = predicted label"])
    panel_counts = Counter((p.census_class, p.predicted) for p in panels)
    lines.extend(_format_matrix(ROW_CLASSES, PREDICTED_LABELS, panel_counts))
    correct = sum(p.correct for p in panels)
    uncertain = sum(p.predicted == "uncertain" for p in panels)
    decided = [p for p in panels if p.predicted != "uncertain"]
    lines.append("")
    lines.append(f"Label accuracy (uncertain counts as wrong): {_rate(correct, len(panels))}")
    lines.append(f"Accuracy of decided panels: {_rate(sum(p.correct for p in decided), len(decided))}")
    lines.append(f"Uncertain panels: {_rate(uncertain, len(panels))}")
    calibration = [p for p in panels if p.census_class == "calibration_curve"]
    named_cal = sum(p.predicted_subtype == "calibration_curve" for p in calibration)
    lines.append(f"Calibration curves given subtype calibration_curve: {_rate(named_cal, len(calibration))}")
    lines.extend(["", "Figure level: rows = expected figure label, columns = predicted label"])
    figure_counts = Counter((f.expected, f.predicted) for f in figures)
    figure_rows = ("chromatogram", "critical_diagram", "other")
    lines.extend(_format_matrix(figure_rows, PREDICTED_LABELS, figure_counts))
    lines.append(f"Figure label accuracy: {_rate(sum(f.expected == f.predicted for f in figures), len(figures))}")
    wrong = [p for p in panels if not p.correct and p.predicted != "uncertain"]
    unresolved = [p for p in panels if p.predicted == "uncertain"]
    lines.extend(["", f"Decided panels with the wrong label: {len(wrong)}"])
    lines.extend(_describe(p) for p in (wrong if max_listed is None else wrong[:max_listed]))
    lines.extend(["", f"Panels left uncertain: {len(unresolved)}"])
    lines.extend(_describe(p) for p in (unresolved if max_listed is None else unresolved[:max_listed]))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point: prints the report and optionally writes JSON outcomes."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=_splits())
    parser.add_argument("--pdf-dir", action="append", type=Path, default=None, help="folder holding the PDFs (repeatable)")
    parser.add_argument("--gold-dir", type=Path, default=None)
    parser.add_argument("--no-series-labels", action="store_true", help="withhold census series identities")
    parser.add_argument("--no-ocr", action="store_true", help="locate figures from the text layer only")
    parser.add_argument("--max-listed", type=int, default=None, help="limit the listed panels per category")
    parser.add_argument("--json", type=Path, default=None, help="write per-panel outcomes to this file")
    args = parser.parse_args(argv)
    engine = None
    if not args.no_ocr:
        engine = OcrEngine()
        engine = engine if engine.available else None
    pdf_dirs = args.pdf_dir if args.pdf_dir else default_pdf_dirs()
    evaluation = evaluate_census(args.split, pdf_dirs, args.gold_dir, ocr=engine, use_series_labels=not args.no_series_labels)
    sys.stdout.write(format_report(evaluation, args.max_listed) + "\n")
    if args.json is not None:
        args.json.write_text(json.dumps(asdict(evaluation), indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
