#!/usr/bin/env python3
"""Collect the output of a ``chromfig run`` into CSV tables and an Excel workbook.

chromfig writes, per figure, a CSV of digitized points (``<pdf>/data/<key>.csv``) and a metadata
JSON file (``<pdf>/metadata/<key>.json``) with the axis titles, units, scales, tick labels, series
and flags. This script reads a finished run folder and writes

* one table of points per PDF, each row with its figure, status, review flag and axis titles;
* four index tables made from the JSON files: figures, panels, axes and series.

It only reads the run folder and never changes a value: numbers are copied as written by the
pipeline. Every value stays what the pipeline calls a digitized estimate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

__version__ = "1.0.0"

# Limits of the xlsx format.
EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_CELL_CHARS = 32_767
SHEET_NAME_MAX = 31
INDEX_SHEETS = ("README", "figures", "panels", "axes", "series")
RESERVED_SHEET_NAMES = INDEX_SHEETS + ("History",)  # Excel refuses a sheet named History

# Columns stored as numbers in the workbook, by name. Everything else is stored as text.
INT_COLUMNS = frozenset({
    "page", "point_index", "n_panels", "n_panels_with_data", "n_series", "n_points", "n_series_not_exported",
    "n_warning_flags", "n_error_flags", "n_rows_in_csv", "n_axes", "n_ticks_used", "n_ticks_rejected",
})
FLOAT_COLUMNS = frozenset({
    "x", "y", "y_err_low", "y_err_high", "x_err_low", "x_err_high", "x_px", "y_px",
    "class_score", "render_dpi", "deskew_deg",
})
_ILLEGAL_SHEET_CHARS = re.compile(r"[\\/?*:]")
_ILLEGAL_CELL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")  # control characters XML cannot hold
_PLAIN_INTEGER = re.compile(r"[+-]?\d+")
_PLAIN_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")

# Columns this script adds to every row of points, before and after the pipeline's own columns.
FIGURE_COLUMNS = ("pdf_file", "page", "figure_label", "figure_status", "review_recommended")
AXIS_COLUMNS = ("x_axis_title", "x_scale", "y_axis_title", "y_scale")

FIGURE_EXTRA_COLUMNS = ("caption", "n_rows_in_csv", "problems")
PANEL_COLUMNS = (
    "pdf_file", "page", "figure_label", "figure_key", "panel_id", "printed_label", "inset_of", "state",
    "exported", "reason", "class_label", "class_subtype", "class_score", "n_axes", "n_series",
    "flags_error", "flags_warning", "flags_info",
)
AXES_COLUMNS = (
    "pdf_file", "page", "figure_label", "figure_key", "panel_id", "orientation", "side", "role",
    "title_raw", "quantity", "unit", "scale", "is_log_quantity", "multiplier", "multiplier_value_factor",
    "labelled_min", "labelled_max", "n_ticks_used", "n_ticks_rejected", "tick_labels_used",
    "tick_labels_rejected", "calibration_method", "rms_px", "slope", "intercept", "title_source",
    "title_conf", "flags_error", "flags_warning", "flags_info",
)
SERIES_COLUMNS = (
    "pdf_file", "page", "figure_label", "figure_key", "panel_id", "series_id", "label", "label_source",
    "series_type", "y_axis_role", "y_is_relative", "extraction", "n_points", "n_rows_in_csv",
    "x_min", "x_max", "y_min", "y_max", "color_rgb", "line_style", "marker_shape", "marker_filled",
    "flags_error", "flags_warning", "flags_info",
)
UNKNOWN_FACTOR = "unknown"  # the pipeline's word for a printed multiplier whose direction is not known
TICK_SEPARATOR = " | "


class RunError(Exception):
    """The folder is not a chromfig run that can be read."""


@dataclass
class Figure:
    """One row of summary.csv with its metadata file and what was found in its data CSV."""

    summary: dict[str, str]
    meta: Optional[dict[str, Any]] = None
    csv_path: Optional[Path] = None  # None when the figure has no data file
    header: list[str] = field(default_factory=list)
    n_rows: int = 0
    series_rows: Counter = field(default_factory=Counter)  # (panel_id, series_id) -> rows in the data CSV
    problems: list[str] = field(default_factory=list)

    @property
    def pdf_file(self) -> str:
        return self.summary.get("pdf_file", "")

    @property
    def output_dir(self) -> str:
        return self.summary.get("output_dir", "")

    @property
    def figure_key(self) -> str:
        return self.summary.get("figure_key", "")

    @property
    def identity(self) -> tuple[str, str, str, str]:
        """The columns that open every index row: PDF, page, printed label and key."""
        return (self.pdf_file, self.summary.get("page", ""), self.summary.get("figure_label", ""), self.figure_key)

    @property
    def panels(self) -> list[dict[str, Any]]:
        return list((self.meta or {}).get("panels") or [])

    @property
    def has_data(self) -> bool:
        """True when the figure has a data CSV with at least one row of points."""
        return self.csv_path is not None and bool(self.header) and self.n_rows > 0


@dataclass
class Run:
    run_dir: Path
    manifest: dict[str, Any]
    summary_columns: list[str]
    figures: list[Figure]
    source_columns: list[str]  # the columns of the pipeline's data CSVs, in the order first seen

    @property
    def point_columns(self) -> list[str]:
        before = [c for c in FIGURE_COLUMNS if c not in self.source_columns]
        after = [c for c in AXIS_COLUMNS if c not in self.source_columns]
        return before + self.source_columns + after

    @property
    def problems(self) -> list[str]:
        return [f"{f.pdf_file} {f.figure_key}: {p}" for f in self.figures for p in f.problems]


# ---------------------------------------------------------------------------
# Reading a run folder
# ---------------------------------------------------------------------------


def _scan_data_csv(figure: Figure) -> None:
    """Read the header of a figure's data CSV and count its rows, per series."""
    assert figure.csv_path is not None
    with figure.csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            figure.problems.append("the data CSV is empty (no header line)")
            return
        figure.header = header
        index = {name: i for i, name in enumerate(header)}
        key_at, panel_at, series_at = index.get("figure_key"), index.get("panel_id"), index.get("series_id")
        wrong_width = wrong_key = 0
        for row in reader:
            figure.n_rows += 1
            if len(row) != len(header):
                wrong_width += 1
                continue
            if key_at is not None and row[key_at] != figure.figure_key:
                wrong_key += 1
            figure.series_rows[(row[panel_at] if panel_at is not None else "",
                                row[series_at] if series_at is not None else "")] += 1
    if wrong_width:
        figure.problems.append(f"{wrong_width} row(s) of the data CSV do not have {len(header)} cells")
    if wrong_key:
        figure.problems.append(f"{wrong_key} row(s) of the data CSV carry another figure_key")


def _pdf_names(row: dict[str, str]) -> set:
    """The names a PDF of the run answers to, in lower case: file name, file name without .pdf, output folder."""
    name = row.get("pdf_file", "")
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    return {name.lower(), stem.lower(), row.get("output_dir", "").lower()} - {""}


def _select_pdfs(rows: list[dict[str, str]], pdfs: Sequence[str]) -> list[dict[str, str]]:
    """The summary rows of the named PDFs; every name must match a PDF of the run."""
    if not pdfs:
        return rows
    wanted = {name.lower() for name in pdfs}
    selected = [row for row in rows if wanted & _pdf_names(row)]
    found = set().union(*(_pdf_names(row) for row in selected)) if selected else set()
    missing = [name for name in pdfs if name.lower() not in found]
    if missing:
        raise RunError("the run folder holds no PDF named " + ", ".join(missing))
    return selected


def _check_figure(figure: Figure) -> None:
    """Compare what the data CSV holds with what summary.csv and the metadata file say about it."""
    if figure.meta is not None:
        key = (figure.meta.get("figure") or {}).get("figure_key")
        if key is not None and key != figure.figure_key:
            figure.problems.append(f"the metadata file belongs to another figure ({key})")
    if figure.csv_path is None:
        return
    counted = figure.summary.get("n_points") or ""
    if _PLAIN_INTEGER.fullmatch(counted) and int(counted) != figure.n_rows:
        figure.problems.append(f"the data CSV has {figure.n_rows} row(s) but summary.csv counts {counted} points")
    if figure.meta is None:
        return
    listed = {(str(panel.get("panel_id")), str(series.get("series_id"))): series.get("n_points")
              for panel in figure.panels for series in panel.get("series") or []}
    unknown = sorted(f"{panel}/{series}" for panel, series in figure.series_rows if (panel, series) not in listed)
    if unknown:
        figure.problems.append("the data CSV has series that the metadata does not list: " + ", ".join(unknown))
    differing = sorted(
        f"{panel}/{series} ({rows} rows, metadata {listed[(panel, series)]})"
        for (panel, series), rows in figure.series_rows.items()
        if isinstance(listed.get((panel, series)), int) and listed[(panel, series)] != rows
    )
    if differing:
        figure.problems.append("series whose rows in the data CSV differ from n_points of the metadata: "
                               + ", ".join(differing))


def load_run(run_dir: Path, pdfs: Sequence[str] = ()) -> Run:
    """Read summary.csv, the metadata files and the data CSV headers of a chromfig run folder.

    ``pdfs`` limits the run to the named PDFs (file name, with or without ``.pdf``, any case).
    """
    run_dir = Path(run_dir).resolve()
    summary_path = run_dir / "summary.csv"
    if not summary_path.is_file():
        raise RunError(f"{run_dir} is not a chromfig run folder: it has no summary.csv")
    with summary_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        summary_columns = list(reader.fieldnames or [])
        summary_rows = _select_pdfs([dict(row) for row in reader], pdfs)
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    figures: list[Figure] = []
    source_columns: list[str] = []
    for row in summary_rows:
        figure = Figure(summary=row)
        if row.get("metadata"):
            meta_path = run_dir / row["metadata"]
            try:
                figure.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                figure.problems.append(f"metadata file not found: {row['metadata']}")
            except (OSError, ValueError) as error:
                figure.problems.append(f"metadata file could not be read: {row['metadata']} ({error})")
        if row.get("csv"):
            data_path = run_dir / row["csv"]
            if data_path.is_file():
                figure.csv_path = data_path
                _scan_data_csv(figure)
                for name in figure.header:
                    if name not in source_columns:
                        source_columns.append(name)
            else:
                figure.problems.append(f"data CSV not found: {row['csv']}")
        _check_figure(figure)
        figures.append(figure)
    return Run(run_dir=run_dir, manifest=manifest, summary_columns=summary_columns, figures=figures,
               source_columns=source_columns)


# ---------------------------------------------------------------------------
# Rows of points
# ---------------------------------------------------------------------------


def _first_axis(panel: dict[str, Any], orientation: str, role: str) -> Optional[dict[str, Any]]:
    """The axis the pipeline itself uses for a series: the first one with this orientation and role."""
    for axis in panel.get("axes") or []:
        if axis.get("orientation") == orientation and axis.get("role") == role:
            return axis
    return None


def _text(value: Any) -> str:
    """A JSON value as CSV text: empty for null, yes/no for booleans, shortest exact form for numbers."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def iter_point_rows(run: Run, figure: Figure) -> Iterator[list[str]]:
    """The rows of one figure's data CSV, in ``run.point_columns`` order, as text.

    The pipeline's cells are passed on unchanged. The axis title and scale come from the same axis
    the pipeline used for the row: the panel's primary x axis, and the y axis with the row's role.
    """
    if figure.csv_path is None or not figure.header:
        return
    columns = run.point_columns
    summary = figure.summary
    figure_values = {
        "pdf_file": figure.pdf_file, "page": summary.get("page", ""),
        "figure_label": summary.get("figure_label", ""), "figure_status": summary.get("status", ""),
        "review_recommended": summary.get("review_recommended", ""),
    }
    panels = {str(panel.get("panel_id")): panel for panel in figure.panels}
    axis_cache: dict[tuple[str, str], dict[str, str]] = {}

    def axis_values(panel_id: str, role: str) -> dict[str, str]:
        found = axis_cache.get((panel_id, role))
        if found is None:
            panel = panels.get(panel_id, {})
            x_axis, y_axis = _first_axis(panel, "x", "primary"), _first_axis(panel, "y", role)
            found = {
                "x_axis_title": _text((x_axis or {}).get("title_raw")), "x_scale": _text((x_axis or {}).get("scale")),
                "y_axis_title": _text((y_axis or {}).get("title_raw")), "y_scale": _text((y_axis or {}).get("scale")),
            }
            axis_cache[(panel_id, role)] = found
        return found

    index = {name: i for i, name in enumerate(figure.header)}
    panel_at, role_at = index.get("panel_id"), index.get("y_axis")
    width = len(figure.header)
    with figure.csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) != width:
                row = (row + [""] * width)[:width]
            values = dict(figure_values)
            values.update(axis_values(row[panel_at] if panel_at is not None else "",
                                      row[role_at] if role_at is not None else "primary"))
            values.update(zip(figure.header, row))  # the pipeline's own cells always win
            yield [values.get(name, "") for name in columns]


# ---------------------------------------------------------------------------
# Index tables from the metadata files
# ---------------------------------------------------------------------------


def _flag_codes(flags: Any, severity: str) -> str:
    """The codes of the flags of one severity, ';'-joined; other severities are listed with the info flags."""
    codes: list[str] = []
    for item in flags or []:
        item_severity, code = item.get("severity"), str(item.get("code"))
        if severity == "info" and item_severity not in ("error", "warning", "info"):
            code = f"{item_severity}:{code}"
        elif item_severity != severity:
            continue
        if code not in codes:
            codes.append(code)
    return ";".join(codes)


def _flag_cells(flags: Any) -> list[str]:
    return [_flag_codes(flags, "error"), _flag_codes(flags, "warning"), _flag_codes(flags, "info")]


def _pair(values: Any) -> tuple[Any, Any]:
    return (values[0], values[1]) if isinstance(values, (list, tuple)) and len(values) == 2 else (None, None)


def figure_table(run: Run) -> tuple[list[str], list[list[Any]]]:
    """One row per figure: every column of summary.csv, the caption, and what was found on disk."""
    columns = run.summary_columns + [c for c in FIGURE_EXTRA_COLUMNS if c not in run.summary_columns]
    rows = []
    for figure in run.figures:
        extra = {
            "caption": ((figure.meta or {}).get("figure") or {}).get("caption"),
            "n_rows_in_csv": figure.n_rows,
            "problems": "; ".join(figure.problems),
        }
        rows.append([figure.summary[c] if c in figure.summary else extra.get(c) for c in columns])
    return columns, rows


def panel_table(run: Run) -> tuple[list[str], list[list[Any]]]:
    rows = []
    for figure in run.figures:
        for panel in figure.panels:
            outcome = panel.get("outcome") or {}
            label = panel.get("classification") or {}
            rows.append([
                *figure.identity, panel.get("panel_id"), panel.get("printed_label"), panel.get("inset_of"),
                outcome.get("state"), outcome.get("exported"), outcome.get("reason"),
                label.get("label"), label.get("subtype"), label.get("score"),
                len(panel.get("axes") or []), len(panel.get("series") or []), *_flag_cells(panel.get("flags")),
            ])
    return list(PANEL_COLUMNS), rows


def axes_table(run: Run) -> tuple[list[str], list[list[Any]]]:
    rows = []
    for figure in run.figures:
        for panel in figure.panels:
            for axis in panel.get("axes") or []:
                ticks = [t for t in axis.get("ticks") or [] if t.get("label_raw") is not None]
                low, high = _pair(axis.get("labelled_range"))
                multiplier = axis.get("multiplier")
                if not multiplier:
                    factor = None
                elif axis.get("multiplier_value_factor_known") and axis.get("multiplier_value_factor") is not None:
                    factor = axis.get("multiplier_value_factor")
                else:
                    factor = UNKNOWN_FACTOR
                rows.append([
                    *figure.identity, panel.get("panel_id"), axis.get("orientation"), axis.get("side"),
                    axis.get("role"), axis.get("title_raw"), axis.get("quantity"), axis.get("unit"),
                    axis.get("scale"), axis.get("is_log_quantity"), multiplier, factor, low, high,
                    axis.get("n_ticks_used"), axis.get("n_ticks_rejected"),
                    TICK_SEPARATOR.join(str(t["label_raw"]) for t in ticks if t.get("used_in_fit")),
                    TICK_SEPARATOR.join(str(t["label_raw"]) for t in ticks if not t.get("used_in_fit")),
                    axis.get("calibration_method"), axis.get("rms_px"), axis.get("slope"), axis.get("intercept"),
                    axis.get("title_source"), axis.get("title_conf"), *_flag_cells(axis.get("flags")),
                ])
    return list(AXES_COLUMNS), rows


def series_table(run: Run) -> tuple[list[str], list[list[Any]]]:
    rows = []
    for figure in run.figures:
        for panel in figure.panels:
            panel_id = panel.get("panel_id")
            for series in panel.get("series") or []:
                x_low, x_high = _pair(series.get("x_range"))
                y_low, y_high = _pair(series.get("y_range"))
                colour = series.get("color_rgb")
                rows.append([
                    *figure.identity, panel_id, series.get("series_id"), series.get("label"),
                    series.get("label_source"), series.get("series_type"), series.get("y_axis_role"),
                    series.get("y_is_relative"), series.get("extraction"), series.get("n_points"),
                    figure.series_rows.get((str(panel_id), str(series.get("series_id"))), 0),
                    x_low, x_high, y_low, y_high,
                    ",".join(str(c) for c in colour) if isinstance(colour, (list, tuple)) else colour,
                    series.get("line_style"), series.get("marker_shape"), series.get("marker_filled"),
                    *_flag_cells(series.get("flags")),
                ])
    return list(SERIES_COLUMNS), rows


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------


def _write_csv(path: Path, columns: Sequence[str], rows: Any, encoding: str) -> int:
    """Write one table and return its number of rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="", encoding=encoding) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_text(value) for value in row])
            count += 1
    return count


def _figures_by_pdf(run: Run) -> dict[str, list[Figure]]:
    """The figures of each PDF, keyed by the PDF's output folder name, in the order of summary.csv."""
    groups: dict[str, list[Figure]] = {}
    for figure in run.figures:
        groups.setdefault(figure.output_dir, []).append(figure)
    return groups


def write_csv_tables(run: Run, out_dir: Path, encoding: str = "utf-8-sig") -> dict[str, int]:
    """Write the index tables and one table of points per PDF; return the rows written per file.

    The default encoding starts each file with a byte-order mark, which Excel needs to show
    non-ASCII characters of a CSV file correctly; pass ``utf-8`` for files without it.
    """
    out_dir = Path(out_dir)
    written: dict[str, int] = {}
    points_file: dict[str, str] = {}
    for output_dir, figures in _figures_by_pdf(run).items():
        with_data = [f for f in figures if f.has_data]
        if not with_data:
            continue
        name = f"points/{output_dir}.csv"
        points_file[output_dir] = name
        written[name] = _write_csv(out_dir / name, run.point_columns,
                                   (row for f in with_data for row in iter_point_rows(run, f)), encoding)

    columns, rows = figure_table(run)
    columns = columns + ["points_csv"]
    rows = [row + [points_file.get(f.output_dir, "") if f.has_data else ""] for row, f in zip(rows, run.figures)]
    written["figures.csv"] = _write_csv(out_dir / "figures.csv", columns, rows, encoding)
    for name, table in (("panels.csv", panel_table), ("axes.csv", axes_table), ("series.csv", series_table)):
        written[name] = _write_csv(out_dir / name, *table(run), encoding)
    return written


# ---------------------------------------------------------------------------
# What the tables are (README sheet and README.txt)
# ---------------------------------------------------------------------------

FALLBACK_STATEMENT = "The run folder does not state the data status; chromfig calls its values digitized estimates."


def data_status_statement(run: Run) -> str:
    """The pipeline's own sentence on what its values are, from the run manifest or a metadata file."""
    stated = run.manifest.get("data_status_statement")
    if not stated:
        stated = next((f.meta.get("data_status_statement") for f in run.figures
                       if f.meta and f.meta.get("data_status_statement")), None)
    return str(stated or FALLBACK_STATEMENT)


def run_counts(run: Run) -> dict[str, Any]:
    """Counts of what the run folder holds, as found on disk."""
    return {
        "pdfs": len(_figures_by_pdf(run)),
        "figures": len(run.figures),
        "figures_by_status": dict(Counter(f.summary.get("status", "") for f in run.figures)),
        "figures_with_data": sum(1 for f in run.figures if f.has_data),
        "figures_review_recommended": sum(1 for f in run.figures if f.summary.get("review_recommended") == "yes"),
        "point_rows": sum(f.n_rows for f in run.figures if f.has_data),
        "panels": sum(len(f.panels) for f in run.figures),
        "axes": sum(len(p.get("axes") or []) for f in run.figures for p in f.panels),
        "series": sum(len(p.get("series") or []) for f in run.figures for p in f.panels),
    }


def readme_lines(run: Run, created: str, points_note: str) -> list[tuple[str, str]]:
    """Label and text of each line of the description that goes with the tables."""
    counts = run_counts(run)
    software = run.manifest.get("software") or {}
    statuses = ", ".join(f"{n} {status or 'without status'}" for status, n in counts["figures_by_status"].items())
    pipeline = (
        f"chromfig {software.get('chromfig', 'version not recorded')}; OCR engine "
        f"{software.get('ocr_engine', 'not recorded')}; {software.get('tesseract') or 'Tesseract not recorded'}; "
        f"configuration hash {run.manifest.get('config_hash', 'not recorded')}; run started "
        f"{(run.manifest.get('run') or {}).get('started_utc', 'not recorded')}"
    )
    problems = run.problems
    return [
        ("What this is", "Tables made from the output folder of a chromfig run: the digitized points of every "
                         "figure, and index tables made from the metadata JSON files. Nothing was recalculated; "
                         "every number is the pipeline's."),
        ("Data status", data_status_statement(run)),
        ("Before using a value", "Compare the figure with its overlay image (column overlay of the table figures: "
                                 "a path inside the run folder). review_recommended = yes means that the pipeline "
                                 "itself doubts a value of the figure; no does not mean that the values were "
                                 "checked."),
        ("Run folder", str(run.run_dir)),
        ("Pipeline", pipeline),
        ("Made by", f"chromfig_tables.py {__version__} on {created}"),
        ("Contents", f"{counts['pdfs']} PDFs; {counts['figures']} figures ({statuses}); "
                     f"{counts['figures_with_data']} figures with data, {counts['point_rows']} rows of points; "
                     f"review recommended for {counts['figures_review_recommended']} figures"),
        ("Table figures", "One row per figure the pipeline found, with or without data: every column of the "
                          "run's summary.csv, the caption, the rows found in the figure's data CSV, and where "
                          "its points are in these tables."),
        ("Table panels", "One row per plot panel: its state (digitized, relative, doubtful, unsupported, "
                         "failed), whether it has rows of points, its class, and its flags."),
        ("Table axes", "One row per axis: the title as read from the figure (title_raw), the parsed quantity "
                       "and unit, the scale (linear or log10; empty when the axis could not be calibrated), a "
                       "printed multiplier (never applied), the labelled range, and the tick labels used and "
                       "rejected in the calibration."),
        ("Table series", "One row per data series: label, type, axis, ranges, drawing style, flags, and "
                         "n_rows_in_csv: the rows it has in the tables of points (0 = listed in the metadata "
                         "but not exported)."),
        ("Tables of points", points_note),
        ("Columns of the points", "pdf_file, page, figure_label, figure_status and review_recommended name the "
                                  "figure and repeat its status. Then come the columns of the pipeline's data "
                                  "CSV, unchanged. x_axis_title, y_axis_title, x_scale and y_scale are the title "
                                  "and scale of the axes the row was read on."),
        ("x and y", "In the scale of the printed tick values. When y_unit is fraction_of_plot_height the y axis "
                    "had no numeric scale: y is then the position in the plot area (0 = bottom, 1 = top), not a "
                    "value of the plotted quantity."),
        ("Other columns of the points", "x_px, y_px: column and row in the figure image. point_flags: per-point "
                                        "codes, ';'-joined (their meanings are in the figure's metadata file). "
                                        "*_multiplier: a scale factor printed on the axis, as read and never "
                                        "applied; *_multiplier_value_factor: quantity = value * factor, or "
                                        "unknown. y_err_*, x_err_*: error-bar extents in data units, positive, "
                                        "towards lower and higher values; empty when absent."),
        ("Flags", "flags_error, flags_warning and flags_info hold the codes of the flags of that severity, "
                  "';'-joined; the messages are in the metadata files."),
        ("Problems found while converting", "none" if not problems else f"{len(problems)}: " + " | ".join(problems[:50])),
    ]


# ---------------------------------------------------------------------------
# Excel workbook
# ---------------------------------------------------------------------------


def _clean_sheet_text(text: str) -> str:
    text = _ILLEGAL_SHEET_CHARS.sub("_", text.replace("[", " ").replace("]", " "))
    return " ".join(text.split()).strip("' ")


def make_sheet_name(pdf: str, key: str, used: set) -> str:
    """A worksheet name for a PDF (and a figure key) that Excel accepts and that is not yet in ``used``.

    Excel allows 31 characters, none of ``\\ / ? * : [ ]``, no apostrophe at either end, and compares
    names without regard to case. The figure key is kept whole and the PDF name is shortened to fit;
    a name that is already taken gets ``~2``, ``~3`` and so on. The name is added to ``used``.
    """
    pdf_part, key_part = _clean_sheet_text(pdf), _clean_sheet_text(key)[:SHEET_NAME_MAX]
    for number in itertools.count(1):
        suffix = "" if number == 1 else f"~{number}"
        room = SHEET_NAME_MAX - len(suffix) - len(key_part) - (1 if key_part else 0)
        head = pdf_part[:max(room, 0)].rstrip()
        name = (" ".join(part for part in (head, key_part) if part) or "sheet")[:SHEET_NAME_MAX - len(suffix)] + suffix
        if name.lower() not in used:
            used.add(name.lower())
            return name
    raise AssertionError("unreachable")


def _continuation_name(base: str, part: int, used: set) -> str:
    """The name of a further sheet of the same table: ``<base> (2)``, shortened to fit."""
    suffix = f" ({part})"
    return make_sheet_name(base[:SHEET_NAME_MAX - len(suffix)].rstrip() + suffix, "", used)


@dataclass
class _SheetPlan:
    name: str
    parts: list[tuple[Figure, int]] = field(default_factory=list)  # a figure and how many of its rows go here


def _plan_point_sheets(run: Run, sheets: str, max_rows: int,
                       used: set) -> tuple[list[_SheetPlan], dict[int, tuple[str, int]]]:
    """Decide which rows go on which sheet, and where the points of each figure start."""
    capacity = max_rows - 1  # one row is the header
    if capacity < 1:
        raise ValueError("max_rows must be at least 2")
    if sheets == "figure":
        groups = [(f.output_dir, f.figure_key, [f]) for f in run.figures if f.has_data]
    elif sheets == "pdf":
        groups = [(output_dir, "", [f for f in figures if f.has_data])
                  for output_dir, figures in _figures_by_pdf(run).items()]
    else:
        raise ValueError(f"sheets must be 'figure' or 'pdf', not {sheets!r}")
    plans: list[_SheetPlan] = []
    first_cell: dict[int, tuple[str, int]] = {}
    for pdf_name, key, figures in groups:
        if not figures:
            continue
        base = make_sheet_name(pdf_name, key, used)
        plan, filled, part = _SheetPlan(base), 0, 1
        plans.append(plan)
        for figure in figures:
            remaining = figure.n_rows
            while remaining:
                if filled == capacity:
                    part += 1
                    plan, filled = _SheetPlan(_continuation_name(base, part, used)), 0
                    plans.append(plan)
                first_cell.setdefault(id(figure), (plan.name, filled + 2))
                take = min(remaining, capacity - filled)
                plan.parts.append((figure, take))
                remaining -= take
                filled += take
    return plans, first_cell


class _Cells:
    """Turns table values into worksheet values and counts what could not be stored as it was."""

    def __init__(self, cell_class: Any) -> None:
        self.stats: Counter = Counter()
        self._cell_class = cell_class
        self._texts: dict[str, tuple[str, int, int]] = {}

    def text(self, sheet: Any, value: str) -> Any:
        cached = self._texts.get(value)
        if cached is None:
            clean = _ILLEGAL_CELL_CHARS.sub("", value)
            removed, cut = int(clean != value), int(len(clean) > EXCEL_MAX_CELL_CHARS)
            cached = (clean[:EXCEL_MAX_CELL_CHARS], removed, cut)
            if len(self._texts) < 200_000:
                self._texts[value] = cached
        clean, removed, cut = cached
        self.stats["cells_with_characters_removed"] += removed
        self.stats["cells_truncated"] += cut
        if clean.startswith("="):  # stored as text, or Excel would read it as a formula
            cell = self._cell_class(sheet, value=clean)
            cell.data_type = "s"
            return cell
        return clean or None

    def exact(self, sheet: Any, number: float) -> Any:
        """A finite float as a worksheet value that keeps every digit.

        openpyxl writes a number with 16 significant digits, which changes the last digit of a
        float that needs 17. Such a number is written from its shortest exact text instead.
        """
        if float("%.16g" % number) == number:
            return number
        cell = self._cell_class(sheet, value=repr(number))
        cell.data_type = "n"
        return cell

    def number(self, sheet: Any, integer: bool, text: str) -> Any:
        if integer and _PLAIN_INTEGER.fullmatch(text):
            return int(text)
        if _PLAIN_NUMBER.fullmatch(text):
            number = float(text)
            if math.isfinite(number):
                return self.exact(sheet, number)
        self.stats["text_in_numeric_columns"] += 1
        return self.text(sheet, text)

    def value(self, sheet: Any, name: str, value: Any) -> Any:
        """A value of an index table (already typed when it comes from JSON)."""
        if value is None:
            return None
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if math.isfinite(value):
                return self.exact(sheet, value)
            self.stats["text_in_numeric_columns"] += 1
            return repr(value)
        text = str(value)
        if not text:
            return None
        if name in INT_COLUMNS or name in FLOAT_COLUMNS:
            return self.number(sheet, name in INT_COLUMNS, text)
        return self.text(sheet, text)

    def point_row(self, sheet: Any, kinds: Sequence[int], row: Sequence[str]) -> list[Any]:
        """A row of points (all text) with the numeric columns as numbers; kinds: 0 text, 1 integer, 2 float."""
        out: list[Any] = []
        for kind, text in zip(kinds, row):
            if not text:
                out.append(None)
            elif kind:
                out.append(self.number(sheet, kind == 1, text))
            else:
                out.append(self.text(sheet, text))
        return out


_WIDE_COLUMNS = {
    "caption": 70, "status_reason": 50, "reason": 50, "review_reasons": 40, "flags": 40, "pdf_file": 34,
    "output_dir": 30, "title_raw": 30, "x_axis_title": 28, "y_axis_title": 28, "tick_labels_used": 30,
    "tick_labels_rejected": 22, "data_sheet": 34, "figure_png": 40, "csv": 40, "metadata": 40, "overlay": 40,
    "point_flags": 24, "flags_error": 28, "flags_warning": 36, "flags_info": 30, "problems": 40,
}


def _column_width(name: str) -> int:
    return _WIDE_COLUMNS.get(name, min(max(len(name) + 2, 10), 26))


def _require_openpyxl() -> Any:
    try:
        import openpyxl
    except ImportError as error:
        raise RunError("writing an Excel workbook needs the package openpyxl: pip install openpyxl") from error
    return openpyxl


def write_workbook(run: Run, path: Path, sheets: str = "figure", max_rows: int = EXCEL_MAX_ROWS,
                   created: Optional[str] = None) -> dict[str, Any]:
    """Write one workbook: README, the four index sheets, and the points on one sheet per figure or per PDF.

    Returns the rows written per sheet and the counts of cells that could not be stored as they were.
    A table of points longer than ``max_rows`` (the limit of the xlsx format) continues on a
    further sheet named ``<sheet> (2)``.
    """
    openpyxl = _require_openpyxl()
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.hyperlink import Hyperlink

    used = {name.lower() for name in RESERVED_SHEET_NAMES}
    plans, first_cell = _plan_point_sheets(run, sheets, max_rows, used)
    created = created or datetime.now(timezone.utc).isoformat(timespec="seconds")
    book = openpyxl.Workbook(write_only=True)
    cells = _Cells(WriteOnlyCell)
    bold, link_font = Font(bold=True), Font(color="0563C1", underline="single")
    rows_written: dict[str, int] = {}

    def styled(sheet: Any, value: Any, font: Any = None, wrap: bool = False) -> Any:
        cell = WriteOnlyCell(sheet, value=value)
        if isinstance(value, str):
            cell.data_type = "s"
        if font is not None:
            cell.font = font
        if wrap:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        return cell

    def table_sheet(name: str, columns: Sequence[str]) -> Any:
        sheet = book.create_sheet(title=name)
        sheet.freeze_panes = "A2"
        for at, column in enumerate(columns, 1):
            sheet.column_dimensions[get_column_letter(at)].width = _column_width(column)
        sheet.append([styled(sheet, column, bold) for column in columns])
        return sheet

    def finish(sheet: Any, columns: Sequence[str], n_rows: int) -> None:
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{n_rows + 1}"
        rows_written[sheet.title] = n_rows

    # README
    points_note = (
        "One sheet per figure that has data, named after the PDF and the figure key." if sheets == "figure"
        else "One sheet per PDF, holding the points of all its figures one after the other."
    ) + " Column data_sheet of the sheet figures links each figure to the row where its points start."
    sheet = book.create_sheet(title="README")
    sheet.column_dimensions["A"].width, sheet.column_dimensions["B"].width = 30, 120
    for label, text in readme_lines(run, created, points_note):
        clean = cells.text(sheet, text)
        sheet.append([styled(sheet, label, bold, wrap=True),
                      styled(sheet, clean, wrap=True) if isinstance(clean, str) else clean])

    # figures, with a link to the points of each figure
    columns, rows = figure_table(run)
    sheet = table_sheet("figures", ["data_sheet"] + columns)
    for figure, row in zip(run.figures, rows):
        target = first_cell.get(id(figure))
        link = None
        if target is not None:
            link = styled(sheet, target[0], link_font)
            quoted = "'" + target[0].replace("'", "''") + "'"
            link.hyperlink = Hyperlink(ref="A1", location=f"{quoted}!A{target[1]}")
        sheet.append([link] + [cells.value(sheet, name, value) for name, value in zip(columns, row)])
    finish(sheet, ["data_sheet"] + columns, len(rows))

    for name, table in (("panels", panel_table), ("axes", axes_table), ("series", series_table)):
        columns, rows = table(run)
        sheet = table_sheet(name, columns)
        for row in rows:
            sheet.append([cells.value(sheet, column, value) for column, value in zip(columns, row)])
        finish(sheet, columns, len(rows))

    # the points
    columns = run.point_columns
    kinds = [1 if c in INT_COLUMNS else 2 if c in FLOAT_COLUMNS else 0 for c in columns]
    readers: dict[int, Iterator[list[str]]] = {}
    left: dict[int, int] = {}
    total = 0
    for plan in plans:
        sheet = table_sheet(plan.name, columns)
        n_rows = 0
        for figure, take in plan.parts:
            reader = readers.setdefault(id(figure), iter_point_rows(run, figure))
            left.setdefault(id(figure), figure.n_rows)
            taken = 0
            for row in itertools.islice(reader, take):
                sheet.append(cells.point_row(sheet, kinds, row))
                taken += 1
            if taken != take:
                raise RunError(f"{figure.csv_path} changed while it was read: {taken} rows instead of {take}")
            left[id(figure)] -= take
            if left[id(figure)] == 0:
                reader.close()  # closes the data CSV
                del readers[id(figure)]
            n_rows += take
        finish(sheet, columns, n_rows)
        total += n_rows

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return {
        "sheets": rows_written,
        "point_rows": total,
        "cells_with_characters_removed": cells.stats["cells_with_characters_removed"],
        "cells_truncated": cells.stats["cells_truncated"],
        "text_in_numeric_columns": cells.stats["text_in_numeric_columns"],
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

MANIFEST_NAME = "tables_manifest.json"
_INVALID_FILE_NAME_CHARS = '<>:"/\\|?*'

EXAMPLES = """\
examples:
  python chromfig_tables.py out
      CSV tables and a workbook with one sheet per figure, written to out_tables/
  python chromfig_tables.py out -o tables --format excel --sheets pdf
      only a workbook, with one sheet per PDF
  python chromfig_tables.py out -o tables --format csv --pdf "[319] c5py00278h"
      only CSV tables, only for one PDF

exit status: 0 done; 1 done, but problems were found in the run folder (listed on stderr, in the
column problems of the table figures, and in tables_manifest.json); 2 nothing written.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chromfig_tables.py",
        description="Collect the output of a chromfig run (data CSVs and metadata JSON files) into one table "
                    "of points per PDF, index tables of figures, panels, axes and series, and an Excel workbook. "
                    "The run folder is only read.",
        epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("run_dir", type=Path, help="output folder of 'chromfig run' (the folder that holds summary.csv)")
    parser.add_argument("-o", "--output", type=Path, metavar="OUT",
                        help="folder for the tables, outside the run folder (default: <run_dir>_tables beside it)")
    parser.add_argument("--format", choices=("csv", "excel", "both"), default="both",
                        help="csv: one CSV of points per PDF and four index CSVs; excel: one workbook; both (default)")
    parser.add_argument("--sheets", choices=("figure", "pdf"), default="figure",
                        help="workbook: one sheet of points per figure (default) or per PDF")
    parser.add_argument("--name", help="file name of the workbook without .xlsx (default: the name of the run folder)")
    parser.add_argument("--pdf", action="append", default=[], metavar="NAME",
                        help="convert only this PDF (file name, with or without .pdf); can be repeated")
    parser.add_argument("--csv-encoding", choices=("utf-8-sig", "utf-8"), default="utf-8-sig",
                        help="utf-8-sig (default) starts each CSV with a byte-order mark, which Excel needs to show "
                             "non-ASCII characters; utf-8 writes none")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the tables of an earlier conversion in OUT (only the files its manifest lists)")
    parser.add_argument("--version", action="version", version=f"chromfig_tables.py {__version__}")
    return parser


def _say(text: str, stream: Any = None) -> None:
    """Print a line; characters the console cannot show are written as escapes instead of failing."""
    stream = stream or sys.stdout
    encoding = getattr(stream, "encoding", None) or "utf-8"
    print(text.encode(encoding, "backslashreplace").decode(encoding), file=stream)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepare_output(out_dir: Path, overwrite: bool) -> None:
    """Make sure the output folder can be written without losing a file this script did not write."""
    if out_dir.exists() and not out_dir.is_dir():
        raise RunError(f"{out_dir} is a file, not a folder")
    if not out_dir.is_dir() or not any(out_dir.iterdir()):
        return
    if not overwrite:
        raise RunError(f"{out_dir} is not empty. Name another folder with -o, or pass --overwrite to replace "
                       "the tables of an earlier conversion.")
    manifest_path = out_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise RunError(f"{out_dir} is not empty and holds no {MANIFEST_NAME} of an earlier conversion, so "
                       "nothing in it was replaced. Name another folder with -o.")
    earlier = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in earlier.get("outputs") or []:
        target = (out_dir / str(entry.get("path", ""))).resolve()
        if out_dir in target.parents and target.is_file():
            target.unlink()
    manifest_path.unlink()
    points = out_dir / "points"
    if points.is_dir() and not any(points.iterdir()):
        points.rmdir()


def _write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write a text file with LF line ends (Path.write_text takes no newline before Python 3.10)."""
    with path.open("w", encoding=encoding, newline="\n") as handle:
        handle.write(text)


def _write_readme_txt(run: Run, path: Path, created: str, points_note: str, encoding: str) -> None:
    lines = ["chromfig tables", "==============="]
    for label, text in readme_lines(run, created, points_note):
        lines += ["", label, "    " + text]
    _write_text(path, "\n".join(lines) + "\n", encoding)


def _convert(args: argparse.Namespace, command: list[str]) -> int:
    run_dir = args.run_dir.resolve()
    out_dir = (args.output if args.output is not None else run_dir.parent / f"{run_dir.name}_tables").resolve()
    if out_dir == run_dir or run_dir in out_dir.parents:
        raise RunError(f"{out_dir} lies inside the run folder, which is only read. Name a folder outside the "
                       "run folder with -o.")
    name = args.name or run_dir.name or "chromfig_tables"
    if any(character in name for character in _INVALID_FILE_NAME_CHARS):
        raise RunError(f"--name {name!r} holds a character that a file name cannot have")
    want_csv, want_excel = args.format in ("csv", "both"), args.format in ("excel", "both")
    if want_excel:
        _require_openpyxl()

    run = load_run(run_dir, pdfs=args.pdf)  # before the output folder is touched
    _prepare_output(out_dir, args.overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    counts = run_counts(run)
    problems, notes = list(run.problems), []
    outputs: list[dict[str, Any]] = []
    workbook = f"{name}.xlsx"

    # The files this conversion is about to write are listed first, marked unfinished, so that a
    # conversion that stops half-way can be recognised and replaced with --overwrite.
    planned = []
    if want_csv:
        planned += ["README.txt", "figures.csv", "panels.csv", "axes.csv", "series.csv"]
        planned += [f"points/{output_dir}.csv" for output_dir, figures in _figures_by_pdf(run).items()
                    if any(f.has_data for f in figures)]
    if want_excel:
        planned.append(workbook)
    manifest_path = out_dir / MANIFEST_NAME
    _write_text(manifest_path, json.dumps({
        "tool": "chromfig_tables.py", "tool_version": __version__, "created_utc": created, "complete": False,
        "outputs": [{"path": relative} for relative in planned],
    }, indent=2, ensure_ascii=False) + "\n")

    def record(relative: str, **extra: Any) -> None:
        path = out_dir / relative
        outputs.append({"path": relative, "bytes": path.stat().st_size, "sha256": _sha256(path), **extra})

    if want_csv:
        written = write_csv_tables(run, out_dir, encoding=args.csv_encoding)
        note = ("points/<PDF>.csv holds the points of all figures of one PDF; column points_csv of figures.csv "
                "names the file of each figure.")
        if want_excel:
            note += f" The workbook {workbook} holds the same tables, with the points on one sheet per {args.sheets}."
        _write_readme_txt(run, out_dir / "README.txt", created, note, args.csv_encoding)
        record("README.txt")
        for relative, rows in written.items():
            record(relative, rows=rows)
    if want_excel:
        result = write_workbook(run, out_dir / workbook, sheets=args.sheets, created=created)
        record(workbook, sheets=len(result["sheets"]) + 1, point_rows=result["point_rows"])
        if result["text_in_numeric_columns"]:
            problems.append(f"{result['text_in_numeric_columns']} value(s) in numeric columns are not plain "
                            f"finite numbers; {workbook} stores them as text")
        if result["cells_with_characters_removed"]:
            notes.append(f"{result['cells_with_characters_removed']} cell(s) of {workbook} held control characters "
                         "that a worksheet cannot store; they were removed there (the CSV tables keep them)")
        if result["cells_truncated"]:
            notes.append(f"{result['cells_truncated']} cell(s) of {workbook} were cut to {EXCEL_MAX_CELL_CHARS} "
                         "characters, the limit of a worksheet cell")

    software = run.manifest.get("software") or {}
    manifest_source = run_dir / "run_manifest.json"
    manifest = {
        "tool": "chromfig_tables.py", "tool_version": __version__, "created_utc": created, "complete": True,
        "python": platform.python_version(), "command": command,
        "run_dir": str(run_dir),
        "source": {
            "summary_csv_sha256": _sha256(run_dir / "summary.csv"),
            "run_manifest_sha256": _sha256(manifest_source) if manifest_source.is_file() else None,
        },
        "pipeline": {
            "chromfig": software.get("chromfig"), "ocr_engine": software.get("ocr_engine"),
            "tesseract": software.get("tesseract"), "config_hash": run.manifest.get("config_hash"),
            "run_started_utc": (run.manifest.get("run") or {}).get("started_utc"),
        },
        "data_status_statement": data_status_statement(run),
        "options": {"format": args.format, "sheets": args.sheets, "pdf": list(args.pdf),
                    "csv_encoding": args.csv_encoding},
        "counts": counts,
        "outputs": outputs,
        "notes": notes,
        "problems": problems,
    }
    _write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    _say(f"chromfig_tables: {counts['pdfs']} PDFs, {counts['figures']} figures ({counts['figures_with_data']} with "
         f"data, review recommended for {counts['figures_review_recommended']}), {counts['point_rows']} rows of points")
    _say(f"  written to {out_dir}:")
    if want_csv:
        _say(f"    figures.csv, panels.csv, axes.csv, series.csv, README.txt and points/ "
             f"({sum(1 for o in outputs if o['path'].startswith('points/'))} files, one per PDF)")
    if want_excel:
        _say(f"    {workbook} (points on one sheet per {args.sheets})")
    for note in notes:
        _say(f"  note: {note}")
    for problem in problems:
        _say(f"  problem: {problem}", sys.stderr)
    if problems:
        _say(f"chromfig_tables: {len(problems)} problem(s) found; see above and {MANIFEST_NAME}", sys.stderr)
    return 1 if problems else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; returns the exit status (0 done, 1 done with problems, 2 nothing written)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 2
    command = ["chromfig_tables.py", *(sys.argv[1:] if argv is None else [str(item) for item in argv])]
    try:
        return _convert(args, command)
    except RunError as error:
        _say(f"chromfig_tables: {error}", sys.stderr)
    except OSError as error:
        _say(f"chromfig_tables: a file could not be read or written ({error}). If the workbook is open in "
             "Excel, close it and run again.", sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
