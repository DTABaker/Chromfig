#!/usr/bin/env python3
"""Independent check of the tables written by chromfig_tables.py against the run folder they came from.

This script does not import the converter. It rebuilds every expected value from summary.csv, the
metadata JSON files and the data CSVs of the chromfig run folder, and compares the CSV tables and
the workbook with them, cell by cell.

    python verify_chromfig_tables.py RUN_DIR OUT_DIR [--xlsx-only] [--no-xlsx]

RUN_DIR is the chromfig run folder, OUT_DIR the folder chromfig_tables.py wrote (converted without
--pdf). ``--xlsx-only`` checks a folder made with ``--format excel``; ``--no-xlsx`` skips the
workbook. It prints counts only, never figure content. Exit status 0 when every check passed.

What it shows: the tables hold what the pipeline wrote, unchanged and complete. It says nothing
about whether the pipeline's values are right.
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

if len([a for a in sys.argv[1:] if not a.startswith("--")]) != 2:
    sys.exit(__doc__)
run, out = (Path(a) for a in sys.argv[1:] if not a.startswith("--"))
xlsx_only = "--xlsx-only" in sys.argv
check_xlsx = "--no-xlsx" not in sys.argv

SRC = ["figure_key", "panel_id", "series_id", "series_label", "series_type", "y_axis", "point_index",
       "x", "x_unit", "x_quantity", "y", "y_unit", "y_quantity", "y_err_low", "y_err_high", "x_err_low",
       "x_err_high", "x_px", "y_px", "point_flags", "data_status", "x_multiplier", "x_multiplier_value_factor",
       "y_multiplier", "y_multiplier_value_factor"]
ALL = ["pdf_file", "page", "figure_label", "figure_status", "review_recommended"] + SRC + [
    "x_axis_title", "x_scale", "y_axis_title", "y_scale"]
NUMERIC = {"page", "point_index", "x", "y", "y_err_low", "y_err_high", "x_err_low", "x_err_high", "x_px", "y_px"}
INDEX_NUMERIC = {
    "page", "n_panels", "n_panels_with_data", "n_series", "n_points", "n_series_not_exported", "n_warning_flags",
    "n_error_flags", "n_rows_in_csv", "n_axes", "n_ticks_used", "n_ticks_rejected", "class_score", "render_dpi",
    "deskew_deg", "labelled_min", "labelled_max", "rms_px", "slope", "intercept", "title_conf", "x_min", "x_max",
    "y_min", "y_max", "multiplier_value_factor",
}
PLAIN_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")  # a worksheet cannot hold these
failures = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("  " + str(detail)) if detail != "" else ""), flush=True)
    if not ok:
        failures.append(name)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def t(value):
    """A JSON value in the text form the tables use."""
    if value is None:
        return ""
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return repr(value) if isinstance(value, float) else str(value)


summary_header, summary_rows = read_csv(run / "summary.csv")
summary = [dict(zip(summary_header, r)) for r in summary_rows]
metas = [json.loads((run / s["metadata"]).read_text(encoding="utf-8")) for s in summary]
meta_of = {(s["output_dir"], s["figure_key"]): m for s, m in zip(summary, metas)}
source_rows = {}  # (output_dir, figure_key) -> rows of the data CSV
for s in summary:
    if s["csv"] and (run / s["csv"]).is_file():
        header, rows = read_csv(run / s["csv"])
        if header != SRC:
            sys.exit(f"{s['csv']}: the data CSV has other columns than this check was written for: {header}")
        source_rows[(s["output_dir"], s["figure_key"])] = rows
total_src = sum(len(r) for r in source_rows.values())
unit_disagree = rel_rows = 0


def expected_rows(s):
    """The rows of one figure as the tables should hold them, all columns as text."""
    global unit_disagree, rel_rows
    meta = meta_of[(s["output_dir"], s["figure_key"])]
    for src in source_rows[(s["output_dir"], s["figure_key"])]:
        d = dict(zip(SRC, src))
        panel = next((p for p in meta["panels"] if p["panel_id"] == d["panel_id"]), None)
        xa = ya = None
        if panel is not None:
            for a in panel["axes"]:
                if a["orientation"] == "x" and a["role"] == "primary" and xa is None:
                    xa = a
                if a["orientation"] == "y" and a["role"] == d["y_axis"] and ya is None:
                    ya = a
        xa, ya = xa or {}, ya or {}
        # Does the axis picked here carry the unit and quantity that the pipeline wrote into the row?
        ok = d["x_unit"] == (xa.get("unit") or "") and d["x_quantity"] == (xa.get("quantity") or "")
        ok = ok and d["y_quantity"] == (ya.get("quantity") or "")
        if d["y_unit"] == "fraction_of_plot_height":
            rel_rows += 1
        else:
            ok = ok and d["y_unit"] == (ya.get("unit") or "")
        unit_disagree += not ok
        yield [s["pdf_file"], s["page"], s["figure_label"], s["status"], s["review_recommended"]] + src + [
            xa.get("title_raw") or "", xa.get("scale") or "", ya.get("title_raw") or "", ya.get("scale") or ""]


by_pdf = collections.OrderedDict()
for s in summary:
    by_pdf.setdefault(s["output_dir"], []).append(s)
with_data = [s for s in summary if source_rows.get((s["output_dir"], s["figure_key"]))]
sum_points = sum(int(s["n_points"] or 0) for s in summary)
check("S1 rows in the source data CSVs == sum of n_points in summary.csv", total_src == sum_points,
      f"{total_src} / {sum_points}")

# ---------------------------------------------------------------- A. one CSV of points per PDF
if not xlsx_only:
    total_out = differing = 0
    files_expected = []
    for output_dir, figs in by_pdf.items():
        figs_with = [s for s in figs if source_rows.get((s["output_dir"], s["figure_key"]))]
        path = out / "points" / f"{output_dir}.csv"
        if not figs_with:
            check(f"no points file for a PDF without data: {output_dir}", not path.exists())
            continue
        files_expected.append(path.name)
        header, rows = read_csv(path)
        if header != ALL:
            check(f"header of {path.name}", False, header)
            continue
        total_out += len(rows)
        want = [row for s in figs_with for row in expected_rows(s)]
        if len(rows) != len(want):
            check(f"row count {output_dir}", False, f"{len(rows)} vs {len(want)}")
            continue
        differing += sum(1 for a, b in zip(rows, want) if a != b)
    check("A1 rows in points/*.csv == rows in the source data CSVs", total_out == total_src, f"{total_out}")
    check("A2 every row is identical, as text, to the row rebuilt here (34 columns: the figure columns from "
          "summary.csv, the 25 cells of the pipeline, axis title and scale from the metadata)",
          differing == 0, f"{differing} differing rows")
    check("A3 the axis looked up carries the unit and quantity that the pipeline wrote in the row",
          unit_disagree == 0, f"{unit_disagree} rows disagree; {rel_rows} rows have relative y")
    check("A4 one points file per PDF with data, and no other file",
          sorted(p.name for p in (out / "points").iterdir()) == sorted(files_expected), f"{len(files_expected)} files")

# ---------------------------------------------------------------- C. the index tables, rebuilt here
want_figures = []
for s, m in zip(summary, metas):
    rows = source_rows.get((s["output_dir"], s["figure_key"]))
    want_figures.append([s[c] for c in summary_header] + [m["figure"].get("caption") or "", str(len(rows or [])), ""])


def by_severity(flags):
    found = collections.defaultdict(list)
    for f in flags:
        if f["code"] not in found[f["severity"]]:
            found[f["severity"]].append(f["code"])
    return [";".join(found["error"]), ";".join(found["warning"]), ";".join(found["info"])]


want_panels, want_axes, want_series = [], [], []
for s, m in zip(summary, metas):
    counts = collections.Counter((r[1], r[2]) for r in source_rows.get((s["output_dir"], s["figure_key"]), []))
    ident = [s["pdf_file"], s["page"], s["figure_label"], s["figure_key"]]
    for p in m["panels"]:
        cls = p["classification"] or {}
        want_panels.append(ident + [
            t(p["panel_id"]), t(p["printed_label"]), t(p["inset_of"]), t(p["outcome"]["state"]),
            t(p["outcome"]["exported"]), t(p["outcome"]["reason"]), t(cls.get("label")), t(cls.get("subtype")),
            t(cls.get("score")), str(len(p["axes"])), str(len(p["series"]))] + by_severity(p["flags"]))
        for a in p["axes"]:
            low, high = a["labelled_range"] or [None, None]
            labelled = [k for k in a["ticks"] if k["label_raw"] is not None]
            if not a["multiplier"]:
                factor = ""
            elif a["multiplier_value_factor_known"] and a["multiplier_value_factor"] is not None:
                factor = repr(a["multiplier_value_factor"])
            else:
                factor = "unknown"
            want_axes.append(ident + [
                t(p["panel_id"]), t(a["orientation"]), t(a["side"]), t(a["role"]), t(a["title_raw"]), t(a["quantity"]),
                t(a["unit"]), t(a["scale"]), t(a["is_log_quantity"]), t(a["multiplier"]), factor, t(low), t(high),
                t(a["n_ticks_used"]), t(a["n_ticks_rejected"]),
                " | ".join(str(k["label_raw"]) for k in labelled if k["used_in_fit"]),
                " | ".join(str(k["label_raw"]) for k in labelled if not k["used_in_fit"]),
                t(a["calibration_method"]), t(a["rms_px"]), t(a["slope"]), t(a["intercept"]), t(a["title_source"]),
                t(a["title_conf"])] + by_severity(a["flags"]))
        for q in p["series"]:
            xr, yr = q["x_range"] or [None, None], q["y_range"] or [None, None]
            want_series.append(ident + [
                t(p["panel_id"]), t(q["series_id"]), t(q["label"]), t(q["label_source"]), t(q["series_type"]),
                t(q["y_axis_role"]), t(q["y_is_relative"]), t(q["extraction"]), t(q["n_points"]),
                str(counts.get((t(p["panel_id"]), t(q["series_id"])), 0)), t(xr[0]), t(xr[1]), t(yr[0]), t(yr[1]),
                ",".join(str(c) for c in q["color_rgb"]) if q["color_rgb"] else "", t(q["line_style"]),
                t(q["marker_shape"]), t(q["marker_filled"])] + by_severity(q["flags"]))

if not xlsx_only:
    fig_header, fig_rows = read_csv(out / "figures.csv")
    check("C1 figures.csv: the columns of summary.csv, then caption, n_rows_in_csv, problems, points_csv",
          fig_header == summary_header + ["caption", "n_rows_in_csv", "problems", "points_csv"])
    check("C2 figures.csv: every row equals the row rebuilt here (and reports no problem)",
          [r[:-1] for r in fig_rows] == want_figures, f"{len(fig_rows)} rows")
    want_points_csv = [f"points/{s['output_dir']}.csv" if source_rows.get((s["output_dir"], s["figure_key"])) else ""
                       for s in summary]
    check("C3 figures.csv: points_csv names the file of each figure with data",
          [r[-1] for r in fig_rows] == want_points_csv)
    for name, want in (("panels", want_panels), ("axes", want_axes), ("series", want_series)):
        header, rows = read_csv(out / f"{name}.csv")
        bad = sum(1 for a, b in zip(rows, want) if a != b)
        check(f"C4 {name}.csv: every row equals the row rebuilt here from the metadata",
              len(rows) == len(want) and bad == 0, f"{len(rows)} rows, {bad} differ")
n_series_rows = sum(int(r[13]) for r in want_series)
check("C5 the rows per series add up to the rows of points", n_series_rows == total_src, f"{n_series_rows}")
not_exported = sum(1 for r in want_series if r[13] == "0")
check("C6 series without rows == sum of n_series_not_exported in summary.csv",
      not_exported == sum(int(s["n_series_not_exported"] or 0) for s in summary), f"{not_exported}")
check("C7 every exported series has as many rows as n_points in its metadata",
      all(r[13] == r[12] for r in want_series if r[13] != "0"))

# ---------------------------------------------------------------- D. pandas reads a CSV of points
if not xlsx_only:
    try:
        import pandas as pd
    except ImportError:
        print("SKIP  D1 pandas is not installed")
    else:
        first = sorted((out / "points").iterdir())[0]
        frame = pd.read_csv(first, low_memory=False)
        check("D1 pandas reads a points CSV: the first column is pdf_file, x and y are numeric",
              frame.columns[0] == "pdf_file" and str(frame["x"].dtype).startswith("float")
              and str(frame["y"].dtype).startswith("float"), f"{first.name}: {len(frame)} rows, pandas {pd.__version__}")

# ---------------------------------------------------------------- B. the workbook
if check_xlsx:
    import openpyxl

    books = list(out.glob("*.xlsx"))
    check("B0 one workbook in the output folder", len(books) == 1, [b.name for b in books])
    book = openpyxl.load_workbook(books[0], read_only=True)
    names = book.sheetnames
    check("B1 the first sheets are README, figures, panels, axes, series",
          names[:5] == ["README", "figures", "panels", "axes", "series"])
    bad_name = [n for n in names if len(n) > 31 or re.search(r"[\\/?*:\[\]]", n) or n.startswith("'") or n.endswith("'")]
    check("B2 every sheet name is one Excel accepts, and no two are the same ignoring case",
          not bad_name and len({n.lower() for n in names}) == len(names), f"{len(names)} sheets")

    def same(value, text, numeric):
        """True when a worksheet value stands for the text of the tables."""
        if text == "":
            return value is None
        if numeric and PLAIN_NUMBER.fullmatch(text):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and value == float(text)
        return value == text

    fig_sheet = [list(r) for r in book["figures"].iter_rows(values_only=True)]
    fh = fig_sheet[0]
    check("B3 figures sheet: data_sheet, then the columns of summary.csv, caption, n_rows_in_csv, problems",
          fh == ["data_sheet"] + summary_header + ["caption", "n_rows_in_csv", "problems"])
    bad = 0
    for row, want in zip(fig_sheet[1:], want_figures):
        row = row + [None] * (len(fh) - len(row))
        bad += sum(1 for name, value, text in zip(fh[1:], row[1:], want)
                   if not same(value, CONTROL_CHARACTERS.sub("", text), name in INDEX_NUMERIC))
    check("B4 figures sheet: every cell stands for the value rebuilt here",
          len(fig_sheet) - 1 == len(want_figures) and bad == 0, f"{len(fig_sheet) - 1} rows, {bad} cells differ")
    for name, want in (("panels", want_panels), ("axes", want_axes), ("series", want_series)):
        rows = [list(r) for r in book[name].iter_rows(values_only=True)]
        header = rows[0]
        bad = 0
        for row, want_row in zip(rows[1:], want):
            row = row + [None] * (len(header) - len(row))
            bad += sum(1 for col, value, text in zip(header, row, want_row)
                       if not same(value, CONTROL_CHARACTERS.sub("", text), col in INDEX_NUMERIC))
        check(f"B5 {name} sheet: every cell stands for the value rebuilt here",
              len(rows) - 1 == len(want) and bad == 0, f"{len(rows) - 1} rows, {bad} cells differ")

    sheet_of = {(r[fh.index("pdf_file")], r[fh.index("figure_key")]): r[fh.index("data_sheet")] for r in fig_sheet[1:]}
    linked = [key for key, value in sheet_of.items() if value]
    check("B6 the figures sheet names a sheet of points exactly for the figures with data",
          sorted(linked) == sorted((s["pdf_file"], s["figure_key"]) for s in with_data), f"{len(linked)} / {len(with_data)}")
    figures_on = collections.OrderedDict()
    for s in with_data:
        figures_on.setdefault(sheet_of[(s["pdf_file"], s["figure_key"])], []).append(s)
    check("B7 the sheets of points are exactly the sheets the figures sheet names, in that order",
          names[5:] == list(figures_on), f"{len(names) - 5} sheets of points")
    numeric_at = [name in NUMERIC for name in ALL]
    n_rows_xlsx = n_cells = n_bad = n_numeric = 0
    for sheet_name, figs in figures_on.items():
        rows = book[sheet_name].iter_rows(values_only=True)
        header = list(next(rows))
        if header != ALL:
            check(f"header of sheet {sheet_name}", False, header)
            continue
        want = (row for s in figs for row in expected_rows(s))
        n_here = 0
        for row, want_row in zip(rows, want):
            n_here += 1
            row = list(row) + [None] * (len(ALL) - len(row))
            for value, text, numeric in zip(row, want_row, numeric_at):
                n_cells += 1
                n_numeric += bool(numeric and text != "")
                n_bad += not same(value, text, numeric)
        extra = sum(1 for _ in rows) + sum(1 for _ in want)
        n_rows_xlsx += n_here
        if extra:
            check(f"row count of sheet {sheet_name}", False, f"{extra} rows more or fewer than expected")
    check("B8 rows on the sheets of points == rows in the source data CSVs", n_rows_xlsx == total_src, f"{n_rows_xlsx}")
    check("B9 every cell of the sheets of points stands for the value rebuilt here: a number is a number equal "
          "to float(source text), text is equal text, empty is empty", n_bad == 0,
          f"{n_bad} of {n_cells} cells differ; {n_numeric} numeric cells")
    book.close()

print()
print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}")
sys.exit(1 if failures else 0)
