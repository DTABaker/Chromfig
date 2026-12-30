"""Tests of chromfig_tables.py, run on a small hand-written chromfig run folder.

The folder built by ``build_run`` has the layout and the file formats that ``chromfig run``
writes (summary.csv, run_manifest.json, and per PDF the folders data/ and metadata/). Every
expected value below is written by hand from that fixture, not computed by the converter.

Run with:  python -m pytest tools  (from the root folder of the repository)
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

import chromfig_tables as ct

STATEMENT = (
    "Every value is a digitized estimate of a coordinate drawn in a published figure. "
    "Values are not the original experimental data, and a drawn curve need not reveal "
    "the original measurements or their sampling interval."
)

SUMMARY_COLUMNS = [
    "pdf_file", "output_dir", "figure_key", "page", "figure_label", "figure_number", "status", "status_reason",
    "review_recommended", "review_reasons",
    "class_label", "class_subtype", "class_score", "extraction_method", "storage", "render_dpi", "deskew_deg",
    "n_panels", "n_panels_with_data", "n_series", "n_points", "n_series_not_exported", "n_warning_flags",
    "n_error_flags", "flags", "figure_png", "csv", "metadata", "overlay",
]

CSV_COLUMNS = [
    "figure_key", "panel_id", "series_id", "series_label", "series_type", "y_axis", "point_index",
    "x", "x_unit", "x_quantity", "y", "y_unit", "y_quantity",
    "y_err_low", "y_err_high", "x_err_low", "x_err_high", "x_px", "y_px", "point_flags", "data_status",
    "x_multiplier", "x_multiplier_value_factor", "y_multiplier", "y_multiplier_value_factor",
]

# The columns of every table of points that the converter writes.
POINT_COLUMNS = (
    ["pdf_file", "page", "figure_label", "figure_status", "review_recommended"]
    + CSV_COLUMNS
    + ["x_axis_title", "x_scale", "y_axis_title", "y_scale"]
)

ALPHA_FIG_CSV = """\
figure_key,panel_id,series_id,series_label,series_type,y_axis,point_index,x,x_unit,x_quantity,y,y_unit,y_quantity,y_err_low,y_err_high,x_err_low,x_err_high,x_px,y_px,point_flags,data_status,x_multiplier,x_multiplier_value_factor,y_multiplier,y_multiplier_value_factor
p002_fig01,a,s1,PS 10k,continuous_curve,primary,0,1.25,mL,elution volume,0.1,fraction_of_plot_height,detector response,,,,,100.000,400.500,,digitized_estimate,,,,
p002_fig01,a,s1,PS 10k,continuous_curve,primary,1,2.5,mL,elution volume,0.9000000001,fraction_of_plot_height,detector response,,,,,200.000,80.250,apex_corrected,digitized_estimate,,,,
p002_fig01,a,s1,PS 10k,continuous_curve,primary,2,3.75,mL,elution volume,0.2,fraction_of_plot_height,detector response,,,,,300.000,360.000,,digitized_estimate,,,,
p002_fig01,a,s2,=215 nm,measured_marker,secondary,0,2,mL,elution volume,12.5,g/mol,molar mass,0.5,0.25,,,160.000,120.000,,digitized_estimate,,,x 10^3,1000
p002_fig01,a,s2,=215 nm,measured_marker,secondary,1,4,mL,elution volume,1e-05,g/mol,molar mass,,,,,320.000,300.000,marker_overlap,digitized_estimate,,,x 10^3,1000
p002_fig01,b,s1,,fitted_line,primary,0,0,min,retention time,-0.004407942309,AU,UV absorbance,,,,,10.000,500.000,,digitized_estimate,,,x 10,unknown
p002_fig01,b,s1,,fitted_line,primary,1,30,min,retention time,1.002025374,AU,UV absorbance,,,,,610.000,20.000,,digitized_estimate,,,x 10,unknown
"""

BETA_FIG_CSV = """\
figure_key,panel_id,series_id,series_label,series_type,y_axis,point_index,x,x_unit,x_quantity,y,y_unit,y_quantity,y_err_low,y_err_high,x_err_low,x_err_high,x_px,y_px,point_flags,data_status,x_multiplier,x_multiplier_value_factor,y_multiplier,y_multiplier_value_factor
p002_fig01,main,s1,PCL,measured_marker,primary,0,3.5,,molar mass,7.125,mL,elution volume,,,,,50.000,60.000,marker_overlap;x_beyond_labelled_range,digitized_estimate,,,,
p002_fig01,main,s1,PCL,measured_marker,primary,1,4.5,,molar mass,6.875,mL,elution volume,,,0.05,0.05,150.000,90.000,,digitized_estimate,,,,
"""

BETA_CAPTION = "Figure 1. Molar mass of poly(\u03b5-caprolactone)\x0b vs. time.\nSecond line."


# ---------------------------------------------------------------------------
# Fixture: a chromfig run folder
# ---------------------------------------------------------------------------


def flag(code: str, severity: str, scope: str) -> dict:
    return {"code": code, "severity": severity, "message": f"message of {code}", "scope": scope, "details": {}}


def tick(label, value, used: bool, pos: float) -> dict:
    return {
        "pos_px": pos, "major": label is not None, "length_px": 12.0, "side": "out", "label_raw": label,
        "value": value, "label_conf": 90.0 if label is not None else None,
        "label_source": "ocr" if label is not None else None, "used_in_fit": used,
        "residual_px": 0.0 if used else None, "position_source": "ink",
    }


def axis(orientation, side, role, title, quantity, unit, scale, *, ticks=(), labelled=None, slope=None,
         intercept=None, rms=None, n_used=0, n_rejected=0, multiplier=None, factor=None, factor_known=None,
         flags=(), title_source="ocr", title_conf=91.5, method=None) -> dict:
    return {
        "orientation": orientation, "side": side, "role": role, "line_pos_px": 500.0,
        "line_extent_px": [20.0, 820.0], "thickness_px": 3.0, "title_raw": title, "title_source": title_source,
        "title_conf": title_conf, "quantity": quantity, "unit": unit, "multiplier": multiplier,
        "multiplier_applied": False, "multiplier_source": "axis_title" if multiplier else None,
        "multiplier_factor": factor, "multiplier_value_factor": factor,
        "multiplier_value_factor_known": factor_known, "multiplier_meaning": None, "labelled_range": labelled,
        "is_log_quantity": False, "scale": scale, "slope": slope, "intercept": intercept,
        "calibration_method": method, "n_ticks_used": n_used, "n_ticks_rejected": n_rejected, "rms_px": rms,
        "max_abs_px": rms, "residual_data": None, "residual_source": "this axis" if scale else None,
        "alternative_scale": None, "calibration_notes": "" if scale else None, "value_transform": None,
        "limits": labelled, "ticks": list(ticks), "flags": list(flags),
    }


def series(series_id, series_type, n_points, *, label=None, role="primary", relative=False, x_range=None,
           y_range=None, color=(0, 0, 0), line_style=None, marker_shape=None, marker_filled=None,
           flags=()) -> dict:
    return {
        "series_id": series_id, "series_type": series_type, "n_points": n_points, "label": label,
        "label_source": "legend" if label is not None else None, "color_rgb": list(color),
        "line_style": line_style, "marker_shape": marker_shape, "marker_filled": marker_filled,
        "stroke_width_px": 4.0, "y_axis_role": role, "y_is_relative": relative, "extraction": "raster",
        "x_range": x_range, "y_range": y_range, "sampling": {"method": "raster_trace", "n_points": n_points},
        "flags": list(flags),
    }


def panel(panel_id, printed_label, state, exported, reason, class_label, class_score, axes, series_list,
          flags=(), inset_of=None) -> dict:
    return {
        "panel_id": panel_id, "printed_label": printed_label, "bbox_px": [0.0, 0.0, 900.0, 600.0],
        "plot_rect_px": [20.0, 10.0, 820.0, 500.0], "inset_of": inset_of,
        "outcome": {"digitized": state == "digitized", "exported": exported, "state": state, "reason": reason,
                    "review_reasons": []},
        "relative_y_transform": None, "legend_bbox_px": None, "legend_entries": [],
        "classification": {"label": class_label, "subtype": None, "score": class_score, "evidence": [],
                           "conflicts": []},
        "axes": axes, "series": series_list, "flags": list(flags),
        "audit": {"panel_id": panel_id, "metrics": {}, "panel_flags": [], "series_flags": {}, "regions": []},
    }


def metadata(pdf_file, out_dir, key, page, label, number, caption, status, reason, review, class_label,
             panels, figure_flags=(), with_csv=True) -> dict:
    return {
        "schema_version": "1.0", "data_status": "digitized_estimate", "data_status_statement": STATEMENT,
        "status": status, "status_reason": reason, "review_recommended": review, "review_reasons": [],
        "audit": {"enabled": True, "role": "warning layer, not a validation", "statement": "", "summary": {},
                  "n_panels_audit_failed": 0},
        "source": {"pdf_path": "C:\\papers\\" + pdf_file, "pdf_file_name": pdf_file, "pdf_sha256": "ab" * 32,
                   "pdf_size_bytes": 1000, "pdf_page_count": 9, "pdf_metadata": {}},
        "figure": {"figure_key": key, "page": page, "page_size_pt": [595.0, 842.0], "figure_label": label,
                   "figure_number": number, "caption": caption, "caption_bbox_pt": [50.0, 700.0, 540.0, 720.0],
                   "citing_sentences": [], "bbox_pt": [50.0, 300.0, 540.0, 690.0], "storage": "raster",
                   "native_dpi": 300, "n_images": 1, "n_vector_paths": 0, "is_scheme": not panels,
                   "rotation_deg": 0},
        "render": {"dpi": 600.0, "source_dpi": 300, "deskew_deg": 0.0, "size_px": [900, 600],
                   "origin_pt": [50.0, 300.0], "rotation_deg": 0},
        "coordinate_transformations": {}, "point_flags": {"separator": ";", "meanings": {}},
        "extraction_method": "raster_embedded" if panels else "",
        "classification": {"label": class_label, "subtype": None, "score": 0.5, "evidence": [], "conflicts": []},
        "panels": panels, "flags": list(figure_flags),
        "software": {"chromfig": "0.1.0", "python": "3.14.2"}, "ocr": {"engine": "tesseract", "routes": {}},
        "config_hash": "c0ffee",
        "outputs": {"figure_png": f"{out_dir}/figures/{key}.png",
                    "csv": f"{out_dir}/data/{key}.csv" if with_csv else None,
                    "overlay": f"{out_dir}/overlays/{key}_overlay.png" if panels else None,
                    "metadata": f"{out_dir}/metadata/{key}.json"},
    }


def alpha_figure() -> dict:
    panel_a = panel(
        "a", "(a)", "relative", True,
        "the y axis has no numeric scale, so y is a fraction of the plot height", "chromatogram", 0.75,
        axes=[
            axis("x", "bottom", "primary", "Elution volume (mL)", "elution volume", "mL", "linear",
                 ticks=[tick("0", 0.0, True, 20.0), tick(None, None, False, 220.0), tick("5", 5.0, True, 420.0),
                        tick("1O", None, False, 620.0), tick("10", 10.0, True, 820.0)],
                 labelled=[0.0, 10.0], slope=0.0125, intercept=-0.25, rms=0.125, n_used=3, n_rejected=1,
                 flags=[flag("tick_label_outliers_rejected", "warning", "axis")], method="tick_labels"),
            axis("y", "left", "primary", "Detector response (a.u.)", "detector response", "a.u.", None,
                 flags=[flag("y_axis_uncalibrated", "warning", "axis")]),
            axis("y", "right", "secondary", "M (g/mol)", "molar mass", "g/mol", "log10",
                 ticks=[tick("1", 1.0, True, 500.0), tick("10", 10.0, True, 255.0), tick("100", 100.0, True, 10.0)],
                 labelled=[1.0, 100.0], slope=-0.004, intercept=2.04, rms=0.5, n_used=3,
                 multiplier="x 10^3", factor=1000.0, factor_known=True, method="tick_labels"),
        ],
        series_list=[
            series("s1", "continuous_curve", 3, label="PS 10k", relative=True, x_range=[1.25, 3.75],
                   y_range=[0.1, 0.9000000001], color=(0, 0, 255), line_style="solid",
                   flags=[flag("curve_clipped_at_plot_limit", "warning", "series"),
                          flag("y_relative_only", "warning", "series")]),
            series("s2", "measured_marker", 2, label="=215 nm", role="secondary", x_range=[2.0, 4.0],
                   y_range=[1e-05, 12.5], color=(255, 0, 0), marker_shape="circle", marker_filled=True),
            # a series that the pipeline kept in the metadata but did not export: no rows in the CSV
            series("s3", "other_line", 4, flags=[flag("series_on_text_suspected", "error", "series")]),
        ],
        flags=[flag("panel_letter_read", "info", "panel"), flag("y_relative_only", "warning", "panel")],
    )
    panel_b = panel(
        "b", None, "doubtful", True, "a flag puts a value in doubt", "other", 0.25,
        axes=[
            axis("x", "bottom", "primary", "Time (min)", "retention time", "min", "linear",
                 ticks=[tick("0", 0.0, True, 20.0), tick("30", 30.0, True, 820.0)], labelled=[0.0, 30.0],
                 slope=0.05, intercept=-0.5, rms=0.0, n_used=2, method="tick_labels"),
            axis("y", "left", "primary", "Absorbance", "UV absorbance", "AU", "linear",
                 ticks=[tick("0", 0.0, True, 500.0), tick("1", 1.0, True, 20.0)], labelled=[0.0, 1.0],
                 slope=-0.002, intercept=1.04, rms=0.0, n_used=2, multiplier="x 10", factor=None,
                 factor_known=False, method="tick_labels"),
        ],
        series_list=[series("s1", "fitted_line", 2, x_range=[0.0, 30.0], y_range=[-0.004407942309, 1.002025374],
                            line_style="dashed", flags=[flag("series_label_missing", "info", "series")])],
    )
    return metadata(
        "[12] Alpha2001.pdf", "[12] Alpha2001", "p002_fig01", 2, "Fig. 1", "1",
        "Fig. 1. SEC traces (a) and calibration (b).", "partial",
        "panel a: the y axis has no numeric scale, so y is a fraction of the plot height", True, "chromatogram",
        [panel_a, panel_b], figure_flags=[flag("legend_not_found", "info", "figure")],
    )


def alpha_scheme() -> dict:
    return metadata(
        "[12] Alpha2001.pdf", "[12] Alpha2001", "p005_scheme01", 5, "Scheme 1", "1", "Scheme 1. Synthesis route.",
        "unsupported", "the caption names a scheme, which is not a plot", False, "other", [], with_csv=False,
    )


def beta_figure() -> dict:
    main = panel(
        "main", None, "digitized", True, "", "critical_diagram", 1.0,
        axes=[
            axis("x", "bottom", "primary", "log M", "molar mass", None, "linear",
                 ticks=[tick("3", 3.0, True, 20.0), tick("5", 5.0, True, 820.0)], labelled=[3.0, 5.0],
                 slope=0.0025, intercept=2.95, rms=0.30000000000000004,  # a number that needs 17 digits
                 n_used=2, title_source="pdf_text", title_conf=100.0, method="tick_labels"),
            axis("y", "left", "primary", "Elution volume / mL", "elution volume", "mL", "linear",
                 ticks=[tick("6", 6.0, True, 500.0), tick("8", 8.0, True, 20.0)], labelled=[6.0, 8.0],
                 slope=-0.004166666666666667, intercept=8.083333333333334, rms=0.0, n_used=2,
                 title_source="pdf_text", title_conf=100.0, method="tick_labels"),
        ],
        series_list=[series("s1", "measured_marker", 2, label="PCL", x_range=[3.5, 4.5], y_range=[6.875, 7.125],
                            marker_shape="square", marker_filled=False)],
    )
    return metadata(
        "[7] Beta1999.pdf", "[7] Beta1999", "p002_fig01", 2, "Figure 1", "1", BETA_CAPTION, "digitized",
        "every panel was read with numeric axes", False, "critical_diagram", [main],
    )


def summary_row(meta: dict, n_panels_with_data, n_series, n_points, not_exported, n_warn, n_err, flags,
                review_reasons="") -> dict:
    fig, out = meta["figure"], meta["outputs"]
    return {
        "pdf_file": meta["source"]["pdf_file_name"], "output_dir": out["metadata"].split("/")[0],
        "figure_key": fig["figure_key"], "page": str(fig["page"]), "figure_label": fig["figure_label"],
        "figure_number": fig["figure_number"], "status": meta["status"], "status_reason": meta["status_reason"],
        "review_recommended": "yes" if meta["review_recommended"] else "no", "review_reasons": review_reasons,
        "class_label": meta["classification"]["label"], "class_subtype": "",
        "class_score": "0.500", "extraction_method": meta["extraction_method"], "storage": "raster",
        "render_dpi": "600", "deskew_deg": "0.000", "n_panels": str(len(meta["panels"])),
        "n_panels_with_data": str(n_panels_with_data), "n_series": str(n_series), "n_points": str(n_points),
        "n_series_not_exported": str(not_exported), "n_warning_flags": str(n_warn),
        "n_error_flags": str(n_err), "flags": flags, "figure_png": out["figure_png"], "csv": out["csv"] or "",
        "metadata": out["metadata"], "overlay": out["overlay"] or "",
    }


def build_run(root: Path) -> Path:
    """Write the fixture run folder and return its path."""
    run = root / "run"
    figures = [
        (alpha_figure(), ALPHA_FIG_CSV,
         dict(n_panels_with_data=2, n_series=3, n_points=7, not_exported=1, n_warn=5, n_err=1,
              flags="curve_clipped_at_plot_limit;series_on_text_suspected;y_relative_only",
              review_reasons="series_on_text_suspected")),
        (alpha_scheme(), None,
         dict(n_panels_with_data=0, n_series=0, n_points=0, not_exported=0, n_warn=0, n_err=0, flags="")),
        (beta_figure(), BETA_FIG_CSV,
         dict(n_panels_with_data=1, n_series=1, n_points=2, not_exported=0, n_warn=0, n_err=0, flags="")),
    ]
    rows = []
    for meta, data, counts in figures:
        out = meta["outputs"]
        meta_path = run / out["metadata"]
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if data is not None:
            data_path = run / out["csv"]
            data_path.parent.mkdir(parents=True, exist_ok=True)
            data_path.write_bytes(data.encode("utf-8"))
        rows.append(summary_row(meta, **counts))
    with (run / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "schema_version": "1.0", "data_status": "digitized_estimate", "data_status_statement": STATEMENT,
        "software": {"chromfig": "0.1.0", "python": "3.14.2", "tesseract": "tesseract v5.3.4.20240503",
                     "ocr_engine": "tesseract"},
        "config_hash": "c0ffee", "config": {}, "n_pdfs": 2, "n_figures": 3,
        "status_counts": {"digitized": 1, "partial": 1, "unsupported": 1, "failed": 0},
        "review_counts": {"usable_as_exported": 1, "review_recommended": 1}, "pdfs": [],
        "run": {"started_utc": "2026-11-13T11:52:30+00:00", "elapsed_s": 12.5, "workers": 1},
    }
    (run / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (run / "failures.csv").write_text("pdf_file,output_dir,figure_key,page,figure_label,status,reason,flags,kind\n",
                                      encoding="utf-8")
    return run


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    return build_run(tmp_path)


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def read_dicts(path: Path) -> list[dict]:
    header, rows = read_table(path)
    return [dict(zip(header, row)) for row in rows]


def tree_hashes(folder: Path) -> dict:
    return {
        str(p.relative_to(folder)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*")) if p.is_file()
    }


# ---------------------------------------------------------------------------
# Tables of points, one CSV per PDF
# ---------------------------------------------------------------------------


def test_points_csv_is_written_once_per_pdf_with_every_source_row(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    assert sorted(p.name for p in (out / "points").iterdir()) == ["[12] Alpha2001.csv", "[7] Beta1999.csv"]
    header_a, rows_a = read_table(out / "points" / "[12] Alpha2001.csv")
    header_b, rows_b = read_table(out / "points" / "[7] Beta1999.csv")
    assert header_a == POINT_COLUMNS
    assert header_b == POINT_COLUMNS
    assert len(rows_a) == 7
    assert len(rows_b) == 2


def test_points_row_keeps_the_source_cells_and_adds_figure_and_axis_columns(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    _, rows = read_table(out / "points" / "[12] Alpha2001.csv")
    assert rows[0] == [
        "[12] Alpha2001.pdf", "2", "Fig. 1", "partial", "yes",
        "p002_fig01", "a", "s1", "PS 10k", "continuous_curve", "primary", "0", "1.25", "mL", "elution volume",
        "0.1", "fraction_of_plot_height", "detector response", "", "", "", "", "100.000", "400.500", "",
        "digitized_estimate", "", "", "", "",
        "Elution volume (mL)", "linear", "Detector response (a.u.)", "",
    ]
    assert rows[6] == [
        "[12] Alpha2001.pdf", "2", "Fig. 1", "partial", "yes",
        "p002_fig01", "b", "s1", "", "fitted_line", "primary", "1", "30", "min", "retention time",
        "1.002025374", "AU", "UV absorbance", "", "", "", "", "610.000", "20.000", "",
        "digitized_estimate", "", "", "x 10", "unknown",
        "Time (min)", "linear", "Absorbance", "linear",
    ]


def test_series_on_the_secondary_axis_gets_the_title_and_scale_of_that_axis(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "points" / "[12] Alpha2001.csv")
    secondary = [r for r in rows if r["series_id"] == "s2" and r["panel_id"] == "a"]
    assert [(r["y_axis"], r["y_axis_title"], r["y_scale"]) for r in secondary] == [
        ("secondary", "M (g/mol)", "log10"),
        ("secondary", "M (g/mol)", "log10"),
    ]
    assert [r["series_label"] for r in secondary] == ["=215 nm", "=215 nm"]


def test_numbers_are_copied_as_text_without_reformatting(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "points" / "[12] Alpha2001.csv")
    assert [r["y"] for r in rows] == ["0.1", "0.9000000001", "0.2", "12.5", "1e-05", "-0.004407942309", "1.002025374"]
    assert [r["x_px"] for r in rows][:2] == ["100.000", "200.000"]


def test_csv_files_start_with_a_byte_order_mark_unless_plain_utf8_is_asked_for(run_dir, tmp_path):
    ct.write_csv_tables(ct.load_run(run_dir), tmp_path / "bom")
    ct.write_csv_tables(ct.load_run(run_dir), tmp_path / "plain", encoding="utf-8")

    bom = b"\xef\xbb\xbf"
    for name in ("figures.csv", "panels.csv", "axes.csv", "series.csv", "points/[7] Beta1999.csv"):
        assert (tmp_path / "bom" / name).read_bytes()[:3] == bom, name
        assert (tmp_path / "plain" / name).read_bytes()[:3] != bom, name


# ---------------------------------------------------------------------------
# Index tables made from the metadata JSON files
# ---------------------------------------------------------------------------


def test_figures_table_lists_every_figure_also_those_without_data(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "figures.csv")
    assert [(r["pdf_file"], r["figure_key"], r["status"], r["review_recommended"]) for r in rows] == [
        ("[12] Alpha2001.pdf", "p002_fig01", "partial", "yes"),
        ("[12] Alpha2001.pdf", "p005_scheme01", "unsupported", "no"),
        ("[7] Beta1999.pdf", "p002_fig01", "digitized", "no"),
    ]
    assert [r["n_rows_in_csv"] for r in rows] == ["7", "0", "2"]
    assert [r["points_csv"] for r in rows] == ["points/[12] Alpha2001.csv", "", "points/[7] Beta1999.csv"]
    assert [r["caption"] for r in rows] == [
        "Fig. 1. SEC traces (a) and calibration (b).", "Scheme 1. Synthesis route.", BETA_CAPTION,
    ]
    assert [r["problems"] for r in rows] == ["", "", ""]


def test_figures_table_keeps_every_column_of_summary_csv(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    header, _ = read_table(out / "figures.csv")
    assert header[:len(SUMMARY_COLUMNS)] == SUMMARY_COLUMNS
    row = read_dicts(out / "figures.csv")[0]
    assert row["flags"] == "curve_clipped_at_plot_limit;series_on_text_suspected;y_relative_only"
    assert row["overlay"] == "[12] Alpha2001/overlays/p002_fig01_overlay.png"
    assert row["n_series_not_exported"] == "1"


def test_axes_table_has_one_row_per_axis_with_title_unit_scale_and_tick_labels(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "axes.csv")
    assert [(r["pdf_file"], r["panel_id"], r["orientation"], r["role"]) for r in rows] == [
        ("[12] Alpha2001.pdf", "a", "x", "primary"),
        ("[12] Alpha2001.pdf", "a", "y", "primary"),
        ("[12] Alpha2001.pdf", "a", "y", "secondary"),
        ("[12] Alpha2001.pdf", "b", "x", "primary"),
        ("[12] Alpha2001.pdf", "b", "y", "primary"),
        ("[7] Beta1999.pdf", "main", "x", "primary"),
        ("[7] Beta1999.pdf", "main", "y", "primary"),
    ]
    assert rows[0] == {
        "pdf_file": "[12] Alpha2001.pdf", "page": "2", "figure_label": "Fig. 1", "figure_key": "p002_fig01",
        "panel_id": "a", "orientation": "x", "side": "bottom", "role": "primary",
        "title_raw": "Elution volume (mL)", "quantity": "elution volume", "unit": "mL", "scale": "linear",
        "is_log_quantity": "no", "multiplier": "", "multiplier_value_factor": "",
        "labelled_min": "0.0", "labelled_max": "10.0", "n_ticks_used": "3", "n_ticks_rejected": "1",
        "tick_labels_used": "0 | 5 | 10", "tick_labels_rejected": "1O", "calibration_method": "tick_labels",
        "rms_px": "0.125", "slope": "0.0125", "intercept": "-0.25", "title_source": "ocr", "title_conf": "91.5",
        "flags_error": "", "flags_warning": "tick_label_outliers_rejected", "flags_info": "",
    }


def test_axes_table_shows_an_uncalibrated_axis_with_empty_scale_and_range(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    row = read_dicts(out / "axes.csv")[1]
    assert (row["title_raw"], row["unit"], row["scale"]) == ("Detector response (a.u.)", "a.u.", "")
    assert (row["labelled_min"], row["labelled_max"], row["slope"], row["tick_labels_used"]) == ("", "", "", "")
    assert row["flags_warning"] == "y_axis_uncalibrated"


def test_axes_table_reports_a_printed_multiplier_and_whether_its_factor_is_known(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "axes.csv")
    assert (rows[2]["multiplier"], rows[2]["multiplier_value_factor"]) == ("x 10^3", "1000.0")
    assert (rows[4]["multiplier"], rows[4]["multiplier_value_factor"]) == ("x 10", "unknown")
    assert (rows[5]["unit"], rows[5]["multiplier"], rows[5]["multiplier_value_factor"]) == ("", "", "")


def test_series_table_counts_the_rows_each_series_has_in_the_data_csv(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "series.csv")
    assert [(r["pdf_file"], r["panel_id"], r["series_id"], r["n_points"], r["n_rows_in_csv"]) for r in rows] == [
        ("[12] Alpha2001.pdf", "a", "s1", "3", "3"),
        ("[12] Alpha2001.pdf", "a", "s2", "2", "2"),
        ("[12] Alpha2001.pdf", "a", "s3", "4", "0"),
        ("[12] Alpha2001.pdf", "b", "s1", "2", "2"),
        ("[7] Beta1999.pdf", "main", "s1", "2", "2"),
    ]


def test_series_table_has_label_type_ranges_style_and_flags_by_severity(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "series.csv")
    assert rows[1] == {
        "pdf_file": "[12] Alpha2001.pdf", "page": "2", "figure_label": "Fig. 1", "figure_key": "p002_fig01",
        "panel_id": "a", "series_id": "s2", "label": "=215 nm", "label_source": "legend",
        "series_type": "measured_marker", "y_axis_role": "secondary", "y_is_relative": "no",
        "extraction": "raster", "n_points": "2", "n_rows_in_csv": "2", "x_min": "2.0", "x_max": "4.0",
        "y_min": "1e-05", "y_max": "12.5", "color_rgb": "255,0,0", "line_style": "", "marker_shape": "circle",
        "marker_filled": "yes", "flags_error": "", "flags_warning": "", "flags_info": "",
    }
    assert (rows[0]["y_is_relative"], rows[0]["flags_warning"]) == (
        "yes", "curve_clipped_at_plot_limit;y_relative_only")
    assert (rows[2]["label"], rows[2]["x_min"], rows[2]["flags_error"]) == ("", "", "series_on_text_suspected")
    assert (rows[3]["flags_info"], rows[4]["marker_filled"]) == ("series_label_missing", "no")


def test_panels_table_reports_state_class_and_flags_of_each_panel(run_dir, tmp_path):
    out = tmp_path / "out"
    ct.write_csv_tables(ct.load_run(run_dir), out)

    rows = read_dicts(out / "panels.csv")
    assert rows[0] == {
        "pdf_file": "[12] Alpha2001.pdf", "page": "2", "figure_label": "Fig. 1", "figure_key": "p002_fig01",
        "panel_id": "a", "printed_label": "(a)", "inset_of": "", "state": "relative", "exported": "yes",
        "reason": "the y axis has no numeric scale, so y is a fraction of the plot height",
        "class_label": "chromatogram", "class_subtype": "", "class_score": "0.75", "n_axes": "3", "n_series": "3",
        "flags_error": "", "flags_warning": "y_relative_only", "flags_info": "panel_letter_read",
    }
    assert [(r["pdf_file"], r["panel_id"], r["state"], r["class_label"]) for r in rows] == [
        ("[12] Alpha2001.pdf", "a", "relative", "chromatogram"),
        ("[12] Alpha2001.pdf", "b", "doubtful", "other"),
        ("[7] Beta1999.pdf", "main", "digitized", "critical_diagram"),
    ]


# ---------------------------------------------------------------------------
# Excel workbook
# ---------------------------------------------------------------------------

INDEX_SHEETS = ["README", "figures", "panels", "axes", "series"]


def open_workbook(path: Path):
    openpyxl = pytest.importorskip("openpyxl")
    return openpyxl.load_workbook(path)


def sheet_rows(sheet) -> list[list]:
    return [[cell.value for cell in row] for row in sheet.iter_rows()]


def column(sheet, name: str) -> list:
    rows = sheet_rows(sheet)
    at = rows[0].index(name)
    return [row[at] for row in rows[1:]]


def test_workbook_has_the_index_sheets_and_one_sheet_per_figure_with_data(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    book = open_workbook(path)
    assert book.sheetnames == INDEX_SHEETS + ["12 Alpha2001 p002_fig01", "7 Beta1999 p002_fig01"]
    assert sheet_rows(book["12 Alpha2001 p002_fig01"])[0] == POINT_COLUMNS
    assert len(sheet_rows(book["12 Alpha2001 p002_fig01"])) == 1 + 7
    assert len(sheet_rows(book["7 Beta1999 p002_fig01"])) == 1 + 2


def test_workbook_with_a_sheet_per_pdf_puts_all_figures_of_a_pdf_on_one_sheet(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="pdf")

    book = open_workbook(path)
    assert book.sheetnames == INDEX_SHEETS + ["12 Alpha2001", "7 Beta1999"]
    assert sheet_rows(book["12 Alpha2001"])[0] == POINT_COLUMNS
    assert column(book["12 Alpha2001"], "panel_id") == ["a", "a", "a", "a", "a", "b", "b"]
    assert column(book["7 Beta1999"], "x") == [3.5, 4.5]


def test_workbook_stores_numbers_as_numbers_and_everything_else_as_text(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    rows = sheet_rows(open_workbook(path)["12 Alpha2001 p002_fig01"])
    assert rows[4] == [
        "[12] Alpha2001.pdf", 2, "Fig. 1", "partial", "yes",
        "p002_fig01", "a", "s2", "=215 nm", "measured_marker", "secondary", 0, 2, "mL", "elution volume",
        12.5, "g/mol", "molar mass", 0.5, 0.25, None, None, 160, 120, None, "digitized_estimate",
        None, None, "x 10^3", "1000",
        "Elution volume (mL)", "linear", "M (g/mol)", "log10",
    ]
    assert [type(value) for value in rows[4][15:20]] == [float, str, str, float, float]
    assert column(open_workbook(path)["12 Alpha2001 p002_fig01"], "y") == [
        0.1, 0.9000000001, 0.2, 12.5, 1e-05, -0.004407942309, 1.002025374]


def test_workbook_keeps_text_that_starts_with_an_equals_sign_as_text_not_a_formula(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    book = open_workbook(path)
    in_points = book["12 Alpha2001 p002_fig01"].cell(row=5, column=9)
    in_index = book["series"].cell(row=3, column=7)
    assert (in_points.value, in_points.data_type) == ("=215 nm", "s")
    assert (in_index.value, in_index.data_type) == ("=215 nm", "s")


def test_workbook_drops_control_characters_that_a_worksheet_cannot_hold(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    result = ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    captions = column(open_workbook(path)["figures"], "caption")
    assert captions[2] == "Figure 1. Molar mass of poly(ε-caprolactone) vs. time.\nSecond line."
    assert result["cells_with_characters_removed"] == 1


def test_workbook_figures_sheet_links_each_figure_to_its_sheet_of_points(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    figures = open_workbook(path)["figures"]
    assert sheet_rows(figures)[0][0] == "data_sheet"
    assert column(figures, "data_sheet") == ["12 Alpha2001 p002_fig01", None, "7 Beta1999 p002_fig01"]
    assert figures.cell(row=2, column=1).hyperlink.location == "'12 Alpha2001 p002_fig01'!A2"
    assert figures.cell(row=3, column=1).hyperlink is None
    assert figures.cell(row=4, column=1).hyperlink.location == "'7 Beta1999 p002_fig01'!A2"


def test_workbook_with_a_sheet_per_pdf_links_figures_to_the_sheet_of_their_pdf(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="pdf")

    assert column(open_workbook(path)["figures"], "data_sheet") == ["12 Alpha2001", None, "7 Beta1999"]


def move_beta_figure_into_alpha(run_dir: Path) -> None:
    """Make the fixture's third figure a second figure with data of the first PDF (key p007_fig02)."""
    old, new = run_dir / "[7] Beta1999", run_dir / "[12] Alpha2001"
    for kind, suffix in (("data", ".csv"), ("metadata", ".json")):
        source = old / kind / f"p002_fig01{suffix}"
        text = source.read_text(encoding="utf-8").replace("p002_fig01", "p007_fig02")
        (new / kind / f"p007_fig02{suffix}").write_bytes(text.encode("utf-8"))
        source.unlink()
    summary = run_dir / "summary.csv"
    lines = summary.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[3] = lines[3].replace("[7] Beta1999", "[12] Alpha2001").replace("p002_fig01", "p007_fig02")
    summary.write_bytes("".join(lines).encode("utf-8"))


def test_in_a_sheet_per_pdf_each_figure_links_to_the_row_where_its_points_start(run_dir, tmp_path):
    move_beta_figure_into_alpha(run_dir)
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="pdf")

    book = open_workbook(path)
    assert book.sheetnames == INDEX_SHEETS + ["12 Alpha2001"]
    assert column(book["12 Alpha2001"], "figure_key") == ["p002_fig01"] * 7 + ["p007_fig02"] * 2
    figures = book["figures"]
    assert figures.cell(row=2, column=1).hyperlink.location == "'12 Alpha2001'!A2"
    assert figures.cell(row=4, column=1).hyperlink.location == "'12 Alpha2001'!A9"


def test_workbook_index_sheets_store_counts_and_fit_values_as_numbers(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    book = open_workbook(path)
    figures, axes = book["figures"], book["axes"]
    assert column(figures, "page") == [2, 5, 2]
    assert column(figures, "n_points") == [7, 0, 2]
    assert column(figures, "class_score") == [0.5, 0.5, 0.5]
    assert column(figures, "figure_number") == ["1", "1", "1"]
    assert column(figures, "n_rows_in_csv") == [7, 0, 2]
    assert column(axes, "slope")[:3] == [0.0125, None, -0.004]
    assert column(axes, "n_ticks_used")[:3] == [3, 0, 3]
    assert column(axes, "is_log_quantity")[:3] == ["no", "no", "no"]
    assert column(axes, "multiplier_value_factor")[:5] == [None, None, 1000, None, "unknown"]
    assert column(book["series"], "n_rows_in_csv") == [3, 2, 0, 2, 2]


def test_a_number_that_needs_17_significant_digits_is_the_same_number_in_every_table(run_dir, tmp_path):
    run = ct.load_run(run_dir)
    ct.write_csv_tables(run, tmp_path / "out")
    ct.write_workbook(run, tmp_path / "tables.xlsx", sheets="figure")

    assert read_dicts(tmp_path / "out" / "axes.csv")[5]["rms_px"] == "0.30000000000000004"
    in_workbook = column(open_workbook(tmp_path / "tables.xlsx")["axes"], "rms_px")[5]
    assert in_workbook == 0.30000000000000004
    assert in_workbook != 0.3


def test_workbook_readme_carries_the_data_status_statement_and_the_run_it_came_from(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    text = "\n".join(str(v) for row in sheet_rows(open_workbook(path)["README"]) for v in row if v is not None)
    assert STATEMENT in text
    assert "0.1.0" in text and "c0ffee" in text
    assert str(run_dir) in text


def test_a_sheet_that_would_pass_the_row_limit_continues_on_a_further_sheet(run_dir, tmp_path):
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="pdf", max_rows=5)  # the header and four rows

    book = open_workbook(path)
    assert book.sheetnames == INDEX_SHEETS + ["12 Alpha2001", "12 Alpha2001 (2)", "7 Beta1999"]
    first, second = book["12 Alpha2001"], book["12 Alpha2001 (2)"]
    assert sheet_rows(first)[0] == POINT_COLUMNS and sheet_rows(second)[0] == POINT_COLUMNS
    assert column(first, "point_index") == [0, 1, 2, 0]
    assert column(second, "point_index") == [1, 0, 1]
    assert column(second, "series_id") == ["s2", "s1", "s1"]


def test_a_value_that_is_not_a_number_in_a_numeric_column_is_kept_as_text_and_counted(run_dir, tmp_path):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    data.write_bytes(data.read_bytes().replace(b",7.125,", b",nan,").replace(b",6.875,", b",6;875,")
                     .replace(b",3.5,", b",1e999,"))  # 1e999 is beyond the largest number a cell can hold
    path = tmp_path / "tables.xlsx"
    result = ct.write_workbook(ct.load_run(run_dir), path, sheets="figure")

    sheet = open_workbook(path)["7 Beta1999 p002_fig01"]
    assert column(sheet, "y") == ["nan", "6;875"]
    assert column(sheet, "x") == ["1e999", 4.5]
    assert result["text_in_numeric_columns"] == 3


@pytest.mark.parametrize("pdf, key, want", [
    ("[12] Alpha2001", "p002_fig01", "12 Alpha2001 p002_fig01"),
    ("[203] 10.1016j.chroma.2017.01.075", "p004_fig01", "203 10.1016j.chroma. p004_fig01"),
    ("[203] 10.1016j.chroma.2017.01.075", "", "203 10.1016j.chroma.2017.01.075"),
    ("a/b:c*d?e[f]g\\h", "p001_fig01", "a_b_c_d_e f g_h p001_fig01"),
    ("'quoted'", "", "quoted"),
    ("", "", "sheet"),
])
def test_sheet_name_has_no_character_excel_refuses_and_at_most_31_characters(pdf, key, want):
    assert ct.make_sheet_name(pdf, key, set()) == want
    assert len(want) <= 31


def test_sheet_names_stay_distinct_when_two_would_be_the_same_ignoring_case():
    used: set = set()
    assert ct.make_sheet_name("[12] Alpha2001", "p002_fig01", used) == "12 Alpha2001 p002_fig01"
    assert ct.make_sheet_name("[12] ALPHA2001", "p002_fig01", used) == "12 ALPHA2001 p002_fig01~2"
    assert ct.make_sheet_name("[12] alpha2001", "p002_fig01", used) == "12 alpha2001 p002_fig01~3"


def test_a_sheet_name_of_full_length_is_shortened_to_make_room_for_its_number():
    used: set = set()
    assert ct.make_sheet_name("[203] 10.1016j.chroma.2017.01.075", "p004_fig01", used) == "203 10.1016j.chroma. p004_fig01"
    assert ct.make_sheet_name("[203] 10.1016j.chroma.2017.01.075", "p004_fig01", used) == "203 10.1016j.chrom p004_fig01~2"


def test_a_pdf_named_like_an_index_sheet_gets_another_sheet_name(run_dir, tmp_path):
    summary = run_dir / "summary.csv"
    summary.write_text(summary.read_text(encoding="utf-8").replace("[7] Beta1999", "Figures"), encoding="utf-8")
    (run_dir / "[7] Beta1999").rename(run_dir / "Figures")
    path = tmp_path / "tables.xlsx"
    ct.write_workbook(ct.load_run(run_dir), path, sheets="pdf")

    assert open_workbook(path).sheetnames == INDEX_SHEETS + ["12 Alpha2001", "Figures~2"]


# ---------------------------------------------------------------------------
# Checks of the run folder while it is read
# ---------------------------------------------------------------------------


def problems_per_figure(run) -> list[int]:
    return [len(figure.problems) for figure in run.figures]


def test_a_sound_run_folder_has_no_problems(run_dir):
    assert ct.load_run(run_dir).problems == []


def test_a_data_csv_that_the_summary_names_but_that_is_missing_is_a_problem(run_dir):
    (run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv").unlink()

    run = ct.load_run(run_dir)
    assert problems_per_figure(run) == [0, 0, 1]
    assert run.problems == ["[7] Beta1999.pdf p002_fig01: data CSV not found: [7] Beta1999/data/p002_fig01.csv"]


def test_a_missing_metadata_file_is_a_problem_and_the_points_are_still_converted(run_dir, tmp_path):
    (run_dir / "[7] Beta1999" / "metadata" / "p002_fig01.json").unlink()

    run = ct.load_run(run_dir)
    assert problems_per_figure(run) == [0, 0, 1]
    ct.write_csv_tables(run, tmp_path / "out")
    rows = read_dicts(tmp_path / "out" / "points" / "[7] Beta1999.csv")
    assert [(r["x"], r["y"], r["x_axis_title"], r["y_axis_title"]) for r in rows] == [
        ("3.5", "7.125", "", ""), ("4.5", "6.875", "", "")]


def test_fewer_rows_in_a_data_csv_than_the_summary_counts_is_a_problem(run_dir):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    data.write_bytes(b"".join(data.read_bytes().splitlines(keepends=True)[:-1]))  # drop the last row

    run = ct.load_run(run_dir)
    assert run.figures[2].n_rows == 1
    assert problems_per_figure(run) == [0, 0, 2]
    against_summary, against_metadata = run.figures[2].problems
    assert "summary.csv" in against_summary and "1 row" in against_summary and "2 points" in against_summary
    assert "metadata" in against_metadata and "main/s1" in against_metadata


def test_a_column_of_the_data_csv_named_like_an_added_column_keeps_the_pipeline_value(run_dir, tmp_path):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    lines = data.read_text(encoding="utf-8").splitlines()
    text = "\n".join([lines[0] + ",x_scale"] + [line + ",from the pipeline" for line in lines[1:]]) + "\n"
    data.write_bytes(text.encode("utf-8"))

    ct.write_csv_tables(ct.load_run(run_dir, pdfs=["[7] Beta1999"]), tmp_path / "out")
    header, rows = read_table(tmp_path / "out" / "points" / "[7] Beta1999.csv")
    assert header == (["pdf_file", "page", "figure_label", "figure_status", "review_recommended"] + CSV_COLUMNS
                      + ["x_scale", "x_axis_title", "y_axis_title", "y_scale"])
    assert [row[header.index("x_scale")] for row in rows] == ["from the pipeline", "from the pipeline"]


def test_a_series_in_the_data_csv_that_the_metadata_does_not_list_is_a_problem(run_dir):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    data.write_bytes(data.read_bytes().replace(b",main,s1,", b",main,s9,"))

    run = ct.load_run(run_dir)
    assert problems_per_figure(run)[:2] == [0, 0]
    assert any("main/s9" in p for p in run.figures[2].problems)


def test_rows_that_carry_the_key_of_another_figure_are_a_problem(run_dir):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    data.write_bytes(data.read_bytes().replace(b"p002_fig01,main", b"p009_fig09,main"))

    assert problems_per_figure(ct.load_run(run_dir)) == [0, 0, 1]


def test_a_data_csv_with_a_header_and_no_rows_gives_no_table_of_points(run_dir, tmp_path):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    data.write_bytes(data.read_bytes().splitlines(keepends=True)[0])  # the header line alone

    run = ct.load_run(run_dir)
    ct.write_csv_tables(run, tmp_path / "out")
    ct.write_workbook(run, tmp_path / "tables.xlsx", sheets="figure")
    assert sorted(p.name for p in (tmp_path / "out" / "points").iterdir()) == ["[12] Alpha2001.csv"]
    assert [r["points_csv"] for r in read_dicts(tmp_path / "out" / "figures.csv")] == [
        "points/[12] Alpha2001.csv", "", ""]
    book = open_workbook(tmp_path / "tables.xlsx")
    assert book.sheetnames == INDEX_SHEETS + ["12 Alpha2001 p002_fig01"]
    assert column(book["figures"], "data_sheet") == ["12 Alpha2001 p002_fig01", None, None]


def test_a_row_with_too_few_cells_is_a_problem_and_is_still_written_with_empty_cells(run_dir, tmp_path):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    lines = data.read_bytes().splitlines(keepends=True)
    lines[2] = b"p002_fig01,main,s1,PCL,measured_marker,primary,1,4.5,,molar mass,6.875\n"  # 11 of 25 cells
    lines.append(b"p002_fig01,main\n")  # 2 of 25 cells
    data.write_bytes(b"".join(lines))

    run = ct.load_run(run_dir)
    assert any("2 row(s)" in p and "25 cells" in p for p in run.figures[2].problems)
    ct.write_csv_tables(run, tmp_path / "out")
    rows = read_dicts(tmp_path / "out" / "points" / "[7] Beta1999.csv")
    assert [(r["panel_id"], r["point_index"], r["x"], r["y"], r["y_unit"], r["x_px"], r["data_status"]) for r in rows] == [
        ("main", "0", "3.5", "7.125", "mL", "50.000", "digitized_estimate"),
        ("main", "1", "4.5", "6.875", "", "", ""),
        ("main", "", "", "", "", "", ""),
    ]
    assert [(r["x_axis_title"], r["y_axis_title"]) for r in rows] == [
        ("log M", "Elution volume / mL"), ("log M", "Elution volume / mL"), ("log M", "")]


def test_only_the_named_pdfs_are_read_when_pdfs_are_named(run_dir):
    by_file_name = ct.load_run(run_dir, pdfs=["[7] Beta1999.pdf"])
    by_stem = ct.load_run(run_dir, pdfs=["[12] alpha2001"])

    assert [(f.pdf_file, f.figure_key) for f in by_file_name.figures] == [("[7] Beta1999.pdf", "p002_fig01")]
    assert [(f.pdf_file, f.figure_key) for f in by_stem.figures] == [
        ("[12] Alpha2001.pdf", "p002_fig01"), ("[12] Alpha2001.pdf", "p005_scheme01")]


def test_naming_a_pdf_that_the_run_does_not_hold_is_refused(run_dir):
    with pytest.raises(ct.RunError, match="Gamma"):
        ct.load_run(run_dir, pdfs=["[7] Beta1999", "Gamma"])


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def files_in(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_cli_writes_the_csv_tables_and_the_workbook(run_dir, tmp_path):
    out = tmp_path / "tables"

    assert ct.main([str(run_dir), "-o", str(out)]) == 0
    assert files_in(out) == [
        "README.txt", "axes.csv", "figures.csv", "panels.csv", "points/[12] Alpha2001.csv",
        "points/[7] Beta1999.csv", "run.xlsx", "series.csv", "tables_manifest.json",
    ]
    assert open_workbook(out / "run.xlsx").sheetnames == INDEX_SHEETS + [
        "12 Alpha2001 p002_fig01", "7 Beta1999 p002_fig01"]
    assert len(read_dicts(out / "points" / "[12] Alpha2001.csv")) == 7


def test_cli_writes_next_to_the_run_folder_when_no_output_folder_is_given(run_dir):
    assert ct.main([str(run_dir), "--format", "csv"]) == 0
    assert (run_dir.parent / "run_tables" / "figures.csv").is_file()


def test_cli_format_option_limits_what_is_written(run_dir, tmp_path):
    assert ct.main([str(run_dir), "-o", str(tmp_path / "c"), "--format", "csv"]) == 0
    assert ct.main([str(run_dir), "-o", str(tmp_path / "x"), "--format", "excel"]) == 0

    assert files_in(tmp_path / "c") == [
        "README.txt", "axes.csv", "figures.csv", "panels.csv", "points/[12] Alpha2001.csv",
        "points/[7] Beta1999.csv", "series.csv", "tables_manifest.json",
    ]
    assert files_in(tmp_path / "x") == ["run.xlsx", "tables_manifest.json"]


def test_cli_sheets_and_name_options_shape_the_workbook(run_dir, tmp_path):
    out = tmp_path / "out"

    assert ct.main([str(run_dir), "-o", str(out), "--format", "excel", "--sheets", "pdf", "--name", "dev papers"]) == 0
    assert open_workbook(out / "dev papers.xlsx").sheetnames == INDEX_SHEETS + ["12 Alpha2001", "7 Beta1999"]


def test_cli_pdf_option_limits_every_table_to_the_named_pdf(run_dir, tmp_path):
    out = tmp_path / "out"

    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv", "--pdf", "[7] Beta1999"]) == 0
    assert [r["pdf_file"] for r in read_dicts(out / "figures.csv")] == ["[7] Beta1999.pdf"]
    assert [r["pdf_file"] for r in read_dicts(out / "axes.csv")] == ["[7] Beta1999.pdf"] * 2
    assert sorted(p.name for p in (out / "points").iterdir()) == ["[7] Beta1999.csv"]


def test_cli_with_an_unknown_pdf_name_fails_and_writes_nothing(run_dir, tmp_path, capsys):
    assert ct.main([str(run_dir), "-o", str(tmp_path / "out"), "--pdf", "Gamma"]) == 2
    assert not (tmp_path / "out").exists()
    assert "Gamma" in capsys.readouterr().err


def test_cli_csv_encoding_option_writes_files_without_a_byte_order_mark(run_dir, tmp_path):
    out = tmp_path / "out"

    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv", "--csv-encoding", "utf-8"]) == 0
    assert (out / "figures.csv").read_bytes()[:3] != b"\xef\xbb\xbf"
    assert (out / "points" / "[7] Beta1999.csv").read_bytes()[:3] != b"\xef\xbb\xbf"


def test_cli_refuses_to_write_into_the_run_folder(run_dir, capsys):
    before = tree_hashes(run_dir)

    assert ct.main([str(run_dir), "-o", str(run_dir / "tables")]) == 2
    assert ct.main([str(run_dir), "-o", str(run_dir)]) == 2
    assert tree_hashes(run_dir) == before
    assert "run folder" in capsys.readouterr().err


def test_cli_refuses_a_folder_that_is_not_a_chromfig_run(tmp_path, capsys):
    (tmp_path / "empty").mkdir()

    assert ct.main([str(tmp_path / "empty"), "-o", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()
    assert "summary.csv" in capsys.readouterr().err


def test_cli_does_not_write_over_earlier_tables_unless_told_to(run_dir, tmp_path):
    out = tmp_path / "out"
    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv"]) == 0
    (out / "figures.csv").write_text("mine", encoding="utf-8")

    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv"]) == 2
    assert (out / "figures.csv").read_text(encoding="utf-8") == "mine"
    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv", "--overwrite"]) == 0
    assert read_dicts(out / "figures.csv")[0]["figure_key"] == "p002_fig01"


def test_overwrite_removes_the_files_of_the_earlier_conversion_and_no_other_file(run_dir, tmp_path):
    out = tmp_path / "out"
    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv"]) == 0
    (out / "notes.txt").write_text("keep me", encoding="utf-8")

    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv", "--pdf", "[7] Beta1999", "--overwrite"]) == 0
    assert sorted(p.name for p in (out / "points").iterdir()) == ["[7] Beta1999.csv"]
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_a_conversion_that_stopped_half_way_is_marked_and_can_be_repeated_with_overwrite(run_dir, tmp_path, monkeypatch):
    out = tmp_path / "out"

    def workbook_is_open_in_excel(*args, **kwargs):
        raise PermissionError("the workbook is open in another program")

    with monkeypatch.context() as patch:
        patch.setattr(ct, "write_workbook", workbook_is_open_in_excel)
        assert ct.main([str(run_dir), "-o", str(out)]) == 2
    assert json.loads((out / "tables_manifest.json").read_text(encoding="utf-8"))["complete"] is False
    assert (out / "figures.csv").is_file() and not (out / "run.xlsx").exists()

    assert ct.main([str(run_dir), "-o", str(out)]) == 2  # still protected without --overwrite
    assert ct.main([str(run_dir), "-o", str(out), "--overwrite"]) == 0
    assert json.loads((out / "tables_manifest.json").read_text(encoding="utf-8"))["complete"] is True
    assert files_in(out) == [
        "README.txt", "axes.csv", "figures.csv", "panels.csv", "points/[12] Alpha2001.csv",
        "points/[7] Beta1999.csv", "run.xlsx", "series.csv", "tables_manifest.json",
    ]


def test_cli_reports_problems_of_the_run_folder_and_returns_1(run_dir, tmp_path, capsys):
    (run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv").unlink()
    out = tmp_path / "out"

    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv"]) == 1
    assert [bool(r["problems"]) for r in read_dicts(out / "figures.csv")] == [False, False, True]
    manifest = json.loads((out / "tables_manifest.json").read_text(encoding="utf-8"))
    assert manifest["problems"] == ["[7] Beta1999.pdf p002_fig01: data CSV not found: [7] Beta1999/data/p002_fig01.csv"]
    assert "data CSV not found" in capsys.readouterr().err


def test_cli_reports_a_value_that_is_not_a_number_in_a_numeric_column(run_dir, tmp_path):
    data = run_dir / "[7] Beta1999" / "data" / "p002_fig01.csv"
    data.write_bytes(data.read_bytes().replace(b",7.125,", b",nan,"))
    out = tmp_path / "out"

    assert ct.main([str(run_dir), "-o", str(out), "--format", "excel"]) == 1
    manifest = json.loads((out / "tables_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["problems"]) == 1 and "1 value" in manifest["problems"][0]


def test_the_run_folder_is_left_exactly_as_it_was(run_dir, tmp_path):
    before = tree_hashes(run_dir)

    assert ct.main([str(run_dir), "-o", str(tmp_path / "out")]) == 0
    assert tree_hashes(run_dir) == before


def test_manifest_records_what_was_read_and_what_was_written(run_dir, tmp_path):
    out = tmp_path / "out"
    assert ct.main([str(run_dir), "-o", str(out)]) == 0

    manifest = json.loads((out / "tables_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_dir"] == str(run_dir)
    assert manifest["source"]["summary_csv_sha256"] == hashlib.sha256((run_dir / "summary.csv").read_bytes()).hexdigest()
    assert (manifest["pipeline"]["chromfig"], manifest["pipeline"]["config_hash"]) == ("0.1.0", "c0ffee")
    assert manifest["data_status_statement"] == STATEMENT
    assert manifest["options"] == {"format": "both", "sheets": "figure", "pdf": [], "csv_encoding": "utf-8-sig"}
    assert manifest["counts"] == {
        "pdfs": 2, "figures": 3, "figures_by_status": {"partial": 1, "unsupported": 1, "digitized": 1},
        "figures_with_data": 2, "figures_review_recommended": 1, "point_rows": 9, "panels": 3, "axes": 7,
        "series": 5,
    }
    assert manifest["problems"] == []
    outputs = {entry["path"]: entry for entry in manifest["outputs"]}
    assert sorted(outputs) == [
        "README.txt", "axes.csv", "figures.csv", "panels.csv", "points/[12] Alpha2001.csv",
        "points/[7] Beta1999.csv", "run.xlsx", "series.csv",
    ]
    assert (outputs["points/[12] Alpha2001.csv"]["rows"], outputs["points/[7] Beta1999.csv"]["rows"]) == (7, 2)
    assert (outputs["figures.csv"]["rows"], outputs["axes.csv"]["rows"], outputs["series.csv"]["rows"]) == (3, 7, 5)
    assert outputs["run.xlsx"]["point_rows"] == 9
    for name, entry in outputs.items():
        assert entry["sha256"] == hashlib.sha256((out / name).read_bytes()).hexdigest(), name


def test_readme_txt_carries_the_data_status_statement(run_dir, tmp_path):
    out = tmp_path / "out"
    assert ct.main([str(run_dir), "-o", str(out), "--format", "csv"]) == 0

    assert STATEMENT in (out / "README.txt").read_text(encoding="utf-8-sig")


def test_the_script_runs_as_a_program(run_dir, tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, ct.__file__, str(run_dir), "-o", str(tmp_path / "out"), "--format", "csv"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out" / "points" / "[7] Beta1999.csv").is_file()
