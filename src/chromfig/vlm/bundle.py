"""The bundle: everything the cluster job needs from one finished chromfig run.

For every selected figure of a run the bundle holds the figure crop, the overlay (when the
run has one), downscaled copies of both and a compact text summary of what the pipeline
exported; ``manifest.json`` describes them, and ``job/`` holds the cluster job folder. The
summary format, the figure ids and the downscaled copies are those of the pilot kit's
``make_bundle.py``.

The **bundle id** is a SHA-256 over the sorted figure ids, each with the SHA-256 of its
crop, of its overlay (or the word ``none``) and of its summary text. The downscaled copies
are not part of it, because their bytes depend on the imaging library's version.

Imports stay light: Pillow and the standard library only.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.resources
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from PIL import Image

from chromfig import __version__
from chromfig.vlm import PROMPT_VERSIONS, job_payload
from chromfig.vlm.site import bundle_name, read_site, render_job_slurm, render_site_env

BUNDLE_VERSION = "2"
VARIANT_SIDES = (1024, 1536, 2048)

# Payload files that are not sent to the cluster.
_NOT_SHIPPED = {"fake_server.py"}


class BundleError(ValueError):
    """The run cannot be bundled as asked."""


# ---------------------------------------------------------------------------
# Ports of the pilot kit (make_bundle.py), same behaviour
# ---------------------------------------------------------------------------

# A few named colours, enough to describe a series colour in words for the model.
_NAMED = {
    "black": (0, 0, 0), "dark grey": (64, 64, 64), "grey": (128, 128, 128), "light grey": (192, 192, 192),
    "red": (220, 30, 30), "dark red": (140, 0, 0), "orange": (245, 140, 20), "yellow": (230, 210, 30),
    "green": (30, 160, 50), "dark green": (0, 100, 0), "cyan": (20, 190, 210), "blue": (30, 60, 220),
    "dark blue": (0, 0, 130), "purple": (130, 40, 160), "magenta": (220, 40, 200), "pink": (240, 150, 180),
    "brown": (130, 80, 30), "olive": (128, 128, 0), "white": (255, 255, 255),
}


def _colour_name(rgb: Optional[list]) -> str:
    if not rgb or len(rgb) < 3:
        return "unknown"
    r, g, b = (int(v) for v in rgb[:3])
    name = min(_NAMED, key=lambda n: sum((a - c) ** 2 for a, c in zip((r, g, b), _NAMED[n])))
    return f"{name} (#{r:02x}{g:02x}{b:02x})"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """SHA-256 of the UTF-8 bytes of an LF text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def figure_id(pdf_stem: str, key: str) -> str:
    """Stable, filesystem-safe id: '[201] Ahmed2009' + 'p005_fig02' -> '201_Ahmed2009__p005_fig02'."""
    stem = re.sub(r"[^A-Za-z0-9.]+", "_", pdf_stem).strip("_")
    return f"{stem}__{key}"


def _num(v: Any) -> str:
    if v is None:
        return "?"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return str(f)
    return f"{f:.4g}"


def _axis_line(axis: dict) -> str:
    name = "x" if axis.get("orientation") == "x" else ("y2" if axis.get("role") == "secondary" else "y")
    ticks = [t for t in axis.get("ticks") or [] if t.get("value") is not None]
    ticks.sort(key=lambda t: float(t.get("pos_px") or 0.0))
    if axis.get("orientation") == "y":
        ticks = ticks[::-1]  # bottom to top, as values usually increase upward
    tick_txt = f"labelled ticks {_num(ticks[0]['value'])} ... {_num(ticks[-1]['value'])} ({len(ticks)} read)" if ticks else "no tick values read"
    if axis.get("slope") is not None and axis.get("calibration_method"):
        cal = f"calibrated ({axis.get('calibration_method')}, {axis.get('n_ticks_used')} ticks used)"
    else:
        cal = "not calibrated (values relative)"
    mult = f"; multiplier {axis.get('multiplier')}" if axis.get("multiplier") else ""
    return (f"  axis {name} ({axis.get('side')}): title \"{axis.get('title_raw') or ''}\"; unit {axis.get('unit') or 'none'}; "
            f"scale {axis.get('scale') or 'none'}; {tick_txt}; {cal}{mult}")


def _series_line(s: dict) -> str:
    xr, yr = s.get("x_range") or [None, None], s.get("y_range") or [None, None]
    style = []
    if s.get("line_style"):
        style.append(f"line {s['line_style']}")
    if s.get("marker_shape"):
        style.append(f"marker {s['marker_shape']}{' filled' if s.get('marker_filled') else (' open' if s.get('marker_filled') is False else '')}")
    rel = " (y relative)" if s.get("y_is_relative") else ""
    y2 = " on secondary y" if s.get("y_axis_role") == "secondary" else ""
    label = f"\"{s['label']}\"" if s.get("label") else "none"
    return (f"  series {s.get('series_id')}: {s.get('series_type')}{y2}; label {label}; colour in figure {_colour_name(s.get('color_rgb'))}"
            f"{'; ' + ', '.join(style) if style else ''}; {s.get('n_points')} points; "
            f"x {_num(xr[0])} to {_num(xr[1])}; y {_num(yr[0])} to {_num(yr[1])}{rel}")


def _flag_codes(flags: list) -> str:
    codes: dict[str, int] = {}
    for f in flags or []:
        codes[str(f.get("code"))] = codes.get(str(f.get("code")), 0) + 1
    return ", ".join(f"{c}" + (f" x{n}" if n > 1 else "") for c, n in sorted(codes.items())) or "none"


def csv_series(csv_path: Path) -> Optional[set[tuple[str, str]]]:
    """(panel id, series id) present in the exported CSV, or None when no CSV was written."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return None
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        return {(r["panel_id"], r["series_id"]) for r in csv.DictReader(fh)}


def summarize(meta: dict, in_csv: Optional[set] = None) -> str:
    """Compact text of what the pipeline exported for one figure (the checker's text input).

    ``in_csv`` holds the (panel, series) pairs written to the data CSV; series listed in the
    metadata but absent from the CSV are marked, because they carry no exported values.
    """
    lines = [f"status: {meta.get('status')}" + (f" ({meta.get('status_reason')})" if meta.get("status_reason") else "")]
    cls = meta.get("classification") or {}
    lines.append(f"figure class: {cls.get('label') or 'none'}" + (f" / {cls.get('subtype')}" if cls.get("subtype") else ""))
    panels = meta.get("panels") or []
    lines.append(f"panels exported: {len(panels)}")
    for p in panels:
        pc = (p.get("classification") or {}).get("label") or "none"
        inset = f"; inset of {p['inset_of']}" if p.get("inset_of") else ""
        state = (p.get("outcome") or {}).get("state")
        lines.append(f"panel {p.get('panel_id')}: printed label {p.get('printed_label') or 'none'}; class {pc}; state {state}{inset}")
        for a in p.get("axes") or []:
            lines.append(_axis_line(a))
        series = p.get("series") or []
        lines.append(f"  series exported: {len(series)}")
        for s in series:
            missing = in_csv is not None and (str(p.get("panel_id")), str(s.get("series_id"))) not in in_csv
            lines.append(_series_line(s) + ("; NOT in the data file" if (missing or in_csv is None) else ""))
        entries = [e.get("label") for e in p.get("legend_entries") or [] if e.get("label")]
        if entries:
            lines.append("  legend text read: " + "; ".join(f"\"{e}\"" for e in entries))
        codes = list(p.get("flags") or []) + [f for s in series for f in s.get("flags") or []] + [f for a in p.get("axes") or [] for f in a.get("flags") or []]
        lines.append(f"  flags: {_flag_codes(codes)}")
    lines.append(f"figure flags: {_flag_codes(meta.get('flags') or [])}")
    return "\n".join(lines) + "\n"


def write_variants(src: Path, dest_dir: Path, stem: str) -> dict[str, Any]:
    """Copy an image and write downscaled variants; return sizes and hashes."""
    dest = Path(dest_dir) / f"{stem}.png"
    shutil.copyfile(src, dest)
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        info: dict[str, Any] = {"file": dest.name, "width": w, "height": h, "sha256": sha256_file(dest), "bytes": dest.stat().st_size, "variants": []}
        for side in VARIANT_SIDES:
            if max(w, h) <= side:
                continue
            scale = side / max(w, h)
            small = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
            vpath = Path(dest_dir) / f"{stem}_{side}.png"
            small.save(vpath, optimize=True)
            info["variants"].append({"file": vpath.name, "long_side": side, "width": small.size[0], "height": small.size[1], "sha256": sha256_file(vpath), "bytes": vpath.stat().st_size})
    return info


# ---------------------------------------------------------------------------
# Figures of a run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunFigure:
    """One figure of a run and the paths of its files (overlay ``None`` when the run has none)."""

    figure_id: str
    pdf_file: str
    output_dir: str
    figure_key: str
    metadata_path: Path
    crop_path: Path
    overlay_path: Optional[Path]
    csv_path: Path


def _run_figure(run_dir: Path, pdf_file: str, output_dir: str, key: str) -> RunFigure:
    folder = Path(run_dir) / output_dir
    overlay = folder / "overlays" / f"{key}_overlay.png"
    return RunFigure(
        figure_id=figure_id(output_dir, key),
        pdf_file=pdf_file,
        output_dir=output_dir,
        figure_key=key,
        metadata_path=folder / "metadata" / f"{key}.json",
        crop_path=folder / "figures" / f"{key}.png",
        overlay_path=overlay if overlay.is_file() else None,
        csv_path=folder / "data" / f"{key}.csv",
    )


def run_figures(
    run_dir: Path, pdfs: Sequence[str] = (), figures: Sequence[str] = ()
) -> tuple[list[RunFigure], list[dict[str, str]]]:
    """The figures of ``summary.csv`` in file order, and the rows that cannot be bundled.

    ``pdfs`` selects rows whose ``pdf_file`` or ``output_dir`` is listed, ``figures`` rows
    whose figure id is listed; an empty selection takes every row. Two selected rows that
    give one figure id are refused before any row is skipped.
    """
    run_dir = Path(run_dir)
    summary = run_dir / "summary.csv"
    if not summary.is_file():
        raise BundleError(f"{run_dir}: no summary.csv; is this the output folder of a chromfig run?")
    with summary.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    wanted_pdfs, wanted_figures = set(pdfs), set(figures)
    selected = []
    for row in rows:
        pdf_file, output_dir, key = row.get("pdf_file") or "", row.get("output_dir") or "", row.get("figure_key") or ""
        if wanted_pdfs and pdf_file not in wanted_pdfs and output_dir not in wanted_pdfs:
            continue
        if wanted_figures and figure_id(output_dir, key) not in wanted_figures:
            continue
        selected.append((pdf_file, output_dir, key))

    seen: dict[str, str] = {}
    for _, output_dir, key in selected:
        if key == "document":
            continue
        fid = figure_id(output_dir, key)
        if fid in seen:
            raise BundleError(
                f"two rows of summary.csv give the figure id {fid}: PDF folders {seen[fid]!r} and {output_dir!r} (figure {key})"
            )
        seen[fid] = output_dir

    found: list[RunFigure] = []
    skipped: list[dict[str, str]] = []
    for pdf_file, output_dir, key in selected:
        reason = None
        fig = None
        if key == "document":
            reason = "document row: the PDF failed"
        else:
            fig = _run_figure(run_dir, pdf_file, output_dir, key)
            if not fig.metadata_path.is_file():
                reason = "metadata file missing"
            elif not fig.crop_path.is_file():
                reason = "figure image missing"
        if reason is not None:
            skipped.append({"pdf_file": pdf_file, "output_dir": output_dir, "figure_key": key, "reason": reason})
        else:
            found.append(fig)
    return found, skipped


def _metadata(fig: RunFigure) -> dict[str, Any]:
    return json.loads(fig.metadata_path.read_text(encoding="utf-8"))


def summary_text(fig: RunFigure) -> str:
    """The summary text of a figure (LF line ends), from its metadata and its CSV."""
    return summarize(_metadata(fig), csv_series(fig.csv_path))


def figure_hashes(fig: RunFigure) -> tuple[str, Optional[str], str]:
    """SHA-256 of the crop, of the overlay (``None`` without one) and of the summary text."""
    overlay = sha256_file(fig.overlay_path) if fig.overlay_path is not None else None
    return sha256_file(fig.crop_path), overlay, sha256_text(summary_text(fig))


def compute_bundle_id(entries: Iterable[tuple[str, str, Optional[str], str]]) -> str:
    """SHA-256 over the sorted (figure id, crop, overlay or 'none', summary) hashes."""
    rows = sorted([fid, crop, overlay if overlay else "none", summary] for fid, crop, overlay, summary in entries)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()


def run_bundle_id(run_dir: Path, manifest_figures: Sequence[Mapping[str, Any]]) -> str:
    """The bundle id of the manifest's figures, computed from the run as it is now."""
    entries = []
    for item in manifest_figures:
        stem, key = str(item["pdf_stem"]), str(item["figure_key"])
        fig = _run_figure(Path(run_dir), str(item.get("paper") or ""), stem, key)
        for what, path in (("metadata file", fig.metadata_path), ("figure image", fig.crop_path)):
            if not path.is_file():
                raise BundleError(f"figure {fig.figure_id} (PDF folder {stem!r}, figure {key}): {what} missing in the run: {path}")
        entries.append((fig.figure_id, *figure_hashes(fig)))
    return compute_bundle_id(entries)


# ---------------------------------------------------------------------------
# Writing the bundle
# ---------------------------------------------------------------------------


def _run_config_hash(run_dir: Path) -> Optional[str]:
    path = run_dir / "run_manifest.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8")).get("config_hash")
    return str(value) if value is not None else None


def _copy_job_folder(dest: Path) -> None:
    """Copy the payload into ``dest``: every source file except the test server and any bytecode."""
    with importlib.resources.as_file(job_payload()) as src:
        src = Path(src)
        for path in sorted(src.rglob("*")):
            rel = path.relative_to(src)
            if "__pycache__" in rel.parts or not path.is_file() or rel.as_posix() in _NOT_SHIPPED:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def _write_lf(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def build(
    run_dir: Path,
    out: Path,
    *,
    pdfs: Sequence[str] = (),
    figures: Sequence[str] = (),
    job_folder: bool = True,
    site_file: Optional[Path] = None,
) -> dict[str, Any]:
    """Write the bundle of a run into ``out`` (which must not exist or be empty)."""
    run_dir, out = Path(run_dir), Path(out)
    site = read_site(Path(site_file)) if site_file is not None else None
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise BundleError(f"{out} exists and is not empty; choose a new folder for the bundle")
    found, skipped = run_figures(run_dir, pdfs, figures)

    (out / "figures").mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    id_rows = []
    for fig in found:
        meta = _metadata(fig)
        summary = summarize(meta, csv_series(fig.csv_path))
        fdir = out / "figures" / fig.figure_id
        fdir.mkdir()
        crop = write_variants(fig.crop_path, fdir, "crop")
        overlay = write_variants(fig.overlay_path, fdir, "overlay") if fig.overlay_path is not None else None
        _write_lf(fdir / "summary.txt", summary)
        summary_sha = sha256_text(summary)
        id_rows.append((fig.figure_id, crop["sha256"], overlay["sha256"] if overlay else None, summary_sha))
        info = meta.get("figure") or {}
        entries.append({
            "id": fig.figure_id,
            "paper": fig.pdf_file,
            "pdf_stem": fig.output_dir,
            "figure_key": fig.figure_key,
            "printed_label": info.get("figure_label") or "",
            "figure_number": info.get("figure_number"),
            "is_scheme": bool(info.get("is_scheme")),
            "page": info.get("page"),
            "caption": info.get("caption") or "",
            "status": meta.get("status"),
            "crop": crop,
            "overlay": overlay,
            "summary": {"file": "summary.txt", "sha256": summary_sha},
            "source_metadata_sha256": sha256_file(fig.metadata_path),
        })

    bundle_id = compute_bundle_id(id_rows)
    n_overlays = sum(1 for e in entries if e["overlay"])
    doc = {
        "bundle_version": BUNDLE_VERSION,
        "chromfig_version": __version__,
        "run_config_hash": _run_config_hash(run_dir),
        "run_folder": run_dir.resolve().name,
        "prompt_versions": dict(PROMPT_VERSIONS),
        "bundle_id": bundle_id,
        "variant_long_sides": list(VARIANT_SIDES),
        "n_figures": len(entries),
        "n_overlays": n_overlays,
        "papers": sorted({e["paper"] for e in entries}),
        "skipped": skipped,
        "figures": entries,
    }
    _write_lf(out / "manifest.json", json.dumps(doc, indent=1, ensure_ascii=False))

    job = "none"
    if job_folder:
        _copy_job_folder(out / "job")
        job = "template"
        if site is not None:
            template = (job_payload() / "job.slurm.template").read_text(encoding="utf-8")
            _write_lf(out / "job" / "job.slurm", render_job_slurm(template, site, bundle_name(bundle_id)))
            _write_lf(out / "job" / "site.env", render_site_env(site))
            job = "rendered"
    return {
        "bundle_id": bundle_id,
        "bundle_name": bundle_name(bundle_id),
        "n_figures": len(entries),
        "n_overlays": n_overlays,
        "n_skipped": len(skipped),
        "job": job,
    }
