"""Shared helpers of the vision-model cross-check tests: a small synthetic run and folder snapshots."""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
from pathlib import Path
from typing import Optional, Sequence

from chromfig.config import PipelineConfig
from chromfig.export import write_figure_outputs, write_run_outputs
from chromfig.flags import make_flag
from chromfig.models import Classification, FigureCandidate, FigureResult, Tick
from chromfig.vlm import PROMPT_VERSIONS, load_job_module

from test_export import PROVENANCE, cal, make_axis, make_panel, make_series, raster

PDF = "paper.pdf"
STEM = "paper"
# Fixed versions, so that the metadata does not depend on the environment the tests run in.
SOFTWARE = {"chromfig": "0.1.0", "python": "3.11.0", "numpy": None, "scipy": None, "pillow": None, "pymupdf": None, "matplotlib": None}

# The client options the cluster job (job/run_stages.sh) sends, per role: the shipped request settings.
_SHIPPED_CLIENT_OPTIONS = ["--max-side", "1536", "--checker-with-crop", "--temperature", "0", "--seed", "1234",
                           "--extra-body", '{"chat_template_kwargs": {"enable_thinking": false}}',
                           "--reader-max-tokens", "8192", "--checker-max-tokens", "8192"]
CLIENT_ARGS: dict[str, list[str]] = {
    "reader": ["--mode", "reader"] + _SHIPPED_CLIENT_OPTIONS,
    "checker": ["--mode", "checker"] + _SHIPPED_CLIENT_OPTIONS + ["--summary-without-flags"],
}


def _candidate(key: str, number: str) -> FigureCandidate:
    return FigureCandidate(
        figure_key=key, pdf_path=PDF, page_number=1, page_size_pt=(600.0, 800.0), bbox_pt=(0.0, 0.0, 500.0, 400.0),
        figure_number=number, figure_label=f"Fig. {number}", caption=f"Fig. {number}. Synthetic figure {number}.",
    )


def _digitized() -> FigureResult:
    ticks = [Tick(pos, value=value, label=f"{value:g}", used_in_fit=True) for pos, value in ((100.0, 0.0), (150.0, 5.0), (200.0, 10.0))]
    x_axis = make_axis("x", cal(0.1, -10.0), ticks=ticks, title_raw="Retention time (min)", quantity="Retention time", unit="min", labelled_range=(0.0, 10.0))
    y_axis = make_axis("y", cal(-1.0, 300.0))
    first = make_series([100.0, 150.0, 200.0], [150.0, 120.0, 180.0], series_id="s1", label="PS 10k", color_rgb=(220, 30, 30), line_style="solid")
    second = make_series([100.0, 150.0, 200.0], [190.0, 140.0, 200.0], series_id="s2", label="PS 20k", color_rgb=(30, 60, 220), line_style="dashed")
    panel = make_panel(x_axis, [y_axis], [first, second], panel_id="a")
    panel.printed_label = "a"
    return FigureResult(candidate=_candidate("p001_fig01", "1"), status="digitized", panels=[panel], render_dpi=300.0,
                        classification=Classification("chromatogram", "sec", 3.0))


def _partial() -> FigureResult:
    panel = make_panel(make_axis("x", cal(0.1, 0.0)), [make_axis("y", None)], [make_series([100.0, 200.0], [150.0, 200.0], color_rgb=(0, 0, 0))])
    panel.flags.append(make_flag("calibration_failed", scope="panel"))
    return FigureResult(candidate=_candidate("p001_fig02", "2"), status="partial", status_reason="y axis not calibrated", panels=[panel], render_dpi=300.0)


def _unsupported() -> FigureResult:
    result = FigureResult(candidate=_candidate("p001_fig03", "3"), status="unsupported", status_reason="no plot axes found", render_dpi=300.0,
                          classification=Classification("other", "schematic", 1.0))
    result.flags.append(make_flag("ocr_disabled"))
    return result


def small_run(root: Path, *, newline: str = "\r\n") -> Path:
    """A run folder at ``root`` with one PDF folder ``paper`` and three figures; returns ``root``.

    ``p001_fig01`` is digitized (panel ``a``, two labelled curves, an x axis with three
    labelled ticks), ``p001_fig02`` partial without ticks, ``p001_fig03`` unsupported without
    a CSV. Every metadata file is rewritten afterwards with ``newline`` so that the bytes do not
    depend on the operating system.
    """
    root = Path(root)
    cfg = PipelineConfig()
    results = [_digitized(), _partial(), _unsupported()]
    for result in results:
        write_figure_outputs(result, raster(), root, PROVENANCE, cfg, stem=STEM, software=SOFTWARE)
    record = {"path": PDF, "file_name": PDF, "output_dir": STEM, "n_candidates": len(results), "unplaced": [],
              "pdf_health": {"repaired": False, "content_errors": 0, "n_warnings": 0, "warnings": []}}
    write_run_outputs({PDF: results}, root, cfg, pdf_records={PDF: record}, software=SOFTWARE)
    for path in sorted((root / STEM / "metadata").glob("*.json")):
        text = path.read_text(encoding="utf-8")
        with path.open("w", encoding="utf-8", newline=newline) as handle:
            handle.write(text)
    return root


def snapshot(root: Path) -> dict[str, bytes]:
    """Every file under ``root``: POSIX relative path -> bytes."""
    root = Path(root)
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def reader_panel(letter: str = "a", box: Sequence[float] = (0.04, 0.025, 0.96, 0.85), *, x_title: Optional[str] = None,
                 x_scale: str = "linear", x_ticks: Sequence[str] = (), y_title: Optional[str] = None,
                 series_labels: Sequence[Optional[str]] = (), plot_kind: str = "xy_lines") -> dict:
    """One panel of a schema-valid reader answer (job/prompts/reader_schema.json), one curve per label."""
    series = [{"kind": "curve", "color": "black", "line_style": "solid", "marker_shape": "none", "marker_fill": "none",
               "legend_label": label, "y_axis": "primary"} for label in series_labels]
    entries = [label for label in series_labels if label]
    return {
        "panel_letter": letter, "is_inset": False, "host_letter": "", "plot_kind": plot_kind, "box": list(box),
        "x_axis": {"title": x_title, "unit": None, "scale": x_scale, "tick_labels": list(x_ticks)},
        "y_axis": {"title": y_title, "unit": None, "scale": "linear", "tick_labels": []},
        "y2_axis": None, "n_series": len(series), "series": series,
        "legend": {"present": bool(entries), "entries": entries, "box": None}, "non_data": [],
    }


def reader_answer(*panels: dict) -> dict:
    """A reader answer with these panels."""
    return {"panels": list(panels), "notes": ""}


def fake_answers(bundle: Path, out: Path, *, canned: Optional[dict[str, dict[str, dict]]] = None,
                 server_args: Sequence[str] = (), job_id: str = "J1") -> Path:
    """Answers for ``bundle`` in ``out`` as the cluster job leaves them (reader/, checker/, provenance/<job_id>/).

    The payload's client asks the payload's fake server (in this process) with the shipped settings.
    ``canned`` maps a figure id to {"reader": answer, "checker": answer}; the server returns the
    canned answer for the image the client sends last (the crop for the reader; the overlay, or the
    crop when there is none, for the checker) together with that figure's request text, and its
    minimal valid answer otherwise.
    """
    bundle, out = Path(bundle), Path(out)
    client = load_job_module("vlm_client")
    fake = load_job_module("fake_server")
    manifest_bytes = (bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    figures = {fig["id"]: fig for fig in manifest["figures"]}
    # The server looks an answer up by "<sha256 of the last image>:<sha256 of the user text>" first. The
    # synthetic figures share one crop image, so the image alone would give every figure the same reader
    # answer; the user text (figure label, summary) tells them apart. The key is computed from the
    # messages the client builds, with the server's own functions.
    by_image: dict[str, dict[str, dict]] = {}
    for fid, answers in (canned or {}).items():
        fig = figures[fid]  # a KeyError names a figure that is not in the bundle
        for mode, answer in answers.items():
            args = client.parse_args(CLIENT_ARGS[mode] + ["--bundle", str(bundle), "--out", str(out), "--model", "fake-vlm"])
            messages, images = client.build_messages(mode, client.load_prompt(mode), fig, bundle, args)
            info = fig["overlay"] if mode == "checker" and fig.get("overlay") else fig["crop"]
            last_image = client.pick_image(bundle, fid, info, 1536)["sha256"]
            assert images[-1]["sha256"] == last_image == fake._images(messages)[-1]
            key = last_image + ":" + hashlib.sha256(fake._user_text(messages).encode("utf-8")).hexdigest()
            by_image.setdefault(key, {})[mode] = answer
    with tempfile.TemporaryDirectory() as tmp:  # outside ``out``: it holds only what the job packs
        answers_file = Path(tmp) / "answers.json"
        answers_file.write_text(json.dumps(by_image), encoding="utf-8")
        server = fake.serve(fake.parse_args(["--port", "0", "--answers", str(answers_file), *server_args]))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/v1"
            for mode in ("reader", "checker"):
                rc = client.main(CLIENT_ARGS[mode] + ["--bundle", str(bundle), "--out", str(out), "--base-url", url,
                                                      "--model", "fake-vlm", "--backoff", "0.01"])
                if rc not in (0, 3):  # 3: some figures ended in an HTTP error, which is part of what tests ask for
                    raise RuntimeError(f"vlm_client --mode {mode} exited {rc}")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
    prov = out / "provenance" / job_id
    prov.mkdir(parents=True, exist_ok=True)
    (prov / "bundle_id.txt").write_bytes(f"{manifest['bundle_id']}\n".encode("ascii"))
    (prov / "prompt_versions.txt").write_bytes("".join(f"{m}={v}\n" for m, v in PROMPT_VERSIONS.items()).encode("ascii"))
    (prov / "bundle_manifest.json").write_bytes(manifest_bytes)
    # the last lines the job writes when every stage ran (job/run_stages.sh)
    (prov / "job_status.txt").write_bytes(b"stage reader: done\nstage checker: done\nall stages done: reader checker\n")
    return out
