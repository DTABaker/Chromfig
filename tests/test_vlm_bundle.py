"""The bundle that carries one chromfig run to the cluster job of the vision-model cross-check."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from chromfig.vlm import PROMPT_VERSIONS, job_payload
from chromfig.vlm.bundle import (
    BundleError,
    build,
    compute_bundle_id,
    figure_hashes,
    figure_id,
    run_bundle_id,
    run_figures,
    sha256_file,
    summary_text,
    write_variants,
)
from chromfig.vlm.site import SiteError

from vlm_helpers import small_run, snapshot

GOLDEN = Path(__file__).parent / "data" / "vlm" / "kit_summaries.json"
SITE = (
    "PARTITION=bigTiger\n"
    "GPU_REQUEST=gpu:rtx_6000:1\n"
    "ROOT=/project/acct/chromfig_vlm\n"
    "MODEL_REVISION=c3a462cc3d38cf351f3b26cbd763469eeb74ef81\n"
    "SERVER_BASE_PYTHON=/project/acct/miniconda3/bin/python\n"
)


def _run(tmp_path: Path) -> Path:
    return small_run(tmp_path / "run")


def _manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def _append_rows(run: Path, rows: list[dict[str, str]]) -> None:
    path = run / "summary.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        columns = next(csv.reader(handle))
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", restval="")
        writer.writerows(rows)


def _payload_files() -> dict[str, bytes]:
    return {rel: data for rel, data in snapshot(Path(str(job_payload()))).items() if "__pycache__" not in rel}


def test_figure_id_is_the_pilots():
    assert figure_id("[201] Ahmed2009", "p005_fig02") == "201_Ahmed2009__p005_fig02"
    assert figure_id("[289] 10.1016j.chroma.2014.12.022", "p003_fig04") == "289_10.1016j.chroma.2014.12.022__p003_fig04"


def test_summary_text_is_the_pilot_kits(tmp_path):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    figures, skipped = run_figures(_run(tmp_path))
    assert skipped == []
    assert sorted(fig.figure_key for fig in figures) == sorted(golden)
    for fig in figures:
        text = summary_text(fig)
        assert text == golden[fig.figure_key]
    joined = "".join(summary_text(fig) for fig in figures)
    assert "\n  flags: " in joined, "the flag lines are kept in the bundle"


def test_bundle_layout_and_manifest(tmp_path):
    run = _run(tmp_path)
    out = tmp_path / "bundle"
    result = build(run, out)
    manifest = _manifest(out)
    assert result["n_figures"] == manifest["n_figures"] == 3
    assert result["bundle_id"] == manifest["bundle_id"]
    assert re.fullmatch("[0-9a-f]{64}", manifest["bundle_id"])
    assert manifest["prompt_versions"] == PROMPT_VERSIONS
    assert manifest["run_folder"] == "run"
    assert manifest["run_config_hash"] == json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))["config_hash"]
    assert "source_pipeline_run" not in manifest
    assert manifest["skipped"] == []
    allowed = {"manifest.json"}
    for entry in manifest["figures"]:
        fdir = out / "figures" / entry["id"]
        assert entry["pdf_stem"] == "paper" and entry["id"] == figure_id("paper", entry["figure_key"])
        assert (fdir / "crop.png").read_bytes() == (run / "paper" / "figures" / f"{entry['figure_key']}.png").read_bytes()
        summary = (fdir / "summary.txt").read_bytes()
        assert b"\r" not in summary
        assert entry["summary"]["sha256"] == sha256_file(fdir / "summary.txt")
        assert entry["printed_label"] == "Fig. " + entry["figure_number"]
        if entry["overlay"] is not None:
            assert (fdir / "overlay.png").read_bytes() == (run / "paper" / "overlays" / f"{entry['figure_key']}_overlay.png").read_bytes()
        for name in [p.name for p in fdir.iterdir()]:
            assert re.fullmatch(r"(crop|overlay)(_\d+)?\.png|summary\.txt", name), name
            allowed.add(f"figures/{entry['id']}/{name}")
    files = {rel for rel in snapshot(out) if not rel.startswith("job/")}
    assert files == allowed


def test_write_variants_sizes(tmp_path):
    wide = tmp_path / "wide.png"
    Image.new("RGB", (3000, 1000), (200, 10, 10)).save(wide)
    (tmp_path / "a").mkdir()
    info = write_variants(wide, tmp_path / "a", "crop")
    assert (info["width"], info["height"]) == (3000, 1000)
    assert [v["long_side"] for v in info["variants"]] == [1024, 1536, 2048]
    assert [(v["width"], v["height"]) for v in info["variants"]] == [(1024, 341), (1536, 512), (2048, 683)]
    for variant in info["variants"]:
        with Image.open(tmp_path / "a" / variant["file"]) as im:
            assert im.size == (variant["width"], variant["height"])
    small = tmp_path / "small.png"
    Image.new("RGB", (500, 400), (0, 0, 0)).save(small)
    (tmp_path / "b").mkdir()
    assert write_variants(small, tmp_path / "b", "crop")["variants"] == []


def test_bundle_id_is_order_free_and_ignores_variants(tmp_path):
    run = _run(tmp_path)
    # the synthetic crops are 500 px wide; a larger crop gets downscaled copies in the bundle
    Image.new("RGB", (1200, 800), (255, 255, 255)).save(run / "paper" / "figures" / "p001_fig01.png")
    figures, _ = run_figures(run)
    entries = [(fig.figure_id, *figure_hashes(fig)) for fig in figures]
    assert compute_bundle_id(reversed(entries)) == compute_bundle_id(entries)
    changed = [entries[0][:3] + ("0" * 64,)] + entries[1:]
    assert compute_bundle_id(changed) != compute_bundle_id(entries)
    out = tmp_path / "bundle"
    build(run, out)
    manifest = _manifest(out)
    assert compute_bundle_id(entries) == manifest["bundle_id"]
    assert run_bundle_id(run, manifest["figures"]) == manifest["bundle_id"]
    variants = sorted(out.glob("figures/*/crop_*.png"))
    assert variants, "the small run must have a downscaled copy to overwrite"
    variants[0].write_bytes(b"not the same image")
    assert run_bundle_id(run, manifest["figures"]) == manifest["bundle_id"]
    crop = run / "paper" / "figures" / "p001_fig01.png"
    data = bytearray(crop.read_bytes())
    data[-1] ^= 0xFF
    crop.write_bytes(bytes(data))
    assert run_bundle_id(run, manifest["figures"]) != manifest["bundle_id"]


def test_run_bundle_id_names_a_missing_figure(tmp_path):
    run = _run(tmp_path)
    out = tmp_path / "bundle"
    build(run, out)
    (run / "paper" / "figures" / "p001_fig02.png").unlink()
    with pytest.raises(BundleError) as err:
        run_bundle_id(run, _manifest(out)["figures"])
    assert "p001_fig02" in str(err.value)


def test_selection_by_pdf_and_figure(tmp_path):
    run = _run(tmp_path)
    assert len(run_figures(run, pdfs=["paper"])[0]) == 3
    assert len(run_figures(run, pdfs=["paper.pdf"])[0]) == 3
    assert run_figures(run, pdfs=["other"])[0] == []
    (only,), _ = run_figures(run, figures=["paper__p001_fig02"])
    assert only.figure_key == "p001_fig02"
    result = build(run, tmp_path / "bundle", figures=["paper__p001_fig02"])
    assert result["n_figures"] == 1


def test_existing_output_folder_is_refused(tmp_path):
    run = _run(tmp_path)
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(BundleError):
        build(run, out)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "mine"
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]


def test_missing_summary_csv_is_refused(tmp_path):
    with pytest.raises(BundleError):
        run_figures(tmp_path)


def test_rows_that_cannot_be_bundled_are_skipped_with_a_reason(tmp_path):
    run = _run(tmp_path)
    _append_rows(run, [
        {"pdf_file": "broken.pdf", "output_dir": "broken", "figure_key": "document", "status": "failed"},
        {"pdf_file": "paper.pdf", "output_dir": "paper", "figure_key": "p009_fig09", "status": "digitized"},
    ])
    (run / "paper" / "overlays" / "p001_fig02_overlay.png").unlink()
    out = tmp_path / "bundle"
    result = build(run, out)
    manifest = _manifest(out)
    assert [s["reason"] for s in manifest["skipped"]] == ["document row: the PDF failed", "metadata file missing"]
    assert [s["figure_key"] for s in manifest["skipped"]] == ["document", "p009_fig09"]
    assert result["n_skipped"] == 2 and result["n_figures"] == 3
    by_key = {entry["figure_key"]: entry for entry in manifest["figures"]}
    assert by_key["p001_fig02"]["overlay"] is None
    assert not list((out / "figures" / "paper__p001_fig02").glob("overlay*"))
    assert "p001_fig03" in by_key and not (run / "paper" / "data" / "p001_fig03.csv").exists()
    assert result["n_overlays"] == manifest["n_overlays"] == 1


def test_missing_crop_is_skipped(tmp_path):
    run = _run(tmp_path)
    (run / "paper" / "figures" / "p001_fig03.png").unlink()
    figures, skipped = run_figures(run)
    assert [fig.figure_key for fig in figures] == ["p001_fig01", "p001_fig02"]
    assert skipped == [{"pdf_file": "paper.pdf", "output_dir": "paper", "figure_key": "p001_fig03", "reason": "figure image missing"}]


def test_colliding_figure_ids_are_refused(tmp_path):
    run = _run(tmp_path)
    _append_rows(run, [
        {"pdf_file": "a b.pdf", "output_dir": "a b", "figure_key": "p001_fig01", "status": "digitized"},
        {"pdf_file": "a_b.pdf", "output_dir": "a_b", "figure_key": "p001_fig01", "status": "digitized"},
    ])
    out = tmp_path / "bundle"
    with pytest.raises(BundleError) as err:
        build(run, out)
    assert "a b" in str(err.value) and "a_b" in str(err.value)
    assert not out.exists()


def test_job_folder(tmp_path):
    run = _run(tmp_path)
    payload = _payload_files()
    out = tmp_path / "default"
    result = build(run, out)
    assert result["job"] == "template"
    job = snapshot(out / "job")
    assert job["job.slurm.template"] == payload["job.slurm.template"]
    prompts = {rel: data for rel, data in payload.items() if rel.startswith("prompts/")}
    assert prompts and all(job[rel] == data for rel, data in prompts.items())
    assert {rel: data for rel, data in payload.items() if rel != "fake_server.py"} == job
    assert not (out / "job" / "fake_server.py").exists()
    assert not (out / "job" / "job.slurm").exists() and not (out / "job" / "site.env").exists()

    site = tmp_path / "site.txt"
    site.write_text(SITE, encoding="utf-8")
    out = tmp_path / "rendered"
    result = build(run, out, site_file=site)
    assert result["job"] == "rendered"
    slurm = (out / "job" / "job.slurm").read_bytes().decode("utf-8")
    assert "{{" not in slurm and "\r" not in slurm
    assert "/bundles/" + result["bundle_name"] in slurm
    assert b"\r" not in (out / "job" / "site.env").read_bytes()

    out = tmp_path / "none"
    result = build(run, out, job_folder=False)
    assert result["job"] == "none"
    assert not (out / "job").exists()

    bad = tmp_path / "bad_site.txt"
    bad.write_text(SITE.replace("ROOT=/project", "ROOT=project"), encoding="utf-8")
    out = tmp_path / "refused"
    with pytest.raises(SiteError):
        build(run, out, site_file=bad)
    assert not out.exists()


def test_bundle_module_is_light():
    code = (
        "import sys, chromfig.vlm.bundle; "
        "print(sorted(m for m in ('matplotlib','pymupdf','fitz','scipy','chromfig.benchmark') "
        "if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
