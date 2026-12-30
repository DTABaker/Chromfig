"""Reading the answers the cluster job brings back (archive or folder) and judging each answer record."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, Optional

import pytest

from chromfig.vlm import PROMPT_VERSIONS, job_payload, load_job_module
from chromfig.vlm.answers import AnswersError, judge, kept_attempt, open_answers
from chromfig.vlm.bundle import build

from vlm_helpers import fake_answers, reader_answer, reader_panel, small_run

FID = "paper__p001_fig01"
OTHER = "paper__p001_fig02"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def image_info(stem: str, width: int, height: int) -> dict[str, Any]:
    """A manifest image entry with variants 1024/1536/2048 (hashes made up from the file names)."""
    long_side = max(width, height)
    variants = [{"file": f"{stem}_{side}.png", "long_side": side, "width": round(width * side / long_side),
                 "height": round(height * side / long_side), "sha256": sha(f"{FID}/{stem}_{side}.png"), "bytes": 1}
                for side in (1024, 1536, 2048)]
    return {"file": f"{stem}.png", "width": width, "height": height, "sha256": sha(f"{FID}/{stem}.png"), "bytes": 1,
            "variants": variants}


FIG = {"id": FID, "paper": "paper.pdf", "figure_key": "p001_fig01",
       "crop": image_info("crop", 3000, 1000), "overlay": image_info("overlay", 3000, 1000)}
CROP_1536 = FIG["crop"]["variants"][1]["sha256"]
OVERLAY_1536 = FIG["overlay"]["variants"][1]["sha256"]
CHECKER_ANSWER = {"verdict": "ok", "contains_plot_data": "yes", "panels": [], "problems": [], "confidence": "high"}


def attempt(answer: Any = None, *, finish: str = "stop", errors: Optional[list] = None, warnings: Optional[list] = None) -> dict:
    return {"raw_text": json.dumps(answer) if answer is not None else "x", "usage": {"prompt_tokens": 900, "completion_tokens": 40},
            "latency_s": 0.1, "response_format_used": "json_schema", "finish_reason": finish, "server_model": "fake-vlm",
            "response_id": "fake-1", "validation_errors": errors or [], "consistency_warnings": warnings or []}


def record(mode: str, status: str = "ok", attempts: Optional[list] = None, **request: Any) -> dict:
    """An answer record in the client's layout (vlm_client.run_figure), for FIG and the shipped settings."""
    answer = reader_answer(reader_panel()) if mode == "reader" else CHECKER_ANSWER
    images = [{"file": "crop_1536.png", "width": 1536, "height": 512, "sha256": CROP_1536}]
    if mode == "checker":
        images.append({"file": "overlay_1536.png", "width": 1536, "height": 512, "sha256": OVERLAY_1536})
    req = {"base_url": "http://127.0.0.1:8000/v1", "model": "fake-vlm", "max_tokens": 8192,
           "sampling": {"temperature": 0.0, "seed": 1234}, "temperature": 0.0, "top_p": None, "seed": 1234,
           "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, "response_format_requested": "json_schema",
           "response_format_used": "json_schema", "response_format_probe": [], "max_side": 1536, "images": images,
           "reader_caption": False, "checker_with_crop": True, "summary_without_flags": True if mode == "checker" else None}
    req.update(request)
    attempts = [attempt(answer)] if attempts is None else attempts
    ok = status in ("ok", "ok_with_warnings")
    return {"id": FID, "mode": mode, "paper": "paper.pdf", "figure_key": "p001_fig01", "prompt_version": PROMPT_VERSIONS[mode],
            "kit_version": "1.0", "request": req, "attempts": attempts, "status": status,
            "parsed": answer if ok else None, "parsed_unvalidated": None}


def schema(mode: str) -> dict:
    return json.loads((job_payload() / "prompts" / f"{mode}_schema.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# judge and kept_attempt
# ---------------------------------------------------------------------------


def test_ok_answer_is_applied():
    for mode in ("reader", "checker"):
        result = judge(record(mode), mode, FIG)
        assert result.state == "applied", result
        assert result.warnings == []
        assert result.parsed == record(mode)["parsed"]


def test_cut_off_answer_is_rejected():
    cut = attempt(reader_answer(reader_panel()), finish="length", warnings=["finish_reason length"])
    result = judge(record("reader", "ok_with_warnings", [cut]), "reader", FIG)
    assert (result.state, result.reason) == ("rejected", "answer cut off at the length limit")
    assert result.parsed is None
    # an ok_with_warnings record without any valid attempt cannot show that its text was complete
    broken = attempt(errors=["bad"])
    result = judge(record("reader", "ok_with_warnings", [broken]), "reader", FIG)
    assert (result.state, result.reason) == ("rejected", "answer cut off at the length limit")


def test_kept_attempt_is_the_last_valid_one():
    valid = attempt(reader_answer(reader_panel()), warnings=["$.panels[0]: n_series is 3 but series has 2 entries"])
    broken = {"raw_text": "x", "validation_errors": ["bad"], "finish_reason": "stop"}
    rec = record("reader", "ok_with_warnings", [valid, broken])
    assert kept_attempt(rec) is rec["attempts"][0]
    result = judge(rec, "reader", FIG)
    assert result.state == "applied", result
    assert result.warnings == ["$.panels[0]: n_series is 3 but series has 2 entries", "status ok_with_warnings"]
    http_failed = {"error": "HTTP 500: injected failure", "status": 500}
    rec = record("reader", "ok_with_warnings", [valid, http_failed])
    assert kept_attempt(rec) is rec["attempts"][0]
    assert judge(rec, "reader", FIG).state == "applied"
    later = attempt(reader_answer(reader_panel("b")))
    rec = record("reader", "ok", [valid, later])
    assert kept_attempt(rec) is rec["attempts"][1]
    assert kept_attempt(record("reader", "error", [http_failed])) is None
    assert kept_attempt({"attempts": None}) is None


def test_wrong_prompt_version_other_images_and_wrong_setup_are_rejected():
    rec = record("reader")
    rec["prompt_version"] = "reader-000000000000"
    assert judge(rec, "reader", FIG).reason == "prompt version reader-000000000000 is not the shipped reader-d5e013603974"
    rec = record("checker")
    rec["prompt_version"] = PROMPT_VERSIONS["reader"]
    assert judge(rec, "checker", FIG).reason == "prompt version reader-d5e013603974 is not the shipped checker-8485fdfaba2b"

    rec = record("reader")
    rec["id"] = OTHER
    result = judge(rec, "reader", FIG)
    assert (result.state, result.reason) == ("rejected", f"answer belongs to {OTHER} (reader)")
    assert judge(record("checker"), "reader", FIG).reason == f"answer belongs to {FID} (checker)"

    for request in ({"summary_without_flags": False}, {"summary_without_flags": None}, {"checker_with_crop": False}):
        result = judge(record("checker", **request), "checker", FIG)
        assert (result.state, result.reason) == ("rejected", "not the shipped checker setup"), request
    result = judge(record("reader", reader_caption=True), "reader", FIG)
    assert (result.state, result.reason) == ("rejected", "not the shipped reader setup")

    foreign = [{"file": "crop.png", "sha256": sha(f"{OTHER}/crop.png")}]
    for mode in ("reader", "checker"):
        result = judge(record(mode, images=foreign), mode, FIG)
        assert (result.state, result.reason) == ("rejected", "answer made from other images"), mode
    result = judge(record("checker", images=[{"sha256": CROP_1536}, {"sha256": sha("x")}]), "checker", FIG)
    assert result.reason == "answer made from other images"
    # an answer that does not say which image it was made from cannot be tied to the figure
    assert judge(record("reader", images=[]), "reader", FIG).reason == "answer made from other images"


def test_answer_made_from_a_downscaled_copy_is_applied():
    for crop, overlay in ((FIG["crop"]["sha256"], FIG["overlay"]["sha256"]), (CROP_1536, OVERLAY_1536),
                          (FIG["crop"]["variants"][0]["sha256"], FIG["overlay"]["variants"][2]["sha256"])):
        assert judge(record("reader", images=[{"sha256": crop}]), "reader", FIG).state == "applied"
        assert judge(record("checker", images=[{"sha256": crop}, {"sha256": overlay}]), "checker", FIG).state == "applied"
    other = sha(f"{OTHER}/crop.png")
    result = judge(record("reader", images=[{"sha256": other}]), "reader", FIG)
    assert (result.state, result.reason) == ("rejected", "answer made from other images")
    # a figure without an overlay: the checker answer is made from the crop alone
    no_overlay = dict(FIG, overlay=None)
    assert judge(record("checker", images=[{"sha256": CROP_1536}]), "checker", no_overlay).state == "applied"
    result = judge(record("checker", images=[{"sha256": CROP_1536}, {"sha256": OVERLAY_1536}]), "checker", no_overlay)
    assert result.reason == "answer made from other images"


def test_invalid_and_error_answers_are_rejected():
    result = judge(record("reader", "invalid", [attempt(errors=["$: unexpected field 'x'"])]), "reader", FIG)
    assert (result.state, result.reason) == ("rejected", "status invalid")
    result = judge(record("checker", "error", [{"error": "HTTP 500", "status": 500}]), "checker", FIG)
    assert (result.state, result.reason) == ("rejected", "status error")
    rec = record("reader")
    rec["parsed"] = {"panels": "x", "notes": ""}
    result = judge(rec, "reader", FIG)
    assert result.state == "rejected" and result.reason.startswith("schema: "), result
    assert result.parsed is None
    rec = record("checker")
    rec["parsed"] = None
    assert judge(rec, "checker", FIG).reason.startswith("schema: ")


def test_missing_answer_is_no_answer():
    result = judge(None, "checker", FIG)
    assert (result.state, result.reason, result.warnings, result.parsed) == ("no_answer", "no answer file", [], None)


def test_helper_reader_answer_is_schema_valid():
    client = load_job_module("vlm_client")
    answer = reader_answer(reader_panel(x_title="t", x_ticks=["0"], series_labels=["A", None]))
    assert client.validate(answer, schema("reader")) == []
    assert client.consistency_warnings("reader", answer) == []
    assert [s["kind"] for s in answer["panels"][0]["series"]] == ["curve", "curve"]
    assert client.validate(reader_answer(), schema("reader")) == []


# ---------------------------------------------------------------------------
# open_answers
# ---------------------------------------------------------------------------


def pack(folder: Path, archive: Path) -> Path:
    """A .tar.gz of ``folder`` with member names relative to it, as the job packs its results."""
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(folder.rglob("*")):
            tar.add(path, arcname=path.relative_to(folder).as_posix(), recursive=False)
    return archive


@pytest.fixture
def answers(tmp_path):
    """(bundle folder, manifest, answers folder) of small_run with the fake server's answers."""
    run = small_run(tmp_path / "run")
    bundle = tmp_path / "bundle"
    build(run, bundle, job_folder=False)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return bundle, manifest, fake_answers(bundle, tmp_path / "ans", job_id="J1")


def _add_job(folder: Path, job_id: str, **files: str) -> Path:
    prov = folder / "provenance" / job_id
    shutil.copytree(folder / "provenance" / "J1", prov)
    for name, text in files.items():
        (prov / name).write_bytes(text.encode("utf-8"))
    return prov


def test_fake_answers_writes_records_and_provenance(answers):
    bundle, manifest, folder = answers
    assert sorted(p.name for p in folder.iterdir()) == ["checker", "provenance", "reader"]
    prov = folder / "provenance" / "J1"
    assert (prov / "bundle_id.txt").read_bytes() == manifest["bundle_id"].encode("ascii") + b"\n"
    assert (prov / "prompt_versions.txt").read_bytes() == b"reader=reader-d5e013603974\nchecker=checker-8485fdfaba2b\n"
    assert (prov / "bundle_manifest.json").read_bytes() == (bundle / "manifest.json").read_bytes()
    result = open_answers(folder, folder.parent / "unused")
    ids = sorted(f["id"] for f in manifest["figures"])
    assert sorted(result.records["reader"]) == ids and sorted(result.records["checker"]) == ids
    assert result.bundle_id == manifest["bundle_id"] and result.manifest == manifest
    assert result.job_ids == ["J1"] and result.missing == {"reader": {}, "checker": {}}
    assert result.prompt_versions == PROMPT_VERSIONS
    assert result.source_name == "ans"
    assert not (folder.parent / "unused").exists()
    for fig in manifest["figures"]:
        for mode in ("reader", "checker"):
            assert judge(result.records[mode][fig["id"]], mode, fig).state == "applied", (fig["id"], mode)


def test_fake_answers_serves_canned_answers_per_figure_and_mode(tmp_path):
    run = small_run(tmp_path / "run")
    bundle = tmp_path / "bundle"
    build(run, bundle, job_folder=False)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    no_overlay = next(f["id"] for f in manifest["figures"] if not f.get("overlay"))
    reading = reader_answer(reader_panel("a", x_title="Elution volume (mL)", x_ticks=["0", "5", "10"], series_labels=["PS 10k", "PS 20k"]))
    check = dict(CHECKER_ANSWER, verdict="wrong")
    canned = {FID: {"reader": reading, "checker": check}, no_overlay: {"reader": reading, "checker": check}}
    folder = fake_answers(bundle, tmp_path / "ans", canned=canned)
    result = open_answers(folder, tmp_path / "unused")
    for fid in (FID, no_overlay):
        assert result.records["reader"][fid]["parsed"] == reading
        assert result.records["checker"][fid]["parsed"] == check
    rest = [f["id"] for f in manifest["figures"] if f["id"] not in canned]
    for fid in rest:
        assert result.records["reader"][fid]["parsed"]["panels"] == []


def test_archive_with_unsafe_member_is_refused_before_extraction(tmp_path):
    good = json.dumps(record("reader")).encode("utf-8")
    for name in ("../x.json", "/abs.json", "reader/../../x.json", "other/x.json", "C:/x.json", "reader\\x.json",
                 "provenance/../reader/x.json", "provenance/x.txt", "reader/sub/x.json", "reader/link.json"):
        archive = tmp_path / "bad.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo(f"reader/{FID}.json")
            info.size = len(good)
            tar.addfile(info, io.BytesIO(good))
            bad = tarfile.TarInfo(name)
            if name == "reader/link.json":
                bad.type, bad.linkname = tarfile.SYMTYPE, f"{FID}.json"
                tar.addfile(bad)
            else:
                bad.size = 2
                tar.addfile(bad, io.BytesIO(b"{}"))
        workdir = tmp_path / "work"
        workdir.mkdir(exist_ok=True)
        with pytest.raises(AnswersError) as err:
            open_answers(archive, workdir)
        assert name in str(err.value), (name, str(err.value))
        assert list(workdir.iterdir()) == [], name
    for kind in (tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.FIFOTYPE):
        archive = tmp_path / "bad.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            bad = tarfile.TarInfo("reader/x.json")
            bad.type = kind
            if kind == tarfile.LNKTYPE:
                bad.linkname = f"reader/{FID}.json"
            tar.addfile(bad)
        with pytest.raises(AnswersError, match="reader/x.json"):
            open_answers(archive, tmp_path / "work2")
        assert not (tmp_path / "work2").exists()


def test_folder_with_unexpected_file_is_refused(answers):
    _, _, folder = answers
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(AnswersError, match="notes.txt"):
        open_answers(folder, folder.parent / "unused")


def test_archive_from_interrupted_jobs_is_read(answers, tmp_path):
    bundle, manifest, folder = answers
    ids = sorted(f["id"] for f in manifest["figures"])
    gone, kept = ids[0], ids[1]
    (folder / "reader" / f"{gone}.json").unlink()
    (folder / "reader" / f"{gone}.json.tmp").write_text('{"id": "%s", "status": "ok"}' % gone, encoding="utf-8")
    _add_job(folder, "J2", **{"missing_reader.txt": f"{gone}\terror: HTTP 500\n", "missing_checker.txt": f"{kept}\tinvalid: x\n"})
    archive = pack(folder, tmp_path / "answers_J2.tar.gz")
    workdir = tmp_path / "work"
    result = open_answers(archive, workdir)
    assert gone not in result.records["reader"]
    assert sorted(result.records["reader"]) == ids[1:]
    assert sorted(result.records["checker"]) == ids
    assert result.missing["reader"] == {gone: "error: HTTP 500"}
    # a figure listed as missing by a job that does have an answer record (a later job answered it) is not missing
    assert result.missing["checker"] == {}
    assert result.job_ids == ["J1", "J2"]
    assert result.bundle_id == manifest["bundle_id"]
    assert result.source_name == "answers_J2.tar.gz"
    assert (workdir / "reader" / f"{gone}.json.tmp").is_file()


def test_later_job_replaces_missing_reason_and_numeric_job_ids_sort_as_numbers(answers):
    _, manifest, folder = answers
    fid = sorted(f["id"] for f in manifest["figures"])[0]
    (folder / "checker" / f"{fid}.json").unlink()
    shutil.move(str(folder / "provenance" / "J1"), str(folder / "provenance" / "9"))
    shutil.copytree(folder / "provenance" / "9", folder / "provenance" / "10")
    (folder / "provenance" / "9" / "missing_checker.txt").write_text(f"{fid}\terror: HTTP 500\n", encoding="utf-8")
    (folder / "provenance" / "10" / "missing_checker.txt").write_text(f"{fid}\tinvalid: $: expected object\n", encoding="utf-8")
    result = open_answers(folder, folder.parent / "unused")
    assert result.job_ids == ["9", "10"]
    assert result.missing["checker"] == {fid: "invalid: $: expected object"}


def test_jobs_of_different_bundles_are_refused(answers):
    _, manifest, folder = answers
    prov = _add_job(folder, "J2", **{"bundle_id.txt": sha("another bundle") + "\n"})
    with pytest.raises(AnswersError, match="jobs of different bundles"):
        open_answers(folder, folder.parent / "unused")
    (prov / "bundle_id.txt").write_bytes((folder / "provenance" / "J1" / "bundle_id.txt").read_bytes())
    data = (prov / "bundle_manifest.json").read_bytes()
    changed = data.replace(b" ", b"\t", 1)  # one byte differs, the JSON is the same
    assert len(changed) == len(data) and json.loads(changed) == json.loads(data)
    (prov / "bundle_manifest.json").write_bytes(changed)
    with pytest.raises(AnswersError, match="jobs of different bundle manifests"):
        open_answers(folder, folder.parent / "unused")


def test_provenance_problems_are_refused(answers):
    _, manifest, folder = answers
    prov = folder / "provenance" / "J1"
    versions = (prov / "prompt_versions.txt").read_bytes()
    (prov / "prompt_versions.txt").write_bytes(versions.replace(b"checker-8485fdfaba2b", b"checker-000000000000"))
    with pytest.raises(AnswersError, match="prompt versions"):
        open_answers(folder, folder.parent / "unused")
    (prov / "prompt_versions.txt").write_bytes(versions)
    text = (prov / "bundle_manifest.json").read_text(encoding="utf-8")
    (prov / "bundle_manifest.json").write_text(text.replace(manifest["bundle_id"], sha("other")), encoding="utf-8")
    with pytest.raises(AnswersError, match="bundle id"):
        open_answers(folder, folder.parent / "unused")
    shutil.rmtree(folder / "provenance")
    with pytest.raises(AnswersError, match="provenance"):
        open_answers(folder, folder.parent / "unused")


def test_folder_and_archive_give_the_same_set(answers, tmp_path):
    _, _, folder = answers
    from_folder = open_answers(folder, tmp_path / "unused")
    from_archive = open_answers(pack(folder, tmp_path / "a.tar.gz"), tmp_path / "work")
    assert from_archive.records == from_folder.records
    assert from_archive.bundle_id == from_folder.bundle_id
    assert from_archive.missing == from_folder.missing
    assert from_archive.manifest == from_folder.manifest
    assert from_archive.job_ids == from_folder.job_ids


def test_workdir_must_be_empty(answers, tmp_path):
    _, _, folder = answers
    archive = pack(folder, tmp_path / "a.tar.gz")
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "old.txt").write_text("x", encoding="utf-8")
    with pytest.raises(AnswersError, match="not empty"):
        open_answers(archive, workdir)


@pytest.mark.skipif(not (shutil.which("bash") and shutil.which("cygpath")), reason="needs Git Bash")
def test_archive_of_the_real_job_is_read(tmp_path):
    from test_vlm_job import Job

    job = Job(tmp_path)
    rc, results = job.run_job({}, "J1")
    assert rc == 0, job.last_output
    result = open_answers(results / "packed" / "answers_J1.tar.gz", tmp_path / "work")
    ids = sorted(f["id"] for f in job.manifest["figures"])
    assert sorted(result.records["reader"]) == ids and sorted(result.records["checker"]) == ids
    assert result.job_ids == ["J1"]
    assert result.bundle_id == job.manifest["bundle_id"]
    for fig in job.manifest["figures"]:
        for mode in ("reader", "checker"):
            assert judge(result.records[mode][fig["id"]], mode, fig).state == "applied", (fig["id"], mode)
