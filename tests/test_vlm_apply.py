"""Applying the vision-model answers to a run: one added metadata key, records, summary and report."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from chromfig.vlm import STATEMENT_OF_LIMITS
from chromfig.vlm.apply import (
    BLOCK_KEY,
    MANIFEST_PATH,
    VLM_SUMMARY_COLUMNS,
    ApplyError,
    apply_answers,
    dump_metadata,
    newline_of,
    remove_answers,
)
from chromfig.vlm.bundle import build

from vlm_helpers import fake_answers, reader_answer, reader_panel, small_run, snapshot

FID = "paper__p001_fig01"
READING = reader_answer(reader_panel("a", x_title="Elution volume (mL)", x_ticks=["0", "5", "10"], series_labels=["PS 10k", "PS 20k"]))
NEW_FILES = {
    "vlm_summary.csv", "vlm_report.md", "vlm/vlm_manifest.json",
    "paper/vlm/p001_fig01.json", "paper/vlm/p001_fig02.json", "paper/vlm/p001_fig03.json",
}


def make_case(tmp_path: Path, *, newline: str = "\r\n", server_args=()) -> tuple[Path, dict, Path]:
    """(run, bundle manifest, answers folder) of small_run with the canned reader answer for p001_fig01."""
    run = small_run(tmp_path / "run", newline=newline)
    bundle = tmp_path / "b"
    build(run, bundle, job_folder=False)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    ans = fake_answers(bundle, tmp_path / "ans", canned={FID: {"reader": READING}}, server_args=server_args)
    return run, manifest, ans


def block_of(run: Path, key: str) -> dict:
    return json.loads((run / "paper" / "metadata" / f"{key}.json").read_text(encoding="utf-8"))[BLOCK_KEY]


def summary_rows(run: Path) -> list[list[str]]:
    lines = (run / "vlm_summary.csv").read_bytes().decode("utf-8").split("\n")
    assert lines[-1] == ""
    return [line.split(",") for line in lines[:-1]]


def test_dump_metadata_and_newline_of():
    data = {"a": 1, "b": [1.5, "x\ny"], "c": "é"}
    lf = dump_metadata(data, "\n")
    assert lf == (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    crlf = dump_metadata(data, "\r\n")
    assert crlf == lf.replace(b"\n", b"\r\n")
    assert newline_of(crlf) == "\r\n" and newline_of(lf) == "\n" and newline_of(b"{}") == "\n"


def test_apply_adds_one_key_and_changes_nothing_else(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    before = snapshot(run)
    res = apply_answers(run, ans)
    after = snapshot(run)
    for path, data in before.items():
        if "/metadata/" in path:
            new = json.loads(after[path])
            assert list(new)[-1] == "vlm_cross_check"
            del new["vlm_cross_check"]
            assert new == json.loads(data)
        else:
            assert after[path] == data, path
    assert set(after) - set(before) == NEW_FILES
    assert set(res.written) == NEW_FILES
    assert res.bundle_id == manifest["bundle_id"]
    assert [o.figure_id for o in res.outcomes] == [f["id"] for f in manifest["figures"]]
    doc = json.loads((run / MANIFEST_PATH).read_text(encoding="utf-8"))
    assert doc["version"] == 1 and doc["bundle_id"] == manifest["bundle_id"] and doc["job_ids"] == ["J1"]
    assert set(doc["metadata_sha256"]) == {f"paper/metadata/p001_fig0{i}.json" for i in (1, 2, 3)}
    for path, sha in doc["metadata_sha256"].items():
        assert hashlib.sha256(before[path]).hexdigest() == sha
    assert set(doc["written"]) == NEW_FILES - {MANIFEST_PATH}
    stamp = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d")
    for path in NEW_FILES:
        assert b"\r" not in after[path], path
        if "/vlm/p001_" not in path:  # the full records carry the answer records as the job wrote them
            assert not stamp.search(after[path]), path
    for path in before:
        if "/metadata/" in path:
            assert not stamp.search(json.dumps(json.loads(after[path])["vlm_cross_check"]).encode("utf-8")), path


def test_block_content(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    block = block_of(run, "p001_fig01")
    assert list(block) == ["checked", "parts", "verdict", "flags", "differences", "unpaired", "checker_findings",
                           "provenance", "limits", "record"]
    assert block["unpaired"] == []
    assert block["checked"] == "yes"
    assert block["parts"]["reader"]["state"] == "applied" and block["parts"]["checker"]["state"] == "applied"
    assert set(block["parts"]["reader"]) == {"state", "reason", "warnings"}
    assert block["verdict"] == "needs_review"
    codes = [f["code"] for f in block["flags"]]
    assert "vlm_checker_flagged" in codes and "vlm_axis_title_differs" in codes
    assert codes.index("vlm_axis_title_differs") < codes.index("vlm_checker_flagged")  # reader flags first
    assert any(d.startswith("panel a, x axis: axis title differs (pipeline 'Retention time (min)', model 'Elution volume (mL)')")
               for d in block["differences"])
    assert block["checker_findings"]["problems"] == ["fake server: no canned answer"]
    assert block["limits"] == STATEMENT_OF_LIMITS
    assert block["record"] == "paper/vlm/p001_fig01.json"
    prov = block["provenance"]
    assert prov["bundle_id"] == manifest["bundle_id"]
    assert prov["prompt_versions"] == manifest["prompt_versions"] and prov["job_ids"] == ["J1"]
    assert prov["answers"] == "ans" and prov["model"] == "fake-vlm"

    record = json.loads((run / "paper" / "vlm" / "p001_fig01.json").read_text(encoding="utf-8"))
    assert list(record) == ["figure_id", "reader", "checker", "comparison", "flags"]
    assert record["figure_id"] == FID
    assert record["reader"]["parsed"] == READING and record["reader"]["record"]["id"] == FID
    assert record["reader"]["judgement"]["state"] == "applied"
    assert record["flags"] == block["flags"]
    assert any(item["what"] == "axis title" and item["agree"] is False for item in record["comparison"])
    assert (run / "paper" / "vlm" / "p001_fig01.json").read_text(encoding="utf-8").startswith('{\n "figure_id"')


def test_vlm_summary_csv(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    raw = (run / "vlm_summary.csv").read_bytes()
    assert b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf")
    rows = summary_rows(run)
    assert ",".join(rows[0]) == ",".join(VLM_SUMMARY_COLUMNS)
    body = [dict(zip(VLM_SUMMARY_COLUMNS, r)) for r in rows[1:]]
    assert [r["figure_key"] for r in body] == ["p001_fig01", "p001_fig02", "p001_fig03"]
    first = body[0]
    assert first["pdf_file"] == "paper.pdf" and first["output_dir"] == "paper" and first["status"] == "digitized"
    assert first["vlm_checked"] == "yes" and first["vlm_verdict"] == "needs_review"
    codes = first["vlm_flags"].split(";")
    assert codes == sorted(set(codes)) and "vlm_axis_title_differs" in codes
    assert int(first["n_vlm_flags"]) == len(block_of(run, "p001_fig01")["flags"])
    assert first["review_either"] == "yes"


def test_vlm_report(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    raw = (run / "vlm_report.md").read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    assert text.startswith("# Vision-model cross-check\n")
    assert STATEMENT_OF_LIMITS in text
    assert "needs_review" in text and "vlm_axis_title_differs" in text
    assert manifest["bundle_id"] in text


def test_stale_run_is_refused_and_nothing_written(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    image = run / "paper" / "figures" / "p001_fig02.png"
    data = bytearray(image.read_bytes())
    data[-1] ^= 0xFF
    image.write_bytes(bytes(data))
    before = snapshot(run)
    with pytest.raises(ApplyError, match="the run changed") as info:
        apply_answers(run, ans)
    assert "nothing was written" in str(info.value)
    assert snapshot(run) == before


def test_missing_figure_file_is_refused_with_the_figure_named(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    (run / "paper" / "figures" / "p001_fig03.png").unlink()
    before = snapshot(run)
    with pytest.raises(ApplyError, match="the run changed") as info:
        apply_answers(run, ans)
    assert "paper__p001_fig03" in str(info.value)
    assert snapshot(run) == before


def test_answers_of_another_bundle_are_refused(tmp_path):
    run, manifest, _ = make_case(tmp_path)
    other = small_run(tmp_path / "other")
    path = other / "paper" / "metadata" / "p001_fig02.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    data["status_reason"] = "changed after the bundle"
    path.write_bytes(dump_metadata(data, newline_of(raw)))
    build(other, tmp_path / "b2", job_folder=False)
    ans2 = fake_answers(tmp_path / "b2", tmp_path / "ans2")
    before = snapshot(run)
    with pytest.raises(ApplyError, match="the run changed"):
        apply_answers(run, ans2)
    assert snapshot(run) == before


def test_rejected_and_missing_answers_are_never_silent(tmp_path):
    run = small_run(tmp_path / "run")
    build(run, tmp_path / "b", job_folder=False)
    bad = fake_answers(tmp_path / "b", tmp_path / "bad", server_args=["--invalid-always"])
    res = apply_answers(run, bad)
    for key in ("p001_fig01", "p001_fig02", "p001_fig03"):
        block = block_of(run, key)
        assert block["checked"] == "rejected" and block["flags"] == [] and block["verdict"] is None
        for mode in ("reader", "checker"):
            assert block["parts"][mode]["state"] == "rejected"
            assert block["parts"][mode]["reason"] == "status invalid"
    assert all(o.checked == "rejected" and o.note for o in res.outcomes)
    rows = [dict(zip(VLM_SUMMARY_COLUMNS, r)) for r in summary_rows(run)[1:]]
    assert all(r["vlm_checked"] == "rejected" and r["n_vlm_flags"] == "0" for r in rows)
    report = (run / "vlm_report.md").read_text(encoding="utf-8")
    assert "status invalid" in report and "paper__p001_fig02" in report

    run2, manifest, good = make_case(tmp_path / "second")
    (good / "checker" / "paper__p001_fig02.json").unlink()
    apply_answers(run2, good)
    block = block_of(run2, "p001_fig02")
    assert block["parts"]["checker"]["state"] == "no_answer"
    assert block["parts"]["checker"]["reason"] == "no answer file"
    assert block["checked"] == "yes" and block["verdict"] is None


def test_job_gave_up_reason_is_kept(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    (ans / "reader" / "paper__p001_fig03.json").unlink()
    (ans / "provenance" / "J1" / "missing_reader.txt").write_bytes(b"paper__p001_fig03\ttime limit reached\n")
    apply_answers(run, ans)
    part = block_of(run, "p001_fig03")["parts"]["reader"]
    assert part == {"state": "no_answer", "reason": "the job gave up: time limit reached", "warnings": []}


def test_dry_run_writes_nothing(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    before = snapshot(run)
    res = apply_answers(run, ans, dry_run=True)
    assert snapshot(run) == before
    assert len(res.outcomes) == 3 and res.written == []
    assert res.outcomes[0].checked == "yes" and res.outcomes[0].verdict == "needs_review"
    assert "vlm_axis_title_differs" in [f.code for f in res.outcomes[0].flags]


def test_metadata_not_in_pipeline_format_is_not_touched(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    path = run / "paper" / "metadata" / "p001_fig02.json"
    path.write_text(json.dumps(json.loads(path.read_bytes()), indent=4, ensure_ascii=False), encoding="utf-8")
    raw = path.read_bytes()
    res = apply_answers(run, ans)
    assert path.read_bytes() == raw
    outcome = next(o for o in res.outcomes if o.figure_key == "p001_fig02")
    assert outcome.checked == "rejected"
    assert outcome.note == "metadata file is not in the pipeline's format; not changed"
    assert outcome.flags == [] and outcome.verdict is None
    row = next(dict(zip(VLM_SUMMARY_COLUMNS, r)) for r in summary_rows(run)[1:] if r[2] == "p001_fig02")
    assert row["vlm_checked"] == "rejected"
    assert not (run / "paper" / "vlm" / "p001_fig02.json").exists()
    doc = json.loads((run / MANIFEST_PATH).read_text(encoding="utf-8"))
    assert "paper/metadata/p001_fig02.json" not in doc["metadata_sha256"]
    assert "paper/vlm/p001_fig02.json" not in doc["written"]
    assert "metadata file is not in the pipeline's format" in (run / "vlm_report.md").read_text(encoding="utf-8")


def test_apply_keeps_each_files_line_endings(tmp_path):
    run, manifest, ans = make_case(tmp_path, newline="\r\n")
    lf = run / "paper" / "metadata" / "p001_fig02.json"
    lf.write_bytes(lf.read_bytes().replace(b"\r\n", b"\n"))
    apply_answers(run, ans)
    crlf_bytes = (run / "paper" / "metadata" / "p001_fig01.json").read_bytes()
    lf_bytes = lf.read_bytes()
    assert b"\r\n" in crlf_bytes and crlf_bytes.count(b"\n") == crlf_bytes.count(b"\r\n")
    assert b"\r" not in lf_bytes
    assert BLOCK_KEY in json.loads(crlf_bytes) and BLOCK_KEY in json.loads(lf_bytes)


def test_remove_restores_the_run_byte_for_byte(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    before = snapshot(run)
    apply_answers(run, ans)
    res = remove_answers(run)
    assert snapshot(run) == before
    assert res.mismatched == [] and res.had_stage is True
    assert not (run / "vlm").exists() and not (run / "paper" / "vlm").exists()
    assert MANIFEST_PATH in res.removed and "vlm_summary.csv" in res.removed


def test_remove_restores_crlf_and_lf_files_byte_for_byte(tmp_path):
    run, manifest, ans = make_case(tmp_path, newline="\r\n")
    lf = run / "paper" / "metadata" / "p001_fig02.json"
    lf.write_bytes(lf.read_bytes().replace(b"\r\n", b"\n"))
    before = snapshot(run)
    apply_answers(run, ans)
    res = remove_answers(run)
    assert res.mismatched == []
    assert snapshot(run) == before
    assert b"\r\n" in before["paper/metadata/p001_fig01.json"] and b"\r" not in before["paper/metadata/p001_fig02.json"]


def test_remove_names_files_edited_after_apply(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    path = run / "paper" / "metadata" / "p001_fig01.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    data["status_reason"] = "edited after apply"
    path.write_bytes(dump_metadata(data, newline_of(raw)))
    stored = json.loads((run / MANIFEST_PATH).read_text(encoding="utf-8"))["metadata_sha256"]["paper/metadata/p001_fig01.json"]
    res = remove_answers(run)
    assert res.mismatched == ["paper/metadata/p001_fig01.json"]
    assert res.hashes["paper/metadata/p001_fig01.json"] == (stored, hashlib.sha256(path.read_bytes()).hexdigest())
    # the block is out of every file, so the manifest goes too: no dead end
    assert not (run / MANIFEST_PATH).exists() and not res.manifest_kept and res.unreadable == []
    assert not (run / "vlm_summary.csv").exists()
    assert BLOCK_KEY not in json.loads(path.read_bytes())
    assert json.loads(path.read_bytes())["status_reason"] == "edited after apply"
    again = remove_answers(run)
    assert again.had_stage is False and again.removed == []


def test_remove_keeps_the_manifest_while_a_file_cannot_be_read(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    path = run / "paper" / "metadata" / "p001_fig02.json"
    path.write_bytes(b"{ not json")
    res = remove_answers(run)
    assert res.unreadable == ["paper/metadata/p001_fig02.json"] and res.manifest_kept
    assert res.hashes["paper/metadata/p001_fig02.json"][1] is None
    assert (run / MANIFEST_PATH).exists()


def rerun_metadata(run: Path) -> None:
    """Write every metadata file again in the pipeline's format, as a rerun of the pipeline into the folder
    does: no vlm block, and (here) a changed value that the bundle does not use."""
    for path in sorted((run / "paper" / "metadata").glob("*.json")):
        raw = path.read_bytes()
        data = json.loads(raw)
        data.pop(BLOCK_KEY, None)
        data["reviewer_note"] = "rerun"
        path.write_bytes(dump_metadata(data, newline_of(raw)))


def test_apply_after_a_pipeline_rerun_into_the_same_folder(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    rerun_metadata(run)
    rerun = snapshot(run)
    res = apply_answers(run, ans)  # the files no longer hold the block: they count as already taken out
    assert {o.checked for o in res.outcomes} == {"yes"}
    doc = json.loads((run / MANIFEST_PATH).read_text(encoding="utf-8"))
    for rel, sha in doc["metadata_sha256"].items():
        assert hashlib.sha256(rerun[rel]).hexdigest() == sha  # the new hashes are those of the rerun's files
    assert remove_answers(run).mismatched == []
    assert snapshot(run) == {k: v for k, v in rerun.items() if not k.startswith(("vlm", "paper/vlm"))}


def test_job_that_did_not_finish_all_stages_is_warned(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    assert apply_answers(run, ans, dry_run=True).warnings == []
    status = ans / "provenance" / "J1" / "job_status.txt"
    status.write_bytes(b"stage smoke: done\nstage reader: done\n"
                       b"stage checker: STOPPED by signal (time limit); resubmit the same command to continue\n")
    res = apply_answers(run, ans)
    assert len(res.warnings) == 1
    assert "J1" in res.warnings[0] and "stage checker: STOPPED by signal" in res.warnings[0]
    report = (run / "vlm_report.md").read_text(encoding="utf-8")
    assert "## Warnings" in report and res.warnings[0] in report
    status.unlink()
    assert "no job_status.txt" in apply_answers(run, ans, dry_run=True).warnings[0]


def test_remove_without_the_stage_changes_nothing(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    before = snapshot(run)
    res = remove_answers(run)
    assert res.had_stage is False and res.removed == [] and res.mismatched == []
    assert snapshot(run) == before


def test_remove_deletes_only_what_apply_wrote(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    note = run / "paper" / "vlm" / "notes.txt"
    note.write_text("mine", encoding="utf-8")
    remove_answers(run)
    assert note.read_text(encoding="utf-8") == "mine" and (run / "paper" / "vlm").is_dir()
    assert not (run / "paper" / "vlm" / "p001_fig01.json").exists()
    assert not (run / "vlm").exists()


def test_apply_twice_is_idempotent(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    first = snapshot(run)
    apply_answers(run, ans)
    assert snapshot(run) == first


def test_reapply_with_other_answers_replaces_the_additions(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    before = snapshot(run)
    apply_answers(run, ans)
    other = fake_answers(tmp_path / "b", tmp_path / "ans_b", canned={FID: {"reader": READING}})
    for mode in ("reader", "checker"):
        (other / mode / "paper__p001_fig02.json").unlink(missing_ok=True)
    apply_answers(run, other)
    block = block_of(run, "p001_fig02")
    assert block["parts"]["reader"]["state"] == "no_answer" and block["parts"]["checker"]["state"] == "no_answer"
    assert block["provenance"]["answers"] == "ans_b"
    remove_answers(run)
    assert snapshot(run) == before


def test_reapply_after_an_edit_is_refused_and_nothing_changes(tmp_path):
    run, manifest, ans = make_case(tmp_path)
    apply_answers(run, ans)
    path = run / "paper" / "metadata" / "p001_fig03.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    data["reviewer_note"] = "added after apply"  # a key the bundle summary does not use
    path.write_bytes(dump_metadata(data, newline_of(raw)))
    before = snapshot(run)
    with pytest.raises(ApplyError, match="p001_fig03.json") as info:
        apply_answers(run, ans)
    assert snapshot(run) == before
    assert "chromfig vlm remove" in str(info.value)  # the next step is said
    remove_answers(run)  # takes the block out, names the file, drops the manifest
    assert {o.checked for o in apply_answers(run, ans).outcomes} == {"yes"}


def test_apply_module_is_light():
    code = (
        "import sys, chromfig.vlm.apply, chromfig.vlm.site, chromfig.vlm.answers, chromfig.vlm.compare, "
        "chromfig.vlm.vlmflags; "
        "print(sorted(m for m in ('matplotlib','pymupdf','fitz','scipy','chromfig.benchmark') "
        "if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
