"""The job's record files (job_records.py) and the shell script that calls it; no Git Bash needed."""

from __future__ import annotations

import json
import re

from chromfig.vlm import PROMPT_VERSIONS, job_payload, load_job_module


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_job_records_from_literal_answer_files(tmp_path):
    rec = load_job_module("job_records")
    _write(tmp_path / "reader" / "a.json", {"attempts": [
        {"usage": {"prompt_tokens": 10, "completion_tokens": 5}, "finish_reason": "stop"},
        {"error": "HTTP 500"},
    ]})
    _write(tmp_path / "reader" / "run_summary_x.json", {"missing_ids": ["b"]})
    _write(tmp_path / "reader" / "b.json", {"status": "invalid", "attempts": [{"validation_errors": ["panels: not a list"]}]})
    assert rec.request_rows(str(tmp_path)) == [
        ["reader", "a", "1", "10", "5", "stop"],
        ["reader", "a", "2", "", "", ""],
        ["reader", "b", "1", "", "", ""],
    ]
    assert rec.missing_lines(str(tmp_path / "reader")) == ["b\tinvalid: panels: not a list"]


def test_missing_lines_take_the_newest_summary_and_name_absent_files(tmp_path):
    rec = load_job_module("job_records")
    unit = tmp_path / "checker"
    _write(unit / "run_summary_20260101T000000.json", {"missing_ids": ["old"]})
    _write(unit / "run_summary_20260101T000100.json", {"missing_ids": ["gone", "late"]})
    _write(unit / "run_summary_probe_failed_20260101T000200.json", {"error": "probe"})
    _write(unit / "late.json", {"status": "error", "attempts": [{"error": "HTTP 503: busy", "status": 503}]})
    assert rec.missing_lines(str(unit)) == ["gone\tno answer file", "late\terror: HTTP 503: busy"]


def test_cli_writes_the_record_files_with_lf(tmp_path):
    rec = load_job_module("job_records")
    _write(tmp_path / "checker" / "x.json", {"attempts": [{"usage": {"prompt_tokens": 7, "completion_tokens": 3}, "finish_reason": "length"}]})
    _write(tmp_path / "checker" / "run_summary_t.json", {"missing_ids": ["x"]})
    out = tmp_path / "requests.tsv"
    assert rec.main(["requests", "--results", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_bytes() == b"mode\tid\tattempt\tprompt_tokens\tcompletion_tokens\tfinish_reason\nchecker\tx\t1\t7\t3\tlength\n"
    missing = tmp_path / "missing_checker.txt"
    assert rec.main(["missing", "--unit-dir", str(tmp_path / "checker"), "--out", str(missing)]) == 0
    assert missing.read_bytes() == b"x\tno status\n"
    # nothing is written when no figure is missing
    _write(tmp_path / "reader" / "run_summary_t.json", {"missing_ids": []})
    none = tmp_path / "missing_reader.txt"
    assert rec.main(["missing", "--unit-dir", str(tmp_path / "reader"), "--out", str(none)]) == 0
    assert not none.exists()


def _manifest(tmp_path):
    bundle = tmp_path / "bundle"
    figures = [
        {"id": "p_c", "overlay": {"file": "overlay.png"}},
        {"id": "p_a", "overlay": {"file": "overlay.png"}},
        {"id": "p_b", "overlay": None},
        {"id": "p_d", "overlay": {"file": "overlay.png"}},
    ]
    _write(bundle / "manifest.json", {"bundle_id": "ab" * 32, "figures": figures})
    return bundle


def test_smoke_ids_and_stage_sizes_from_a_literal_manifest(tmp_path, capsys):
    rec = load_job_module("job_records")
    bundle = _manifest(tmp_path)
    assert rec.smoke_ids(str(bundle), 2) == ["p_a", "p_c"]
    assert rec.smoke_ids(str(bundle), 5) == ["p_a", "p_c", "p_d"]
    assert rec.stage_sizes(str(bundle)) == {"reader": [{"mode": "reader", "n": 4}], "checker": [{"mode": "checker", "n": 4}]}
    assert rec.main(["smoke-ids", "--bundle", str(bundle), "--n", "2"]) == 0
    assert capsys.readouterr().out.splitlines() == ["p_a", "p_c"]
    out = tmp_path / "stage_sizes.json"
    assert rec.main(["stage-sizes", "--bundle", str(bundle), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == rec.stage_sizes(str(bundle))


def test_provenance_writes_bundle_id_and_prompt_versions(tmp_path):
    rec = load_job_module("job_records")
    bundle = _manifest(tmp_path)
    prov = tmp_path / "prov"
    assert rec.main(["provenance", "--bundle", str(bundle), "--out", str(prov)]) == 0
    assert (prov / "bundle_id.txt").read_bytes() == ("ab" * 32 + "\n").encode()
    assert (prov / "prompt_versions.txt").read_bytes() == b"reader=reader-d5e013603974\nchecker=checker-8485fdfaba2b\n"
    assert rec.prompt_versions() == PROMPT_VERSIONS
    _write(bundle / "manifest.json", {"bundle_id": "not-an-id", "figures": []})
    assert rec.main(["provenance", "--bundle", str(bundle), "--out", str(tmp_path / "prov2")]) == 2


def test_shell_script_holds_no_inline_python():
    text = (job_payload() / "run_stages.sh").read_text(encoding="utf-8")
    assert not re.search(r'CLIENT_PYTHON"?\s+-(c\b|\s*<<)', text) and "job_records.py missing" in text and "job_records.py requests" in text


def test_readme_explains_retry_and_template():
    text = (job_payload() / "README.md").read_text(encoding="utf-8")
    for wanted in ("UNIT_DONE", "missing_<mode>.txt", "job.slurm.template", "answers_<job id>.tar.gz"):
        assert wanted in text, wanted
