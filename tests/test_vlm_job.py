"""The cluster job (job/run_stages.sh) run end to end with stub vllm / nvidia-smi / python and the fake server.

Needs Git Bash (bash and cygpath); skipped elsewhere.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from chromfig.vlm import job_payload
from chromfig.vlm.bundle import build

from vlm_helpers import CLIENT_ARGS, small_run

pytestmark = pytest.mark.skipif(not (shutil.which("bash") and shutil.which("cygpath")), reason="needs Git Bash")

STUBS = Path(__file__).resolve().parent / "vlm_stubs"
PREFIXES = ("reader/", "checker/", "provenance/")

SCRIPT = r'''
set -u
p() { cygpath -u "$1"; }
export STUB_DIR="$(p "$W_STUBS")" STUB_LOG="$(p "$W_TMP")/stub_log.txt" FAKE_PY="$(p "$W_PY")" FAKE_SERVER="$(p "$W_FAKE")"
export CHROMFIG_VLM_BUNDLE="$(p "$W_BUNDLE")" CHROMFIG_VLM_ROOT="$(p "$W_TMP")/zzmarker_root"
export NODE_TMP="$CHROMFIG_VLM_ROOT/node" HF_HOME="$(p "$W_TMP")/hf"
export SERVER_BASE_PYTHON="$STUB_DIR/base_python" CLIENT_PYTHON="$(p "$W_PY")"
export PATH="$STUB_DIR:$PATH"
bash "$CHROMFIG_VLM_BUNDLE/job/run_stages.sh"
'''

# variables of the submission environment that would change what the job does
CLEARED = ("SERVER_CMD", "SERVER_OPTION_SETS", "SERVER_ENV_SETUP", "EXTRA_BODY", "MODEL_NAME", "MODEL_ID", "STAGES",
           "SHARDS", "KIT_DIR", "RESULTS", "SAMPLING_SEED", "READER_MAX_TOKENS", "CHECKER_MAX_TOKENS",
           "ONLY_OPTION_SET", "SLURM_JOB_USER", "SLURM_JOB_ACCOUNT", "SERVER_VENV", "SERVER_LOCK_FILE")


class Job:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.run = small_run(tmp / "run")
        self.bundle = tmp / "bundle"
        build(self.run, self.bundle, job_folder=True)
        self.manifest = json.loads((self.bundle / "manifest.json").read_text(encoding="utf-8"))
        self.results = self.bundle / "results"
        (tmp / "zzmarker_root").mkdir()

    def run_job(self, env_extra: dict, job_id: str):
        env = {k: v for k, v in os.environ.items() if k not in CLEARED and not k.startswith("SLURM_")}
        env.update({
            "W_STUBS": str(STUBS), "W_TMP": str(self.tmp), "W_PY": sys.executable,
            "W_FAKE": str(job_payload() / "fake_server.py"), "W_BUNDLE": str(self.bundle),
            "USER": "zzmarker", "SLURM_JOB_ID": job_id, "SMOKE_N": "2", "SHARDS": "2",
            "SERVER_READY_TIMEOUT": "60", "CLIENT_TIMEOUT": "60", "FAKE_SERVER_ARGS": "",
            "MODEL_ID": "fake-vlm", "MODEL_NAME": "fake-vlm", "MODEL_REVISION": "0",
        })
        env.update(env_extra)
        proc = subprocess.run([shutil.which("bash"), "-c", SCRIPT], capture_output=True, text=True, env=env, timeout=600)
        self.last_output = proc.stdout[-4000:] + proc.stderr[-3000:]
        return proc.returncode, self.results

    def records(self, mode: str):
        return {p.stem: json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((self.results / mode).glob("*.json")) if not p.name.startswith("run_summary_")}

    def prov(self, job_id: str) -> Path:
        return self.results / "provenance" / job_id


@pytest.fixture
def job(tmp_path):
    return Job(tmp_path)


def _members(archive: Path):
    with tarfile.open(archive, "r:gz") as tar:
        return {m.name: (tar.extractfile(m).read() if m.isfile() else None) for m in tar.getmembers()}


def test_job_runs_three_stages_and_packs_answers(job):
    rc, results = job.run_job({}, "J1")
    assert rc == 0, job.last_output
    archive = results / "packed" / "answers_J1.tar.gz"
    assert archive.is_file()
    members = _members(archive)
    for name, data in members.items():
        assert (name if data is not None else name + "/").startswith(PREFIXES), name
    prov = job.prov("J1")
    assert (prov / "bundle_id.txt").read_text(encoding="utf-8") == job.manifest["bundle_id"] + "\n"
    assert (prov / "prompt_versions.txt").read_bytes() == b"reader=reader-d5e013603974\nchecker=checker-8485fdfaba2b\n"
    assert (prov / "bundle_manifest.json").read_bytes() == (job.bundle / "manifest.json").read_bytes()
    assert (prov / "job_status.txt").read_text(encoding="utf-8").splitlines()[-1].startswith("all stages done")
    assert "provenance/J1/requests.tsv" in members
    tsv = (prov / "requests.tsv").read_text(encoding="utf-8").splitlines()
    assert tsv[0] == "mode\tid\tattempt\tprompt_tokens\tcompletion_tokens\tfinish_reason"
    readers, checkers = job.records("reader"), job.records("checker")
    ids = sorted(f["id"] for f in job.manifest["figures"])
    assert sorted(readers) == ids and sorted(checkers) == ids
    assert len(tsv) - 1 == sum(len(r["attempts"]) for r in list(readers.values()) + list(checkers.values()))
    with_overlay = {f["id"] for f in job.manifest["figures"] if f.get("overlay")}
    assert with_overlay
    for fid, rec in checkers.items():
        req = rec["request"]
        assert req["summary_without_flags"] is True
        assert req["checker_with_crop"] is True
        assert req["max_side"] == 1536
        assert req["sampling"]["temperature"] == 0.0
        assert req["sampling"]["seed"] == 1234
        assert req["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
        if fid in with_overlay:
            assert len(req["images"]) == 2
    for rec in readers.values():
        assert rec["request"]["max_side"] == 1536 and rec["request"]["sampling"]["temperature"] == 0.0
    for rec in list(readers.values()) + list(checkers.values()):
        assert rec["request"]["max_tokens"] == 8192
    run_info = (prov / "run_info.txt").read_text(encoding="utf-8")
    assert "user=" not in run_info and "root=" not in run_info.replace("<root>", "")
    env_names = {line.split("=", 1)[0] for line in (prov / "env.txt").read_text(encoding="utf-8").splitlines() if line}
    assert env_names <= {"SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_GPUS_ON_NODE", "CUDA_VISIBLE_DEVICES"}


def test_resubmission_skips_finished_units(job):
    rc, results = job.run_job({}, "J1")
    assert rc == 0, job.last_output
    before = {p.relative_to(results).as_posix(): p.read_bytes()
              for mode in ("reader", "checker") for p in (results / mode).glob("*.json")}
    rc, results = job.run_job({}, "J2")
    assert rc == 0, job.last_output
    after = {p.relative_to(results).as_posix(): p.read_bytes()
             for mode in ("reader", "checker") for p in (results / mode).glob("*.json")}
    assert after == before
    timeline = (job.prov("J2") / "timeline.txt").read_text(encoding="utf-8")
    assert "reader: already done" in timeline and "checker: already done" in timeline
    names = _members(results / "packed" / "answers_J2.tar.gz")
    assert any(n.startswith("provenance/J1/") for n in names)
    assert any(n.startswith("provenance/J2/") for n in names)


def test_given_up_figures_are_listed_with_their_reason(job):
    rc, results = job.run_job({"STAGES": "reader checker", "FAKE_SERVER_ARGS": "--invalid-always"}, "J1")
    assert rc == 0, job.last_output
    assert (results / "reader" / "UNIT_DONE").read_text(encoding="utf-8").startswith("complete after 2 passes")
    ids = sorted(f["id"] for f in job.manifest["figures"])
    for mode in ("reader", "checker"):
        lines = (job.prov("J1") / f"missing_{mode}.txt").read_text(encoding="utf-8").splitlines()
        assert [line.split("\t", 1)[0] for line in lines] == ids
        for line in lines:
            assert line.split("\t", 1)[1].startswith("invalid"), line


def test_smoke_failure_stops_the_job(job):
    rc, results = job.run_job({"FAKE_SERVER_ARGS": "--invalid-always"}, "J1")
    assert rc == 10, job.last_output
    assert not list((results / "reader").glob("*.json"))
    assert "SMOKE TEST FAILED" in (job.prov("J1") / "job_status.txt").read_text(encoding="utf-8")


def test_no_user_name_or_root_in_the_archive(job):
    rc, results = job.run_job({}, "J1")
    assert rc == 0, job.last_output
    members = _members(results / "packed" / "answers_J1.tar.gz")
    assert members
    for name, data in members.items():
        assert "zzmarker" not in name
        if data is not None:
            assert b"zzmarker" not in data, name
    # the node-local folder lies under the root here, so the root did appear in the records and was replaced
    assert b"<root>/node" in members["provenance/J1/server_env.txt"]


def test_scrub_keeps_bundle_files_when_a_name_occurs_in_them(job, tmp_path):
    # the user name "bundle" occurs in the manifest ("bundle_id") and is a folder of the bundle's path; the account
    # name is four hex characters of the bundle id. The answers must still apply, and the path is still scrubbed.
    from chromfig.vlm.apply import apply_answers

    bundle_id = job.manifest["bundle_id"]
    assert b"bundle" in (job.bundle / "manifest.json").read_bytes()
    rc, results = job.run_job({"USER": "bundle", "SLURM_JOB_ACCOUNT": bundle_id[4:8]}, "J1")
    assert rc == 0, job.last_output
    prov = job.prov("J1")
    assert (prov / "bundle_manifest.json").read_bytes() == (job.bundle / "manifest.json").read_bytes()
    assert (prov / "bundle_id.txt").read_text(encoding="utf-8") == bundle_id + "\n"
    assert (prov / "prompt_versions.txt").read_bytes() == b"reader=reader-d5e013603974\nchecker=checker-8485fdfaba2b\n"
    assert bundle_id in (prov / "run_info.txt").read_text(encoding="utf-8")  # a hash is no path component
    timeline = _members(results / "packed" / "answers_J1.tar.gz")["provenance/J1/timeline.txt"].decode("utf-8")
    assert "/<user>/results" in timeline and "/bundle/" not in timeline  # (lines written after packing are not in it)
    result = apply_answers(job.run, results / "packed" / "answers_J1.tar.gz")
    assert result.bundle_id == bundle_id
    assert {o.checked for o in result.outcomes} == {"yes"}


def _server_starts(job):
    log = job.tmp / "stub_log.txt"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return [line for line in lines if line.startswith("[stub vllm] serve ") and "--help" not in line]


def test_option_sets_with_another_output_limit_are_not_tried(job):
    # every full option set "fails" in the stub; the kit would then start a fallback set with 5120 max tokens,
    # whose answers would land in the same reader/ and checker/ folders as the 8192-token ones
    rc, results = job.run_job({"STUB_FAIL_PATTERN": "--max-model-len 16384"}, "J1")
    assert rc == 12, job.last_output
    starts = _server_starts(job)
    assert len(starts) == 4, starts
    assert not any("--max-model-len 12288" in line for line in starts), starts
    timeline = (job.prov("J1") / "timeline.txt").read_text(encoding="utf-8")
    assert "capA_maxpixels_eager_ctx12k" in timeline and "capB_size_eager_ctx12k" in timeline
    assert not (results / "reader").exists() and not (results / "checker").exists()


@pytest.mark.parametrize("setting", [{"READER_MAX_TOKENS": "5120"}, {"CHECKER_MAX_TOKENS": "4096"},
                                     {"ONLY_OPTION_SET": "capB_size_eager_ctx12k"}])
def test_another_output_limit_is_a_configuration_error(job, setting):
    rc, results = job.run_job(setting, "J1")
    assert rc == 2, job.last_output
    assert not _server_starts(job)
    assert not (results / "reader").exists() and not (results / "checker").exists()


def test_client_options_match_the_test_helper():
    text = (job_payload() / "run_stages.sh").read_text(encoding="utf-8")
    assert "--max-side 1536 --checker-with-crop" in text
    assert "checker $det --summary-without-flags" in text
    assert CLIENT_ARGS["checker"][-1] == "--summary-without-flags"
    assert CLIENT_ARGS["checker"][:-1] == ["--mode", "checker"] + CLIENT_ARGS["reader"][2:]
