"""The job payload shipped inside chromfig.vlm: exact pilot bytes, cluster-safe Python, package data."""

import ast
import fnmatch
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

from chromfig.vlm import (
    PAYLOAD_PINNED,
    PROMPT_VERSIONS,
    STATEMENT_OF_LIMITS,
    job_payload,
    load_job_module,
)

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "src" / "chromfig" / "vlm" / "job"

PINNED = {
    "vlm_client.py": "ca783d0fdd72429407367424928cf550ba7ea49e23281b0b5a4d36e71447656c",
    "merge_shards.py": "f55f5af21b68f7641ee2f9052587c47a3c4f79f2e179c321344af39997c439c7",
    "smoke_report.py": "0217c922e8cdf940bc9f86ddcc106ebc71c359594e59d9551fd27ff298e149c6",
    "fake_server.py": "4f47fe23e5722c3a105a7d1a6643bb926b22589b4a24064650095e61708d1ee7",
    # KIT's version with the corrected comment on the first probe's crash, plus one changed comment (the _ctx12k
    # fall-back sets are not tried by run_stages.sh; see Task 4 fix round 1); settings unchanged
    "model_params.sh": "2ec70084e12764ded0c462732f2ebb2cdab8dd5503ac453beb7ac9e89387281a",
    "start_server.sh": "87a7170d9f56707145fc542f6093fa9f83bfe96f17b97ca733c477f5bca58c96",
    "vllm0191_cu129.lock": "b0ca2e240e77553a8bbc136ddda512c0011e6495704ec5db7eb82c2db9db4052",
    "prompts/reader_prompt.txt": "56bad0779482fdfb9475fea6b6b634e9113e7189211400f4de49c89fb4c6573e",
    "prompts/reader_schema.json": "628d71711bbd353497f1291b225705b3e87a7da294a914d40b1defa5ec0d1469",
    "prompts/checker_prompt.txt": "317cd9e4428749a221b17d612e4f354e9f5642b3be11c45d0bf9f6d46c1eb5f8",
    "prompts/checker_schema.json": "f7a0a162be525f17fcbd67306e28b63f344dafaa5dd0a595638f6677a5dbc2f9",
}

LIMITS_TEXT = (
    "This is a second reading by a vision-language model, not a verification. "
    "It does not check coordinates. In the pilot it missed 11 of 13 series that had been "
    "shifted onto a neighbouring curve and 6 of 8 curves that were only partly traced. "
    "A figure with no vision-model flag is not verified. "
    "Answers can differ between runs even at temperature 0."
)


def _job_files():
    return sorted(p for p in JOB.rglob("*") if p.is_file())


def test_payload_files_are_the_pilot_files_byte_for_byte():
    for rel, digest in PINNED.items():
        data = (JOB / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, rel
    assert PAYLOAD_PINNED == PINNED
    # the packaged view and the folder on disk are the same files
    assert (job_payload() / "vlm_client.py").read_bytes() == (JOB / "vlm_client.py").read_bytes()


def test_prompt_versions_are_the_shipped_ones():
    client = load_job_module("vlm_client")
    for mode in ("reader", "checker"):
        assert client.load_prompt(mode, client.PROMPT_DIR)["version"] == PROMPT_VERSIONS[mode]
    assert PROMPT_VERSIONS == {"reader": "reader-d5e013603974", "checker": "checker-8485fdfaba2b"}


def test_cluster_python_is_stdlib_only_and_runs_on_39():
    siblings = {p.stem for p in JOB.glob("*.py")}
    py_files = sorted(JOB.glob("*.py"))
    assert py_files
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
        names = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                names += [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.append(node.module.split(".")[0])
        for name in names:
            assert not name.startswith("chromfig"), (path.name, name)
            assert name in sys.stdlib_module_names or name in siblings, (path.name, name)


def test_payload_has_lf_only():
    # Files the pilot kit ships with CRLF (fake_server.py, smoke_report.py, the prompts and
    # schemas) are pinned byte for byte above, so they keep those bytes; they run under
    # Python or are read as data. Everything bash reads, and every file we edited, is LF.
    crlf_in_pilot = {"fake_server.py", "smoke_report.py"}
    for path in _job_files():
        rel = path.relative_to(JOB).as_posix()
        if rel in crlf_in_pilot or rel.startswith("prompts/"):
            continue
        assert b"\r" not in path.read_bytes(), rel
    for rel in ("server_env.sh", "model_params.sh", "start_server.sh", "vllm0191_cu129.lock"):
        assert b"\r" not in (JOB / rel).read_bytes(), rel


def test_no_account_path_in_payload():
    for path in _job_files():
        assert re.search(rb"/project/(?!<account>)", path.read_bytes()) is None, path.name


def test_server_env_needs_a_base_python():
    text = (JOB / "server_env.sh").read_text(encoding="utf-8")
    assert ': "${SERVER_BASE_PYTHON:?' in text
    assert "/tmp/chromfig_vlm_$(id -u)" in text


def test_package_data_covers_the_payload():
    tomllib = pytest.importorskip("tomllib")
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    globs = config["tool"]["setuptools"]["package-data"]["chromfig.vlm"]
    base = ROOT / "src" / "chromfig" / "vlm"
    files = _job_files()
    assert files
    for path in files:
        rel = path.relative_to(base).as_posix()
        assert any(fnmatch.fnmatch(rel, g) for g in globs), rel


def test_gitattributes_keeps_payload_bytes():
    lines = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    for wanted in (
        "src/chromfig/vlm/job/** -text",
        "tests/vlm_stubs/** -text",
        "tests/data/** -text",
    ):
        assert wanted in lines


def test_statement_of_limits_is_the_design_text():
    assert STATEMENT_OF_LIMITS == LIMITS_TEXT


def test_importing_chromfig_vlm_is_light():
    code = (
        "import sys, chromfig.vlm; "
        "print(sorted(m for m in ('matplotlib','pymupdf','fitz','scipy','chromfig.benchmark') "
        "if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
