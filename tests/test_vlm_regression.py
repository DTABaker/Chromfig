"""Regression guard: the vision-model stage leaves the frozen deterministic pipeline untouched.

All three tests need a frozen reference and skip without it (environment variables):

* ``CHROMFIG_FROZEN_BENCH``: the ``pipeline`` folder of the frozen benchmark run (``.../bench_*/pipeline``).
* ``CHROMFIG_FROZEN_SRC_HASHES``: the freeze's hash list (``validation/freeze/src_hashes.sha256``).
* ``CHROMFIG_RERUN_BENCH=1`` (with ``CHROMFIG_FROZEN_BENCH``): also run the benchmark again with the
  current code (about ten minutes).
"""

from __future__ import annotations

import copy as copy_module
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import chromfig
from chromfig.vlm.apply import apply_answers, remove_answers
from chromfig.vlm.bundle import build

from vlm_helpers import fake_answers, snapshot

ROOT = Path(__file__).resolve().parents[1]

# Obtained by running "chromfig benchmark -o <folder> --workers 3" twice into two scratch folders with the current code
# and listing every key path of the parsed metadata JSON that differs ("[]": every list item; run.timing_s is keyed by
# the absolute PDF path, so it is dropped as a whole); data CSVs, PNGs and every other key were identical.
LOCATION_KEYS = (
    "pdfs.[].path",
    "run.elapsed_s",
    "run.started_utc",
    "run.timing_s",
    "source.pdf_path",
)


def strip(document, keys=None):
    """A copy of the parsed JSON ``document`` without the key paths in ``keys`` ("[]" stands for every list item)."""
    keys = LOCATION_KEYS if keys is None else keys
    result = copy_module.deepcopy(document)

    def drop(node, path):
        if not path:
            return
        head, rest = path[0], path[1:]
        if head == "[]":
            if isinstance(node, list):
                for item in node:
                    drop(item, rest)
        elif isinstance(node, dict) and head in node:
            if rest:
                drop(node[head], rest)
            else:
                del node[head]

    for key in keys:
        drop(result, tuple(key.split(".")))
    return result


@pytest.mark.skipif(not os.environ.get("CHROMFIG_FROZEN_BENCH"), reason="CHROMFIG_FROZEN_BENCH not set")
def test_stage_leaves_the_frozen_benchmark_run_byte_identical(tmp_path):
    src = Path(os.environ["CHROMFIG_FROZEN_BENCH"])
    copy = tmp_path / "run"
    shutil.copytree(src, copy)
    build(copy, tmp_path / "bundle", job_folder=False)
    ans = fake_answers(tmp_path / "bundle", tmp_path / "ans")
    res = apply_answers(copy, ans)
    assert any(o.checked == "yes" for o in res.outcomes)
    assert remove_answers(copy).mismatched == []
    assert snapshot(copy) == snapshot(src)


@pytest.mark.skipif(not os.environ.get("CHROMFIG_FROZEN_SRC_HASHES"), reason="CHROMFIG_FROZEN_SRC_HASHES not set")
def test_frozen_source_files_keep_their_hashes():
    # file format: sha256sum lines "<hex>  <path>", path relative to the package root (backslashes allowed)
    entries = []
    for line in Path(os.environ["CHROMFIG_FROZEN_SRC_HASHES"]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, path = line.split(None, 1)
            entries.append((sha, path.strip()))
    assert entries
    checked = 0
    for sha, path in entries:
        rel = path.replace("\\", "/").lstrip("*")
        if rel in ("src/chromfig/cli.py", "src/chromfig/review_page.py") or rel.startswith("src/chromfig/vlm/") or not rel.startswith("src/chromfig/"):
            continue
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, rel
        checked += 1
    assert checked > 0


def _data_csvs(pipeline: Path) -> dict[str, bytes]:
    return {p.relative_to(pipeline).as_posix(): p.read_bytes() for p in sorted(pipeline.glob("*/data/*.csv"))}


def _metadata(pipeline: Path) -> dict[str, object]:
    files = sorted(pipeline.glob("*/metadata/*.json")) + [pipeline / "run_manifest.json"]
    return {p.relative_to(pipeline).as_posix(): json.loads(p.read_bytes()) for p in files}


@pytest.mark.skipif(not (os.environ.get("CHROMFIG_FROZEN_BENCH") and os.environ.get("CHROMFIG_RERUN_BENCH")),
                    reason="needs CHROMFIG_FROZEN_BENCH and CHROMFIG_RERUN_BENCH=1 (about ten minutes)")
def test_benchmark_rerun_with_the_new_code_gives_the_frozen_outputs(tmp_path):
    # The design's regression test: "chromfig benchmark -o <tmp> --workers 3" with the current code, the seed (and
    # the OCR engine) of the frozen run read from the frozen run's own records; then every data CSV byte for byte
    # and every metadata file as parsed JSON, without the keys in LOCATION_KEYS.
    frozen = Path(os.environ["CHROMFIG_FROZEN_BENCH"])
    reference = json.loads((frozen.parent / "reference" / "manifest.json").read_text(encoding="utf-8"))
    engine = _metadata(frozen)["run_manifest.json"]["software"]["ocr_engine"]
    command = [sys.executable, "-m", "chromfig", "benchmark", "-o", str(tmp_path / "bench"), "--workers", "3",
               "--seed", str(reference["seed"]), "--ocr-engine", engine]
    if reference.get("subset"):
        command += ["--subset", reference["subset"]]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(Path(chromfig.__file__).resolve().parents[1]))
    done = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3 * 3600)
    assert done.returncode == 0, done.stderr[-2000:]
    new_csvs, frozen_csvs = _data_csvs(tmp_path / "bench" / "pipeline"), _data_csvs(frozen)
    new_meta, frozen_meta = _metadata(tmp_path / "bench" / "pipeline"), _metadata(frozen)
    assert frozen_csvs and frozen_meta
    assert sorted(new_csvs) == sorted(frozen_csvs) and all(new_csvs[k] == frozen_csvs[k] for k in frozen_csvs)
    assert sorted(new_meta) == sorted(frozen_meta)
    assert all(strip(new_meta[k]) == strip(frozen_meta[k]) for k in frozen_meta)
