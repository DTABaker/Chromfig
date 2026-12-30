"""Reading the answers of the cluster job (archive or folder) and judging each answer record.

``open_answers`` accepts ``answers_<job id>.tar.gz`` as the job packs it, or that archive
unpacked. Only the expected member names are accepted (see ``_FILE_PATTERNS``); an archive
is checked completely before anything is extracted. The provenance of every job in it must
name the same bundle, the shipped prompt versions and byte-identical bundle manifests.

``judge`` decides per answer record whether it may be used: the first failed check wins.
"""

from __future__ import annotations

import functools
import json
import os
import re
import stat
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Optional

from chromfig.vlm import PROMPT_VERSIONS, job_payload, load_job_module

MODES = ("reader", "checker")

_FILE_PATTERNS = tuple(re.compile(p) for p in (
    r"(reader|checker)/[A-Za-z0-9._-]+\.json(\.tmp)?",
    r"(reader|checker)/(run_log(\.shard\d+of\d+)?\.jsonl|UNIT_DONE)",
    r"(reader|checker)/shards/[A-Za-z0-9._-]+\.json",
    r"provenance/[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+){1,2}",
))
# the folders that hold the files above
_DIR_PATTERNS = tuple(re.compile(p) for p in (
    r"(reader|checker)(/shards)?",
    r"provenance(/[A-Za-z0-9._-]+){0,2}",
))


class AnswersError(ValueError):
    """The answers cannot be used as a whole (unsafe archive, mixed bundles, wrong prompts)."""


@dataclass
class AnswerSet:
    source_name: str
    bundle_id: str
    prompt_versions: dict[str, str]
    manifest: dict[str, Any]
    job_ids: list[str]
    records: dict[str, dict[str, dict[str, Any]]]  # mode -> figure id -> answer record
    missing: dict[str, dict[str, str]]  # mode -> figure id -> reason the job gave
    # job id -> last line of its provenance/<job id>/job_status.txt (None: no such file), in job order
    job_status: dict[str, Optional[str]] = field(default_factory=dict)


@dataclass
class Judgement:
    state: str  # "applied" | "rejected" | "no_answer"
    reason: str
    warnings: list[str] = field(default_factory=list)
    parsed: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Member names
# ---------------------------------------------------------------------------


def _unsafe_name(name: str) -> bool:
    if not name or "\\" in name or "\x00" in name or name.startswith("/") or re.match(r"[A-Za-z]:", name):
        return True
    return any(part in ("", ".", "..") for part in name.split("/"))


def _check_name(name: str, is_dir: bool) -> None:
    clean = name.rstrip("/") if is_dir else name
    patterns = _DIR_PATTERNS if is_dir else _FILE_PATTERNS
    if _unsafe_name(clean) or not any(p.fullmatch(clean) for p in patterns):
        raise AnswersError(f"unexpected member '{name}' in the answers; nothing was read "
                           "(expected only reader/, checker/ and provenance/ files as the job packs them)")


def _check_archive(tar: tarfile.TarFile) -> None:
    for member in tar.getmembers():
        if not (member.isreg() or member.isdir()):
            raise AnswersError(f"member '{member.name}' of the answers archive is not a regular file or folder "
                               "(a link or device); nothing was extracted")
        _check_name(member.name, member.isdir())


def _is_link_or_reparse(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attributes = getattr(st, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _check_folder(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(dirnames) + sorted(filenames):
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            st = os.lstat(path)
            if _is_link_or_reparse(st) or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                raise AnswersError(f"'{rel}' in the answers folder is not a regular file or folder (a link or device)")
            _check_name(rel, stat.S_ISDIR(st.st_mode))


def _extract(path: Path, workdir: Path) -> None:
    try:
        tar = tarfile.open(path, "r:*")
    except (tarfile.TarError, OSError) as exc:
        raise AnswersError(f"{path.name} is not a readable answers archive: {exc}") from None
    with tar:
        _check_archive(tar)
        if workdir.exists() and (not workdir.is_dir() or any(workdir.iterdir())):
            raise AnswersError(f"the folder to unpack the answers into, {workdir}, is not empty")
        workdir.mkdir(parents=True, exist_ok=True)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(workdir, filter="data")
        else:  # every member was checked above: regular files and folders with safe relative names
            tar.extractall(workdir)


# ---------------------------------------------------------------------------
# Provenance and records
# ---------------------------------------------------------------------------


def _job_sort_key(job_ids: list[str]):
    if job_ids and all(j.isdigit() for j in job_ids):
        return int
    return str


def _read_prompt_versions(path: Path) -> dict[str, str]:
    versions: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, _, value = line.partition("=")
            versions[key.strip()] = value.strip()
    return versions


def _read_missing(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fid, tab, reason = line.partition("\t")
        out[fid.strip()] = reason.strip() if tab and reason.strip() else "no reason recorded"
    return out


def _read_provenance(root: Path) -> tuple[str, dict[str, Any], list[str], dict[str, dict[str, str]]]:
    prov = root / "provenance"
    jobs = [p.name for p in prov.iterdir() if p.is_dir()] if prov.is_dir() else []
    jobs.sort(key=_job_sort_key(jobs))
    ids = {j: (prov / j / "bundle_id.txt").read_text(encoding="utf-8").strip()
           for j in jobs if (prov / j / "bundle_id.txt").is_file()}
    if not ids:
        raise AnswersError("the answers have no provenance/<job id>/bundle_id.txt, so the bundle they belong to is unknown")
    if len(set(ids.values())) != 1:
        listing = ", ".join(f"{j}: {i}" for j, i in ids.items())
        raise AnswersError(f"the answers hold jobs of different bundles ({listing}); bring back the answers of one bundle")
    bundle_id = next(iter(ids.values()))
    for j in jobs:
        path = prov / j / "prompt_versions.txt"
        if path.is_file() and _read_prompt_versions(path) != PROMPT_VERSIONS:
            raise AnswersError(f"the prompt versions of job {j} ({path.read_text(encoding='utf-8').strip()!r}) "
                               f"are not the shipped ones {PROMPT_VERSIONS}")
    manifests = {j: (prov / j / "bundle_manifest.json").read_bytes()
                 for j in jobs if (prov / j / "bundle_manifest.json").is_file()}
    if not manifests:
        raise AnswersError("the answers have no provenance/<job id>/bundle_manifest.json")
    if len(set(manifests.values())) != 1:
        raise AnswersError(f"the answers hold jobs of different bundle manifests ({', '.join(manifests)})")
    try:
        manifest = json.loads(next(iter(manifests.values())).decode("utf-8"))
    except ValueError as exc:
        raise AnswersError(f"bundle_manifest.json of the answers is not valid JSON: {exc}") from None
    if not isinstance(manifest, dict) or manifest.get("bundle_id") != bundle_id:
        found = manifest.get("bundle_id") if isinstance(manifest, dict) else None
        raise AnswersError(f"bundle_manifest.json of the answers has bundle id {found}, but bundle_id.txt says {bundle_id}")
    missing: dict[str, dict[str, str]] = {mode: {} for mode in MODES}
    for j in jobs:  # in job order: a later job's line replaces an earlier one
        for mode in MODES:
            path = prov / j / f"missing_{mode}.txt"
            if path.is_file():
                missing[mode].update(_read_missing(path))
    return bundle_id, manifest, jobs, missing


def _read_records(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    records: dict[str, dict[str, dict[str, Any]]] = {mode: {} for mode in MODES}
    for mode in MODES:
        folder = root / mode
        if not folder.is_dir():
            continue
        # *.json only: *.json.tmp files are unfinished writes; run_summary_*.json and shards/ are not answers
        for path in sorted(folder.glob("*.json")):
            if path.name.startswith("run_summary_") or not path.is_file():
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise AnswersError(f"answer file {mode}/{path.name} is not valid JSON: {exc}") from None
            if not isinstance(record, dict):
                raise AnswersError(f"answer file {mode}/{path.name} does not hold an answer record")
            records[mode][path.name[: -len(".json")]] = record
    return records


def open_answers(path: Path, workdir: Path) -> AnswerSet:
    """The answers in ``path``: an archive (extracted into ``workdir``, which must be empty or absent)
    or a folder (read in place; ``workdir`` is then not used)."""
    path, workdir = Path(path), Path(workdir)
    if path.is_dir():
        _check_folder(path)
        root = path
    elif path.is_file():
        _extract(path, workdir)
        root = workdir
    else:
        raise AnswersError(f"{path} does not exist")
    bundle_id, manifest, jobs, missing = _read_provenance(root)
    records = _read_records(root)
    for mode in MODES:
        missing[mode] = {fid: reason for fid, reason in missing[mode].items() if fid not in records[mode]}
    return AnswerSet(source_name=path.name, bundle_id=bundle_id, prompt_versions=dict(PROMPT_VERSIONS),
                     manifest=manifest, job_ids=jobs, records=records, missing=missing,
                     job_status={j: _last_status(root / "provenance" / j / "job_status.txt") for j in jobs})


def _last_status(path: Path) -> Optional[str]:
    """The last non-empty line of a job's job_status.txt (None when the file is absent or unreadable)."""
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    except OSError:
        return None
    lines = [line for line in lines if line]
    return lines[-1] if lines else ""


# ---------------------------------------------------------------------------
# Judging one answer record
# ---------------------------------------------------------------------------


def kept_attempt(record: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The last attempt that returned text and passed the schema (the one whose answer the client kept)."""
    attempts = record.get("attempts")
    if not isinstance(attempts, list):
        return None
    for attempt in reversed(attempts):
        if isinstance(attempt, dict) and "raw_text" in attempt and attempt.get("validation_errors") == []:
            return attempt
    return None


@functools.lru_cache(maxsize=None)
def _client():
    return load_job_module("vlm_client")


@functools.lru_cache(maxsize=None)
def _schema_text(mode: str) -> str:
    return (job_payload() / "prompts" / f"{mode}_schema.json").read_text(encoding="utf-8")


def _figure_hashes(figure: Mapping[str, Any]) -> set[str]:
    hashes: set[str] = set()
    for key in ("crop", "overlay"):
        info = figure.get(key)
        if isinstance(info, Mapping):
            hashes.add(info.get("sha256"))
            hashes.update(v.get("sha256") for v in info.get("variants") or [] if isinstance(v, Mapping))
    hashes.discard(None)
    return hashes


def _made_from_figure(request: Mapping[str, Any], figure: Mapping[str, Any]) -> bool:
    images = request.get("images")
    if not isinstance(images, list) or not images:
        return False  # an answer that does not say which images it saw cannot be tied to the figure
    allowed = _figure_hashes(figure)
    return all(isinstance(im, Mapping) and im.get("sha256") in allowed for im in images)


def _rejected(reason: str) -> Judgement:
    return Judgement("rejected", reason, [], None)


def judge(record: Optional[Mapping[str, Any]], mode: str, figure: Mapping[str, Any]) -> Judgement:
    """Whether the answer record of ``figure`` (its manifest entry) in ``mode`` may be used."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if record is None:
        return Judgement("no_answer", "no answer file", [], None)
    if record.get("id") != figure.get("id") or record.get("mode") != mode:
        return _rejected(f"answer belongs to {record.get('id')} ({record.get('mode')})")
    if record.get("prompt_version") != PROMPT_VERSIONS[mode]:
        return _rejected(f"prompt version {record.get('prompt_version')} is not the shipped {PROMPT_VERSIONS[mode]}")
    request = record.get("request")
    request = request if isinstance(request, Mapping) else {}
    if mode == "checker" and not (request.get("summary_without_flags") is True and request.get("checker_with_crop") is True):
        return _rejected("not the shipped checker setup")
    if mode == "reader" and request.get("reader_caption"):
        return _rejected("not the shipped reader setup")
    if not _made_from_figure(request, figure):
        return _rejected("answer made from other images")
    status = record.get("status")
    kept = kept_attempt(record)
    if status == "ok_with_warnings" and (kept is None or kept.get("finish_reason") == "length"):
        return _rejected("answer cut off at the length limit")
    if status not in ("ok", "ok_with_warnings"):
        return _rejected(f"status {status}")
    parsed = record.get("parsed")
    errors = _client().validate(parsed, json.loads(_schema_text(mode)))
    if errors:
        return _rejected(f"schema: {errors[0]}")
    warnings = [str(w) for w in (kept or {}).get("consistency_warnings") or []]
    if status == "ok_with_warnings":
        warnings.append("status ok_with_warnings")
    return Judgement("applied", "", warnings, parsed)
