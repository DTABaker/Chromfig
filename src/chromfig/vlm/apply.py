"""Bringing the vision-model answers into a run (``chromfig vlm apply``).

Flag only: the pipeline's outputs stay as they are. The stage adds one top-level key
(``vlm_cross_check``) to each metadata file it can rewrite in the pipeline's own format, a
full record per figure (``<PDF folder>/vlm/<figure key>.json``), and at run level
``vlm_summary.csv``, ``vlm_report.md`` and ``vlm/vlm_manifest.json``. Nothing is written
before every check has passed, and the manifest (with the SHA-256 of every metadata file
before the key was added) is written before any metadata file changes.

No file apply writes carries a time stamp of its own; the full records hold the answer
records as the job wrote them.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from chromfig.vlm import STATEMENT_OF_LIMITS
from chromfig.vlm.answers import MODES, AnswerSet, Judgement, judge, open_answers
from chromfig.vlm.bundle import BundleError, csv_series, run_bundle_id
from chromfig.vlm.compare import Item, checker_flags, compare_reader, unpaired_panels
from chromfig.vlm.vlmflags import VLM_FLAG_DEFINITIONS, VlmFlag

VLM_SUMMARY_COLUMNS = ("pdf_file", "output_dir", "figure_key", "status", "review_recommended", "vlm_checked",
                       "vlm_verdict", "n_vlm_flags", "vlm_flags", "review_either")
BLOCK_KEY = "vlm_cross_check"
MANIFEST_PATH = "vlm/vlm_manifest.json"
SUMMARY_PATH = "vlm_summary.csv"
REPORT_PATH = "vlm_report.md"
MANIFEST_VERSION = 1
NOT_IN_FORMAT = "metadata file is not in the pipeline's format; not changed"
CHECKED_STATES = ("yes", "rejected", "no_answer")
PART_STATES = ("applied", "rejected", "no_answer")


class ApplyError(ValueError):
    """The answers cannot be applied to this run; nothing was written."""


@dataclass
class FigureOutcome:
    figure_id: str
    output_dir: str
    figure_key: str
    checked: str  # "yes" | "rejected" | "no_answer"
    verdict: Optional[str]
    flags: list[VlmFlag]
    note: str
    unpaired: list[str] = field(default_factory=list)  # panels that could not be paired, in words

    @property
    def partly(self) -> bool:
        """Checked, but one of the two parts was not applied or a panel could not be paired."""
        return self.checked == "yes" and bool(self.note or self.unpaired)


@dataclass
class ApplyResult:
    outcomes: list[FigureOutcome]
    written: list[str]  # run-relative POSIX paths of the files apply created, the manifest last; [] on a dry run
    bundle_id: str
    warnings: list[str] = field(default_factory=list)  # about the answers as a whole (also in vlm_report.md)


def dump_metadata(data: Mapping[str, Any], newline: str) -> bytes:
    """A metadata file's bytes as the pipeline serializes them, with line ends ``newline``."""
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return text.replace("\n", newline).encode("utf-8")


def newline_of(raw: bytes) -> str:
    """The line end of a file's bytes: CRLF when it occurs, else LF."""
    return "\r\n" if b"\r\n" in raw else "\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dump_record(data: Any) -> bytes:
    return (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _write_replace(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through ``<name>.tmp`` and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# One figure
# ---------------------------------------------------------------------------


@dataclass
class _Plan:
    """What apply computed for one figure, and the bytes it will write (None: nothing)."""

    outcome: FigureOutcome
    pdf_file: str
    parts: Optional[dict[str, Judgement]]  # None when the metadata file is not in the pipeline's format
    metadata_rel: str
    metadata_bytes: Optional[bytes] = None
    metadata_sha256: Optional[str] = None
    record_rel: Optional[str] = None
    record_bytes: Optional[bytes] = None


def _judge_part(answers: AnswerSet, mode: str, figure: Mapping[str, Any]) -> Judgement:
    fid = str(figure.get("id"))
    judgement = judge(answers.records[mode].get(fid), mode, figure)
    if judgement.state == "no_answer" and fid in answers.missing[mode]:
        judgement = Judgement("no_answer", f"the job gave up: {answers.missing[mode][fid]}", [], None)
    return judgement


def _checked(parts: Mapping[str, Judgement]) -> str:
    states = [parts[mode].state for mode in MODES]
    if "applied" in states:
        return "yes"
    return "rejected" if "rejected" in states else "no_answer"


def _note(parts: Mapping[str, Judgement]) -> str:
    """Why a part was not applied, in words ("" when both were)."""
    return "; ".join(f"{mode}: {parts[mode].reason}" for mode in MODES if parts[mode].state != "applied")


def _difference(item: Item) -> str:
    return f"{item.place}: {item.what} differs (pipeline {item.pipeline!r}, model {item.model!r})"


def _part_dict(judgement: Judgement) -> dict[str, Any]:
    return {"state": judgement.state, "reason": judgement.reason, "warnings": list(judgement.warnings)}


def _plan_figure(run_dir: Path, figure: Mapping[str, Any], answers: AnswerSet, provenance: Mapping[str, Any]) -> _Plan:
    fid, output_dir, key = str(figure["id"]), str(figure["pdf_stem"]), str(figure["figure_key"])
    metadata_rel = f"{output_dir}/metadata/{key}.json"
    raw = (run_dir / metadata_rel).read_bytes()
    newline = newline_of(raw)
    data = json.loads(raw)
    if dump_metadata(data, newline) != raw:
        outcome = FigureOutcome(fid, output_dir, key, "rejected", None, [], NOT_IN_FORMAT)
        return _Plan(outcome, str(figure.get("paper") or ""), None, metadata_rel)

    parts = {mode: _judge_part(answers, mode, figure) for mode in MODES}
    items: list[Item] = []
    reader_flags: list[VlmFlag] = []
    if parts["reader"].state == "applied":
        crop = figure.get("crop") or {}
        exported = csv_series(run_dir / output_dir / "data" / f"{key}.csv")
        items, reader_flags = compare_reader(parts["reader"].parsed, data, exported,
                                             (int(crop.get("width") or 0), int(crop.get("height") or 0)))
    check_flags: list[VlmFlag] = []
    findings: Optional[dict[str, list[str]]] = None
    verdict: Optional[str] = None
    if parts["checker"].state == "applied":
        check_flags, findings = checker_flags(parts["checker"].parsed)
        verdict = parts["checker"].parsed.get("verdict")
    flags = reader_flags + check_flags
    flag_dicts = [f.to_dict() for f in flags]
    record_rel = f"{output_dir}/vlm/{key}.json"
    unpaired = unpaired_panels(items)

    data[BLOCK_KEY] = {
        "checked": _checked(parts),
        "parts": {mode: _part_dict(parts[mode]) for mode in MODES},
        "verdict": verdict,
        "flags": flag_dicts,
        "differences": [_difference(item) for item in items if item.agree is False],
        "unpaired": unpaired,
        "checker_findings": findings,
        "provenance": dict(provenance),
        "limits": STATEMENT_OF_LIMITS,
        "record": record_rel,
    }
    record = {"figure_id": fid}
    for mode in MODES:
        record[mode] = {"judgement": _part_dict(parts[mode]), "record": answers.records[mode].get(fid),
                        "parsed": parts[mode].parsed}
    record["comparison"] = [item.to_dict() for item in items]
    record["flags"] = flag_dicts

    outcome = FigureOutcome(fid, output_dir, key, _checked(parts), verdict, flags, _note(parts), unpaired)
    return _Plan(outcome, str(figure.get("paper") or ""), parts, metadata_rel,
                 metadata_bytes=dump_metadata(data, newline), metadata_sha256=_sha256(raw),
                 record_rel=record_rel, record_bytes=_dump_record(record))


# ---------------------------------------------------------------------------
# Run level
# ---------------------------------------------------------------------------


def _answers_model(answers: AnswerSet) -> Optional[str]:
    """The model named in the answer records' requests ("; "-joined when they name several)."""
    models = set()
    for mode in MODES:
        for record in answers.records[mode].values():
            request = record.get("request")
            if isinstance(request, Mapping) and request.get("model"):
                models.add(str(request["model"]))
    return "; ".join(sorted(models)) or None


def _pipeline_rows(run_dir: Path) -> dict[tuple[str, str], dict[str, str]]:
    with (run_dir / "summary.csv").open(encoding="utf-8-sig", newline="") as fh:
        return {(row.get("output_dir") or "", row.get("figure_key") or ""): row for row in csv.DictReader(fh)}


def _review_either(review_recommended: str, flags: list[VlmFlag]) -> str:
    return "yes" if review_recommended == "yes" or any(f.severity == "warning" for f in flags) else "no"


def _summary_csv(plans: list[_Plan], rows: Mapping[tuple[str, str], Mapping[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(VLM_SUMMARY_COLUMNS)
    for plan in plans:
        o = plan.outcome
        row = rows.get((o.output_dir, o.figure_key)) or {}
        review = row.get("review_recommended") or ""
        writer.writerow([plan.pdf_file, o.output_dir, o.figure_key, row.get("status") or "", review, o.checked,
                         o.verdict or "", len(o.flags), ";".join(sorted({f.code for f in o.flags})),
                         _review_either(review, o.flags)])
    return buffer.getvalue().encode("utf-8")


def _report(plans: list[_Plan], rows: Mapping[tuple[str, str], Mapping[str, str]], provenance: Mapping[str, Any],
            warnings: list[str]) -> bytes:
    judged = [p for p in plans if p.parts is not None]
    lines = ["# Vision-model cross-check", "", STATEMENT_OF_LIMITS, ""]
    if warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in warnings] + [""]
    partly = [p.outcome for p in plans if p.outcome.partly]
    n_unpaired = sum(len(p.outcome.unpaired) for p in plans)
    lines += ["## Provenance", "",
              f"- bundle id: {provenance['bundle_id']}",
              "- prompt versions: " + ", ".join(f"{m} {v}" for m, v in provenance["prompt_versions"].items()),
              "- jobs: " + (", ".join(provenance["job_ids"]) or "none"),
              f"- answers: {provenance['answers']}",
              f"- model: {provenance['model'] or 'not recorded'}",
              "", "## Figures", "",
              f"- figures in the bundle: {len(plans)}",
              "- checked: " + ", ".join(f"{s} {sum(1 for p in plans if p.outcome.checked == s)}" for s in CHECKED_STATES),
              f"- of these checked only in part (one part not applied, or a panel not paired): {len(partly)}",
              f"- panels not paired, so nothing compared: {n_unpaired} "
              f"(in {sum(1 for p in plans if p.outcome.unpaired)} figures)"]
    skipped_format = len(plans) - len(judged)
    if skipped_format:
        lines.append(f"- metadata files not in the pipeline's format (not changed, counted as rejected): {skipped_format}")
    lines += ["", "| part | " + " | ".join(PART_STATES) + " |", "|---|" + "---|" * len(PART_STATES)]
    for mode in MODES:
        counts = [sum(1 for p in judged if p.parts[mode].state == s) for s in PART_STATES]
        lines.append(f"| {mode} | " + " | ".join(str(c) for c in counts) + " |")

    verdicts: dict[str, int] = {}
    for p in plans:
        name = p.outcome.verdict or "none"
        verdicts[name] = verdicts.get(name, 0) + 1
    lines += ["", "## Checker verdicts", "", "| verdict | figures |", "|---|---|"]
    lines += [f"| {v} | {n} |" for v, n in sorted(verdicts.items())]

    flag_counts: dict[str, list[int]] = {}
    for p in plans:
        for code in [f.code for f in p.outcome.flags]:
            flag_counts.setdefault(code, [0, 0])[0] += 1
        for code in {f.code for f in p.outcome.flags}:
            flag_counts[code][1] += 1
    lines += ["", "## Vision-model flags", ""]
    if flag_counts:
        lines += ["| code | severity | flags | figures |", "|---|---|---|---|"]
        lines += [f"| {code} | {VLM_FLAG_DEFINITIONS[code][0]} | {n} | {nf} |" for code, (n, nf) in sorted(flag_counts.items())]
    else:
        lines.append("No vision-model flag was raised.")
    either = sum(1 for p in plans if _review_either(
        (rows.get((p.outcome.output_dir, p.outcome.figure_key)) or {}).get("review_recommended") or "", p.outcome.flags) == "yes")
    lines += ["", f"Figures to review (pipeline recommends review or a vision-model warning, `review_either`): {either} of {len(plans)}"]

    not_checked = [p.outcome for p in plans if p.outcome.checked != "yes"]
    lines += ["", "## Figures not checked", ""]
    lines += [f"- {o.figure_id} ({o.checked}): {o.note}" for o in not_checked] or ["None."]
    lines += ["", "## Figures checked only in part", "",
              "A figure listed here is never \"the model raised nothing\": part of it was not looked at.", ""]
    lines += [f"- {o.figure_id}: " + "; ".join(([o.note] if o.note else []) + o.unpaired) for o in partly] or ["None."]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _manifest(provenance: Mapping[str, Any], plans: list[_Plan], written: list[str]) -> bytes:
    doc = {
        "version": MANIFEST_VERSION,
        "bundle_id": provenance["bundle_id"],
        "prompt_versions": provenance["prompt_versions"],
        "job_ids": provenance["job_ids"],
        "answers": provenance["answers"],
        "metadata_sha256": {p.metadata_rel: p.metadata_sha256 for p in plans if p.metadata_bytes is not None},
        "written": written,
    }
    return _dump_record(doc)


# ---------------------------------------------------------------------------
# Taking the stage out again
# ---------------------------------------------------------------------------


@dataclass
class RemoveResult:
    removed: list[str]  # run-relative POSIX paths of the files and metadata changes taken out
    mismatched: list[str]  # metadata files whose restored bytes differ from the stored SHA-256
    had_stage: bool
    # mismatched file -> (SHA-256 stored when apply ran, SHA-256 now; None when the file is missing or unreadable)
    hashes: dict[str, tuple[str, Optional[str]]] = field(default_factory=dict)
    unreadable: list[str] = field(default_factory=list)  # listed metadata files that exist but cannot be read
    manifest_kept: bool = False  # only while an unreadable file may still hold the block


def _read_manifest(run_dir: Path) -> Optional[dict[str, Any]]:
    path = run_dir / MANIFEST_PATH
    if not path.is_file():
        return None
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict):
        raise ApplyError(f"{MANIFEST_PATH} is not a vlm manifest")
    return doc


def _inside(run_dir: Path, rel: str) -> Path:
    path = run_dir / rel
    if Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ApplyError(f"{MANIFEST_PATH} names a path outside the run: {rel}")
    return path


@dataclass
class _Restored:
    """One metadata file the stage changed, as it is now."""

    stored: str  # SHA-256 recorded when apply ran
    back: Optional[bytes]  # its bytes without the block; None when the file is missing or cannot be read
    has_block: bool  # it holds the block now
    exists: bool

    @property
    def ok(self) -> bool:
        return self.back is not None and _sha256(self.back) == self.stored


def _restored_metadata(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, _Restored]:
    """Every metadata file the stage changed, with the bytes it gets back without the block."""
    out: dict[str, _Restored] = {}
    for rel, sha in (manifest.get("metadata_sha256") or {}).items():
        path = _inside(run_dir, rel)
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except (OSError, ValueError):
            out[rel] = _Restored(str(sha), None, False, path.exists())
            continue
        has_block = BLOCK_KEY in data
        data.pop(BLOCK_KEY, None)
        out[rel] = _Restored(str(sha), dump_metadata(data, newline_of(raw)) if has_block else raw, has_block, True)
    return out


def _take_out(run_dir: Path, manifest: Mapping[str, Any], restored: Mapping[str, _Restored]) -> RemoveResult:
    """Take the block out of the metadata files that hold it, delete exactly the files in ``written``, delete
    the manifest and remove emptied ``vlm`` folders.

    A file that does not get its stored hash back (changed after apply, e.g. by a pipeline rerun into the
    same folder, or by hand) is named, with both hashes; the manifest goes all the same, since the block is
    out of every file. Only a listed file that exists but cannot be read keeps the manifest, because it may
    still hold the block.
    """
    removed: list[str] = []
    mismatched = sorted(rel for rel, r in restored.items() if not r.ok)
    unreadable = sorted(rel for rel, r in restored.items() if r.back is None and r.exists)
    for rel, r in restored.items():
        if r.has_block:
            _write_replace(_inside(run_dir, rel), r.back)
            removed.append(rel)
    folders: set[Path] = set()
    for rel in manifest.get("written") or []:
        path = _inside(run_dir, rel)
        if path.is_file():
            path.unlink()
            removed.append(rel)
        folders.add(path.parent)
    if not unreadable:
        (run_dir / MANIFEST_PATH).unlink()
        removed.append(MANIFEST_PATH)
    folders.add((run_dir / MANIFEST_PATH).parent)
    for folder in sorted(folders, key=lambda p: len(p.parts), reverse=True):
        if folder != run_dir and folder.name == "vlm" and folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    hashes = {rel: (restored[rel].stored, _sha256(restored[rel].back) if restored[rel].back is not None else None)
              for rel in mismatched}
    return RemoveResult(removed, mismatched, True, hashes, unreadable, bool(unreadable))


def remove_answers(run_dir: Path) -> RemoveResult:
    """Take the vlm stage out of the run: metadata files get their bytes back, files apply wrote are deleted."""
    run_dir = Path(run_dir)
    manifest = _read_manifest(run_dir)
    if manifest is None:
        return RemoveResult([], [], False)
    return _take_out(run_dir, manifest, _restored_metadata(run_dir, manifest))


def apply_answers(run_dir: Path, answers: Path, *, dry_run: bool = False) -> ApplyResult:
    """Apply the answers (archive or folder) to the run in ``run_dir``; with ``dry_run`` nothing is written."""
    run_dir = Path(run_dir)
    with tempfile.TemporaryDirectory() as tmp:
        answer_set = open_answers(Path(answers), Path(tmp) / "answers")
    figures = list(answer_set.manifest.get("figures") or [])
    bundle_id = answer_set.bundle_id
    try:
        now = run_bundle_id(run_dir, figures)
    except BundleError as exc:
        raise ApplyError(f"the run changed since the bundle was made (bundle {bundle_id}: {exc}); nothing was written") from None
    if now != bundle_id:
        raise ApplyError(f"the run changed since the bundle was made (bundle {bundle_id}, run now gives {now}); nothing was written")
    earlier = _read_manifest(run_dir)
    if earlier is not None:
        restored = _restored_metadata(run_dir, earlier)
        # a changed file that no longer holds the block (e.g. written again by a pipeline rerun) is already out
        changed = sorted(rel for rel, r in restored.items() if not r.ok and (r.has_block or (r.back is None and r.exists)))
        if changed:
            raise ApplyError("the earlier vlm stage cannot be replaced, these metadata files were changed after it was "
                             "applied and still hold its block: " + ", ".join(changed) + "; nothing was written. "
                             f"Run 'chromfig vlm remove {run_dir}' first (it takes the block out and names these "
                             "files), then apply again")
        if not dry_run:
            _take_out(run_dir, earlier, restored)

    provenance = {
        "bundle_id": bundle_id,
        "prompt_versions": dict(answer_set.prompt_versions),
        "job_ids": list(answer_set.job_ids),
        "answers": answer_set.source_name,
        "model": _answers_model(answer_set),
    }
    plans = [_plan_figure(run_dir, figure, answer_set, provenance) for figure in figures]
    rows = _pipeline_rows(run_dir)
    outcomes = [p.outcome for p in plans]
    warnings = _job_warnings(answer_set)
    if dry_run:
        return ApplyResult(outcomes, [], bundle_id, warnings)

    files: list[tuple[str, bytes]] = [(p.record_rel, p.record_bytes) for p in plans if p.record_bytes is not None]
    files.append((SUMMARY_PATH, _summary_csv(plans, rows)))
    files.append((REPORT_PATH, _report(plans, rows, provenance, warnings)))
    written = [rel for rel, _ in files]
    manifest = _manifest(provenance, plans, written)

    _write_replace(run_dir / MANIFEST_PATH, manifest)  # first: it holds the original hashes
    for plan in plans:
        if plan.metadata_bytes is not None:
            _write_replace(run_dir / plan.metadata_rel, plan.metadata_bytes)
    for rel, data in files:
        _write_replace(run_dir / rel, data)
    _write_replace(run_dir / MANIFEST_PATH, manifest)
    return ApplyResult(outcomes, written + [MANIFEST_PATH], bundle_id, warnings)


JOB_DONE = "all stages done"  # how the job's job_status.txt ends when every stage ran


def _job_warnings(answers: AnswerSet) -> list[str]:
    """A warning when the newest job of the answers did not report that all stages were done."""
    if not answers.job_ids:
        return []
    newest = answers.job_ids[-1]
    last = answers.job_status.get(newest)
    if last is not None and last.startswith(JOB_DONE):
        return []
    said = "it has no job_status.txt" if last is None else f"its job_status.txt ends with '{last}'"
    return [f"the newest job of the answers ({newest}) did not report '{JOB_DONE}' ({said}): a stage "
            "may not have run, so figures can lack the reader's or the checker's answer (shown as not checked or "
            "checked only in part). Resubmit the job until it reports all stages done and apply the newest archive."]
