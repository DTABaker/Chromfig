#!/usr/bin/env python3
"""Record files of the cluster job (called by run_stages.sh, so that the shell script holds no Python).

Python 3.9+, standard library only.

  python3 job_records.py missing      --unit-dir RESULTS/<mode> --out PROV/missing_<mode>.txt
  python3 job_records.py requests     --results RESULTS --out PROV/requests.tsv
  python3 job_records.py smoke-ids    --bundle BUNDLE --n N
  python3 job_records.py stage-sizes  --bundle BUNDLE --out FILE
  python3 job_records.py provenance   --bundle BUNDLE --out PROV

missing      one line "<figure id>\\t<reason>" per figure in missing_ids of the newest merged run summary of
             the unit; the reason is the answer's status and its first validation error or HTTP error, or
             "no answer file". Nothing is written when no figure is missing.
requests     a TSV with one row per attempt of every reader/*.json and checker/*.json answer record:
             mode, id, attempt (1-based), prompt_tokens, completion_tokens, finish_reason (empty fields for an
             attempt that failed with an HTTP error).
smoke-ids    prints, one per line, the first N ids (sorted) of the bundle's figures that have an overlay.
stage-sizes  writes {"reader": [{"mode": "reader", "n": N}], "checker": [{"mode": "checker", "n": N}]} with N
             the number of figures in the bundle (input of smoke_report.py --stage-sizes).
provenance   writes bundle_id.txt (the bundle id from manifest.json) and prompt_versions.txt (the versions
             vlm_client.load_prompt computes for the prompts next to this file).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

MODES = ("reader", "checker")
HEADER = ["mode", "id", "attempt", "prompt_tokens", "completion_tokens", "finish_reason"]


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _one_line(text: Any) -> str:
    """A field value without tabs or line breaks (they would break the line-based files)."""
    return " ".join(str(text).split())


def _field(value: Any) -> str:
    return "" if value is None else _one_line(value)


def _is_summary(path: Path) -> bool:
    return path.name.startswith("run_summary_")


def newest_summary(unit_dir: str) -> Optional[Dict[str, Any]]:
    """The newest merged run summary of a unit folder (start-up probe failures are not run summaries)."""
    paths = sorted(p for p in Path(unit_dir).glob("run_summary_*.json") if not p.name.startswith("run_summary_probe_failed"))
    for path in reversed(paths):
        data = _read_json(path)
        if isinstance(data, dict):
            return data
    return None


def missing_reason(record: Optional[Dict[str, Any]]) -> str:
    if not isinstance(record, dict):
        return "no answer file"
    status = _one_line(record.get("status") or "no status")
    for attempt in record.get("attempts") or []:
        if not isinstance(attempt, dict):
            continue
        errors = attempt.get("validation_errors") or []
        if errors:
            return f"{status}: {_one_line(errors[0])}"
        if attempt.get("error"):
            return f"{status}: {_one_line(attempt['error'])}"
    return status


def missing_lines(unit_dir: str) -> list:
    """'<figure id>\\t<reason>' for every id in missing_ids of the newest merged run summary."""
    summary = newest_summary(unit_dir) or {}
    lines = []
    for fid in summary.get("missing_ids") or []:
        record = _read_json(Path(unit_dir) / f"{fid}.json")
        lines.append(f"{fid}\t{missing_reason(record)}")
    return lines


def request_rows(results_dir: str) -> list:
    """One row per attempt of every answer record under <results>/reader and <results>/checker."""
    rows = []
    for mode in MODES:
        folder = Path(results_dir) / mode
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            if _is_summary(path):
                continue
            record = _read_json(path)
            if not isinstance(record, dict) or not isinstance(record.get("attempts"), list):
                continue
            for number, attempt in enumerate(record["attempts"], start=1):
                attempt = attempt if isinstance(attempt, dict) else {}
                usage = attempt.get("usage") if "error" not in attempt else None
                usage = usage if isinstance(usage, dict) else {}
                finish = attempt.get("finish_reason") if "error" not in attempt else None
                rows.append([mode, path.stem, str(number), _field(usage.get("prompt_tokens")),
                             _field(usage.get("completion_tokens")), _field(finish)])
    return rows


def smoke_ids(bundle: str, n: int) -> List[str]:
    """The first n ids (sorted) of the bundle's figures that have an overlay."""
    manifest = json.loads((Path(bundle) / "manifest.json").read_text(encoding="utf-8"))
    return sorted(f["id"] for f in manifest["figures"] if f.get("overlay"))[:n]


def stage_sizes(bundle: str) -> Dict[str, List[Dict[str, Any]]]:
    manifest = json.loads((Path(bundle) / "manifest.json").read_text(encoding="utf-8"))
    n = len(manifest["figures"])
    return {"reader": [{"mode": "reader", "n": n}], "checker": [{"mode": "checker", "n": n}]}


def prompt_versions() -> Dict[str, str]:
    """Prompt versions as vlm_client.load_prompt computes them for the prompts beside this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    old_path, old_flag = list(sys.path), sys.dont_write_bytecode
    sys.path.insert(0, here)
    sys.dont_write_bytecode = True
    try:
        import vlm_client
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag
    prompt_dir = Path(here) / "prompts"
    return {mode: vlm_client.load_prompt(mode, prompt_dir)["version"] for mode in MODES}


def _write_lines(path: str, lines: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(line + "\n" for line in lines))


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("missing")
    p.add_argument("--unit-dir", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("requests")
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("smoke-ids")
    p.add_argument("--bundle", required=True)
    p.add_argument("--n", required=True, type=int)
    p = sub.add_parser("stage-sizes")
    p.add_argument("--bundle", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("provenance")
    p.add_argument("--bundle", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.command == "missing":
        lines = missing_lines(a.unit_dir)
        if lines:
            _write_lines(a.out, lines)
    elif a.command == "requests":
        _write_lines(a.out, ["\t".join(row) for row in [HEADER] + request_rows(a.results)])
    elif a.command == "smoke-ids":
        for fid in smoke_ids(a.bundle, a.n):
            print(fid)
    elif a.command == "stage-sizes":
        _write_lines(a.out, [json.dumps(stage_sizes(a.bundle))])
    elif a.command == "provenance":
        manifest = json.loads((Path(a.bundle) / "manifest.json").read_text(encoding="utf-8"))
        bundle_id = str(manifest.get("bundle_id") or "")
        if len(bundle_id) != 64 or any(c not in "0123456789abcdef" for c in bundle_id):
            print(f"[job_records] manifest.json of {a.bundle} has no valid bundle_id", file=sys.stderr)
            return 2
        os.makedirs(a.out, exist_ok=True)
        _write_lines(os.path.join(a.out, "bundle_id.txt"), [bundle_id])
        versions = prompt_versions()
        _write_lines(os.path.join(a.out, "prompt_versions.txt"), [f"{m}={versions[m]}" for m in MODES])
    return 0


if __name__ == "__main__":
    sys.exit(main())
