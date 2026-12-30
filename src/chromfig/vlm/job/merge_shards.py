#!/usr/bin/env python3
"""Combine the shard summaries of one sharded client invocation into the run summary the scoring expects.

Python 3.9+, standard library only.

  python3 merge_shards.py --out RUN_FOLDER --mode checker --tag JOBTAG

Reads <RUN_FOLDER>/<mode>/shards/summary_<tag>_shard<K>of<N>_<time>.json (written by vlm_client.py
--shard K/N --summary-tag <tag>), checks that the shards 0..N-1 are all there, that they ran with the same
settings (prompt version, model, sampling, extra body, input options, max tokens, response format) and that
their figure lists are disjoint and cover the selection, then writes <RUN_FOLDER>/<mode>/run_summary_<time>.json
with the same keys as an unsharded client run plus "merged_from", "n_shards", "n_valid_in_folder" and
"missing_ids" (figures of the selection without a valid answer for these settings in the folder).

Exit codes: 0 merged and every figure of the selection has a valid answer; 1 merged, some figures without a
valid answer (invalid or error answers, or interrupted); 2 not merged (missing or inconsistent shards).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_client  # noqa: E402

SAME_KEYS = ("mode", "prompt_version", "kit_version", "model", "max_tokens", "sampling", "extra_body", "max_side",
             "input_options", "response_format_final", "n_selection")


def load_shards(sdir: Path, tag: str) -> Dict[int, Dict[str, Any]]:
    """Newest summary per shard index for this tag; raises ValueError on mixed N."""
    pat = re.compile(r"summary_" + re.escape(tag) + r"_shard(\d+)of(\d+)_(\d{8}T\d{6})\.json$")
    found: Dict[int, Dict[str, Any]] = {}
    ns = set()
    for p in sorted(sdir.glob(f"summary_{tag}_shard*.json")):
        m = pat.match(p.name)
        if not m:
            continue
        k, n = int(m.group(1)), int(m.group(2))
        ns.add(n)
        s = json.loads(p.read_text(encoding="utf-8"))
        s["_file"] = p.name
        found[k] = s  # sorted by name: the newest per K wins
    if len(ns) > 1:
        raise ValueError(f"shard summaries with tag {tag!r} have different N: {sorted(ns)}")
    return found


def merge(out: Path, mode: str, tag: str) -> Dict[str, Any]:
    mdir = out / mode
    shards = load_shards(mdir / "shards", tag)
    if not shards:
        raise ValueError(f"no shard summaries with tag {tag!r} in {mdir / 'shards'}")
    n = next(iter(shards.values()))["shard"]["n"]
    missing = [k for k in range(n) if k not in shards]
    if missing:
        raise ValueError(f"shards {missing} of {n} have no summary with tag {tag!r} (process failed or was interrupted)")
    first = shards[0]
    for k, s in shards.items():
        for key in SAME_KEYS:
            if s.get(key) != first.get(key):
                raise ValueError(f"shard {k} differs from shard 0 in {key}: {s.get(key)!r} vs {first.get(key)!r}")
    seen: Dict[str, int] = {}
    for k, s in sorted(shards.items()):
        for fid in s["shard_ids"]:
            if fid in seen:
                raise ValueError(f"figure {fid} is in shard {seen[fid]} and shard {k}")
            seen[fid] = k
    if len(seen) != first["n_selection"]:
        raise ValueError(f"the shards cover {len(seen)} figures, the selection has {first['n_selection']}")
    counts: Dict[str, int] = {}
    for s in shards.values():
        for c, v in (s.get("counts") or {}).items():
            counts[c] = counts.get(c, 0) + v
    valid = [fid for fid in sorted(seen) if vlm_client.already_done(mdir / f"{fid}.json", first["prompt_version"], first["model"],
                                                                    first["sampling"], first["extra_body"], first["input_options"])]
    events: List[str] = []
    for k in sorted(shards):
        events += [f"shard {k}/{n}: {e}" for e in shards[k].get("response_format_events") or []]
    summary = {key: first.get(key) for key in ("mode", "prompt_version", "kit_version", "model")}
    summary.update({
        "n_figures": len(seen), "counts": counts, "wall_s": max(s.get("wall_s") or 0 for s in shards.values()),
        "max_tokens": first["max_tokens"], "sampling": first["sampling"], "extra_body": first["extra_body"],
        "max_side": first["max_side"], "input_options": first["input_options"],
        "response_format_final": first["response_format_final"], "response_format_events": events,
        "finished": max(s.get("finished") or "" for s in shards.values()),
        "merged_from": [shards[k]["_file"] for k in sorted(shards)], "n_shards": n, "summary_tag": tag,
        "n_valid_in_folder": len(valid), "missing_ids": sorted(set(seen) - set(valid)),
    })
    name = f"run_summary_{time.strftime('%Y%m%dT%H%M%S')}.json"
    (mdir / name).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    summary["_file"] = name
    return summary


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="run folder (the client's --out)")
    ap.add_argument("--mode", required=True, choices=vlm_client.MODES)
    ap.add_argument("--tag", required=True, help="the --summary-tag the shards ran with")
    a = ap.parse_args(argv)
    try:
        s = merge(a.out, a.mode, a.tag)
    except (ValueError, OSError, KeyError) as exc:
        print(f"[merge_shards] NOT MERGED: {exc}", file=sys.stderr)
        return 2
    brief = {k: s[k] for k in ("_file", "mode", "n_figures", "counts", "n_shards", "n_valid_in_folder", "wall_s", "response_format_final")}
    brief["n_missing"] = len(s["missing_ids"])
    print(json.dumps(brief))
    return 0 if not s["missing_ids"] else 1


if __name__ == "__main__":
    sys.exit(main())
