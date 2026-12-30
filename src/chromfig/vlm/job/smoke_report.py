#!/usr/bin/env python3
"""Stage 1 ("smoke") check and timing file of the multi-stage cluster job.

Python 3.9+, standard library only.

  python3 smoke_report.py --smoke RUN_FOLDER --ids ID ... --dev-bundle B --controls-bundle C --shards 4 [--card RUN_FOLDER]

Checks (any failure -> exit 1, with one line per problem on stderr and in smoke_check.json):
  * every smoke figure has a reader and a checker answer with status ok or ok_with_warnings (invalid, error or
    missing answers fail the smoke test);
  * the response format of both runs is json_schema (the server accepted the constrained format; a step-down to
    json_object or plain text fails unless --allow-format-stepdown);
  * the extra body that switches thinking off was sent, and no answer text contains a <think> block;
  * the sampling recorded in the answers is the deterministic preset (temperature 0).
Optional --card: a one-figure reader run with the model card's sampling values. Its failure does not fail the
smoke test; it writes card_preset_failed.txt so that the stage runner skips the card-sampling stage.

Writes into the smoke folder: smoke_check.json and timing.json / timing.txt (seconds and output tokens per
request, prompt tokens of one-image and two-image requests, output tokens per second, and an estimate of the
duration of each later stage).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

OK = ("ok", "ok_with_warnings")


def load(folder: Path, mode: str, fid: str) -> Optional[Dict[str, Any]]:
    p = folder / mode / f"{fid}.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def newest_summary(folder: Path, mode: str) -> Optional[Dict[str, Any]]:
    paths = sorted(p for p in (folder / mode).glob("run_summary_*.json") if not p.name.startswith("run_summary_probe_failed"))
    return json.loads(paths[-1].read_text(encoding="utf-8")) if paths else None


def thinking_off(extra_body: Any) -> bool:
    return isinstance(extra_body, dict) and (extra_body.get("chat_template_kwargs") or {}).get("enable_thinking") is False


def check_answers(folder: Path, ids: List[str], modes: List[str], allow_stepdown: bool,
                  want_temperature: Optional[float]) -> List[str]:
    problems = []
    for mode in modes:
        s = newest_summary(folder, mode)
        if s is None:
            problems.append(f"{mode}: no run summary (the client did not finish; see the client log)")
        elif s.get("response_format_final") != "json_schema" and not allow_stepdown:
            problems.append(f"{mode}: the server did not accept response_format json_schema (used {s.get('response_format_final')}; "
                            f"probe events {s.get('response_format_events')})")
        for fid in ids:
            r = load(folder, mode, fid)
            if r is None:
                problems.append(f"{mode} {fid}: no answer file")
                continue
            if r.get("status") not in OK:
                errs = [a.get("error") or a.get("validation_errors") for a in r.get("attempts") or []]
                problems.append(f"{mode} {fid}: answer status {r.get('status')} ({str(errs)[:300]})")
            req = r.get("request") or {}
            if not thinking_off(req.get("extra_body")):
                problems.append(f"{mode} {fid}: the thinking switch was not sent (extra_body {req.get('extra_body')})")
            if want_temperature is not None and (req.get("sampling") or {}).get("temperature") != want_temperature:
                problems.append(f"{mode} {fid}: sampling {req.get('sampling')} is not temperature {want_temperature}")
            for a in r.get("attempts") or []:
                if "<think" in (a.get("raw_text") or ""):
                    problems.append(f"{mode} {fid}: answer text contains a <think> block (thinking is not off)")
                    break
    return problems


def per_request(folder: Path, ids: List[str], modes: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for mode in modes:
        for fid in ids:
            r = load(folder, mode, fid)
            if r is None:
                continue
            for i, a in enumerate(r.get("attempts") or []):
                if "latency_s" not in a:
                    continue
                u = a.get("usage") or {}
                lat, out = a.get("latency_s"), u.get("completion_tokens")
                rows.append({"mode": mode, "id": fid, "attempt": i, "repair": i > 0, "n_images": len((r.get("request") or {}).get("images") or []),
                             "seconds": lat, "prompt_tokens": u.get("prompt_tokens"), "output_tokens": out,
                             "output_tokens_per_s": round(out / lat, 2) if isinstance(out, int) and lat else None,
                             "finish_reason": a.get("finish_reason")})
    return rows


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.mean(xs), 3) if xs else None


def timing(rows: List[Dict[str, Any]], sizes: Dict[str, Any], shards: int) -> Dict[str, Any]:
    first = [r for r in rows if not r["repair"]]
    sec = {m: _mean([r["seconds"] for r in first if r["mode"] == m]) for m in ("reader", "checker")}
    out = {
        "requests": rows,
        "mean_seconds_per_request": sec,
        "mean_output_tokens_per_request": {m: _mean([r["output_tokens"] for r in first if r["mode"] == m]) for m in ("reader", "checker")},
        "prompt_tokens_one_image_request": _mean([r["prompt_tokens"] for r in first if r["n_images"] == 1]),
        "prompt_tokens_two_image_request": _mean([r["prompt_tokens"] for r in first if r["n_images"] == 2]),
        "output_tokens_per_s_single_stream": _mean([r["output_tokens_per_s"] for r in first]),
        "stage_estimates": {},
        "estimate_note": ("serial_h = figures x mean seconds per request of the mode measured here, one request at a time "
                          "(5 figures; repairs and retries not included). ideal_parallel_h divides by the number of client "
                          f"shards ({shards}); the real speed-up of concurrent requests on this GPU is not measured by the smoke "
                          "stage and lies between the two. Card-sampling answers may be longer than temperature-0 ones."),
    }
    for stage, units in sizes.items():
        serial = 0.0
        known = True
        for u in units:
            s = sec.get(u["mode"])
            if s is None:
                known = False
                continue
            serial += u["n"] * s
        out["stage_estimates"][stage] = {"units": units, "serial_h": round(serial / 3600, 2) if known else None,
                                         "ideal_parallel_h": round(serial / 3600 / max(1, shards), 2) if known else None}
    return out


def stage_sizes(dev_bundle: Optional[Path], controls_bundle: Optional[Path]) -> Dict[str, List[Dict[str, Any]]]:
    """Figures per later stage and mode, from the bundle manifests (the stages of run_stages.sh)."""
    def n(b: Optional[Path]) -> Optional[int]:
        if b is None or not (b / "manifest.json").is_file():
            return None
        return len(json.loads((b / "manifest.json").read_text(encoding="utf-8"))["figures"])
    nd, nc = n(dev_bundle), n(controls_bundle)
    out: Dict[str, List[Dict[str, Any]]] = {}
    if nd is not None:
        out["s2_dev_t0"] = [{"mode": "reader", "n": nd}, {"mode": "checker", "n": nd}]
    if nc is not None:
        out["s3_controls_t0"] = [{"mode": "checker", "n": nc}]
    if nd is not None and nc is not None:
        out["s4_noflags"] = [{"mode": "checker", "n": nd}, {"mode": "checker", "n": nc}]
    if nd is not None:
        out["s5_dev_card"] = [{"mode": "reader", "n": nd}, {"mode": "checker", "n": nd}]
    return out


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", required=True, type=Path)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["reader", "checker"])
    ap.add_argument("--stage-sizes", type=Path, default=None, help='JSON {"stage": [{"mode": "reader", "n": 176}, ...]} (instead of the bundles)')
    ap.add_argument("--dev-bundle", type=Path, default=None)
    ap.add_argument("--controls-bundle", type=Path, default=None)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--card", type=Path, default=None, help="folder of the one-figure card-sampling reader run")
    ap.add_argument("--card-ids", nargs="*", default=None)
    ap.add_argument("--allow-format-stepdown", action="store_true")
    a = ap.parse_args(argv)
    problems = check_answers(a.smoke, a.ids, a.modes, a.allow_format_stepdown, 0.0)
    card_problems: List[str] = []
    if a.card is not None:
        card_problems = check_answers(a.card, a.card_ids or a.ids[:1], ["reader"], a.allow_format_stepdown, None)
        marker = a.smoke / "card_preset_failed.txt"
        if card_problems:
            marker.write_text("\n".join(card_problems) + "\n", encoding="utf-8")
        elif marker.exists():
            marker.unlink()
    sizes = json.loads(a.stage_sizes.read_text(encoding="utf-8")) if a.stage_sizes else stage_sizes(a.dev_bundle, a.controls_bundle)
    t = timing(per_request(a.smoke, a.ids, a.modes), sizes, a.shards)
    (a.smoke / "timing.json").write_text(json.dumps(t, indent=1), encoding="utf-8")
    lines = ["smoke stage timing (5 figures, one request at a time, temperature 0)"]
    for r in t["requests"]:
        lines.append(f"  {r['mode']:7s} {r['id'][:48]:48s} images {r['n_images']} {r['seconds']} s, prompt {r['prompt_tokens']} tok, "
                     f"output {r['output_tokens']} tok, {r['output_tokens_per_s']} tok/s, finish {r['finish_reason']}{' (repair)' if r['repair'] else ''}")
    lines.append(f"mean s/request {t['mean_seconds_per_request']}; mean output tokens {t['mean_output_tokens_per_request']}")
    lines.append(f"prompt tokens: one-image request {t['prompt_tokens_one_image_request']}, two-image request {t['prompt_tokens_two_image_request']}")
    lines.append(f"output tokens/s (single stream) {t['output_tokens_per_s_single_stream']}")
    for st, e in t["stage_estimates"].items():
        lines.append(f"  estimate {st}: serial {e['serial_h']} h, ideal with {a.shards} shards {e['ideal_parallel_h']} h")
    lines.append(t["estimate_note"])
    (a.smoke / "timing.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    check = {"passed": not problems, "problems": problems, "card_preset_ok": (not card_problems) if a.card is not None else None,
             "card_problems": card_problems}
    (a.smoke / "smoke_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    print("\n".join(lines))
    for p in problems:
        print(f"[smoke] PROBLEM: {p}", file=sys.stderr)
    for p in card_problems:
        print(f"[smoke] card preset problem (stage 5 will be skipped): {p}", file=sys.stderr)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
