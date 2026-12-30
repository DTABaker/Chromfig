#!/usr/bin/env python3
"""Model-neutral client for the VLM pilot: reader and checker modes over a figure bundle.

Python 3.9+, standard library only. Talks to an OpenAI-compatible server
(POST <base_url>/chat/completions) with images as base64 data URLs. One request per
figure (plus at most one repair request when the answer does not validate). Writes one
JSON file per figure to <out>/<mode>/<figure id>.json.

By default only loopback servers (127.0.0.0/8, ::1, localhost) are accepted, and
HTTP(S) proxy variables are ignored, so that no figure can leave the machine by accident.

Example:
  python3 vlm_client.py --mode reader --bundle bundle --out results \
      --base-url http://127.0.0.1:8000/v1 --model my-model --max-side 1536
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KIT_VERSION = "1.0"
HERE = Path(__file__).resolve().parent
PROMPT_DIR = HERE / "prompts"
MODES = ("reader", "checker")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def load_prompt(mode: str, prompt_dir: Path = PROMPT_DIR) -> Dict[str, Any]:
    """System text, user template, schema and a version hash over all three."""
    text = (prompt_dir / f"{mode}_prompt.txt").read_text(encoding="utf-8")
    m = re.match(r"=== SYSTEM ===\n(.*?)\n=== USER ===\n(.*)\Z", text, re.S)
    if not m:
        raise ValueError(f"{mode}_prompt.txt must contain '=== SYSTEM ===' then '=== USER ===' sections")
    schema_text = (prompt_dir / f"{mode}_schema.json").read_text(encoding="utf-8")
    schema = json.loads(schema_text)
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256((m.group(1) + "\x00" + m.group(2) + "\x00" + canonical).encode("utf-8")).hexdigest()
    return {"system": m.group(1).strip(), "user": m.group(2).strip(), "schema": schema, "version": f"{mode}-{digest[:12]}"}


def inline_refs(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Schema with every local $ref replaced by its definition (some servers reject $ref)."""
    defs = schema.get("definitions", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return walk(copy.deepcopy(defs[name]))
            return {k: walk(v) for k, v in node.items() if k not in ("definitions", "$schema")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


# ---------------------------------------------------------------------------
# Minimal JSON-schema validator (the subset used by the kit's schemas)
# ---------------------------------------------------------------------------

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    # json.loads accepts NaN/Infinity, which pass every minimum/maximum test: reject them here.
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(value: Any, schema: Dict[str, Any], root: Optional[Dict[str, Any]] = None, path: str = "$") -> List[str]:
    """List of error messages; empty when ``value`` conforms."""
    root = root if root is not None else schema
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        return validate(value, root["definitions"][name], root, path)
    if "anyOf" in schema:
        branches = [validate(value, s, root, path) for s in schema["anyOf"]]
        if any(not b for b in branches):
            return []
        return [min(branches, key=len)[0]] if branches else []
    errors: List[str] = []
    types = schema.get("type")
    if types is not None:
        names = types if isinstance(types, list) else [types]
        if not any(_TYPES[n](value) for n in names):
            return [f"{path}: expected {'/'.join(names)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field '{key}'")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errors.append(f"{path}: unexpected field '{key}'")
        for key, sub in props.items():
            if key in value:
                errors.extend(validate(value[key], sub, root, f"{path}.{key}"))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate(item, schema["items"], root, f"{path}[{i}]"))
    return errors


def consistency_warnings(mode: str, data: Any) -> List[str]:
    """Checks a schema cannot express; they trigger the one repair request."""
    out: List[str] = []
    if mode == "reader" and isinstance(data, dict):
        for i, p in enumerate(data.get("panels") or []):
            if isinstance(p, dict) and isinstance(p.get("series"), list) and p.get("n_series") != len(p["series"]):
                out.append(f"$.panels[{i}]: n_series is {p.get('n_series')} but series has {len(p['series'])} entries")
            box = p.get("box") if isinstance(p, dict) else None
            if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                if box[0] > box[2] or box[1] > box[3]:
                    out.append(f"$.panels[{i}].box: left must not exceed right and top must not exceed bottom")
    return out


def extract_json(text: str) -> Tuple[Optional[Any], Optional[str]]:
    """Parse the first JSON object in a model answer (fences and <think> blocks removed)."""
    if text is None:
        return None, "empty answer"
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t), None
    except ValueError:
        pass
    start = t.find("{")
    if start < 0:
        return None, "no JSON object found in the answer"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1]), None
                except ValueError as exc:
                    return None, f"invalid JSON: {exc}"
    return None, "unterminated JSON object (answer cut off? raise --max-tokens)"


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def check_loopback(base_url: str, allow_remote: bool) -> None:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SystemExit(f"base URL must be http(s)://host:port/...: {base_url!r}")
    host = parsed.hostname
    if allow_remote:
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    if host == "localhost":
        # Accept the name only if every address it resolves to is loopback (an odd hosts file
        # could map it elsewhere).
        try:
            addrs = {ai[4][0].split("%")[0] for ai in socket.getaddrinfo(host, parsed.port or 80, proto=socket.IPPROTO_TCP)}
        except OSError as exc:
            raise SystemExit(f"cannot resolve {host!r}: {exc}")
        if addrs and all(ipaddress.ip_address(a).is_loopback for a in addrs):
            return
        raise SystemExit(f"refusing {base_url!r}: 'localhost' resolves to non-loopback addresses {sorted(addrs)}")
    raise SystemExit(f"refusing non-loopback base URL {base_url!r}; figures must not leave this machine. Use --allow-remote to override.")


class HTTPFailure(Exception):
    def __init__(self, status: Optional[int], body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status, self.body = status, body


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: a 30x could point the client at a non-loopback host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None  # urllib then raises HTTPError with the 30x status


# never route through a proxy, never follow a redirect
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def post_json(url: str, payload: Dict[str, Any], timeout: float, api_key: Optional[str]) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace") if exc.fp else ""
        exc.close()
        raise HTTPFailure(exc.code, body) from None
    except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError) as exc:
        raise HTTPFailure(None, f"{type(exc).__name__}: {exc}") from None
    except ValueError as exc:
        raise HTTPFailure(None, f"response is not JSON: {exc}") from None


def response_format_for(kind: str, schema: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    if kind == "json_schema":
        return {"type": "json_schema", "json_schema": {"name": name, "schema": inline_refs(schema), "strict": True}}
    if kind == "json_object":
        return {"type": "json_object"}
    return None


_FALLBACK = {"json_schema": "json_object", "json_object": "none"}

# Request-body keys the client sets itself; --extra-body may not override them, so that what is
# recorded in every answer file is what was sent.
RESERVED_BODY_KEYS = ("model", "messages", "response_format", "max_tokens", "max_completion_tokens", "temperature",
                      "top_p", "top_k", "presence_penalty", "seed", "stream", "n")


def parse_extra_body(text: Optional[str]) -> Dict[str, Any]:
    """--extra-body: a JSON object, or @file holding one. Merged into every request body."""
    if not text:
        return {}
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
    except ValueError as exc:
        raise SystemExit(f"--extra-body is not valid JSON: {exc}")
    if not isinstance(obj, dict):
        raise SystemExit("--extra-body must be a JSON object, e.g. '{\"chat_template_kwargs\": {\"enable_thinking\": false}}'")
    clash = sorted(k for k in obj if k in RESERVED_BODY_KEYS)
    if clash:
        raise SystemExit(f"--extra-body must not set {clash}; use the client's own options for these")
    return obj


def merge_body(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive merge: nested objects are merged, other values from ``extra`` are added."""
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_body(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def sampling_of(args: argparse.Namespace) -> Dict[str, Any]:
    """The sampling settings sent with every request (None = not sent, server default)."""
    return {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
            "presence_penalty": args.presence_penalty, "seed": args.seed}


def max_tokens_of(args: argparse.Namespace, mode: str) -> int:
    if args.max_tokens is not None:  # legacy option: one value for both modes
        return args.max_tokens
    return args.reader_max_tokens if mode == "reader" else args.checker_max_tokens


PROBE_MESSAGES = [
    {"role": "system", "content": "You answer with one JSON object and nothing else."},
    {"role": "user", "content": "This is a connection test without an image. Return the smallest JSON object that fits the required format."},
]


class ProbeFailed(Exception):
    pass


class Session:
    """Server settings for one run. The response format is fixed once, at start-up, by probe_format();
    an error on one figure never changes it."""

    def __init__(self, args: argparse.Namespace, mode: str = "reader"):
        self.args = args
        self.mode = mode
        self.url = args.base_url.rstrip("/") + "/chat/completions"
        self.format_kind = args.response_format
        self.format_events: List[str] = []
        self.extra_body = parse_extra_body(getattr(args, "extra_body", None))
        self.sampling = sampling_of(args)
        self.max_tokens = max_tokens_of(args, mode)

    def payload(self, messages: List[Dict[str, Any]], schema: Dict[str, Any], name: str, kind: str, max_tokens: int) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": self.args.model, "messages": messages, "max_tokens": max_tokens}
        for k, v in self.sampling.items():
            if v is not None:
                body[k] = v
        rf = response_format_for(kind, schema, name)
        if rf is not None:
            body["response_format"] = rf
        return merge_body(body, self.extra_body)

    def _post_with_retries(self, body: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        a = self.args
        attempt = 0
        while True:
            t0 = time.monotonic()
            try:
                return post_json(self.url, body, a.timeout, a.api_key), time.monotonic() - t0
            except HTTPFailure as err:
                retryable = err.status is None or err.status == 429 or err.status >= 500
                if not retryable or attempt >= a.retries:
                    raise
                delay = a.backoff * (2 ** attempt)
                print(f"[client] {err}; retry {attempt + 1}/{a.retries} in {delay:.1f} s", file=sys.stderr)
                time.sleep(delay)
                attempt += 1

    def probe_format(self, schema: Dict[str, Any], name: str) -> str:
        """Decide the response format once: a tiny text-only request with the run's real schema,
        sampling and extra body. A 4xx answer moves one step down json_schema -> json_object -> none;
        any other failure (after retries) stops the run, because the server is not usable."""
        kind = self.format_kind
        while True:
            body = self.payload(PROBE_MESSAGES, schema, name, kind, self.args.probe_max_tokens)
            try:
                resp, latency = self._post_with_retries(body)
            except HTTPFailure as err:
                if err.status is not None and 400 <= err.status < 500 and err.status not in (408, 429):
                    self.format_events.append(f"probe: {kind} rejected (HTTP {err.status}: {(err.body or '')[:200]})")
                    if kind in _FALLBACK:
                        new = _FALLBACK[kind]
                        print(f"[client] start-up probe: server rejected response_format={kind}; using {new}", file=sys.stderr)
                        kind = new
                        continue
                    raise ProbeFailed(f"the server rejects even a plain text request (HTTP {err.status}): {(err.body or '')[:300]}. "
                                      "Check --model and --extra-body.")
                raise ProbeFailed(f"start-up probe failed: {err}")
            usage = resp.get("usage") if isinstance(resp, dict) else None
            self.format_events.append(f"probe: {kind} accepted ({latency:.2f} s, usage {usage})")
            self.format_kind = kind
            return kind

    def chat(self, messages: List[Dict[str, Any]], schema: Dict[str, Any], name: str) -> Tuple[Dict[str, Any], float, str]:
        """One completion with retries on connection errors, 429 and 5xx; returns (response, latency in s, format used)."""
        body = self.payload(messages, schema, name, self.format_kind, self.max_tokens)
        resp, latency = self._post_with_retries(body)
        return resp, latency, self.format_kind


# ---------------------------------------------------------------------------
# Bundle and messages
# ---------------------------------------------------------------------------


def pick_image(bundle: Path, fid: str, info: Dict[str, Any], max_side: Optional[int]) -> Dict[str, Any]:
    """The original image, or the largest pre-scaled variant whose long side is <= max_side."""
    chosen = {"file": info["file"], "width": info["width"], "height": info["height"], "sha256": info["sha256"]}
    if max_side and max(info["width"], info["height"]) > max_side:
        fitting = [v for v in info.get("variants", []) if v["long_side"] <= max_side]
        pool = fitting or sorted(info.get("variants", []), key=lambda v: v["long_side"])[:1]
        if pool:
            v = max(pool, key=lambda v: v["long_side"]) if fitting else pool[0]
            chosen = {"file": v["file"], "width": v["width"], "height": v["height"], "sha256": v["sha256"]}
    path = bundle / "figures" / fid / chosen["file"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != chosen["sha256"]:
        raise ValueError(f"hash mismatch for {path}; bundle damaged")
    chosen["data_url"] = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    return chosen


FLAGS_NOTE_WITH = "The flags are the pipeline's own warnings; many are harmless. Judge from the image, not from a flag alone."
FLAGS_NOTE_WITHOUT = "The pipeline's warning flags are left out of this summary on purpose. Judge from the image."
_FLAG_LINE = re.compile(r"^(?:\s+flags: |figure flags: )")


def strip_flag_lines(summary: str) -> str:
    """The summary without its flag lines ('  flags: ...' per panel and 'figure flags: ...'), for the
    --summary-without-flags ablation. Status, status reason and everything else stay."""
    return "".join(line for line in summary.splitlines(keepends=True) if not _FLAG_LINE.match(line))


def build_messages(mode: str, prompt: Dict[str, Any], fig: Dict[str, Any], bundle: Path, args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    label = fig.get("printed_label") or "unnumbered figure"
    images: List[Dict[str, Any]] = []
    if mode == "reader":
        text = prompt["user"].replace("<<LABEL>>", label)
        if args.reader_caption and fig.get("caption"):
            text += "\nCaption, for context only (read the image, not the caption): " + fig["caption"][:args.caption_chars]
        images.append(pick_image(bundle, fig["id"], fig["crop"], args.max_side))
    else:
        summary = (bundle / "figures" / fig["id"] / "summary.txt").read_text(encoding="utf-8")
        without_flags = bool(getattr(args, "summary_without_flags", False))
        if without_flags:
            summary = strip_flag_lines(summary)
        if fig.get("overlay"):
            if args.checker_with_crop:
                note = ("Two images come before this text, in this order: image 1 is the plain figure crop from the paper with nothing drawn on it; "
                        "image 2 is the same figure with the OVERLAY of the digitization drawn on it.")
                images.append(pick_image(bundle, fig["id"], fig["crop"], args.max_side))
            else:
                note = "The image is an OVERLAY: a figure from a polymer chromatography paper with its digitization drawn on top."
            images.append(pick_image(bundle, fig["id"], fig["overlay"], args.max_side))
        else:
            note = ("No overlay exists because nothing was digitized. The image is the original figure. "
                    "Set contains_plot_data; if it contains plot data, add a panel with panel_id \"unexported\" "
                    "and use verdict wrong; otherwise use verdict ok.")
            images.append(pick_image(bundle, fig["id"], fig["crop"], args.max_side))
        caption = (fig.get("caption") or "none")[:args.caption_chars]
        text = (prompt["user"].replace("<<IMAGE_NOTE>>", note).replace("<<LABEL>>", label).replace("<<SUMMARY>>", summary)
                .replace("<<CAPTION>>", caption).replace("<<FLAGS_NOTE>>", FLAGS_NOTE_WITHOUT if without_flags else FLAGS_NOTE_WITH))
    content: List[Dict[str, Any]] = [{"type": "image_url", "image_url": {"url": im["data_url"]}} for im in images]
    content.append({"type": "text", "text": text})
    messages = [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": content}]
    meta = [{k: v for k, v in im.items() if k != "data_url"} for im in images]
    return messages, meta


def _answer_text(resp: Dict[str, Any]) -> str:
    try:
        msg = resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return ""
    content = msg.get("content")
    if isinstance(content, list):  # some servers return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def run_figure(session: Session, mode: str, prompt: Dict[str, Any], fig: Dict[str, Any], bundle: Path) -> Dict[str, Any]:
    args = session.args
    messages, image_meta = build_messages(mode, prompt, fig, bundle, args)
    record: Dict[str, Any] = {
        "id": fig["id"], "mode": mode, "paper": fig.get("paper"), "figure_key": fig.get("figure_key"),
        "prompt_version": prompt["version"], "kit_version": KIT_VERSION,
        "request": {
            "base_url": args.base_url, "model": args.model, "max_tokens": session.max_tokens,
            "sampling": dict(session.sampling), "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
            "extra_body": session.extra_body, "response_format_requested": args.response_format,
            "response_format_used": session.format_kind, "response_format_probe": list(session.format_events),
            "max_side": args.max_side, "images": image_meta, "reader_caption": args.reader_caption,
            "checker_with_crop": args.checker_with_crop,
            "summary_without_flags": bool(getattr(args, "summary_without_flags", False)) if mode == "checker" else None,
        },
        "attempts": [], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    parsed: Any = None
    first_schema_valid: Any = None
    for round_ in range(2):  # the answer, then at most one repair request
        try:
            resp, latency, fmt = session.chat(messages, prompt["schema"], f"{mode}_answer")
        except HTTPFailure as err:
            record["attempts"].append({"error": str(err), "status": err.status})
            if round_ == 0:
                record["status"] = "error"
            else:  # the repair request failed: keep the first answer for what it is
                record["status"] = "ok_with_warnings" if not record["attempts"][0]["validation_errors"] else "invalid"
            break
        text = _answer_text(resp)
        parsed, perr = extract_json(text)
        errors = [perr] if perr else validate(parsed, prompt["schema"])
        warnings = consistency_warnings(mode, parsed) if not errors else []
        finish = (resp.get("choices") or [{}])[0].get("finish_reason")
        if not errors and finish == "length":
            warnings.append("finish_reason is 'length': the answer may be cut off (raise --max-tokens)")
        if not errors and first_schema_valid is None:
            first_schema_valid = parsed
        record["attempts"].append({
            "raw_text": text, "usage": resp.get("usage"), "latency_s": round(latency, 3), "response_format_used": fmt,
            "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"), "server_model": resp.get("model"),
            "response_id": resp.get("id"), "validation_errors": errors[:50], "consistency_warnings": warnings,
        })
        if not errors and not warnings:
            record["status"] = "ok"
            break
        if round_ == 0:
            problems = (errors or warnings)[:20]
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Your answer does not follow the required format:\n- " + "\n- ".join(problems)
                 + "\nReturn the complete corrected JSON object only."},
            ]
            continue
        if errors and first_schema_valid is not None:
            # the repair broke an answer that was schema-valid (only warnings): keep the first one
            parsed, record["status"] = first_schema_valid, "ok_with_warnings"
        else:
            record["status"] = "ok_with_warnings" if not errors else "invalid"
    if record.get("status") == "ok_with_warnings" and parsed is None:
        parsed = first_schema_valid  # repair request failed with HTTP: keep the warning-only first answer
    record["parsed"] = parsed if record.get("status") in ("ok", "ok_with_warnings") else None
    record["parsed_unvalidated"] = parsed if record.get("status") == "invalid" else None
    ok = [a for a in record["attempts"] if "latency_s" in a]
    record["latency_s_total"] = round(sum(a["latency_s"] for a in ok), 3)
    record["usage_total"] = _sum_usage([a.get("usage") for a in ok])
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return record


def _sum_usage(usages: List[Optional[Dict[str, Any]]]) -> Dict[str, int]:
    total: Dict[str, int] = {}
    for u in usages:
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(u, dict) and isinstance(u.get(k), int):
                total[k] = total.get(k, 0) + u[k]
    return total


def already_done(path: Path, version: str, model: Optional[str] = None, sampling: Optional[Dict[str, Any]] = None,
                 extra_body: Optional[Dict[str, Any]] = None, inputs: Optional[Dict[str, Any]] = None) -> bool:
    """A valid answer exists for this prompt version (and, when given, from the same model name,
    the same sampling settings, the same extra request body and the same input options ``inputs``,
    e.g. {"summary_without_flags": True, "checker_with_crop": True}; an option missing from an older
    answer file counts as False)."""
    if not path.is_file():
        return False
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    req = rec.get("request") or {}
    if model is not None and req.get("model") != model:
        return False
    if sampling is not None and req.get("sampling") != sampling:
        return False
    if extra_body is not None and (req.get("extra_body") or {}) != extra_body:
        return False
    for k, v in (inputs or {}).items():
        if bool(req.get(k) or False) != bool(v):
            return False
    return rec.get("prompt_version") == version and rec.get("status") in ("ok", "ok_with_warnings")


def parse_shard(text: Optional[str]) -> Optional[Tuple[int, int]]:
    """'K/N' -> (K, N) with 0 <= K < N; None when not given."""
    if text is None:
        return None
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", text)
    if not m:
        raise ValueError(f"--shard must be K/N (e.g. 0/4), got {text!r}")
    k, n = int(m.group(1)), int(m.group(2))
    if n < 1 or not 0 <= k < n:
        raise ValueError(f"--shard K/N needs N >= 1 and 0 <= K < N, got {text!r}")
    return k, n


def select_figures(figures: List[Dict[str, Any]], ids: Optional[List[str]], limit: Optional[int],
                   shard: Optional[Tuple[int, int]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The figures this process handles, and the ids of the whole selection (all shards).

    Selection: --ids filter, then --limit (manifest order, as before), then the selection is sorted by
    figure id and shard K/N keeps the figures whose position in that sorted list is K modulo N. The N
    shards of one selection are therefore disjoint and together cover it exactly once."""
    if ids:
        wanted = set(ids)
        figures = [f for f in figures if f["id"] in wanted]
    if limit is not None:
        figures = figures[:limit]
    selection = sorted(f["id"] for f in figures)
    if shard is None:
        return figures, selection
    k, n = shard
    by_id = {f["id"]: f for f in figures}
    return [by_id[fid] for pos, fid in enumerate(selection) if pos % n == k], selection


def input_options(args: argparse.Namespace) -> Dict[str, Any]:
    """Options that change what the model is shown; part of the resume key (checker only: the reader ignores them)."""
    if args.mode != "checker":
        return {}
    return {"checker_with_crop": bool(args.checker_with_crop), "summary_without_flags": bool(args.summary_without_flags)}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="answers go to <out>/<mode>/<figure id>.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("VLM_API_KEY"), help="sent as Bearer token if given (default $VLM_API_KEY)")
    ap.add_argument("--reader-max-tokens", type=int, default=8192, help="max_tokens of reader requests")
    ap.add_argument("--checker-max-tokens", type=int, default=8192, help="max_tokens of checker requests")
    ap.add_argument("--max-tokens", type=int, default=None, help="one max_tokens for both modes (overrides the two above)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None, help="not sent when omitted")
    ap.add_argument("--top-k", type=int, default=None, help="not sent when omitted (a vLLM extension of the OpenAI API)")
    ap.add_argument("--presence-penalty", type=float, default=None, help="not sent when omitted")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--extra-body", default=None,
                    help="JSON object (or @file) merged into every request body, e.g. "
                         "'{\"chat_template_kwargs\": {\"enable_thinking\": false}}'")
    ap.add_argument("--response-format", choices=("json_schema", "json_object", "none"), default="json_schema",
                    help="constrained output; a text-only probe at start-up steps down json_schema -> json_object -> none "
                         "if the server rejects it; the choice then holds for the whole run")
    ap.add_argument("--no-format-probe", action="store_true", help="skip the start-up probe and use --response-format as given")
    ap.add_argument("--probe-max-tokens", type=int, default=64)
    ap.add_argument("--max-side", type=int, default=None, help="use a pre-scaled image whose long side is at most this (1024, 1536, 2048)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    ap.add_argument("--retries", type=int, default=3, help="retries on connection errors, 429 and 5xx")
    ap.add_argument("--backoff", type=float, default=5.0, help="first retry delay in s, doubled each time")
    ap.add_argument("--limit", type=int, default=None, help="at most this many figures (after --ids)")
    ap.add_argument("--ids", nargs="*", default=None, help="only these figure ids")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="handle only the figures whose position in the sorted id list of the selection is K modulo N, so that "
                         "N client processes can share one run folder; not part of the resume key. A sharded process writes "
                         "its summary to <out>/<mode>/shards/ (merge_shards.py makes the run summary) and its log to "
                         "run_log.shard<K>of<N>.jsonl")
    ap.add_argument("--summary-tag", default=None,
                    help="label of this invocation in the shard summary name (e.g. the job id), used by merge_shards.py --tag")
    ap.add_argument("--no-resume", action="store_true", help="redo figures that already have a valid answer for this prompt version")
    ap.add_argument("--allow-remote", action="store_true", help="permit a non-loopback base URL")
    ap.add_argument("--reader-caption", action="store_true", help="append the caption to the reader prompt")
    ap.add_argument("--checker-with-crop", action="store_true",
                    help="checker: send the plain figure crop (image 1) before the overlay (image 2); the default in job_template.slurm")
    ap.add_argument("--summary-without-flags", action="store_true",
                    help="checker ablation: remove the pipeline's flag lines from the summary when the request is built "
                         "(recorded in every answer and the run summary; part of the resume key)")
    ap.add_argument("--caption-chars", type=int, default=800)
    ap.add_argument("--prompt-dir", type=Path, default=PROMPT_DIR)
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    check_loopback(args.base_url, args.allow_remote)
    try:
        shard = parse_shard(args.shard)
    except ValueError as exc:
        print(f"[client] {exc}", file=sys.stderr)
        return 2
    if args.summary_tag is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", args.summary_tag):
        print("[client] --summary-tag may contain only letters, digits, '_', '.', '-'", file=sys.stderr)
        return 2
    prompt = load_prompt(args.mode, args.prompt_dir)
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    figures, selection = select_figures(manifest["figures"], args.ids, args.limit, shard)
    shard_label = f"shard{shard[0]}of{shard[1]}" if shard else ""
    out_dir = args.out / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    session = Session(args, args.mode)
    inputs = input_options(args)
    counts: Dict[str, int] = {}
    t0 = time.monotonic()
    todo = [f for f in figures if args.no_resume or not already_done(out_dir / f"{f['id']}.json", prompt["version"], args.model,
                                                                       session.sampling, session.extra_body, inputs)]
    if todo and not args.no_format_probe:
        try:
            session.probe_format(prompt["schema"], f"{args.mode}_answer")
        except ProbeFailed as exc:
            print(f"[client] {exc}", file=sys.stderr)
            (out_dir / f"run_summary_probe_failed_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(
                json.dumps({"error": str(exc), "events": session.format_events}, indent=1), encoding="utf-8")
            return 5
    elif args.no_format_probe:
        session.format_events.append(f"probe skipped (--no-format-probe); using {session.format_kind}")
    # one log per shard: several processes never append to the same file
    log = (out_dir / (f"run_log.{shard_label}.jsonl" if shard else "run_log.jsonl")).open("a", encoding="utf-8")
    try:
        for i, fig in enumerate(figures):
            path = out_dir / f"{fig['id']}.json"
            if not args.no_resume and already_done(path, prompt["version"], args.model, session.sampling, session.extra_body, inputs):
                counts["skipped"] = counts.get("skipped", 0) + 1
                continue
            rec = run_figure(session, args.mode, prompt, fig, args.bundle)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            log.write(json.dumps({"id": fig["id"], "status": rec["status"], "latency_s": rec["latency_s_total"], "usage": rec["usage_total"],
                                  "n_attempts": len(rec["attempts"]), "shard": args.shard}) + "\n")
            log.flush()
            print(f"[{args.mode}{' ' + args.shard if shard else ''}] {i + 1}/{len(figures)} {fig['id']}: {rec['status']} ({rec['latency_s_total']} s)", flush=True)
    finally:
        log.close()
    summary = {
        "mode": args.mode, "prompt_version": prompt["version"], "kit_version": KIT_VERSION, "model": args.model,
        "n_figures": len(figures), "counts": counts, "wall_s": round(time.monotonic() - t0, 1),
        "max_tokens": session.max_tokens, "sampling": session.sampling, "extra_body": session.extra_body,
        "max_side": args.max_side, "input_options": inputs,
        "response_format_final": session.format_kind, "response_format_events": session.format_events,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if shard:
        # Not a run_summary_*.json: the scoring takes the newest run summary as the run's settings, and a shard
        # covers only part of the figures. merge_shards.py combines the N shard summaries into the run summary.
        summary.update({"shard": {"k": shard[0], "n": shard[1]}, "summary_tag": args.summary_tag,
                        "n_selection": len(selection), "shard_ids": [f["id"] for f in figures]})
        sdir = out_dir / "shards"
        sdir.mkdir(exist_ok=True)
        tag = args.summary_tag or "untagged"
        (sdir / f"summary_{tag}_{shard_label}_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    else:
        (out_dir / f"run_summary_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return 0 if counts.get("error", 0) == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
