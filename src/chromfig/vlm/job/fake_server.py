#!/usr/bin/env python3
"""Tiny OpenAI-compatible server for tests of the VLM pilot kit (standard library only).

GET  /v1/models            -> one model entry
POST /v1/chat/completions  -> a canned or rule-based answer

Canned answers: --answers <file.json> maps the sha256 of the (last) image in the request
to an answer object (a key "<image sha256>:<sha256 of the request's user text>" takes precedence,
for controls that share an image but differ in their text); {"reader": {...}, "checker": {...}} keyed per mode is also accepted.
Without a canned answer the server returns a minimal valid answer for the mode
(recognised from the system prompt).

Fault injection, to exercise the client's error paths:
  --reject-schema       answer 400 to response_format type json_schema
  --reject-json-object  answer 400 to response_format type json_object too
  --invalid-first       first answer per image is broken JSON, the repair request gets a valid one
  --schema-violation-first  first answer per image parses but violates the schema
  --fail-first N        the first N requests get HTTP 500
  --reject-image-once   the first request that carries an image gets HTTP 400 naming the schema
                        (an error on one figure; it must not change the client's response format)
  --reject-extra-key K  answer 400 to any request body containing the top-level key K
  --fence               wrap answers in ```json fences with chatter around them
  --think               prefix answers with a <think> block
  --delay S             sleep S seconds per request
  --request-log FILE    append one JSON line per POST (mode, image hashes, user-text hash, sampling keys,
                        chat_template_kwargs), so a test can check that no figure was requested twice
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

MINIMAL = {
    "reader": {"panels": [], "notes": "fake server: no canned answer"},
    "checker": {"verdict": "needs_review", "contains_plot_data": "unsure", "panels": [], "problems": ["fake server: no canned answer"], "confidence": "low"},
}


class State:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.n_requests = 0
        self.seen: Dict[str, int] = {}
        self.requests: List[Dict[str, Any]] = []
        self.answers: Dict[str, Any] = {}
        self.rejected_image = False
        if args.answers:
            with open(args.answers, encoding="utf-8") as fh:
                self.answers = json.load(fh)


def _images(messages: List[Dict[str, Any]]) -> List[str]:
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    out.append(hashlib.sha256(base64.b64decode(url.split(",", 1)[1])).hexdigest())
    return out


def _user_text(messages: List[Dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            return "".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
    return ""


def _mode(messages: List[Dict[str, Any]]) -> str:
    system = " ".join(m.get("content") for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str))
    return "checker" if "check the digitization" in system else "reader"


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:  # quiet
            if state.args.verbose:
                sys.stderr.write(fmt % a + "\n")

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": state.args.model, "object": "model", "owned_by": "fake"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send(404, {"error": "not found"})
                return
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            a = state.args
            with state.lock:
                state.n_requests += 1
                n = state.n_requests
                rec = {k: v for k, v in req.items() if k != "messages"}
                rec["_n_images"] = len(_images(req.get("messages") or []))
                rec["_mode"] = _mode(req.get("messages") or [])
                ut = _user_text(req.get("messages") or [])
                rec["_user_text_sha256"] = hashlib.sha256(ut.encode("utf-8")).hexdigest()
                rec["_user_text_has_flag_lines"] = bool(re.search(r"^(?:\s+flags: |figure flags: )", ut, re.M))
                state.requests.append(rec)
                if a.request_log:
                    with open(a.request_log, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"n": n, "mode": rec["_mode"], "images": _images(req.get("messages") or []),
                                             "user_text_sha256": rec["_user_text_sha256"],
                                             "repair": any(m.get("role") == "assistant" for m in req.get("messages") or []),
                                             "sampling": {k: req.get(k) for k in ("temperature", "top_p", "top_k", "presence_penalty", "seed") if k in req},
                                             "chat_template_kwargs": req.get("chat_template_kwargs"),
                                             "response_format": (req.get("response_format") or {}).get("type")}) + "\n")
            if a.delay:
                time.sleep(a.delay)
            if a.redirect_to:
                self.send_response(302)
                self.send_header("Location", a.redirect_to)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if n <= a.fail_first:
                self._send(500, {"error": {"message": "injected failure"}})
                return
            if a.reject_extra_key and a.reject_extra_key in req:
                self._send(400, {"error": {"message": f"unknown field {a.reject_extra_key}"}})
                return
            rf = (req.get("response_format") or {}).get("type")
            if a.reject_image_once and _images(req.get("messages") or []):
                with state.lock:
                    first = not state.rejected_image
                    state.rejected_image = True
                if first:
                    self._send(400, {"error": {"message": "messages[1] does not match schema: image_url too large"}})
                    return
            if (a.reject_schema and rf == "json_schema") or (a.reject_json_object and rf == "json_object"):
                self._send(400, {"error": {"message": f"response_format {rf} is not supported"}})
                return
            messages = req.get("messages") or []
            mode = _mode(messages)
            images = _images(messages)
            key = images[-1] if images else ""
            repair = any(m.get("role") == "assistant" for m in messages)
            with state.lock:
                state.seen[key] = state.seen.get(key, 0) + 1
            text_key = key + ":" + hashlib.sha256(_user_text(messages).encode("utf-8")).hexdigest()
            answer = state.answers.get(text_key, state.answers.get(key))
            if isinstance(answer, dict) and set(answer) <= {"reader", "checker"} and answer:
                answer = answer.get(mode)
            if answer is None:
                answer = MINIMAL[mode]
            text = json.dumps(answer, ensure_ascii=False)
            if a.invalid_always:
                text = text[: max(1, len(text) // 2)]  # every answer cut off, the repair one too
            elif a.violation_always:
                text = json.dumps({"unexpected": True})  # parses, violates the schema, every time
            elif a.invalid_first and not repair:
                text = text[: max(1, len(text) // 2)]  # cut off: not parseable
            elif a.schema_violation_first and not repair:
                text = json.dumps({"unexpected": True})
            if a.fence:
                text = "Here is the JSON:\n```json\n" + text + "\n```\nDone."
            if a.think:
                text = "<think>looking at the figure {not json}</think>\n" + text
            prompt_tokens = 100 + 800 * len(images)
            self._send(200, {
                "id": f"fake-{n}", "object": "chat.completion", "created": int(time.time()), "model": a.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(text) // 4, "total_tokens": prompt_tokens + len(text) // 4},
            })

    return Handler


def serve(args: argparse.Namespace) -> ThreadingHTTPServer:
    state = State(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    server.state = state  # type: ignore[attr-defined]
    return server


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="0 picks a free port; the port is printed")
    ap.add_argument("--model", default="fake-vlm")
    ap.add_argument("--answers", default=None)
    ap.add_argument("--reject-schema", action="store_true")
    ap.add_argument("--reject-json-object", action="store_true")
    ap.add_argument("--invalid-first", action="store_true")
    ap.add_argument("--schema-violation-first", action="store_true")
    ap.add_argument("--invalid-always", action="store_true")
    ap.add_argument("--violation-always", action="store_true")
    ap.add_argument("--redirect-to", default=None, help="answer every POST with 302 to this URL")
    ap.add_argument("--fail-first", type=int, default=0)
    ap.add_argument("--reject-image-once", action="store_true")
    ap.add_argument("--reject-extra-key", default=None)
    ap.add_argument("--fence", action="store_true")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--request-log", default=None)
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()
    server = serve(args)
    print(f"PORT {server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
