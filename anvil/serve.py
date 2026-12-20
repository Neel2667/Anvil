"""Small OpenAI-compatible HTTP bridge to a local Ollama-compatible server.

This bridge does not load weights itself. Start a local model runtime (for
example Ollama) first, then run ``python -m anvil.serve``. Streaming responses
are intentionally rejected; non-streaming chat completions are proxied.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


MAX_BODY_BYTES = 8 * 1024 * 1024


def _validate_upstream(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("upstream must be an http(s) URL, e.g. http://127.0.0.1:11434")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("upstream URL must not include credentials, query, or fragment")
    return value.rstrip("/")


def make_handler(upstream: str) -> type[BaseHTTPRequestHandler]:
    upstream = _validate_upstream(upstream)

    class Handler(BaseHTTPRequestHandler):
        server_version = "AnvilBridge/0.1"

        def _send(self, status: int, payload: bytes, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status: int, result: dict[str, object]) -> None:
            payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(status, payload)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._json(200, {"status": "ok", "upstream": upstream})
            elif self.path == "/":
                self._json(200, {"name": "Anvil local model bridge", "endpoint": "/v1/chat/completions"})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._json(404, {"error": "only /v1/chat/completions is supported"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._json(413 if length > MAX_BODY_BYTES else 400, {"error": "request body must be between 1 byte and 8 MiB"})
                return
            body = self.rfile.read(length)
            try:
                payload = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "request body must be valid JSON"})
                return
            if not isinstance(payload, dict):
                self._json(400, {"error": "request body must be a JSON object"})
                return
            if payload.get("stream") is True:
                self._json(400, {"error": "streaming is not supported by this bridge; set stream=false"})
                return
            request = Request(
                upstream + "/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=300) as response:
                    response_body = response.read(MAX_BODY_BYTES + 1)
                    if len(response_body) > MAX_BODY_BYTES:
                        self._json(502, {"error": "upstream response exceeded 8 MiB"})
                        return
                    content_type = response.headers.get("Content-Type", "application/json")
                    self._send(response.status, response_body, content_type)
            except HTTPError as exc:
                response_body = exc.read(MAX_BODY_BYTES)
                self._send(exc.code, response_body, exc.headers.get("Content-Type", "application/json"))
            except (URLError, TimeoutError, OSError) as exc:
                self._json(502, {"error": f"local model runtime is unavailable: {exc}"})

        def log_message(self, format: str, *args: object) -> None:
            # Keep request logs concise; never log request bodies or prompts.
            super().log_message(format, *args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("ANVIL_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ANVIL_PORT", "8080")))
    parser.add_argument("--upstream", default=os.environ.get("ANVIL_UPSTREAM", "http://127.0.0.1:11434"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        handler = make_handler(args.upstream)
    except ValueError as exc:
        parser.error(str(exc))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Anvil bridge listening on http://{args.host}:{args.port} → {args.upstream}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Anvil bridge.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
