from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from service import AlphaSceneService, load_config


def make_handler(svc: AlphaSceneService, max_body_bytes: int):
    class AlphaHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, svc.health())
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path not in {"/search", "/feedback"}:
                self._send_json(404, {"error": "not_found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length > max_body_bytes:
                self._send_json(413, {"error": "payload_too_large"})
                return

            body = self.rfile.read(length)
            try:
                parsed = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid_json"})
                return

            if self.path == "/search":
                code, resp = svc.search_payload(parsed)
            else:
                code, resp = svc.record_feedback(parsed)
            self._send_json(code, resp)

        def log_message(self, format: str, *args) -> None:
            return

    return AlphaHandler


def create_server(host: str = "127.0.0.1", port: int = 8767, simulate_failure: bool | None = None) -> ThreadingHTTPServer:
    cfg = load_config()
    if simulate_failure is not None:
        cfg["simulate_failure"] = simulate_failure
    svc = AlphaSceneService(config=cfg)
    max_bytes = int(cfg.get("max_body_bytes", 4096))
    return ThreadingHTTPServer((host, port), make_handler(svc, max_bytes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HTTP server for Lab 13 alpha demonstrator")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--simulate-failure", action="store_true", help="Disable lexicon primary path to force fallback")
    args = parser.parse_args()

    server = create_server(args.host, args.port, simulate_failure=args.simulate_failure)
    print(f"Listening on http://{args.host}:{args.port} (/health, /search, /feedback) — Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()