from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from service import SceneHitlService, load_config


def make_handler(svc: SceneHitlService, max_body_bytes: int):
    class HitlHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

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

    return HitlHandler


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Local HTTP server for scene retrieval + HITL feedback")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    svc = SceneHitlService(config=cfg)
    max_bytes = int(cfg.get("max_body_bytes", 4096))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(svc, max_bytes))
    print(f"Listening on http://{args.host}:{args.port} (/search, /feedback) — Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()