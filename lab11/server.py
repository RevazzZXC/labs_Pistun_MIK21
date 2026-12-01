from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from service import SceneSearchModule, load_config


def make_handler(module: SceneSearchModule, max_body_bytes: int):
    class SearchHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            if self.path != "/search":
                self._send_json(404, {"error": "not_found", "results": []})
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > max_body_bytes:
                self._send_json(413, {"error": "payload_too_large", "results": []})
                return

            body = self.rfile.read(content_length)
            try:
                parsed = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid_json", "results": []})
                return

            code, response = module.search_payload(parsed)
            self._send_json(code, response)

        def log_message(self, format: str, *args) -> None:
            return

    return SearchHandler


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Local HTTP server for scene search alpha module")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    module = SceneSearchModule(config=cfg)
    max_bytes = int(cfg.get("max_body_bytes", 4096))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(module, max_bytes))
    print(f"Listening on http://{args.host}:{args.port}/search (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()