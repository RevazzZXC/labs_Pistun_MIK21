from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from server import create_server


def _http_req(method: str, url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json; charset=utf-8"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def run_walkthrough(out_dir: Path) -> None:
    steps: list[dict[str, Any]] = []
    t0 = time.monotonic()

    srv_ok = create_server("127.0.0.1", 0, simulate_failure=False)
    port_ok = srv_ok.server_address[1]
    th_ok = threading.Thread(target=srv_ok.serve_forever, daemon=True)
    th_ok.start()

    try:
        base_ok = f"http://127.0.0.1:{port_ok}"
        s1_code, s1_body = _http_req("GET", f"{base_ok}/health")
        steps.append({"step": "1_health", "method": "GET", "path": "/health", "http_status": s1_code, "response": s1_body})

        s2_req = {"query": "киберпанк ливень мегаполис"}
        s2_code, s2_body = _http_req("POST", f"{base_ok}/search", s2_req)
        steps.append({"step": "2_search_synonym", "method": "POST", "path": "/search", "request": s2_req, "http_status": s2_code, "response": s2_body})

        chosen_id = s2_body.get("results", [{}])[0].get("item_id", "V002")
        s3_req = {"record_id": chosen_id, "action": "select", "actor": "designer_demo"}
        s3_code, s3_body = _http_req("POST", f"{base_ok}/feedback", s3_req)
        steps.append({"step": "3_select_feedback", "method": "POST", "path": "/feedback", "request": s3_req, "http_status": s3_code, "response": s3_body})

        s4_req = {"query": "   "}
        s4_code, s4_body = _http_req("POST", f"{base_ok}/search", s4_req)
        steps.append({"step": "4_empty_query_error", "method": "POST", "path": "/search", "request": s4_req, "http_status": s4_code, "response": s4_body})

        s5_req = {"query": "neon rain night city"}
        s5_code, s5_body = _http_req("POST", f"{base_ok}/search", s5_req)
        steps.append({"step": "5_no_matches", "method": "POST", "path": "/search", "request": s5_req, "http_status": s5_code, "response": s5_body})
    finally:
        srv_ok.shutdown()
        srv_ok.server_close()

    srv_fb = create_server("127.0.0.1", 0, simulate_failure=True)
    port_fb = srv_fb.server_address[1]
    th_fb = threading.Thread(target=srv_fb.serve_forever, daemon=True)
    th_fb.start()

    try:
        base_fb = f"http://127.0.0.1:{port_fb}"
        s6_req = {"query": "киберпанк ливень мегаполис"}
        s6_code, s6_body = _http_req("POST", f"{base_fb}/search", s6_req)
        steps.append({"step": "6_fallback_mode", "method": "POST", "path": "/search", "request": s6_req, "http_status": s6_code, "response": s6_body})
    finally:
        srv_fb.shutdown()
        srv_fb.server_close()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "walkthrough.json").write_text(json.dumps(steps, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"=== Lab 13 Walkthrough ({item['step']}) | HTTP {item['http_status']} ===\n{json.dumps(item['response'], ensure_ascii=False, indent=2)}\n" for item in steps]
    (out_dir / "walkthrough.txt").write_text("\n".join(lines), encoding="utf-8")

    header = json.dumps({"version": 2, "width": 100, "height": 30, "title": "Lab 13 Alpha Walkthrough"}, ensure_ascii=False)
    cast_rows = [header]
    for idx, item in enumerate(steps, start=1):
        elapsed = round(max(0.1, time.monotonic() - t0), 3)
        chunk = f"$ step {idx}: {item['method']} {item['path']} -> HTTP {item['http_status']}\r\n{json.dumps(item['response'], ensure_ascii=False)}\r\n"
        cast_rows.append(json.dumps([elapsed, "o", chunk], ensure_ascii=False))
    (out_dir / "walkthrough.cast").write_text("\n".join(cast_rows) + "\n", encoding="utf-8")
    print(f"Saved {len(steps)} steps to {out_dir}")


if __name__ == "__main__":
    run_walkthrough(Path("results"))