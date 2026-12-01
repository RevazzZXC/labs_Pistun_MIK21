from __future__ import annotations

import json
import sys
from pathlib import Path

LAB13_DIR = Path(__file__).resolve().parent.parent / "lab13"
if str(LAB13_DIR) not in sys.path:
    sys.path.insert(0, str(LAB13_DIR))

from service import AlphaSceneService, load_config  # type: ignore


def main() -> None:
    svc = AlphaSceneService()
    cfg_fb = load_config(LAB13_DIR / "config.json")
    cfg_fb["simulate_failure"] = True
    svc_fb = AlphaSceneService(config=cfg_fb)

    cases = [
        ("empty_query", svc.search_payload({"query": "   "})),
        ("foreign_language_no_matches", svc.search_payload({"query": "neon rain night city"})),
        ("fallback_without_lexicon", svc_fb.search_payload({"query": "киберпанк ливень мегаполис"})),
        ("negation_limitation_check", svc.search_payload({"query": "не дождь неон город"})),
    ]

    report = [{"case": name, "http_status": code, "output": body} for name, (code, body) in cases]
    out_path = Path(__file__).resolve().parent / "results" / "limitation_examples.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()