from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SceneCard:
    item_id: str
    prompt_text: str
    source: str
    access_status: str = "allowed"  # "allowed" | "restricted" | "unknown"


TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

PHRASE_MAP: tuple[tuple[str, str], ...] = (
    ("хвойный бор", "сосновый лес"),
    ("океанское дно", "подводный мир"),
    ("дневной свет", "естественный свет"),
    ("ламповый свет", "тёплый свет"),
)

TOKEN_MAP: dict[str, str] = {
    "киберпанк": "неон",
    "ливень": "дождь",
    "мегаполис": "город",
    "мгла": "туман",
    "заря": "рассвет",
    "железобетон": "бетон",
    "барханы": "дюны",
    "рифы": "кораллы",
    "грампластинки": "винил",
    "звукозапись": "студия",
}


def validate_query(query: Any, max_len: int = 300) -> tuple[bool, str]:
    if not isinstance(query, str):
        return False, "query must be a string"
    cleaned = query.strip()
    if not cleaned:
        return False, "query must not be empty"
    if len(cleaned) > max_len:
        return False, f"query exceeds max length ({max_len})"
    return True, cleaned


def tokenize(text: str, use_lexicon: bool) -> list[str]:
    norm = text.lower().strip()
    if use_lexicon:
        for src, dst in PHRASE_MAP:
            norm = norm.replace(src, dst)
    tokens = TOKEN_RE.findall(norm)
    if not use_lexicon:
        return tokens
    return [TOKEN_MAP.get(tok, tok) for tok in tokens]


class AlphaSceneService:
    def __init__(self, k: int = 3) -> None:
        self.k = k
        self.idf: dict[str, float] = {}
        self.vectors: dict[str, dict[str, float]] = {}
        self.cards: dict[str, SceneCard] = {}

    def fit_and_index(self, train_docs: list[str], catalog: list[SceneCard]) -> None:
        n_docs = len(train_docs)
        df: dict[str, int] = {}
        for doc in train_docs:
            for tok in set(tokenize(doc, use_lexicon=False)):
                df[tok] = df.get(tok, 0) + 1

        self.idf = {
            tok: math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0
            for tok, cnt in df.items()
        }

        self.vectors.clear()
        self.cards.clear()
        for card in catalog:
            self.cards[card.item_id] = card
            if card.access_status != "allowed":
                continue
            self.vectors[card.item_id] = self._vec(card.prompt_text, use_lexicon=False)

    def _vec(self, text: str, use_lexicon: bool) -> dict[str, float]:
        toks = tokenize(text, use_lexicon=use_lexicon)
        if not toks:
            return {}
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        weights = {t: freq * self.idf[t] for t, freq in tf.items() if t in self.idf}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            return {}
        return {t: w / norm for t, w in weights.items()}

    def _rank(self, query: str, use_lexicon: bool) -> list[dict[str, Any]]:
        q_vec = self._vec(query, use_lexicon=use_lexicon)
        if not q_vec:
            return []
        hits: list[tuple[str, float]] = []
        for item_id, d_vec in self.vectors.items():
            sim = sum(w * d_vec[t] for t, w in q_vec.items() if t in d_vec)
            if sim > 0.0:
                hits.append((item_id, round(sim, 6)))
        hits.sort(key=lambda pair: (-pair[1], pair[0]))

        out: list[dict[str, Any]] = []
        for item_id, score in hits[: self.k]:
            card = self.cards[item_id]
            out.append(
                {
                    "item_id": card.item_id,
                    "score": score,
                    "prompt_text": card.prompt_text,
                    "source": card.source,
                    "access_status": card.access_status,
                }
            )
        return out

    def handle_request(self, raw_query: Any, force_fallback: bool = False) -> dict[str, Any]:
        ok, err_or_query = validate_query(raw_query)
        if not ok:
            return {"status": "error", "http_status": 400, "error": err_or_query, "results": []}

        if force_fallback:
            fb_results = self._rank(err_or_query, use_lexicon=False)
            status = "fallback" if fb_results else "no_matches"
            return {"status": status, "mode": "fallback_tfidf", "results": fb_results}

        results = self._rank(err_or_query, use_lexicon=True)
        if results:
            return {"status": "ok", "mode": "lexicon_v1", "results": results}

        fb_results = self._rank(err_or_query, use_lexicon=False)
        if fb_results:
            return {"status": "fallback", "mode": "fallback_tfidf", "results": fb_results}

        return {"status": "no_matches", "mode": "lexicon_v1", "results": []}


def append_feedback(log_file: Path, query: Any, response: dict[str, Any], selected_id: str | None) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "status": response.get("status"),
        "mode": response.get("mode"),
        "shown_ids": [r["item_id"] for r in response.get("results", [])],
        "selected_id": selected_id,
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    train_corpus = [
        "неон дождь ночной город отражения асфальт",
        "туман сосновый лес рассвет холодный свет",
        "бетон лофт естественный свет тень окно",
        "пустыня закат красные дюны длинные тени",
        "подводный мир кораллы лучи света глубина",
        "винил студия тёплый свет лампа пластинки",
    ]
    catalog = [
        SceneCard("V001", "неон дождь ночной город отражения мокрый асфальт", "scene_pack_1.0", "allowed"),
        SceneCard("V002", "ночной город неон отражения дождь улица", "scene_pack_1.0", "allowed"),
        SceneCard("V003", "туман сосновый лес рассвет прохлада", "scene_pack_1.0", "allowed"),
        SceneCard("V_RESTRICTED", "неон дождь ночной город закрытый архив", "restricted_pack", "restricted"),
    ]

    service = AlphaSceneService(k=3)
    service.fit_and_index(train_corpus, catalog)

    log_path = Path("runtime/feedback.jsonl")
    for sample in ["киберпанк ливень мегаполис", "   ", "neon rain night city"]:
        res = service.handle_request(sample)
        picked = res["results"][0]["item_id"] if res.get("results") else None
        append_feedback(log_path, sample, res, selected_id=picked)
        print(json.dumps({"query": sample, "response": res}, ensure_ascii=False))