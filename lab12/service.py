from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SceneRecord:
    item_id: str
    split: str
    prompt_text: str
    source: str
    access_status: str = "allowed"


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


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (Path(__file__).with_name("config.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def default_catalog() -> list[SceneRecord]:
    return [
        SceneRecord("R001", "train", "неон дождь ночной город отражения асфальт", "train_1.0", "allowed"),
        SceneRecord("R002", "train", "туман сосновый лес рассвет холодный свет", "train_1.0", "allowed"),
        SceneRecord("R003", "train", "бетон лофт естественный свет тень окно", "train_1.0", "allowed"),
        SceneRecord("R004", "train", "пустыня закат красные дюны длинные тени", "train_1.0", "allowed"),
        SceneRecord("R005", "train", "подводный мир кораллы лучи света глубина", "train_1.0", "allowed"),
        SceneRecord("R006", "train", "винил студия тёплый свет лампа пластинки", "train_1.0", "allowed"),
        SceneRecord("V001", "val", "неон дождь ночной город отражения мокрый асфальт", "scene_pack_1.0", "allowed"),
        SceneRecord("V002", "val", "ночной город неон отражения дождь улица", "scene_pack_1.0", "allowed"),
        SceneRecord("V003", "val", "туман сосновый лес рассвет прохлада", "scene_pack_1.0", "allowed"),
        SceneRecord("V004", "val", "сосновый лес туман утренний свет", "scene_pack_1.0", "allowed"),
        SceneRecord("V005", "val", "бетон лофт естественный свет контраст", "scene_pack_1.0", "allowed"),
        SceneRecord("V006", "val", "бетон минимализм свет тень пространство", "scene_pack_1.0", "allowed"),
        SceneRecord("V_RESTRICTED", "val", "неон дождь ночной город закрытый архив", "restricted_pack", "restricted"),
        SceneRecord("V_UNKNOWN", "val", "туман сосновый лес непроверенный статус", "unverified_pack", "unknown"),
    ]


def validate_query_value(raw_query: Any, min_chars: int = 1, max_chars: int = 300) -> tuple[str | None, str | None]:
    if not isinstance(raw_query, str):
        return None, "query_must_be_string"
    cleaned = raw_query.strip()
    if len(cleaned) < min_chars:
        return None, "empty_query"
    if len(cleaned) > max_chars:
        return None, "query_too_long"
    return cleaned, None


def tokenize_text(text: str, use_lexicon: bool) -> list[str]:
    norm = text.lower().strip()
    if use_lexicon:
        for src, dst in PHRASE_MAP:
            norm = norm.replace(src, dst)
    tokens = TOKEN_RE.findall(norm)
    if not use_lexicon:
        return tokens
    return [TOKEN_MAP.get(tok, tok) for tok in tokens]


class SceneHitlService:
    def __init__(self, config: dict[str, Any] | None = None, records: list[SceneRecord] | None = None) -> None:
        self.base_dir = Path(__file__).resolve().parent
        self.config = config or load_config()
        self.k = int(self.config.get("k", 3))
        self.min_chars = int(self.config.get("min_query_chars", 1))
        self.max_chars = int(self.config.get("max_query_chars", 300))
        self.allowed_statuses = set(self.config.get("allowed_access_statuses", ["allowed"]))
        self.allowed_actions = set(self.config.get("allowed_actions", ["select", "reject", "correct", "escalate"]))
        self.allowed_actors = set(self.config.get("allowed_actors", ["designer_demo", "archivist_demo"]))
        self.model_version = str(self.config.get("model_version", "1.0"))
        self.human_required = bool(self.config.get("human_decision_required", True))

        log_rel = str(self.config.get("feedback_log_path", "runtime/feedback.jsonl"))
        self.feedback_path = (self.base_dir / log_rel).resolve()

        all_records = records or default_catalog()
        self.all_records_by_id = {r.item_id: r for r in all_records}
        train_records = [r for r in all_records if r.split == "train" and r.access_status in self.allowed_statuses]
        candidate_records = [r for r in all_records if r.split != "train" and r.access_status in self.allowed_statuses]

        self.idf = self._compute_idf([r.prompt_text for r in train_records])
        self.records_by_id = {r.item_id: r for r in candidate_records}
        self.doc_vectors = {r.item_id: self._vectorize(r.prompt_text, use_lexicon=False) for r in candidate_records}

    @staticmethod
    def _compute_idf(docs: list[str]) -> dict[str, float]:
        n_docs = len(docs)
        if n_docs == 0:
            return {}
        df: dict[str, int] = {}
        for doc in docs:
            for tok in set(tokenize_text(doc, use_lexicon=False)):
                df[tok] = df.get(tok, 0) + 1
        return {tok: math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for tok, cnt in df.items()}

    def _vectorize(self, text: str, use_lexicon: bool) -> dict[str, float]:
        toks = tokenize_text(text, use_lexicon=use_lexicon)
        if not toks:
            return {}
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        weights = {tok: freq * self.idf[tok] for tok, freq in tf.items() if tok in self.idf}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            return {}
        return {tok: w / norm for tok, w in weights.items()}

    def _rank(self, cleaned_query: str, use_lexicon: bool) -> list[dict[str, Any]]:
        q_vec = self._vectorize(cleaned_query, use_lexicon=use_lexicon)
        if not q_vec:
            return []
        scored: list[tuple[str, float]] = []
        for item_id, d_vec in self.doc_vectors.items():
            sim = sum(w * d_vec[tok] for tok, w in q_vec.items() if tok in d_vec)
            if sim > 0.0:
                scored.append((item_id, round(sim, 6)))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))

        out: list[dict[str, Any]] = []
        for item_id, score in scored[: self.k]:
            rec = self.records_by_id[item_id]
            out.append(
                {
                    "item_id": rec.item_id,
                    "score": score,
                    "prompt_text": rec.prompt_text,
                    "source": rec.source,
                    "rights_status": rec.access_status,
                }
            )
        return out

    def search_payload(self, payload: Any) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, dict):
            return 400, {"error": "object_required", "results": [], "human_decision_required": self.human_required}

        cleaned, err = validate_query_value(payload.get("query"), self.min_chars, self.max_chars)
        if err is not None or cleaned is None:
            return 400, {"error": err, "results": [], "human_decision_required": self.human_required}

        primary = self._rank(cleaned, use_lexicon=True)
        if primary:
            return 200, {
                "status": "ok",
                "model": "tfidf+lexicon",
                "model_version": self.model_version,
                "results": primary,
                "human_decision_required": self.human_required,
            }

        fallback = self._rank(cleaned, use_lexicon=False)
        if fallback:
            return 200, {
                "status": "fallback",
                "model": "tfidf_fallback",
                "model_version": self.model_version,
                "results": fallback,
                "human_decision_required": self.human_required,
            }

        return 200, {
            "status": "no_matches",
            "model": "tfidf+lexicon",
            "model_version": self.model_version,
            "results": [],
            "human_decision_required": self.human_required,
        }

    def record_feedback(self, payload: Any) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, dict):
            return 400, {"error": "object_required", "model_updated": False, "human_decision_required": self.human_required}

        record_id = payload.get("record_id")
        action = payload.get("action")
        actor = payload.get("actor")
        proposed_desc = payload.get("proposed_description")
        reason = payload.get("reason")

        if not isinstance(record_id, str) or not record_id.strip():
            return 400, {"error": "record_id_required", "model_updated": False, "human_decision_required": self.human_required}
        if record_id not in self.all_records_by_id:
            return 404, {"error": "record_not_found", "model_updated": False, "human_decision_required": self.human_required}
        if action not in self.allowed_actions:
            return 400, {"error": "invalid_action", "model_updated": False, "human_decision_required": self.human_required}
        if actor not in self.allowed_actors:
            return 400, {"error": "invalid_actor", "model_updated": False, "human_decision_required": self.human_required}
        if action == "correct" and (not isinstance(proposed_desc, str) or not proposed_desc.strip()):
            return 400, {"error": "proposed_description_required", "model_updated": False, "human_decision_required": self.human_required}

        review_status = "pending_review" if action in {"correct", "escalate"} else "recorded"
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "record_id": record_id,
            "action": action,
            "actor": actor,
            "proposed_description": proposed_desc.strip() if isinstance(proposed_desc, str) else None,
            "reason": reason.strip() if isinstance(reason, str) and reason.strip() else None,
            "review_status": review_status,
            "model_updated": False,
        }

        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        with self.feedback_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

        original = self.all_records_by_id[record_id]
        return 200, {
            "status": review_status,
            "model_updated": False,
            "human_decision_required": self.human_required,
            "original_record": {
                "item_id": original.item_id,
                "prompt_text": original.prompt_text,
                "rights_status": original.access_status,
            },
            "feedback": {
                "record_id": event["record_id"],
                "action": event["action"],
                "actor": event["actor"],
                "proposed_description": event["proposed_description"],
                "reason": event["reason"],
                "review_status": review_status,
            },
        }


def generate_examples(out_path: Path) -> list[dict[str, Any]]:
    svc = SceneHitlService()
    examples: list[dict[str, Any]] = []

    c1_code, c1_resp = svc.record_feedback(
        {
            "record_id": "V002",
            "action": "correct",
            "actor": "designer_demo",
            "proposed_description": "ночной город неон отражения дождь мокрая улица",
            "reason": "уточнить покрытие улицы для ночной сцены",
        }
    )
    examples.append({"case": "correct_pending_review", "http_status": c1_code, "output": c1_resp})

    c2_code, c2_resp = svc.record_feedback(
        {
            "record_id": "V003",
            "action": "escalate",
            "actor": "designer_demo",
            "reason": "нужно проверить статус записи и описание тумана",
        }
    )
    examples.append({"case": "escalate_pending_review", "http_status": c2_code, "output": c2_resp})

    c3_code, c3_resp = svc.record_feedback(
        {
            "record_id": "V002",
            "action": "select",
            "actor": "designer_demo",
        }
    )
    examples.append({"case": "select_recorded", "http_status": c3_code, "output": c3_resp})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    return examples


if __name__ == "__main__":
    saved = generate_examples(Path("results/feedback_examples.json"))
    print(json.dumps(saved, ensure_ascii=False, indent=2))