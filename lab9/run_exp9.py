from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SceneItem:
    item_id: str
    split: str  # "train" | "val" | "test"
    prompt_text: str
    access_status: str = "allowed"  # "allowed" | "restricted" | "unknown"


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    split: str  # "val" | "test"
    segment: str  # "literal" | "paraphrase"
    text: str
    grades: dict[str, int]


TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

# Фиксированный словарь нормализации v1.0 (единственный изменяемый фактор)
LEXICON_VERSION = "1.0"
DATA_VERSION = "1.0-scene-refs"

PHRASE_MAP: tuple[tuple[str, str], ...] = (
    ("ночной город", "ночной город"),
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


def tokenize(text: str, expand_lexicon: bool = False) -> list[str]:
    norm = text.lower().strip()
    if expand_lexicon:
        for src, dst in PHRASE_MAP:
            norm = norm.replace(src, dst)
    tokens = TOKEN_RE.findall(norm)
    if not expand_lexicon:
        return tokens
    return [TOKEN_MAP.get(tok, tok) for tok in tokens]


def build_data() -> tuple[list[SceneItem], list[EvalQuery]]:
    items = [
        # TRAIN (12) — только для IDF
        SceneItem("R001", "train", "неон дождь ночной город отражения асфальт"),
        SceneItem("R002", "train", "туман сосновый лес рассвет холодный свет"),
        SceneItem("R003", "train", "бетон лофт естественный свет тень окно"),
        SceneItem("R004", "train", "пустыня закат красные дюны длинные тени"),
        SceneItem("R005", "train", "подводный мир кораллы лучи света глубина"),
        SceneItem("R006", "train", "винил студия тёплый свет лампа пластинки"),
        SceneItem("R007", "train", "неон стекло витрина ночь мокрый тротуар"),
        SceneItem("R008", "train", "туман горы ущелье пасмурно тишина"),
        SceneItem("R009", "train", "бетон галерея минимализм свет стена"),
        SceneItem("R010", "train", "пустыня горизонт песок жара солнце"),
        SceneItem("R011", "train", "подводный мир медузы синий свет толща"),
        SceneItem("R012", "train", "винил проигрыватель вечер уют плёнка"),
        # VALIDATION (12) — для выбора решения
        SceneItem("V001", "val", "неон дождь ночной город отражения мокрый асфальт"),
        SceneItem("V002", "val", "ночной город неон отражения дождь улица"),
        SceneItem("V003", "val", "туман сосновый лес рассвет прохлада"),
        SceneItem("V004", "val", "сосновый лес туман утренний свет"),
        SceneItem("V005", "val", "бетон лофт естественный свет контраст"),
        SceneItem("V006", "val", "бетон минимализм свет тень пространство"),
        SceneItem("V007", "val", "пустыня закат дюны тёплый свет"),
        SceneItem("V008", "val", "дюны пустыня закат песок горизонт"),
        SceneItem("V009", "val", "подводный мир кораллы лучи света глубина"),
        SceneItem("V010", "val", "подводный мир синий свет глубины"),
        SceneItem("V011", "val", "винил студия тёплый свет лампа"),
        SceneItem("V012", "val", "винил вечер уют тёплый свет"),
        # TEST (12) — контрольная проверка после выбора решения
        SceneItem("T001", "test", "неон дождь ночной город мокрый асфальт"),
        SceneItem("T002", "test", "ночной город неон отражения дождь"),
        SceneItem("T003", "test", "туман сосновый лес рассвет холод"),
        SceneItem("T004", "test", "сосновый лес туман рассвет свет"),
        SceneItem("T005", "test", "бетон лофт естественный свет тени"),
        SceneItem("T006", "test", "бетон минимализм свет пространство"),
        SceneItem("T007", "test", "пустыня закат дюны горизонт"),
        SceneItem("T008", "test", "дюны пустыня закат тёплый свет"),
        SceneItem("T009", "test", "подводный мир кораллы свет глубина"),
        SceneItem("T010", "test", "подводный мир синий свет кораллы"),
        SceneItem("T011", "test", "винил студия тёплый свет уют"),
        SceneItem("T012", "test", "винил вечер лампа тёплый свет"),
        # Служебная запись без допуска (проверяется фильтром)
        SceneItem("X_DENIED", "val", "неон дождь ночной город скрытый референс", access_status="restricted"),
    ]

    queries = [
        # VAL (12): 6 literal + 6 paraphrase
        EvalQuery("VQ01", "val", "literal", "неон дождь ночной город", {"V001": 2, "V002": 2, "V007": 1}),
        EvalQuery("VQ02", "val", "paraphrase", "киберпанк ливень мегаполис", {"V001": 2, "V002": 2, "V007": 1}),
        EvalQuery("VQ03", "val", "literal", "туман сосновый лес рассвет", {"V003": 2, "V004": 2, "V008": 1}),
        EvalQuery("VQ04", "val", "paraphrase", "мгла хвойный бор заря", {"V003": 2, "V004": 2, "V008": 1}),
        EvalQuery("VQ05", "val", "literal", "бетон лофт естественный свет", {"V005": 2, "V006": 2, "V009": 1}),
        EvalQuery("VQ06", "val", "paraphrase", "железобетон индустриальный лофт дневной свет", {"V005": 2, "V006": 2, "V009": 1}),
        EvalQuery("VQ07", "val", "literal", "пустыня закат дюны", {"V007": 2, "V008": 2, "V010": 1}),
        EvalQuery("VQ08", "val", "paraphrase", "барханы пустошь сумерки", {"V007": 2, "V008": 2, "V010": 1}),
        EvalQuery("VQ09", "val", "literal", "подводный мир кораллы свет", {"V009": 2, "V010": 2, "V011": 1}),
        EvalQuery("VQ10", "val", "paraphrase", "океанское дно рифы подводная подсветка", {"V009": 2, "V010": 2, "V011": 1}),
        EvalQuery("VQ11", "val", "literal", "винил студия тёплый свет", {"V011": 2, "V012": 2, "V006": 1}),
        EvalQuery("VQ12", "val", "paraphrase", "грампластинки звукозапись ламповый свет", {"V011": 2, "V012": 2, "V006": 1}),
        # TEST (12): 6 literal + 6 paraphrase
        EvalQuery("TQ01", "test", "literal", "неон дождь ночной город", {"T001": 2, "T002": 2, "T007": 1}),
        EvalQuery("TQ02", "test", "paraphrase", "киберпанк ливень мегаполис", {"T001": 2, "T002": 2, "T007": 1}),
        EvalQuery("TQ03", "test", "literal", "туман сосновый лес рассвет", {"T003": 2, "T004": 2, "T008": 1}),
        EvalQuery("TQ04", "test", "paraphrase", "мгла хвойный бор заря", {"T003": 2, "T004": 2, "T008": 1}),
        EvalQuery("TQ05", "test", "literal", "бетон лофт естественный свет", {"T005": 2, "T006": 2, "T009": 1}),
        EvalQuery("TQ06", "test", "paraphrase", "железобетон индустриальный лофт дневной свет", {"T005": 2, "T006": 2, "T009": 1}),
        EvalQuery("TQ07", "test", "literal", "пустыня закат дюны", {"T007": 2, "T008": 2, "T010": 1}),
        EvalQuery("TQ08", "test", "paraphrase", "барханы пустошь сумерки", {"T007": 2, "T008": 2, "T010": 1}),
        EvalQuery("TQ09", "test", "literal", "подводный мир кораллы свет", {"T009": 2, "T010": 2, "T011": 1}),
        EvalQuery("TQ10", "test", "paraphrase", "океанское дно рифы подводная подсветка", {"T009": 2, "T010": 2, "T011": 1}),
        EvalQuery("TQ11", "test", "literal", "винил студия тёплый свет", {"T011": 2, "T012": 2, "T006": 1}),
        EvalQuery("TQ12", "test", "paraphrase", "грампластинки звукозапись ламповый свет", {"T011": 2, "T012": 2, "T006": 1}),
    ]
    return items, queries


class TfidfRanker:
    def __init__(self, k: int = 3, expand_lexicon: bool = False) -> None:
        self.k = k
        self.expand_lexicon = expand_lexicon
        self.idf: dict[str, float] = {}
        self.idf_hash: str = ""
        self.index: dict[str, dict[str, float]] = {}
        self.blocked_ids: set[str] = set()

    def fit_idf(self, train_items: list[SceneItem]) -> str:
        allowed_train = [it for it in train_items if it.access_status == "allowed"]
        n_docs = len(allowed_train)
        df: dict[str, int] = {}
        for it in allowed_train:
            for tok in set(tokenize(it.prompt_text, expand_lexicon=False)):
                df[tok] = df.get(tok, 0) + 1

        self.idf = {
            tok: round(math.log((1.0 + n_docs) / (1.0 + df_val)) + 1.0, 8)
            for tok, df_val in sorted(df.items())
        }
        self.idf_hash = hashlib.sha256(
            json.dumps(self.idf, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return self.idf_hash

    def _vec(self, text: str, apply_lexicon: bool) -> dict[str, float]:
        toks = tokenize(text, expand_lexicon=apply_lexicon)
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

    def build_index(self, candidate_items: list[SceneItem]) -> None:
        self.index.clear()
        self.blocked_ids.clear()
        for it in candidate_items:
            if it.access_status != "allowed":
                self.blocked_ids.add(it.item_id)
                continue
            self.index[it.item_id] = self._vec(it.prompt_text, apply_lexicon=False)

    def search(self, query_text: str) -> list[tuple[str, float]]:
        q_vec = self._vec(query_text, apply_lexicon=self.expand_lexicon)
        if not q_vec:
            return []
        scored: list[tuple[str, float]] = []
        for doc_id, d_vec in self.index.items():
            sim = sum(w * d_vec[t] for t, w in q_vec.items() if t in d_vec)
            if sim > 0.0:
                scored.append((doc_id, round(sim, 6)))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[: self.k]


def ndcg_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(ranked_ids[:k], start=1):
        gain = (2 ** grades.get(doc_id, 0)) - 1
        dcg += gain / math.log2(i + 1)
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(((2 ** rel) - 1) / math.log2(i + 1) for i, rel in enumerate(ideal_grades, start=1))
    return 0.0 if idcg == 0.0 else dcg / idcg


def recall_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    rel_set = {doc_id for doc_id, rel in grades.items() if rel > 0}
    if not rel_set:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in rel_set)
    return hits / len(rel_set)


def agg_metrics(rows: list[dict[str, Any]], k: int) -> dict[str, float]:
    return {
        f"mean_ndcg@{k}": round(sum(r[f"ndcg@{k}"] for r in rows) / len(rows), 4),
        f"mean_recall@{k}": round(sum(r[f"recall@{k}"] for r in rows) / len(rows), 4),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run(out_dir: Path, k: int = 3) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items, queries = build_data()
    train_items = [it for it in items if it.split == "train"]

    results: dict[str, Any] = {}
    idf_hash = ""

    for mode_name, expand in [("baseline", False), ("candidate", True)]:
        ranker = TfidfRanker(k=k, expand_lexicon=expand)
        idf_hash = ranker.fit_idf(train_items)

        for split_name in ["val", "test"]:
            split_items = [it for it in items if it.split == split_name or it.access_status != "allowed"]
            ranker.build_index(split_items)
            split_queries = [q for q in queries if q.split == split_name]

            rows: list[dict[str, Any]] = []
            restricted_leaks = 0
            for q in split_queries:
                ranked = ranker.search(q.text)
                ranked_ids = [doc_id for doc_id, _ in ranked]
                restricted_leaks += sum(1 for doc_id in ranked_ids if doc_id in ranker.blocked_ids)
                rows.append(
                    {
                        "query_id": q.query_id,
                        "split": q.split,
                        "segment": q.segment,
                        "query": q.text,
                        f"ndcg@{k}": round(ndcg_at_k(ranked_ids, q.grades, k), 4),
                        f"recall@{k}": round(recall_at_k(ranked_ids, q.grades, k), 4),
                        "top_k_ids": " ".join(ranked_ids),
                        "restricted_leaks": restricted_leaks,
                    }
                )

            if mode_name == "baseline" and split_name == "val":
                write_csv(out_dir / "validation_baseline.csv", rows)
            elif mode_name == "candidate" and split_name == "val":
                write_csv(out_dir / "validation_improved.csv", rows)
            elif mode_name == "candidate" and split_name == "test":
                write_csv(out_dir / "test_improved.csv", rows)

            results.setdefault(mode_name, {})[split_name] = {
                "literal": agg_metrics([r for r in rows if r["segment"] == "literal"], k),
                "paraphrase": agg_metrics([r for r in rows if r["segment"] == "paraphrase"], k),
                "all": agg_metrics(rows, k),
                "restricted_leaks": restricted_leaks,
                "rows": rows,
            }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_version": DATA_VERSION,
        "lexicon_version": LEXICON_VERSION,
        "k": k,
        "idf_sha256": idf_hash,
        "python_version": platform.python_version(),
        "val_delta_all_ndcg@3": round(
            results["candidate"]["val"]["all"][f"mean_ndcg@{k}"]
            - results["baseline"]["val"]["all"][f"mean_ndcg@{k}"],
            4,
        ),
        "val_delta_all_recall@3": round(
            results["candidate"]["val"]["all"][f"mean_recall@{k}"]
            - results["baseline"]["val"]["all"][f"mean_recall@{k}"],
            4,
        ),
        "baseline_val": {s: results["baseline"]["val"][s] for s in ["literal", "paraphrase", "all"]},
        "candidate_val": {s: results["candidate"]["val"][s] for s in ["literal", "paraphrase", "all"]},
        "candidate_test": {s: results["candidate"]["test"][s] for s in ["literal", "paraphrase", "all"]},
        "restricted_leaks_val_candidate": results["candidate"]["val"]["restricted_leaks"],
        "restricted_leaks_test_candidate": results["candidate"]["test"]["restricted_leaks"],
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run(Path("results"), k=3)
    print(json.dumps(out, ensure_ascii=False, indent=2))