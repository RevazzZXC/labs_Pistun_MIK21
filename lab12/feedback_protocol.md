# Протокол потока решений и обратной связи (`feedback_protocol.md`)

```text
[Запрос query]
      │
      ▼
[Валидация входа] ──(невалидный вход)──▶ [HTTP 400 / пустой results]
      │
      ▼
[Словарь lexicon v1.0] ──(нет совпадений / резерв)──▶ [Базовый TF-IDF (fallback / no_matches)]
      │
      ▼
[Ранжирование TF-IDF + фильтр rights_status == "allowed"]
      │
      ▼
[Выдача Top-3 с source и rights_status] ──▶ [Решение человека: select / reject / correct / escalate]
                                                       │
                                                       ▼
                                         [Запись в runtime/feedback.jsonl]
                                                       │
                                                       ▼
                                         [Проверка ответственным] ──▶ [Новая версия данных (отдельный шаг)]