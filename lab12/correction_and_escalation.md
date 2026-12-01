# Примеры исправления и эскалации (`correction_and_escalation.md`)

Документ фиксирует практические сценарии работы human-in-the-loop на корпусе референсов сцен (`1.0-scene-refs`) по итогам проверки `POST /feedback`, генерации `results/feedback_examples.json` и записи событий в `runtime/feedback.jsonl`.

## Случай 1 — Предложение уточнить описание карточки (`action: "correct"`)
* **Вход (`POST /feedback`):**
  ```json
  {
    "record_id": "V002",
    "action": "correct",
    "actor": "designer_demo",
    "proposed_description": "ночной город неон отражения дождь мокрая улица",
    "reason": "уточнить покрытие улицы для ночной сцены"
  }