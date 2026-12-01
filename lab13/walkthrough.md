# Сценарий показа alpha-демонстратора (`walkthrough.md`)

## Сквозной пользовательский сценарий
* **Исходный запрос:** описание атмосферы/сцены пользователем (`"киберпанк ливень мегаполис"`), где полезное конечное действие — **выбор карточки референса (`V002`) с проверкой источника и прав доступа**, а не только расчёт векторов.

## Шаги прогона и фактические результаты (`results/walkthrough.json`, `walkthrough.txt`, `walkthrough.cast`)
1. **Проверка состояния сервиса (`GET /health`):**
   * **Результат:** `HTTP 200`, `{"status": "ok", "service": "scene-reference-alpha-demo", "model_version": "1.0", "simulate_failure": false}`.
2. **Поиск по синонимическому запросу (`POST /search`, `{"query": "киберпанк ливень мегаполис"}`):**
   * **Результат:** `HTTP 200`, `status: "ok"`, `model: "tfidf+lexicon"`, `model_version: "1.0"`. Выданы разрешённые карточки `V002` (`score: 0.774597`, `source: "scene_pack_1.0"`, `rights_status: "allowed"`) и `V001` (`score: 0.707107`, `source: "scene_pack_1.0"`, `rights_status: "allowed"`), `human_decision_required: true`.
3. **Фиксация выбора референса (`POST /feedback`, `record_id: "V002"`, `action: "select"`, `actor: "designer_demo"`):**
   * **Результат:** `HTTP 200`, `status: "recorded"`, `review_status: "recorded"`, `model_updated: false`, `human_decision_required: true`.
4. **Недопустимый пустой ввод (`POST /search`, `{"query": "   "}`):**
   * **Результат:** `HTTP 400`, `error: "empty_query"`, `results: []`, `human_decision_required: true`.
5. **Запрос без совпадений в словаре/индексе (`POST /search`, `{"query": "neon rain night city"}`):**
   * **Результат:** `HTTP 200`, `status: "no_matches"`, `model: "tfidf+lexicon"`, `results: []`, `human_decision_required: true`.
6. **Контролируемый резервный режим без словаря (`simulate_failure: true`, `POST /search`, `{"query": "киберпанк ливень мегаполис"}`):**
   * **Результат:** `HTTP 200`, `status: "no_matches"`, `model: "tfidf_fallback"`, `results: []`, `human_decision_required: true`. Поскольку лексикон отключён, исходные слова запроса не преобразуются в канонические токены каталога, и буквальный `TF-IDF` честно возвращает `no_matches` на модели `tfidf_fallback`.

Нормальный сценарий завершается сохранением выбора карточки `V002` без автоматического изменения модели (`model_updated: false`), а проблемные случаи явно разделяют ошибку валидации (`HTTP 400`, `empty_query`), отсутствие совпадений (`no_matches`) и работу резервного контура (`tfidf_fallback`).