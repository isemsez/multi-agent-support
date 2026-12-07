# Multi-Agent Support Resolution — MVP для вакансии AI/LLM Engineer

## 1. Одной фразой

Чат-поддержка интернет-магазина на мультиагентной архитектуре: сама разбирает обращение, достаёт политику из базы знаний (RAG), проверяет заказ во внутреннем сервисе, выполняет действия (возврат/отмена), эскалирует человеку при неуверенности. MVP, а не production, но с теми же архитектурными решениями.

## 2. Зачем этот проект

Закрывает ~70–80% требований вакансии одним сквозным кейсом:
- архитектура мультиагентной системы, RAG, управление состояниями, оркестрация;
- workflow-система, многошаговые диалоги, интеграции с внутренними сервисами;
- LLM в бизнес-процессах: контекст, внешние инструменты, надёжное выполнение операций;
- декомпозиция, ADR, координация;
- качество и стабильность: наблюдаемость, тестирование, обработка ошибок, безопасное внедрение;
- проверка гипотез и выбор подхода с учётом бизнес-эффекта и затрат.

## 3. Scope

### В MVP (делаем)
- Оркестратор на state machine (LangGraph или собственный FSM).
- 4 агента: Router/Triage, Knowledge/RAG, Action/Tool, Escalation/QA.
- Многошаговый диалог с сохранением состояния и слотов.
- Mock внутренних сервисов на FastAPI: get_order, check_refund_eligibility, create_refund, cancel_order.
- RAG по политикам/FAQ/инструкциям с цитатами и fallback "не знаю → эскалация".
- Наблюдаемость: OpenTelemetry-трейсы, Langfuse/Phoenix, метрики latency/cost/success/escalation.
- Тестирование: unit, integration, e2e, golden dataset + evals.
- Безопасное внедрение: feature flags, shadow mode, canary, версионирование промптов, rollback, human handoff.
- Экономика: routing моделей (small для классификации, large для ответа), отчёт cost per ticket.
- Веб-чат (минимальный UI) + REST API.

### Вне MVP (честно указываем как roadmap)
- Реальная CRM/OMS, production HA, полноценная ИБ и комплаенс, fine-tuning, мультимодальность, SSO, multi-tenant, SLA.

## 4. Архитектура (высокоуровневая)

    Пользователь
        |
        v
    [ Web Chat UI ] --REST/WebSocket--> [ API Gateway (FastAPI) ]
                                                |
                                                v
                                    [ Orchestrator / Workflow Engine ]
                                     (LangGraph / FSM + checkpointing)
                                                |
              +-----------------+---------------+-----------------+
              |                 |               |                 |
              v                 v               v                 v
        [ Router/Triage ]  [ Knowledge/RAG ] [ Action/Tool ] [ Escalation/QA ]
              |                 |               |                 |
              |                 v               v                 v
              |          [ Vector DB ]   [ Mock Services ]   [ Guardrails ]
              |          pgvector/Qdrant  get_order,          confidence,
              |                           check_refund,       policy check,
              |                           create_refund,      PII check
              |                           cancel_order
              |                 |               |
              +-----------------+-------+-------+
                                        |
                                        v
                            [ State Store (Postgres + Redis) ]
                                        |
                                        v
                        [ Observability: OTel + Langfuse + metrics ]

## 5. Агенты и зоны ответственности

### Router / Triage
- Вход: текст обращения + история диалога.
- Выход: intent (order_status | refund | cancel | faq | other), confidence, выбранный сценарий.
- Модель: small/cheap. Fallback: keyword rules + эскалация при низкой уверенности.

### Knowledge / RAG Agent
- Поиск по политикам возврата, доставки, FAQ.
- Обязательные цитаты источников в ответе.
- Если релевантность ниже порога — не отвечает, а передаёт в эскалацию.
- Индекс: pgvector или Qdrant, chunking с overlap, метаданные (версия политики, дата).

### Action / Tool Agent
- Вызывает mock-сервисы через типизированные tools (OpenAPI).
- Слоты: order_id, reason, refund_amount, confirmation.
- Идемпотентность (idempotency key), таймауты, retry с backoff, circuit breaker.
- Никаких необратимых действий без явного подтверждения пользователя.

### Escalation / QA Agent
- Проверяет уверенность, groundedness, нарушения guardrails, PII.
- Решает: ответить, переспросить, эскалировать человеку.
- Формирует summary тикета для оператора.

## 6. Workflow / состояния

    intake -> classify -> (faq | order_status | refund | cancel | other)
    faq:        retrieve -> answer_with_citations -> done
    order_status: collect_slots -> tool_get_order -> answer -> done
    refund:     retrieve_policy -> collect_slots -> tool_check_eligibility
                -> confirm_with_user -> tool_create_refund -> summarize -> done
    cancel:     collect_slots -> confirm_with_user -> tool_cancel_order -> summarize -> done
    любое:      low_confidence | tool_failure | policy_violation -> escalate -> done

- Каждый переход — отдельный шаг с трейсом.
- Checkpoint после каждого шага в Postgres; горячее состояние — в Redis.
- Диалог можно продолжить после рестарта сервиса.
- Явные терминальные состояния: done, escalated, abandoned.

## 7. Управление состоянием и слотами

- Session: user_id, conversation_id, locale, channel.
- Slots: order_id, reason, refund_amount, confirmation_flag.
- Dialogue history с ролями и tool-результатами.
- Версия промптов и версия агента фиксируются в checkpoint для воспроизводимости.
- TTL сессии, ручной сброс, миграции схемы состояния.

## 8. Интеграции (mock-сервисы)

- FastAPI + OpenAPI-схема, контрактные тесты (schemathesis/pytest).
- Эндпоинты: GET /orders/{id}, POST /refunds/eligibility, POST /refunds, POST /orders/{id}/cancel.
- Idempotency-Key, retries, timeout policy, circuit breaker, маппинг ошибок в понятные сообщения агенту.
- Отдельный "chaos" режим: управляемые сбои для демонстрации fallback и эскалации.

## 9. RAG

- Источники: политика возврата, условия доставки, FAQ, скрипты поддержки.
- Ingestion: парсинг → chunking → embeddings → upsert с метаданными.
- Retrieval: hybrid (BM25 + vector), rerank, top-k, порог релевантности.
- Ответ всегда с цитатами; при недостатке контекста — эскалация, не галлюцинация.
- Версионирование индекса: можно откатить на предыдущую версию политики.

## 10. Наблюдаемость

- OpenTelemetry: трейс на диалог, спан на шаг, атрибуты agent, tool, model, tokens, cost.
- Langfuse/Phoenix: просмотр промптов, ответов, tool-calls.
- Метрики: latency p50/p95, success rate, escalation rate, tool error rate, cost per ticket, tokens per step.
- Логи структурированные, без PII.
- Дашборд: воронка сценариев, топ причин эскалации, стоимость по интентам.

## 11. Тестирование и evals

- Unit: агенты, парсеры, guardrails.
- Integration: оркестратор + mock-сервисы + vector DB.
- E2E: 10–15 сценариев диалогов (happy path + сбои).
- Golden dataset: ~100 обращений с эталонными ответами/действиями; метрики — с доверительными интервалами.
- Метрики evals: intent accuracy, groundedness, tool-call correctness, escalation precision, answer helpfulness (LLM-as-judge + ручная проверка выборки).
- Регрессионные прогоны при изменении промптов/моделей.

## 12. Безопасное внедрение изменений

- Версионирование промптов и конфигов агентов.
- Feature flags: включение новой версии агента на % трафика.
- Shadow mode: новая версия отвечает "в тень", сравниваем с текущей.
- Canary: 5% → 25% → 100% с автооткатом по метрикам.
- Rollback промптов/индекса/агента за одну команду.
- Human-in-the-loop для необратимых действий на старте.

## 13. Экономика и гипотезы

Проверяем 2–3 гипотезы с числами:
- H1: RAG vs no-RAG → рост groundedness и снижение галлюцинаций при умеренном росте latency.
- H2: small model для Router vs large → экономия стоимости без падения intent accuracy.
- H3: hybrid retrieval vs vector-only → рост качества ответов по golden set.
Отчёт: таблица cost / quality / latency по вариантам + вывод, что выбрано и почему.

## 14. Демо-сценарий (5 минут)

1. "Где мой заказ?" → Router → Action-агент достаёт order_id → get_order → ответ со статусом.
2. "Хочу вернуть товар" → RAG достаёт политику возврата с цитатой → check_refund_eligibility → агент предлагает шаги.
3. Пользователь передумал → состояние сохраняется, диалог продолжается без потери контекста.
4. Tool падает (chaos-режим) → retry → fallback → эскалация оператору с summary.
5. Показать: трейс диалога, eval-отчёт, дашборд стоимости, feature flag с включением новой версии агента.

## 15. Структура репозитория

Структура репозитория описана в одном месте — [docs/architecture.md, раздел 19](docs/architecture.md#19-структура-репозитория). Она отличается от раннего наброска: CI — GitHub Actions в корне репозитория, compose-файлы и Makefile в корне, семь ADR вместо четырёх. Все отличия перечислены в [разделе 24 того же документа](docs/architecture.md#24-отличия-от-aboutmd).

## 16. Milestones / бэклог

- M1 (неделя 1): каркас API, оркестратор, state store, mock-сервисы, happy path order_status.
- M2 (неделя 2): RAG, Knowledge-агент, цитаты, порог релевантности.
- M3 (неделя 3): Action-агент, refund/cancel, идемпотентность, retries, guardrails, эскалация.
- M4 (неделя 4): наблюдаемость (OTel + Langfuse), метрики, дашборд.
- M5 (неделя 5): тесты, golden set, evals, отчёт по гипотезам и стоимости.
- M6 (неделя 6): feature flags, shadow/canary, демо-видео, README и ADR.

## 17. Метрики успеха MVP

- Success rate автономных сценариев ≥ 70% на golden set.
- Escalation precision ≥ 85% (эскалируем тогда, когда нужно).
- Tool error rate обработан без падения диалога ≥ 95%.
- Groundedness ответов RAG ≥ 90% по ручной выборке.
- p95 latency ответа ≤ 5 c.
- Cost per resolved ticket ниже, чем у "large model always" варианта, при сопоставимом качестве.

## 18. Roadmap до production

- Auth, RBAC, PII-редакция, rate limiting, аудит-лог.
- HA, горизонтальное масштабирование, очереди, backpressure.
- Реальные CRM/OMS, контракты SLA, retry-политики на стороне интеграций.
- Security: SAST, SCA, сканирование контейнеров, секретов.
- CI/CD: сборка образа, registry, staging → prod с manual approval, smoke-тесты, автооткат.
- Расширение evals, drift detection, регулярные регрессии моделей.
- Мультиязычность, мультимодальность (голос/изображения).

## 19. Как презентовать работодателю

1. GitHub-репозиторий с README: архитектура, ADR, запуск, ограничения MVP.
2. 5-минутное видео-демо по сценарию из раздела 14.
3. Eval-отчёт: golden set, метрики, сравнение гипотез, стоимость.
4. Скриншоты трейса и дашборда наблюдаемости.
5. План развития до production (раздел 18).
6. Фраза на интервью: "Я собрал уменьшенную версию вашей системы: не production, но с теми же архитектурными решениями и с честно очерченными границами MVP".

## 20. Риски и как их снимаем

- Слишком широкий scope → жёсткий MVP, всё остальное в roadmap.
- Галлюцинации RAG → цитаты, порог релевантности, эскалация вместо ответа.
- Нестабильные интеграции → идемпотентность, retries, circuit breaker, chaos-тесты.
- Рост стоимости LLM → routing моделей, кэш, отчёт cost per ticket.
- Сложность отладки → трейсы по каждому шагу, версионирование промптов и агентов.