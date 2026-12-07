# Решения (ADR)

| ADR | Решение |
|---|---|
| [0001](0001-orchestrator-langgraph.md) | Оркестратор на LangGraph |
| [0002](0002-state-storage-postgres-redis.md) | Состояние в Postgres, короткоживущие данные в Redis |
| [0003](0003-rag-hybrid-retrieval.md) | Гибридный поиск в Postgres с порогом релевантности |
| [0004](0004-safe-rollout-feature-flags.md) | Безопасное внедрение: варианты, флаги, shadow, canary |
| [0005](0005-llm-access-openai-compatible.md) | DeepSeek и Ollama через OpenAI-compatible слой |
| [0006](0006-observability-openinference-otel.md) | Наблюдаемость на OpenTelemetry без привязки к вендору |
| [0007](0007-tests-without-real-llm.md) | Тесты без реальных моделей |

Правила: ADR не переписывается задним числом. Новое решение — новый ADR со ссылкой на заменённый.
