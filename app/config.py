"""Настройки приложения: переменные окружения и `.env`."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Увеличивать при изменении топологии графа; сохранённый interrupt другой версии не возобновляется.
GRAPH_VERSION = 1
#: Увеличивать при изменении формы состояния диалога; старые чекпоинты мигрируют при загрузке.
STATE_SCHEMA_VERSION = 1


class RateLimits(BaseModel):
    """Лимиты запросов. Каждый превышенный лимит отвечает 429."""

    messages_per_minute_per_conversation: int = 30
    max_turns_per_conversation: int = 200
    conversations_per_minute_per_ip: int = 10
    turns_per_minute_per_ip: int = 60
    max_llm_calls_per_turn: int = 8


class Budget(BaseModel):
    """Потолки расходов в USD, проверяются до запуска графа."""

    max_cost_per_conversation_usd: float = 0.50
    max_cost_per_hour_usd: float = 5.00
    #: Для воркера тени — на его собственный час. Повторный прогон тратит на
    #: модели, как и ход, но не записывает ход, который засчитал бы потолок сервиса.
    max_shadow_cost_per_hour_usd: float = 5.00


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
        # Пустой `DEEPSEEK_API_KEY=` в скопированном `.env.example` значит,
        # что ключа нет. Будь он прочитан как ключ, каждый ход уходил бы к
        # модели и падал бы на аутентификации вместо правил по ключевым словам.
        env_ignore_empty=True,
    )

    environment: Literal["dev", "demo", "test"] = "dev"
    log_level: str = "INFO"
    #: `json` для сборщика, `console` для человека, читающего терминал.
    log_format: Literal["json", "console"] = "json"
    service_name: str = "support-bot"

    # Где сервер слушает. Наружу выставляется на 127.0.0.1 на хосте; в контейнере — 0.0.0.0.
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    # Где воркер тени отвечает на `/healthz` и `/metrics` (`python -m app.rollout.worker`).
    shadow_port: int = 8003

    # Хранилище
    database_url: str = "postgresql+psycopg://support:support@localhost:5432/support_bot"
    db_pool_size: int = 5
    redis_url: str = "redis://localhost:6379/0"

    # Провайдеры LLM, все совместимы с OpenAI. DeepSeek идёт через роутер routerai.ru:
    # ключ принадлежит роутеру, а тильда — часть id, под которым он перечисляет модели.
    llm_base_url: str = "https://routerai.ru/api/v1"
    llm_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("DEEPSEEK_API_KEY", "LLM_API_KEY")
    )
    model_small: str = "~deepseek/deepseek-v4-flash-latest"
    model_large: str = "~deepseek/deepseek-v4-pro-latest"
    # Модель Ollama для гипотезы H2. Не задана — значит, локальный вариант роутера выключен.
    local_small_model: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    embedding_dim: int = 1024
    llm_timeout_seconds: float = 30.0

    # Mock-сервисы
    orders_service_url: str = "http://localhost:8001"
    refunds_service_url: str = "http://localhost:8002"

    # Интерфейс оператора и сбои
    admin_enabled: bool = True
    admin_token: SecretStr | None = None
    chaos_enabled: bool = True

    # Наблюдаемость
    tracing_enabled: bool = False
    otlp_endpoint: str = "http://localhost:6006/v1/traces"
    # Где посмотреть, что произошло; интерфейс оператора ставит на них ссылки.
    phoenix_url: str = "http://localhost:6006"
    grafana_url: str = "http://localhost:3000"
    grafana_dashboard: str = "support-bot-overview"
    prometheus_url: str = "http://localhost:9090"

    limits: RateLimits = RateLimits()
    budget: Budget = Budget()

    @property
    def checkpoint_dsn(self) -> str:
        """DSN для чекпоинтера LangGraph: та же база данных, но без драйвера SQLAlchemy."""
        return self.database_url.replace("+psycopg", "", 1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    """Сбросить кэшированные настройки; тесты вызывают это после изменения окружения."""
    get_settings.cache_clear()
