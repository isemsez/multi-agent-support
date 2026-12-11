"""Application settings: environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Bump when graph topology changes; a stored interrupt from another version is not resumed.
GRAPH_VERSION = 1
#: Bump when the shape of the conversation state changes; old checkpoints are migrated on load.
STATE_SCHEMA_VERSION = 1


class RateLimits(BaseModel):
    """Request limits. Every limit answers 429 when exceeded."""

    messages_per_minute_per_conversation: int = 30
    max_turns_per_conversation: int = 200
    conversations_per_minute_per_ip: int = 10
    turns_per_minute_per_ip: int = 60
    max_llm_calls_per_turn: int = 8


class Budget(BaseModel):
    """Spend ceilings in USD, checked before the graph runs."""

    max_cost_per_conversation_usd: float = 0.50
    max_cost_per_hour_usd: float = 5.00
    #: Of the shadow worker, for its own hour. A replay spends on models as a turn does, and
    #: writes no turn that the ceiling above could count.
    max_shadow_cost_per_hour_usd: float = 5.00


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
        # `DEEPSEEK_API_KEY=` in a copied `.env.example` means no key: read as one, every turn
        # would go to the model and fail on authentication instead of the keyword rules.
        env_ignore_empty=True,
    )

    environment: Literal["dev", "demo", "test"] = "dev"
    log_level: str = "INFO"
    #: `json` for a collector, `console` for a person reading a terminal.
    log_format: Literal["json", "console"] = "json"
    service_name: str = "support-bot"

    # Where the server listens. Published on 127.0.0.1 on the host; 0.0.0.0 in a container.
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    # Where the shadow worker answers `/healthz` and `/metrics` (`python -m app.rollout.worker`).
    shadow_port: int = 8003

    # Storage
    database_url: str = "postgresql+psycopg://support:support@localhost:5432/support_bot"
    db_pool_size: int = 5
    redis_url: str = "redis://localhost:6379/0"

    # LLM providers, all OpenAI-compatible. DeepSeek comes through the router routerai.ru: the
    # key is the router's, and the tilde is part of the id it lists the models under.
    llm_base_url: str = "https://routerai.ru/api/v1"
    llm_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("DEEPSEEK_API_KEY", "LLM_API_KEY")
    )
    model_small: str = "~deepseek/deepseek-v4-flash-latest"
    model_large: str = "~deepseek/deepseek-v4-pro-latest"
    # Ollama model for hypothesis H2. Unset means the local router variant is disabled.
    local_small_model: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    embedding_dim: int = 1024
    llm_timeout_seconds: float = 30.0

    # Mock services
    orders_service_url: str = "http://localhost:8001"
    refunds_service_url: str = "http://localhost:8002"

    # Admin and chaos
    admin_enabled: bool = True
    admin_token: SecretStr | None = None
    chaos_enabled: bool = True

    # Observability
    tracing_enabled: bool = False
    otlp_endpoint: str = "http://localhost:6006/v1/traces"
    # Where to look at what happened; the operator's console links to them.
    phoenix_url: str = "http://localhost:6006"
    grafana_url: str = "http://localhost:3000"
    grafana_dashboard: str = "support-bot-overview"
    prometheus_url: str = "http://localhost:9090"

    limits: RateLimits = RateLimits()
    budget: Budget = Budget()

    @property
    def checkpoint_dsn(self) -> str:
        """DSN for the LangGraph checkpointer: the same database without the SQLAlchemy driver."""
        return self.database_url.replace("+psycopg", "", 1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    """Drop the cached settings; tests call this after changing the environment."""
    get_settings.cache_clear()
