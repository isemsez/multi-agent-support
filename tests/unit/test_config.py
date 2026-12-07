from __future__ import annotations

from app.config import Settings


def test_api_key_is_read_from_the_deepseek_variable(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    settings = Settings(_env_file=None)
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-test"
    assert "sk-test" not in repr(settings)


def test_nested_limits_come_from_double_underscore_variables(monkeypatch) -> None:
    monkeypatch.setenv("LIMITS__MAX_LLM_CALLS_PER_TURN", "3")
    settings = Settings(_env_file=None)
    assert settings.limits.max_llm_calls_per_turn == 3
    assert settings.limits.messages_per_minute_per_conversation == 30


def test_missing_env_file_and_empty_key_are_accepted() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_api_key is None
    assert settings.environment == "dev"


def test_an_empty_value_is_no_value(tmp_path, monkeypatch) -> None:
    """Found while following the instructions for a first run: `.env.example` ends its key
    lines with `=`. Read as they stood, the bot took an empty key for a key, went to the model
    on every turn and failed on authentication; the keyword rules never had a chance."""
    env = tmp_path / ".env"
    env.write_text("DEEPSEEK_API_KEY=\nADMIN_TOKEN=\n", encoding="utf-8")

    settings = Settings(_env_file=env)
    assert settings.llm_api_key is None
    assert settings.admin_token is None

    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("ADMIN_TOKEN", "")
    settings = Settings(_env_file=None)
    assert settings.llm_api_key is None
    assert settings.admin_token is None
