"""Структурированный вывод без штатного режима схемы: режим JSON, валидация и одна починка."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from app.llm.types import ChatMessage, LlmClient, LlmError, ModelRole

#: Первая попытка и одна починка. Больше попыток редко помогает и всегда стоит денег.
ATTEMPTS = 2
PROBLEM_LENGTH = 500

REPAIR_PROMPT = (
    "JSON оказался невалидным:\n{problem}\n\n"
    "Верни исправленный JSON-объект по той же схеме, без пояснений."
)


class StructuredOutputError(LlmError):
    """Модель несколько раз подряд не смогла вернуть JSON, соответствующий схеме."""

    def __init__(self, message: str, *, raw: str, problem: str) -> None:
        super().__init__(message)
        self.raw = raw
        self.problem = problem


def json_instruction(schema: type[BaseModel]) -> str:
    """Режим JSON требует в промпте слова «json» и описания ожидаемого объекта."""
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    return (
        "Ответь одним валидным JSON-объектом и ничем кроме него: без markdown, без пояснений.\n"
        f"Схема JSON: {schema_json}"
    )


def extract_json(text: str) -> Any:
    """Значение JSON в ответе модели: голое, в блоке кода или среди обычного текста."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`").removeprefix("json").strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in {text[:200]!r}")
    return json.loads(candidate[start : end + 1])


async def structured_call[T: BaseModel](
    llm: LlmClient,
    messages: Sequence[ChatMessage],
    schema: type[T],
    *,
    role: ModelRole,
    prompt_id: str | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
) -> T:
    """Запросить JSON, проверить по схеме, один раз починить и сдаться."""
    # Классификация должна воспроизводиться, поэтому структурированные
    # вызовы никогда не берут значение провайдера по умолчанию.
    temperature = 0.0 if temperature is None else temperature
    base = list(messages)
    instruction: ChatMessage = {"role": "system", "content": json_instruction(schema)}
    # Рядом с системным промптом, если он есть, чтобы инструкция читалась как часть задачи.
    base.insert(1 if base and base[0]["role"] == "system" else 0, instruction)
    repair: list[ChatMessage] = []
    raw, problem = "", "no answer"
    for _ in range(ATTEMPTS):
        result = await llm.complete(
            [*base, *repair],
            role=role,
            prompt_id=prompt_id,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        try:
            return schema.model_validate(extract_json(result.text))
        except ValueError as error:
            raw = result.text
            problem = _problem(error)
            repair = [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": REPAIR_PROMPT.format(problem=problem)},
            ]
    raise StructuredOutputError(
        f"{schema.__name__}: two attempts did not produce valid JSON, last problem: {problem}",
        raw=raw,
        problem=problem,
    )


def _problem(error: ValueError) -> str:
    return str(error)[:PROBLEM_LENGTH]
