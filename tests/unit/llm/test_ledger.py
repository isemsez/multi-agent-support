"""Журнал на ход: лимиты вызовов, записи, итоги."""

from __future__ import annotations

import asyncio

import pytest

from app.llm.fake import FakeLlm
from app.llm.ledger import call_budget, current_ledger
from app.llm.types import ChatMessage, LlmBudgetError

MESSAGES: list[ChatMessage] = [{"role": "user", "content": "Где мой заказ?"}]


async def test_calls_inside_the_block_are_recorded_with_totals() -> None:
    fake = FakeLlm().says("router", "Короткий ответ")

    with call_budget(5) as ledger:
        await fake.complete(MESSAGES, role="router", prompt_id="router.classify")
        await fake.complete(MESSAGES, role="router")

    assert ledger.started == 2
    assert [record.prompt_id for record in ledger.records] == ["router.classify", None]
    assert ledger.usage.prompt_tokens == 2 * fake.calls[0].usage.prompt_tokens
    assert ledger.usage.completion_tokens == 2 * fake.calls[0].usage.completion_tokens
    assert ledger.cost_usd == 0.0


async def test_the_limit_refuses_the_next_call_before_it_is_made() -> None:
    fake = FakeLlm().says("router", "ok")

    with call_budget(2) as ledger:
        await fake.complete(MESSAGES, role="router")
        await fake.complete(MESSAGES, role="router")
        with pytest.raises(LlmBudgetError):
            await fake.complete(MESSAGES, role="router")

    assert ledger.started == 2
    assert len(ledger.records) == 2
    assert fake.count("router") == 2


async def test_the_ledger_ends_with_the_block() -> None:
    with call_budget(1):
        assert current_ledger() is not None

    assert current_ledger() is None


async def test_calls_from_parallel_tasks_share_one_ledger() -> None:
    # Узлы графа работают как задачи; лимит, который
    # перестал бы считать в них, не защитил бы ничего.
    fake = FakeLlm().says("router", "ok")

    with call_budget(5) as ledger:
        await asyncio.gather(*(fake.complete(MESSAGES, role="router") for _ in range(3)))

    assert ledger.started == 3
    assert len(ledger.records) == 3
