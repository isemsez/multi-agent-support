"""`Router`: модель решает, когда она уверена; ключевые слова отвечают, когда нет."""

from __future__ import annotations

from app.agents.router import RouterAgent
from app.llm.fake import FakeLlm
from app.llm.types import LlmUnavailableError
from app.orchestrator.state import HistoryMessage
from app.prompts import PromptRegistry

HISTORY = [
    HistoryMessage(role="user", content="Здравствуйте"),
    HistoryMessage(role="assistant", content="Чем помочь?"),
]


def router(fake: FakeLlm) -> RouterAgent:
    return RouterAgent(fake, PromptRegistry())


async def test_a_sure_model_decides() -> None:
    fake = FakeLlm().decides(
        "router",
        {
            "intent": "refund",
            "confidence": 0.93,
            "order_id": "ORD-1001",
            "reason": "Не подошёл размер",
            "amount": None,
        },
    )

    result = await router(fake).classify("Хочу вернуть заказ ORD-1001", HISTORY)

    assert (result.intent, result.source, result.confidence) == ("refund", "llm", 0.93)
    assert (result.order_id, result.reason) == ("ORD-1001", "Не подошёл размер")
    assert (result.model, result.prompt) == ("fake-router", "router.classify@1")
    request = fake.requests[0]
    assert request.schema_name == "RouterDecision"
    assert "USER: Здравствуйте" in request.messages[-1]["content"]
    assert "Обращение клиента: Хочу вернуть заказ ORD-1001" in request.messages[-1]["content"]


async def test_a_bare_order_number_is_normalized() -> None:
    fake = FakeLlm().decides(
        "router", {"intent": "order_status", "confidence": 0.9, "order_id": "1001"}
    )

    result = await router(fake).classify("где заказ 1001", HISTORY)

    assert result.order_id == "ORD-1001"


async def test_an_unsure_model_gives_way_to_the_keywords() -> None:
    fake = FakeLlm().decides("router", {"intent": "faq", "confidence": 0.4})
    agent = router(fake)

    agrees = await agent.classify("Как вернуть деньги?", HISTORY)
    disagrees = await agent.classify("Хочу вернуть товар", HISTORY)

    # Уверенность правил по ключевым словам никогда не выше их порога.
    assert (agrees.intent, agrees.source, agrees.confidence) == ("faq", "keywords", 0.55)
    assert (disagrees.intent, disagrees.source, disagrees.confidence) == (
        "refund",
        "keywords",
        0.55,
    )


async def test_a_model_that_fails_leaves_the_work_to_the_keywords() -> None:
    fake = FakeLlm().fail("router", LlmUnavailableError("down"))

    result = await router(fake).classify("Где мой заказ?", HISTORY)

    assert (result.intent, result.source, result.confidence) == ("order_status", "keywords", 0.55)
    assert (result.model, result.prompt) == (None, None)
    assert fake.calls[0].error is not None


async def test_no_rules_and_no_model_is_other() -> None:
    fake = FakeLlm().fail("router", LlmUnavailableError("down"))

    result = await router(fake).classify("Напишите рецепт борща", HISTORY)

    assert (result.intent, result.confidence, result.wants_human) == ("other", 0.0, False)


async def test_asking_for_a_human_is_heard_even_when_the_model_missed_it() -> None:
    fake = FakeLlm().decides("router", {"intent": "faq", "confidence": 0.9, "wants_human": False})

    result = await router(fake).classify("Позовите оператора, сколько я буду ждать?", HISTORY)

    assert result.wants_human is True


async def test_only_the_last_six_spoken_messages_reach_the_prompt() -> None:
    fake = FakeLlm().decides("router", {"intent": "faq", "confidence": 0.9})
    history = [
        *(HistoryMessage(role="user", content=f"сообщение {n}") for n in range(8)),
        HistoryMessage(role="tool", content="tool output"),
        HistoryMessage(role="assistant", content="последнее"),
    ]

    await router(fake).classify("вопрос", history)

    prompt = fake.requests[0].messages[-1]["content"]
    # Произнесено девять сообщений: последние шесть — пять сообщений клиента и финальный ответ.
    assert "USER: сообщение 3\n" in prompt
    assert "сообщение 2" not in prompt
    assert "ASSISTANT: последнее" in prompt
    assert "tool output" not in prompt
