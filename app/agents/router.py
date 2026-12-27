"""Router: дешёвая модель классифицирует запрос; правила
по ключевым словам отвечают, когда модель не может."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.llm.types import LlmClient, LlmError
from app.orchestrator.rules import (
    KEYWORD_CONFIDENCE,
    extract_amount,
    extract_order_id,
    keyword_intent,
    wants_human,
)
from app.orchestrator.state import HistoryMessage, Intent, RouterResult
from app.prompts import PromptRegistry

#: Ниже этого значения intent модели сам по себе не
#: заслуживает доверия; вступают правила по ключевым словам.
MIN_CONFIDENCE = 0.6
HISTORY_MESSAGES = 6
HISTORY_CHARS = 400


class RouterDecision(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0, le=1)
    wants_human: bool = False
    order_id: str | None = None
    reason: str | None = None
    amount: float | None = None


def dialogue(
    history: Sequence[HistoryMessage], *, limit: int = HISTORY_MESSAGES
) -> list[dict[str, str]]:
    """Последние произнесённые в диалоге сообщения — так, как их показывает промпт."""
    spoken = [item for item in history if item.role in ("user", "assistant")]
    return [
        {"role": item.role, "content": item.content[:HISTORY_CHARS]} for item in spoken[-limit:]
    ]


class RouterAgent:
    def __init__(
        self, llm: LlmClient, prompts: PromptRegistry, *, min_confidence: float = MIN_CONFIDENCE
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._min_confidence = min_confidence

    async def classify(self, text: str, history: Sequence[HistoryMessage]) -> RouterResult:
        """Куда уходит запрос: по модели, когда та уверена, по ключевым словам — иначе."""
        model = await self._classify_with_model(text, history)
        if model is not None and model.confidence >= self._min_confidence:
            return model
        return self._by_keywords(text, model)

    async def _classify_with_model(
        self, text: str, history: Sequence[HistoryMessage]
    ) -> RouterResult | None:
        prompt = self._prompts.render("router.classify", text=text, history=dialogue(history))
        prompt_id = f"router.classify@{prompt.version}"
        try:
            decision = await self._llm.structured(
                prompt.messages, RouterDecision, role="router", prompt_id=prompt_id
            )
        except LlmError:
            # Недоступная или нечитаемая модель — не повод останавливать диалог.
            return None
        order_id = extract_order_id(decision.order_id) if decision.order_id else None
        return RouterResult(
            intent=decision.intent,
            confidence=decision.confidence,
            wants_human=decision.wants_human or wants_human(text),
            order_id=order_id,
            reason=_short(decision.reason),
            amount=decision.amount,
            source="llm",
            model=self._llm.model_for("router").model,
            prompt=prompt_id,
        )

    @staticmethod
    def _by_keywords(text: str, model: RouterResult | None) -> RouterResult:
        intent = keyword_intent(text)
        reason = model.reason if model is not None else None
        asked_human = wants_human(text) or (model is not None and model.wants_human)
        if intent is None:
            return RouterResult(
                intent="other",
                confidence=model.confidence if model is not None else 0.0,
                wants_human=asked_human,
                order_id=extract_order_id(text),
                reason=reason,
                amount=extract_amount(text),
                source="keywords",
            )
        # Уверенность правил никогда не выше порога, под которым они стоят.
        confidence = KEYWORD_CONFIDENCE
        if model is not None and model.intent == intent:
            confidence = max(KEYWORD_CONFIDENCE, min(model.confidence, MIN_CONFIDENCE))
        return RouterResult(
            intent=intent,
            confidence=confidence,
            wants_human=asked_human,
            order_id=extract_order_id(text),
            reason=reason,
            amount=extract_amount(text),
            source="keywords",
        )


def _short(reason: str | None) -> str | None:
    return reason.strip()[:200] if reason and reason.strip() else None
