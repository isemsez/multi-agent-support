"""Action: slots from the text, and the reading of an answer that the rules found unclear."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from app.agents.router import dialogue
from app.guardrails.injection import looks_like_injection
from app.llm.types import LlmClient, LlmError
from app.orchestrator.rules import ORDER_ID, extract_amount, extract_order_id, read_confirmation
from app.orchestrator.state import Confirmation, HistoryMessage, Intent, PendingAction, Slots
from app.prompts import PromptRegistry

#: An answer the model is not sure about is not an answer.
MIN_READING_CONFIDENCE = 0.7
REASON_LENGTH = 200


class ExtractedSlots(BaseModel):
    reason: str | None = None


class ConfirmationReading(BaseModel):
    decision: Literal["confirm", "decline", "modify", "other"]
    confidence: float = Field(ge=0, le=1)


#: A reason is said in words: a number, a yes or a no is not one.
NOT_A_REASON = re.compile(r"\d+|да|нет|ok|yes|no", re.IGNORECASE)


def spoken_reason(text: str) -> str | None:
    """The message as a reason, without the order it may name; `None` when nothing is left."""
    cleaned = ORDER_ID.sub("", text).strip(" ,.;:–—")
    if len(cleaned) < 4 or NOT_A_REASON.fullmatch(cleaned):
        return None
    return cleaned[:REASON_LENGTH]


class ActionAgent:
    def __init__(self, llm: LlmClient, prompts: PromptRegistry) -> None:
        self._llm = llm
        self._prompts = prompts

    async def fill_slots(
        self,
        text: str,
        intent: Intent,
        slots: Slots,
        history: Sequence[HistoryMessage],
        *,
        answering: bool = False,
    ) -> Slots:
        """Patterns first, always. Only the reason of a refund needs the model.

        `answering` says that the text is an answer to the question about the reason.
        """
        found = {"order_id": extract_order_id(text), "amount": extract_amount(text)}
        filled = slots.model_copy(
            update={key: value for key, value in found.items() if value is not None}
        )
        if intent != "refund" or filled.reason:
            return filled
        prompt = self._prompts.render("action.extract_slots", text=text, history=dialogue(history))
        try:
            extracted = await self._llm.structured(
                prompt.messages,
                ExtractedSlots,
                role="slot",
                prompt_id=f"action.extract_slots@{prompt.version}",
            )
        except LlmError:
            # Without a model, the words said in answer to the question are the reason.
            spoken = spoken_reason(text) if answering else None
            return filled.model_copy(update={"reason": spoken})
        reason = extracted.reason.strip() if extracted.reason else ""
        return filled.model_copy(update={"reason": reason[:REASON_LENGTH] or None})

    async def read_confirmation(self, text: str, pending: PendingAction) -> Confirmation:
        """Rules first; the model only when they could not tell, and never against them."""
        by_rules = read_confirmation(text, pending)
        if by_rules is not None:
            return by_rules
        unclear = Confirmation(decision="unclear", source="llm")
        if looks_like_injection(text):
            return unclear
        prompt = self._prompts.render("action.read_confirmation", action=pending.summary, text=text)
        try:
            reading = await self._llm.structured(
                prompt.messages,
                ConfirmationReading,
                role="slot",
                prompt_id=f"action.read_confirmation@{prompt.version}",
            )
        except LlmError:
            return unclear
        if reading.decision == "other" or reading.confidence < MIN_READING_CONFIDENCE:
            return unclear
        return Confirmation(
            decision=reading.decision,
            fingerprint=pending.fingerprint if reading.decision == "confirm" else None,
            source="llm",
        )
