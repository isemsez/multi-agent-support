"""Knowledge: ответ, написанный только из найденных чанков, и судья того, так ли это.

Закрытая книга — для эксперимента: ответ пишется из того, что модель знает сама.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from app.llm.types import ChatMessage, LlmClient, LlmError
from app.orchestrator.state import RetrievedChunk
from app.prompts import PromptRegistry

#: Промпт закрытой книги: тот же консультант, но без базы знаний.
BARE_ANSWER = "knowledge.answer_bare"


class Groundedness(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    unsupported: list[str] = Field(default_factory=list)


def context(chunks: Sequence[RetrievedChunk]) -> list[dict[str, str]]:
    """Чанки так, как их показывают оба промпта: с номерами, заголовком и названным источником."""
    return [
        {
            "heading": " / ".join(chunk.heading_path[-1:]) or chunk.doc_id,
            "source": chunk.source,
            "content": chunk.content,
        }
        for chunk in chunks
    ]


class KnowledgeAgent:
    def __init__(self, llm: LlmClient, prompts: PromptRegistry) -> None:
        self._llm = llm
        self._prompts = prompts

    async def compose(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        emit: Callable[[str], None] | None = None,
        closed_book: bool = False,
    ) -> str:
        """Написать ответ; с `emit` он идёт потоком, и каждый кусочек передаётся сразу.

        Закрытая книга — базы, из которой можно отвечать, нет: модель пишет из того, что знает.
        """
        name = BARE_ANSWER if closed_book else "knowledge.answer"
        prompt = self._prompts.render(name, text=query, chunks=context(chunks))
        prompt_id = f"{name}@{prompt.version}"
        messages: Sequence[ChatMessage] = prompt.messages
        if emit is None:
            return (await self._llm.complete(messages, role="answer", prompt_id=prompt_id)).text
        text = ""
        async for chunk in self._llm.stream(messages, role="answer", prompt_id=prompt_id):
            if chunk.delta:
                text += chunk.delta
                emit(chunk.delta)
        return text

    async def judge(
        self, query: str, answer: str, chunks: Sequence[RetrievedChunk]
    ) -> Groundedness:
        """Следует ли ответ из чанков; когда судьи нет, ответ считается непроверенным."""
        prompt = self._prompts.render(
            "knowledge.groundedness", text=query, answer=answer, chunks=context(chunks)
        )
        try:
            return await self._llm.structured(
                prompt.messages,
                Groundedness,
                role="groundedness",
                prompt_id=f"knowledge.groundedness@{prompt.version}",
            )
        except LlmError:
            # Нет судьи — нет доказательства: ответ считается недоказанным.
            return Groundedness(verdict="unsupported", unsupported=["judge unavailable"])
