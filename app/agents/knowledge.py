"""Knowledge: an answer written only from the found chunks, and a judge of whether it was."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from app.llm.types import ChatMessage, LlmClient, LlmError
from app.orchestrator.state import RetrievedChunk
from app.prompts import PromptRegistry


class Groundedness(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    unsupported: list[str] = Field(default_factory=list)


def context(chunks: Sequence[RetrievedChunk]) -> list[dict[str, str]]:
    """The chunks as both prompts show them: numbered, with a heading and a named source."""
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
    ) -> str:
        """Write the answer; with `emit` it is streamed and each piece passed on at once."""
        prompt = self._prompts.render("knowledge.answer", text=query, chunks=context(chunks))
        prompt_id = f"knowledge.answer@{prompt.version}"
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
        """Whether the answer follows from the chunks; unproven when the judge is away."""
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
            # No judge, no proof: the answer is treated as unproven.
            return Groundedness(verdict="unsupported", unsupported=["judge unavailable"])
