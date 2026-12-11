"""Integration tests of the knowledge index: ingestion, search, version rollback."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import select

from app.rag.embeddings import FakeEmbedder, OllamaEmbedder
from app.rag.ingest import IngestReport, ingest_directory
from app.rag.retrieve import LEXICAL_MATCH_BONUS, RetrievalConfig, RetrievalResult, Retriever
from app.rag.versions import IndexVersionError, activate, index_status, rollback
from app.state.db import Database
from app.state.models import RagChunk

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge"

pytestmark = pytest.mark.integration


@pytest.fixture
async def rag_index(db: Database) -> AsyncIterator[list[IngestReport]]:
    async with db.session() as session:
        yield await ingest_directory(session, KNOWLEDGE_DIR, FakeEmbedder())


async def search(
    db: Database, query: str, config: RetrievalConfig | None = None
) -> RetrievalResult:
    async with db.session() as session:
        return await Retriever(FakeEmbedder(), config).search(session, query)


def best_cosine(result: RetrievalResult) -> float:
    return max(chunk.cosine for chunk in result.chunks)


async def test_ingest_indexes_the_whole_corpus(rag_index: list[IngestReport]) -> None:
    assert {(r.doc_id, r.version, r.status) for r in rag_index} == {
        ("delivery_policy", "1", "indexed"),
        ("faq", "1", "indexed"),
        ("refund_policy", "1", "indexed"),
        ("refund_policy", "2", "indexed"),
        ("support_scripts", "1", "indexed"),
    }
    assert sum(report.chunks for report in rag_index) == 35


async def test_second_ingest_changes_nothing(db: Database, rag_index: list[IngestReport]) -> None:
    async with db.session() as session:
        reports = await ingest_directory(session, KNOWLEDGE_DIR, FakeEmbedder())
        chunks = len((await session.execute(select(RagChunk))).scalars().all())

    assert {report.status for report in reports} == {"unchanged"}
    assert chunks == 35


async def test_active_versions_follow_front_matter(
    db: Database, rag_index: list[IngestReport]
) -> None:
    async with db.session() as session:
        status = await index_status(session)
    active = {(row["doc_id"], row["version"]) for row in status if row["is_active"]}

    assert active == {
        ("delivery_policy", "1"),
        ("faq", "1"),
        ("refund_policy", "2"),
        ("support_scripts", "1"),
    }


async def test_search_finds_the_policy_by_word_forms(
    db: Database, rag_index: list[IngestReport]
) -> None:
    result = await search(db, "в течение какого срока можно вернуть товар")

    top = {(chunk.doc_id, chunk.version, tuple(chunk.heading_path)) for chunk in result.chunks[:3]}
    assert (
        "refund_policy",
        "2",
        ("Политика возврата товаров, редакция 2", "Сроки возврата"),
    ) in top
    assert result.below_threshold is False
    # Every content word of the question is in the base: that vouches for the best match.
    assert result.relevance == pytest.approx(best_cosine(result) + LEXICAL_MATCH_BONUS, abs=1e-4)


async def test_a_full_lexical_match_does_not_make_a_question_relevant_on_its_own(
    db: Database, rag_index: list[IngestReport]
) -> None:
    """All the words of this question are in one chunk — a chunk about delivery, on the stems of
    "два" and "плюс". Taken for proof, it scored 1.0 with a real model: above every threshold."""
    result = await search(db, "Сколько будет два плюс два?")

    assert result.below_threshold is True
    assert result.relevance == pytest.approx(best_cosine(result) + LEXICAL_MATCH_BONUS, abs=1e-4)


async def test_without_the_lexical_search_the_score_is_the_vector_match_alone(
    db: Database, rag_index: list[IngestReport]
) -> None:
    result = await search(
        db, "в течение какого срока можно вернуть товар", RetrievalConfig(mode="vector")
    )

    assert result.mode == "vector"
    assert result.relevance == pytest.approx(best_cosine(result), abs=1e-4)


async def test_exact_term_lookup_uses_the_simple_configuration(
    db: Database, rag_index: list[IngestReport]
) -> None:
    result = await search(db, "CVV-код")

    assert result.chunks, "a rare exact token should be found lexically"
    assert result.chunks[0].doc_id in {"faq", "support_scripts"}


async def test_out_of_domain_question_is_below_threshold(
    db: Database, rag_index: list[IngestReport]
) -> None:
    result = await search(db, "рецепт борща на зиму")

    assert result.below_threshold is True


async def test_vector_only_mode_still_finds_the_policy(
    db: Database, rag_index: list[IngestReport]
) -> None:
    result = await search(db, "срок возврата товара", RetrievalConfig(mode="vector"))

    assert result.mode == "vector"
    assert result.chunks[0].doc_id == "refund_policy"
    assert result.chunks[0].lexical_rank is None


async def test_rollback_switches_the_active_version_and_back(
    db: Database, rag_index: list[IngestReport]
) -> None:
    async with db.session() as session:
        previous = await rollback(session, "refund_policy", by="test")
        await session.commit()
    rolled = await search(db, "срок возврата товара")

    assert previous == "1"
    assert {chunk.version for chunk in rolled.chunks if chunk.doc_id == "refund_policy"} == {"1"}

    async with db.session() as session:
        restored = await rollback(session, "refund_policy", by="test")
        await session.commit()
    assert restored == "2"


async def test_activate_unknown_version_is_rejected(
    db: Database, rag_index: list[IngestReport]
) -> None:
    async with db.session() as session:
        with pytest.raises(IndexVersionError) as error:
            await activate(session, "refund_policy", "9", by="test")
    assert error.value.code == "NOT_INDEXED"


async def test_rollback_needs_another_version(db: Database, rag_index: list[IngestReport]) -> None:
    async with db.session() as session:
        with pytest.raises(IndexVersionError) as error:
            await rollback(session, "delivery_policy", by="test")
    assert error.value.code == "NOTHING_TO_ROLL_BACK"


@pytest.mark.skipif(
    not __import__("os").environ.get("RUN_OLLAMA_TESTS"),
    reason="needs a local Ollama; set RUN_OLLAMA_TESTS=1",
)
async def test_real_embeddings_find_the_policy(db: Database) -> None:
    from app.config import Settings

    settings = Settings(_env_file=None)
    embedder = OllamaEmbedder(
        settings.ollama_base_url, settings.embedding_model, settings.embedding_dim
    )
    try:
        async with db.session() as session:
            await ingest_directory(session, KNOWLEDGE_DIR, embedder)
            result = await Retriever(embedder).search(
                session, "в течение какого срока можно вернуть товар"
            )
    finally:
        await embedder.close()

    assert result.chunks[0].doc_id == "refund_policy"
    assert result.below_threshold is False
