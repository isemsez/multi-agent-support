"""Построить векторный и полнотекстовый индекс из data/knowledge.

Использование: `python -m app.rag.ingest` (также `make ingest`). Повторный запуск дёшев:
документ с неизменным содержимым пропускается, и его текущее состояние активации не трогается.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_DNS, UUID, uuid5

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.rag.chunking import KnowledgeDocument, chunk_document, parse_document
from app.rag.embeddings import Embedder, OllamaEmbedder
from app.rag.versions import activate, index_status
from app.runtime import run_async
from app.state.db import Database
from app.state.models import RagChunk, RagDocument, RagIndexVersion

KNOWLEDGE_DIR = Path("data/knowledge")
CHUNK_NAMESPACE = uuid5(NAMESPACE_DNS, "multi-agent-support.rag.chunk")


def chunk_id(doc_id: str, version: str, position: int) -> UUID:
    """Детерминированный: повторная загрузка перезаписывает ту же строку, а не плодит дубликаты."""
    return uuid5(CHUNK_NAMESPACE, f"{doc_id}:{version}:{position}")


@dataclass(slots=True)
class IngestReport:
    doc_id: str
    version: str
    chunks: int
    # indexed: новая версия; rebuilt: изменено содержимое; unchanged: контрольная сумма та же
    status: str


async def index_document(
    session: AsyncSession, document: KnowledgeDocument, embedder: Embedder
) -> IngestReport:
    doc_id, version = document.doc_id, document.version
    existing = await session.get(RagIndexVersion, (doc_id, version))
    if existing is not None and existing.checksum == document.checksum:
        return IngestReport(
            doc_id, version, await _chunk_count(session, doc_id, version), "unchanged"
        )

    chunks = chunk_document(document)
    vectors = await embedder.embed([chunk.embedding_input for chunk in chunks])
    await session.execute(
        delete(RagChunk).where(RagChunk.doc_id == doc_id, RagChunk.version == version)
    )
    # Строки документа и версии создаются первыми: каждый чанк ссылается на них.
    if await session.get(RagDocument, doc_id) is None:
        session.add(
            RagDocument(doc_id=doc_id, title=document.title, source_path=document.source_path)
        )
    if existing is None:
        session.add(
            RagIndexVersion(
                doc_id=doc_id, version=version, is_active=False, checksum=document.checksum
            )
        )
        status = "indexed"
    else:
        existing.checksum = document.checksum
        status = "rebuilt"
    await session.flush()
    session.add_all(
        RagChunk(
            chunk_id=chunk_id(doc_id, version, chunk.position),
            doc_id=doc_id,
            version=version,
            position=chunk.position,
            heading_path=chunk.heading_path,
            content=chunk.content,
            embedding=vector,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    )
    # Версия, помеченная активной в front matter, становится той, которую видят читатели.
    if document.active:
        await activate(session, doc_id, version, by="ingest")
    await session.commit()
    return IngestReport(doc_id, version, len(chunks), status)


async def _chunk_count(session: AsyncSession, doc_id: str, version: str) -> int:
    stmt = (
        select(func.count())
        .select_from(RagChunk)
        .where(RagChunk.doc_id == doc_id, RagChunk.version == version)
    )
    return int((await session.execute(stmt)).scalar_one())


async def ingest_directory(
    session: AsyncSession, directory: Path, embedder: Embedder
) -> list[IngestReport]:
    # Вызовы файловой системы не блокируют цикл событий, пока считаются эмбеддинги.
    paths = await asyncio.to_thread(lambda: sorted(directory.glob("*.md")))
    if not paths:
        raise FileNotFoundError(f"no .md documents in {directory}")
    reports = []
    for path in paths:
        raw = await asyncio.to_thread(path.read_text, encoding="utf-8")
        document = parse_document(raw, str(path))
        reports.append(await index_document(session, document, embedder))
    return reports


def build_embedder(settings: Settings) -> OllamaEmbedder:
    return OllamaEmbedder(
        settings.ollama_base_url, settings.embedding_model, settings.embedding_dim
    )


async def _run(directory: Path, settings: Settings) -> list[dict[str, Any]]:
    database = Database.connect(settings.database_url)
    embedder = build_embedder(settings)
    try:
        async with database.session() as session:
            reports = await ingest_directory(session, directory, embedder)
            for report in reports:
                print(f"{report.doc_id} v{report.version}: {report.status}, {report.chunks} chunks")
            await session.rollback()
            return await index_status(session)
    finally:
        await embedder.close()
        await database.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index the knowledge base")
    parser.add_argument("--dir", type=Path, default=KNOWLEDGE_DIR)
    args = parser.parse_args(argv)
    status = run_async(_run(args.dir, get_settings()))
    for row in status:
        state = "active" if row["is_active"] else "inactive"
        print(f"  {row['doc_id']} v{row['version']}: {state}, {row['chunks']} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
