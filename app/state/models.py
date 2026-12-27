"""ORM-модели. Таблицы домена лежат рядом с таблицами чекпоинтов LangGraph в одной базе данных."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Computed,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PgUUID
from sqlalchemy.orm import Mapped, mapped_column

from app.state.db import Base

EMBEDDING_DIM = 1024


def _created() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


def _fk(target: str) -> Mapped[UUID]:
    return mapped_column(PgUUID(as_uuid=True), ForeignKey(target), nullable=False, index=True)


def _uuid_pk() -> Mapped[UUID]:
    return mapped_column(
        PgUUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[UUID] = _uuid_pk()
    user_id: Mapped[str] = mapped_column(String(128))
    locale: Mapped[str] = mapped_column(String(16), default="ru")
    channel: Mapped[str] = mapped_column(String(16), default="web")
    client_ip: Mapped[str | None] = mapped_column(String(64))
    # active | escalated | abandoned
    status: Mapped[str] = mapped_column(String(16), default="active", index=True)
    variant: Mapped[str] = mapped_column(String(64))
    current_scenario_id: Mapped[str | None] = mapped_column(String(64))
    unclear_count: Mapped[int] = mapped_column(Integer, default=0)
    turn_count: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(default=Decimal(0))
    created_at: Mapped[datetime] = _created()
    last_active_at: Mapped[datetime] = _created()
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[UUID] = _uuid_pk()
    conversation_id: Mapped[UUID] = _fk("conversations.id")
    turn_no: Mapped[int] = mapped_column(Integer)
    # user | assistant
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    # answer | question | fallback | escalation | receipt
    kind: Mapped[str | None] = mapped_column(String(32))
    meta: Mapped[dict[str, Any] | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = _created()


class TurnStat(Base):
    """Одна строка на живой ход; отсюда берутся отчёты о стоимости и окно canary."""

    __tablename__ = "turn_stats"

    id: Mapped[UUID] = _uuid_pk()
    conversation_id: Mapped[UUID] = _fk("conversations.id")
    scenario_id: Mapped[str | None] = mapped_column(String(64))
    turn_no: Mapped[int] = mapped_column(Integer)
    variant: Mapped[str] = mapped_column(String(64))
    intent: Mapped[str | None] = mapped_column(String(32))
    # answered | action_created | declined | clarified | fallback | escalated
    outcome: Mapped[str | None] = mapped_column(String(32))
    escalation_reason: Mapped[str | None] = mapped_column(String(64))
    latency_ms: Mapped[int] = mapped_column(Integer)
    # Время до первого видимого ответа: первый токен в `stream`, полный ответ в `strict`.
    ttfb_ms: Mapped[int | None] = mapped_column(Integer)
    qa_mode: Mapped[str | None] = mapped_column(String(16))
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(default=Decimal(0))
    tool_errors: Mapped[int] = mapped_column(Integer, default=0)
    models: Mapped[dict[str, Any] | None] = mapped_column(default=None)
    prompts: Mapped[dict[str, Any] | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = _created()

    __table_args__ = (Index("ix_turn_stats_created_at", "created_at"),)


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[UUID] = _uuid_pk()
    conversation_id: Mapped[UUID] = _fk("conversations.id")
    scenario_id: Mapped[str | None] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(String(64))
    summary: Mapped[dict[str, Any] | None] = mapped_column(default=None)
    transcript: Mapped[str | None] = mapped_column(Text)
    # open | released | closed
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)
    created_at: Mapped[datetime] = _created()
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Approval(Base):
    """Необратимое действие, которое ждёт решения оператора."""

    __tablename__ = "approvals"

    id: Mapped[UUID] = _uuid_pk()
    conversation_id: Mapped[UUID] = _fk("conversations.id")
    scenario_id: Mapped[str] = mapped_column(String(64))
    thread_id: Mapped[str] = mapped_column(String(160))
    action: Mapped[dict[str, Any]] = mapped_column()
    # pending | approved | rejected | revoked | expired
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    requested_at: Mapped[datetime] = _created()
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decided_by: Mapped[str | None] = mapped_column(String(128))
    note: Mapped[str | None] = mapped_column(Text)
    # Сообщения, которые пользователь отправил, пока
    # действие ждало решения, — в виде `{"items": [...]}`.
    comments: Mapped[dict[str, Any] | None] = mapped_column(default=None)


class ShadowQueueItem(Base):
    __tablename__ = "shadow_queue"

    id: Mapped[UUID] = _uuid_pk()
    conversation_id: Mapped[UUID] = _fk("conversations.id")
    scenario_id: Mapped[str] = mapped_column(String(64))
    turn_no: Mapped[int] = mapped_column(Integer)
    input: Mapped[dict[str, Any]] = mapped_column()
    # queued | running | done | failed
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    #: Порядок прибытия: число, которое только растёт. `created_at` — показание
    #: часов, а часы могут уйти назад — по секунде за раз, в виртуальной
    #: машине. Тогда поздний ход сойдёт за ранний и будет повторён первым.
    position: Mapped[int] = mapped_column(BigInteger, Identity(), nullable=False)
    created_at: Mapped[datetime] = _created()
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_shadow_queue_position", "position"),)


class ShadowRun(Base):
    __tablename__ = "shadow_runs"

    id: Mapped[UUID] = _uuid_pk()
    queue_id: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), ForeignKey("shadow_queue.id"), nullable=False, unique=True
    )
    conversation_id: Mapped[UUID] = _fk("conversations.id")
    turn_no: Mapped[int] = mapped_column(Integer)
    #: Живой ход и его повторный прогон: к чему пришёл каждый и на каком варианте.
    live: Mapped[dict[str, Any]] = mapped_column()
    candidate: Mapped[dict[str, Any]] = mapped_column()
    diff: Mapped[dict[str, Any]] = mapped_column()
    created_at: Mapped[datetime] = _created()


class Flag(Base):
    __tablename__ = "flags"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict[str, Any] | None] = mapped_column(default=None)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    updated_by: Mapped[str | None] = mapped_column(String(128))


class RolloutEvent(Base):
    __tablename__ = "rollout_events"

    id: Mapped[UUID] = _uuid_pk()
    # flag_set | rollback | assignment
    kind: Mapped[str] = mapped_column(String(32))
    detail: Mapped[dict[str, Any] | None] = mapped_column(default=None)
    #: Порядок прибытия: число, которое только растёт, — показаниям
    #: часов порядок доверять нельзя (`ShadowQueueItem.position`).
    position: Mapped[int] = mapped_column(BigInteger, Identity(), nullable=False)
    created_at: Mapped[datetime] = _created()

    __table_args__ = (Index("ix_rollout_events_position", "position"),)


class AuditLog(Base):
    """Необратимые действия и решения операторов. При очистке никогда не удаляется."""

    __tablename__ = "audit_log"

    id: Mapped[UUID] = _uuid_pk()
    # Ссылки сделаны простыми столбцами намеренно: журнал переживает диалог.
    conversation_id: Mapped[UUID | None] = mapped_column(PgUUID(as_uuid=True), index=True)
    scenario_id: Mapped[str | None] = mapped_column(String(64))
    event_type: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, Any] | None] = mapped_column(default=None)
    #: Порядок, в котором это произошло: число, которое только растёт (`ShadowQueueItem.position`).
    position: Mapped[int] = mapped_column(BigInteger, Identity(), nullable=False)
    created_at: Mapped[datetime] = _created()


class RagDocument(Base):
    __tablename__ = "rag_documents"

    doc_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(256))
    source_path: Mapped[str] = mapped_column(String(512))


class RagIndexVersion(Base):
    """Ровно одна активная версия на документ; поиск читает только активные версии."""

    __tablename__ = "rag_index_versions"

    doc_id: Mapped[str] = mapped_column(ForeignKey("rag_documents.doc_id"), primary_key=True)
    version: Mapped[str] = mapped_column(String(32), primary_key=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    checksum: Mapped[str] = mapped_column(String(64))
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    activated_by: Mapped[str | None] = mapped_column(String(128))

    __table_args__ = (
        Index(
            "uq_rag_index_versions_one_active",
            "doc_id",
            unique=True,
            postgresql_where=text("is_active"),
        ),
    )


class RagChunk(Base):
    __tablename__ = "rag_chunks"

    # chunk_id вычисляется как uuid5(doc_id, version, position),
    # поэтому при повторной загрузке чанк перезаписывается на месте.
    chunk_id: Mapped[UUID] = mapped_column(PgUUID(as_uuid=True), primary_key=True)
    doc_id: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(32))
    position: Mapped[int] = mapped_column(Integer)
    heading_path: Mapped[list[str]] = mapped_column(default=list)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM))
    # Русские основы ловят словоформы; `simple` хранит точные токены вроде номеров заказов.
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('russian'::regconfig, content) "
            "|| to_tsvector('simple'::regconfig, content)",
            persisted=True,
        ),
    )
    meta: Mapped[dict[str, Any] | None] = mapped_column(default=None)

    __table_args__ = (
        # Пара определяет версию индекса, к которой принадлежит чанк.
        ForeignKeyConstraint(
            ["doc_id", "version"],
            ["rag_index_versions.doc_id", "rag_index_versions.version"],
            name="fk_rag_chunks_doc_id_version_rag_index_versions",
        ),
        Index("ix_rag_chunks_doc_version", "doc_id", "version"),
        Index("ix_rag_chunks_tsv", "tsv", postgresql_using="gin"),
        Index(
            "ix_rag_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
