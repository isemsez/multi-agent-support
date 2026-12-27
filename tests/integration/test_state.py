"""Интеграционные тесты, которым нужны Postgres или Redis."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app import bootstrap
from app.state.db import Database
from app.state.models import (
    Approval,
    AuditLog,
    Conversation,
    Flag,
    Message,
    RagChunk,
    RagDocument,
    RagIndexVersion,
    RolloutEvent,
    ShadowQueueItem,
    ShadowRun,
    Ticket,
    TurnStat,
)
from app.state.redis import ConversationBusy, ConversationLock, FlagCache, RateLimiter
from tests.integration.conftest import database_url_for_tests

pytestmark = pytest.mark.integration


async def test_schema_is_ready_after_bootstrap(test_db_url: str) -> None:
    status = await bootstrap.schema_status(test_db_url)

    assert status["migrations_applied"] is True
    assert status["checkpoints_ready"] is True


async def test_schema_is_not_ready_on_an_empty_database(empty_db_url: str) -> None:
    status = await bootstrap.schema_status(empty_db_url)

    assert status["migrations_applied"] is False
    assert status["checkpoints_ready"] is False


async def test_checkpointer_roundtrip(test_db_url: str) -> None:
    dsn = test_db_url.replace("+psycopg", "", 1)
    checkpoint = empty_checkpoint()
    config = {
        "configurable": {
            "thread_id": "t-roundtrip",
            "checkpoint_ns": "",
            "checkpoint_id": checkpoint["id"],
        }
    }
    async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
        await saver.aput(config, checkpoint, {"source": "test"}, {})
        loaded = await saver.aget(config)
        assert loaded is not None
        assert loaded["id"] == checkpoint["id"]

        await saver.adelete_thread("t-roundtrip")
        assert await saver.aget({"configurable": {"thread_id": "t-roundtrip"}}) is None


async def test_domain_rows_roundtrip(db: Database) -> None:
    now = datetime.now(UTC)
    async with db.session() as session:
        conversation = Conversation(user_id="cust_anya", variant="stable")
        session.add(conversation)
        await session.flush()
        session.add_all(
            [
                Message(
                    conversation_id=conversation.id,
                    turn_no=1,
                    role="user",
                    content="Где мой заказ?",
                ),
                Message(
                    conversation_id=conversation.id,
                    turn_no=1,
                    role="assistant",
                    content="Заказ ORD-1001 доставлен.",
                    kind="answer",
                    meta={"citations": []},
                ),
                TurnStat(
                    conversation_id=conversation.id,
                    scenario_id="s1",
                    turn_no=1,
                    variant="stable",
                    intent="order_status",
                    outcome="answered",
                    latency_ms=1200,
                    ttfb_ms=900,
                    llm_calls=2,
                    tokens_in=1500,
                    tokens_out=120,
                    cost_usd=Decimal("0.002100"),
                ),
                Ticket(
                    conversation_id=conversation.id,
                    scenario_id="s1",
                    reason="USER_REQUESTED",
                    summary={"issue": "status"},
                ),
                Approval(
                    conversation_id=conversation.id,
                    scenario_id="s1",
                    thread_id=f"{conversation.id}:s1",
                    action={"type": "create_refund", "amount": 100},
                    expires_at=now + timedelta(hours=24),
                ),
                AuditLog(conversation_id=conversation.id, event_type="refund.created"),
                Flag(key="rollout.candidate", value={"traffic_pct": 10}),
                RolloutEvent(kind="flag_set", detail={"key": "rollout.candidate"}),
            ]
        )
        await session.commit()

    async with db.session() as session:
        stats = (
            await session.execute(text("SELECT intent, outcome, cost_usd FROM turn_stats"))
        ).all()
        flag = (await session.execute(text("SELECT value FROM flags"))).scalar_one()
        messages = (
            (await session.execute(text("SELECT role FROM messages ORDER BY id"))).scalars().all()
        )

    assert [(row[0], row[1]) for row in stats] == [("order_status", "answered")]
    assert float(stats[0][2]) == pytest.approx(0.0021)
    assert flag == {"traffic_pct": 10}
    assert sorted(messages) == ["assistant", "user"]


async def test_shadow_run_links_to_its_queue_item(db: Database) -> None:
    async with db.session() as session:
        conversation = Conversation(user_id="cust_anya", variant="stable")
        session.add(conversation)
        await session.flush()
        item = ShadowQueueItem(
            conversation_id=conversation.id, scenario_id="s1", turn_no=1, input={"text": "hi"}
        )
        session.add(item)
        await session.flush()
        session.add(
            ShadowRun(
                queue_id=item.id,
                conversation_id=conversation.id,
                turn_no=1,
                live={"intent": "faq"},
                candidate={"intent": "other"},
                diff={"intent": True},
            )
        )
        await session.commit()

    async with db.session() as session:
        # Имя живой стороны — не ключевое слово SQL: ручной запрос обходится без кавычек.
        row = (await session.execute(text("SELECT live, diff FROM shadow_runs"))).one()

    assert tuple(row) == ({"intent": "faq"}, {"intent": True})


async def test_only_one_index_version_is_active_per_document(db: Database) -> None:
    async with db.session() as session:
        session.add(RagDocument(doc_id="refund_policy", title="Политика возврата", source_path="x"))
        await session.flush()
        session.add_all(
            [
                RagIndexVersion(
                    doc_id="refund_policy",
                    version="1",
                    is_active=True,
                    checksum="a",
                ),
                RagIndexVersion(
                    doc_id="refund_policy",
                    version="2",
                    is_active=False,
                    checksum="b",
                ),
            ]
        )
        await session.commit()

    async with db.session() as session:
        session.add(
            RagIndexVersion(doc_id="refund_policy", version="3", is_active=True, checksum="c")
        )
        with pytest.raises(IntegrityError):
            await session.commit()


async def test_chunk_search_by_vector_and_by_russian_word_form(db: Database) -> None:
    async with db.session() as session:
        session.add(RagDocument(doc_id="refund_policy", title="Политика возврата", source_path="x"))
        await session.flush()
        session.add(
            RagIndexVersion(doc_id="refund_policy", version="1", is_active=True, checksum="a")
        )
        await session.flush()
        session.add_all(
            [
                RagChunk(
                    chunk_id=uuid4(),
                    doc_id="refund_policy",
                    version="1",
                    position=0,
                    heading_path=["Сроки возврата"],
                    content="Срок возврата товара — 14 дней с момента доставки.",
                    embedding=[1.0] + [0.0] * 1023,
                ),
                RagChunk(
                    chunk_id=uuid4(),
                    doc_id="refund_policy",
                    version="1",
                    position=1,
                    heading_path=["Доставка"],
                    content="Доставка занимает от двух до пяти рабочих дней.",
                    embedding=[0.0] * 1023 + [1.0],
                ),
            ]
        )
        await session.commit()

    async with db.session() as session:
        # `russian` приводит запрос к начальной форме
        # слова, поэтому «возврата» совпадает с «возврат».
        lexical = (
            (
                await session.execute(
                    text(
                        "SELECT position FROM rag_chunks "
                        "WHERE tsv @@ plainto_tsquery('russian', 'возврат')"
                    )
                )
            )
            .scalars()
            .all()
        )
        nearest = (
            await session.execute(
                text("SELECT position FROM rag_chunks ORDER BY embedding <=> :query LIMIT 1"),
                {"query": str([0.9] + [0.0] * 1023)},
            )
        ).scalar_one()

    assert lexical == [0]
    assert nearest == 0


async def test_rate_limiter_and_flag_cache(redis_client) -> None:
    limiter = RateLimiter(redis_client)
    results = [await limiter.hit("ratelimit:test", limit=2) for _ in range(3)]
    cache = FlagCache(redis_client)

    assert [result.allowed for result in results] == [True, True, False]
    assert results[-1].remaining == 0
    await cache.set("flag", {"a": 1})
    assert await cache.get("flag") == {"a": 1}
    await cache.invalidate("flag")
    assert await cache.get("flag") is None


async def test_rate_limiter_fails_open_without_redis() -> None:
    from redis.asyncio import Redis

    # Порт 1 сразу отказывает в соединении.
    redis = Redis.from_url("redis://127.0.0.1:1")
    try:
        result = await RateLimiter(redis).hit("ratelimit:down", limit=1)
    finally:
        await redis.aclose()

    assert result.allowed is True
    assert result.degraded is True


async def test_a_conversation_is_taken_by_one_turn_at_a_time() -> None:
    lock = ConversationLock(None)

    await lock.claim("c1")
    with pytest.raises(ConversationBusy):
        await lock.claim("c1")
    await lock.claim("c2")
    assert lock.held == {"c1", "c2"}

    await lock.release("c1")
    await lock.claim("c1")

    assert lock.held == {"c1", "c2"}


async def test_copies_share_the_lock_and_only_the_holder_lets_go(redis_client) -> None:
    first, second = ConversationLock(redis_client), ConversationLock(redis_client)
    await first.claim("c1")
    with pytest.raises(ConversationBusy):
        # Другая копия приложения, тот же диалог.
        await second.claim("c1")
    assert await redis_client.get("lock:conv:c1") is not None

    # Ключ сменил владельца, как после истечения срока: прежний владелец ничего не освобождает.
    await redis_client.set("lock:conv:c1", "someone-else")
    await first.release("c1")

    assert await redis_client.get("lock:conv:c1") == "someone-else"
    await redis_client.delete("lock:conv:c1")


async def test_a_missing_redis_does_not_stop_a_turn() -> None:
    from redis.asyncio import Redis

    redis = Redis.from_url("redis://127.0.0.1:1")
    lock = ConversationLock(redis)
    try:
        await lock.claim("c1")
        await lock.release("c1")
    finally:
        await redis.aclose()

    assert lock.held == set()


def test_run_async_uses_a_working_loop() -> None:
    from app.runtime import run_async

    async def value() -> int:
        await asyncio.sleep(0)
        return 42

    assert run_async(value()) == 42


def test_test_database_is_separate_from_the_development_one() -> None:
    assert database_url_for_tests().endswith("/" + "support_bot_test")
