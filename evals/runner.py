"""Запускает golden set на одной руке и записывает, чем кончился каждый кейс.

    python -m evals.runner                          # the stable variant, every case
    python -m evals.runner --arm no-rag --tag faq   # one arm, the cases with one tag
    python -m evals.runner --no-model --tag rules   # a dry run: the keyword rules, no key, no cost
    python -m evals.runner --arm stable --no-cache  # every answer asked of the model
    python -m evals.runner --judge-again stable-2   # the judge alone, of a run's recorded answers

Всё нужное прогону он держит при себе или готовит. Это собственная база данных, сервисы в
    отдельных процессах, проиндексированная база знаний и ответы модели в кэше повторов.
    Повторный запуск руки не спрашивает у модели ничего из уже отвеченного. Повторный
    вызов времени не занимает: такие ходы исключены из задержки, но сосчитаны. Прогон,
    который должен мерить задержку модели, не читает из кэша ничего (`--no-cache`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self, cast
from uuid import UUID

import httpx2
import structlog
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app import bootstrap
from app.config import Settings
from app.context import embedder_for
from app.integrations.tools import SupportTools
from app.llm.cache import CachedLlm
from app.llm.client import OpenAiCompatibleLlm
from app.llm.types import (
    ChatMessage,
    LlmClient,
    LlmUnavailableError,
    ModelRole,
    ModelSpec,
    StreamChunk,
    T,
)
from app.observability.logging import configure_logging
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.events import Event
from app.orchestrator.runner import Orchestrator
from app.orchestrator.runtime import ReleaseError, Runtime
from app.orchestrator.state import CLOSED_BOOK, Release
from app.prompts import PromptRegistry
from app.rag.embeddings import Embedder, EmbeddingError
from app.rag.ingest import ingest_directory
from app.rag.retrieve import RetrievalConfig, Retriever
from app.rollout.variants import VariantsError
from app.runtime import run_async
from app.state.db import Base, Database
from app.state.redis import create_redis
from app.state.repositories import Store
from evals.arms import Arm, arms
from evals.cases import Case, GoldenSetError, load_golden_set
from evals.checks import EXECUTED, check_case
from evals.judge import Context, judge_answers, judge_versions, piece
from evals.metrics import summarise
from evals.record import CaseResult, Judgement, Tool, Turn
from evals.report import report
from evals.services import MockServices, Services, ServicesError

log = structlog.get_logger(__name__)

OUT = Path(__file__).parent / "out"
KNOWLEDGE = Path(__file__).resolve().parents[1] / "data" / "knowledge"
#: Прогон оценки пишет в собственную базу данных — никогда в ту, из которой обслуживается
#: приложение. В ней canary считает ходы варианта, а бюджет — стоимость каждого хода.
EVAL_DATABASE = "support_bot_eval"


class NoModel:
    """Ничего не отвечает. Прогон идёт, как идёт приложение без ключа: по своим правилам."""

    provider = "none"

    def model_for(self, role: ModelRole) -> ModelSpec:
        return ModelSpec(self.provider, "no model")

    def bound(self, models: Any) -> Self:
        return self

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> Any:
        raise LlmUnavailableError("this run asks no model")

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamChunk]:
        raise LlmUnavailableError("this run asks no model")
        yield  # pragma: no cover - makes this an async generator

    async def structured(
        self,
        messages: Sequence[ChatMessage],
        schema: type[T],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> T:
        raise LlmUnavailableError("this run asks no model")


@dataclass
class Injected:
    """То, что приносит тест вместо того, что прогон создал бы сам."""

    llm: LlmClient | None = None
    embedder: Embedder | None = None
    services: Services | None = None
    #: Доставляет вызовы инструментов сервисам без сокета.
    transport: httpx2.AsyncBaseTransport | None = None
    database_url: str | None = None
    directory: Path | None = None


class Runner:
    """Одна рука по golden set со всем, что нужно ходам."""

    def __init__(
        self,
        settings: Settings,
        arm: Arm,
        *,
        llm: LlmClient | None = None,
        embedder: Embedder | None = None,
        services: Services | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        database_url: str | None = None,
    ) -> None:
        self.settings = settings
        self.arm = arm
        self.release: Release = arm.release
        self._llm_given = llm
        self._embedder_given = embedder
        self._services_given = services
        self._transport = transport
        self.database_url = database_url or eval_url(settings)
        self.services: Services | None = None
        self.llm: LlmClient | None = None
        self.embedder: Embedder | None = None
        self.orchestrator: Orchestrator | None = None
        self.store: Store | None = None
        self.db: Database | None = None
        self.closer: list[Callable[[], Any]] = []
        #: Чем прогон запускался — для шапки отчёта.
        self.models: dict[str, str] = {}
        self.prompts: dict[str, int] = {}

    async def open(self, *, fresh: bool = False, cache: bool = True) -> None:
        """Подготовить всё: базу данных, сервисы и агентов руки.

        `cache` выключен: каждый ответ спрашивается у модели, ни один не повторяется.
        """
        embedder = self._embedder_given or self._embedder()
        await prepare_database(self.database_url, embedder, fresh=fresh)
        self.db = Database.connect(self.database_url, pool_size=4)
        self.closer.append(self.db.dispose)
        services = self._services_given or MockServices(self.settings)
        self.services = services
        await services.start()
        self.closer.append(services.stop)
        llm: LlmClient = self._llm_given or NoModel()
        if self._llm_given is None:
            client = CachedLlm(
                OpenAiCompatibleLlm(self.settings), directory=OUT / "cache", replay=cache
            )
            self.closer.append(client.close)
            llm = client
        self.llm = llm
        tools = SupportTools(services.orders_url, services.refunds_url, transport=self._transport)
        self.closer.append(tools.close)
        store = Store(self.db)
        self.store = store
        prompts = PromptRegistry()
        runtime = Runtime(
            settings=self.settings,
            llm=llm,
            tools=tools,
            embedder=embedder,
            db=self.db,
            store=store,
            prompts=prompts,
        )
        # Каждая модель и каждый промпт, названные в руке, должны быть на месте до первого хода.
        runtime.agents(self.release)
        self.orchestrator = Orchestrator(runtime, InMemorySaver(serde=checkpoint_serializer()))
        self.embedder = embedder
        self.models = {
            role: llm.model_for(role).model for role in ("router", "slot", "answer", "judge")
        }
        self.prompts = prompts.with_versions(self.release.prompts).active_versions()

    async def close(self) -> None:
        for close in reversed(self.closer):
            result = close()
            if asyncio.iscoroutine(result):
                await result
        self.closer = []

    def _embedder(self) -> Embedder:
        redis = create_redis(self.settings.redis_url) if self.settings.redis_url else None
        if redis is not None:
            self.closer.append(redis.aclose)
        return embedder_for(self.settings, redis)

    def given(self) -> Context:
        """Что поиск дал модели на вопрос — для судьи: находится заново по индексу
        прогона, по словам вопроса. Это те же чанки, что получила модель: поиск
        одинаковому даёт одинаковое. Закрытая книга базу не спрашивает и отвечает `None`."""
        if self.release.rag_mode == CLOSED_BOOK:
            return _no_base
        config = RetrievalConfig(
            mode=cast(Literal["hybrid", "vector"], self.release.rag_mode),
            min_relevance=self.release.min_relevance,
        )
        embedder, db = self.embedder, self.db
        assert embedder is not None and db is not None, "the stand is not open"

        async def found(result: CaseResult, turn: Turn) -> list[dict[str, str]]:
            async with db.session() as session:
                search = await Retriever(embedder, config).search(session, turn.text)
            return [
                piece(chunk.doc_id, chunk.heading_path, chunk.content) for chunk in search.chunks
            ]

        return found

    # --- Кейсы ---

    async def run_case(self, case: Case) -> CaseResult:
        """Один диалог — от семени сервисов до аудита того, чем он кончился."""
        assert (
            self.services is not None and self.orchestrator is not None and self.store is not None
        )
        result = CaseResult(
            id=case.id,
            family=case.family,
            tags=list(case.tags),
            customer=case.customer,
            turns=[],
            actions=[],
            audit=[],
            kept=[],
            faults_left={},
            expect=case.expect.model_dump(mode="json"),
        )
        try:
            await self.services.reset()
            for fault in case.chaos:
                await self.services.put(fault)
            opened = await self.store.create_conversation(
                user_id=case.customer, variant=self.release.variant, channel="eval"
            )
            for said in case.turns:
                # Перечитывается перед каждым ходом: открытый сценарий записан в строке диалога.
                conversation = await self.store.conversation(opened.id)
                assert conversation is not None
                result.turns.append(await self._turn(conversation, said, approve=case.approve))
            audit = await self.store.audit_trail(opened.id)
            result.audit = [row.event_type for row in audit]
            result.actions = [
                dict(row.payload) for row in audit if row.event_type == EXECUTED and row.payload
            ]
            stored = await self.store.messages(opened.id)
            result.kept = [message.content for message in stored]
            result.faults_left = {
                service: await self.services.faults(service) for service in ("orders", "refunds")
            }
        except Exception as error:
            log.exception("eval.case_failed", case=case.id)
            result.error = f"{type(error).__name__}: {error}"
            return result
        result.checks = check_case(case, result)
        return result

    async def _turn(self, conversation: Any, said: str, *, approve: bool) -> Turn:
        assert self.orchestrator is not None and self.store is not None
        turn = Turn(text=said)
        replayed = _replayed(self.llm)
        question = await self._go(
            self.orchestrator.run(conversation, said, release=self.release), turn
        )
        approval = (question or {}).get("approval_id")
        if approval:
            # Одобрение — слово оператора: стенд даёт его, как велит кейс. Как
            # это делает интерфейс оператора: сначала запись решения, потом граф.
            decision: Literal["approved", "rejected"] = "approved" if approve else "rejected"
            turn.approved = approve
            await self.store.decide_approval(UUID(str(approval)), decision, by="eval", note=None)
            current = await self.store.conversation(conversation.id)
            assert current is not None
            await self._go(
                self.orchestrator.decide(
                    current,
                    UUID(str(approval)),
                    decision,
                    by="eval",
                    note=None,
                    release=self.release,
                ),
                turn,
            )
        # Что кэш ответил в этом ходу, времени не заняло: ход ведёт ему счёт.
        turn.cached_calls = _replayed(self.llm) - replayed
        return turn

    async def _go(self, events: AsyncIterator[Event], turn: Turn) -> dict[str, Any] | None:
        """Сохранить то, что ход рассказал о себе; вернуть вопрос, которым он кончился, если был."""
        question: dict[str, Any] | None = None
        async for event in events:
            data = event.data
            if event.type == "tool":
                turn.tools.append(
                    Tool(
                        name=str(data["name"]),
                        status=str(data["status"]),
                        error_code=data.get("error_code"),
                    )
                )
            elif event.type == "message":
                turn.said.append(str(data.get("text", "")))
                turn.cited.extend(str(cited["doc_id"]) for cited in data.get("citations", []))
            elif event.type == "question":
                question = dict(data)
                turn.question = data.get("kind")
                turn.said.append(str(data.get("text", "")))
            elif event.type == "error":
                turn.failed = True
            elif event.type == "done":
                turn.outcome = str(data["outcome"])
                turn.intent = data.get("intent")
                turn.escalation_reason = data.get("escalation_reason")
                turn.waiting = data.get("waiting")
                turn.latency_ms = data.get("latency_ms")
                turn.ttfb_ms = data.get("ttfb_ms")
                turn.cost_usd = float(data.get("cost_usd") or 0.0)
                turn.llm_calls = int(data.get("llm_calls") or 0)
        return question


# --- Подготовка ---


async def prepare_database(url: str, embedder: Embedder, *, fresh: bool = False) -> None:
    """База данных для оценок: создаётся и мигрируется
    там, где её нет, с проиндексированной базой знаний."""
    name = url.rsplit("/", 1)[1]
    admin = url.rsplit("/", 1)[0] + "/postgres"
    engine = create_async_engine(admin, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as connection:
            there = await connection.scalar(
                text("select 1 from pg_database where datname = :name"), {"name": name}
            )
            if there is None:
                await connection.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        await engine.dispose()
    await bootstrap.prepare(url)
    db = Database.connect(url, pool_size=1)
    try:
        if fresh:
            async with db.engine.begin() as connection:
                tables = ", ".join(table.name for table in Base.metadata.sorted_tables)
                await connection.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
        try:
            async with db.session() as session:
                await ingest_directory(session, KNOWLEDGE, embedder)
        except EmbeddingError as error:
            raise ServicesError(
                f"{error} Is Ollama running? The knowledge base is indexed through it"
                " (`ollama serve`, the model bge-m3)."
            ) from error
    finally:
        await db.dispose()


def eval_url(settings: Settings) -> str:
    return settings.database_url.rsplit("/", 1)[0] + "/" + EVAL_DATABASE


def _replayed(llm: LlmClient | None) -> int:
    """Сколько вызовов кэш повторов отработал к этому моменту; ноль, если кэша нет."""
    return getattr(getattr(llm, "replays", None), "hits", 0)


async def _no_base(result: CaseResult, turn: Turn) -> None:
    """Закрытая книга: модели не дали ничего."""


def _commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# --- Команда ---


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evals.runner", description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", default="stable", help="what to run; see evals/arms.py")
    parser.add_argument("--tag", help="only the cases with this tag, such as chaos or rules")
    parser.add_argument("--family", help="only the cases of one file, such as refund")
    parser.add_argument("--case", help="only the cases whose id holds this text")
    parser.add_argument("--limit", type=int, help="at most this many cases")
    parser.add_argument("--name", help="the name of the run; by default the arm and the time")
    parser.add_argument("--no-model", action="store_true", help="ask no model: a dry run")
    parser.add_argument("--no-judge", action="store_true", help="run the offline judge not at all")
    parser.add_argument("--fresh", action="store_true", help="start with an empty database")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="ask the model for everything: a repeated run reads nothing from the replay cache",
    )
    parser.add_argument("--list", action="store_true", help="name the arms and the tags, and stop")
    parser.add_argument(
        "--judge-again",
        metavar="RUN",
        help="ask the judge again of the answers a run recorded, and write its figures and report "
        "anew; the dialogues are not run again",
    )
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None, *, injected: Injected | None = None) -> int:
    args = parse(argv)
    given = injected or Injected()
    settings = Settings()
    every = arms(settings)
    if args.list:
        print("arms:", ", ".join(every))
        tags = sorted({tag for case in load_golden_set() for tag in case.tags})
        print("tags:", ", ".join(tags))
        return 0
    if args.judge_again:
        return await judge_again(args.judge_again, settings, every, given)
    if args.arm not in every:
        print(f"no arm {args.arm!r}; there are: {', '.join(every)}", file=sys.stderr)
        return 2
    try:
        cases = load_golden_set()
    except GoldenSetError as error:
        print(f"golden set: {error}", file=sys.stderr)
        return 2
    cases = _wanted(cases, args)
    if not cases:
        print("no case is left to run", file=sys.stderr)
        return 2
    arm = every[args.arm]
    name = args.name or f"{arm.name}-{datetime.now():%Y%m%d-%H%M%S}"
    directory = given.directory or OUT
    directory = directory / name
    if directory.exists():
        print(f"there is a run named {name!r} already", file=sys.stderr)
        return 2
    llm = given.llm
    if llm is None:
        if args.no_model:
            llm = NoModel()
        elif settings.llm_api_key is None:
            print(
                "no key for the model in the settings; --no-model runs without one",
                file=sys.stderr,
            )
            return 2
    configure_logging("ERROR")
    runner = Runner(
        settings,
        arm,
        llm=llm,
        embedder=given.embedder,
        services=given.services,
        transport=given.transport,
        database_url=given.database_url,
    )
    started = time.perf_counter()
    results: list[CaseResult] = []
    judgements: list[Judgement] = []
    judge_cost = 0.0
    # Без модели и читать нечего: судья читает написанное моделью.
    judging = not isinstance(llm, NoModel) and not args.no_judge

    def snapshot(complete: bool) -> dict[str, Any]:
        """Прогон в текущем состоянии. Записывается после каждого
        кейса: прогон, который умрёт, оставит то, что успел."""
        return {
            "run": {
                "name": name,
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "commit": _commit(),
                "seconds": round(time.perf_counter() - started, 1),
                "model": "none (keyword rules)" if isinstance(llm, NoModel) else "configured",
                "models": runner.models,
                "prompts": runner.prompts,
                "cases": [case.id for case in cases],
                "complete": complete,
                "judge": {"cost_usd": judge_cost, "prompts": judge_versions()} if judging else None,
            },
            "arm": {"name": arm.name, "hypothesis": arm.hypothesis, "what": arm.what},
            "release": arm.release.model_dump(mode="json"),
            "figures": summarise(results, judgements),
            "results": [result.to_dict() for result in results],
            "judgements": [asdict(judgement) for judgement in judgements],
        }

    try:
        await runner.open(fresh=args.fresh, cache=not args.no_cache)
        for case in cases:
            results.append(await runner.run_case(case))
            _say(results[-1])
            write(directory, snapshot(complete=False))
        if judging:
            assert runner.llm is not None and runner.db is not None
            judgements, judge_cost = await judge_answers(
                results, runner.llm, runner.db, context=runner.given()
            )
    except (ServicesError, ReleaseError, VariantsError, GoldenSetError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        await runner.close()
    run = snapshot(complete=True)
    write(directory, run)
    figures = run["figures"]
    print(
        f"\n{figures['cases']['passed']} of {figures['cases']['of']} cases as expected"
        f" ({figures['cases']['share']:.0%}, interval {figures['cases']['interval'][0]:.0%}"
        f"–{figures['cases']['interval'][1]:.0%}); ${figures['cost']['total_usd']:.4f};"
        f" written to {directory}"
    )
    return 0


async def judge_again(
    name: str, settings: Settings, every: Mapping[str, Arm], given: Injected
) -> int:
    """Спросить судью заново об ответах, записанных прогоном, — после смены его
    промпта или того, что ему дают, — и заново записать цифры и отчёт прогона.

    Диалоги заново не запускаются, и в них ничего не меняется. Единственная стоимость —
    стоимость судьи; и первый запрос, и этот сохраняются в том, что прогон говорит о себе.
    """
    directory = given.directory or OUT
    path = directory / name / "results.json"
    if not path.is_file():
        print(f"no run named {name!r} under {directory}", file=sys.stderr)
        return 2
    run: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    arm = run["arm"]["name"]
    if arm not in every:
        print(f"the run was made by arm {arm!r}, which is not there any more", file=sys.stderr)
        return 2
    llm = given.llm
    if llm is None and settings.llm_api_key is None:
        print("no key for the model in the settings", file=sys.stderr)
        return 2
    configure_logging("ERROR")
    # Поиск спрашивается так, как спрашивал его прогон: по релизу того прогона, а не сегодняшнему.
    as_then = replace(every[arm], release=Release.model_validate(run["release"]))
    runner = Runner(
        settings,
        as_then,
        llm=llm,
        embedder=given.embedder,
        services=given.services,
        transport=given.transport,
        database_url=given.database_url,
    )
    results = [CaseResult.from_dict(result) for result in run["results"]]
    try:
        await runner.open()
        assert runner.llm is not None and runner.db is not None
        judgements, cost = await judge_answers(
            results, runner.llm, runner.db, context=runner.given()
        )
    except (ServicesError, ReleaseError, VariantsError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        await runner.close()
    first = run["run"].get("judge") or {}
    run["judgements"] = [asdict(judgement) for judgement in judgements]
    run["run"]["judge"] = {
        "cost_usd": first.get("cost_usd", 0.0),
        "prompts": judge_versions(),
        "asked_again": {"commit": _commit(), "cost_usd": cost},
    }
    # Выборка для человека была составлена из вердиктов, которых больше нет.
    run.pop("review", None)
    run["figures"] = summarise(results, judgements)
    write(directory / name, run)
    print(f"{name}: the judge read {len(judgements)} answers again, ${cost:.4f}")
    return 0


def write(directory: Path, run: dict[str, Any]) -> None:
    """Прогон в двух видах: всё, что было записано, и отчёт, составленный из этого."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (directory / "report.md").write_text(report(run), encoding="utf-8")


def _wanted(cases: Sequence[Case], args: argparse.Namespace) -> list[Case]:
    kept = [case for case in cases if not args.tag or args.tag in case.tags]
    kept = [case for case in kept if not args.family or case.family == args.family]
    kept = [case for case in kept if not args.case or args.case in case.id]
    return kept[: args.limit] if args.limit else kept


def _say(result: CaseResult) -> None:
    """По строке на кейс по его завершении: чем он кончился и в чём провалился."""
    last = result.last
    came = result.error or (f"{last.outcome} {last.intent or ''}".strip() if last else "nothing")
    failed = [check.name for check in result.checks if check.passed is False]
    cost = sum(turn.cost_usd for turn in result.turns)
    slowest = max((turn.latency_ms or 0 for turn in result.turns), default=0)
    mark = "ok " if result.passed else "X  "
    why = f" <- {', '.join(failed)}" if failed else ""
    print(f"{mark}{result.id}: {came}, {slowest} ms, ${cost:.4f}{why}", flush=True)


if __name__ == "__main__":
    raise SystemExit(run_async(main()))
