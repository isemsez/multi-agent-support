"""Runs the golden set on one arm, and writes down what came of every case.

    python -m evals.runner                          # the stable variant, every case
    python -m evals.runner --arm no-rag --tag faq   # one arm, the cases with one tag
    python -m evals.runner --no-model --tag rules   # a dry run: the keyword rules, no key, no cost
    python -m evals.runner --arm stable --no-cache  # every answer asked of the model
    python -m evals.runner --judge-again stable-2   # the judge alone, of a run's recorded answers

Everything the run needs it owns or makes ready: a database of its own, the services in
processes of their own, the knowledge base indexed, the answers of the model in a replay cache —
so that running an arm again asks the model for nothing it has already answered. A replayed
call takes no time: the turns it answered are left out of the latency, and counted; a run that
is to measure the latency of the model reads nothing from the cache (`--no-cache`).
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
#: An eval run writes to a database of its own: never to the one the application serves from,
#: whose canary counts the turns of a variant and whose budget counts the cost of every turn.
EVAL_DATABASE = "support_bot_eval"


class NoModel:
    """Answers nothing. The run goes as the application does without a key: by its rules."""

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
    """What a test brings in place of what a run would make for itself."""

    llm: LlmClient | None = None
    embedder: Embedder | None = None
    services: Services | None = None
    #: Carries the calls of the tools to the services, without a socket.
    transport: httpx2.AsyncBaseTransport | None = None
    database_url: str | None = None
    directory: Path | None = None


class Runner:
    """One arm over the golden set, with everything the turns need."""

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
        #: What the run was run with, for the head of the report.
        self.models: dict[str, str] = {}
        self.prompts: dict[str, int] = {}

    async def open(self, *, fresh: bool = False, cache: bool = True) -> None:
        """Make everything ready: the database, the services, the agents of the arm.

        `cache` off: every answer is asked of the model, none is replayed.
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
        # Every model and every prompt the arm names must be there before the first turn.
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
        """What the search hands the model for a question, for the judge: found again from the
        index of the run, by the words of the question — the chunks the model was given, for the
        search gives the same to the same. The closed book asks no base, and answers `None`."""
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

    # --- Cases ---

    async def run_case(self, case: Case) -> CaseResult:
        """One dialogue from the seed of the services to the audit of what came of it."""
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
                # Read again before every turn: which scenario is open lives on the row.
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
            # An approval is the operator's to give: the eval gives it as the case says. As the
            # console does it: the record of the decision first, the graph after.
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
        # What the cache answered of this turn took no time: the turn keeps count of it.
        turn.cached_calls = _replayed(self.llm) - replayed
        return turn

    async def _go(self, events: AsyncIterator[Event], turn: Turn) -> dict[str, Any] | None:
        """Keep what a turn tells of itself; answer with the question it ended with, if any."""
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


# --- Getting ready ---


async def prepare_database(url: str, embedder: Embedder, *, fresh: bool = False) -> None:
    """A database for evals, made and migrated where there is none, with the knowledge indexed."""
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
    """How many calls the replay cache has answered so far; zero where there is no cache."""
    return getattr(getattr(llm, "replays", None), "hits", 0)


async def _no_base(result: CaseResult, turn: Turn) -> None:
    """The closed book: the model was handed nothing."""


def _commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# --- The command ---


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
    # Without a model there is nothing for the judge to read that a model wrote.
    judging = not isinstance(llm, NoModel) and not args.no_judge

    def snapshot(complete: bool) -> dict[str, Any]:
        """The run as it stands. Written after every case: a run that dies leaves what it had."""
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
    """Ask the judge again of the answers a run recorded — after a change to its prompt, or to
    what it is given — and write the figures and the report of the run anew.

    The dialogues are not run again, and nothing of them changes: the cost of the judge is the
    only one, and both the first asking and this one are kept in what the run says of itself.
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
    # The search is asked as the run asked it: by the release of that run, not by the one of today.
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
    # A sample for a person was drawn of verdicts that are no longer there.
    run.pop("review", None)
    run["figures"] = summarise(results, judgements)
    write(directory / name, run)
    print(f"{name}: the judge read {len(judgements)} answers again, ${cost:.4f}")
    return 0


def write(directory: Path, run: dict[str, Any]) -> None:
    """The run in two forms: everything that was written down, and the report made of it."""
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
    """One line per case, as it ends: what came of it, and what it failed."""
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
