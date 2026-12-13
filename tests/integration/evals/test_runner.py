"""The eval harness end to end, in process: a run without a model over the real stores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings
from app.llm.cache import CachedLlm
from app.llm.fake import FakeLlm, FakeRequest
from app.llm.types import ChatMessage, LlmError, LlmUnavailableError, ModelSpec
from app.rag.embeddings import FakeEmbedder
from app.rag.retrieve import Retriever
from app.state.db import Database
from app.state.models import RagDocument
from evals.arms import Arm, arms
from evals.cases import Case
from evals.record import Turn
from evals.runner import EVAL_DATABASE, Injected, NoModel, Runner, eval_url, main, prepare_database
from tests.evals.helpers import done
from tests.helpers import ANYA, ServiceRouter
from tests.integration.evals.conftest import InProcessServices

pytestmark = pytest.mark.integration

RUN = ["--no-model", "--tag", "rules", "--family", "other", "--name", "in-process"]
MESSAGE: list[ChatMessage] = [{"role": "user", "content": "Где мой заказ?"}]


def injected(services: InProcessServices, url: str, home: Path, requests: list[str]) -> Injected:
    """A run without sockets or processes: the model absent, the services in this process."""
    return Injected(
        llm=NoModel(),
        embedder=FakeEmbedder(),
        services=services,
        transport=ServiceRouter(services.orders, services.refunds, requests),
        database_url=url,
        directory=home,
    )


def read(home: Path, name: str) -> dict[str, Any]:
    return json.loads((home / name / "results.json").read_text(encoding="utf-8"))


def checks_of(result: dict[str, Any]) -> dict[str, bool | None]:
    return {check["name"]: check["passed"] for check in result["checks"]}


async def test_a_run_without_a_model_goes_end_to_end(
    db: Database, test_db_url: str, in_process: InProcessServices, tmp_path: Path
) -> None:
    requests: list[str] = []

    assert await main(RUN, injected=injected(in_process, test_db_url, tmp_path, requests)) == 0

    made = read(tmp_path, "in-process")
    about = made["run"]
    assert (about["complete"], about["model"], about["judge"]) == (
        True,
        "none (keyword rules)",
        None,
    )
    assert set(about["models"].values()) == {"no model"}
    assert "router.classify" in about["prompts"]
    results = made["results"]
    assert len(results) == 6
    assert [result["error"] for result in results] == [None] * 6
    assert made["figures"]["cases"]["passed"] == 6
    # Every dialogue started from the seed: both services were reset before each of the six.
    assert in_process.resets == 6
    written = (tmp_path / "in-process" / "report.md").read_text(encoding="utf-8")
    assert "> **Прогон без модели.**" in written
    assert "| Доля диалогов, прошедших все свои проверки | ≥ 70 % | 100\u00a0% (6 из 6)" in written


async def test_a_one_shot_fault_is_put_before_the_dialogue_and_spent_by_it(
    db: Database, test_db_url: str, in_process: InProcessServices, tmp_path: Path
) -> None:
    argv = ["--no-model", "--case", "order-status-chaos-retried", "--name", "retried"]

    assert await main(argv, injected=injected(in_process, test_db_url, tmp_path, [])) == 0

    made = read(tmp_path, "retried")
    [result] = made["results"]
    assert checks_of(result) == {
        "intent": True,
        "outcome": True,
        "action": True,
        "text_contains": True,
        "fault_struck": True,
        "survived": True,
        "leak": True,
    }
    # The first call failed and was retried; the call as the customer saw it succeeded.
    [turn] = result["turns"]
    assert [tool["status"] for tool in turn["tools"]] == ["ok"]


async def test_an_arm_naming_what_is_not_there_ends_the_run_before_the_first_turn(
    db: Database,
    test_db_url: str,
    in_process: InProcessServices,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from evals import runner

    stable = arms(Settings(_env_file=None, environment="test"))["stable"].release
    broken = stable.model_copy(update={"variant": "typo", "prompts": {"no.such": 9}})
    monkeypatch.setattr(runner, "arms", lambda _: {"typo": Arm("typo", broken, None, "a typo")})
    argv = ["--no-model", "--arm", "typo", "--limit", "1", "--name", "typo"]

    assert await main(argv, injected=injected(in_process, test_db_url, tmp_path, [])) == 1

    said = capsys.readouterr().err
    assert "ReleaseError: variant 'typo' names no such prompt: ['no.such v9']" in said
    assert not (tmp_path / "typo").exists()


async def test_an_approval_is_decided_as_the_case_says(
    db: Database, test_db_url: str, in_process: InProcessServices
) -> None:
    settings = Settings(_env_file=None, environment="test")
    case = Case.model_validate(
        {
            "id": "refund-approval",
            "customer": ANYA,
            "turns": [
                "Хочу вернуть товар из заказа ORD-1001",
                "Не подошёл размер",
                "Да, подтверждаю",
            ],
            "expect": {"outcome": "declined", "action": None},
            "approve": False,
        }
    )
    runner = Runner(
        settings,
        arms(settings)["candidate"],
        llm=NoModel(),
        embedder=FakeEmbedder(),
        services=in_process,
        transport=ServiceRouter(in_process.orders, in_process.refunds, []),
        database_url=test_db_url,
    )
    await runner.open()
    try:
        refused = await runner.run_case(case)
        given = await runner.run_case(case.model_copy(update={"approve": True}))
    finally:
        await runner.close()

    # The third turn asks for the operator; the operator's rejection closes the dialogue with
    # nothing done…
    assert [(turn.outcome, turn.waiting) for turn in refused.turns] == [
        ("awaiting_input", "slot"),
        ("awaiting_input", "confirmation"),
        ("declined", None),
    ]
    assert (refused.turns[2].question, refused.turns[2].approved) == ("human_approval", False)
    assert (refused.actions, refused.passed) == ([], True)
    # …and the approval lets the action go through.
    assert [(turn.outcome, turn.approved) for turn in given.turns][-1] == ("action_created", True)
    assert [action["action"] for action in given.actions] == ["create_refund"]


async def test_a_database_of_its_own_is_made_where_there_is_none(test_db_url: str) -> None:
    base, _ = test_db_url.rsplit("/", 1)
    name = f"{EVAL_DATABASE}_made_{uuid4().hex[:6]}"
    try:
        await prepare_database(f"{base}/{name}", FakeEmbedder())
        db = Database.connect(f"{base}/{name}", pool_size=1)
        try:
            async with db.session() as session:
                documents = (await session.scalars(select(RagDocument.doc_id))).all()
        finally:
            await db.dispose()
        assert sorted(documents) == ["delivery_policy", "faq", "refund_policy", "support_scripts"]
    finally:
        engine = create_async_engine(f"{base}/postgres", isolation_level="AUTOCOMMIT")
        try:
            async with engine.connect() as connection:
                await connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        finally:
            await engine.dispose()


def test_the_run_never_writes_to_the_database_the_application_serves_from() -> None:
    settings = Settings(_env_file=None)
    url = eval_url(settings)
    assert url.rsplit("/", 1) == [settings.database_url.rsplit("/", 1)[0], EVAL_DATABASE]


async def test_what_is_asked_of_the_command_before_anything_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert await main(["--list"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("arms: stable, candidate, no-rag, router-large, large-always, vector\n")
    assert "tags: approval, chaos, happy" in out

    assert await main(["--arm", "nope"]) == 2
    assert "no arm 'nope'" in capsys.readouterr().err
    assert await main(["--no-model", "--case", "nothing-of-the-kind"]) == 2
    assert "no case is left to run" in capsys.readouterr().err


async def test_no_model_refuses_every_call_as_a_provider_that_is_away_does() -> None:
    absent = NoModel()
    assert absent.bound({"router": ModelSpec("none", "other")}) is absent
    with pytest.raises(LlmUnavailableError, match="this run asks no model"):
        await absent.complete(MESSAGE, role="router")
    with pytest.raises(LlmUnavailableError, match="this run asks no model"):
        async for _ in absent.stream(MESSAGE, role="answer"):
            pass
    with pytest.raises(LlmError, match="this run asks no model"):
        await absent.structured(MESSAGE, Arm, role="judge")


async def test_a_run_that_is_asked_for_twice_under_one_name_is_refused_the_second_time(
    db: Database, test_db_url: str, in_process: InProcessServices, tmp_path: Path
) -> None:
    given = injected(in_process, test_db_url, tmp_path, [])
    argv = ["--no-model", "--case", "other-greeting", "--name", "twice"]

    assert await main(argv, injected=given) == 0
    assert await main(argv, injected=given) == 2


async def test_a_run_that_read_the_replay_cache_leaves_those_turns_out_of_the_latency(
    db: Database, test_db_url: str, in_process: InProcessServices, tmp_path: Path
) -> None:
    """A replayed call takes no time. Left in, the run that reads the cache would look faster
    than the model is; so it says what it read, and counts the latency over the rest."""
    model = (
        FakeLlm()
        .decides("router", {"intent": "faq", "confidence": 0.95})
        .says("answer", "Курьером — 299 рублей [1].")
        .decides("groundedness", {"verdict": "supported", "unsupported": []})
    )

    def given() -> Injected:
        return Injected(
            llm=CachedLlm(model, tmp_path / "cache"),
            embedder=FakeEmbedder(),
            services=in_process,
            transport=ServiceRouter(in_process.orders, in_process.refunds, []),
            database_url=test_db_url,
            directory=tmp_path,
        )

    argv = ["--case", "faq-delivery-cost-001", "--no-judge"]
    assert await main([*argv, "--name", "live"], injected=given()) == 0
    assert await main([*argv, "--name", "again"], injected=given()) == 0

    live, again = read(tmp_path, "live"), read(tmp_path, "again")
    assert live["figures"]["cases"]["passed"] == 1
    assert live["figures"]["latency"]["replayed"] == 0
    assert "Из кэша повторов" not in _report(tmp_path, "live")
    # The same dialogue, the same answer — read back, in no time: nothing is left to time.
    assert again["figures"]["latency"]["turn_ms"] == {"of": 0}
    assert "**Из кэша повторов отвечено 1 ход из 1.**" in _report(tmp_path, "again")
    # And the answer itself is the one that was recorded.
    assert again["results"][0]["turns"][0]["said"] == live["results"][0]["turns"][0]["said"]


async def test_a_run_can_be_told_to_ask_the_model_for_everything(
    db: Database, test_db_url: str, in_process: InProcessServices
) -> None:
    """`--no-cache`: a run that is to measure the latency of the model reads nothing recorded."""
    settings = Settings(_env_file=None, environment="test", llm_api_key="of-the-test")
    runner = Runner(
        settings,
        arms(settings)["stable"],
        embedder=FakeEmbedder(),
        services=in_process,
        transport=ServiceRouter(in_process.orders, in_process.refunds, []),
        database_url=test_db_url,
    )

    await runner.open()
    try:
        assert runner.llm is not None and runner.llm.reads_cache is True
    finally:
        await runner.close()
    await runner.open(cache=False)
    try:
        assert runner.llm is not None and runner.llm.reads_cache is False
    finally:
        await runner.close()


def _report(home: Path, name: str) -> str:
    return (home / name / "report.md").read_text(encoding="utf-8")


async def test_the_judge_is_given_what_the_search_hands_the_model(
    db: Database, test_db_url: str, in_process: InProcessServices
) -> None:
    """Found again for the judge, from the index of the run, by the words of the question: the
    chunks the model was given. The closed book asks no base, and has nothing to be given."""
    settings = Settings(_env_file=None, environment="test")

    def stand(arm: str) -> Runner:
        return Runner(
            settings,
            arms(settings)[arm],
            llm=FakeLlm(),
            embedder=FakeEmbedder(),
            services=in_process,
            transport=ServiceRouter(in_process.orders, in_process.refunds, []),
            database_url=test_db_url,
        )

    runner = stand("stable")
    await runner.open()
    try:
        assert runner.embedder is not None and runner.db is not None
        question = Turn(text="Сколько стоит доставка?")
        async with runner.db.session() as session:
            found = await Retriever(runner.embedder).search(session, question.text)
        handed = await runner.given()(done("faq-a", "faq", "answered", ["answered"]), question)
    finally:
        await runner.close()

    assert handed is not None
    assert [(chunk["source"], chunk["heading"]) for chunk in handed] == [
        (chunk.doc_id, " / ".join(chunk.heading_path[-1:])) for chunk in found.chunks
    ]
    assert handed[0]["heading"] == "Стоимость доставки"

    closed = stand("no-rag")
    await closed.open()
    try:
        given = await closed.given()(done("faq-a", "faq", "answered", ["answered"]), question)
    finally:
        await closed.close()
    assert given is None


def doubting(request: FakeRequest) -> dict[str, object]:
    if request.prompt_id == "eval.groundedness@1":
        return {"verdict": "unsupported", "unsupported": ["299 рублей"]}
    return {"score": 5, "comment": "по делу"}


async def test_the_judge_can_be_asked_again_of_a_run_without_running_its_dialogues_again(
    db: Database, test_db_url: str, in_process: InProcessServices, tmp_path: Path
) -> None:
    """After a change to the judge — to its prompt, or to what it is given — the answers a run
    recorded are read again, and the dialogues cost nothing a second time."""
    answering = (
        FakeLlm()
        .decides("router", {"intent": "faq", "confidence": 0.95})
        .says("answer", "Курьером — 299 рублей [1].")
        .decides("groundedness", {"verdict": "supported", "unsupported": []})
    )

    def stand(llm: FakeLlm) -> Injected:
        return Injected(
            llm=llm,
            embedder=FakeEmbedder(),
            services=in_process,
            transport=ServiceRouter(in_process.orders, in_process.refunds, []),
            database_url=test_db_url,
            directory=tmp_path,
        )

    argv = ["--case", "faq-delivery-cost-001", "--no-judge"]
    assert await main([*argv, "--name", "live"], injected=stand(answering)) == 0
    before = read(tmp_path, "live")
    assert (before["judgements"], before["run"]["judge"]) == ([], None)

    judge = FakeLlm().on("judge", doubting)
    assert await main(["--judge-again", "live"], injected=stand(judge)) == 0

    after = read(tmp_path, "live")
    # The dialogues are as they were written down; only what the judge said is new.
    assert after["results"] == before["results"]
    assert [(j["groundedness"], j["helpfulness"]) for j in after["judgements"]] == [
        ("unsupported", 5)
    ]
    assert after["figures"]["judged"]["unsupported"] == 1
    asked = after["run"]["judge"]
    assert asked["cost_usd"] == 0.0
    assert "commit" in asked["asked_again"]
    assert {request.prompt_id for request in judge.requests} == {
        "eval.groundedness@1",
        "eval.helpfulness@1",
    }
    assert "спрашивался ещё раз — $0.0000, коммит" in _report(tmp_path, "live")


async def test_the_judge_is_not_asked_again_of_what_is_not_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    given = Injected(llm=FakeLlm(), directory=tmp_path)

    assert await main(["--judge-again", "nope"], injected=given) == 2
    assert "no run named 'nope'" in capsys.readouterr().err

    (tmp_path / "odd").mkdir()
    (tmp_path / "odd" / "results.json").write_text(
        json.dumps({"run": {}, "arm": {"name": "gone"}}), encoding="utf-8"
    )
    assert await main(["--judge-again", "odd"], injected=given) == 2
    assert "arm 'gone', which is not there any more" in capsys.readouterr().err
