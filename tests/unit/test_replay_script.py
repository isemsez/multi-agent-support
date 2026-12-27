"""Скрипт, который шлёт диалоги в приложение, против приложения, собранного из скрипта."""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx2
import pytest

from app.orchestrator.events import FAILURE_OPTIONS
from app.orchestrator.rules import closes, names_operator, wants_human, withdraws
from evals.cases import load_golden_set
from scripts import replay
from scripts.replay import Customer, Shadow, Stopped, _send, plans, talk

ORDER_QUESTION = "Назовите номер заказа, пожалуйста. Он выглядит так: ORD-1234."
REASON_QUESTION = "Укажите причину возврата одним предложением."
CONFIRMATION = "Оформить возврат 7 990 ₽ за заказ ORD-1001?"


def stream(*events: tuple[str, dict[str, Any]], air: bool = True) -> str:
    """Ответ хода в том виде, как приложение его стримит;
    `air` сохраняет комментарий, который держит поток открытым."""
    lines = [": keep-alive", ""] if air else []
    for name, payload in events:
        lines += [f"event: {name}", f"data: {json.dumps(payload, ensure_ascii=False)}", ""]
    return "\n".join(lines) + "\n"


def done(outcome: str, waiting: str | None = None, **what: Any) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "intent": "refund",
        "waiting": waiting,
        "latency_ms": 12,
        "cost_usd": 0.0,
        **what,
    }


def answered(text: str, outcome: str = "answered", **what: Any) -> str:
    return stream(("message", {"text": text, "kind": "answer"}), ("done", done(outcome, **what)))


def asked(text: str, waiting: str, kind: str = "question") -> str:
    return stream(
        (kind, {"text": text, "kind": "question"}), ("done", done("awaiting_input", waiting))
    )


class App:
    """Что отвечает приложение, по скрипту: один пункт на сообщение, в порядке поступления.

    Пункт — это текст потока или статус с телом; второе — отказ.
    """

    def __init__(
        self,
        answers: Sequence[str | tuple[int, dict[str, Any]]],
        *,
        shadow: bool = False,
        runs: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.answers = list(answers)
        self.sent: list[dict[str, Any]] = []
        self.created = 0
        self.admin_reads = 0
        self.shadow = shadow
        self.runs = list(runs)

    def transport(self) -> httpx2.MockTransport:
        async def answer(request: httpx2.Request) -> httpx2.Response:
            path = request.url.path
            if path == "/api/conversations":
                self.created += 1
                return httpx2.Response(200, json={"id": f"conv-{self.created}"})
            if path == "/admin/shadow":
                self.admin_reads += 1
                if request.headers.get("X-Admin-Token") != "token":
                    return httpx2.Response(401, json={"detail": "Wrong token"})
                return httpx2.Response(200, json={"enabled": self.shadow, "runs": self.runs})
            if path.endswith("/messages"):
                self.sent.append(json.loads(request.content))
                item = self.answers.pop(0)
                if isinstance(item, tuple):
                    return httpx2.Response(item[0], json=item[1])
                return httpx2.Response(
                    200,
                    content=item.encode("utf-8"),
                    headers={"content-type": "text/event-stream"},
                )
            return httpx2.Response(200, json={"id": path.split("/")[-1], "variant": "stable"})

        return httpx2.MockTransport(answer)


PLAN = {
    "id": "gen-refund-0001",
    "customer": "cust_anya",
    "turns": ["Верните деньги за заказ ORD-1001"],
    "answers": {"reason": "Не подошёл размер", "confirmation": "Да, подтверждаю"},
}


def client_for(app: App) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=app.transport(), base_url="http://application")


async def play(app: App, plan: dict[str, Any], *, token: str | None = "token") -> replay.Replay:
    async with client_for(app) as client:
        shadow = Shadow(client, token, wait_seconds=0.0)
        await shadow.look()
        return await talk(client, plan, shadow)


def test_the_lines_of_the_plan_come_first_and_then_the_bot_is_answered() -> None:
    customer = Customer(
        "Верните деньги за заказ ORD-1001",
        ["Да"],
        {"reason": "Не подошёл размер", "confirmation": "Да, подтверждаю"},
    )

    # Клиент говорит то, что записано для диалога, что бы ни спрашивал бот.
    assert customer.next("slot", ORDER_QUESTION, refused=0) == "Да"
    assert customer.next("slot", ORDER_QUESTION, refused=0) == "ORD-1001"
    assert customer.next("slot", REASON_QUESTION, refused=0) == "Не подошёл размер"
    assert customer.next("confirmation", CONFIRMATION, refused=0) == "Да, подтверждаю"
    # Когда бот спрашивает то, чего нет в плане, клиенту нечего ответить.
    assert customer.next("human_approval", "Одобрено?", refused=0) is None


def test_at_a_failure_the_customer_clicks_what_the_bot_offered() -> None:
    customer = Customer("Отмените заказ ORD-1003", [], {})
    question = "Сервис заказов не отвечает. Повторить попытку, передать обращение оператору?"

    # Ещё одна попытка; затем человек.
    assert customer.next("failure_choice", question, refused=0) == replay.RETRY
    assert customer.next("failure_choice", question, refused=1) == replay.ESCALATE

    # Оба на кнопках, которые показывает бот, и правила читают их как повтор и передачу оператору.
    labels = {option.value: option.label for option in FAILURE_OPTIONS}
    assert (labels["retry"], labels["escalate"]) == (replay.RETRY, replay.ESCALATE)
    assert not any(rule(replay.RETRY) for rule in (wants_human, withdraws, closes, names_operator))
    assert names_operator(replay.ESCALATE) and not closes(replay.ESCALATE)


async def test_the_turn_is_read_to_its_result_and_the_last_thing_shown() -> None:
    text = stream(
        ("step", {"node": "orient"}),
        ("message", {"text": "Заказ ORD-1001 доставлен.", "kind": "answer"}),
        ("done", done("answered", latency_ms=31)),
        air=False,
    )
    app = App([text])

    async with client_for(app) as client:
        what, shown = await _send(client, "conv-1", "Где мой заказ?")

    assert what["outcome"] == "answered" and what["latency_ms"] == 31
    assert shown == "Заказ ORD-1001 доставлен."
    assert app.sent == [{"text": "Где мой заказ?"}]


async def test_a_stream_that_ends_without_a_result_stops_the_replays() -> None:
    app = App([stream(("message", {"text": "Секунду…"}))])

    async with client_for(app) as client:
        with pytest.raises(Stopped, match="without a result"):
            await _send(client, "conv-1", "Где мой заказ?")


async def test_the_limit_of_the_minute_is_waited_out_and_the_same_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(replay, "AFTER_REFUSAL", 0.0)
    refused = (429, {"error": {"code": "too_many_messages", "message": "Слишком много сообщений"}})
    app = App([refused, refused, answered("Заказ ORD-1001 доставлен.")])

    async with client_for(app) as client:
        what, _ = await _send(client, "conv-1", "Где мой заказ?")

    assert what["outcome"] == "answered"
    # На отказах ничего не запускалось, поэтому сообщение ушло снова — три раза одно и то же.
    assert app.sent == [{"text": "Где мой заказ?"}] * 3


@pytest.mark.parametrize("code", ["turn_limit", "budget_exhausted", "spend_paused", "busy"])
async def test_a_refusal_that_waiting_will_not_lift_ends_the_dialogue_at_once(
    monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    monkeypatch.setattr(replay, "AFTER_REFUSAL", 60.0)
    status = 409 if code == "busy" else 429
    app = App([(status, {"error": {"code": code, "message": "Предел"}}), answered("…")])

    async with client_for(app) as client:
        with pytest.raises(Stopped, match=rf"{status} {code}: Предел"):
            await _send(client, "conv-1", "Где мой заказ?")

    assert len(app.sent) == 1


async def test_an_answer_that_is_an_error_is_named_by_its_status() -> None:
    app = App([(503, {"detail": "nope"})])

    async with client_for(app) as client:
        with pytest.raises(Stopped, match="503"):
            await _send(client, "conv-1", "Где мой заказ?")


async def test_a_generated_dialogue_is_played_to_its_end() -> None:
    app = App(
        [
            asked(ORDER_QUESTION, "slot", kind="message"),
            asked(REASON_QUESTION, "slot", kind="message"),
            asked(CONFIRMATION, "confirmation"),
            answered("Возврат оформлен.", "action_created", ticket_id="TKT-1"),
        ]
    )

    played = await play(app, PLAN)

    assert [turn.text for turn in played.turns] == [
        "Верните деньги за заказ ORD-1001",
        "ORD-1001",
        "Не подошёл размер",
        "Да, подтверждаю",
    ]
    assert [(turn.outcome, turn.waiting) for turn in played.turns] == [
        ("awaiting_input", "slot"),
        ("awaiting_input", "slot"),
        ("awaiting_input", "confirmation"),
        ("action_created", None),
    ]
    assert [turn.number for turn in played.turns] == [1, 2, 3, 4]
    assert played.stopped == "closed"
    assert (played.conversation, played.variant, played.id) == (
        "conv-1",
        "stable",
        "gen-refund-0001",
    )
    assert app.sent[1] == {"text": "ORD-1001"}


async def test_what_the_worker_made_of_each_turn_is_kept_with_the_turn() -> None:
    def run(turn: int, result: str, diff: Sequence[str] = ()) -> dict[str, Any]:
        return {
            "conversation_id": "conv-1",
            "turn_no": turn,
            "live": {"outcome": "answered"},
            "candidate": {"result": result},
            "diff": list(diff),
        }

    runs = [run(1, "compared"), run(2, "compared", ["outcome"])]
    app = App(
        [answered("Уточните, пожалуйста…", "clarified") for _ in range(3)],
        shadow=True,
        runs=runs,
    )

    async with client_for(app) as client:
        shadow = Shadow(client, "token", wait_seconds=0.0)
        await shadow.look()
        assert shadow.on and not shadow.why
        played = await talk(
            client,
            {**PLAN, "turns": ["Здравствуйте", "Где мой заказ?", "ORD-1001"], "answers": {}},
            shadow,
        )

    assert [turn.shadow for turn in played.turns] == [
        {"result": "compared", "diff": []},
        {"result": "compared", "diff": ["outcome"]},
        # Воркер не успел обработать третий ход за отведённое
        # время: об этом сказано, и результат сохранён.
        {"result": "not in time", "diff": []},
    ]
    assert replay.line(played).endswith("  shadow: {'compared': 2, 'not in time': 1} on outcome")


async def test_a_case_that_falls_silent_is_stopped_by_the_customer() -> None:
    app = App([answered("Уточните, пожалуйста: узнать статус заказа…", "clarified")])

    played = await play(app, {**PLAN, "answers": {}})

    assert played.stopped == "nothing left to say"
    assert len(played.turns) == 1 and played.turns[0].shadow is None


@pytest.mark.parametrize("token", [None, "not-the-token"])
async def test_a_shadow_that_cannot_be_read_is_off_and_the_reason_kept(token: str | None) -> None:
    """Без токена к admin API не обращаются; с чужим
    токеном он отвечает отказом — как когда он выключен."""
    app = App([answered("…")], shadow=True)

    async with client_for(app) as client:
        shadow = Shadow(client, token, wait_seconds=0.0)
        await shadow.look()
        played = await talk(client, PLAN, shadow)

    assert not shadow.on and played.turns[0].shadow is None
    assert app.admin_reads == (0 if token is None else 1)
    assert shadow.why == (
        "no admin token is set"
        if token is None
        else "the admin API does not answer: Client error '401 Unauthorized' for url"
        " 'http://application/admin/shadow'"
    )


def args(**what: Any) -> argparse.Namespace:
    return argparse.Namespace(
        **{"source": None, "family": None, "tag": None, "limit": None, **what}
    )


def test_by_default_the_golden_set_is_sent_case_by_case() -> None:
    cases = load_golden_set()

    to_send = plans(args(family="refund", limit=5))

    refund = [case for case in cases if case.family == "refund"]
    assert [plan["id"] for plan in to_send] == [case.id for case in refund[:5]]
    assert all(plan["answers"] == {} and plan["turns"] for plan in to_send)
    assert len(plans(args())) == len(cases)


def test_dialogues_are_read_from_stdin_or_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cancel = {
        **PLAN,
        "id": "gen-cancel-0002",
        "family": "cancel",
        "turns": ["Отмените заказ ORD-1003"],
    }
    lines = "\n".join(
        [json.dumps(PLAN, ensure_ascii=False), "", json.dumps(cancel, ensure_ascii=False)]
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(lines))
    (tmp_path / "traffic.jsonl").write_text(lines, encoding="utf-8")

    from_file = plans(args(source=str(tmp_path / "traffic.jsonl"), family="cancel"))
    first_only = plans(args(source="-", limit=1))

    assert [plan["id"] for plan in from_file] == ["gen-cancel-0002"]
    assert from_file[0]["turns"] == ["Отмените заказ ORD-1003"]
    assert first_only == [PLAN]


@pytest.mark.parametrize(
    ("line", "complaint"),
    [("{not json", "is not JSON"), ('{"id": "x", "turns": ["Привет"]}', "needs a customer")],
)
def test_a_dialogue_that_cannot_be_played_is_refused_before_anything_is_sent(
    monkeypatch: pytest.MonkeyPatch, line: str, complaint: str
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(line))

    with pytest.raises(Stopped, match=f"line 1 of the dialogues {complaint}"):
        plans(args(source="-"))


def test_nothing_is_made_of_a_file_that_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("\n\n"))

    assert plans(args(source="-")) == []
