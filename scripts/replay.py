"""Отправляет диалоги работающему приложению по одному, как сделали бы клиенты.

    uv run python scripts/replay.py                               # the golden set, every case
    uv run python scripts/replay.py --family refund --limit 10
    uv run python scripts/replay.py --from evals/out/traffic.jsonl # made by generate_traffic.py
    uv run python scripts/generate_traffic.py --count 20 --out - > traffic.jsonl
    uv run python scripts/replay.py --from traffic.jsonl
Диалог проходит через настоящий API: сначала он создаётся, потом отправляются его ходы, и
    каждый ответ читается потоком до конца. Перед началом следующего диалога скрипт ждёт,
    когда закончится прогон тени за ход. Тогда повторные прогоны одного диалога никогда
    не ложатся на ходы другого, и canary с воркером видят то, что оставил бы клиент.

Кейс golden set произносит свои реплики и останавливается, когда они
    кончились. Сгенерированный диалог отвечает на то, о чём спрашивает
    бот: заказ, причину возврата, «да» или «нет» на подтверждение.

Приложение отвечает той моделью, какая есть: без ключа — по правилам по ключевым словам.
    Лимиты сервиса действуют здесь, как для любого клиента. Если лимит минуты отвечает
    до того, как что-то выполнилось, скрипт ждёт и шлёт то же снова. Остальные отказы
    — лимит ходов, бюджет, пауза расходов — заканчивают повторы: ожидание не поможет.

Каждый диалог — новый для приложения: оно принимает 10 таких и 60 ходов в минуту с одного
    адреса. Без модели ход занимает около 100 мс, поэтому долгий повтор — это в основном
    ожидание. Чтобы слать много диалогов сразу, поднимите лимиты там, где работает приложение:

    LIMITS__CONVERSATIONS_PER_MINUTE_PER_IP=1000 LIMITS__TURNS_PER_MINUTE_PER_IP=10000 make dev

Тень читается, когда она включена в интерфейсе оператора; без этого или без
    токена admin в окружении повторные прогоны идут без её цифр и говорят об этом.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx2

from app.config import Settings
from app.observability.logging import configure_logging
from app.runtime import run_async
from evals.cases import load_golden_set

#: Диалог окончен, когда ход заканчивается так.
CLOSED = frozenset({"answered", "action_created", "declined", "escalated", "blocked"})
ORDER = re.compile(r"ORD-\d{4}", re.IGNORECASE)
#: Что бот предлагает при сбое — по надписям своих кнопок, — и что нажимает клиент.
RETRY, ESCALATE = "Повторить", "Оператор"
TURN_TIMEOUT = httpx2.Timeout(180.0, connect=5.0)
#: Лимиты считают по минутам; хватит подождать меньше
#: минуты — так, чтобы ожидание перешло через её границу.
AFTER_REFUSAL = 5.0
ATTEMPTS = 14
#: Отказы, которые проходят, когда минута кончилась. Ничего
#: не выполнилось, поэтому то же можно послать снова.
MINUTE = frozenset({"too_many_conversations", "too_many_messages", "too_many_requests"})


class Stopped(Exception):
    """Здесь повторы останавливаются: приложение или план не пойдут дальше."""


@dataclass
class Turn:
    number: int
    text: str
    outcome: str
    intent: str | None = None
    waiting: str | None = None
    latency_ms: int | None = None
    cost_usd: float = 0.0
    #: Что воркер сделал с ходом, когда тень включена: его результат и где он расходится.
    shadow: dict[str, Any] | None = None


@dataclass
class Replay:
    id: str
    customer: str
    conversation: str
    variant: str
    #: `closed` — ход закончил диалог; иначе — почему клиент перестал говорить.
    stopped: str = ""
    turns: list[Turn] = field(default_factory=list)

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None


@dataclass
class Customer:
    """Клиент одного диалога: что говорит сначала и что отвечает боту.

    Реплики плана произносятся по очереди, чего бы ни спросил бот: кейс golden
    set написан целиком. Когда реплики кончились, сгенерированный диалог отвечает
    из своих `answers` — а кейс замолкает: он написан под ровно столько ответов.
    """

    opening: str
    lines: list[str]
    answers: dict[str, str]

    def next(self, waiting: str | None, shown: str, *, refused: int) -> str | None:
        """Следующая реплика; `None`, когда сказать больше нечего."""
        if self.lines:
            return self.lines.pop(0)
        asked = shown.casefold()
        if waiting == "slot" and "номер заказа" in asked:
            found = ORDER.search(self.opening)
            return found.group(0) if found else None
        if waiting == "slot" and "причин" in asked:
            return self.answers.get("reason")
        if waiting == "confirmation":
            return self.answers.get("confirmation")
        if waiting == "failure_choice":
            # Ещё один повтор; затем человек.
            return ESCALATE if refused else RETRY
        return None


class Shadow:
    """Что воркер сделал с ходами, читается через admin API."""

    def __init__(self, client: httpx2.AsyncClient, token: str | None, wait_seconds: float) -> None:
        self._client = client
        self._headers = {"X-Admin-Token": token} if token else {}
        self.wait_seconds = wait_seconds
        self.on = False
        #: Почему тень не читается, если не читается.
        self.why = "no admin token is set" if not token else ""

    async def look(self) -> None:
        """Включена ли тень? Что не удалось прочитать,
        считается выключенным, и причина сохраняется."""
        if not self._headers:
            return
        try:
            response = await self._get()
        except (httpx2.HTTPError, ValueError) as error:
            self.why = f"the admin API does not answer: {_short(error)}"
            return
        self.on = bool(response.get("enabled"))
        if not self.on:
            self.why = "switched off in the settings"

    async def wait_for(self, conversation: str, turn: int) -> dict[str, Any] | None:
        """Повторный прогон одного хода, который ищут, пока есть время; `None`, когда тень
        выключена. Хотя бы один раз его ищут всегда, сколько бы времени ни было отведено."""
        if not self.on:
            return None
        deadline = time.monotonic() + self.wait_seconds
        while True:
            for run in (await self._get()).get("runs", []):
                if run["conversation_id"] == conversation and run["turn_no"] == turn:
                    return {"result": run["candidate"].get("result"), "diff": sorted(run["diff"])}
            left = deadline - time.monotonic()
            if left <= 0:
                return {"result": "not in time", "diff": []}
            await asyncio.sleep(min(0.5, left))

    async def _get(self) -> dict[str, Any]:
        response = await self._client.get("/admin/shadow", headers=self._headers)
        response.raise_for_status()
        return dict(response.json())


async def talk(client: httpx2.AsyncClient, plan: dict[str, Any], shadow: Shadow) -> Replay:
    """Один диалог от первой реплики до конца."""
    customer = Customer(
        str(plan["turns"][0]), [str(line) for line in plan["turns"][1:]], _answers(plan)
    )
    conversation = await _ask(client, "POST", "/api/conversations", {"user_id": plan["customer"]})
    state = await _ask(client, "GET", f"/api/conversations/{conversation['id']}")
    replay = Replay(
        id=str(plan.get("id", "")),
        customer=plan["customer"],
        conversation=conversation["id"],
        variant=str(state.get("variant")),
    )
    said: str | None = customer.opening
    refused = 0
    while said is not None:
        done, shown = await _send(client, replay.conversation, said)
        turn = Turn(
            number=len(replay.turns) + 1,
            text=said,
            outcome=str(done.get("outcome")),
            intent=done.get("intent"),
            waiting=done.get("waiting"),
            latency_ms=done.get("latency_ms"),
            cost_usd=float(done.get("cost_usd") or 0.0),
        )
        turn.shadow = await shadow.wait_for(replay.conversation, turn.number)
        replay.turns.append(turn)
        if turn.outcome in CLOSED:
            replay.stopped = "closed"
            break
        refused = refused + 1 if turn.waiting == "failure_choice" else 0
        said = customer.next(turn.waiting, shown, refused=refused)
    else:
        replay.stopped = "nothing left to say"
    return replay


def _answers(plan: dict[str, Any]) -> dict[str, str]:
    answers = plan.get("answers") or {}
    return {str(slot): str(line) for slot, line in answers.items()}


async def _ask(
    client: httpx2.AsyncClient, method: str, path: str, body: Any = None
) -> dict[str, Any]:
    """Запрос, ответ на который приходит в JSON.
    Отказ минуты пережидают здесь так же, как у хода."""
    for attempt in range(ATTEMPTS):
        response = await _request(client, method, path, body)
        if await _wait_out(response, attempt):
            continue
        if response.status_code >= 400:
            raise Stopped(f"{method} {path}: {_why(response)}")
        return dict(response.json())
    raise Stopped(f"{method} {path}: still refused after {ATTEMPTS} tries")


async def _request(
    client: httpx2.AsyncClient, method: str, path: str, body: Any = None
) -> httpx2.Response:
    try:
        return await client.request(method, path, json=body)
    except httpx2.HTTPError as error:
        raise Stopped(
            f"{method} {path}: the application does not answer — {_short(error)}"
        ) from error


async def _send(
    client: httpx2.AsyncClient, conversation: str, text: str
) -> tuple[dict[str, Any], str]:
    """Одно сообщение и его ответ потоком: чем кончился ход и что было показано последним.

    Повторяют отправку только при отказе, который пришёл до того,
    как что-то выполнилось. Оборвавшийся на середине поток — нет:
    ход могли уже принять, и вторая копия стала бы вторым ходом.
    """
    path = f"/api/conversations/{conversation}/messages"
    for attempt in range(ATTEMPTS):
        try:
            async with client.stream("POST", path, json={"text": text}) as response:
                if await _wait_out(response, attempt):
                    continue
                if response.status_code >= 400:
                    raise Stopped(f"POST {path}: {_why(response)}")
                return await _read(response, text)
        except httpx2.HTTPError as error:
            raise Stopped(f"POST {path}: the stream broke — {_short(error)}") from error
    raise Stopped(f"POST {path}: still refused after {ATTEMPTS} tries")


async def _wait_out(response: httpx2.Response, attempt: int) -> bool:
    """Это отказ минуты, и попытки ещё остались? Тогда подождать и сказать об этом.

    На 429 ничего не выполнилось — лимит проверяется до того, как ход принят, — поэтому
    тот же запрос можно послать снова. Тело читается из потока здесь: это последнее чтение."""
    if response.status_code != 429 or attempt + 1 == ATTEMPTS:
        return False
    await response.aread()
    if _code(response) not in MINUTE:
        return False
    await asyncio.sleep(AFTER_REFUSAL)
    return True


def _code(response: httpx2.Response) -> str | None:
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return None
    return str(code)


def _why(response: httpx2.Response) -> str:
    """Отказ целиком: статус, код и его сообщение; код — то, что читает скрипт."""
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return f"{response.status_code}: {response.text[:200]!r}"
    return f"{response.status_code} {error.get('code')}: {error.get('message')}"


async def _read(response: httpx2.Response, text: str) -> tuple[dict[str, Any], str]:
    """Поток одного хода до конца: чем он кончился и что было показано последним."""
    event, data = "message", []
    done: dict[str, Any] = {}
    shown = ""

    def take(line: str) -> None:
        """Одна строка потока. Пустая строка заканчивает событие перед ней; комментарий — воздух."""
        nonlocal event, shown
        if line.startswith(":"):
            return
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
            return
        if not data:
            return
        try:
            payload = json.loads("\n".join(data))
        except ValueError as error:
            raise Stopped(f"the stream carries what is not JSON: {error}") from None
        if event == "done":
            done.update(payload)
        elif event in ("message", "question"):
            shown = str(payload.get("text", ""))
        event = "message"
        data.clear()

    async for line in response.aiter_lines():
        take(line)
    # Поток может кончиться на последней строке данных, без пустой строки после неё.
    take("")
    if not done:
        raise Stopped(f"the turn ended without a result: {text!r}")
    return done, shown


def _short(error: Exception) -> str:
    return str(error).splitlines()[0][:200]


def plans(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Диалоги к отправке, как их проходит клиент: кто, что говорит, что отвечает."""
    if args.source:
        lines = (
            sys.stdin.read()
            if args.source == "-"
            else Path(args.source).read_text(encoding="utf-8")
        )
        made = [
            _plan(line, number) for number, line in enumerate(lines.splitlines(), 1) if line.strip()
        ]
        kept = [plan for plan in made if not args.family or plan.get("family") == args.family]
        return kept[: args.limit] if args.limit else kept
    cases = load_golden_set()
    kept = [case for case in cases if not args.family or case.family == args.family]
    kept = [case for case in kept if not args.tag or args.tag in case.tags]
    if args.limit:
        kept = kept[: args.limit]
    return [
        {"id": case.id, "customer": case.customer, "turns": list(case.turns), "answers": {}}
        for case in kept
    ]


def _plan(line: str, number: int) -> dict[str, Any]:
    """Одна строка файла диалогов: проверено то, без чего диалогу не обойтись."""
    try:
        plan = json.loads(line)
    except ValueError as error:
        raise Stopped(f"line {number} of the dialogues is not JSON: {error}") from None
    if not isinstance(plan, dict) or not plan.get("customer") or not plan.get("turns"):
        raise Stopped(f"line {number} of the dialogues needs a customer and a line to say")
    return plan


def line(replay: Replay) -> str:
    """Один диалог в одной строке."""
    last = replay.last
    outcome = last.outcome if last else "—"
    intent = last.intent if last else None
    slowest = max((turn.latency_ms or 0 for turn in replay.turns), default=0)
    cost = sum(turn.cost_usd for turn in replay.turns)
    shadows = Counter(turn.shadow["result"] for turn in replay.turns if turn.shadow)
    differs = sorted({name for turn in replay.turns if turn.shadow for name in turn.shadow["diff"]})
    after = f"  shadow: {dict(shadows)}" if shadows else ""
    if differs:
        after += f" on {', '.join(differs)}"
    stopped = "" if replay.stopped == "closed" else f"  ({replay.stopped})"
    return (
        f"{replay.id or replay.conversation[:8]:<28} {replay.customer:<11} {replay.variant:<9}"
        f" {len(replay.turns)} turn{'s' if len(replay.turns) != 1 else ''}  {outcome}"
        f"{f' {intent}' if intent else ''}  {slowest} ms  ${cost:.4f}{stopped}{after}"
    )


def summary(replays: Sequence[Replay]) -> str:
    turns = [turn for replay in replays for turn in replay.turns]
    outcomes = Counter(turn.outcome for turn in turns)
    variants = Counter(replay.variant for replay in replays)
    latencies = sorted(turn.latency_ms for turn in turns if turn.latency_ms)
    cost = sum(turn.cost_usd for turn in turns)
    shadows = Counter(turn.shadow["result"] for turn in turns if turn.shadow)

    def quantile(at: float) -> int:
        return latencies[min(int(len(latencies) * at), len(latencies) - 1)] if latencies else 0

    closed = Counter(replay.last.outcome for replay in replays if replay.last)
    return "\n".join(
        part
        for part in (
            f"\n{len(replays)} dialogues, {len(turns)} turns; ${cost:.4f}.",
            f"Variants: {dict(variants)}.",
            f"Dialogues by how they ended: {dict(closed)}.",
            f"Turns by outcome: {dict(outcomes)}.",
            f"Slowest turn of a dialogue — p50 {quantile(0.5)} ms, p95 {quantile(0.95)} ms;"
            f" the slowest {quantile(1.0)} ms.",
            f"Shadow: {dict(shadows)}" if shadows else "Shadow: off",
        )
        if part
    )


def write(path: Path, replays: Sequence[Replay]) -> None:
    """Что вышло из каждого диалога к этому моменту:
    остановившийся прогон оставляет то, что уже есть."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(replay) for replay in replays], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send dialogues to the running application")
    parser.add_argument("--url", help="where the application is; by default its host and port")
    parser.add_argument(
        "--from", dest="source", help="a file of dialogues, or `-`; by default the golden set"
    )
    parser.add_argument("--family", help="only this family")
    parser.add_argument("--tag", help="only the cases with this tag (golden set)")
    parser.add_argument("--limit", type=int, help="at most this many dialogues")
    parser.add_argument(
        "--shadow-wait", type=float, default=60.0, help="seconds to wait for one replay"
    )
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between dialogues")
    parser.add_argument("--out", help="write what came of every dialogue to this file")
    args = parser.parse_args(argv)
    configure_logging("ERROR")
    settings = Settings()
    token = settings.admin_token.get_secret_value() if settings.admin_token else None
    base = args.url or f"http://{settings.app_host}:{settings.app_port}"
    try:
        to_send = plans(args)
    except Stopped as error:
        print(error, file=sys.stderr)
        return 2
    if not to_send:
        print("no dialogue to send", file=sys.stderr)
        return 2
    replays: list[Replay] = []
    failure = ""
    async with httpx2.AsyncClient(base_url=base, timeout=TURN_TIMEOUT) as client:
        shadow = Shadow(client, token, args.shadow_wait)
        await shadow.look()
        if not shadow.on:
            print(f"shadow: off — {shadow.why}")
        try:
            for plan in to_send:
                replay = await talk(client, plan, shadow)
                replays.append(replay)
                print(line(replay), flush=True)
                if args.out:
                    write(Path(args.out), replays)
                if args.pause:
                    await asyncio.sleep(args.pause)
        except Stopped as error:
            failure = str(error)
    print(summary(replays))
    if failure:
        print(f"\nstopped at dialogue {len(replays) + 1}: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_async(main()))
