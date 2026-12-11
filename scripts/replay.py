"""Sends dialogues to the running application one at a time, as customers would.

    uv run python scripts/replay.py                               # the golden set, every case
    uv run python scripts/replay.py --family refund --limit 10
    uv run python scripts/replay.py --from evals/out/traffic.jsonl # made by generate_traffic.py
    uv run python scripts/generate_traffic.py --count 20 --out - > traffic.jsonl
    uv run python scripts/replay.py --from traffic.jsonl
A dialogue goes through the real API: a conversation is created, its turns are sent, each answer
is read as a stream to its end. Before the next dialogue starts, the shadow run of the turn is
waited for, so that the replays of one dialogue never lie over the turns of another — and the
canary and the worker see what a customer would leave behind.

A case of the golden set says its lines and stops when they are out. A generated dialogue
answers what the bot asks: the order, the reason of a refund, a yes or a no to the confirmation.

The application answers with whatever model it has: without a key, by its keyword rules. The
limits of the service hold here as for any customer: when the limit of the minute answers before
anything has run, the script waits and sends the same again. The other refusals — the turn limit,
the budget, the spend pause — end the replays: waiting will not help.

Every dialogue is a new conversation, and the application takes 10 of those and 60 turns a minute
from one address. Without a model a turn takes some 100 ms, so a long replay is mostly this
waiting. To send many dialogues at once, raise the limits where the application runs:

    LIMITS__CONVERSATIONS_PER_MINUTE_PER_IP=1000 LIMITS__TURNS_PER_MINUTE_PER_IP=10000 make dev

The shadow is read when it is switched on in the admin console; without that, or without the
admin token in the environment, the replays go without its figures and say so.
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

#: A dialogue is over when a turn ends like this.
CLOSED = frozenset({"answered", "action_created", "declined", "escalated", "blocked"})
ORDER = re.compile(r"ORD-\d{4}", re.IGNORECASE)
#: What the bot offers at a failure, by the labels of its buttons, and what a customer clicks.
RETRY, ESCALATE = "Повторить", "Оператор"
TURN_TIMEOUT = httpx2.Timeout(180.0, connect=5.0)
#: The limits are counted by the minute; a wait shorter than that, repeated past one, is enough.
AFTER_REFUSAL = 5.0
ATTEMPTS = 14
#: The refusals that pass when the minute is over. Nothing has run, so the same may be sent again.
MINUTE = frozenset({"too_many_conversations", "too_many_messages", "too_many_requests"})


class Stopped(Exception):
    """The replays stop here: the application, or the plan, will not go on."""


@dataclass
class Turn:
    number: int
    text: str
    outcome: str
    intent: str | None = None
    waiting: str | None = None
    latency_ms: int | None = None
    cost_usd: float = 0.0
    #: What the worker made of the turn, when the shadow is on: its result and where it differs.
    shadow: dict[str, Any] | None = None


@dataclass
class Replay:
    id: str
    customer: str
    conversation: str
    variant: str
    #: `closed` — a turn ended the dialogue; otherwise why the customer stopped talking.
    stopped: str = ""
    turns: list[Turn] = field(default_factory=list)

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None


@dataclass
class Customer:
    """The customer of one dialogue: what they say first, and to what the bot asks.

    The lines of the plan are said in turn, whatever the bot asked for: a case of the golden set
    was written as a whole. Once they are out, a generated dialogue answers from its `answers` —
    and a case falls silent, for it was written to be answered in just so many turns.
    """

    opening: str
    lines: list[str]
    answers: dict[str, str]

    def next(self, waiting: str | None, shown: str, *, refused: int) -> str | None:
        """The next line; `None` when there is nothing left to say."""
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
            # One more try; then a person.
            return ESCALATE if refused else RETRY
        return None


class Shadow:
    """What the worker made of the turns, read through the admin API."""

    def __init__(self, client: httpx2.AsyncClient, token: str | None, wait_seconds: float) -> None:
        self._client = client
        self._headers = {"X-Admin-Token": token} if token else {}
        self.wait_seconds = wait_seconds
        self.on = False
        #: Why the shadow is not read, when it is not read.
        self.why = "no admin token is set" if not token else ""

    async def look(self) -> None:
        """Is the shadow on? What cannot be read counts as off, and the reason is kept."""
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
        """The replay of one turn, looked for as long as there is time; `None` when the shadow
        is off. It is looked for once at least, whatever the time given."""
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
    """One dialogue from its first line to its end."""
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
    """A request answered with JSON. A refusal of the minute is waited out like a turn's."""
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
    """One message and its answer as a stream: what the turn came to, and the last thing shown.

    Only a refusal that came before anything ran is tried again. A stream that breaks on the way
    is not: the turn may have been taken, and a second copy would be a second turn.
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
    """Is this the refusal of a minute, with a try still left? Then wait, and say so.

    Nothing has run on a 429 — the limit is checked before the turn is taken — so the same
    request may be sent again. The body is read off the stream here, for it is the last read."""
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
    """A refusal in full: the status, the code and what it says; the code is what a script reads."""
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return f"{response.status_code}: {response.text[:200]!r}"
    return f"{response.status_code} {error.get('code')}: {error.get('message')}"


async def _read(response: httpx2.Response, text: str) -> tuple[dict[str, Any], str]:
    """The stream of one turn to its end: what it came to, and the last thing shown."""
    event, data = "message", []
    done: dict[str, Any] = {}
    shown = ""

    def take(line: str) -> None:
        """One line of the stream. An empty line ends the event before it; a comment is air."""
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
    # A stream may end on the last of its data, without the empty line after it.
    take("")
    if not done:
        raise Stopped(f"the turn ended without a result: {text!r}")
    return done, shown


def _short(error: Exception) -> str:
    return str(error).splitlines()[0][:200]


def plans(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The dialogues to send, as a customer lives them: who, what they say, what they answer."""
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
    """One line of a dialogue file, checked for what a dialogue cannot go without."""
    try:
        plan = json.loads(line)
    except ValueError as error:
        raise Stopped(f"line {number} of the dialogues is not JSON: {error}") from None
    if not isinstance(plan, dict) or not plan.get("customer") or not plan.get("turns"):
        raise Stopped(f"line {number} of the dialogues needs a customer and a line to say")
    return plan


def line(replay: Replay) -> str:
    """One dialogue in one line."""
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
    """What came of every dialogue so far: a run that stops leaves what it has."""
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
