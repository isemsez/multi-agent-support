"""Admin-маршруты механизма внедрения: что оператор может видеть и менять через токен."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest

from app.api.chaos import Chaos
from app.orchestrator.state import TurnDone
from app.rollout.canary import Canary
from app.rollout.flags import ReleaseFlags
from app.rollout.releases import Releases
from app.rollout.shadow import ShadowQueue, ShadowTurn
from app.rollout.variants import Variants
from app.state.redis import FlagCache
from tests.helpers import ADMIN_TOKEN, ServiceRouter, sse_events
from tests.integration.api.conftest import ADMIN, RATE, Api
from tests.integration.orchestrator.conftest import routes

pytestmark = pytest.mark.integration

URLS = {"orders": "http://localhost:8001", "refunds": "http://localhost:8002"}
DOCUMENTS = {"delivery_policy", "faq", "refund_policy", "support_scripts"}


@pytest.fixture
async def rollout(api: Api) -> Api:
    """API процесса, собранного с механизмом внедрения: релизы, canary, очередь, сбои."""
    harness = api.harness
    assert api.context.redis is not None
    flags = ReleaseFlags(harness.db, FlagCache(api.context.redis))
    releases = Releases(Variants.load(), flags, harness.runtime)
    api.context.releases = releases
    api.context.release_of = releases.of
    api.context.variant_for = releases.for_new
    api.context.canary = Canary(harness.db, releases)
    harness.runtime.after_turn = ShadowQueue(harness.db, flags).offer
    api.context.chaos = Chaos(
        URLS, ADMIN_TOKEN, transport=ServiceRouter(harness.orders, harness.refunds, [])
    )
    return api


async def get(api: Api, path: str) -> Any:
    response = await api.client.get(path, headers=ADMIN)
    assert response.status_code == 200, response.text
    return response.json()


async def send(api: Api, method: str, path: str, body: Any = None) -> httpx2.Response:
    return await api.client.request(method, path, json=body, headers=ADMIN)


async def test_the_rollout_routes_ask_for_the_token(rollout: Api) -> None:
    for method, path in (
        ("GET", "/admin/rollout"),
        ("GET", "/admin/versions"),
        ("GET", "/admin/shadow"),
        ("GET", "/admin/chaos"),
        ("PUT", "/admin/flags/candidate"),
        ("POST", "/admin/rollback"),
        ("POST", "/admin/rag/reindex"),
    ):
        response = await rollout.client.request(method, path)

        assert response.status_code == 401, (method, path)


async def test_the_state_shows_the_flags_the_traffic_and_the_journal(rollout: Api) -> None:
    assert await get(rollout, "/admin/rollout") == {
        "flags": {
            "candidate": {"variant": "candidate", "traffic_pct": 0, "raised_at": None},
            "shadow": {"enabled": False, "variant": "candidate"},
            "prompts": {},
        },
        "traffic": {"candidate": None, "stable_pct": 100},
        "canary": None,
        "events": [],
    }

    changed = await send(rollout, "PUT", "/admin/flags/candidate", {"traffic_pct": 30})

    assert changed.status_code == 200, changed.text
    assert changed.json()["key"] == "candidate"
    assert changed.json()["value"]["traffic_pct"] == 30
    assert changed.json()["value"]["raised_at"] is not None
    canary = rollout.context.canary
    assert canary is not None
    await canary.check()
    state = await get(rollout, "/admin/rollout")
    assert state["traffic"] == {"candidate": {"variant": "candidate", "pct": 30}, "stable_pct": 70}
    assert state["canary"]["verdict"] == "few_turns"
    assert state["canary"]["candidate"]["turns"] == 0
    assert state["canary"]["stable"]["turns"] == 0
    assert [(event["kind"], event["detail"]["by"]) for event in state["events"]] == [
        ("flag_set", "admin")
    ]


async def test_a_flag_that_could_not_run_a_turn_is_refused_and_nothing_is_written(
    rollout: Api,
) -> None:
    for key, value in (
        ("candidate", {"traffic_pct": 101}),
        ("candidate", {"variant": "no-such-variant", "traffic_pct": 10}),
        ("prompts", {"knowledge.answer": 9}),
        ("nope", {}),
    ):
        refused = await send(rollout, "PUT", f"/admin/flags/{key}", value)

        assert refused.status_code == 422, (key, value, refused.text)
        assert refused.json()["error"]["code"] == "flag_refused"
        assert refused.json()["error"]["message"].startswith("Изменение не применено: ")
    # Флаг — это объект; всё прочее даже не читается.
    assert (await send(rollout, "PUT", "/admin/flags/candidate", [1])).status_code == 422

    state = await get(rollout, "/admin/rollout")
    assert state["flags"]["candidate"]["traffic_pct"] == 0
    assert state["events"] == []


async def test_a_flag_changed_through_the_api_reaches_the_next_dialogue(rollout: Api) -> None:
    routes(rollout.harness.llm, "other")
    await send(rollout, "PUT", "/admin/flags/candidate", {"traffic_pct": 100})

    conversation = await rollout.create()
    await rollout.send(conversation, "Здравствуйте")

    assert (await rollout.state(conversation))["variant"] == "candidate"
    assert (await rollout.harness.stats())[-1]["variant"] == "candidate"

    rolled = await send(
        rollout, "POST", "/admin/rollback", {"target": "variant", "to": "stable", "reason": "test"}
    )

    assert rolled.status_code == 200, rolled.text
    assert rolled.json() == {
        "target": "variant",
        "to": "stable",
        "said": "candidate is out of service: its dialogues run stable from their next turn",
        "moved": [],
    }
    after = await rollout.create()
    assert (await rollout.state(after))["variant"] == "stable"
    (newest, *_) = (await get(rollout, "/admin/rollout"))["events"]
    assert (newest["kind"], newest["detail"]["by"], newest["detail"]["reason"]) == (
        "rollback",
        "admin",
        "test",
    )


async def test_a_rollback_to_what_is_not_there_is_refused(rollout: Api) -> None:
    refused = await send(rollout, "POST", "/admin/rollback", {"target": "prompts", "to": "9"})

    assert refused.status_code == 422
    assert refused.json()["error"] == {
        "code": "rollback_refused",
        "message": "Откат не выполнен: no prompt has a version 9",
    }
    nonsense = await send(rollout, "POST", "/admin/rollback", {"target": "model", "to": "1"})
    assert nonsense.status_code == 422
    assert (await get(rollout, "/admin/rollout"))["events"] == []


async def test_versions_show_every_prompt_its_versions_and_who_pins_it(rollout: Api) -> None:
    versions = await get(rollout, "/admin/versions")

    prompts = {prompt["id"]: prompt for prompt in versions["prompts"]}
    assert set(prompts) == {
        "action.extract_slots",
        "action.read_confirmation",
        "knowledge.answer",
        "knowledge.answer_bare",
        "knowledge.groundedness",
        "router.classify",
    }
    # Стабильный вариант закрепляет каждый промпт; кандидат просит ответ версии 2.
    assert prompts["knowledge.answer"] == {
        "id": "knowledge.answer",
        "versions": [1, 2],
        "latest": 2,
        "active": 1,
        "pinned_by": "variant",
        "pins": {"candidate": 2, "stable": 1},
    }
    # Промпт, которого кандидат не называет: там он работает на последней версии.
    assert (
        prompts["router.classify"]["pins"]["candidate"],
        prompts["router.classify"]["active"],
    ) == (
        None,
        1,
    )
    # Закрытая книга эксперимента: ни один вариант её не называет, поэтому ничего её не закрепляет.
    bare = prompts["knowledge.answer_bare"]
    assert (bare["versions"], bare["pinned_by"], bare["pins"]) == (
        [1],
        None,
        {"candidate": None, "stable": None},
    )
    assert {row["name"] for row in versions["variants"]} == {"stable", "candidate"}
    candidate = next(row for row in versions["variants"] if row["name"] == "candidate")
    assert candidate["human_approval_required"] is True

    # База знаний в том виде, как поставляется: политика
    # возвратов во второй версии, первая сохранена.
    refunds = [row for row in versions["index"] if row["doc_id"] == "refund_policy"]
    assert [(row["version"], row["is_active"]) for row in refunds] == [("1", False), ("2", True)]

    # Промпт, версию которого поменял флаг: теперь его закрепляет флаг, и работает именно он.
    await send(rollout, "PUT", "/admin/flags/prompts", {"knowledge.answer": 2})

    moved = {prompt["id"]: prompt for prompt in (await get(rollout, "/admin/versions"))["prompts"]}
    assert (moved["knowledge.answer"]["active"], moved["knowledge.answer"]["pinned_by"]) == (
        2,
        "flag",
    )


async def test_the_shadow_shows_its_switch_its_queue_and_what_came_of_the_replays(
    rollout: Api,
) -> None:
    routes(rollout.harness.llm, "other")
    off = await get(rollout, "/admin/shadow")
    assert (off["enabled"], off["variant"], off["queue"]) == (False, "candidate", {})

    await send(rollout, "PUT", "/admin/flags/shadow", {"enabled": True})
    conversation = await rollout.create()
    await rollout.send(conversation, "Здравствуйте")
    await rollout.send(conversation, "Ещё раз здравствуйте")

    lined_up = await get(rollout, "/admin/shadow")
    assert (lined_up["enabled"], lined_up["queue"]) == (True, {"queued": 2})
    assert lined_up["figures"]["runs"] == 0

    store = rollout.harness.store
    first = await store.claim_shadow()
    second = await store.claim_shadow()
    assert first is not None and second is not None
    # Как сделал бы воркер. Первый повтор отличается итогом, а следующий не
    # сравнивается: теневой диалог больше не ждёт там, где ждал живой ход.
    live = TurnDone.model_validate(first.input)
    compared = ShadowTurn(
        result="compared",
        variant="candidate",
        figures=live.figures.model_copy(
            update={"outcome": "escalated", "escalation_reason": "TOOL_FAILURE"}
        ),
    )
    await store.finish_shadow(
        first,
        status="done",
        candidate=compared.model_dump(mode="json", exclude_none=True),
        diff={
            "outcome": {"live": {"outcome": "clarified"}, "shadow": {"outcome": "escalated"}},
            "cost": {"live": 0.001, "shadow": 0.002, "times": 2.0},
        },
    )
    skipped = ShadowTurn(
        result="skipped", variant="candidate", reason="the scenario is closed here"
    )
    await store.finish_shadow(
        second, status="done", candidate=skipped.model_dump(mode="json", exclude_none=True), diff={}
    )

    shown = await get(rollout, "/admin/shadow")
    assert shown["queue"] == {}
    assert shown["figures"] == {
        "runs": 2,
        "compared": 1,
        "skipped": 1,
        "failed": 0,
        "differing": 1,
        "dimensions": {"outcome": 1, "cost": 1},
    }
    assert [run["turn_no"] for run in shown["runs"]] == [2, 1]  # сначала последние
    assert shown["runs"][1]["live"]["variant"] == "stable"
    assert shown["runs"][1]["diff"]["outcome"]["shadow"]["outcome"] == "escalated"
    # В записи хранятся доллары; интерфейс оператора показывает рядом рубли.
    assert shown["runs"][1]["diff"]["cost"] == {
        "live": 0.001,
        "shadow": 0.002,
        "times": 2.0,
        "live_rub": 0.001 * RATE,
        "shadow_rub": 0.002 * RATE,
    }
    assert shown["runs"][0]["candidate"]["reason"] == "the scenario is closed here"


async def test_the_knowledge_base_is_read_again_from_the_repository(rollout: Api) -> None:
    response = await send(rollout, "POST", "/admin/rag/reindex")

    assert response.status_code == 200, response.text
    reindex = response.json()
    # В репозитории ничего не изменилось: каждый документ там, где его держит индекс.
    assert {report["status"] for report in reindex["documents"]} == {"unchanged"}
    assert {row["doc_id"] for row in reindex["index"]} == DOCUMENTS


async def test_faults_are_injected_into_the_services_and_taken_out_again(rollout: Api) -> None:
    before = await get(rollout, "/admin/chaos")
    assert before["targets"] == {
        "orders": ["get_order", "cancel_order"],
        "refunds": ["check_eligibility", "create_refund"],
    }
    assert before["modes"] == ["ok", "error", "timeout", "latency"]
    assert before["services"] == {
        "orders": {"rules": [], "available": True},
        "refunds": {"rules": [], "available": True},
    }

    fired: list[tuple[str, str]] = []
    rollout.harness.orders_chaos.report_to(lambda mode, target: fired.append((mode, target)))
    routes(rollout.harness.llm, "order_status")

    # Один сбой одного чтения: сразу повтор, и клиент ничего не замечает.
    once = {
        "target": "get_order",
        "mode": "error",
        "scope": "ORD-1001",
        "latency_ms": 0,
        "times": 1,
    }
    set_up = await send(rollout, "PUT", "/admin/chaos", {"service": "orders", "rules": [once]})

    assert set_up.status_code == 200, set_up.text
    assert set_up.json()["services"]["orders"] == {"rules": [once], "available": True}
    conversation = await rollout.create()
    retried = await rollout.send(conversation, "Где заказ ORD-1001?")
    assert sse_events(retried, "message")[-1]["text"].startswith("Заказ ORD-1001 доставлен")
    assert fired == [("error", "get_order")]
    # Сбой сработал столько раз, сколько задано, и самоустранился.
    assert (await get(rollout, "/admin/chaos"))["services"]["orders"]["rules"] == []

    # Сбой навсегда: чтение не проходит совсем, и клиента спрашивают, что делать.
    always = once | {"times": 0}
    await send(rollout, "PUT", "/admin/chaos", {"service": "orders", "rules": [always]})
    other = await rollout.create()
    stuck = await rollout.send(other, "Где заказ ORD-1001?")
    assert sse_events(stuck, "question")[-1]["kind"] == "failure_choice"
    assert fired == [("error", "get_order")] * 4  # один раз, затем каждая попытка второго хода

    cleared = await send(rollout, "DELETE", "/admin/chaos/orders")
    assert cleared.status_code == 200
    assert cleared.json()["services"]["orders"] == {"rules": [], "available": True}

    # До второго сервиса сбой добирается так же.
    refund = always | {"target": "create_refund"}
    put = await send(rollout, "PUT", "/admin/chaos", {"service": "refunds", "rules": [refund]})
    assert put.json()["services"]["refunds"]["rules"] == [refund]
    assert [rule.target for rule in rollout.harness.refunds_chaos.rules()] == ["create_refund"]
    assert (await send(rollout, "DELETE", "/admin/chaos/refunds")).status_code == 200
    assert rollout.harness.refunds_chaos.rules() == []


async def test_a_fault_that_names_what_is_not_there_is_refused(rollout: Api) -> None:
    refused = await send(
        rollout,
        "PUT",
        "/admin/chaos",
        {"service": "orders", "rules": [{"target": "create_refund"}]},
    )

    assert refused.status_code == 422
    assert refused.json()["error"] == {
        "code": "unknown_target",
        "message": "У сервиса заказов нет операции 'create_refund'.",
    }
    assert rollout.harness.orders_chaos.rules() == []
    assert (
        await send(rollout, "PUT", "/admin/chaos", {"service": "billing", "rules": []})
    ).status_code == 422
    assert (await send(rollout, "DELETE", "/admin/chaos/billing")).status_code == 422


async def test_a_service_that_is_away_is_said_to_be_so(rollout: Api) -> None:
    rollout.context.chaos = Chaos(
        URLS,
        ADMIN_TOKEN,
        transport=ServiceRouter(rollout.harness.orders, rollout.harness.refunds, [], away=8002),
    )

    state = await get(rollout, "/admin/chaos")

    assert state["services"]["orders"] == {"rules": [], "available": True}
    away = state["services"]["refunds"]
    assert (away["rules"], away["available"]) == ([], False)
    assert away["error"].startswith("Сервис возвратов не отвечает: ConnectError")
    refused = await send(rollout, "PUT", "/admin/chaos", {"service": "refunds", "rules": []})
    assert refused.status_code == 503
    # Сервис, который на месте, по-прежнему отвечает.
    reached = await send(rollout, "PUT", "/admin/chaos", {"service": "orders", "rules": []})
    assert reached.status_code == 200


async def test_without_a_token_the_services_are_not_asked(rollout: Api) -> None:
    rollout.context.chaos = Chaos(URLS, None)

    state = await get(rollout, "/admin/chaos")
    refused = await send(rollout, "PUT", "/admin/chaos", {"service": "orders", "rules": []})

    assert state["services"]["orders"] == {
        "rules": [],
        "available": False,
        "error": "В .env нет ADMIN_TOKEN: сервисы не примут запрос.",
    }
    assert refused.status_code == 503
    assert refused.json()["error"]["code"] == "not_configured"


async def test_the_routes_are_not_there_without_the_rollout(api: Api) -> None:
    """Процесс, собранный без механизма внедрения, —
    так собирают тесты, — не падает, а говорит об этом."""
    for path in ("/admin/rollout", "/admin/versions", "/admin/shadow", "/admin/chaos"):
        response = await api.client.get(path, headers=ADMIN)

        assert response.status_code == 503, path
        assert response.json()["error"]["code"] == "not_built"
