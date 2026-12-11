"""The admin routes: closed without a token, and the work they let an operator do."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr

from app.orchestrator import texts
from app.orchestrator.state import Release
from app.state.models import Conversation
from tests.helpers import sse_events
from tests.integration.api.conftest import ADMIN, Api, advance, routes

pytestmark = pytest.mark.integration


async def with_operator(conversation: Conversation) -> Release:
    """A variant in which an irreversible action waits for a person."""
    return Release(human_approval_required=True)


async def refund_awaiting_operator(api: Api) -> tuple[UUID, dict[str, Any]]:
    """A dialogue confirmed by the customer and now waiting for the operator."""
    api.context.release_of = with_operator
    routes(api.harness.llm, "refund", "other")
    api.harness.llm.decides("slot", {"reason": "не подошёл размер"})
    conversation_id = await api.create()
    await api.send(conversation_id, "Вернуть товар из заказа ORD-1001, не подошёл размер")
    events = await api.send(conversation_id, "Да")
    return conversation_id, dict(sse_events(events, "question")[-1])


async def get_json(api: Api, path: str) -> Any:
    response = await api.client.get(path, headers=ADMIN)
    assert response.status_code == 200, response.text
    return response.json()


async def test_the_admin_routes_are_not_there_without_the_token_being_set(api: Api) -> None:
    for enabled, token in ((False, SecretStr("test-admin-token")), (True, None)):
        api.context.settings.admin_enabled = enabled
        api.context.settings.admin_token = token
        response = await api.client.get("/admin/approvals", headers=ADMIN)
        assert response.status_code == 404
        response = await api.client.post("/admin/tickets/x/decide", headers=ADMIN)
        assert response.status_code in (404, 405)


async def test_the_admin_routes_ask_for_the_token(api: Api) -> None:
    refused = await api.client.get("/admin/approvals")
    assert refused.status_code == 401
    wrong = await api.client.get("/admin/approvals", headers={"X-Admin-Token": "wrong"})
    assert wrong.json()["error"] == {
        "code": "unauthorized",
        "message": "Нужен токен администратора.",
    }
    bearer = await api.client.get(
        "/admin/approvals", headers={"Authorization": "Bearer test-admin-token"}
    )
    assert bearer.status_code == 200


async def test_an_approval_is_listed_and_the_decision_runs_the_action(api: Api) -> None:
    conversation_id, question = await refund_awaiting_operator(api)

    [row] = await get_json(api, "/admin/approvals")

    assert (row["id"], row["conversation_id"], row["status"]) == (
        question["approval_id"],
        str(conversation_id),
        "pending",
    )
    assert row["action"]["amount"] == 7990.0
    assert row["comments"] == []

    # A message from the customer meanwhile reaches the operator as a comment.
    await api.send(conversation_id, "Очень жду")
    [row] = await get_json(api, "/admin/approvals")
    assert [item["text"] for item in row["comments"]] == ["Очень жду"]

    response = await api.client.post(
        f"/admin/approvals/{row['id']}/decide",
        json={"decision": "approved", "note": "Проверила заказ"},
        headers=ADMIN,
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["outcome"] == "action_created"
    assert result["text"].startswith("Возврат 7 990 ₽ по заказу ORD-1001 создан")
    assert await get_json(api, "/admin/approvals") == []
    state = await api.state(conversation_id)
    assert (state["messages"][-1]["content"], state["scenario"]) == (result["text"], None)
    assert await api.harness.refund_allowed() is False
    assert api.context.lock.held == set()
    trail = await api.harness.store.audit_trail(conversation_id)
    assert [entry.event_type for entry in trail][-2:] == ["approval_decided", "action_executed"]


async def test_a_decision_on_an_inactive_approval_is_refused(api: Api) -> None:
    _, question = await refund_awaiting_operator(api)
    path = f"/admin/approvals/{question['approval_id']}/decide"

    rejected = await api.client.post(
        path, json={"decision": "rejected", "note": "Нужно фото"}, headers=ADMIN
    )

    assert rejected.status_code == 200
    assert rejected.json()["outcome"] == "declined"
    assert await api.harness.refund_allowed() is True
    again = await api.client.post(path, json={"decision": "approved"}, headers=ADMIN)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "not_pending"
    unknown = await api.client.post(
        f"/admin/approvals/{uuid4()}/decide", json={"decision": "approved"}, headers=ADMIN
    )
    assert unknown.status_code == 404
    nonsense = await api.client.post(path, json={"decision": "maybe"}, headers=ADMIN)
    assert nonsense.status_code == 422


async def test_an_approval_that_timed_out_is_closed_not_decided(api: Api) -> None:
    _, question = await refund_awaiting_operator(api)
    advance(api.harness, hours=25)

    assert await get_json(api, "/admin/approvals") == []
    response = await api.client.post(
        f"/admin/approvals/{question['approval_id']}/decide",
        json={"decision": "approved"},
        headers=ADMIN,
    )

    assert response.status_code == 409
    approval = await api.harness.store.approval(UUID(question["approval_id"]))
    assert approval is not None and approval.status == "expired"
    assert await api.harness.refund_allowed() is True


async def test_a_ticket_can_be_read_and_handed_back_to_the_bot(api: Api) -> None:
    routes(api.harness.llm, "other")
    conversation_id = await api.create()
    events = await api.send(conversation_id, "Позовите оператора")
    number = sse_events(events, "escalation")[0]["ticket_id"]

    [ticket] = await get_json(api, "/admin/tickets")

    assert (ticket["number"], ticket["reason"], ticket["status"]) == (
        number,
        "USER_REQUESTED",
        "open",
    )
    detail = await get_json(api, f"/admin/tickets/{ticket['id']}")
    assert [row["role"] for row in detail["messages"]] == ["user", "assistant"]
    assert (
        detail["summary"]["recommended"] == "Клиент просит человека: продолжить диалог в этом чате."
    )
    missing = await api.client.get(f"/admin/tickets/{uuid4()}", headers=ADMIN)
    assert missing.status_code == 404

    # While the ticket is open the bot only takes notes for the operator.
    await api.send(conversation_id, "Ну что там?")
    detail = await get_json(api, f"/admin/tickets/{ticket['id']}")
    assert [row["kind"] for row in detail["messages"]] == [None, "escalation", None, "receipt"]

    released = await api.client.post(f"/admin/tickets/{ticket['id']}/release", headers=ADMIN)

    assert released.status_code == 200
    assert released.json()["status"] == "released"
    again = await api.client.post(f"/admin/tickets/{ticket['id']}/release", headers=ADMIN)
    assert again.status_code == 409
    assert (await api.state(conversation_id))["status"] == "active"
    # The bot answers again, and the old router script still holds: the request is unclear.
    events = await api.send(conversation_id, "Где заказ ORD-1001?")
    assert sse_events(events, "message")[-1]["text"] == texts.CLARIFY
    assert api.harness.llm.count("router") == 2
