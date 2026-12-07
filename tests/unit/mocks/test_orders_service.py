"""orders-service: lookup, cancellation, idempotency, chaos, admin endpoints."""

from __future__ import annotations

import pytest

from mocks.common import ChaosRegistry, UnavailableIdempotency
from tests.helpers import ADMIN_TOKEN, ANYA, MockApps, asgi_client

CUSTOMER = {"X-Customer-Id": ANYA}


async def test_returns_an_order_of_the_customer(mock_apps: MockApps) -> None:
    async with asgi_client(mock_apps.orders()) as client:
        response = await client.get("/orders/ORD-1001", headers=CUSTOMER)

    assert response.status_code == 200
    order = response.json()
    assert order["status"] == "delivered"
    assert order["total_amount"] == order["paid_amount"] == 7990.0
    assert order["delivered_at"] is not None


@pytest.mark.parametrize("order_id", ["ORD-1005", "ORD-9999"])
async def test_foreign_or_missing_order_is_not_found(mock_apps: MockApps, order_id: str) -> None:
    async with asgi_client(mock_apps.orders()) as client:
        response = await client.get(f"/orders/{order_id}", headers=CUSTOMER)

    assert response.status_code == 404
    assert response.json() == {"code": "ORDER_NOT_FOUND", "message": "Order not found"}


async def test_customer_header_is_required(mock_apps: MockApps) -> None:
    async with asgi_client(mock_apps.orders()) as client:
        response = await client.get("/orders/ORD-1001")

    assert response.status_code == 400
    assert response.json()["code"] == "CUSTOMER_ID_REQUIRED"


async def test_cancel_is_replayed_for_the_same_key_and_body(mock_apps: MockApps) -> None:
    app = mock_apps.orders()
    headers = {**CUSTOMER, "Idempotency-Key": "key-1"}
    body = {"reason": "before dispatch"}

    async with asgi_client(app) as client:
        first = await client.post("/orders/ORD-1003/cancel", json=body, headers=headers)
        second = await client.post("/orders/ORD-1003/cancel", json=body, headers=headers)
        order = await client.get("/orders/ORD-1003", headers=CUSTOMER)

    assert first.status_code == 200
    assert first.json()["status"] == "cancelled"
    assert first.headers["Idempotency-Replayed"] == "false"
    assert second.json() == first.json()
    assert second.headers["Idempotency-Replayed"] == "true"
    assert order.json()["status"] == "cancelled"


async def test_replay_survives_a_restart(mock_apps: MockApps) -> None:
    headers = {**CUSTOMER, "Idempotency-Key": "key-1"}
    body = {"reason": "before dispatch"}
    async with asgi_client(mock_apps.orders()) as client:
        await client.post("/orders/ORD-1003/cancel", json=body, headers=headers)

    restarted = mock_apps.orders()
    async with asgi_client(restarted) as client:
        replayed = await client.post("/orders/ORD-1003/cancel", json=body, headers=headers)

    assert replayed.status_code == 200
    assert replayed.headers["Idempotency-Replayed"] == "true"


async def test_same_key_with_another_body_is_rejected(mock_apps: MockApps) -> None:
    headers = {**CUSTOMER, "Idempotency-Key": "key-1"}
    async with asgi_client(mock_apps.orders()) as client:
        await client.post("/orders/ORD-1003/cancel", json={"reason": "a"}, headers=headers)
        response = await client.post(
            "/orders/ORD-1003/cancel", json={"reason": "b"}, headers=headers
        )

    assert response.status_code == 409
    assert response.json()["code"] == "IDEMPOTENCY_KEY_REUSED"


async def test_key_is_required(mock_apps: MockApps) -> None:
    async with asgi_client(mock_apps.orders()) as client:
        response = await client.post("/orders/ORD-1003/cancel", json={}, headers=CUSTOMER)
        order = await client.get("/orders/ORD-1003", headers=CUSTOMER)

    assert response.status_code == 400
    assert response.json()["code"] == "IDEMPOTENCY_KEY_REQUIRED"
    assert order.json()["status"] == "processing"


async def test_cancel_twice_with_different_keys_conflicts(mock_apps: MockApps) -> None:
    async with asgi_client(mock_apps.orders()) as client:
        await client.post(
            "/orders/ORD-1003/cancel", json={}, headers={**CUSTOMER, "Idempotency-Key": "k1"}
        )
        response = await client.post(
            "/orders/ORD-1003/cancel", json={}, headers={**CUSTOMER, "Idempotency-Key": "k2"}
        )

    assert response.status_code == 409
    assert response.json()["code"] == "ALREADY_CANCELLED"


async def test_delivered_order_cannot_be_cancelled(mock_apps: MockApps) -> None:
    async with asgi_client(mock_apps.orders()) as client:
        response = await client.post(
            "/orders/ORD-1001/cancel", json={}, headers={**CUSTOMER, "Idempotency-Key": "k1"}
        )

    assert response.status_code == 409
    assert response.json()["code"] == "NOT_CANCELLABLE"


async def test_without_idempotency_storage_the_cancel_is_refused(mock_apps: MockApps) -> None:
    app = mock_apps.orders(idempotency=UnavailableIdempotency())
    async with asgi_client(app) as client:
        response = await client.post(
            "/orders/ORD-1003/cancel", json={}, headers={**CUSTOMER, "Idempotency-Key": "k1"}
        )
        order = await client.get("/orders/ORD-1003", headers=CUSTOMER)

    assert response.status_code == 503
    assert response.json()["code"] == "IDEMPOTENCY_UNAVAILABLE"
    assert order.json()["status"] == "processing"


async def test_chaos_error_hits_only_its_scope_and_recovers(mock_apps: MockApps) -> None:
    chaos = ChaosRegistry()
    app = mock_apps.orders(chaos=chaos)
    async with asgi_client(app) as client:
        await client.post(
            "/chaos",
            json={"rules": [{"target": "get_order", "mode": "error", "scope": "ORD-1001"}]},
            headers={"X-Admin-Token": ADMIN_TOKEN},
        )
        other = await client.get("/orders/ORD-1002", headers=CUSTOMER)
        injected = await client.get("/orders/ORD-1001", headers=CUSTOMER)
        await client.delete("/chaos", headers={"X-Admin-Token": ADMIN_TOKEN})
        recovered = await client.get("/orders/ORD-1001", headers=CUSTOMER)

    assert other.status_code == 200
    assert injected.status_code == 503
    assert injected.json()["code"] == "CHAOS_ERROR"
    assert recovered.status_code == 200


async def test_chaos_timeout_then_retry_replays(mock_apps: MockApps) -> None:
    app = mock_apps.orders()
    headers = {**CUSTOMER, "Idempotency-Key": "key-1"}
    async with asgi_client(app) as client:
        await client.post(
            "/chaos",
            json={"rules": [{"target": "cancel_order", "mode": "timeout", "times": 1}]},
            headers={"X-Admin-Token": ADMIN_TOKEN},
        )
        # The first call completes after the injected delay; the retry gets the stored response.
        first = await client.post("/orders/ORD-1003/cancel", json={}, headers=headers)
        second = await client.post("/orders/ORD-1003/cancel", json={}, headers=headers)

    assert first.status_code == 200
    assert second.headers["Idempotency-Replayed"] == "true"
    assert second.json() == first.json()


async def test_reset_restores_the_seed(mock_apps: MockApps) -> None:
    async with asgi_client(mock_apps.orders()) as client:
        await client.post(
            "/orders/ORD-1003/cancel", json={}, headers={**CUSTOMER, "Idempotency-Key": "k1"}
        )
        reset = await client.post("/admin/reset", headers={"X-Admin-Token": ADMIN_TOKEN})
        order = await client.get("/orders/ORD-1003", headers=CUSTOMER)

    assert reset.status_code == 200
    assert order.json()["status"] == "processing"


@pytest.mark.parametrize("token", [None, "wrong"])
async def test_admin_endpoints_reject_a_bad_token(mock_apps: MockApps, token: str | None) -> None:
    headers = {} if token is None else {"X-Admin-Token": token}
    async with asgi_client(mock_apps.orders()) as client:
        response = await client.post("/chaos", json={"rules": []}, headers=headers)

    assert response.status_code == 403
    assert response.json()["code"] == "ADMIN_TOKEN_INVALID"


async def test_admin_endpoints_are_404_when_chaos_is_disabled(mock_apps: MockApps) -> None:
    async with asgi_client(mock_apps.orders(chaos_enabled=False)) as client:
        response = await client.get("/chaos", headers={"X-Admin-Token": ADMIN_TOKEN})

    assert response.status_code == 404
