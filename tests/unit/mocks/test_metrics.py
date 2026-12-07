"""The mock services count their requests and the faults injected into them, for Prometheus."""

from __future__ import annotations

from tests.helpers import ADMIN_TOKEN, ANYA, MockApps, asgi_client

ORDER = 'method="GET",route="/orders/{order_id}",service="orders-service",status='
LATENCY = (
    'mock_request_latency_seconds_count{route="/orders/{order_id}",service="orders-service"} 2.0'
)
CHAOS = 'mock_chaos_hits_total{mode="error",service="orders-service",target="get_order"} 1.0'


async def test_a_service_counts_its_requests_and_the_faults_injected_into_them(
    mock_apps: MockApps,
) -> None:
    orders = mock_apps.orders()
    async with asgi_client(orders) as client:
        injected = await client.post(
            "/chaos",
            json={"rules": [{"target": "get_order", "scope": "ORD-1002", "mode": "error"}]},
            headers={"X-Admin-Token": ADMIN_TOKEN},
        )
        assert injected.status_code == 200
        await client.get("/orders/ORD-1001", headers={"X-Customer-Id": ANYA})
        await client.get("/orders/ORD-1002", headers={"X-Customer-Id": ANYA})
        await client.get("/healthz")
        body = (await client.get("/metrics")).text

    assert body.startswith("# HELP")
    assert f'mock_requests_total{{{ORDER}"200"}} 1.0' in body
    assert f'mock_requests_total{{{ORDER}"503"}} 1.0' in body
    assert LATENCY in body
    assert CHAOS in body
    assert (
        'mock_requests_total{method="POST",route="/chaos",service="orders-service",status="200"}'
    ) in body
    # The label is the route: an order id does not make a series of its own.
    assert "ORD-1001" not in body
    # Probes and the scraping itself are not counted: they would count the monitoring.
    assert "healthz" not in body
    assert 'route="/metrics"' not in body
