"""Returns the mock services to their seed: every order, every refund, no faults — `make seed`.

    uv run python scripts/reset_seed.py

The services keep what a dialogue did — a refund made stays made, an order cancelled stays
cancelled — in files under data/mock, from one start to the next. Before a showing, or after a
rehearsal, this takes them back to what data/seed holds.

Needs the mock services running, and the admin token of the environment (`ADMIN_TOKEN` in
`.env`): the same token the services ask for at their own endpoints.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import httpx2

from app.config import Settings
from app.observability.logging import configure_logging
from app.runtime import run_async

TIMEOUT = 10.0


class Refused(Exception):
    """A service is away, or would not take the token: nothing was returned to the seed."""


async def reset(
    settings: Settings, transport: httpx2.AsyncBaseTransport | None = None
) -> dict[str, str]:
    """What each service said when it was returned to its seed.

    The faults go first: a service that is failing would not answer the reset.
    """
    if settings.admin_token is None:
        raise Refused("no admin token is set: put ADMIN_TOKEN into .env")
    headers = {"X-Admin-Token": settings.admin_token.get_secret_value()}
    urls = {"orders": settings.orders_service_url, "refunds": settings.refunds_service_url}
    said: dict[str, str] = {}
    async with httpx2.AsyncClient(timeout=TIMEOUT, transport=transport) as client:
        for name, base in urls.items():
            try:
                # With chaos switched off on a service there is nothing to clear there (404).
                await client.delete(f"{base}/chaos", headers=headers)
                response = await client.post(f"{base}/admin/reset", headers=headers)
            except httpx2.HTTPError as error:
                raise Refused(f"the {name} service does not answer at {base}: {error}") from error
            if response.status_code != 200:
                raise Refused(
                    f"the {name} service refused: {response.status_code} {response.text[:200]}"
                )
            said[name] = str(response.json().get("message", "returned to the seed"))
    return said


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reset_seed", description="Return the mock services to their seed"
    )
    parser.parse_args(argv)
    configure_logging("ERROR")
    try:
        said = run_async(reset(Settings()))
    except Refused as error:
        print(error, file=sys.stderr)
        return 1
    for name, line in said.items():
        print(f"  {name:<8} {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
