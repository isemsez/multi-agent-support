"""Возвращает mock-сервисы к их семени: каждый заказ, каждый возврат, без сбоев — `make seed`.

    uv run python scripts/reset_seed.py

Сервисы помнят, что сделал диалог: сделанный возврат остаётся сделанным, отменённый заказ
    остаётся отменённым. Это лежит в файлах под data/mock и переживает перезапуск. Перед
    показом или после репетиции этот скрипт возвращает их к тому, что хранит data/seed.

Нужны работающие mock-сервисы и токен admin из окружения (`ADMIN_TOKEN`
    в `.env`): тот же токен, что сервисы требуют на своих эндпоинтах.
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
    """Сервис недоступен или не принял токен: к семени ничего не вернулось."""


async def reset(
    settings: Settings, transport: httpx2.AsyncBaseTransport | None = None
) -> dict[str, str]:
    """Что сказал каждый сервис, когда его вернули к семени.

    Сначала снимаются сбои: сбоящий сервис не ответил бы на сброс.
    """
    if settings.admin_token is None:
        raise Refused("no admin token is set: put ADMIN_TOKEN into .env")
    headers = {"X-Admin-Token": settings.admin_token.get_secret_value()}
    urls = {"orders": settings.orders_service_url, "refunds": settings.refunds_service_url}
    said: dict[str, str] = {}
    async with httpx2.AsyncClient(timeout=TIMEOUT, transport=transport) as client:
        for name, base in urls.items():
            try:
                # Если у сервиса сбои выключены, там нечего снимать (404).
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
