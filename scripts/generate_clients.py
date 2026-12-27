"""Экспортировать OpenAPI-документы mock-сервисов и сгенерировать их типизированные клиенты.

Запускайте после изменения контракта mock-сервиса: `make clients`.
Документы ложатся в contracts/, клиенты — в app/integrations/clients/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI

from mocks.common import ChaosRegistry, IdempotencyStore, InMemoryKeyValue
from mocks.orders_service.main import OrdersServiceSettings
from mocks.orders_service.main import create_app as create_orders_app
from mocks.refunds_service.main import RefundsServiceSettings
from mocks.refunds_service.main import create_app as create_refunds_app

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS = ROOT / "contracts"
CLIENTS = ROOT / "app" / "integrations" / "clients"
SERVICES: dict[str, tuple[str, str, FastAPI]] = {}


def _orders_app(state_dir: Path) -> FastAPI:
    settings = OrdersServiceSettings(_env_file=None, state_dir=state_dir, redis_url=None)
    return create_orders_app(
        settings, idempotency=IdempotencyStore(InMemoryKeyValue(), "orders"), chaos=ChaosRegistry()
    )


def _refunds_app(state_dir: Path) -> FastAPI:
    settings = RefundsServiceSettings(_env_file=None, state_dir=state_dir, redis_url=None)
    return create_refunds_app(
        settings,
        idempotency=IdempotencyStore(InMemoryKeyValue(), "refunds"),
        chaos=ChaosRegistry(),
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        state_dir = Path(tmp)
        services = {
            "orders_service": ("orders_client", _orders_app(state_dir)),
            "refunds_service": ("refunds_client", _refunds_app(state_dir)),
        }
        CONTRACTS.mkdir(parents=True, exist_ok=True)
        CLIENTS.mkdir(parents=True, exist_ok=True)

        # Генератор форматирует результат с помощью ruff из PATH.
        env = dict(os.environ)
        env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"

        for contract_name, (package_name, app) in services.items():
            contract_path = CONTRACTS / f"{contract_name}.json"
            contract_path.write_text(
                json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "openapi_python_client",
                    "generate",
                    "--path",
                    str(contract_path),
                    "--output-path",
                    str(CLIENTS / package_name),
                    "--meta",
                    "none",
                    "--overwrite",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                print(result.stdout, result.stderr, file=sys.stderr)
                return result.returncode
            print(f"{contract_name}: contract and {package_name} are up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
