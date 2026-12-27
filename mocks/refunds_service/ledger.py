"""Хранилище возвратов: JSON-файл, на заказ приходится максимум один возврат."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from mocks.common.clock import Clock
from mocks.common.errors import ServiceError
from mocks.common.storage import JsonStateStore
from mocks.orders_service.models import Order
from mocks.refunds_service.models import Refund


class SeedRefund(BaseModel):
    order_id: str
    amount: float
    created_days_ago: float


def load_seed(seed_path: Path, clock: Clock) -> list[Refund]:
    if not seed_path.exists():
        return []
    rows = [
        SeedRefund.model_validate(row) for row in json.loads(seed_path.read_text(encoding="utf-8"))
    ]
    return [
        Refund(
            id=f"RF-SEED-{index:04d}",
            order_id=row.order_id,
            amount=row.amount,
            currency="RUB",
            created_at=clock.days_ago(row.created_days_ago),
        )
        for index, row in enumerate(rows, start=1)
    ]


class RefundLedger:
    def __init__(
        self, refunds: list[Refund], store: JsonStateStore, seed_path: Path, clock: Clock
    ) -> None:
        self._refunds = refunds
        self._store = store
        self._seed_path = seed_path
        self._clock = clock

    @classmethod
    def open(cls, store: JsonStateStore, seed_path: Path, clock: Clock) -> RefundLedger:
        data = store.load()
        if data is not None:
            refunds = [Refund.model_validate(row) for row in data["refunds"]]
        else:
            refunds = load_seed(seed_path, clock)
        ledger = cls(refunds, store, seed_path, clock)
        ledger.save()
        return ledger

    def reset(self) -> None:
        self._refunds = load_seed(self._seed_path, self._clock)
        self.save()

    def save(self) -> None:
        self._store.save({"refunds": [refund.model_dump(mode="json") for refund in self._refunds]})

    def has(self, order_id: str) -> bool:
        return any(refund.order_id == order_id for refund in self._refunds)

    def create(self, order: Order, amount: float) -> Refund:
        # Бизнес-инвариант: один возврат на заказ, какими
        # бы ключами идемпотентности ни пользовались.
        if self.has(order.id):
            raise ServiceError(409, "ALREADY_REFUNDED", "The order already has a refund")
        refund = Refund(
            id=f"RF-{len(self._refunds) + 1:04d}",
            order_id=order.id,
            amount=amount,
            currency=order.currency,
            created_at=self._clock.now(),
        )
        self._refunds.append(refund)
        self.save()
        return refund
