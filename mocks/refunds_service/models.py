"""Модели API и домена сервиса возвратов."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

EligibilityCode = Literal["OK", "ORDER_NOT_DELIVERED", "RETURN_WINDOW_CLOSED", "ALREADY_REFUNDED"]


class EligibilityRequest(BaseModel):
    order_id: str
    reason: str | None = None
    amount: float | None = None


class EligibilityResponse(BaseModel):
    eligible: bool
    code: EligibilityCode
    # Максимум, который можно вернуть по этому заказу прямо сейчас; ноль, если права на возврат нет.
    max_amount: float
    currency: str
    policy_ref: str


class CreateRefundRequest(BaseModel):
    order_id: str
    reason: str = Field(min_length=1)
    amount: float = Field(gt=0)


class Refund(BaseModel):
    id: str
    order_id: str
    amount: float
    currency: str
    status: Literal["created"] = "created"
    created_at: datetime


class ServiceSettings(BaseModel):
    # Окно возврата в днях; повторяет активную версию политики возврата.
    refund_window_days: int = Field(ge=0, le=3650)
