"""Ошибки слоя инструментов: один код на каждый сбой, у каждого — формулировка, понятная клиенту."""

from __future__ import annotations

from typing import Any, Literal

ToolErrorCode = Literal[
    "ORDER_NOT_FOUND",
    "NOT_CANCELLABLE",
    "NOT_ELIGIBLE",
    "CONFLICT",
    "RATE_LIMITED",
    "INVALID_INPUT",
    "SERVICE_UNAVAILABLE",
]

CUSTOMER_WORDS: dict[ToolErrorCode, str] = {
    "ORDER_NOT_FOUND": "Заказ с таким номером не найден. Проверьте номер заказа.",
    "NOT_CANCELLABLE": "Этот заказ уже нельзя отменить.",
    "NOT_ELIGIBLE": "Возврат для этого заказа недоступен.",
    "CONFLICT": "Действие с этим заказом уже выполнено.",
    "RATE_LIMITED": "Слишком много обращений. Попробуйте через минуту.",
    "INVALID_INPUT": "Не удалось обработать запрос. Проверьте данные.",
    "SERVICE_UNAVAILABLE": "Сервис временно недоступен.",
}

#: Другой запрос с тем же ключом идемпотентности ещё выполняется: повтор может вернуть его ответ.
IN_PROGRESS = "REQUEST_IN_PROGRESS"
NOT_CANCELLABLE_CODES = frozenset({"ALREADY_CANCELLED", "NOT_CANCELLABLE"})
#: Коды вызовов, которые не сработали. Остальные — ответ сервиса «нет» на
#: понятный ему запрос: заказа не существует или действие запрещено его правилами.
FAILED_CODES = frozenset({"SERVICE_UNAVAILABLE", "RATE_LIMITED", "INVALID_INPUT"})


class ToolError(Exception):
    """Вызов инструмента не удался. `transient` помечает сбои, которые может исправить повтор."""

    def __init__(
        self,
        code: ToolErrorCode,
        *,
        tool: str,
        detail: str = "",
        transient: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(f"{tool}: {code}" + (f" ({detail})" if detail else ""))
        self.code = code
        self.tool = tool
        self.detail = detail
        self.transient = transient
        self.status_code = status_code

    @property
    def customer_message(self) -> str:
        return CUSTOMER_WORDS[self.code]

    @property
    def failed(self) -> bool:
        """Вызов не сработал, в отличие от случая, когда сервис ответил отказом."""
        return self.transient or self.code in FAILED_CODES

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "tool": self.tool,
            "detail": self.detail,
            "transient": self.transient,
        }


def classify(tool: str, status: int, code: str | None) -> tuple[ToolErrorCode, bool]:
    """Код ошибки инструмента и то, поможет ли повтор, — по статусу и коду из тела ответа."""
    if status == 429:
        return "RATE_LIMITED", True
    if status >= 500 or status == 408:
        return "SERVICE_UNAVAILABLE", True
    if status == 404:
        # Так же сервис отвечает на чужой заказ: он не раскрывает, что тот существует.
        return "ORDER_NOT_FOUND", False
    if status == 409:
        if code in NOT_CANCELLABLE_CODES:
            return "NOT_CANCELLABLE", False
        return "CONFLICT", code == IN_PROGRESS
    if status == 422 and tool.startswith("refunds."):
        return "NOT_ELIGIBLE", False
    return "INVALID_INPUT", False
