"""Errors of the tool layer: one code per failure, each with a wording the customer understands."""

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

#: Another request with the same idempotency key is still running: a retry may replay its answer.
IN_PROGRESS = "REQUEST_IN_PROGRESS"
NOT_CANCELLABLE_CODES = frozenset({"ALREADY_CANCELLED", "NOT_CANCELLABLE"})
#: Codes of calls that did not work. The others are the service answering "no" to a request
#: it understood: an order that is not there, an action its rules refuse.
FAILED_CODES = frozenset({"SERVICE_UNAVAILABLE", "RATE_LIMITED", "INVALID_INPUT"})


class ToolError(Exception):
    """A tool call failed. `transient` marks the failures a retry could fix."""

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
        """The call did not work, as opposed to the service having answered with a refusal."""
        return self.transient or self.code in FAILED_CODES

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "tool": self.tool,
            "detail": self.detail,
            "transient": self.transient,
        }


def classify(tool: str, status: int, code: str | None) -> tuple[ToolErrorCode, bool]:
    """The tool error code and whether a retry could help, from the status and the body code."""
    if status == 429:
        return "RATE_LIMITED", True
    if status >= 500 or status == 408:
        return "SERVICE_UNAVAILABLE", True
    if status == 404:
        # Also the answer to somebody else's order: the service does not reveal it exists.
        return "ORDER_NOT_FOUND", False
    if status == 409:
        if code in NOT_CANCELLABLE_CODES:
            return "NOT_CANCELLABLE", False
        return "CONFLICT", code == IN_PROGRESS
    if status == 422 and tool.startswith("refunds."):
        return "NOT_ELIGIBLE", False
    return "INVALID_INPUT", False
