from enum import StrEnum


class EligibilityResponseCode(StrEnum):
    ALREADY_REFUNDED = "ALREADY_REFUNDED"
    OK = "OK"
    ORDER_NOT_DELIVERED = "ORDER_NOT_DELIVERED"
    RETURN_WINDOW_CLOSED = "RETURN_WINDOW_CLOSED"

    def __str__(self) -> str:
        return str(self.value)
