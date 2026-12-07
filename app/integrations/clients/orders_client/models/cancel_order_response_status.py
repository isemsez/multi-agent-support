from enum import StrEnum


class CancelOrderResponseStatus(StrEnum):
    CANCELLED = "cancelled"
    DELIVERED = "delivered"
    PROCESSING = "processing"
    SHIPPED = "shipped"

    def __str__(self) -> str:
        return str(self.value)
