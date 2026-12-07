from enum import StrEnum


class ChaosRuleMode(StrEnum):
    ERROR = "error"
    LATENCY = "latency"
    OK = "ok"
    TIMEOUT = "timeout"

    def __str__(self) -> str:
        return str(self.value)
