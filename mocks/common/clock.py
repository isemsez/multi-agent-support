"""Clock with an override, so eligibility windows can be frozen for tests and demos."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta


class Clock:
    def __init__(self, override: datetime | None = None) -> None:
        self._override = override

    @classmethod
    def from_iso(cls, value: str | None) -> Clock:
        """Accept a full timestamp or a date (taken as midnight UTC). None means the real clock."""
        if not value:
            return cls()
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return cls(parsed)

    def now(self) -> datetime:
        if self._override is not None:
            return self._override
        return datetime.now(UTC)

    def days_ago(self, days: float) -> datetime:
        return self.now() - timedelta(days=days)

    @staticmethod
    def age_in_days(moment: datetime, now: datetime) -> float:
        return (now - moment).total_seconds() / 86400
