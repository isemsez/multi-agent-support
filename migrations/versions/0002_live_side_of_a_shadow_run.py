"""shadow_runs: живая сторона прогона называется `live`

`primary` — слово языка SQL: каждый написанный вручную
запрос к таблице должен был заключать его в кавычки.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11 19:40:00.000000+00:00

"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

# Идентификаторы ревизий, их использует Alembic.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column("shadow_runs", "primary", new_column_name="live")


def downgrade() -> None:
    op.alter_column("shadow_runs", "live", new_column_name="primary")
