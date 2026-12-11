"""shadow_runs: the live side of a run is called `live`

`primary` is a word of SQL: every query written by hand against the table had to quote it.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11 19:40:00.000000+00:00

"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column("shadow_runs", "primary", new_column_name="live")


def downgrade() -> None:
    op.alter_column("shadow_runs", "live", new_column_name="primary")
