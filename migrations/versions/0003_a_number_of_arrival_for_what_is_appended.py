"""A number of arrival for what is appended: shadow_queue, rollout_events, audit_log

These three are read in the order they were written in: the worker takes the turns in line
oldest first, the journal tells what was done to a release and in what order, the audit trail
says what happened to a dialogue. All three were ordered by `created_at`.

`created_at` is what a clock said when the row was made, and a clock is not a counter. In the
virtual machine of Docker Desktop on Windows it is stepped back when it has run ahead — five
times in two and a half minutes on the machine where this was caught, by up to 2.4 seconds —
and a row written later reads as earlier: a test of the shadow saw the replay of turn 1 as the
last run after turn 2 had been replayed and skipped, and the turns of one dialogue could have
been taken out of order.

`position` only grows. The rows there are already are numbered in the order they lie in.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-11 23:30:00.000000+00:00

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: The tables where the order of arrival is read, and the index that reads the last rows by it.
TABLES = (
    ("shadow_queue", "ix_shadow_queue_position"),
    ("rollout_events", "ix_rollout_events_position"),
    ("audit_log", None),
)


def upgrade() -> None:
    for table, index in TABLES:
        op.add_column(table, sa.Column("position", sa.BigInteger(), sa.Identity(), nullable=False))
        if index is not None:
            op.create_index(index, table, ["position"], unique=False)


def downgrade() -> None:
    for table, index in reversed(TABLES):
        if index is not None:
            op.drop_index(index, table_name=table)
        op.drop_column(table, "position")
