"""Порядковый номер прибытия для дописываемых строк: shadow_queue, rollout_events, audit_log

Эти три читаются в порядке записи. Воркер берёт ходы из очереди от старейших, журнал
рассказывает, что сделано с релизом и в каком порядке, аудит говорит, что случилось с диалогом.

`created_at` — то, что показали часы, когда строку создали, а часы — не счётчик.
В виртуальной машине Docker Desktop на Windows часы отступают назад, когда
убежали вперёд. На одной машине это случилось пять раз за две с половиной
минуты, каждый раз до 2,4 секунды. Из-за этого строка, записанная позже, читается
как более ранняя. Ходы одного диалога могли уйти из очереди не по порядку.

`position` только растёт. Строки там уже пронумерованы в том порядке, в каком лежат.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-11 23:30:00.000000+00:00

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# Идентификаторы ревизий, их использует Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: Таблицы, где читается порядок прибытия, и индекс, по которому берутся последние строки.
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
