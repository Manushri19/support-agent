"""Expand email_accounts.configuration_reference from VARCHAR(512) to TEXT.

Revision ID: 20261218_0008
Revises: 20261218_0007
Create Date: 2026-12-18 18:05:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261218_0008"
down_revision: str | Sequence[str] | None = "20261218_0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("email_accounts") as batch_op:
        batch_op.alter_column(
            "configuration_reference",
            existing_type=sa.String(length=512),
            type_=sa.Text(),
            existing_nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("email_accounts") as batch_op:
        batch_op.alter_column(
            "configuration_reference",
            existing_type=sa.Text(),
            type_=sa.String(length=512),
            existing_nullable=False,
            postgresql_using="LEFT(configuration_reference, 512)",
        )
