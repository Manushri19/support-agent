"""Add subject, body_text, and body_html payload columns to outbound_deliveries.

Revision ID: 20261217_0004
Revises: 20261217_0003
Create Date: 2026-12-17 22:15:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261217_0004"
down_revision: str | Sequence[str] | None = "20261217_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "outbound_deliveries",
        sa.Column("subject", sa.String(length=300), nullable=True),
    )
    op.add_column(
        "outbound_deliveries",
        sa.Column("body_text", sa.Text(), nullable=False, server_default=""),
    )
    op.add_column(
        "outbound_deliveries",
        sa.Column("body_html", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("outbound_deliveries", "body_html")
    op.drop_column("outbound_deliveries", "body_text")
    op.drop_column("outbound_deliveries", "subject")
