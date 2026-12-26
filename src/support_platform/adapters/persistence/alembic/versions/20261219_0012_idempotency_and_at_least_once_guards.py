"""Add DB-level idempotency unique indexes for agent_runs, response_drafts, and deliveries.

Revision ID: 20261219_0012
Revises: 20261219_0011
Create Date: 2026-12-19 18:10:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261219_0012"
down_revision: str | Sequence[str] | None = "20261219_0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "agent_runs",
        sa.Column("idempotency_key", sa.String(length=256), nullable=True),
    )
    op.create_index(
        "uq_agent_runs_tenant_idempotency_key",
        "agent_runs",
        ["tenant_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
        sqlite_where=sa.text("idempotency_key IS NOT NULL"),
    )
    op.create_index(
        "uq_response_drafts_tenant_agent_run",
        "response_drafts",
        ["tenant_id", "agent_run_id"],
        unique=True,
    )
    op.create_index(
        "uq_outbound_deliveries_tenant_response_draft",
        "outbound_deliveries",
        ["tenant_id", "response_draft_id"],
        unique=True,
        postgresql_where=sa.text("response_draft_id IS NOT NULL"),
        sqlite_where=sa.text("response_draft_id IS NOT NULL"),
    )
    op.create_index(
        "uq_outbound_deliveries_tenant_message_id",
        "outbound_deliveries",
        ["tenant_id", "message_id"],
        unique=True,
        postgresql_where=sa.text("message_id IS NOT NULL"),
        sqlite_where=sa.text("message_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_outbound_deliveries_tenant_message_id", table_name="outbound_deliveries")
    op.drop_index("uq_outbound_deliveries_tenant_response_draft", table_name="outbound_deliveries")
    op.drop_index("uq_response_drafts_tenant_agent_run", table_name="response_drafts")
    op.drop_index("uq_agent_runs_tenant_idempotency_key", table_name="agent_runs")
    op.drop_column("agent_runs", "idempotency_key")
