"""Add approval lifecycle statuses, edited_subject, and provider response metadata.

Revision ID: 20261219_0011
Revises: 20261218_0010
Create Date: 2026-12-19 17:30:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from support_platform.adapters.persistence.types import JSONBType

revision: str = "20261219_0011"
down_revision: str | Sequence[str] | None = "20261218_0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEW_DRAFT_STATUSES_SQL = (
    "status IN ('generated', 'pending_approval', 'approved', 'edited_and_approved', "
    "'rejected', 'auto_approved', 'queued', 'sending', 'sent', 'dispatched', 'failed')"
)
_OLD_DRAFT_STATUSES_SQL = (
    "status IN ('pending_approval', 'approved', 'edited_and_approved', "
    "'rejected', 'auto_approved', 'dispatched')"
)


def _replace_draft_status_check(allowed_sql: str, updates: list[str]) -> None:
    constraint_name = op.f("ck_response_drafts_response_draft_status")
    if op.get_context().dialect.name == "sqlite":
        with op.batch_alter_table("response_drafts", recreate="always") as batch_op:
            batch_op.drop_constraint(constraint_name, type_="check")
        for stmt in updates:
            op.execute(stmt)
        with op.batch_alter_table("response_drafts", recreate="always") as batch_op:
            batch_op.create_check_constraint(constraint_name, allowed_sql)
    else:
        op.drop_constraint(constraint_name, "response_drafts", type_="check")
        for stmt in updates:
            op.execute(stmt)
        op.create_check_constraint(constraint_name, "response_drafts", allowed_sql)


def upgrade() -> None:
    _replace_draft_status_check(_NEW_DRAFT_STATUSES_SQL, [])

    op.add_column(
        "response_drafts",
        sa.Column("edited_subject", sa.String(length=300), nullable=True),
    )
    op.add_column(
        "outbound_deliveries",
        sa.Column(
            "provider_response_metadata_json",
            JSONBType(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
    )


def downgrade() -> None:
    op.drop_column("outbound_deliveries", "provider_response_metadata_json")
    op.drop_column("response_drafts", "edited_subject")

    _replace_draft_status_check(
        _OLD_DRAFT_STATUSES_SQL,
        [
            "UPDATE response_drafts SET status = 'pending_approval' WHERE status = 'generated'",
            "UPDATE response_drafts SET status = 'approved' WHERE status IN ('queued', 'sending')",
            "UPDATE response_drafts SET status = 'dispatched' WHERE status = 'sent'",
            "UPDATE response_drafts SET status = 'approved' WHERE status = 'failed'",
        ],
    )
