"""Add channel_sync_cursors and outbound_deliveries tables.

Revision ID: 20261217_0003
Revises: 20261217_0002
Create Date: 2026-12-17 21:50:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261217_0003"
down_revision: str | Sequence[str] | None = "20261217_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "channel_sync_cursors",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("channel_account_id", sa.Uuid(), nullable=False),
        sa.Column("channel", sa.String(length=64), nullable=False),
        sa.Column("mailbox_name", sa.String(length=255), nullable=False),
        sa.Column("uid_validity", sa.BigInteger(), nullable=True),
        sa.Column("last_uid", sa.BigInteger(), nullable=False),
        sa.Column("cursor_token", sa.String(length=512), nullable=True),
        sa.Column("last_synced_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "channel IN ('email', 'whatsapp', 'instagram', 'amazon_messaging', 'telephony')",
            name=op.f("ck_channel_sync_cursors_sync_cursor_channel"),
        ),
        sa.ForeignKeyConstraint(
            ["channel_account_id"],
            ["channel_accounts.id"],
            name=op.f("fk_channel_sync_cursors_channel_account_id_channel_accounts"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name=op.f("fk_channel_sync_cursors_tenant_id_tenants"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_channel_sync_cursors")),
        sa.UniqueConstraint(
            "tenant_id",
            "channel_account_id",
            "mailbox_name",
            name="uq_channel_sync_cursors_account_mailbox",
        ),
    )
    op.create_index(
        op.f("ix_channel_sync_cursors_tenant_id"), "channel_sync_cursors", ["tenant_id"]
    )
    op.create_index(
        "ix_channel_sync_cursors_tenant_channel",
        "channel_sync_cursors",
        ["tenant_id", "channel"],
    )

    op.create_table(
        "outbound_deliveries",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("message_id", sa.Uuid(), nullable=True),
        sa.Column("response_draft_id", sa.Uuid(), nullable=True),
        sa.Column("channel", sa.String(length=64), nullable=False),
        sa.Column("channel_account_id", sa.Uuid(), nullable=False),
        sa.Column("idempotency_key", sa.String(length=256), nullable=False),
        sa.Column("status", sa.String(length=64), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("provider_message_id", sa.String(length=512), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "channel IN ('email', 'whatsapp', 'instagram', 'amazon_messaging', 'telephony')",
            name=op.f("ck_outbound_deliveries_outbound_delivery_channel"),
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'sending', 'sent', 'failed')",
            name=op.f("ck_outbound_deliveries_outbound_delivery_status"),
        ),
        sa.ForeignKeyConstraint(
            ["channel_account_id"],
            ["channel_accounts.id"],
            name=op.f("fk_outbound_deliveries_channel_account_id_channel_accounts"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name=op.f("fk_outbound_deliveries_conversation_id_conversations"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["message_id"],
            ["messages.id"],
            name=op.f("fk_outbound_deliveries_message_id_messages"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["response_draft_id"],
            ["response_drafts.id"],
            name=op.f("fk_outbound_deliveries_response_draft_id_response_drafts"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name=op.f("fk_outbound_deliveries_tenant_id_tenants"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_outbound_deliveries")),
        sa.UniqueConstraint(
            "tenant_id",
            "idempotency_key",
            name="uq_outbound_deliveries_tenant_idempotency_key",
        ),
    )
    op.create_index(op.f("ix_outbound_deliveries_tenant_id"), "outbound_deliveries", ["tenant_id"])
    op.create_index(
        "ix_outbound_deliveries_status_retry",
        "outbound_deliveries",
        ["status", "next_retry_at"],
    )
    op.create_index(
        "ix_outbound_deliveries_tenant_conversation",
        "outbound_deliveries",
        ["tenant_id", "conversation_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_outbound_deliveries_tenant_conversation", table_name="outbound_deliveries")
    op.drop_index("ix_outbound_deliveries_status_retry", table_name="outbound_deliveries")
    op.drop_index(op.f("ix_outbound_deliveries_tenant_id"), table_name="outbound_deliveries")
    op.drop_table("outbound_deliveries")

    op.drop_index("ix_channel_sync_cursors_tenant_channel", table_name="channel_sync_cursors")
    op.drop_index(op.f("ix_channel_sync_cursors_tenant_id"), table_name="channel_sync_cursors")
    op.drop_table("channel_sync_cursors")
