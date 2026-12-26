"""Channel-agnostic incremental inbound synchronization service."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import structlog

from support_platform.core.domain.enums import ChannelType
from support_platform.core.ports.channels import (
    AttachmentStoragePort,
    ChannelAdapter,
    CredentialResolverPort,
    SyncCursorState,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.conversations.service import ConversationService
from support_platform.shared.errors import DuplicateExternalMessageError
from support_platform.shared.types import ActorType, TenantContext, utc_now

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SyncRunSummary:
    tenant_id: UUID
    channel_account_id: UUID
    ingested_count: int
    duplicate_count: int
    skipped_count: int
    last_uid: int


class ChannelSyncService:
    """Polls channel adapters incrementally using persisted sync cursors."""

    def __init__(
        self,
        uow_factory: Callable[[], UnitOfWork],
        *,
        adapters: dict[ChannelType, ChannelAdapter],
        attachment_storage: AttachmentStoragePort,
        credential_resolver: CredentialResolverPort,
    ) -> None:
        self._uow_factory = uow_factory
        self._adapters = adapters
        self._attachment_storage = attachment_storage
        self._credential_resolver = credential_resolver
        self._conversations = ConversationService(uow_factory)

    async def sync_email_account(
        self,
        *,
        tenant_id: UUID,
        email_account_id: UUID,
        mailbox_name: str = "INBOX",
        batch_limit: int = 50,
    ) -> SyncRunSummary:
        """Synchronize one EmailAccount incrementally using persisted UID/UIDVALIDITY cursor."""
        adapter = self._adapters[ChannelType.EMAIL]
        async with self._uow_factory() as uow:
            email_acc = await uow.email_accounts.get_by_id(
                tenant_id=tenant_id, email_account_id=email_account_id
            )
            if email_acc is None:
                raise ValueError("EmailAccount not found in tenant scope.")
            cursor = await uow.sync_cursors.get_or_create(
                tenant_id=tenant_id,
                channel_account_id=email_acc.channel_account_id,
                channel=ChannelType.EMAIL,
                mailbox_name=mailbox_name,
            )

        creds = await self._credential_resolver.resolve(
            tenant_id=tenant_id,
            channel_account_id=email_acc.channel_account_id,
            provider=email_acc.provider,
            configuration_reference=email_acc.configuration_reference,
        )

        cursor_state = SyncCursorState(
            mailbox_name=cursor.mailbox_name,
            uid_validity=cursor.uid_validity,
            last_uid=cursor.last_uid,
            cursor_token=cursor.cursor_token,
        )

        now = utc_now()
        try:
            sync_result = await adapter.sync_inbound(
                creds,
                cursor_state,
                self._attachment_storage,
                batch_limit=batch_limit,
            )
        except Exception as exc:
            async with self._uow_factory() as uow:
                await uow.sync_cursors.update_cursor(
                    tenant_id=tenant_id,
                    cursor_id=cursor.id,
                    uid_validity=cursor.uid_validity,
                    last_uid=cursor.last_uid,
                    cursor_token=cursor.cursor_token,
                    last_synced_at=now,
                    last_error=str(exc)[:1024],
                )
            raise

        ctx = TenantContext(
            tenant_id=tenant_id,
            actor_type=ActorType.SYSTEM,
            actor_id="channel-sync-worker",
        )
        ingested = 0
        duplicates = 0

        for normalized_msg in sync_result.messages:
            try:
                await self._conversations.ingest_normalized_message(ctx, normalized_msg)
                ingested += 1
            except DuplicateExternalMessageError:
                duplicates += 1

        async with self._uow_factory() as uow:
            await uow.sync_cursors.update_cursor(
                tenant_id=tenant_id,
                cursor_id=cursor.id,
                uid_validity=sync_result.next_cursor.uid_validity,
                last_uid=sync_result.next_cursor.last_uid,
                cursor_token=sync_result.next_cursor.cursor_token,
                last_synced_at=utc_now(),
                last_error=None,
            )

        logger.info(
            "channel_sync_completed",
            tenant_id=str(tenant_id),
            channel="email",
            ingested=ingested,
            duplicates=duplicates,
            skipped=sync_result.skipped_count,
            last_uid=sync_result.next_cursor.last_uid,
        )
        return SyncRunSummary(
            tenant_id=tenant_id,
            channel_account_id=email_acc.channel_account_id,
            ingested_count=ingested,
            duplicate_count=duplicates,
            skipped_count=sync_result.skipped_count,
            last_uid=sync_result.next_cursor.last_uid,
        )

    async def sync_all_active_email_accounts(
        self, *, batch_limit: int = 50
    ) -> list[SyncRunSummary]:
        """Background polling pass over all active EmailAccounts."""
        async with self._uow_factory() as uow:
            accounts = await uow.email_accounts.list_active()

        summaries: list[SyncRunSummary] = []
        for account in accounts:
            try:
                summary = await self.sync_email_account(
                    tenant_id=account.tenant_id,
                    email_account_id=account.id,
                    batch_limit=batch_limit,
                )
                summaries.append(summary)
            except Exception as exc:
                logger.warning(
                    "channel_sync_account_failed",
                    tenant_id=str(account.tenant_id),
                    email_account_id=str(account.id),
                    error=str(exc),
                )
        return summaries
