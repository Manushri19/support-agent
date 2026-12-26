"""Transactional SQLAlchemy UnitOfWork coordinating all repositories on one session."""

from __future__ import annotations

from typing import Self

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_platform.adapters.persistence.repositories.agent import (
    SqlAlchemyAgentRunRepository,
    SqlAlchemyResponseDraftRepository,
)
from support_platform.adapters.persistence.repositories.auth import (
    SqlAlchemyAuthRateLimitRepository,
    SqlAlchemyAuthSessionRepository,
    SqlAlchemyUserInvitationRepository,
)
from support_platform.adapters.persistence.repositories.channels import (
    SqlAlchemyChannelAccountRepository,
    SqlAlchemyChannelSyncCursorRepository,
    SqlAlchemyEmailAccountRepository,
    SqlAlchemyOutboundDeliveryRepository,
)
from support_platform.adapters.persistence.repositories.conversations import (
    SqlAlchemyConversationRepository,
    SqlAlchemyMessageRepository,
)
from support_platform.adapters.persistence.repositories.customers import (
    SqlAlchemyCustomerRepository,
)
from support_platform.adapters.persistence.repositories.events import (
    SqlAlchemyAuditEventRepository,
    SqlAlchemyOutboxRepository,
)
from support_platform.adapters.persistence.repositories.knowledge import (
    SqlAlchemyKnowledgeRepository,
)
from support_platform.adapters.persistence.repositories.tenancy import (
    SqlAlchemyMembershipRepository,
    SqlAlchemyTenantRepository,
    SqlAlchemyUserRepository,
)
from support_platform.core.ports.repositories import (
    AgentRunRepository,
    AuditEventRepository,
    AuthRateLimitRepository,
    AuthSessionRepository,
    ChannelAccountRepository,
    ChannelSyncCursorRepository,
    ConversationRepository,
    CustomerRepository,
    EmailAccountRepository,
    KnowledgeRepository,
    MembershipRepository,
    MessageRepository,
    OutboundDeliveryRepository,
    OutboxRepository,
    ResponseDraftRepository,
    TenantRepository,
    UserInvitationRepository,
    UserRepository,
)


class SqlAlchemyUnitOfWork:
    """Async context manager providing ACID transaction boundaries across repositories."""

    tenants: TenantRepository
    users: UserRepository
    memberships: MembershipRepository
    auth_sessions: AuthSessionRepository
    invitations: UserInvitationRepository
    auth_rate_limits: AuthRateLimitRepository
    channel_accounts: ChannelAccountRepository
    email_accounts: EmailAccountRepository
    sync_cursors: ChannelSyncCursorRepository
    outbound_deliveries: OutboundDeliveryRepository
    customers: CustomerRepository
    conversations: ConversationRepository
    messages: MessageRepository
    knowledge: KnowledgeRepository
    agent_runs: AgentRunRepository
    response_drafts: ResponseDraftRepository
    audit_events: AuditEventRepository
    outbox: OutboxRepository

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._session: AsyncSession | None = None

    async def __aenter__(self) -> Self:
        self._session = self._session_factory()
        session = self._session
        self.tenants = SqlAlchemyTenantRepository(session)
        self.users = SqlAlchemyUserRepository(session)
        self.memberships = SqlAlchemyMembershipRepository(session)
        self.auth_sessions = SqlAlchemyAuthSessionRepository(session)
        self.invitations = SqlAlchemyUserInvitationRepository(session)
        self.auth_rate_limits = SqlAlchemyAuthRateLimitRepository(session)
        self.channel_accounts = SqlAlchemyChannelAccountRepository(session)
        self.email_accounts = SqlAlchemyEmailAccountRepository(session)
        self.sync_cursors = SqlAlchemyChannelSyncCursorRepository(session)
        self.outbound_deliveries = SqlAlchemyOutboundDeliveryRepository(session)
        self.customers = SqlAlchemyCustomerRepository(session)
        self.conversations = SqlAlchemyConversationRepository(session)
        self.messages = SqlAlchemyMessageRepository(session)
        self.knowledge = SqlAlchemyKnowledgeRepository(session)
        self.agent_runs = SqlAlchemyAgentRunRepository(session)
        self.response_drafts = SqlAlchemyResponseDraftRepository(session)
        self.audit_events = SqlAlchemyAuditEventRepository(session)
        self.outbox = SqlAlchemyOutboxRepository(session)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        if self._session is None:
            return
        try:
            if exc_type is not None:
                await self._session.rollback()
            else:
                await self._session.commit()
        finally:
            await self._session.close()
            self._session = None

    async def commit(self) -> None:
        if self._session is not None:
            await self._session.commit()

    async def rollback(self) -> None:
        if self._session is not None:
            await self._session.rollback()
