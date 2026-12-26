"""Export all SQLAlchemy ORM models so Alembic discovers every table."""

from support_platform.adapters.persistence.models.agent import AgentRunModel, ResponseDraftModel
from support_platform.adapters.persistence.models.auth import (
    AuthRateLimitModel,
    AuthSessionModel,
    UserInvitationModel,
)
from support_platform.adapters.persistence.models.channels import (
    ChannelAccountModel,
    ChannelSyncCursorModel,
    EmailAccountModel,
    OutboundDeliveryModel,
)
from support_platform.adapters.persistence.models.conversations import (
    AttachmentModel,
    ConversationModel,
    MessageModel,
)
from support_platform.adapters.persistence.models.customers import (
    CustomerIdentityModel,
    CustomerModel,
)
from support_platform.adapters.persistence.models.events import AuditEventModel, OutboxEventModel
from support_platform.adapters.persistence.models.knowledge import (
    DocumentChunkModel,
    KnowledgeDocumentModel,
)
from support_platform.adapters.persistence.models.tenancy import (
    MembershipModel,
    TenantModel,
    TenantSettingsModel,
    UserModel,
)

__all__ = [
    "AgentRunModel",
    "AttachmentModel",
    "AuditEventModel",
    "AuthRateLimitModel",
    "AuthSessionModel",
    "ChannelAccountModel",
    "ChannelSyncCursorModel",
    "ConversationModel",
    "CustomerIdentityModel",
    "CustomerModel",
    "DocumentChunkModel",
    "EmailAccountModel",
    "KnowledgeDocumentModel",
    "MembershipModel",
    "MessageModel",
    "OutboundDeliveryModel",
    "OutboxEventModel",
    "ResponseDraftModel",
    "TenantModel",
    "TenantSettingsModel",
    "UserInvitationModel",
    "UserModel",
]
