from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class UserRole(str, Enum):
    INTERN = "intern"
    EMPLOYEE = "employee"
    FINANCE_MANAGER = "finance_manager"
    EXECUTIVE = "executive"


class AccessLevel(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    FINANCE = "finance"
    EXECUTIVE = "executive"
    RESTRICTED = "restricted"


ROLE_ACCESS = {
    UserRole.INTERN: {AccessLevel.PUBLIC},
    UserRole.EMPLOYEE: {
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL
    },
    UserRole.FINANCE_MANAGER: {
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
        AccessLevel.FINANCE
    },
    UserRole.EXECUTIVE: {
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
        AccessLevel.FINANCE,
        AccessLevel.EXECUTIVE
    }
}


class DocumentMetadata(BaseModel):
    doc_id: str
    title: str
    department: str
    file_type: str
    access_level: AccessLevel = AccessLevel.RESTRICTED
    allowed_roles: List[UserRole] = Field(default_factory=list)
    source_path: Optional[str] = None


def can_access_document(
    user_role: UserRole,
    metadata: DocumentMetadata
) -> bool:

    if metadata.access_level == AccessLevel.RESTRICTED:
        return False

    if metadata.access_level not in ROLE_ACCESS[user_role]:
        return False

    if metadata.allowed_roles:
        return user_role in metadata.allowed_roles

    return True
