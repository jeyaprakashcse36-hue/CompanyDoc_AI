from app.ingestion.metadata import (
    DocumentMetadata,
    UserRole,
    AccessLevel,
    can_access_document
)


def test_public_document_access():
    doc = DocumentMetadata(
        doc_id="hr001",
        title="Public HR Policy",
        department="HR",
        file_type="md",
        access_level=AccessLevel.PUBLIC
    )

    assert can_access_document(UserRole.INTERN, doc)


def test_finance_document_blocked_for_intern():
    doc = DocumentMetadata(
        doc_id="fin001",
        title="Quarterly Revenue",
        department="Finance",
        file_type="pdf",
        access_level=AccessLevel.FINANCE
    )

    assert not can_access_document(UserRole.INTERN, doc)


def test_finance_manager_can_access_finance():
    doc = DocumentMetadata(
        doc_id="fin001",
        title="Quarterly Revenue",
        department="Finance",
        file_type="pdf",
        access_level=AccessLevel.FINANCE
    )

    assert can_access_document(UserRole.FINANCE_MANAGER, doc)


def test_undeclared_access_defaults_to_restricted():
    doc = DocumentMetadata(
        doc_id="legal001",
        title="Confidential Agreement",
        department="Legal",
        file_type="docx"
    )

    assert doc.access_level == AccessLevel.RESTRICTED

    assert not can_access_document(UserRole.EXECUTIVE, doc)


def test_allowed_roles_restrict_access():
    doc = DocumentMetadata(
        doc_id="fin002",
        title="Special Finance Report",
        department="Finance",
        file_type="pdf",
        access_level=AccessLevel.FINANCE,
        allowed_roles=[UserRole.EXECUTIVE]
    )

    assert not can_access_document(UserRole.FINANCE_MANAGER, doc)
    assert can_access_document(UserRole.EXECUTIVE, doc)
