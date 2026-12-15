from app.config import settings


def test_app_configuration():
    assert settings.APP_NAME == "Enterprise Document Intelligence"
    assert settings.TOP_K == 5
    assert settings.CHUNK_SIZE > 0
    assert settings.CHUNK_OVERLAP >= 0


def test_document_directories():
    assert settings.DOCUMENT_DIRECTORY.exists()
    assert settings.TRACE_DIRECTORY.is_absolute()


def test_embedding_configuration():
    assert settings.EMBEDDING_MODEL
    assert settings.GEMINI_MODEL
