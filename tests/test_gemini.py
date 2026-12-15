import pytest

from app.config import settings
from app.generation.llm_client import generate_response


@pytest.mark.integration
def test_gemini_connection():
    if not settings.GEMINI_API_KEY:
        pytest.skip(
            "GEMINI_API_KEY is not configured. "
            "Skipping live Gemini integration test."
        )

    response = generate_response(
        "Reply with exactly: Gemini connection successful"
    )

    assert response
    assert "Gemini connection successful" in response
