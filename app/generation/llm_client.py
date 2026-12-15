from google import genai

from app.config import settings


def get_gemini_client():
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    return genai.Client(
        api_key=settings.GEMINI_API_KEY
    )


def generate_response(prompt: str) -> str:
    client = get_gemini_client()

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=prompt
    )

    return response.text or ""