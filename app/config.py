import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")


class Settings:

    APP_NAME = os.getenv(
        "APP_NAME",
        "Enterprise Document Intelligence"
    )

    APP_ENV = os.getenv("APP_ENV", "development")

    DEBUG = os.getenv("DEBUG", "true").lower() == "true"

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    CHROMA_DIRECTORY = BASE_DIR / os.getenv(
        "CHROMA_PERSIST_DIRECTORY",
        "./storage/chroma"
    )

    BM25_INDEX_PATH = BASE_DIR / os.getenv(
        "BM25_INDEX_PATH",
        "./storage/indexes/bm25_index.pkl"
    )

    DOCUMENT_DIRECTORY = BASE_DIR / os.getenv(
        "DOCUMENT_DIRECTORY",
        "./data"
    )

    TRACE_DIRECTORY = BASE_DIR / os.getenv(
        "TRACE_DIRECTORY",
        "./traces"
    )

    TOP_K = int(os.getenv("TOP_K", "5"))

    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))

    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


settings = Settings()
