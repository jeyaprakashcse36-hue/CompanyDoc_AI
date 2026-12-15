from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(
        settings.EMBEDDING_MODEL,
        device="cpu"
    )


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Generate normalized embeddings for document chunks."""
    if not texts:
        return []

    model = get_embedding_model()

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return vectors.tolist()


def embed_query(question: str) -> list[float]:
    """Generate a normalized embedding for a search query."""
    if not question or not question.strip():
        raise ValueError("Search query cannot be empty.")

    model = get_embedding_model()

    vector = model.encode(
        [question.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return vector[0].tolist()
