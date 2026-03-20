import logging
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Handles text embedding using a local HuggingFace sentence-transformer model.
    Model: all-MiniLM-L6-v2 — lightweight, fast, and produces 384-dim vectors.
    """

    def __init__(self):
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of text strings.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (each a list of floats).
        """
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_single(self, text: str) -> list[float]:
        """
        Embed a single string.

        Args:
            text: Single text string.

        Returns:
            Embedding vector as a list of floats.
        """
        return self.embed([text])[0]


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Singleton instance of EmbeddingService."""
    return EmbeddingService()
