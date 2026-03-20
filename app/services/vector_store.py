import logging
from functools import lru_cache
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """
    Manages vector storage and retrieval using ChromaDB (local, persistent).
    """

    def __init__(self):
        logger.info(f"Initializing ChromaDB at: {settings.CHROMA_PERSIST_DIR}")
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )
        logger.info(f"ChromaDB collection '{settings.CHROMA_COLLECTION_NAME}' ready.")

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> int:
        """
        Add chunks + embeddings to the vector store.

        Args:
            ids:        Unique IDs for each chunk.
            embeddings: Embedding vectors.
            documents:  Raw text of each chunk.
            metadatas:  Metadata dicts (source file, chunk index, etc.).

        Returns:
            Number of chunks added.
        """
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info(f"Upserted {len(ids)} chunks into ChromaDB.")
        return len(ids)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict = None,
    ) -> dict:
        """
        Query the vector store for top-k similar chunks.

        Args:
            query_embedding: Embedded query vector.
            top_k:           Number of results to return.
            where:           Optional metadata filter (ChromaDB 'where' clause).

        Returns:
            ChromaDB query results dict with ids, documents, distances, metadatas.
        """
        kwargs = dict(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)
        return results

    def delete_by_source(self, source: str) -> int:
        """
        Delete all chunks belonging to a particular source file.

        Args:
            source: The source filename to delete.

        Returns:
            Number of chunks deleted.
        """
        results = self.collection.get(where={"source": source})
        ids = results.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} chunks for source: {source}")
        return len(ids)

    def count(self) -> int:
        """Return total number of chunks stored."""
        return self.collection.count()

    def list_sources(self) -> list[str]:
        """Return unique source filenames in the collection."""
        results = self.collection.get(include=["metadatas"])
        sources = list({m["source"] for m in results["metadatas"] if "source" in m})
        return sources


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStoreService:
    """Singleton instance of VectorStoreService."""
    return VectorStoreService()
