from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # Embedding model (HuggingFace, free & local)
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ChromaDB settings
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "kb_collection"

    # Chunking settings
    CHUNK_SIZE: int = 500        # characters per chunk
    CHUNK_OVERLAP: int = 50      # overlap between chunks

    # Query settings
    DEFAULT_TOP_K: int = 5       # default number of results to return

    # Supported file types for ingestion
    SUPPORTED_EXTENSIONS: list = [".txt", ".pdf", ".md", ".json"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
