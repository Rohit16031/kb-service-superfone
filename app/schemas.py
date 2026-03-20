from pydantic import BaseModel, Field
from typing import Optional


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

class IngestTextRequest(BaseModel):
    """Ingest raw text directly (no file upload needed)."""
    text: str = Field(..., description="Raw text content to ingest.")
    source: str = Field(..., description="A label/name for this document (e.g. 'faq_v1').")


class IngestResponse(BaseModel):
    status: str
    source: str
    chunks_added: int
    message: str


class DeleteResponse(BaseModel):
    status: str
    source: str
    chunks_deleted: int


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's natural language query.")
    top_k: int = Field(5, ge=1, le=20, description="Number of top chunks to return.")
    source_filter: Optional[str] = Field(
        None,
        description="Optional: restrict search to a specific source document.",
    )


class ChunkResult(BaseModel):
    chunk_id: str
    text: str
    score: float = Field(..., description="Cosine similarity score (higher = more relevant).")
    source: str
    chunk_index: int
    total_chunks: int


class QueryResponse(BaseModel):
    query: str
    top_k: int
    results: list[ChunkResult]


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

class StatsResponse(BaseModel):
    total_chunks: int
    sources: list[str]
