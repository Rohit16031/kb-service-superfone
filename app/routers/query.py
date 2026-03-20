import logging

from fastapi import APIRouter, HTTPException

from app.schemas import ChunkResult, QueryRequest, QueryResponse
from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/query", response_model=QueryResponse, summary="Query the knowledge base")
def query_kb(body: QueryRequest):
    """
    Query the knowledge base with a natural language question.

    Returns the top-k most semantically similar chunks — ready to be injected
    as context into an AI agent's prompt.

    - Embeds the query using the same HuggingFace model used during ingestion
    - Performs cosine-similarity search in ChromaDB
    - Returns ranked chunks with scores, source info, and text
    """
    store = get_vector_store()
    if store.count() == 0:
        raise HTTPException(
            status_code=404,
            detail="Knowledge base is empty. Please ingest documents first.",
        )

    try:
        embedder = get_embedding_service()
        query_embedding = embedder.embed_single(body.query)

        where = {"source": body.source_filter} if body.source_filter else None
        raw = store.query(
            query_embedding=query_embedding,
            top_k=body.top_k,
            where=where,
        )

        results = []
        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        distances = raw["distances"][0]

        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
            # ChromaDB cosine distance → similarity score (1 - distance)
            score = round(1 - distance, 4)
            results.append(
                ChunkResult(
                    chunk_id=chunk_id,
                    text=text,
                    score=score,
                    source=meta.get("source", "unknown"),
                    chunk_index=meta.get("chunk_index", 0),
                    total_chunks=meta.get("total_chunks", 0),
                )
            )

        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)

        return QueryResponse(
            query=body.query,
            top_k=body.top_k,
            results=results,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")
