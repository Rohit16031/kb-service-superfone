import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, Query
from fastapi.responses import JSONResponse

from app.config import settings
from app.schemas import DeleteResponse, IngestResponse, IngestTextRequest, StatsResponse
from app.services.chunker import ingest_file, chunk_text
from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store

import uuid

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/ingest/file", response_model=IngestResponse, summary="Ingest a document file")
async def ingest_document_file(file: UploadFile = File(...)):
    """
    Upload and ingest a document file (.txt, .pdf, .md, .json).

    - Validates file type
    - Parses and chunks the document
    - Embeds each chunk using HuggingFace sentence-transformers
    - Stores embeddings in ChromaDB
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in settings.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {settings.SUPPORTED_EXTENSIONS}",
        )

    # Save to temp file so parsers can access it via path
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        ids, chunks, metadatas = ingest_file(tmp_path)
        # Override source with original filename
        for m in metadatas:
            m["source"] = file.filename

        embedder = get_embedding_service()
        embeddings = embedder.embed(chunks)

        store = get_vector_store()
        store.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)

        return IngestResponse(
            status="success",
            source=file.filename,
            chunks_added=len(chunks),
            message=f"Successfully ingested '{file.filename}' into {len(chunks)} chunks.",
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/ingest/text", response_model=IngestResponse, summary="Ingest raw text")
def ingest_raw_text(body: IngestTextRequest):
    """
    Ingest raw text directly — useful for FAQs, SOPs entered programmatically.

    - Chunks the text
    - Embeds each chunk
    - Stores in ChromaDB
    """
    try:
        chunks = chunk_text(body.text)
        if not chunks:
            raise HTTPException(status_code=422, detail="No text content found.")

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {
                "source": body.source,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "file_type": "text",
            }
            for i in range(len(chunks))
        ]

        embedder = get_embedding_service()
        embeddings = embedder.embed(chunks)

        store = get_vector_store()
        store.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)

        return IngestResponse(
            status="success",
            source=body.source,
            chunks_added=len(chunks),
            message=f"Successfully ingested text source '{body.source}' into {len(chunks)} chunks.",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Text ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")


@router.delete("/ingest/{source}", response_model=DeleteResponse, summary="Delete a source document")
def delete_source(source: str):
    """
    Delete all chunks associated with a given source document name.
    """
    store = get_vector_store()
    deleted = store.delete_by_source(source)
    return DeleteResponse(
        status="success",
        source=source,
        chunks_deleted=deleted,
    )


@router.get("/ingest/stats", response_model=StatsResponse, summary="KB statistics")
def get_stats():
    """
    Return total chunk count and list of all ingested source documents.
    """
    store = get_vector_store()
    return StatsResponse(
        total_chunks=store.count(),
        sources=store.list_sources(),
    )
