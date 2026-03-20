from fastapi import APIRouter
from app.services.vector_store import get_vector_store

router = APIRouter()


@router.get("/health", summary="Health check")
def health_check():
    """Basic health check — verifies the service and ChromaDB are running."""
    store = get_vector_store()
    return {
        "status": "healthy",
        "vector_store": "connected",
        "total_chunks": store.count(),
    }
