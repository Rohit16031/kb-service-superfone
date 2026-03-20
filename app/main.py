from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import ingest, query, health

app = FastAPI(
    title="Knowledge Base Service",
    description="A standalone KB service that ingests documents, chunks & embeds them, stores vectors, and exposes a query API for AI voice/chat agents.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(ingest.router, prefix="/api/v1", tags=["Ingest"])
app.include_router(query.router, prefix="/api/v1", tags=["Query"])


@app.get("/")
def root():
    return {
        "service": "Knowledge Base Service",
        "version": "1.0.0",
        "docs": "/docs",
    }
