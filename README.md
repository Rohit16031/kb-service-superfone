# Knowledge Base (KB) Service

A standalone, production-ready Knowledge Base microservice built for AI voice/chat agents.  
Instead of hardcoding context in system prompts, agents call this service at runtime to fetch the most relevant chunks from ingested documents.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                      KB Service                          │
│                                                          │
│  ┌─────────────┐    ┌──────────────┐   ┌─────────────┐  │
│  │  FastAPI    │    │  HuggingFace │   │  ChromaDB   │  │
│  │  REST API   │───▶│  Embeddings  │──▶│  Vector DB  │  │
│  │             │    │ (MiniLM-L6)  │   │  (local)    │  │
│  └─────────────┘    └──────────────┘   └─────────────┘  │
│         │                                                │
│   ┌─────┴──────┐                                         │
│   │  Chunker   │  (txt / pdf / md / json)                │
│   └────────────┘                                         │
└──────────────────────────────────────────────────────────┘
         ▲                        │
         │ ingest docs            │ query top-k chunks
         │                        ▼
    Admin / CI              AI Voice/Chat Agent
```

### Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Embedding model | `all-MiniLM-L6-v2` | Free, local, fast (384-dim), great semantic quality |
| Vector DB | ChromaDB | Zero-config, local persistence, cosine similarity |
| API framework | FastAPI | Async, auto-docs (Swagger), Pydantic validation |
| Chunking | Sliding window (char-based) | Simple, language-agnostic, configurable overlap |
| Similarity metric | Cosine | Standard for sentence embeddings |

---

## Project Structure

```
kb_service/
├── app/
│   ├── main.py                  # FastAPI app & middleware
│   ├── config.py                # All settings (env-configurable)
│   ├── schemas.py               # Pydantic request/response models
│   ├── routers/
│   │   ├── ingest.py            # POST /ingest/file, /ingest/text, DELETE, GET stats
│   │   ├── query.py             # POST /query
│   │   └── health.py            # GET /health
│   └── services/
│       ├── chunker.py           # File parsing + text chunking
│       ├── embedding_service.py # HuggingFace sentence-transformers
│       └── vector_store.py      # ChromaDB wrapper
├── data/
│   └── sample_docs/             # Sample FAQ & SOP for testing
├── tests/
│   └── test_api.py              # Pytest test suite
├── chroma_db/                   # Auto-created: ChromaDB persistence
├── .env.example                 # Environment variable template
├── Dockerfile                   # Container build
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd kb_service

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure (optional)

```bash
cp .env.example .env
# Edit .env to adjust chunk size, model, etc.
```

### 3. Run the Server

```bash
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## Docker

```bash
# Build
docker build -t kb-service .

# Run
docker run -p 8000:8000 -v $(pwd)/chroma_db:/app/chroma_db kb-service
```

> The `-v` flag mounts the ChromaDB directory so vectors persist across container restarts.

---

## API Reference

### `POST /api/v1/ingest/file`
Upload a document file for ingestion.

**Supported formats:** `.txt`, `.pdf`, `.md`, `.json`

```bash
curl -X POST http://localhost:8000/api/v1/ingest/file \
  -F "file=@data/sample_docs/superfone_faq.txt"
```

**Response:**
```json
{
  "status": "success",
  "source": "superfone_faq.txt",
  "chunks_added": 12,
  "message": "Successfully ingested 'superfone_faq.txt' into 12 chunks."
}
```

---

### `POST /api/v1/ingest/text`
Ingest raw text directly (useful for FAQs entered via admin panel or CI pipeline).

```bash
curl -X POST http://localhost:8000/api/v1/ingest/text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Superfone pricing: Starter ₹999/month, Growth ₹2499/month.",
    "source": "pricing_v1"
  }'
```

---

### `POST /api/v1/query`
Query the knowledge base. Returns top-k relevant chunks for a user query.

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do I set up IVR?",
    "top_k": 3
  }'
```

**Response:**
```json
{
  "query": "How do I set up IVR?",
  "top_k": 3,
  "results": [
    {
      "chunk_id": "a1b2c3...",
      "text": "IVR (Interactive Voice Response) is an automated phone menu...",
      "score": 0.91,
      "source": "superfone_faq.txt",
      "chunk_index": 5,
      "total_chunks": 12
    },
    ...
  ]
}
```

**With source filter** (restrict search to one document):
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "escalation process",
    "top_k": 2,
    "source_filter": "agent_sop.md"
  }'
```

---

### `GET /api/v1/ingest/stats`
Get total chunk count and list of all ingested documents.

```bash
curl http://localhost:8000/api/v1/ingest/stats
```

---

### `DELETE /api/v1/ingest/{source}`
Remove all chunks for a given source document (useful for re-ingesting updated docs).

```bash
curl -X DELETE http://localhost:8000/api/v1/ingest/superfone_faq.txt
```

---

### `GET /health`
Health check endpoint for load balancers / orchestration.

```bash
curl http://localhost:8000/health
# {"status":"healthy","vector_store":"connected","total_chunks":24}
```

---

## How an AI Agent Uses This Service

```python
import requests

def get_context_for_agent(user_query: str, top_k: int = 3) -> str:
    """Fetch relevant KB chunks and format them as agent context."""
    resp = requests.post(
        "http://localhost:8000/api/v1/query",
        json={"query": user_query, "top_k": top_k},
    )
    results = resp.json()["results"]

    context = "\n\n".join(
        f"[Source: {r['source']} | Score: {r['score']}]\n{r['text']}"
        for r in results
    )
    return context


# Agent system prompt injection at runtime
user_message = "What is the price of Superfone?"
context = get_context_for_agent(user_message)

system_prompt = f"""You are a helpful Superfone support agent.
Use the following knowledge base context to answer the user's question.
If the answer is not in the context, say you don't know.

--- CONTEXT ---
{context}
--- END CONTEXT ---
"""
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Configuration Reference

All settings can be overridden via environment variables or `.env` file:

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace model name |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `CHROMA_COLLECTION_NAME` | `kb_collection` | ChromaDB collection name |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `DEFAULT_TOP_K` | `5` | Default results per query |

---

## Scalability Notes

- **Swap ChromaDB → Pinecone/Weaviate** for production scale — only `vector_store.py` needs to change.
- **Swap MiniLM → OpenAI/Cohere embeddings** by updating `embedding_service.py`.
- The service is **stateless** (ChromaDB is the only persistence layer), making horizontal scaling straightforward behind a load balancer with a shared volume or remote vector DB.

---

## Tech Stack

- **FastAPI** — REST API framework
- **ChromaDB** — Local vector database with cosine similarity
- **sentence-transformers** (`all-MiniLM-L6-v2`) — Free, local HuggingFace embeddings
- **PyMuPDF** — PDF text extraction
- **Pydantic v2** — Request/response validation
- **Pytest** — Test suite
