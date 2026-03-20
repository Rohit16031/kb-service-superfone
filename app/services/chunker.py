import json
import logging
import uuid
from pathlib import Path
from typing import Generator

from app.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Text splitter
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """
    Split text into overlapping chunks by character count.

    Args:
        text:       Full document text.
        chunk_size: Max characters per chunk (default from config).
        overlap:    Characters of overlap between consecutive chunks.

    Returns:
        List of text chunk strings.
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap = overlap if overlap is not None else settings.CHUNK_OVERLAP

    chunks = []
    start = 0
    text = text.strip()

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# File parsers
# ---------------------------------------------------------------------------

def parse_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_md(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_json(path: Path) -> str:
    """Flatten JSON to a readable key-value string for embedding."""
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    _flatten(data, lines)
    return "\n".join(lines)


def _flatten(obj, lines: list, prefix: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, lines, prefix=f"{prefix}{k}: " if not prefix else f"{prefix}{k}: ")
    elif isinstance(obj, list):
        for item in obj:
            _flatten(item, lines, prefix)
    else:
        lines.append(f"{prefix}{obj}")


def parse_pdf(path: Path) -> str:
    """Extract text from PDF using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(path))
        return "\n".join(page.get_text() for page in doc)
    except ImportError:
        logger.warning("PyMuPDF not installed. Skipping PDF: %s", path.name)
        return ""


PARSERS = {
    ".txt": parse_txt,
    ".md": parse_md,
    ".json": parse_json,
    ".pdf": parse_pdf,
}


# ---------------------------------------------------------------------------
# Main ingestion helper
# ---------------------------------------------------------------------------

def ingest_file(path: Path) -> tuple[list[str], list[str], list[dict], list[str]]:
    """
    Parse a file, chunk it, and generate IDs + metadata.

    Returns:
        (ids, chunks, metadatas, []) — ready to pass to VectorStoreService.add()
    """
    ext = path.suffix.lower()
    parser = PARSERS.get(ext)
    if not parser:
        raise ValueError(f"Unsupported file type: {ext}")

    raw_text = parser(path)
    if not raw_text.strip():
        raise ValueError(f"No text extracted from file: {path.name}")

    chunks = chunk_text(raw_text)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [
        {
            "source": path.name,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "file_type": ext.lstrip("."),
        }
        for i, _ in enumerate(chunks)
    ]

    logger.info(f"Parsed '{path.name}' → {len(chunks)} chunks.")
    return ids, chunks, metadatas
