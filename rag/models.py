"""Data contracts and defaults shared by indexing and retrieval."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_BASE = ROOT / "rag" / "knowledge_base"
INDEX_PATH = ROOT / "data" / "chroma"
MODEL_CACHE = ROOT / "data" / "model_cache"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSION = 384
COLLECTION = "netassist_technical_knowledge"
DEFAULT_CHUNK_TOKENS = 240
DEFAULT_OVERLAP = 24


class RAGError(Exception):
    """An actionable loading, embedding, indexing or retrieval failure."""


@dataclass(frozen=True)
class Document:
    source: str
    title: str
    text: str
    word_count: int
    headings: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    section: str
    position: int
    text: str
    token_count: int

    def metadata(self) -> dict[str, str | int]:
        """Chroma metadata uses scalar values."""
        return {
            "source": self.source, "title": self.title, "section": self.section,
            "position": self.position, "token_count": self.token_count,
        }


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    id: str
    source: str
    title: str
    section: str
    text: str
    cosine_distance: float


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    dimensions: int
    results: list[RetrievedChunk]
    embedding_seconds: float
    search_seconds: float
    total_seconds: float
