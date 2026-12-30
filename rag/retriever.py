"""Semantic search over an existing NetAssist collection."""

from pathlib import Path
from time import perf_counter

from rag.embeddings import EmbeddingModel, Encoder
from rag.ingest import check_compatibility, get_collection, index_lock, open_database, settings
from rag.models import (
    DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP, INDEX_PATH, RAGError,
    RetrievalResult, RetrievedChunk,
)


def validate_request(query: str, top_k: int) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be nonempty text.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top-k must be a positive integer.")
    return query.strip()


class Retriever:
    """Reuse a model and persistent collection across multiple requests."""

    def __init__(
        self, path: Path = INDEX_PATH, *, chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        overlap: int = DEFAULT_OVERLAP, encoder: Encoder | None = None,
    ):
        try:
            self.path = path
            with index_lock(path):
                self.client = open_database(path)
                collection = get_collection(self.client)
                if collection.count() == 0:
                    raise RAGError("NetAssist index is empty. Run ingest.")
                self.encoder = encoder if encoder is not None else EmbeddingModel()
                self.configuration = settings(self.encoder, chunk_tokens, overlap)
                check_compatibility(collection, self.configuration)
                self.knowledge_version = collection.metadata["knowledge_version"]
        except RAGError:
            raise
        except Exception as exc:
            raise RAGError(f"Cannot initialize retrieval: {exc}") from exc

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        start = perf_counter()
        query = validate_request(query, top_k)
        vector = self.encoder.embed(query)
        embedded = perf_counter()
        try:
            # Passing query_embeddings prevents Chroma from choosing an encoder.
            with index_lock(self.path):
                collection = get_collection(self.client)
                check_compatibility(collection, self.configuration)
                if collection.metadata["knowledge_version"] != self.knowledge_version:
                    raise RAGError("Knowledge index changed. Open a new Retriever.")
                size = collection.count()
                if not size:
                    raise RAGError("NetAssist index is empty.")
                response = collection.query(
                    query_embeddings=[vector], n_results=min(top_k, size),
                    include=["documents", "metadatas", "distances"],
                )
            searched = perf_counter()
            # Cosine distance is smaller for closer vectors. Break ties by ID.
            rows = sorted(zip(
                response["ids"][0], response["documents"][0],
                response["metadatas"][0], response["distances"][0],
            ), key=lambda row: (row[3], row[0]))
            results = [
                RetrievedChunk(rank, identifier, metadata["source"], metadata["title"],
                               metadata["section"], text, float(distance))
                for rank, (identifier, text, metadata, distance) in enumerate(rows, start=1)
            ]
        except RAGError:
            raise
        except Exception as exc:
            raise RAGError(f"Vector retrieval failed: {exc}") from exc
        return RetrievalResult(
            query, self.encoder.dimensions, results, embedded-start, searched-embedded,
            perf_counter()-start,
        )


def retrieve(query: str, top_k: int = 3) -> RetrievalResult:
    """One-shot default retrieval for future integrations."""
    query = validate_request(query, top_k)
    return Retriever().retrieve(query, top_k)
