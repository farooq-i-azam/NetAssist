"""Load, chunk and index Markdown. Loading requires only Python."""

import fcntl
import hashlib
import json
import re
import statistics
from collections import Counter
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

from rag.embeddings import EmbeddingModel, Encoder, TokenCounter
from rag.models import (
    COLLECTION, DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP, INDEX_PATH, KNOWLEDGE_BASE,
    Chunk, Document, RAGError,
)


def discover_documents(directory: Path = KNOWLEDGE_BASE) -> list[Path]:
    if not directory.is_dir():
        raise RAGError(f"Knowledge base directory is missing: {directory}")
    files = sorted(directory.glob("*.md"))
    if not files:
        raise RAGError(f"No Markdown documents found in {directory}")
    return files


def load_documents(directory: Path = KNOWLEDGE_BASE, source: str | None = None) -> list[Document]:
    """Read UTF-8 documents and preserve their filename and title."""
    files = discover_documents(directory)
    if source is not None:
        files = [path for path in files if path.name == source]
        if not files:
            raise RAGError(f"Unknown Markdown document: {source}")
    documents = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise RAGError(f"Cannot read {path.name}: {exc}") from exc
        if not text.strip():
            raise RAGError(f"Empty Markdown document: {path.name}")
        heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = heading.group(1).strip() if heading else path.stem
        headings = tuple(match.group(1).strip() for match in
                         re.finditer(r'^#{2,6}\s+(.+)$', text, re.MULTILINE))
        documents.append(Document(path.name, title, text, len(text.split()), headings))
    return documents


def split_documents(
    documents: list[Document], tokens: TokenCounter,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS, overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Split Markdown sections, then long sections using tokenizer lengths."""
    from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

    if type(chunk_tokens) is not int or type(overlap) is not int or not (
        32 <= chunk_tokens <= tokens.maximum and 0 <= overlap < chunk_tokens // 2
    ):
        raise ValueError(f"Chunk limit must be 32–{tokens.maximum}; overlap must be under half the limit.")
    headers = [("#" * level, str(level)) for level in range(1, 7)]
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    chunks = []
    for document in documents:
        position = 0
        for section in header_splitter.split_text(document.text):
            # Keep link labels; the original Markdown retains the reference URLs.
            body = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", section.page_content).strip()
            if not body:
                continue
            heading = " / ".join(section.metadata[key] for key in map(str, range(2, 7))
                                 if key in section.metadata) or document.title
            title = section.metadata.get("1", document.title)
            prefix = title if heading == title else f"{title} / {heading}"
            budget = chunk_tokens - tokens.count(prefix) - 2
            if budget <= overlap or budget < 1:
                raise RAGError(f"Heading is too long for chunk configuration: {prefix}")
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=budget, chunk_overlap=overlap,
                length_function=lambda text: tokens.count(text) - tokens.count(""),
                separators=["\n\n", "  \n", "\n", " ", ""],
            )
            for part in splitter.split_text(body):
                text = f"{prefix}\n\n{part.strip()}"
                count = tokens.count(text)
                if count > chunk_tokens or count > tokens.maximum:
                    raise RAGError(f"Chunk exceeds token budget in {document.source}.")
                position += 1
                # Content, source and ordinal make unchanged ingestion deterministic.
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
                identifier = f"{Path(document.source).stem}:{position:03d}:{digest}"
                chunks.append(Chunk(identifier, document.source, title, heading, position, text, count))
        if not position:
            raise RAGError(f"No readable sections in {document.source}")
    return chunks


def chunk_statistics(chunks: list[Chunk]) -> dict:
    if not chunks:
        raise RAGError("No chunks to inspect.")
    lengths = [chunk.token_count for chunk in chunks]
    return {
        "chunks": len(chunks), "per_document": dict(Counter(chunk.source for chunk in chunks)),
        "min_tokens": min(lengths), "max_tokens": max(lengths),
        "average_tokens": statistics.mean(lengths),
    }


def settings(encoder: Encoder, chunk_tokens: int, overlap: int) -> dict:
    """Index compatibility contract, including the cached model revision."""
    return {
        "format_version": 1, "model": encoder.name, "revision": encoder.revision,
        "dimensions": encoder.dimensions, "normalized": True, "metric": "cosine",
        "chunk_tokens": chunk_tokens, "overlap": overlap,
        "max_sequence_length": encoder.tokens.maximum,
        "chunker": "markdown-heading-recursive-v1",
    }


@contextmanager
def index_lock(path: Path, *, create: bool = False) -> Iterator[None]:
    """Serialize index operations using a lock local to the database directory."""
    if create:
        path.mkdir(parents=True, exist_ok=True)
    elif not (path / "chroma.sqlite3").is_file():
        raise RAGError(f"No vector database at {path}. Run ingest first.")
    with (path / ".netassist.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RAGError("Another NetAssist index operation is in progress.") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def open_database(path: Path, *, create: bool = False):
    """Open local persistent Chroma without automatic embedding or telemetry."""
    if not create and not (path / "chroma.sqlite3").is_file():
        raise RAGError(f"No vector database at {path}. Run ingest first.")
    try:
        import chromadb
        from chromadb.config import Settings

        return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    except Exception as exc:
        raise RAGError(f"Cannot open Chroma database: {exc}") from exc


def get_collection(client):
    from chromadb.errors import NotFoundError

    try:
        return client.get_collection(COLLECTION, embedding_function=None)
    except NotFoundError:
        raise RAGError("NetAssist collection is missing. Run ingest first.") from None


def check_compatibility(collection, expected: dict) -> None:
    metadata = collection.metadata or {}
    if metadata.get("configuration") != json.dumps(expected, sort_keys=True):
        raise RAGError("Incompatible index configuration. Run ingest --rebuild with the intended settings.")
    if collection.configuration_json.get("hnsw", {}).get("space") != "cosine":
        raise RAGError("Index metric is incompatible. Run ingest --rebuild.")
    if metadata.get("state") != "ready":
        raise RAGError("Index update incomplete. Run ingest --rebuild.")


def ingest(
    directory: Path = KNOWLEDGE_BASE, path: Path = INDEX_PATH,
    *, chunk_tokens: int = DEFAULT_CHUNK_TOKENS, overlap: int = DEFAULT_OVERLAP,
    batch_size: int = 8, rebuild: bool = False, encoder: Encoder | None = None,
) -> dict:
    """Index explicit normalized vectors. Insert changed chunks and delete stale ones."""
    start = perf_counter()
    documents = load_documents(directory)
    loaded = perf_counter()
    encoder = encoder if encoder is not None else EmbeddingModel(batch_size)
    initialized = perf_counter()
    chunks = split_documents(documents, encoder.tokens, chunk_tokens, overlap)
    chunked = perf_counter()
    configuration = settings(encoder, chunk_tokens, overlap)
    serialized = json.dumps(configuration, sort_keys=True)
    version = hashlib.sha256(json.dumps(
        [(document.source, document.text) for document in documents], ensure_ascii=False,
    ).encode()).hexdigest()
    try:
        with index_lock(path, create=True):
            client = open_database(path, create=True)
            existing = COLLECTION in [item.name for item in client.list_collections()]
            if existing and not rebuild:
                collection = get_collection(client)
                check_compatibility(collection, configuration)
                old = collection.get(include=["metadatas"])
                old_ids = set(old["ids"])
                old_sources = dict(zip(old["ids"], (row["source"] for row in old["metadatas"])))
            else:
                old_ids, old_sources = set(), {}
            current = {chunk.id: chunk for chunk in chunks}
            pending = [chunk for chunk in chunks if chunk.id not in old_ids]
            stale = sorted(old_ids - current.keys())
            before_embedding = perf_counter()
            vectors = encoder.encode([chunk.text for chunk in pending])
            embedded = perf_counter()

            # Mark updates incomplete until both insertion and stale removal succeed.
            metadata = {"configuration": serialized, "state": "updating", "knowledge_version": version}
            if not existing or rebuild:
                if existing:
                    client.delete_collection(COLLECTION)
                collection = client.create_collection(
                    COLLECTION, embedding_function=None, metadata=metadata,
                    configuration={"hnsw": {"space": "cosine", "num_threads": 2}},
                )
            else:
                collection.modify(metadata=metadata)
            if pending:
                collection.upsert(ids=[chunk.id for chunk in pending], embeddings=vectors,
                                  documents=[chunk.text for chunk in pending],
                                  metadatas=[chunk.metadata() for chunk in pending])
            if stale:
                collection.delete(ids=stale)
            collection.modify(metadata={**metadata, "state": "ready"})
            stored = perf_counter()
    except RAGError:
        raise
    except Exception as exc:
        raise RAGError(f"Indexing failed: {exc}") from exc

    old_by_source = {}
    for identifier, source in old_sources.items():
        old_by_source.setdefault(source, set()).add(identifier)
    new_by_source = {}
    for chunk in chunks:
        new_by_source.setdefault(chunk.source, set()).add(chunk.id)
    changes = {
        source: ("removed" if source not in new_by_source else
                 "new" if source not in old_by_source else
                 "unchanged" if old_by_source[source] == new_by_source[source] else "updated")
        for source in sorted(old_by_source.keys() | new_by_source.keys())
    }
    return {
        **chunk_statistics(chunks), "documents": len(documents), "configuration": configuration,
        "knowledge_version": version, "inserted": len(pending), "removed": len(stale),
        "unchanged": len(chunks) - len(pending), "document_changes": changes,
        "seconds": {"loading": loaded-start, "model_initialization": initialized-loaded,
                    "chunking": chunked-initialized, "index_open": before_embedding-chunked,
                    "embedding": embedded-before_embedding, "storage": stored-embedded,
                    "total": stored-start},
    }


def index_info(path: Path = INDEX_PATH) -> dict:
    """Read index statistics without loading any embedding model."""
    try:
        with index_lock(path):
            collection = get_collection(open_database(path))
            metadata = collection.metadata or {}
            rows = collection.get(include=["metadatas"])["metadatas"]
            counts = Counter(row["source"] for row in rows)
            return {
                "path": str(path), "collection": COLLECTION, "documents": len(counts),
                "chunks": collection.count(), "per_document": dict(counts),
                "configuration": json.loads(metadata["configuration"]),
                "knowledge_version": metadata["knowledge_version"], "state": metadata["state"],
                "metric": collection.configuration_json.get("hnsw", {}).get("space"),
            }
    except RAGError:
        raise
    except Exception as exc:
        raise RAGError(f"Cannot inspect NetAssist index: {exc}") from exc
