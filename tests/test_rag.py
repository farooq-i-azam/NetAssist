"""Controlled unit/integration tests plus the actual offline MiniLM smoke test."""

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rag.embeddings import EmbeddingModel, TokenCounter, cached_snapshot, load_tokenizer
from rag.ingest import (
    chunk_statistics, get_collection, index_info, ingest, load_documents, open_database,
    split_documents,
)
from rag.models import DIMENSION, KNOWLEDGE_BASE, MODEL_NAME, RAGError
from rag.retriever import Retriever, validate_request


class ControlledEncoder:
    """Test-only term vectors make storage and ranking deterministic."""

    name = MODEL_NAME
    revision = "controlled-test-encoder"
    dimensions = DIMENSION
    tokens = TokenCounter(lambda text: len(re.findall(r"\w+|[^\w\s]", text)) + 2,
                          256, revision, "test tokenizer")

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.extend(texts)
        vectors = []
        for text in texts:
            terms = text.lower().split()
            vector = [1.0, float("dns" in terms), float("routing" in terms), float("tcp" in terms)]
            norm = math.sqrt(sum(value**2 for value in vector))
            vectors.append([value / norm for value in vector] + [0.0] * (DIMENSION - len(vector)))
        return vectors

    def embed(self, text):
        return self.encode([text])[0]


@pytest.fixture
def corpus(tmp_path):
    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "dns.md").write_text("# DNS\n## Resolution\ndns lookup and resolver\n", encoding="utf-8")
    (directory / "routes.md").write_text("# Routes\n## Gateway\nrouting default gateway\n", encoding="utf-8")
    (directory / "tcp.md").write_text("# TCP\n## Refusal\ntcp connection refused\n", encoding="utf-8")
    return directory, tmp_path / "chroma"


def test_load_markdown(corpus):
    source, _ = corpus
    documents = load_documents(source)
    assert [doc.source for doc in documents] == ["dns.md", "routes.md", "tcp.md"]
    assert documents[0].title == "DNS"
    assert documents[0].word_count > 0
    assert load_documents(source, "tcp.md")[0].source == "tcp.md"


def test_missing_empty_and_invalid_documents(tmp_path):
    with pytest.raises(RAGError, match="missing"):
        load_documents(tmp_path / "absent")
    with pytest.raises(RAGError, match="No Markdown"):
        load_documents(tmp_path)
    file = tmp_path / "empty.md"
    file.write_text(" \n")
    with pytest.raises(RAGError, match="Empty"):
        load_documents(tmp_path)
    file.write_bytes(b"\xff")
    with pytest.raises(RAGError, match="Cannot read"):
        load_documents(tmp_path)


def test_heading_metadata_token_limits_and_ids(corpus):
    source, _ = corpus
    (source / "long.md").write_text(
        "# Topic\n## Part\n### Subsection\n" + "Paragraph of text. " * 160,
        encoding="utf-8",
    )
    documents = load_documents(source, "long.md")
    tokens = ControlledEncoder.tokens
    chunks = split_documents(documents, tokens, 80, 12)
    assert len(chunks) > 1
    assert chunks == split_documents(documents, tokens, 80, 12)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert [chunk.position for chunk in chunks] == list(range(1, len(chunks) + 1))
    assert all(chunk.section == "Part / Subsection" for chunk in chunks)
    assert all(chunk.source == "long.md" and chunk.title == "Topic" for chunk in chunks)
    assert all(chunk.token_count == tokens.count(chunk.text) <= 80 for chunk in chunks)
    assert chunk_statistics(chunks)["max_tokens"] <= 80


@pytest.mark.parametrize("limit,overlap", [(257, 24), (10, 2), (80, 40), (80, -1)])
def test_invalid_chunk_configuration(corpus, limit, overlap):
    with pytest.raises(ValueError):
        split_documents(load_documents(corpus[0]), ControlledEncoder.tokens, limit, overlap)


def test_persistent_index_update_removal_and_reopen(corpus):
    directory, path = corpus
    encoder = ControlledEncoder()
    first = ingest(directory, path, encoder=encoder)
    assert first["inserted"] == 3
    ids = get_collection(open_database(path)).get(include=[])["ids"]
    second = ingest(directory, path, encoder=encoder)
    assert second["inserted"] == 0 and second["unchanged"] == 3
    assert len(encoder.calls) == 3
    assert set(get_collection(open_database(path)).get(include=[])["ids"]) == set(ids)

    (directory / "dns.md").write_text("# DNS\n## New resolver\ndns updated resolver\n")
    (directory / "tcp.md").unlink()
    changed = ingest(directory, path, encoder=encoder)
    assert changed["document_changes"] == {"dns.md": "updated", "routes.md": "unchanged", "tcp.md": "removed"}
    assert changed["inserted"] == 1 and changed["removed"] == 2
    assert index_info(path)["chunks"] == 2
    result = Retriever(path, encoder=encoder).retrieve("dns", 10)
    assert result.dimensions == DIMENSION and len(result.results) == 2
    assert result.results[0].source == "dns.md"
    assert result.results[0].section == "New resolver"
    assert result.results[0].rank == 1
    assert result.results[0].cosine_distance <= result.results[1].cosine_distance
    assert result.results[0].id not in ids

    # A fresh process reopens the persistent index and searches it using the same
    # controlled encoder. This also verifies persisted vectors and metadata.
    run = subprocess.run(
        [sys.executable, "-c",
         "from pathlib import Path; from rag.retriever import Retriever; "
         "import sys, runpy, json; from dataclasses import asdict; "
         "encoder = runpy.run_path(sys.argv[2])['ControlledEncoder'](); "
         "print(json.dumps(asdict(Retriever(Path(sys.argv[1]), encoder=encoder).retrieve('dns'))))",
         str(path), str(Path(__file__).resolve())],
        capture_output=True, text=True, check=True, timeout=30,
    )
    reopened = json.loads(run.stdout)
    assert reopened["results"][0]["id"] == result.results[0].id
    assert reopened["results"][0]["cosine_distance"] == pytest.approx(result.results[0].cosine_distance)


@pytest.mark.parametrize("field,value", [("name", "wrong-model"), ("dimensions", 128), ("revision", "wrong-revision")])
def test_incompatible_index(corpus, field, value):
    path = corpus[1]
    ingest(*corpus, encoder=ControlledEncoder())
    encoder = ControlledEncoder()
    setattr(encoder, field, value)
    with pytest.raises(RAGError, match="Incompatible"):
        Retriever(path, encoder=encoder)


def test_rebuild_only_netassist_collection(corpus):
    directory, path = corpus
    encoder = ControlledEncoder()
    ingest(*corpus, encoder=encoder)
    client = open_database(path)
    client.create_collection("unrelated_collection", embedding_function=None)
    with pytest.raises(RAGError, match="Incompatible"):
        ingest(*corpus, encoder=encoder, chunk_tokens=180)
    with pytest.raises(RAGError, match="Incompatible"):
        Retriever(path, encoder=encoder, chunk_tokens=180)
    ingest(directory, path, encoder=encoder, chunk_tokens=180, rebuild=True)
    assert client.get_collection("unrelated_collection", embedding_function=None).count() == 0
    assert Retriever(path, encoder=encoder, chunk_tokens=180).retrieve("dns").results


def test_missing_and_empty_index(tmp_path):
    path = tmp_path / "missing"
    with pytest.raises(RAGError, match="No vector database"):
        Retriever(path, encoder=ControlledEncoder())
    assert not path.exists()
    client = open_database(path, create=True)
    with pytest.raises(RAGError, match="collection is missing"):
        Retriever(path, encoder=ControlledEncoder())
    client.create_collection("netassist_technical_knowledge", embedding_function=None)
    with pytest.raises(RAGError, match="index is empty"):
        Retriever(path, encoder=ControlledEncoder())


@pytest.mark.parametrize("query,k", [("", 3), ("   ", 3), ("dns", 0), ("dns", -1), ("dns", True), ("dns", 1.5)])
def test_invalid_retrieval_request(query, k):
    with pytest.raises(ValueError):
        validate_request(query, k)


def test_cli_document_list_and_invalid_request():
    args = [sys.executable, "-m", "cli"]
    run = subprocess.run([*args, "list-documents", "--document", "dns_troubleshooting.md"],
                         capture_output=True, text=True, check=True, timeout=10)
    assert json.loads(run.stdout)["documents"][0]["source"] == "dns_troubleshooting.md"
    invalid = subprocess.run([*args, "retrieve", "", "--top-k", "0"],
                             capture_output=True, text=True, timeout=10)
    assert invalid.returncode == 1 and "RAG error" in invalid.stderr


def test_actual_minilm_chroma_smoke(tmp_path):
    """Genuine model and database, using isolated persistent storage."""
    try:
        cached_snapshot()
    except RAGError:
        pytest.skip("Exact MiniLM model is not cached")
    tokens = load_tokenizer()
    model = EmbeddingModel()
    assert model.dimensions == DIMENSION
    assert tokens.maximum == model.tokens.maximum == 256
    chunks = split_documents(load_documents(), tokens)
    assert all(chunk.token_count == model.tokens.count(chunk.text) <= 240 for chunk in chunks)
    vector = model.embed("DNS resolver")
    assert len(vector) == DIMENSION
    assert sum(x*x for x in vector) == pytest.approx(1.0)
    assert model.encode(["DNS resolver"])[0] == pytest.approx(vector, abs=1e-6)
    with pytest.raises(ValueError, match="exceeds"):
        model.embed("word " * 300)

    path = tmp_path / "real-chroma"
    report = ingest(KNOWLEDGE_BASE, path, encoder=model)
    assert report["documents"] == 7
    assert index_info(path)["chunks"] == len(chunks)
    retriever = Retriever(path, encoder=model)
    for query, expected in [
        ("How do I troubleshoot DNS name resolution failures?", "dns_troubleshooting.md"),
        ("What does a missing default gateway in a routing table mean?", "routing_troubleshooting.md"),
        ("Why is a TCP connection to a port refused?", "tcp_udp_troubleshooting.md"),
    ]:
        result = retriever.retrieve(query)
        assert len(result.results) == 3
        assert expected in [row.source for row in result.results]
        assert [row.cosine_distance for row in result.results] == sorted(
            row.cosine_distance for row in result.results)


def test_incomplete_index_and_lock(corpus):
    from rag.ingest import index_lock

    directory, path = corpus
    encoder = ControlledEncoder()
    ingest(directory, path, encoder=encoder)
    with index_lock(path):
        with pytest.raises(RAGError, match="in progress"):
            index_info(path)
    collection = get_collection(open_database(path))
    collection.modify(metadata={**collection.metadata, "state": "updating"})
    with pytest.raises(RAGError, match="incomplete"):
        Retriever(path, encoder=encoder)
    with pytest.raises(RAGError, match="incomplete"):
        ingest(directory, path, encoder=encoder)
    ingest(directory, path, encoder=encoder, rebuild=True)
    assert index_info(path)["state"] == "ready"


def test_cli_rag_operations_with_controlled_encoder(corpus, monkeypatch, capsys):
    from cli import main
    import rag.embeddings as embeddings
    import rag.ingest as indexing
    import rag.retriever as retrieval

    directory, path = corpus
    encoder = ControlledEncoder()
    real_ingest, real_info, real_retriever = indexing.ingest, indexing.index_info, retrieval.Retriever
    monkeypatch.setattr(embeddings, "EmbeddingModel", lambda: encoder)
    monkeypatch.setattr(embeddings, "load_tokenizer", lambda: encoder.tokens)
    monkeypatch.setattr(indexing, "ingest", lambda **kwargs: real_ingest(directory, path, encoder=encoder, **kwargs))
    monkeypatch.setattr(indexing, "index_info", lambda: real_info(path))
    monkeypatch.setattr(retrieval, "Retriever", lambda **kwargs: real_retriever(path, encoder=encoder, **kwargs))

    def run(*args):
        assert main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    chunks = run("inspect-chunks", "--document", "dns_troubleshooting.md")["chunks"]
    assert run("inspect-chunks", "--chunk", chunks[0]["id"])["chunks"] == [chunks[0]]
    assert run("embed", "dns", "--compare", "routing")["dimensions"] == DIMENSION
    assert run("ingest")["chunks"] == 3
    assert run("index-info")["documents"] == 3
    assert run("retrieve", "dns", "--top-k", "1")["results"][0]["source"] == "dns.md"
    assert run("evaluate")["queries"] == 15


def test_existing_diagnostic_cli_does_not_initialize_rag():
    run = subprocess.run(
        [sys.executable, "-c",
         "import sys; from cli import main; assert main(['diagnostics','get_routing_table']) == 0; "
         "assert not {'torch','chromadb','sentence_transformers','langchain_text_splitters'} & sys.modules.keys()"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    assert json.loads(run.stdout)["mode"] == "simulation"



def test_missing_model_is_reported_before_index_creation(corpus, monkeypatch):
    import rag.embeddings as embeddings

    def missing():
        raise RAGError("MiniLM missing from the local cache")

    monkeypatch.setattr(embeddings, "cached_snapshot", missing)
    with pytest.raises(RAGError, match="missing from the local cache"):
        ingest(*corpus)
    assert not corpus[1].exists()
