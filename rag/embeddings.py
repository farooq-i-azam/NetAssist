"""Offline MiniLM tokenizer and CPU encoder. No Chroma dependency."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Protocol

from rag.models import DIMENSION, MODEL_CACHE, MODEL_NAME, RAGError


@dataclass(frozen=True)
class TokenCounter:
    """Count complete input sequences, including special tokens."""
    count: Callable[[str], int]
    maximum: int
    revision: str
    method: str


class Encoder(Protocol):
    """Minimal shared interface for the real encoder and isolated test doubles."""
    name: str
    revision: str
    dimensions: int
    tokens: TokenCounter

    def encode(self, texts: list[str]) -> list[list[float]]: ...
    def embed(self, text: str) -> list[float]: ...


def cached_snapshot() -> Path:
    """Resolve the exact model from the standard or project-local HF cache."""
    from huggingface_hub import snapshot_download

    # An exact revision download can have no refs/main in a new cache.
    # Resolve the release snapshot directly, without a network lookup.
    revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    for cache in (MODEL_CACHE, None):
        try:
            return Path(snapshot_download(
                MODEL_NAME, revision=revision, cache_dir=cache, local_files_only=True,
                allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
                ignore_patterns=["onnx/*", "openvino/*"],
            ))
        except Exception as exc:
            last_error = exc
    raise RAGError(
        f"{MODEL_NAME} is missing from the local cache. See INSTALL.md for embedding setup."
    ) from last_error


def load_tokenizer() -> TokenCounter:
    """Load tokenizer/configuration only. Model weights are not initialized."""
    from transformers import AutoTokenizer

    path = cached_snapshot()
    try:
        config = json.loads((path / "sentence_bert_config.json").read_text())
        maximum = int(config["max_seq_length"])
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        maximum = min(maximum, tokenizer.model_max_length)
    except Exception as exc:
        raise RAGError(f"Cannot load cached MiniLM tokenizer/configuration: {exc}") from exc

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))

    return TokenCounter(count, maximum, path.name, "MiniLM tokenizer with special tokens")


class EmbeddingModel:
    """One model instance per ingestion or retrieval session."""

    def __init__(self, batch_size: int = 8):
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError("Batch size must be an integer from 1 to 64.")
        path = cached_snapshot()
        # Import expensive libraries only when an embedding operation needs them.
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(2)
            self.model = SentenceTransformer(
                str(path), device="cpu", local_files_only=True, trust_remote_code=False,
            )
            self.dimensions = self.model.get_embedding_dimension()
            maximum = self.model.max_seq_length
            if self.dimensions != DIMENSION or not isinstance(maximum, int) or maximum < 1:
                raise RAGError("Unexpected MiniLM dimensions or sequence length.")
        except Exception as exc:
            raise RAGError(f"Cannot initialize cached MiniLM encoder: {exc}") from exc
        self.batch_size = batch_size
        self.revision = path.name
        self.name = MODEL_NAME

        def count(text: str) -> int:
            return len(self.model.tokenizer.encode(
                text, add_special_tokens=True, truncation=False, verbose=False,
            ))

        self.tokens = TokenCounter(count, maximum, self.revision, "MiniLM tokenizer with special tokens")

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Use the same normalized float32 encoding for documents and queries."""
        if not texts:
            return []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Embedding text must be nonempty.")
            if self.tokens.count(text) > self.tokens.maximum:
                raise ValueError(f"Embedding input exceeds {self.tokens.maximum} tokens.")
        try:
            vectors = self.model.encode(
                texts, batch_size=self.batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False, prompt="",
            ).tolist()
            if any(
                len(vector) != self.dimensions or not math.isclose(
                    math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-4
                )
                for vector in vectors
            ) or len(vectors) != len(texts):
                raise RAGError("Encoder returned invalid or non-unit vectors.")
            return vectors
        except Exception as exc:
            raise RAGError(f"Embedding generation failed: {exc}") from exc

    def embed(self, text: str) -> list[float]:
        return self.encode([text])[0]
