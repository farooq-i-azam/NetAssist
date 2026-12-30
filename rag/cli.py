"""Independent classroom commands for each RAG stage."""

import argparse
import json
import math
import sys
from dataclasses import asdict
from time import perf_counter

from rag.models import DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP, MODEL_NAME, RAGError


def add_commands(commands) -> tuple[str, ...]:
    names = ("list-documents", "inspect-chunks", "embed", "ingest", "index-info", "retrieve", "evaluate")
    for name, description in zip(names, (
        "list knowledge base files", "inspect heading-aware chunks", "inspect a MiniLM embedding",
        "create or update the persistent index", "inspect the existing index",
        "retrieve top-k chunks by cosine distance", "evaluate retrieval on fixed queries",
    )):
        parser = commands.add_parser(name, help=description, description=description)
        if name in ("inspect-chunks", "ingest", "retrieve", "evaluate"):
            parser.add_argument("--chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS)
            parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
        if name in ("list-documents", "inspect-chunks"):
            parser.add_argument("--document", help="select a Markdown filename")
        if name == "inspect-chunks":
            parser.add_argument("--chunk", help="select an exact chunk ID")
        if name in ("embed", "retrieve"):
            parser.add_argument("text")
        if name == "embed":
            parser.add_argument("--compare", help="compare with another text by cosine similarity")
        if name == "ingest":
            parser.add_argument("--batch-size", type=int, default=8)
            parser.add_argument("--rebuild", action="store_true", help="replace only the NetAssist collection")
        if name == "retrieve":
            parser.add_argument("--top-k", type=int, default=3)
    return names


def run(args: argparse.Namespace) -> int:
    """Import heavy libraries only inside operations that actually need them."""
    from rag.embeddings import EmbeddingModel, load_tokenizer
    from rag.ingest import chunk_statistics, index_info, ingest, load_documents, split_documents
    from rag.retriever import Retriever, validate_request

    try:
        if args.command == "list-documents":
            documents = load_documents(source=args.document)
            result = {"documents": [
                {"source": doc.source, "title": doc.title, "words": doc.word_count, "headings": doc.headings}
                for doc in documents
            ]}
        elif args.command == "inspect-chunks":
            tokenizer = load_tokenizer()
            documents = load_documents(source=args.document)
            chunks = split_documents(documents, tokenizer, args.chunk_tokens, args.overlap)
            selected = [chunk for chunk in chunks if args.chunk is None or chunk.id == args.chunk]
            if not selected:
                raise RAGError(f"Unknown chunk: {args.chunk}")
            result = {
                "token_count_method": tokenizer.method, "max_sequence_length": tokenizer.maximum,
                "chunk_tokens": args.chunk_tokens, "overlap": args.overlap,
                "statistics": chunk_statistics(chunks),
                "documents": [{"source": doc.source, "words": doc.word_count} for doc in documents],
                "chunks": [asdict(chunk) for chunk in selected],
            }
        elif args.command == "embed":
            if not args.text.strip() or (args.compare is not None and not args.compare.strip()):
                raise ValueError("Embedding text must be nonempty.")
            model = EmbeddingModel()
            start = perf_counter()
            vector = model.embed(args.text)
            result = {
                "text": args.text, "model": MODEL_NAME, "dimensions": model.dimensions,
                "max_sequence_length": model.tokens.maximum, "token_count": model.tokens.count(args.text),
                "first_10": vector[:10], "norm": math.sqrt(sum(x*x for x in vector)),
                "embedding_seconds": perf_counter()-start,
            }
            if args.compare is not None:
                other = model.embed(args.compare)
                result["comparison"] = {"text": args.compare,
                                        "cosine_similarity": sum(a*b for a, b in zip(vector, other))}
        elif args.command == "ingest":
            result = ingest(chunk_tokens=args.chunk_tokens, overlap=args.overlap,
                            batch_size=args.batch_size, rebuild=args.rebuild)
        elif args.command == "index-info":
            result = index_info()
        elif args.command == "retrieve":
            validate_request(args.text, args.top_k)
            start = perf_counter()
            retriever = Retriever(chunk_tokens=args.chunk_tokens, overlap=args.overlap)
            initialized = perf_counter()
            result = asdict(retriever.retrieve(args.text, args.top_k))
            result["initialization_seconds"] = initialized-start
            result["returned_chunks"] = len(result["results"])
        else:
            from rag.evaluation import evaluate
            retriever = Retriever(chunk_tokens=args.chunk_tokens, overlap=args.overlap)
            result = evaluate(retriever)
    except (RAGError, ValueError, OSError) as exc:
        print(f"RAG error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
