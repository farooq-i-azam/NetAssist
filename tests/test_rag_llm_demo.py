"""Stage 3A isolated tests: actual Stage 3 data classes, controlled Ollama/retrieval doubles."""
import asyncio
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from examples import rag_llm_demo as demo
from rag.models import RAGError, RetrievalResult, RetrievedChunk


def sample():
    chunk = RetrievedChunk(1, "dns:001:abc", "dns.md", "DNS", "Resolver", "A timeout is not NXDOMAIN.", 0.25)
    return RetrievalResult("What is a timeout?", 384, [chunk], 0.01, 0.01, 0.02)


def test_baseline_messages():
    messages = demo.build_messages("What is a timeout?")
    assert messages[1]["content"] == "What is a timeout?"
    assert "dns.md" not in str(messages)


def test_grounded_messages():
    messages = demo.build_messages("What is a timeout?", sample())
    assert messages[0]["content"] == demo.SYSTEM
    assert "[S1] dns.md | Resolver" in messages[1]["content"]
    assert "A timeout is not NXDOMAIN." in messages[1]["content"]
    assert messages[1]["content"].endswith("Question: What is a timeout?")


def test_citation_labels():
    assert demo.citation_check("See [S1] and [S2]. [S1]", sample()) == (["[S1]"], ["[S2]"])
    assert demo.citation_check("No reference", sample()) == ([], [])
    assert demo.citation_check("[S1]", None) == ([], ["[S1]"])


@pytest.mark.parametrize("question", ["  ", "a" * 801])
def test_invalid_question(question):
    with pytest.raises(ValueError):
        demo.build_messages(question)


def test_empty_retrieval():
    empty = RetrievalResult("x", 384, [], 0, 0, 0)
    with pytest.raises(RAGError):
        demo.build_messages("x", empty)


def test_large_context_not_silently_truncated():
    chunk = RetrievedChunk(1, "id", "dns.md", "DNS", "Resolver", "x" * 6000, 0.1)
    result = RetrievalResult("x", 384, [chunk], 0, 0, 0)
    with pytest.raises(ValueError, match="size guard"):
        demo.build_messages("x", result)


def test_chat_arguments_and_warning(capsys):
    response = SimpleNamespace(message=SimpleNamespace(content="A timeout is not NXDOMAIN [S1]. [S9]"),
                               prompt_eval_count=150, eval_count=20, done_reason="length")
    llm = SimpleNamespace(chat=AsyncMock(return_value=response))
    asyncio.run(demo.generate_answer(llm, demo.MODELS[0], "What is a timeout?", sample()))
    kwargs = llm.chat.call_args.kwargs
    assert kwargs["think"] is False and kwargs["options"] == demo.OPTIONS
    assert "tools" not in kwargs
    text = capsys.readouterr().out
    assert "[S9]" in text and "length limit" in text and "Prompt tokens: 150" in text


def test_empty_model_response():
    llm = SimpleNamespace(chat=AsyncMock(return_value=SimpleNamespace(message=SimpleNamespace(content=""))))
    with pytest.raises(RuntimeError, match="empty answer"):
        asyncio.run(demo.generate_answer(llm, demo.MODELS[0], "Question"))


@pytest.mark.parametrize("mode,expected", [("baseline", [False]), ("rag", [True]), ("compare", [False, True])])
def test_modes(monkeypatch, mode, expected):
    import sys
    fake_llm = object()
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(AsyncClient=lambda **kwargs: fake_llm))
    retrieval_calls = []
    def fake_retrieval(*args):
        retrieval_calls.append(args)
        return sample(), 0.1
    monkeypatch.setattr(demo, "retrieve_passages", fake_retrieval)
    generator = AsyncMock(return_value=0.5)
    monkeypatch.setattr(demo, "generate_answer", generator)
    args = Namespace(question="What is a timeout?", model=demo.MODELS[0], mode=mode,
                     top_k=3, chunk_tokens=240, overlap=24, show_context=False)
    asyncio.run(demo.run(args))
    actual = [len(call.args) == 4 and call.args[3] is not None for call in generator.call_args_list]
    assert actual == expected
    assert len(retrieval_calls) == (0 if mode == "baseline" else 1)


def test_failed_retrieval_does_not_generate(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(AsyncClient=lambda **kwargs: object()))
    def fail(*args):
        raise RAGError("index missing")
    monkeypatch.setattr(demo, "retrieve_passages", fail)
    generator = AsyncMock()
    monkeypatch.setattr(demo, "generate_answer", generator)
    args = Namespace(question="Why DNS?", model=demo.MODELS[0], mode="rag", top_k=3,
                     chunk_tokens=240, overlap=24, show_context=False)
    with pytest.raises(RAGError, match="index missing"):
        asyncio.run(demo.run(args))
    generator.assert_not_called()
