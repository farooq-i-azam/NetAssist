"""Shared sequential local ChatOllama service and measured invocation metadata."""

import asyncio
import json
import os
from dataclasses import dataclass, field
from time import perf_counter
from urllib.parse import urlsplit

from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from agents import DEFAULT_LLM_TIMEOUT, DEFAULT_REPORT_TOKENS
from agents.context import compact, estimate_prompt
from agents.models import Execution, Invocation, ReportContent, SupervisedReport

MODELS = ("gemma4:e4b", "qwen3:4b-instruct")


class LLMError(Exception):
    """An inference, context or structured response failure."""


class LLMValidationError(LLMError):
    """A model response was incomplete or failed schema validation."""

    partial_report: ReportContent | None = None


@dataclass(frozen=True)
class LLMConfig:
    model: str = field(default_factory=lambda: os.getenv("NETASSIST_MODEL", MODELS[0]))
    url: str = field(default_factory=lambda: os.getenv("NETASSIST_OLLAMA_URL", "http://127.0.0.1:11434"))
    temperature: float = 0
    context: int = 4096
    max_tokens: int = DEFAULT_REPORT_TOKENS
    timeout: int = DEFAULT_LLM_TIMEOUT

    def __post_init__(self):
        url = urlsplit(self.url)
        if self.model not in MODELS:
            raise ValueError("Use an installed NetAssist model.")
        if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
                or url.username or url.password or url.path not in ("", "/")
                or url.query or url.fragment):
            raise ValueError("Ollama URL must be a local loopback HTTP endpoint.")
        if any(type(value) is not int for value in (self.context, self.max_tokens, self.timeout)):
            raise ValueError("Context, token budget and timeout must be integers.")
        if not (0 <= self.temperature <= 1 and 2048 <= self.context <= 8192
                and 64 <= self.max_tokens <= min(1024, self.context // 2)
                and 1 <= self.timeout <= 600):
            raise ValueError("Invalid inference budget, timeout or temperature.")


def input_text(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > 1200:
        raise ValueError("Use a nonempty objective/question of at most 1200 UTF-8 bytes.")
    return value.strip()


class LLMService:
    """Each agent can share this instance. Calls are serialized by the lock."""

    def __init__(self, config: LLMConfig | None = None, *, invocation_limit=None, progress=None):
        self.config = config or LLMConfig()
        self.model = self.config.model
        self._lock = asyncio.Lock()
        self.invocation_limit = invocation_limit
        self.invocations = 0
        self.progress = progress
        self.backend = ChatOllama(
            model=self.model, base_url=self.config.url, reasoning=False,
            temperature=self.config.temperature, num_ctx=self.config.context,
            num_gpu=0, num_predict=self.config.max_tokens,
            client_kwargs={"timeout": self.config.timeout, "trust_env": False},
        )

    async def _invoke(self, messages, execution: Execution, phase: str, *,
                      tools=None, schema=None, budget=None):
        # Recheck every request, including a structured-output retry.
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("Generation budget must be a positive integer.")
        budget = budget if budget is not None else self.config.max_tokens
        if tools is None:
            budget = min(budget, self.config.max_tokens)
        elif budget > 1024:
            raise ValueError("Tool budget exceeds 1024 tokens.")
        estimate = estimate_prompt(messages, tools=tools, schema=schema)
        if estimate + budget >= self.config.context:
            raise LLMError(f"Prompt exceeds context size guard ({estimate} estimated + "
                           f"{budget} reserved / {self.config.context}).")
        if self.invocation_limit is not None and self.invocations >= self.invocation_limit:
            raise LLMError("Workflow LLM invocation limit reached.")
        self.invocations += 1
        if self.progress:
            self.progress(f"LLM {phase} started (estimate {estimate}, reserve {budget})")
        start = perf_counter()
        stats = Invocation(phase=phase, model=self.model, seconds=0.0,
                           estimated_prompt_tokens=estimate, context_limit=self.config.context,
                           generation_limit=budget)
        execution.invocations.append(stats)
        execution.llm_invocations += 1
        execution.trace.append(f"LLM {phase}")
        try:
            async with self._lock:
                # ChatOllama forwards per-call overrides through the options object.
                # Raw num_predict keyword overrides would reach AsyncClient.chat().
                options = {"num_predict": budget, "num_ctx": self.config.context,
                           "num_gpu": 0, "temperature": self.config.temperature}
                if tools is not None:
                    runnable = self.backend.bind_tools(tools, options=options)
                elif schema is not None:
                    # Ollama's JSON Schema format is native, no extra tool calls.
                    runnable = self.backend.with_structured_output(
                        schema, method="json_schema", include_raw=True,
                    )
                else:
                    runnable = self.backend.bind(options=options)
                async with asyncio.timeout(self.config.timeout):
                    response = await runnable.ainvoke(messages, stream=False)
            raw = response["raw"] if schema else response
            self._metadata(stats, raw)
            payload = None
            if phase == "synthesis" and isinstance(raw.content, str):
                # Capture the proposed decision even on parsing failure. Never
                # log the complete response or any hidden model reasoning.
                try:
                    payload = json.loads(raw.content)
                    decision = payload.get("decision") if isinstance(payload, dict) else None
                    if isinstance(decision, dict):
                        stats.proposed_decision = {key: decision[key] for key in
                            ("action", "reason", "tool", "host", "port", "retrieve", "information")
                            if key in decision}
                except ValueError:
                    pass
            if stats.done_reason == "length":
                raise LLMValidationError("Model reached its generation limit.")
            if stats.prompt_tokens is not None and stats.prompt_tokens + budget >= self.config.context:
                raise LLMError("Reported prompt token count exceeds the context budget.")
            if schema:
                if response["parsing_error"] or response["parsed"] is None:
                    # Record schema locations instead of copying the raw answer
                    # or LangChain's exception text into the trace.
                    cause = response["parsing_error"]
                    if isinstance(cause, Exception) and isinstance(cause.__cause__, ValidationError):
                        cause = cause.__cause__
                    if isinstance(cause, ValidationError):
                        issues = [f"{'.'.join(map(str, e['loc']))} ({e['type']})"
                                  for e in cause.errors(include_input=False)[:5]]
                        error = LLMValidationError("Invalid structured output: " + ", ".join(issues))
                    else:
                        error = LLMValidationError("Model returned invalid structured output.")
                    # A malformed proposal cannot authorize a route. Preserve a
                    # separately valid report for the agent's usual evidence checks.
                    if issubclass(schema, SupervisedReport) and isinstance(payload, dict):
                        try:
                            error.partial_report = ReportContent.model_validate(
                                {k: v for k, v in payload.items() if k != "decision"})
                        except ValidationError:
                            pass
                    raise error
                try:
                    return schema.model_validate(response["parsed"], strict=True)
                except ValueError as exc:
                    raise LLMValidationError("Model returned invalid structured output.") from exc
            if not isinstance(raw, AIMessage):
                raise LLMError("Unexpected model message type.")
            return raw
        except LLMError as exc:
            stats.error = str(exc)
            raise
        except Exception as exc:
            stats.error = str(exc) or type(exc).__name__
            raise LLMError(stats.error) from exc
        finally:
            stats.seconds = perf_counter() - start
            if self.progress:
                self.progress(f"LLM {phase} ended in {stats.seconds:.2f}s, "
                              f"prompt {stats.prompt_tokens}, generated {stats.generated_tokens}, "
                              f"{stats.error or stats.done_reason}")

    @staticmethod
    def _metadata(stats: Invocation, raw: AIMessage):
        metadata = raw.response_metadata
        usage = raw.usage_metadata or {}
        stats.prompt_tokens = metadata.get("prompt_eval_count", usage.get("input_tokens"))
        stats.generated_tokens = metadata.get("eval_count", usage.get("output_tokens"))
        load = metadata.get("load_duration")
        stats.load_seconds = load / 1e9 if load is not None else None
        duration = metadata.get("eval_duration")
        if duration and stats.generated_tokens is not None:
            stats.generation_rate = stats.generated_tokens / (duration / 1e9)
        stats.done_reason = metadata.get("done_reason")
        for key, field in (("prompt_eval_duration", "prompt_seconds"), ("eval_duration", "generation_seconds")):
            if metadata.get(key) is not None:
                setattr(stats, field, metadata[key] / 1e9)

    async def invoke(self, messages, execution: Execution, phase: str, *, tools=None, budget=None):
        return await self._invoke(messages, execution, phase, tools=tools, budget=budget)

    async def structured(self, messages, execution: Execution, phase: str, schema, *, retries=0):
        if type(retries) is not int or retries not in (0, 1):
            raise ValueError("Structured output permits at most one validation retry.")
        for attempt in range(retries + 1):
            try:
                return await self._invoke(messages, execution, phase, schema=schema)
            except LLMValidationError:
                if attempt == retries:
                    raise
                messages = [*messages, {"role": "user", "content":
                            "Return complete concise JSON matching the required schema."}]
                execution.trace.append(f"One bounded retry for {phase}")
