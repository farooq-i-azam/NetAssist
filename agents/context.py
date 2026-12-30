"""Prepare an entire request before deciding whether to reduce diagnostic data."""

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from agents.models import EvidenceDelivery, EvidenceRecord, Execution

if TYPE_CHECKING:
    from agents.llm import LLMConfig


class ContextLimitError(Exception):
    """Even the essential evidence and the rest of the request cannot fit."""


def compact(value) -> str:
    """Compact JSON retains every key, value and array item."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


# Gemma can tokenize individual digits. Count punctuation and digits separately,
# budget extra space for long identifiers and non-ASCII text, and allow for the
# server's role/template framing. This is an estimate, not a tokenizer.
PIECES = re.compile(r"[A-Za-z]+|[0-9]+|[^\x00-\x7f]|[{}\[\]:,\".]+|[^\w\s]|_|\n")


def estimate_text(text: str) -> int:
    total = 0
    for piece in PIECES.findall(text):
        if piece.isascii() and piece.isalpha():
            width = 2 if len(piece) > 32 else 5
            total += (len(piece) + width - 1) // width
        elif piece.isascii() and len(piece) > 1 and not piece.isdigit():
            # JSON punctuation such as '":{"' often shares tokens.
            total += (len(piece) + 1) // 2
        else:
            total += len(piece.encode())
    # Also account for whitespace, including unusually long runs of spaces.
    return max(total, (len(text.encode()) + 2) // 3)


def estimate_prompt(messages, *, tools=None, schema=None) -> int:
    """Estimate actual message content, avoiding double JSON escaping."""
    total = 96 + 12 * len(messages)
    for message in messages:
        if isinstance(message, dict):
            content = message["content"]
        else:
            content = message.content
            if getattr(message, "tool_calls", None):
                total += estimate_text(compact(message.tool_calls))
            if getattr(message, "tool_call_id", None):
                total += estimate_text(message.tool_call_id)
        total += estimate_text(content if isinstance(content, str) else compact(content))
    if tools:
        total += estimate_text(compact(tools))
    if schema:
        total += estimate_text(compact(schema.model_json_schema()))
    return total


def evidence_view(records: list[EvidenceRecord]) -> list[dict]:
    """A detached, lossless view. Original evidence is never edited."""
    return [record.model_dump(mode="json") for record in records]


# Only known, optional Linux bookkeeping fields are candidates for removal.
# Keep all interface/route rows, address arrays, flags, carrier, MTU and qdisc.
# Unstructured DNS output and the three targeted probe results stay intact.
OPTIONAL = {
    "interfaces": {
        "ifindex": r"index|ifindex", "txqlen": r"txqlen|queue|length",
        "group": r"group", "link_type": r"link.type|hardware|type",
        "broadcast": r"broadcast", "address": r"address|mac|hardware|ether",
    },
    "routes": {
        "protocol": r"protocol|proto", "prefsrc": r"source|prefsrc|src",
        "scope": r"scope", "cache": r"cache",
    },
}


def compact_evidence(records: list[EvidenceRecord], objective: str) -> tuple[list[dict], list[str]]:
    """Remove only optional metadata, with explicit disclosure per record."""
    view = evidence_view(records)
    omitted = []
    if re.search(r"\b(?:all fields|all details|complete (?:data|output|records)|raw|unabridged)\b",
                 objective, re.I):
        return view, omitted
    for row in view:
        observation = row["observation"]
        key = {"get_network_interfaces": "interfaces", "get_routing_table": "routes"}.get(
            observation["tool"]
        )
        if not key:
            continue
        removed = set()
        for item in observation["data"].get(key, []):
            for field, requested in OPTIONAL[key].items():
                if field in item and not re.search(requested, objective, re.I):
                    del item[field]
                    removed.add(field)
            if key == "interfaces" and not re.search(r"life|valid|preferred|expir", objective, re.I):
                for address in item.get("addr_info", []):
                    for field in ("valid_life_time", "preferred_life_time"):
                        if field in address:
                            del address[field]
                            removed.add("addr_info[]." + field)
        if removed:
            row["omitted_fields"] = sorted(removed)
            omitted.extend(f"{row['id']}.{key}[].{field}" for field in sorted(removed))
    return view, omitted


def prepare_messages(
    config: "LLMConfig", execution: Execution, phase: str, records: list[EvidenceRecord],
    objective: str, build: Callable[[list[dict]], list], *,
    tools=None, schema=None, budget: int | None = None,
) -> list:
    """Fit the complete request first, including history, passages and definitions."""
    # Tool generation is independent of the structured response ceiling.
    limit = budget if tools is not None and budget is not None else min(budget or config.max_tokens, config.max_tokens)
    view = evidence_view(records)
    original_bytes = len(compact(view).encode())
    messages = build(view)
    full_estimate = estimate_prompt(messages, tools=tools, schema=schema)
    estimate = full_estimate
    omitted = []
    if estimate + limit >= config.context and records:
        view, omitted = compact_evidence(records, objective)
        if omitted:
            messages = build(view)
            estimate = estimate_prompt(messages, tools=tools, schema=schema)
    blocked = estimate + limit >= config.context
    if records:
        delivery = EvidenceDelivery(
            phase=phase, representation="blocked" if blocked else "compacted" if omitted else "full",
            original_bytes=original_bytes, model_bytes=0 if blocked else len(compact(view).encode()),
            full_estimate=full_estimate, estimated_prompt_tokens=estimate,
            context_limit=config.context, generation_limit=limit,
            omitted_fields=[] if blocked else omitted,
        )
        execution.evidence_delivery.append(delivery)
        execution.trace.append(
            f"{phase}: {delivery.representation} evidence {original_bytes} -> {delivery.model_bytes} bytes, "
            f"estimated prompt {estimate} + {limit} reserved / {config.context}"
        )
        if delivery.omitted_fields:
            execution.trace.append("Omitted optional fields: " + ", ".join(omitted))
    if blocked:
        raise ContextLimitError(
            f"{phase}: context size guard rejected the request ({estimate} estimated prompt tokens "
            f"+ {limit} reserved / {config.context}). Essential evidence cannot fit."
        )
    return messages


def check_delivery(result, objective: str, records: list[EvidenceRecord]) -> None:
    """Only excuse omissions reproducible by the task-specific optional-field policy."""
    for entry in result.execution.evidence_delivery:
        if entry.representation != "compacted":
            continue
        warning = f"{entry.phase}: compacted evidence omitted optional fields: " + ", ".join(entry.omitted_fields)
        if result.task_type == "inspection" and entry.omitted_fields:
            _, permitted = compact_evidence(records, objective)
            if set(entry.omitted_fields) <= set(permitted):
                result.warnings.append(warning)
                continue
        result.errors.append(warning)
