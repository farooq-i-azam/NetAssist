"""Shared, JSON-compatible diagnostic evidence."""

from typing import Literal, TypedDict

from config import Mode, Tool

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
type Status = Literal["ok", "negative", "error"]


class Evidence(TypedDict):
    tool: Tool
    mode: Mode
    status: Status
    data: dict[str, JsonValue]
    error: str | None
    duration_ms: float


def evidence(
    tool: Tool, mode: Mode, status: Status,
    data: dict[str, JsonValue] | None = None,
    error: str | None = None, duration_ms: float = 0.0,
) -> Evidence:
    return {
        "tool": tool, "mode": mode, "status": status, "data": data or {},
        "error": error, "duration_ms": duration_ms,
    }
