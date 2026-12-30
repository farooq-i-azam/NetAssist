"""Synchronous Streamlit boundary and read-only saved-result loader."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from typing import Literal

import uvloop

from agents import workflow
from agents.models import Contract, Status, TroubleshootingReport
from agents.state import Routing, WorkflowConfig, WorkflowState
from config import SCENARIOS

# The imported module is shared by script threads. Only the lock is shared.
# Never store an operator's question, approval, model client or result here.
_run_lock = Lock()
MAX_BYTES = 5 * 1024 * 1024


class BusyError(RuntimeError):
    """Another session owns the local inference slot."""


class OfflineReplay(Contract):
    """The final-patch harness saved supervisor outputs, not an entire graph."""
    kind: Literal["controlled offline replay, no inference"]
    input: str
    status: Status
    termination: str
    investigation_complete: bool | None
    responses_consumed: int
    new_mcp_calls: Literal[0]
    new_retrievals: Literal[0]
    reports: list[TroubleshootingReport]
    routing: list[Routing]
    warnings: list[str]
    errors: list[str]
    trace: list[str]


type Result = WorkflowState | OfflineReplay


@dataclass(frozen=True)
class Record:
    result: Result
    run_id: str
    settings: WorkflowConfig | None = None
    events: tuple[tuple[float, str], ...] = ()
    imported: bool = False

    @property
    def filename(self) -> str:
        if isinstance(self.result, OfflineReplay):
            return f"netassist-offline-{self.run_id}.json"
        scenario = f"-{self.result.scenario}" if self.result.scenario else ""
        return f"netassist-{self.result.mode}{scenario}-{self.run_id}.json"

    def export(self) -> bytes:
        return self.result.model_dump_json(indent=2).encode("utf-8")


def run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def run(question: str, config: WorkflowConfig, progress: Callable[[float, str], None]) -> Record:
    """Use the CLI's event-loop boundary on the Streamlit script thread."""
    if not _run_lock.acquire(blocking=False):
        raise BusyError("Another NetAssist investigation is running. Try again when it finishes.")
    try:
        started = perf_counter()
        identifier = run_id()
        events = []

        def on_event(message: str):
            event = (perf_counter() - started, message)
            events.append(event)
            progress(*event)

        result = uvloop.run(workflow.diagnose(question, config, progress=on_event))
        return Record(result, identifier, config, tuple(events))
    finally:
        # Includes cancellations and Streamlit's stop/rerun exceptions.
        _run_lock.release()


def load_record(payload: bytes) -> Record:
    """Validate a complete workflow or the explicitly labelled offline format.

    The input path embedded in a replay is descriptive. Never open it.
    """
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Choose a nonempty JSON file up to 5 MiB.")
    try:
        root = json.loads(payload)
        if not isinstance(root, dict):
            raise ValueError("Expected a JSON object.")
        if "kind" in root:
            result = OfflineReplay.model_validate_json(payload)
            if not result.reports or len(result.reports) != result.responses_consumed:
                raise ValueError("Missing offline responses.")
        else:
            result = WorkflowState.model_validate_json(payload)
            if ((result.mode == "simulation" and result.scenario not in SCENARIOS)
                    or (result.mode == "live" and result.scenario is not None)
                    or any(row.observation["mode"] != result.mode for row in result.evidence)
                    or any(row.mode != result.mode or row.scenario != result.scenario
                           for row in [*result.reports, *result.diagnostics])):
                raise ValueError("The saved modes or scenarios disagree.")
        if not result.reports and result.status == "complete":
            raise ValueError("Missing completed report.")
        if len(result.reports) != len(result.routing):
            raise ValueError("Missing routing records.")
        if isinstance(result, WorkflowState):
            for row in [*result.evidence, *result.sources]:
                if not row.id.isascii() or not row.id[1:].isdigit() or row.id[0] not in "ES":
                    raise ValueError("Invalid workflow label.")
        return Record(result, run_id(), imported=True)
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid or incompatible workflow JSON. Use a NetAssist workflow or final-patch replay.") from exc
