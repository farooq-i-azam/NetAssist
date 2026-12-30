"""Offline supervisor checks using the two saved reports in their original order.

Run from the repository root with PYTHONPATH=. .venv/bin/python tests/replay_stage5b_patch.py
No Ollama, MCP session, retrieval or live network access is needed.
"""

import argparse
import json
from pathlib import Path

import uvloop
from langgraph.runtime import Runtime

from agents.models import DiagnosticConfig, SupervisedReport
from agents.state import WorkflowConfig, WorkflowState
from agents.workflow import Resources, synthesis
from test_agents import ControlledLLM

SOURCE = Path("teaching/demo-results")
OUTPUT = Path("data/lab/replay")
INPUTS = {"service": "https-before-replay.json", "dns": "dns-incomplete.json"}


async def replay(name: str, output: Path):
    path = SOURCE / INPUTS[name]
    saved = WorkflowState.model_validate_json(path.read_bytes())
    # Reconstruct the actual generated responses, never the published copies.
    replies = [SupervisedReport(**row.original_report.model_dump(), decision=row.decision)
               for row in saved.reports]
    llm = ControlledLLM(structured=replies)
    config = WorkflowConfig(diagnostic=DiagnosticConfig(
        mode=saved.mode, scenario=saved.scenario, allowed_tools=tuple(saved.allowed_tools)))
    runtime = Runtime(context=Resources(config, llm, None, None, None))
    # Rewind only the supervisor and its accounting, retaining both worker handoffs.
    state = saved.model_copy(deep=True)
    state.reports, state.routing, state.errors, state.warnings, state.trace = [], [], [], [], []
    state.termination = ""
    state.status, state.investigation_complete = "incomplete", None
    state.counters.nodes = state.counters.nodes[:-1]
    state.counters.agent_invocations -= len(saved.reports)
    state.counters.llm_calls -= sum(row.execution.llm_invocations for row in saved.reports)
    update = await synthesis(state, runtime)
    result = state.model_copy(update=update)
    result = WorkflowState.model_validate_json(result.model_dump_json())
    assert len(llm.history) == len(saved.reports) == 2 and not llm.outputs
    assert result.evidence == saved.evidence and result.sources == saved.sources
    assert result.counters.mcp_calls == saved.counters.mcp_calls
    assert result.counters.retrievals == saved.counters.retrievals
    for row, original in zip(result.reports, saved.reports):
        assert row.original_report == original.original_report and row.decision == original.decision
    # Exclude inherited elapsed time and historical inference metadata from
    # the replay summary. Original timing remains in the source file.
    outcome = {
        "kind": "controlled offline replay, no inference",
        "input": str(path), "status": result.status, "termination": result.termination,
        "investigation_complete": result.investigation_complete,
        "responses_consumed": len(llm.history), "new_mcp_calls": 0, "new_retrievals": 0,
        "reports": [row.model_dump(mode="json") for row in result.reports],
        "routing": [row.model_dump(mode="json") for row in result.routing],
        "warnings": result.warnings, "errors": result.errors, "trace": result.trace,
    }
    with (output / f"{name}.json").open("x", encoding="utf-8") as file:
        json.dump(outcome, file, indent=2)
        file.write("\n")
    print(name, result.status, [(row.validation_status, route.action, route.valid)
                                for row, route in zip(result.reports, result.routing)])
    print(result.termination)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(SOURCE.resolve()):
        parser.error("Choose a separate lab output directory.")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any((args.output / f"{name}.json").exists() for name in INPUTS):
        parser.error("Choose a new directory to preserve the earlier replay.")
    for case in INPUTS:
        await replay(case, args.output)


if __name__ == "__main__":
    uvloop.run(main())
