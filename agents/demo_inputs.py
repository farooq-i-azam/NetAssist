"""Prepare labeled classroom handoffs from actual simulated MCP and RAG results.

These inputs exercise synthesis independently. They contain no generated
interpretation and explicitly identify their instructor-prepared provenance.
"""

import argparse
from pathlib import Path
from time import perf_counter

import uvloop

from agents.models import DiagnosticResult, EvidenceRecord, KnowledgeResult, SourceRecord, ToolAttempt
from mcp_layer.client import call_diagnostic, connect
from rag.retriever import Retriever

CASES = {
    "healthy_network": ("Is the simulated HTTPS path reachable?", "TCP connection and HTTP availability",
                        [("resolve_hostname", {"host": "example.com"}), ("check_tcp_port", {"host": "example.com", "port": 443})]),
    "dns_failure": ("Why does example.com fail to resolve?", "DNS resolver configuration and timeout",
                    [("resolve_hostname", {"host": "example.com"}), ("get_dns_configuration", {})]),
    "missing_gateway": ("Why does connectivity beyond the local subnet fail?", "Missing IPv4 default gateway and local subnet connectivity",
                        [("get_routing_table", {}), ("ping_host", {"host": "192.0.2.1"}),
                         ("ping_host", {"host": "198.51.100.20"})]),
    "disconnected_interface": ("Why has the wired connection stopped working?", "Interface link down no carrier and missing IP",
                               [("get_network_interfaces", {}), ("get_routing_table", {})]),
    "service_unavailable": ("Why is example.com TCP port 443 unreachable?", "TCP connection refusal listener or firewall",
                            [("resolve_hostname", {"host": "example.com"}), ("check_tcp_port", {"host": "example.com", "port": 443})]),
    "ambiguous": ("Why does the HTTPS service fail?", "ICMP versus TCP and HTTP reachability",
                  [("ping_host", {"host": "example.com"})]),
    "contradictory": ("Why do repeated TCP checks disagree?", "TCP connection refusal and transient service failures",
                      [("check_tcp_port", {"host": "example.com", "port": 443})]),
}


async def prepare(case: str, retriever: Retriever, directory: Path):
    problem, query, calls = CASES[case]
    scenario = "service_unavailable" if case in ("ambiguous", "contradictory") else case
    diagnostic = DiagnosticResult(
        model="instructor_prepared", origin="instructor_prepared", status="complete",
        objective=problem, mode="simulation", scenario=scenario,
    )
    diagnostic.execution.trace.append("Instructor selected read-only simulated MCP checks; no diagnostic LLM invocation.")
    started = perf_counter()

    async def collect(selected_scenario, selected_calls):
        async with connect(scenario=selected_scenario) as client:
            for tool, arguments in selected_calls:
                call_started = perf_counter()
                evidence = await call_diagnostic(client, tool, arguments)
                identifier = f"E{len(diagnostic.evidence)+1}"
                diagnostic.evidence.append(EvidenceRecord(
                    id=identifier, observation=evidence, origin=f"Instructor-selected MCP fixture: {selected_scenario}",
                ))
                diagnostic.requests.append(ToolAttempt(name=tool, arguments=arguments, status="returned",
                                                       evidence_id=identifier,
                                                       seconds=perf_counter()-call_started))
                diagnostic.attempted_calls += 1
                diagnostic.successful_calls += evidence["status"] != "error"

    await collect(scenario, calls)
    if case == "contradictory":
        await collect("healthy_network", calls)
        diagnostic.execution.trace.append("Deliberately mixed two different simulation fixtures for conflicting-input exercise.")
    if case in ("ambiguous", "contradictory"):
        diagnostic.status = "incomplete"
        diagnostic.errors.append("Instructor exercise deliberately supplies incomplete or conflicting evidence.")
    diagnostic.execution.seconds = perf_counter() - started
    retrieval = retriever.retrieve(query, 3)
    knowledge = KnowledgeResult(
        model="instructor_prepared", origin="instructor_prepared", status="complete",
        question=query, strategy="direct", search_query=query, retrieval=retrieval,
        sources=[SourceRecord(id=f"S{i}", chunk=chunk) for i, chunk in enumerate(retrieval.results, 1)],
    )
    knowledge.execution.trace.append("Instructor-selected query; genuine retrieval; no knowledge LLM invocation.")
    knowledge.execution.seconds = retrieval.total_seconds
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{case}-diagnostic.json").write_text(diagnostic.model_dump_json(indent=2) + "\n")
    (directory / f"{case}-knowledge.json").write_text(knowledge.model_dump_json(indent=2) + "\n")
    print(f"{case}: {problem}", flush=True)


async def run(case: str, directory: Path):
    retriever = Retriever()
    for selected in CASES if case == "all" else [case]:
        await prepare(selected, retriever, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="all")
    parser.add_argument("--directory", type=Path, default=Path("data/lab/demo-inputs"))
    args = parser.parse_args()
    uvloop.run(run(args.case, args.directory))


if __name__ == "__main__":
    main()
