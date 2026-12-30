"""Controlled LLM outputs with the real LangGraph and MCP subprocess."""

import json
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, END
from pydantic import ValidationError

from agents.models import DiagnosticConfig, SupervisedReport, SupervisorDecision
from agents.state import WorkflowConfig, WorkflowState
from agents.workflow import build_graph, diagnose
from mcp_layer.client import connect
from test_agents import (
    ControlledLLM, ControlledRetriever, calls, findings, knowledge_findings, plan_content, report_content,
)

pytestmark = pytest.mark.asyncio(loop_factories=["uvloop"])
DNS = ("resolve_hostname", {"host": "example.com"})
DONE = AIMessage(content="DONE")


def supervised(action="finish", tool=None, **kwargs):
    if action == "clarify":
        kwargs.setdefault("information", "Which hostname should be checked?")
    decision = SupervisorDecision(action=action, tool=tool, reason="Check missing evidence.", **kwargs)
    return SupervisedReport(**report_content().model_dump(), decision=decision)


async def test_sequential_graph():
    graph = build_graph().get_graph()
    edges = {(e.source, e.target) for e in graph.edges}
    assert {(START, "planning"), ("planning", "diagnostic"), ("diagnostic", "knowledge"),
            ("knowledge", "synthesis"), ("synthesis", END)} <= edges
    llm = ControlledLLM([calls(DNS), DONE], [
        plan_content(), findings("E1"), knowledge_findings("S1"), supervised()])
    result = await diagnose("Why does example.com fail to resolve?",
                            WorkflowConfig(diagnostic=DiagnosticConfig(scenario="dns_failure")),
                            llm=llm, retriever=ControlledRetriever())
    assert result.status == "complete" and result.evidence[0].observation["status"] == "negative"
    assert result.reports[-1].sources == result.sources
    assert result.reports[-1].evidence == result.evidence
    assert result.plan.plan.diagnostic_objectives[0] in result.diagnostics[0].objective
    assert result.plan.plan.knowledge_objectives[0] in result.knowledge[0].question
    context = json.loads(llm.history[-2][1][-1]["content"])["diagnostic_context"]
    assert context["observations"] == [row.observation for row in result.evidence]
    assert json.loads(result.knowledge[0].diagnostic_context)["evidence"] == [
        row.model_dump() for row in result.evidence]
    assert WorkflowState.model_validate_json(result.model_dump_json()) == result


async def test_follow_up():
    sessions = []
    @asynccontextmanager
    async def connection(**kwargs):
        async with connect(**kwargs) as client:
            sessions.append("opened")
            yield client
        sessions.append("closed")

    second = findings("E1")
    second.findings[0].text = "Resolver [E1], nodeE1"
    final = supervised()
    final.confirmed_observations.append(final.confirmed_observations[0].model_copy(update={"references": ["E2"]}))
    llm = ControlledLLM([calls(DNS), DONE, calls(("get_dns_configuration", {}))], [
        plan_content(), findings("E1"), knowledge_findings("S1"),
        supervised("investigate", "get_dns_configuration"), second, final])
    result = await diagnose("Why does example.com fail to resolve?",
                            WorkflowConfig(diagnostic=DiagnosticConfig(scenario="dns_failure")),
                            llm=llm, retriever=ControlledRetriever(), connection=connection)
    assert [r.action for r in result.routing] == ["investigate", "finish"]
    assert len(result.diagnostics) == 2 and len(result.knowledge) == 1
    assert result.diagnostics[1].requests[0].name == "get_dns_configuration"
    assert sessions == ["opened", "closed"]
    assert result.evidence_maps == [{"E1": "E1"}, {"E1": "E2"}]
    assert result.diagnostics[1].findings.findings[0].references == ["E1"]
    assert result.diagnostic_findings[1].findings[0].references == ["E2"]
    assert result.diagnostic_findings[1].findings[0].text == "Resolver [E2], nodeE1"
    assert result.reports[-1].evidence == result.evidence
    assert result.reports[-1].citations.valid == ["E1", "E2", "S1"]
    assert result.counters.mcp_calls == 2 and result.counters.remaining_calls == 4
    assert result.counters.llm_calls == len(llm.history) == 9
    assert result.counters.retrievals == 1
    assert result.counters.nodes == ["planning", "diagnostic", "knowledge", "synthesis",
                                     "diagnostic", "knowledge", "synthesis"]
    assert json.loads(llm.history[-3][1][1]["content"])["previous_observations"][0]["observation"] == result.evidence[0].observation
    assert json.loads(llm.history[-1][1][-1]["content"])["evidence"] == [e.model_dump() for e in result.evidence]
    assert WorkflowState.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("scenario,probe,expected", [
    ("healthy_network", ("check_tcp_port", {"host": "example.com", "port": 443}), "ok"),
    ("dns_failure", DNS, "negative"),
    ("missing_gateway", ("get_routing_table", {}), "ok"),
    ("disconnected_interface", ("get_network_interfaces", {}), "ok"),
    ("service_unavailable", ("check_tcp_port", {"host": "example.com", "port": 443}), "negative"),
])
async def test_fixtures(scenario, probe, expected):
    llm = ControlledLLM([calls(probe), DONE], [
        plan_content(), findings("E1"), knowledge_findings("S1"), supervised()])
    result = await diagnose("Check example.com", WorkflowConfig(diagnostic=DiagnosticConfig(scenario=scenario)),
                            llm=llm, retriever=ControlledRetriever())
    assert result.evidence[0].observation["status"] == expected
    assert result.evidence[0].observation["mode"] == "simulation"
    assert result.status == "complete" and result.counters.mcp_calls == 1


async def test_cli(tmp_path, monkeypatch, capsys):
    import asyncio
    from cli import main
    import agents.workflow

    original = agents.workflow.diagnose
    async def controlled(problem, config, **kwargs):
        assert config.llm.timeout == 600 and config.llm.max_tokens == 1024
        assert config.diagnostic.tool_tokens == 256
        assert config.diagnostic.allowed_tools == ("resolve_hostname",)
        llm = ControlledLLM([calls(DNS), DONE], [
            plan_content(), findings("E1"), knowledge_findings("S1"), supervised()])
        return await original(problem, config, llm=llm, retriever=ControlledRetriever(), **kwargs)

    monkeypatch.setattr(agents.workflow, "diagnose", controlled)
    path = tmp_path / "results" / "dns.json"
    args = ["diagnose", "--scenario", "dns_failure", "--trace", "--output", str(path),
            "--format", "human", "--tool-tokens", "256", "--allowed-tools", "resolve_hostname",
            "Check example.com"]
    assert await asyncio.to_thread(main, args) == 0
    out, err = capsys.readouterr()
    assert "Workflow complete" in out and "Routing decision: finish" in err
    assert WorkflowState.model_validate_json(path.read_bytes()).counters.llm_calls == 6
    assert await asyncio.to_thread(main, ["diagnose", "--mode", "live", "--scenario", "dns_failure", "test"]) == 1


async def test_cached_retrieval_and_real_mcp():
    llm = ControlledLLM([calls(DNS, ("get_dns_configuration", {})), DONE], [
        plan_content(), findings("E1", "E2"), knowledge_findings("S1"), supervised()])
    result = await diagnose("Why does example.com fail to resolve?",
                            WorkflowConfig(diagnostic=DiagnosticConfig(scenario="dns_failure")), llm=llm)
    assert result.status == "complete", result.errors
    assert any(s.chunk.source == "dns_troubleshooting.md" for s in result.sources)
    assert result.knowledge[0].retrieval.dimensions == 384
    assert result.reports[-1].sources == result.sources
    assert result.counters.mcp_calls == 2
    assert all(row.representation == "full" for row in result.reports[-1].execution.evidence_delivery)



def dns_config(**kwargs):
    return WorkflowConfig(diagnostic=DiagnosticConfig(scenario="dns_failure", **kwargs))


def one_visit(response, *, probe=DNS):
    return ControlledLLM([calls(probe), DONE], [
        plan_content(), findings("E1"), knowledge_findings("S1"), response])


@pytest.mark.parametrize("decision,reason", [
    (supervised("clarify"), "Check missing evidence"),
    (supervised("investigate", "get_dns_configuration"), "Investigation limit"),
    (supervised("investigate", "resolve_hostname", host="example.com"), "already returned"),
    (supervised("investigate", "shell"), "Unsupported"),
    (supervised("investigate", "check_tcp_port", host="example.com", port=65536), "Port"),
])
async def test_denied_follow_up(decision, reason):
    config = WorkflowConfig(diagnostic=DiagnosticConfig(scenario="dns_failure"),
                            max_investigations=1 if reason == "Investigation limit" else 2)
    result = await diagnose("Check example.com", config, llm=one_visit(decision), retriever=ControlledRetriever())
    assert result.status == "incomplete" and reason in result.termination
    assert result.counters.investigations == 1 and result.reports[-1].report.likely_diagnosis is None


async def test_live_unapproved_follow_up(monkeypatch):
    from test_agents import interface_record
    from agents.diagnostic import DiagnosticAgent

    async def controlled_call(client, name, args):
        return {**interface_record().observation, "mode": "live"}

    monkeypatch.setattr("agents.workflow.DiagnosticAgent", lambda llm: DiagnosticAgent(llm, call=controlled_call))
    response = supervised("investigate", "ping_host", host="example.com")
    llm = one_visit(response, probe=("get_network_interfaces", {}))
    result = await diagnose("Investigate connectivity on local links", WorkflowConfig(diagnostic=DiagnosticConfig(mode="live")),
                            llm=llm, retriever=ControlledRetriever())
    assert result.routing[-1].action == "clarify" and "not approved" in result.termination, result.errors
    assert len(result.evidence) == 1 and result.counters.mcp_calls == 1


async def test_budget_exhausted():
    llm = ControlledLLM([calls(DNS)], [
        plan_content(), findings("E1"), knowledge_findings("S1"),
        supervised("investigate", "get_dns_configuration")])
    result = await diagnose("Check example.com", dns_config(max_calls=1), llm=llm, retriever=ControlledRetriever())
    assert result.counters.remaining_calls == 0 and result.status == "incomplete"
    assert "MCP call budget exhausted" in result.termination
    assert len(result.evidence) == 1 and result.reports[-1].report.likely_diagnosis is None


async def test_remaining_budget_and_rejection():
    first = calls(DNS, ("get_network_interfaces", {}), ("get_routing_table", {}), ("ping_host", {"host": "example.com"}))
    second = calls(("get_dns_configuration", {}), DNS)
    llm = ControlledLLM([first, DONE, second], [
        plan_content(), findings("E1", "E2", "E3", "E4"), knowledge_findings("S1"),
        supervised("investigate", "get_dns_configuration"), findings("E1"), supervised()])
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.counters.mcp_calls == 5 and result.counters.remaining_calls == 1
    assert result.counters.rejected == 1 and result.status == "incomplete"
    assert result.reports[-1].report.likely_diagnosis is None
    assert len(result.evidence) == 5


async def test_failed_mcp_dispatch_is_counted_and_closed():
    events = []

    @asynccontextmanager
    async def connection(**kwargs):
        async with connect(**kwargs) as client:
            class FailingClient:
                list_tools = client.list_tools

                async def call_tool(self, name, args):
                    if name == "get_dns_configuration":
                        raise TimeoutError("MCP disconnected")
                    return await client.call_tool(name, args)

            events.append("opened")
            yield FailingClient()
        events.append("closed")

    llm = ControlledLLM([calls(DNS, ("get_dns_configuration", {}), DNS)], [plan_content(), findings("E1")])
    result = await diagnose("Check example.com", dns_config(), llm=llm, connection=connection)
    assert result.status == "incomplete" and len(result.evidence) == 1, result.errors
    assert result.counters.mcp_calls == 2 and result.counters.retrievals == 0
    assert events == ["opened", "closed"] and result.diagnostics[0].requests[-1].status == "failed"


@pytest.mark.parametrize("failure", ["timeout", "invalid", "no_calls", "rag", "empty", "citation", "coverage"])
async def test_failure_handoffs(failure):
    from agents.llm import LLMError
    llm = one_visit(supervised())
    retriever = ControlledRetriever(failed=failure == "rag", empty=failure == "empty")
    problem = "Check example.com"
    if failure == "timeout":
        llm.outputs[0] = LLMError("TimeoutError")
    if failure == "invalid":
        llm.outputs[0] = {}
    if failure == "no_calls":
        llm.native[0] = DONE
    if failure == "citation":
        llm.outputs[-1].confirmed_observations[0].references = ["E9"]
        llm.outputs.append(llm.outputs[-1].model_copy(deep=True))
    if failure == "coverage":
        problem = "Inspect all network interfaces"
        llm.native[0] = calls(("get_network_interfaces", {}))
    result = await diagnose(problem, dns_config(), llm=llm, retriever=retriever)
    assert result.status == ("error" if failure in ("timeout", "invalid", "no_calls") else "incomplete")
    assert result.errors and result.termination
    assert not result.reports or result.reports[-1].report.likely_diagnosis is None
    if result.status == "incomplete":
        assert result.evidence


async def test_context_overflow_preserves_raw_data():
    from test_agents import interface_record

    @asynccontextmanager
    async def connection(**kwargs):
        async with connect(**kwargs) as client:
            class LargeClient:
                list_tools = client.list_tools

                async def call_tool(self, name, args):
                    from types import SimpleNamespace
                    return SimpleNamespace(is_error=False, structured_content=interface_record(80).observation)
            yield LargeClient()

    llm = ControlledLLM([calls(("get_network_interfaces", {}))], [plan_content()])
    result = await diagnose("Inspect all interfaces", dns_config(), llm=llm, connection=connection)
    assert result.status == "incomplete" and "context" in result.termination, result.errors
    assert len(result.evidence[0].observation["data"]["interfaces"]) == 80
    assert result.counters.llm_calls == 2 and not result.reports



async def test_new_retrieval_and_source_mapping():
    from dataclasses import replace

    class ChangingRetriever(ControlledRetriever):
        def retrieve(self, query, top_k):
            result = super().retrieve(query, top_k)
            shared = result.results[0]
            changed = replace(shared, id="other" if len(self.calls) == 1 else "new", text="Different passage.")
            return replace(result, results=[shared, replace(changed, rank=2)] if len(self.calls) == 1
                           else [changed, replace(shared, rank=2)])

    retriever = ChangingRetriever()
    interpretation = knowledge_findings("S1", "S2")
    interpretation.technical_findings[0].text = "See [S1] and S2, not nodeS1."
    report = supervised()
    report.technical_interpretation[0].references = ["S3"]
    llm = ControlledLLM([calls(DNS), DONE, calls(("get_dns_configuration", {}))], [
        plan_content(), findings("E1"), knowledge_findings("S1"),
        supervised("investigate", "get_dns_configuration", retrieve=True),
        findings("E1"), interpretation, report])
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=retriever)
    assert result.status == "complete" and result.counters.retrievals == 2
    assert result.source_maps == [{"S1": "S1", "S2": "S2"}, {"S1": "S3", "S2": "S1"}]
    assert result.knowledge[-1].findings.technical_findings[0].references == ["S1", "S2"]
    claim = result.knowledge_findings[-1].technical_findings[0]
    assert claim.references == ["S3", "S1"] and claim.text == "See [S3] and S1, not nodeS1."
    assert len(result.sources) == 3 and result.reports[-1].sources == result.sources
    assert retriever.calls[0][0] != retriever.calls[1][0]
    assert WorkflowState.model_validate_json(result.model_dump_json()) == result


async def test_changed_route_and_lifetime_comparison():
    from agents.troubleshooting import differing_observations
    from test_agents import interface_record, handoffs
    diagnostic, _ = handoffs()
    a = interface_record()
    b = a.model_copy(deep=True, update={"id": "E2"})
    b.observation["data"]["interfaces"][0]["addr_info"][0]["valid_life_time"] -= 1
    b.observation["duration_ms"] += 2
    diagnostic.evidence = [a, b]
    assert not differing_observations(diagnostic)
    b.observation["data"]["interfaces"][0]["operstate"] = "DOWN"
    assert "E1 and E2" in differing_observations(diagnostic)[0]


async def test_conflict_withholds_diagnosis(monkeypatch):
    from agents.diagnostic import DiagnosticAgent
    from diagnostics.models import evidence

    responses = iter(["connected", "refused"])
    async def controlled_call(client, name, args):
        outcome = next(responses)
        return evidence(name, "simulation", "ok" if outcome == "connected" else "negative",
                        {**args, "outcome": outcome})

    monkeypatch.setattr("agents.workflow.DiagnosticAgent", lambda llm: DiagnosticAgent(llm, call=controlled_call))
    tcp = ("check_tcp_port", {"host": "example.com", "port": 443})
    llm = ControlledLLM([calls(tcp, tcp), DONE], [
        plan_content(), findings("E1", "E2"), knowledge_findings("S1"), supervised()])
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and "differ" in result.termination
    assert result.reports[-1].report.likely_diagnosis is None
    assert len(result.evidence) == 2


async def test_recovered_tool_error_preserves_history(monkeypatch):
    from agents.diagnostic import DiagnosticAgent
    from diagnostics.models import evidence
    from mcp_layer.client import call_diagnostic

    failed = False
    async def controlled_call(client, name, args):
        nonlocal failed
        if not failed:
            failed = True
            return evidence(name, "simulation", "error", error="Transient resolver error.")
        return await call_diagnostic(client, name, args)

    monkeypatch.setattr("agents.workflow.DiagnosticAgent", lambda llm: DiagnosticAgent(llm, call=controlled_call))
    request = supervised("investigate", "resolve_hostname", host="example.com")
    request.confirmed_observations = []
    request.likely_diagnosis = None
    request.confidence = "low"
    final = supervised()
    final.confirmed_observations[0].references = ["E2"]
    final.likely_diagnosis.references = ["E2", "S1"]
    llm = ControlledLLM([calls(DNS), DONE, calls(DNS)], [
        plan_content(), findings("E1"), knowledge_findings("S1"), request, findings("E1"), final])
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "complete" and not result.errors
    assert result.diagnostics[0].status == "incomplete" and "Transient resolver error" in " ".join(result.trace)
    assert [x.observation["status"] for x in result.evidence] == ["error", "negative"]
    assert result.reports[-1].report.likely_diagnosis.references == ["E2", "S1"]


async def test_invocation_limit_and_validation_retry():
    from agents.llm import LLMService, LLMError
    from agents.models import Execution, PlanContent
    from test_agents import FakeBackend
    service = LLMService(invocation_limit=2)
    raw = AIMessage(content="{}", response_metadata={"done_reason": "stop"})
    service.backend = FakeBackend([{"raw": raw, "parsed": None, "parsing_error": ValueError("bad")},
                                   {"raw": raw, "parsed": plan_content(), "parsing_error": None}])
    execution = Execution()
    messages = [{"role": "user", "content": "Check DNS"}]
    await service.structured(messages, execution, "planning", PlanContent, retries=1)
    with pytest.raises(LLMError, match="invocation limit"):
        await service.invoke(messages, execution, "extra")
    assert service.invocations == execution.llm_invocations == 2


async def test_qwen_config_and_assisted_retrieval():
    from agents.llm import LLMConfig
    config = WorkflowConfig(llm=LLMConfig(model="qwen3:4b-instruct"), strategy="assisted", top_k=1)
    llm = one_visit(supervised())
    llm.config = config.llm
    llm.model = config.llm.model
    llm.native.append(AIMessage(content="DNS failure"))
    result = await diagnose("Check example.com", config, llm=llm, retriever=ControlledRetriever())
    assert result.model == "qwen3:4b-instruct" and result.knowledge[0].search_query == "DNS failure"
    assert result.counters.llm_calls == 7


async def test_cancellation_closes_session():
    import asyncio
    events = []

    @asynccontextmanager
    async def connection(**kwargs):
        async with connect(**kwargs) as client:
            try:
                yield client
            finally:
                events.append("closed")

    started = asyncio.Event()

    class WaitingLLM(ControlledLLM):
        async def structured(self, *args, **kwargs):
            started.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(diagnose("Test", dns_config(), llm=WaitingLLM(), connection=connection))
    await asyncio.wait_for(started.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events == ["closed"]



async def test_workflow_round_budget_exhaustion():
    llm = ControlledLLM([calls(DNS)], [plan_content(), findings("E1"), knowledge_findings("S1"), supervised()])
    result = await diagnose("Check example.com", dns_config(max_rounds=1), llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and "budget reached" in result.termination
    assert result.reports[-1].report.likely_diagnosis is None
    assert result.counters.llm_calls == 5 and result.counters.mcp_calls == 1


async def test_bad_request_cannot_loop():
    llm = ControlledLLM([calls(("shell", {})), calls(("shell", {})), calls(("shell", {}))], [plan_content()])
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "error" and result.counters.rejected == 3
    assert result.counters.llm_calls == 4 and result.counters.mcp_calls == 0


async def test_no_third_visit():
    llm = ControlledLLM([calls(DNS), DONE, calls(("get_dns_configuration", {}))], [
        plan_content(), findings("E1"), knowledge_findings("S1"),
        supervised("investigate", "get_dns_configuration"), findings("E1"),
        supervised("investigate", "get_routing_table")])
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and result.counters.investigations == 2
    assert "Investigation limit" in result.termination
    assert len(result.evidence) == 2 and result.reports[-1].report.likely_diagnosis is None


async def test_graph_exception_keeps_completed_diagnostics(monkeypatch):
    from agents.knowledge import KnowledgeAgent
    events = []

    @asynccontextmanager
    async def connection(**kwargs):
        async with connect(**kwargs) as client:
            try:
                yield client
            finally:
                events.append("closed")

    async def fail(*args, **kwargs):
        raise RuntimeError("Unexpected worker exception")

    monkeypatch.setattr(KnowledgeAgent, "run", fail)
    result = await diagnose("Check example.com", dns_config(), llm=one_visit(supervised()), connection=connection)
    assert events == ["closed"] and result.status == "incomplete"
    assert "Unexpected worker exception" in result.termination and len(result.evidence) == 1


async def test_bad_supervisor_response_and_invalid_decision_label():
    llm = one_visit(supervised())
    llm.outputs[-1] = report_content()
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and result.reports[-1].report is None
    response = supervised()
    response.decision.reason = "Unverified [E12]"
    result = await diagnose("Check example.com", dns_config(), llm=one_visit(response), retriever=ControlledRetriever())
    assert result.status == "incomplete" and not result.routing[-1].valid
    assert result.reports[-1].citations.invalid == [] and "Unknown citation" in result.termination


async def test_compiled_mermaid_and_config():
    diagram = build_graph().get_graph().draw_mermaid()
    assert "synthesis" in diagram and "follow_up" in diagram and "diagnostic" in diagram
    with pytest.raises(ValueError):
        WorkflowConfig(max_investigations=3)
    with pytest.raises(ValueError):
        WorkflowConfig(top_k=6)
    with pytest.raises(ValueError):
        DiagnosticConfig(max_calls=7)


async def test_inventory_and_ipv4_routing_scope():
    from agents.references import interface_checklist
    from test_agents import interface_record
    record = interface_record(1)
    record.observation["data"]["interfaces"][0]["addr_info"].append({"family": "inet6", "local": "::1"})
    assert interface_checklist("Inspect network interfaces and IPv4 routing table.", [record]) == ["eth0 UP"]
    assert interface_checklist("Inspect interfaces and IPv4 addresses.", [record]) == ["eth0 UP 192.0.2.1"]
    assert interface_checklist("Inspect interfaces and IP addresses.", [record]) == ["eth0 UP 192.0.2.1 ::1"]


async def test_workflow_citations_limited_to_retrieved_passages():
    from agents.knowledge import passage_schema
    from test_agents import handoffs

    _, knowledge = handoffs()
    schema = passage_schema(knowledge.sources)
    for label in ("diagnostic_context", "E1", "S2"):
        with pytest.raises(ValidationError):
            schema.model_validate(knowledge_findings(label).model_dump())
    assert schema.model_validate(knowledge_findings("S1").model_dump()).technical_findings


async def test_knowledge_invalid_inline_label_stops_graph():
    llm = one_visit(supervised())
    llm.outputs[2].technical_findings[0].text = "An unsupported claim [E1]."
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and result.knowledge[0].citations.invalid == ["E1"]
    assert result.sources and result.evidence and not result.reports
    assert result.counters.nodes == ["planning", "diagnostic", "knowledge"]


async def test_incomplete_cli_returns_two_and_serializes_evidence(monkeypatch, capsys):
    import asyncio
    from cli import main
    import agents.workflow

    original = agents.workflow.diagnose

    async def controlled(problem, config, **kwargs):
        return await original(problem, config, llm=one_visit(supervised("clarify")),
                              retriever=ControlledRetriever(), **kwargs)

    monkeypatch.setattr(agents.workflow, "diagnose", controlled)
    assert await asyncio.to_thread(main, ["diagnose", "--scenario", "dns_failure", "--trace",
                                         "Check example.com"]) == 2
    captured = capsys.readouterr()
    state = WorkflowState.model_validate_json(captured.out)
    assert state.evidence[0].observation["status"] == "negative"
    assert state.reports[-1].report.likely_diagnosis is None
    assert "Routing decision: clarify" in captured.err



FOCUSED_DNS = ("Why does example.com fail to resolve? Check local DNS configuration and "
               "resolve example.com only. Do not ping.")
CONFIG = ("get_dns_configuration", {})


@pytest.mark.parametrize("tokens", [128, 256, 512, 1024])
async def test_independent_tool_budget(tokens):
    from agents.llm import LLMConfig, LLMService
    from agents.models import Execution
    from test_agents import FakeBackend

    policy = DiagnosticConfig(tool_tokens=tokens)
    service = LLMService(LLMConfig(max_tokens=128))
    service.backend = FakeBackend([DONE])
    execution = Execution()
    await service.invoke([{"role": "user", "content": "Check"}], execution, "tool round 1",
                         tools=[{"name": "probe"}], budget=policy.tool_tokens)
    assert service.backend.options[0]["options"]["num_predict"] == tokens
    assert execution.invocations[0].generation_limit == tokens
    assert service.config.max_tokens == 128 and service.config.context == 4096


async def test_context_guard_accounts_for_tool_reserve():
    from agents.context import ContextLimitError, prepare_messages
    from agents.llm import LLMConfig
    from agents.models import Execution

    def build(_):
        return [{"role": "user", "content": "x" * 6500}]

    config = LLMConfig(max_tokens=128)
    prepare_messages(config, Execution(), "check", [], "test", build, tools=[{"name": "probe"}], budget=128)
    with pytest.raises(ContextLimitError):
        prepare_messages(config, Execution(), "check", [], "test", build, tools=[{"name": "probe"}], budget=1024)
    with pytest.raises(ValueError):
        DiagnosticConfig(tool_tokens=513)


async def test_scope_restricts_discovery_and_dispatch():
    llm = ControlledLLM([calls(DNS, ("ping_host", {"host": "example.com"})), DONE],
                        [plan_content(), findings("E1"), knowledge_findings("S1"), supervised()])
    result = await diagnose(FOCUSED_DNS, dns_config(), llm=llm, retriever=ControlledRetriever())
    assert set(result.allowed_tools) == {"get_dns_configuration", "resolve_hostname"}
    assert {t["function"]["name"] for t in llm.tools} == set(result.allowed_tools)
    assert result.counters.rejected == 1 and result.counters.mcp_calls == 1
    assert result.status == "incomplete" and result.reports[-1].report.likely_diagnosis is None
    assert "get_dns_configuration" in llm.history[0][1][0]["content"]


async def test_scope_cannot_expand_or_guess():
    from agents.policy import named_checks, outside_scope, restrict
    with pytest.raises(ValueError):
        restrict("Only check DNS", DiagnosticConfig())
    with pytest.raises(ValueError):
        restrict(FOCUSED_DNS, DiagnosticConfig(allowed_tools=("ping_host",)))
    with pytest.raises(ValueError):
        DiagnosticConfig(allowed_tools=("shell",))
    allowed = restrict("Check example.com. Do not ping.", DiagnosticConfig())
    assert "ping_host" not in allowed.allowed_tools and len(allowed.allowed_tools) == 5
    question = "Inspect the routing table. Do not inspect network interfaces or ping."
    assert named_checks(question) == {"get_routing_table"}
    assert not {"get_network_interfaces", "ping_host"} & set(restrict(question, DiagnosticConfig()).allowed_tools)
    assert outside_scope("Check the interface status of eth0", ("get_routing_table",))


async def test_action_specific_schema_and_python_validation():
    from jsonschema import Draft202012Validator
    from agents.policy import validate_decision
    schema = SupervisedReport.for_tools(("get_dns_configuration",)).model_json_schema()
    check = Draft202012Validator(schema)
    for decision in (supervised("investigate"), supervised("investigate", "shell"),
                     supervised("finish", "get_dns_configuration")):
        assert not check.is_valid(decision.model_dump())
    assert check.is_valid(supervised("finish").model_dump())
    assert check.is_valid(supervised("clarify").model_dump())
    with pytest.raises(ValueError, match="operator information"):
        validate_decision(SupervisorDecision(action="clarify", reason="More data needed"), set())
    with pytest.raises(ValueError, match="Missing follow-up"):
        validate_decision(SupervisorDecision(action="investigate", reason="Missing evidence"), set())
    assert not Draft202012Validator(SupervisedReport.for_tools(()).model_json_schema()).is_valid(
        supervised("investigate", "get_dns_configuration").model_dump())


async def test_native_follow_up_argument_shapes():
    from jsonschema import Draft202012Validator
    from config import TOOLS

    schema = SupervisedReport.for_tools(TOOLS).model_json_schema()
    check = Draft202012Validator(schema)
    for name, arguments in (("get_dns_configuration", {}), ("resolve_hostname", {"host": "example.com"}),
                            ("check_tcp_port", {"host": "example.com", "port": 443})):
        proposal = supervised("investigate", name, **arguments).model_dump(exclude_none=True)
        assert check.is_valid(proposal)
        for field in arguments:
            missing = {key: value for key, value in proposal["decision"].items() if key != field}
            assert not check.is_valid({**proposal, "decision": missing})
        proposal["decision"]["port"] = 65536
        assert not check.is_valid(proposal)


async def test_completed_scoped_lookup_is_not_offered_again():
    from agents.policy import candidates

    config = dns_config(allowed_tools=("resolve_hostname", "get_dns_configuration"))
    result = await diagnose("Check example.com. Do not ping.", config,
                            llm=one_visit(supervised()), retriever=ControlledRetriever())
    assert candidates(result, config.diagnostic) == ("get_dns_configuration",)
    multi = result.model_copy(update={"problem": "Compare example.com and example.org"})
    assert "resolve_hostname" in candidates(multi, config.diagnostic)


async def test_correction_retains_both_proposals():
    llm = one_visit(supervised("investigate"))
    llm.outputs.append(supervised())
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "complete" and result.counters.llm_calls == 7
    assert [r.action for r in result.routing] == ["clarify", "finish"]
    assert result.reports[0].decision.tool is None and result.reports[1].decision.action == "finish"
    assert "Missing follow-up tool" in llm.history[-1][1][-1]["content"]
    assert result.counters.mcp_calls == 1 and result.counters.investigations == 1


async def test_invalid_follow_up_preserves_qualified_report():
    response = supervised("investigate", "get_network_interfaces")
    response.next_steps = ["Check network interfaces", "get_network_interfaces", "Review resolver settings"]
    response.confirmed_observations[0].text = "No nameservers configured."
    response.confirmed_observations.append(response.confirmed_observations[0].model_copy(
        update={"text": "Lookup timed out.", "references": ["E2"]}))
    response.likely_diagnosis.text = "Missing resolver configuration could explain the lookup timeout."
    response.likely_diagnosis.references = ["E1", "E2", "S1"]
    llm = ControlledLLM([calls(CONFIG, DNS), DONE],
                        [plan_content(), findings("E1", "E2"), knowledge_findings("S1"), response])
    result = await diagnose(FOCUSED_DNS, dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "complete" and result.warnings and not result.routing[-1].valid
    assert result.counters.mcp_calls == 2 and result.counters.llm_calls == 6
    assert result.reports[-1].report.likely_diagnosis == response.likely_diagnosis
    assert result.reports[-1].decision.tool == "get_network_interfaces"
    assert result.reports[-1].validation_status == "complete"
    assert result.reports[-1].original_report.likely_diagnosis == response.likely_diagnosis
    assert result.reports[-1].original_report.next_steps == response.next_steps
    assert result.reports[-1].report.next_steps == ["Review resolver settings"]
    assert WorkflowState.model_validate_json(result.model_dump_json()) == result


async def test_missing_requested_evidence_blocks_finish():
    result = await diagnose(FOCUSED_DNS, dns_config(), llm=one_visit(supervised()), retriever=ControlledRetriever())
    assert result.status == "incomplete" and "Missing requested checks" in result.termination
    assert result.reports[-1].report.likely_diagnosis is None
    assert result.reports[-1].original_report.likely_diagnosis is not None


async def test_refusal_search_and_high_confidence_guard():
    tcp = ("check_tcp_port", {"host": "example.com", "port": 443})
    response = supervised()
    response.confidence = "high"
    llm = one_visit(response, probe=tcp)
    llm.outputs.append(response.model_copy(deep=True))
    result = await diagnose("Why is TCP port 443 unavailable for example.com?",
                            WorkflowConfig(diagnostic=DiagnosticConfig(scenario="service_unavailable")),
                            llm=llm, retriever=ControlledRetriever())
    assert "TCP connection refused on port 443" in result.knowledge[0].search_query
    assert result.status == "incomplete" and result.reports[-1].report.likely_diagnosis is None
    assert result.reports[-1].original_report.confidence == "high"
    assert "rejecting device" in result.termination


async def test_invalid_native_decision_preserves_report_for_independent_validation():
    from agents.llm import LLMService, LLMValidationError
    from agents.models import Execution
    from test_agents import FakeBackend

    # The initial Gemma run returned finish without a reason. Exercise the
    # real structured parsing boundary without an inference server.
    response = supervised()
    response.confirmed_observations[0].text = "No nameservers configured."
    response.confirmed_observations.append(response.confirmed_observations[0].model_copy(
        update={"text": "Lookup timed out.", "references": ["E2"]}))
    response.likely_diagnosis.text = "Missing nameservers could explain the timeout."
    response.likely_diagnosis.references = ["E1", "E2", "S1"]
    payload = response.model_dump()
    payload["decision"] = {"action": "finish", "tool": None}
    service = LLMService()
    service.backend = FakeBackend([{"raw": AIMessage(content=json.dumps(payload)), "parsed": None,
                                    "parsing_error": ValueError("Missing reason")}])
    execution = Execution()
    with pytest.raises(LLMValidationError) as failure:
        await service.structured([{"role": "user", "content": "Check"}], execution,
                                 "synthesis", SupervisedReport.for_tools(()))
    assert execution.invocations[0].proposed_decision == payload["decision"]
    assert failure.value.partial_report.likely_diagnosis == response.likely_diagnosis
    llm = ControlledLLM([calls(CONFIG, DNS), DONE],
                        [plan_content(), findings("E1", "E2"), knowledge_findings("S1"), failure.value])
    result = await diagnose(FOCUSED_DNS, dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "complete" and result.warnings and not result.routing[-1].valid
    assert result.reports[-1].decision_error and result.reports[-1].validation_status == "complete"
    assert result.reports[-1].report.likely_diagnosis == response.likely_diagnosis
    assert result.counters.llm_calls == 6


async def test_unrelated_refusal_limiter_is_not_a_dns_finding():
    response = supervised()
    response.limitations = ["A TCP refusal does not identify the rejecting device."]
    llm = one_visit(response)
    llm.outputs.append(response.model_copy(deep=True))
    result = await diagnose("Check example.com", dns_config(), llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and "unrelated" in result.termination
    assert result.reports[-1].original_report.likely_diagnosis
    assert result.reports[-1].report.likely_diagnosis is None
    for phase, messages in llm.history:
        if phase in ("synthesis", "knowledge interpretation"):
            assert "TCP refusal" not in messages[0]["content"]
            assert "NXDOMAIN" in messages[0]["content"]


async def test_dns_timeout_cannot_rule_out_firewall_with_low_confidence():
    response = supervised()
    response.confidence = "low"
    response.technical_interpretation[0].text = (
        "A timeout during lookup and no DNS configuration suggest that the name-resolution path "
        "is broken at the client level, not due to network reachability or firewall issues.")
    llm = ControlledLLM([calls(DNS, CONFIG), DONE],
                        [plan_content(), findings("E1", "E2"), knowledge_findings("S1"), response])
    llm.outputs.append(response.model_copy(deep=True))
    result = await diagnose(FOCUSED_DNS, dns_config(), llm=llm, retriever=ControlledRetriever())
    assert "network or firewall causes" in result.termination
    assert result.status == "incomplete" and result.reports[-1].report.likely_diagnosis is None
    assert result.reports[-1].original_report.likely_diagnosis == response.likely_diagnosis
    assert result.counters.llm_calls == 7


@pytest.mark.parametrize("scenario,probe,diagnosis,warning", [
    ("service_unavailable", ("check_tcp_port", {"host": "example.com", "port": 443}),
     "The HTTPS service on the resolved host (192.0.2.25) is actively refusing connections on port 443.",
     "which device"),
    ("missing_gateway", ("get_routing_table", {}),
     "The routing table is missing a default route, which is necessary for external network reachability.",
     "more specific routes"),
])
async def test_overconfident_attribution_even_with_valid_references(scenario, probe, diagnosis, warning):
    response = supervised()
    response.likely_diagnosis.text = diagnosis
    llm = one_visit(response, probe=probe)
    llm.outputs.append(response.model_copy(deep=True))
    result = await diagnose("Investigate the reported problem",
                            WorkflowConfig(diagnostic=DiagnosticConfig(scenario=scenario)),
                            llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and warning in result.termination
    assert result.reports[-1].original_report.likely_diagnosis.text == diagnosis
    assert result.reports[-1].report.likely_diagnosis is None
    assert not result.reports[-1].citations.invalid


async def test_gateway_overclaim_in_limitations():
    from agents.troubleshooting import attribution_errors
    response = supervised()
    response.limitations = ["The observed routing table does not show a default route (0.0.0.0/0), "
                            "which is necessary for external network reachability."]
    response.likely_diagnosis = None
    llm = one_visit(response, probe=("get_routing_table", {}))
    llm.outputs.append(response.model_copy(deep=True))
    result = await diagnose("Inspect only the routing table",
                            WorkflowConfig(diagnostic=DiagnosticConfig(scenario="missing_gateway")),
                            llm=llm,
                            retriever=ControlledRetriever())
    assert result.status == "incomplete" and "more specific routes" in result.termination
    response.limitations = ["A more specific route could still reach a particular destination."]
    assert not attribution_errors(response, result.evidence)

