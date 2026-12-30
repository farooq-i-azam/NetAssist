"""Deterministic controlled LLM tests; real MCP and MiniLM boundaries where stated."""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import BaseModel, ValidationError

from agents.diagnostic import DiagnosticAgent
from agents.knowledge import KnowledgeAgent
from agents.llm import LLMConfig, LLMService, LLMError, LLMValidationError
from agents.models import (
    Claim, DiagnosticConfig, DiagnosticFindings, DiagnosticResult, EvidenceRecord,
    Execution, Invocation, KnowledgeFindings, KnowledgeResult, PlanContent, ReportContent, SourceRecord,
)
from agents.troubleshooting import TroubleshootingAgent
from config import LiveConfig
from diagnostics.models import evidence
from mcp_layer.client import connect
from rag.models import RAGError, RetrievalResult, RetrievedChunk

pytestmark = pytest.mark.asyncio(loop_factories=["uvloop"])


class ControlledLLM:
    """Test-only structured/native messages with an explicit response queue."""
    model = "gemma4:e4b"
    config = LLMConfig()

    def __init__(self, native=(), structured=()):
        self.native = list(native)
        self.outputs = list(structured)
        self.history = []

    def _record(self, messages, execution, phase):
        self.history.append((phase, messages))
        execution.llm_invocations += 1
        execution.invocations.append(Invocation(phase=phase, model=self.model, seconds=0.0))

    async def invoke(self, messages, execution, phase, *, tools=None, budget=None):
        self._record(list(messages), execution, phase)
        self.tools = tools
        response = self.native.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def structured(self, messages, execution, phase, schema, *, retries=0):
        self._record(list(messages), execution, phase)
        response = self.outputs.pop(0)
        if isinstance(response, Exception):
            raise response
        # Simulate the JSON boundary when a workflow narrows the output schema.
        if isinstance(response, KnowledgeFindings) and schema is not KnowledgeFindings:
            response = response.model_dump()
        if isinstance(response, BaseModel) and not isinstance(response, schema):
            response = response.model_dump()
        return schema.model_validate(response)


def calls(*requests):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": arguments, "id": f"call-{i}", "type": "tool_call"}
        for i, (name, arguments) in enumerate(requests)
    ])


def findings(*refs):
    return DiagnosticFindings(findings=[Claim(text="Observed outcome.", references=list(refs))],
                              unresolved=["Other paths unchecked"], next_steps=["Inspect configuration"])


def knowledge_findings(*refs):
    return KnowledgeFindings(technical_findings=[Claim(text="Technical principle.", references=list(refs))],
                             possible_explanations=[], alternatives=[], follow_up=["Inspect resolver"],
                             limitations=["No live measurement"])


def plan_content():
    return PlanContent(problem_description="Reported DNS problem", hypotheses=["Resolver problem"],
                       diagnostic_objectives=["Check hostname resolution"], knowledge_objectives=["DNS response codes"],
                       clarifications=["Which host?"], limitations=["No observations yet"])


def report_content(evidence_ref="E1", source_ref="S1", *, likely=True, confidence="moderate"):
    return ReportContent(problem_summary="Reported problem",
                         confirmed_observations=[Claim(text="Observed error", references=[evidence_ref])] if evidence_ref else [],
                         technical_interpretation=[Claim(text="Technical principle", references=[source_ref])] if source_ref else [],
                         likely_diagnosis=Claim(text="Possible DNS issue", references=[evidence_ref, source_ref]) if likely else None,
                         alternatives=[], next_steps=["Check resolver configuration"],
                         additional_information=["Check additional evidence"], limitations=["Limited observations"],
                         confidence=confidence)


def handoffs(mode="simulation", *, empty=False):
    record = EvidenceRecord(id="E1", observation=evidence(
        "resolve_hostname", mode, "negative", {"outcome": "timeout", "host": "example.com"},
    ))
    diagnostic = DiagnosticResult(model="gemma4:e4b", status="complete", objective="DNS issue",
                                  mode=mode, scenario="dns_failure" if mode == "simulation" else None,
                                  evidence=[] if empty else [record])
    chunk = RetrievedChunk(1, "dns:001:test", "dns_troubleshooting.md", "DNS", "Timeout",
                           "A timeout indicates no answer within the time limit.", 0.2)
    retrieval = RetrievalResult("DNS timeout", 384, [] if empty else [chunk], 0.01, 0.01, 0.02)
    knowledge = KnowledgeResult(model="gemma4:e4b", status="complete", question="DNS issue",
                                strategy="direct", search_query=retrieval.query, retrieval=retrieval,
                                sources=[] if empty else [SourceRecord(id="S1", chunk=chunk)])
    return diagnostic, knowledge


@pytest.mark.parametrize("scenario,tool,args,status", [
    ("healthy_network", "check_tcp_port", {"host": "example.com", "port": 443}, "ok"),
    ("dns_failure", "resolve_hostname", {"host": "example.com"}, "negative"),
    ("missing_gateway", "get_routing_table", {}, "ok"),
    ("disconnected_interface", "get_network_interfaces", {}, "ok"),
    ("service_unavailable", "check_tcp_port", {"host": "example.com", "port": 443}, "negative"),
])
async def test_real_mcp_discovery_and_simulation(scenario, tool, args, status):
    llm = ControlledLLM([calls((tool, args)), AIMessage(content="Done")], [findings("E1")])
    result = await DiagnosticAgent(llm).run("Investigate", DiagnosticConfig(scenario=scenario))
    assert result.status == "complete"
    assert len(llm.tools) == 6
    assert llm.tools[0]["function"]["parameters"]["type"] == "object"
    assert result.evidence[0].observation["status"] == status
    assert result.evidence[0].observation["mode"] == "simulation"
    tool_message = llm.history[1][1][-1]
    assert isinstance(tool_message, ToolMessage) and tool_message.tool_call_id == "call-0"
    assert result.attempted_calls == result.successful_calls == 1
    assert result.execution.llm_invocations == 3
    assert DiagnosticResult.model_validate_json(result.model_dump_json()) == result


async def test_multiple_tool_calls_and_budgets():
    llm = ControlledLLM([calls(("resolve_hostname", {"host": "example.com"}),
                               ("get_dns_configuration", {}),
                               ("get_routing_table", {}))], [findings("E1", "E2")])
    result = await DiagnosticAgent(llm).run("Diagnose", DiagnosticConfig(scenario="dns_failure", max_calls=2))
    assert result.status == "incomplete"
    assert result.attempted_calls == 2 and len(result.evidence) == 2
    assert result.requests[-1].status == "skipped"
    assert result.execution.llm_invocations == 2


async def test_invalid_tool_requests_rejected_and_invalid_reference_flagged():
    llm = ControlledLLM([calls(("shell", {}), ("check_tcp_port", {"host": "example.com", "port": 0}),
                               ("get_dns_configuration", {"approve_target": "example.com"}),
                               ("get_dns_configuration", {})), AIMessage(content="Done")], [findings("E99")])
    result = await DiagnosticAgent(llm).run("Diagnose")
    assert result.status == "incomplete"
    assert [item.status for item in result.requests] == ["rejected"] * 3 + ["returned"]
    assert result.attempted_calls == 1
    assert result.citations.invalid == ["E99"]


async def test_live_configuration_and_server_authorization():
    forwarded = []

    def connection(**kwargs):
        forwarded.append(kwargs)
        return connect(**kwargs)

    llm = ControlledLLM([calls(("resolve_hostname", {"host": "127.0.0.2"}),
                               ("resolve_hostname", {"host": "192.0.2.55"})), AIMessage(content="Done")],
                        [findings("E1")])
    config = DiagnosticConfig(mode="live", live=LiveConfig(frozenset({"127.0.0.2"}), 1))
    result = await DiagnosticAgent(llm, connection=connection).run("Resolve approved literal", config)
    assert forwarded == [{"mode": "live", "scenario": None, "live": config.live}]
    assert result.status == "incomplete" and result.successful_calls == 1
    assert result.evidence[0].observation["status"] == "ok"
    assert result.evidence[1].observation["status"] == "error"
    assert "not approved" in result.evidence[1].observation["error"]
    assert result.requests[1].error and result.approved_targets == ["127.0.0.2"]


async def test_no_tools_and_communication_failure():
    no_calls = await DiagnosticAgent(ControlledLLM([AIMessage(content="Done")])).run("Check")
    assert no_calls.status == "incomplete" and not no_calls.evidence

    async def broken(*args):
        raise OSError("test transport failure")

    llm = ControlledLLM([calls(("get_dns_configuration", {})), AIMessage(content="Done")])
    result = await DiagnosticAgent(llm, call=broken).run("Check")
    assert result.requests[0].status == "failed" and result.attempted_calls == 1
    assert "transport failure" in " ".join(result.errors)


async def test_round_budget_and_malformed_native_call():
    malformed = AIMessage(content="", invalid_tool_calls=[
        {"name": "ping_host", "args": "{", "id": "bad", "error": "invalid JSON", "type": "invalid_tool_call"}
    ])
    llm = ControlledLLM([malformed, calls(("get_dns_configuration", {}))], [findings("E1")])
    result = await DiagnosticAgent(llm).run("Check DNS", DiagnosticConfig(max_rounds=2))
    assert result.status == "incomplete" and result.requests[0].status == "rejected"
    assert result.execution.llm_invocations == 3


class ControlledRetriever:
    def __init__(self, *, empty=False, failed=False):
        self.calls = []
        self.empty = empty
        self.failed = failed

    def retrieve(self, query, top_k):
        self.calls.append((query, top_k))
        if self.failed:
            raise RAGError("test retrieval failure")
        _, knowledge = handoffs(empty=self.empty)
        retrieval = knowledge.retrieval
        return RetrievalResult(query, retrieval.dimensions, retrieval.results, 0.01, 0.01, 0.02)


async def test_knowledge_direct_context_and_metadata():
    diagnostic, _ = handoffs()
    retriever = ControlledRetriever()
    llm = ControlledLLM(structured=[knowledge_findings("S1")])
    result = await KnowledgeAgent(llm, retriever=retriever).run("DNS timeout", diagnostic)
    assert result.status == "complete" and retriever.calls == [("DNS timeout", 3)]
    assert result.sources[0].chunk.id == "dns:001:test"
    assert result.sources[0].chunk.cosine_distance == 0.2
    assert "E1" in result.diagnostic_context and "simulation" in result.diagnostic_context
    assert result.citations.valid == ["S1"]
    assert result.execution.llm_invocations == 1
    assert KnowledgeResult.model_validate_json(result.model_dump_json()) == result


async def test_knowledge_assisted_and_explicit_fallback():
    retriever = ControlledRetriever()
    llm = ControlledLLM([AIMessage(content="IPv4 default route and gateway")], [knowledge_findings("S1")])
    assisted = await KnowledgeAgent(llm, retriever=retriever).run("Local works", strategy="assisted")
    assert assisted.search_query == "IPv4 default route and gateway"
    assert assisted.execution.llm_invocations == 2
    llm = ControlledLLM([AIMessage(content="")], [knowledge_findings("S9")])
    fallback = await KnowledgeAgent(llm, retriever=retriever).run("DNS timeout", strategy="assisted")
    assert fallback.fallback and fallback.search_query == "DNS timeout"
    assert fallback.citations.invalid == ["S9"] and fallback.status == "incomplete"


@pytest.mark.parametrize("empty,failed", [(True, False), (False, True)])
async def test_missing_retrieval_or_error(empty, failed):
    result = await KnowledgeAgent(ControlledLLM(), retriever=ControlledRetriever(empty=empty, failed=failed)).run("DNS")
    assert result.status == "error" and not result.sources and result.execution.llm_invocations == 0


async def test_invalid_requests_and_unreferenced_claim():
    with pytest.raises(ValueError):
        await KnowledgeAgent(ControlledLLM()).run(" ", top_k=3)
    with pytest.raises(ValueError):
        await KnowledgeAgent(ControlledLLM()).run("DNS", top_k=6)
    # Deliberately bypass the schema in this controlled double to exercise
    # the independent reference checker as defense in depth.
    invalid_claim = Claim.model_construct(text="Uncited claim", references=[])
    invalid = knowledge_findings("S1")
    invalid.technical_findings = [invalid_claim]
    result = await KnowledgeAgent(ControlledLLM(structured=[invalid]),
                                  retriever=ControlledRetriever()).run("DNS")
    assert result.status == "incomplete" and result.citations.unsupported


async def test_actual_rag_retrieval_controlled_llm():
    """Genuine existing MiniLM and Chroma index; model interpretation is controlled."""
    from rag.embeddings import cached_snapshot
    from rag.models import INDEX_PATH
    try:
        cached_snapshot()
    except RAGError:
        pytest.skip("Exact local MiniLM model absent")
    if not (INDEX_PATH / "chroma.sqlite3").exists():
        pytest.skip("Existing knowledge index absent")
    agent = KnowledgeAgent(ControlledLLM(structured=[knowledge_findings("S1")]))
    result = await agent.run("How do DNS timeout and NXDOMAIN differ?")
    assert result.status == "complete" and result.retrieval.dimensions == 384
    assert any(row.chunk.source == "dns_troubleshooting.md" for row in result.sources)


async def test_planning_and_synthesis_with_manual_handoffs():
    diagnostic, knowledge = handoffs()
    llm = ControlledLLM(structured=[plan_content(), report_content()])
    agent = TroubleshootingAgent(llm)
    plan = await agent.plan("DNS problem")
    assert plan.status == "complete" and plan.plan.diagnostic_objectives
    report = await agent.synthesize("DNS problem", diagnostic, knowledge, plan)
    assert report.status == "complete" and report.mode == "simulation"
    assert report.citations.valid == ["E1", "S1"]
    assert report.evidence == diagnostic.evidence and report.sources == knowledge.sources
    assert '"mode":"simulation"' in llm.history[-1][1][-1]["content"]


async def test_live_mode_invalid_evidence_and_source_references():
    diagnostic, knowledge = handoffs("live")
    agent = TroubleshootingAgent(ControlledLLM(structured=[report_content("E9", "S9")]))
    report = await agent.synthesize("Live DNS", diagnostic, knowledge)
    assert report.mode == "live" and report.scenario is None
    assert report.status == "incomplete" and report.citations.invalid == ["E9", "S9"]


async def test_missing_or_conflicting_observations_require_uncertainty():
    diagnostic, knowledge = handoffs(empty=True)
    llm = ControlledLLM(structured=[report_content(None, None, likely=False, confidence="low")])
    report = await TroubleshootingAgent(llm).synthesize("Unknown", diagnostic, knowledge)
    assert report.status == "incomplete" and report.report.likely_diagnosis is None
    diagnostic, knowledge = handoffs()
    diagnostic.evidence.append(EvidenceRecord(
        id="E2", observation=evidence("resolve_hostname", "simulation", "ok",
                                      {"outcome": "resolved", "host": "example.com"})))
    llm = ControlledLLM(structured=[report_content()])
    report = await TroubleshootingAgent(llm).synthesize("Conflicting", diagnostic, knowledge)
    assert report.status == "incomplete"
    assert "differ for the same check" in " ".join(report.errors)
    assert "low confidence" in " ".join(report.errors)


async def test_handoff_validation_blocks_mixed_mode_and_source_mapping():
    diagnostic, knowledge = handoffs()
    raw = json.loads(diagnostic.model_dump_json())
    raw["evidence"][0]["observation"]["mode"] = "live"
    with pytest.raises(ValidationError):
        DiagnosticResult.model_validate_json(json.dumps(raw))
    raw = json.loads(knowledge.model_dump_json())
    raw["sources"][0]["id"] = "S99"
    with pytest.raises(ValidationError):
        KnowledgeResult.model_validate_json(json.dumps(raw))


class FakeBackend:
    """Controlled LangChain runnable: exercise real service logic without HTTP."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.options = []

    def bind(self, **kwargs):
        self.options.append(kwargs)
        return self

    def bind_tools(self, tools, **kwargs):
        self.options.append(kwargs)
        return self

    def with_structured_output(self, schema, **kwargs):
        self.options.append(kwargs)
        return self

    async def ainvoke(self, messages, **kwargs):
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


async def test_common_llm_options_metadata_and_validation_retry():
    service = LLMService()
    assert service.backend.reasoning is False
    assert service.backend.num_gpu == 0 and service.backend.num_ctx == 4096
    assert service.backend.num_predict == 1024
    raw = AIMessage(content="ready", response_metadata={"prompt_eval_count": 20, "eval_count": 10,
                                                        "load_duration": 1000000, "eval_duration": 2000000000,
                                                        "done_reason": "stop"})
    service.backend = FakeBackend([raw,
                                   {"raw": raw, "parsed": None, "parsing_error": ValueError("bad")},
                                   {"raw": raw, "parsed": plan_content(), "parsing_error": None}])
    execution = Execution()
    await service.invoke([{"role": "user", "content": "test"}], execution, "query", budget=96)
    assert service.backend.options[0]["options"]["num_predict"] == 96
    assert service.backend.options[0]["options"]["num_gpu"] == 0
    assert execution.invocations[0].generation_rate == 5
    plan = await service.structured([{"role": "user", "content": "plan"}], execution,
                                    "plan", PlanContent, retries=1)
    assert plan == plan_content()
    assert execution.llm_invocations == 3 and execution.invocations[1].error
    assert [call.generation_limit for call in execution.invocations] == [96, 1024, 1024]


async def test_generation_limit_and_bounded_validation_failure():
    service = LLMService()
    raw = AIMessage(content="", response_metadata={"done_reason": "length"})
    service.backend = FakeBackend([{"raw": raw, "parsed": None, "parsing_error": None}] * 2)
    execution = Execution()
    with pytest.raises(LLMValidationError):
        await service.structured([{"role": "user", "content": "plan"}], execution,
                                 "plan", PlanContent, retries=1)
    assert execution.llm_invocations == 2


async def test_context_guard_and_local_configuration():
    with pytest.raises(ValueError):
        LLMConfig(url="https://external.example")
    with pytest.raises(ValueError):
        DiagnosticConfig(max_calls=7)
    service = LLMService()
    execution = Execution()
    with pytest.raises(LLMError, match="context size"):
        await service.invoke([{"role": "user", "content": "x"*9000}], execution, "query")
    assert execution.llm_invocations == 0



async def test_cli_json_export_and_handoff_validation(tmp_path, monkeypatch):
    from cli import main
    import agents.cli as agent_cli

    diagnostic, _ = handoffs()
    budgets = []

    async def controlled_run(args):
        budgets.append(args.max_tokens)
        return diagnostic

    monkeypatch.setattr(agent_cli, "run", controlled_run)
    path = tmp_path / "diagnostic.json"
    assert await asyncio.to_thread(main, ["agent", "diagnostic", "Check", "--output", str(path)]) == 0
    assert DiagnosticResult.model_validate_json(path.read_text()) == diagnostic
    assert await asyncio.to_thread(main, ["agent", "knowledge", "Check", "--max-tokens", "384"]) == 0
    assert budgets == [1024, 384]


async def test_independent_prepared_conflicting_input(tmp_path):
    from agents.demo_inputs import prepare

    await prepare("contradictory", ControlledRetriever(), tmp_path)
    diagnostic = DiagnosticResult.model_validate_json((tmp_path / "contradictory-diagnostic.json").read_text())
    knowledge = KnowledgeResult.model_validate_json((tmp_path / "contradictory-knowledge.json").read_text())
    assert diagnostic.origin == knowledge.origin == "instructor_prepared"
    assert diagnostic.execution.llm_invocations == knowledge.execution.llm_invocations == 0
    assert diagnostic.evidence[0].observation["data"]["outcome"] == "refused"
    assert diagnostic.evidence[1].observation["data"]["outcome"] == "connected"



async def test_inference_timeout_and_invalid_budget():
    class SlowBackend(FakeBackend):
        async def ainvoke(self, messages, **kwargs):
            await asyncio.sleep(3)

    service = LLMService(LLMConfig(timeout=1))
    service.backend = SlowBackend([])
    execution = Execution()
    with pytest.raises(ValueError, match="positive integer"):
        await service.invoke([{"role": "user", "content": "test"}], execution, "query", budget=-1)
    with pytest.raises(LLMError, match="TimeoutError"):
        await service.invoke([{"role": "user", "content": "test"}], execution, "query")
    assert execution.llm_invocations == 1
    assert execution.invocations[0].error == "TimeoutError"


# Stage 4A. These synthetic rows exercise the message boundary without
# borrowing a user's live addresses or sending prompts to a model.
def interface_record(count=3):
    rows = []
    for index in range(count):
        name = f"eth{index}"
        rows.append({
            "ifname": name, "ifindex": index + 1, "operstate": "UP",
            "flags": ["UP", "LOWER_UP"], "mtu": 1500, "qdisc": "fq_codel",
            "link_type": "ether", "address": "02:00:00:00:00:01",
            "broadcast": "ff:ff:ff:ff:ff:ff", "group": "default", "txqlen": 1000,
            "addr_info": [{"family": "inet", "local": f"192.0.2.{index + 1}", "prefixlen": 24,
                           "valid_life_time": 4294967295, "preferred_life_time": 4294967295}],
        })
    return EvidenceRecord(id="E1", observation=evidence("get_network_interfaces", "simulation", "ok",
                                                        {"interfaces": rows}))


async def test_full_evidence_in_tool_round_and_summary():
    from agents.context import compact, evidence_view

    record = interface_record(4)
    raw = record.model_dump(mode="json")
    assert len(compact(raw).encode()) > 1000
    assert json.loads(compact(evidence_view([record]))) == [raw]

    async def controlled_call(client, name, args):
        return record.observation

    claims = [Claim(text=f"eth{i} UP 192.0.2.{i+1} MTU 1500 qdisc fq_codel", references=["E1"])
              for i in range(4)]
    summary = DiagnosticFindings(findings=claims, unresolved=[], next_steps=[])
    llm = ControlledLLM([calls(("get_network_interfaces", {})), AIMessage(content="DONE")], [summary])
    result = await DiagnosticAgent(llm, call=controlled_call).run(
        "Inspect all interfaces, operational states, IP addresses, MTU and queue disciplines."
    )
    assert result.status == "complete" and not result.interface_coverage.missing
    assert json.loads(llm.history[1][1][-1].content)["observation"] == raw
    assert json.loads(llm.history[2][1][-1]["content"])["evidence"] == [raw]
    assert result.evidence == [record]
    assert [row.representation for row in result.execution.evidence_delivery] == ["full", "full"]
    assert [row.generation_limit for row in result.execution.evidence_delivery] == [512, 1024]
    assert all(row.model_bytes == row.original_bytes for row in result.execution.evidence_delivery)


async def test_missing_interface_or_field_is_incomplete_despite_valid_e1():
    record = interface_record()
    async def controlled_call(client, name, args):
        return record.observation

    summary = DiagnosticFindings(findings=[
        Claim(text="eth0 UP 192.0.2.1 MTU 1500 qdisc fq_codel", references=["E1"]),
        Claim(text="eth1 UP 192.0.2.2 MTU 1500", references=["E1"]),
    ], unresolved=[], next_steps=[])
    llm = ControlledLLM([calls(("get_network_interfaces", {})), AIMessage(content="DONE")], [summary])
    result = await DiagnosticAgent(llm, call=controlled_call).run(
        "Inspect all interfaces and report their IP addresses, MTU and queue disciplines."
    )
    assert result.citations.valid == ["E1"] and result.status == "incomplete"
    assert result.interface_coverage.missing == {"eth1": ["qdisc"], "eth2": ["interface"]}
    assert result.evidence == [record]


async def test_named_interface_scope_and_citation_matching():
    from agents.references import interface_coverage

    record = interface_record(11)
    claim = Claim(text="Interface eth10: UP, MTU:1500", references=["E1"])
    coverage = interface_coverage("Inspect eth1 MTU", [record], [claim])
    assert coverage.expected == ["eth1"] and coverage.missing == {"eth1": ["interface"]}
    assert not interface_coverage("Inspect eth10 MTU", [record], [claim]).missing
    claim.references = ["E2"]
    assert interface_coverage("Inspect eth10 MTU", [record], [claim]).missing


async def test_compaction_preserves_rows_and_requested_fields():
    from agents.context import compact, prepare_messages

    record = interface_record(20)
    raw = record.model_dump(mode="json")
    execution = Execution()
    messages = prepare_messages(
        LLMConfig(), execution, "summary", [record], "Inspect all interfaces and IP addresses, MTU and qdisc",
        lambda view: [{"role": "user", "content": compact(view)}], schema=DiagnosticFindings,
    )
    delivery = execution.evidence_delivery[0]
    assert delivery.representation == "compacted" and delivery.omitted_fields
    assert delivery.full_estimate + delivery.generation_limit >= delivery.context_limit
    assert delivery.estimated_prompt_tokens + delivery.generation_limit < delivery.context_limit
    assert record.model_dump(mode="json") == raw
    rows = json.loads(messages[0]["content"])[0]["observation"]["data"]["interfaces"]
    original = raw["observation"]["data"]["interfaces"]
    assert len(rows) == len(original)
    for row, expected in zip(rows, original):
        for field in ("ifname", "flags", "operstate", "mtu", "qdisc", "address"):
            assert row[field] == expected[field]
        assert row["addr_info"][0]["local"] == expected["addr_info"][0]["local"]


async def test_compaction_all_six_tools_and_objective_specific_metadata():
    from agents.context import compact_evidence

    records = [interface_record()]
    for tool, data in [
        ("get_routing_table", {"routes": [{"dst": "default", "gateway": "192.0.2.1", "dev": "eth0",
                                           "metric": 100, "type": "unicast", "protocol": "dhcp", "scope": "link"}]}),
        ("get_dns_configuration", {"source": "resolvectl", "output": "DNS Servers: 192.0.2.53\nDNS Domain: lab"}),
        ("ping_host", {"host": "192.0.2.1", "outcome": "reply", "latency_ms": 1.0, "packet_loss": 0}),
        ("resolve_hostname", {"host": "example.com", "addresses": ["192.0.2.1"], "outcome": "resolved"}),
        ("check_tcp_port", {"host": "example.com", "port": 443, "outcome": "refused"}),
    ]:
        records.append(EvidenceRecord(id=f"E{len(records)+1}", observation=evidence(tool, "simulation", "ok", data)))
    view, omitted = compact_evidence(records, "Report interface MAC, group, address lifetimes and route protocol")
    assert omitted
    assert view[0]["observation"]["data"]["interfaces"][0]["address"] == "02:00:00:00:00:01"
    assert "valid_life_time" in view[0]["observation"]["data"]["interfaces"][0]["addr_info"][0]
    route = view[1]["observation"]["data"]["routes"][0]
    assert set(route) >= {"dst", "gateway", "dev", "metric", "type", "protocol"}
    for row, record in zip(view[2:], records[2:]):
        assert row == record.model_dump(mode="json")


async def test_oversized_evidence_blocks_inference_and_preserves_raw():
    record = interface_record(80)
    async def controlled_call(client, name, args):
        return record.observation

    llm = ControlledLLM([calls(("get_network_interfaces", {}))])
    result = await DiagnosticAgent(llm, call=controlled_call).run("Inspect all network interfaces.")
    assert result.status == "incomplete" and result.findings is None
    assert len(llm.history) == 1 and result.evidence == [record]
    assert all(row.representation == "blocked" and row.model_bytes == 0
               for row in result.execution.evidence_delivery)
    assert "Essential evidence cannot fit" in " ".join(result.errors)


async def test_knowledge_and_synthesis_receive_complete_original_records():
    diagnostic, knowledge = handoffs()
    diagnostic.evidence = [interface_record(4)]
    diagnostic.objective = "Inspect all network interfaces."
    llm = ControlledLLM([AIMessage(content="Interface address assignment")], [knowledge_findings("S1")])
    result = await KnowledgeAgent(llm, retriever=ControlledRetriever()).run(
        "Explain interface states", diagnostic, strategy="assisted"
    )
    assert result.status == "complete"
    raw = diagnostic.evidence[0].model_dump(mode="json")
    for phase, messages in llm.history:
        content = json.loads(messages[-1]["content"])
        context = content["context"] if phase == "query formulation" else content["diagnostic_context"]
        assert context["evidence"] == [raw]
    assert json.loads(result.diagnostic_context)["evidence"] == [raw]
    report = report_content(likely=False, confidence="high")
    report.confirmed_observations = [Claim(text=f"eth{i} UP", references=["E1"]) for i in range(4)]
    llm = ControlledLLM(structured=[report])
    final = await TroubleshootingAgent(llm).synthesize("Inspect all network interfaces.", diagnostic, knowledge)
    assert final.status == "complete" and not final.interface_coverage.missing
    assert json.loads(llm.history[0][1][-1]["content"])["evidence"] == [raw]
    assert final.evidence == diagnostic.evidence and final.sources == knowledge.sources


async def test_incomplete_handoff_withholds_diagnosis_and_old_json_loads():
    diagnostic, knowledge = handoffs()
    old = diagnostic.model_dump(mode="json")
    del old["execution"]["evidence_delivery"]
    del old["interface_coverage"]
    diagnostic = DiagnosticResult.model_validate_json(json.dumps(old))
    diagnostic.status = "incomplete"
    diagnostic.errors.append("Missing interface findings.")
    result = await TroubleshootingAgent(ControlledLLM(structured=[report_content()])).synthesize(
        "DNS failure", diagnostic, knowledge
    )
    assert result.status == "incomplete" and result.report.likely_diagnosis is None
    assert result.report.confidence == "low"
    assert "Missing interface findings" in " ".join(result.errors)


async def test_prompt_estimate_counts_definitions_history_and_output_reserve():
    from agents.context import ContextLimitError, estimate_prompt, prepare_messages

    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "objective"}]
    base = estimate_prompt(messages)
    assert estimate_prompt(messages, tools=[{"name": "probe"}]) > base
    assert estimate_prompt(messages, schema=DiagnosticFindings) > base
    assert estimate_prompt(messages + [ToolMessage(content="evidence", tool_call_id="a")]) > base
    config = LLMConfig(context=2048, max_tokens=512)
    with pytest.raises(ContextLimitError, match="context size"):
        prepare_messages(config, Execution(), "summary", [], "test",
                         lambda view: [{"role": "user", "content": "x" * 3000}], schema=DiagnosticFindings)


async def test_inventory_checklist_and_missing_inventory():
    from agents.references import interface_checklist, interface_coverage

    record = interface_record(2)
    record.observation["data"]["interfaces"][1]["addr_info"] = []
    objective = "Inspect all interfaces and report their IP addresses, MTU and queue disciplines."
    assert interface_checklist(objective, [record]) == [
        "eth0 UP 1500 fq_codel 192.0.2.1", "eth1 UP 1500 fq_codel no IP",
    ]
    claims = [Claim(text="eth0: UP, 1500 fq_codel 192.0.2.1", references=["E1"]),
              Claim(text="eth1: UP, 1500 fq_codel no IP", references=["E1"])]
    assert not interface_coverage(objective, [record], claims).missing
    assert interface_coverage(objective, [], claims).missing == {"inventory": ["interface evidence"]}


async def test_large_route_table_keeps_every_destination_and_gateway():
    from agents.context import compact, prepare_messages

    routes = [
        {"dst": f"192.0.{i}.0/24", "gateway": "192.0.2.1", "dev": "eth0", "type": "unicast",
         "metric": i, "protocol": "dhcp", "scope": "link", "prefsrc": "192.0.2.2", "cache": []}
        for i in range(48)
    ]
    record = EvidenceRecord(id="E1", observation=evidence("get_routing_table", "simulation", "ok",
                                                        {"routes": routes}))
    execution = Execution()
    messages = prepare_messages(
        LLMConfig(), execution, "summary", [record], "Inspect routing destinations and metrics",
        lambda view: [{"role": "user", "content": compact(view)}], schema=DiagnosticFindings,
    )
    assert execution.evidence_delivery[0].representation == "compacted"
    sent = json.loads(messages[0]["content"])[0]["observation"]["data"]["routes"]
    assert len(sent) == len(routes)
    for row, original in zip(sent, routes):
        for field in ("dst", "gateway", "dev", "type", "metric"):
            assert row[field] == original[field]
    assert record.observation["data"]["routes"] == routes


async def test_oversized_handoffs_block_both_agents_without_losing_data():
    diagnostic, knowledge = handoffs()
    diagnostic.evidence = [interface_record(80)]
    diagnostic.objective = "Inspect all interfaces"
    llm = ControlledLLM()
    result = await KnowledgeAgent(llm, retriever=ControlledRetriever()).run("Explain interfaces", diagnostic)
    assert result.status == "incomplete" and result.sources and not llm.history
    assert result.execution.evidence_delivery[0].representation == "blocked"
    assert json.loads(result.diagnostic_context)["evidence"] == [diagnostic.evidence[0].model_dump(mode="json")]
    report = await TroubleshootingAgent(llm).synthesize("Inspect interfaces", diagnostic, knowledge)
    assert report.status == "incomplete" and report.report is None and not llm.history
    assert report.execution.evidence_delivery[0].representation == "blocked"
    assert report.evidence == diagnostic.evidence and report.sources == knowledge.sources


async def test_reported_overflow_rejects_an_optimistic_estimate():
    service = LLMService()
    service.backend = FakeBackend([AIMessage(content="partial", response_metadata={"prompt_eval_count": 3900})])
    execution = Execution()
    with pytest.raises(LLMError, match="Reported prompt token count"):
        await service.invoke([{"role": "user", "content": "test"}], execution, "query")
    stats = execution.invocations[0]
    assert stats.estimated_prompt_tokens < stats.prompt_tokens == 3900
    assert stats.context_limit == 4096 and stats.generation_limit == 1024 and stats.error


async def test_larger_reserve_changes_fit_without_changing_raw_evidence():
    from agents.context import compact, prepare_messages

    record = interface_record(15)
    raw = record.model_dump(mode="json")

    def build(view):
        return [{"role": "user", "content": compact(view)}]

    for config, expected in [(LLMConfig(max_tokens=256), "full"), (LLMConfig(), "compacted")]:
        execution = Execution()
        messages = prepare_messages(config, execution, "summary", [record],
                                    "Inspect all interfaces and IP addresses, MTU and qdisc",
                                    build, schema=DiagnosticFindings)
        delivery = execution.evidence_delivery[0]
        assert delivery.representation == expected and delivery.generation_limit == config.max_tokens
        assert delivery.estimated_prompt_tokens + config.max_tokens < 4096
        if expected == "compacted":
            assert delivery.full_estimate + config.max_tokens >= 4096
        rows = json.loads(messages[0]["content"])[0]["observation"]["data"]["interfaces"]
        assert len(rows) == 15 and record.model_dump(mode="json") == raw


async def test_structured_reports_allow_multiple_distinct_explanations():
    claims = [Claim(text=f"Explanation {i}", references=["S1"]) for i in range(3)]
    knowledge = KnowledgeFindings(technical_findings=claims, possible_explanations=claims,
                                  alternatives=claims, follow_up=["Check configuration", "Check routes"],
                                  limitations=["No live measurements"])
    assert KnowledgeFindings.model_validate_json(knowledge.model_dump_json()) == knowledge
    report = report_content()
    report.technical_interpretation = claims
    report.alternatives = claims
    assert ReportContent.model_validate_json(report.model_dump_json()) == report
