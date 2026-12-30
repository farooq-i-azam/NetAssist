"""Stage 5B. Controlled model outputs, real graph and simulation MCP where used."""

import json

import pytest
from pydantic import ValidationError

from agents.context import check_delivery
from agents.models import Claim, DiagnosticConfig, DiagnosticResult, EvidenceDelivery, EvidenceRecord
from agents.policy import classify_task, restrict
from agents.prompts import knowledge_prompt, synthesis_prompt
from agents.references import interface_facts, present_tables, route_facts
from agents.state import WorkflowConfig, WorkflowState
from agents.workflow import diagnose
from diagnostics.models import evidence
from test_agents import ControlledLLM, ControlledRetriever, calls, findings, interface_record, knowledge_findings, plan_content
from test_workflow import DONE, supervised

pytestmark = pytest.mark.asyncio(loop_factories=["uvloop"])


@pytest.mark.parametrize("question,expected", [
    ("Show my network interfaces.", "inspection"),
    ("Inspect my actual network interfaces and IPv4 routing table.", "inspection"),
    ("Is a default gateway configured?", "inspection"),
    ("Display the DNS configuration.", "inspection"),
    ("Check whether TCP port 443 on example.com is reachable.", "inspection"),
    ("Why does example.com fail to resolve?", "troubleshooting"),
    ("Why is HTTPS unavailable?", "troubleshooting"),
    ("Why can I access local devices but not external networks?", "troubleshooting"),
    ("Why is my Ethernet interface not working?", "troubleshooting"),
    ("Inspect my routes because external connections fail.", "troubleshooting"),
    ("Check my network.", "troubleshooting"),
])
async def test_task_selection(question, expected):
    assert classify_task(question) == expected
    assert classify_task(question, "inspection") == "inspection"
    assert classify_task(question, "troubleshooting") == "troubleshooting"
    assert WorkflowState.initial(question, WorkflowConfig()).task_type == expected


async def test_explicit_task_does_not_add_permissions():
    policy = DiagnosticConfig(mode="live", allowed_tools=("get_routing_table",))
    state = WorkflowState.initial("Why is the gateway unreachable?", WorkflowConfig(policy, task="inspection"))
    assert state.task_type == "inspection" and state.allowed_tools == ["get_routing_table"]
    assert restrict("Inspect only the routing table.", policy) == policy
    with pytest.raises(ValueError):
        policy.live.authorize("example.com")
    old = state.model_dump(mode="json")
    old.pop("task_type")
    assert WorkflowState.model_validate_json(json.dumps(old)).task_type == "troubleshooting"


async def test_inspection_with_empty_fault_sections_and_real_mcp():
    planning = plan_content()
    planning.knowledge_objectives = []
    knowledge = knowledge_findings("S1")
    knowledge.limitations = []
    response = supervised()
    response.likely_diagnosis = None
    response.technical_interpretation = []
    response.limitations = []
    response.confidence = "high"
    response.next_steps = ["Check DNS configuration"]
    response.confirmed_observations = []
    worker = findings("E1")
    llm = ControlledLLM([calls(("get_routing_table", {})), DONE], [planning, worker, knowledge, response])
    config = WorkflowConfig(DiagnosticConfig(scenario="missing_gateway"))
    state = await diagnose("Is a default gateway configured?", config, llm=llm, retriever=ControlledRetriever())
    assert state.status == "complete" and state.routing[-1].action == "finish"
    assert state.counters.nodes == ["planning", "diagnostic", "knowledge", "synthesis"]
    for result in (state.plan, *state.diagnostics, *state.knowledge, *state.reports):
        assert result.task_type == state.task_type == "inspection"
    assert not state.plan.plan.hypotheses
    final = state.reports[-1]
    assert final.report.confidence == "high" and not final.report.likely_diagnosis
    assert not final.report.next_steps and final.original_report.next_steps
    assert not final.report.limitations and not final.report.technical_interpretation
    assert final.route_coverage[0].presented == 1 and not final.route_coverage[0].default_present
    assert "default route absent" in final.report.confirmed_observations[0].text
    assert final.report.confirmed_observations[1].text == "192.0.2.0/24 dev eth0"
    assert not any("NXDOMAIN" in messages[0]["content"] for _, messages in llm.history)
    assert "Inspection" in llm.history[0][1][0]["content"]
    assert "precisely" in llm.history[1][1][0]["content"]
    assert "without repeating" in llm.history[-2][1][0]["content"]
    assert "null likely_diagnosis" in llm.history[-1][1][0]["content"]
    assert json.loads(llm.history[-1][1][-1]["content"])["main_ipv4_default_present"] == {"E1": False}
    assert WorkflowState.model_validate_json(state.model_dump_json()) == state


async def test_table_and_operstate_facts_are_exact():
    record = interface_record(1)
    interface = record.observation["data"]["interfaces"][0]
    interface.update(ifname="lo", operstate="UNKNOWN", flags=["UP", "LOOPBACK"])
    saved = record.model_copy(deep=True)
    facts = interface_facts("Show network interfaces.", [record])
    assert "operstate UNKNOWN" in facts[1].text and "flags UP, LOOPBACK" in facts[1].text
    assert "192.0.2.1/24" in facts[1].text and record == saved
    routes = [{"dst": "0.0.0.0/0", "dev": "eth0", "gateway": "192.0.2.1", "metric": 0},
              {"dst": "192.0.2.0/24", "dev": "eth0"}]
    rec = EvidenceRecord(id="E2", observation=evidence("get_routing_table", "simulation", "ok", {"routes": routes}))
    table = route_facts([rec], "Show the routing table")[0]
    assert table.default_present and table.entries == ["0.0.0.0/0 via 192.0.2.1 dev eth0 metric 0",
                                                        "192.0.2.0/24 dev eth0"]
    assert len(present_tables([table])) == 3 and table.presented == 2
    rec.observation["data"]["routes"] = []
    assert not route_facts([rec], "Inspect")[0].default_present
    rec.observation["data"]["routes"] = [{}]
    assert not route_facts([rec], "Inspect")


async def test_compaction_is_only_optional_for_inspection():
    record = interface_record()
    entry = EvidenceDelivery(phase="synthesis", representation="compacted",
                             original_bytes=400, model_bytes=320, full_estimate=3100,
                             estimated_prompt_tokens=2800, context_limit=4096, generation_limit=1024,
                             omitted_fields=["E1.interfaces[].ifindex"])
    result = DiagnosticResult(model="gemma4:e4b", mode="simulation", scenario="healthy_network",
                              objective="Inspect interfaces", task_type="inspection", evidence=[record])
    result.execution.evidence_delivery.append(entry)
    check_delivery(result, "Inspect interfaces", [record])
    assert result.warnings and not result.errors
    check_delivery(result, "Inspect interfaces including ifindex", [record])
    assert result.errors
    result.errors.clear()
    entry.omitted_fields = ["E1.interfaces[].operstate"]
    check_delivery(result, "Inspect interfaces", [record])
    assert result.errors
    result.errors.clear()
    entry.omitted_fields = ["E1.interfaces[].ifindex"]
    result.task_type = "troubleshooting"
    check_delivery(result, "Inspect interfaces", [record])
    assert result.errors


@pytest.mark.parametrize("scenario,question,probe,issue", [
    ("service_unavailable", "Why is HTTPS unavailable?",
     ("check_tcp_port", {"host": "example.com", "port": 443}), "which device"),
    ("missing_gateway", "Why can't I reach external networks? Inspect only the routing table.",
     ("get_routing_table", {}), "establishes whether"),
    ("missing_gateway", "Inspect the routing table.", ("get_routing_table", {}), "null likely_diagnosis"),
])
async def test_one_specific_correction_preserves_original(scenario, question, probe, issue):
    first = supervised()
    if scenario == "service_unavailable":
        first.likely_diagnosis.text = "The target host explicitly refused the connection."
    elif issue == "establishes whether":
        first.limitations = ["The table does not confirm the presence or absence of a default route."]
    second = supervised()
    second.likely_diagnosis = None
    second.limitations = ["The observation covers only the requested test."]
    llm = ControlledLLM([calls(probe), DONE],
                        [plan_content(), findings("E1"), knowledge_findings("S1"), first, second])
    result = await diagnose(question, WorkflowConfig(DiagnosticConfig(scenario=scenario)),
                            llm=llm, retriever=ControlledRetriever())
    assert result.status == "complete" and len(result.reports) == 2
    assert issue in json.loads(llm.history[-1][1][-1]["content"])["correction"]
    assert result.reports[0].original_report.likely_diagnosis
    assert not result.reports[-1].report.likely_diagnosis
    assert result.reports[0].evidence == result.reports[1].evidence
    assert result.reports[0].sources == result.reports[1].sources
    assert result.counters.mcp_calls == result.counters.retrievals == 1
    assert result.counters.llm_calls == 7 and result.counters.investigations == 1


async def test_only_observed_outcomes_trigger_technical_cautions():
    record = EvidenceRecord(id="E1", observation=evidence("resolve_hostname", "simulation", "ok",
                                                          {"host": "example.com", "outcome": "resolved"}))
    for prompt in (knowledge_prompt("troubleshooting", [record]),
                   synthesis_prompt("troubleshooting", [record], True)):
        assert "NXDOMAIN" not in prompt and "TCP refusal" not in prompt and "default route" not in prompt
    record.observation["data"]["outcome"] = "timeout"
    assert "NXDOMAIN" in knowledge_prompt("troubleshooting", [record])
    assert "TCP refusal" not in synthesis_prompt("troubleshooting", [record], True)

async def test_flag_attribution_and_coverage_correction():
    from agents.troubleshooting import attribution_errors
    from agents.prompts import plan_prompt

    record = interface_record()
    record.observation["data"]["interfaces"][0].update(ifname="lo", operstate="UNKNOWN")
    report = supervised()
    report.likely_diagnosis = None
    report.technical_interpretation[0].text = (
        "The operational state of an interface is indicated by flags like UP and LOWER_UP.")
    assert "operstate" in attribution_errors(report, [record])[0]
    report.technical_interpretation[0].text = "Administrative flags are distinct from operational state."
    assert not attribution_errors(report, [record])
    assert "MCP" in plan_prompt("inspection")
    assert "operstate" in knowledge_prompt("inspection", [record])
    assert "Loopback UNKNOWN" in synthesis_prompt("inspection", [record], True)
    assert "Loopback UNKNOWN" not in synthesis_prompt("inspection", [interface_record()], True)


async def test_inspection_does_not_suppress_a_missing_requested_table():
    response = supervised()
    response.likely_diagnosis = None
    llm = ControlledLLM([calls(("get_network_interfaces", {})), DONE],
                        [plan_content(), findings("E1"), knowledge_findings("S1"), response])
    llm.outputs[1].findings[0].text = "eth0 UP"
    result = await diagnose("Inspect network interfaces and the IPv4 routing table.",
                            WorkflowConfig(DiagnosticConfig(scenario="healthy_network")),
                            llm=llm, retriever=ControlledRetriever())
    assert result.status == "incomplete" and "get_routing_table" in result.termination
    assert result.counters.mcp_calls == 1 and not result.reports[-1].route_coverage


async def test_supervisor_schema_distinguishes_sources_from_observations():
    from agents.models import SupervisedReport
    from jsonschema import Draft202012Validator

    schema = SupervisedReport.for_tools((), ("S1", "S2")).model_json_schema()
    validator = Draft202012Validator(schema)
    content = supervised().model_dump()
    assert validator.is_valid(content)
    assert content["likely_diagnosis"]["references"] == ["E1", "S1"]
    for label in ("E1", "S3"):
        content["technical_interpretation"][0]["references"] = [label]
        assert not validator.is_valid(content)
    content["technical_interpretation"][0]["references"] = ["S2"]
    assert validator.is_valid(content)


async def test_resolution_is_not_reachability_and_alternative_is_not_attribution():
    from agents.troubleshooting import attribution_errors

    refusal = EvidenceRecord(id="E2", observation=evidence("check_tcp_port", "simulation", "negative",
                                                           {"host": "example.com", "port": 443, "outcome": "refused"}))
    report = supervised()
    report.likely_diagnosis.text = "No listener on the host, or an intermediary is actively rejecting the connection."
    report.technical_interpretation = [Claim(text="Successful name resolution confirms the client reached the address.",
                                             references=["S1"])]
    assert attribution_errors(report, [refusal]) == ["Name resolution alone does not establish reachability."]
    report.technical_interpretation[0].text = "A refusal prevents TCP setup."
    assert not attribution_errors(report, [refusal])


async def test_clarification_requires_actionable_input():
    from agents.policy import validate_decision
    proposal = supervised("clarify").decision
    proposal.information = "The local DNS configuration is missing nameservers."
    with pytest.raises(ValueError, match="missing operator input"):
        validate_decision(proposal, set())
    proposal.information = "Which hostname should be checked?"
    validate_decision(proposal, set())
    proposal.information = "Please supply the affected hostname."
    validate_decision(proposal, set())


# Final extension. Only the language model is controlled. The workflow uses
# the same two observations as the operator's simulated DNS and TCP cases.
DNS_CHECKS = (("get_dns_configuration", {}), ("resolve_hostname", {"host": "example.com"}))
TCP_CHECKS = (DNS_CHECKS[1], ("check_tcp_port", {"host": "example.com", "port": 443}))
DNS_QUESTION = "Why does example.com fail to resolve? Check local DNS configuration and resolve example.com only. Do not ping."
TCP_QUESTION = "Why is HTTPS unavailable? Only resolve example.com and check TCP port 443 using the hostname example.com, not an IP. Do not ping."


def fault_report(*, tcp=False):
    report = supervised()
    first, second = ("Hostname resolution succeeded.", "TCP port 443 refused the connection.") if tcp else (
        "The nameserver list is empty.", "The hostname lookup timed out.")
    report.confirmed_observations = [Claim(text=first, references=["E1"]), Claim(text=second, references=["E2"])]
    report.technical_interpretation = [Claim(text="A refusal prevents TCP setup." if tcp else
                                             "Missing resolver configuration may prevent a lookup.",
                                             references=["S1"])]
    report.likely_diagnosis = None if tcp else Claim(text="A missing resolver could explain the timeout.",
                                                     references=["E1", "E2", "S1"])
    report.limitations = ["The rejecting device is unknown." if tcp else "The network path remains untested."]
    report.next_steps = []
    report.additional_information = []
    return report


async def fault_workflow(*responses, tcp=False):
    question = TCP_QUESTION if tcp else DNS_QUESTION
    config = WorkflowConfig(DiagnosticConfig(scenario="service_unavailable" if tcp else "dns_failure"))
    llm = ControlledLLM([calls(*(TCP_CHECKS if tcp else DNS_CHECKS)), DONE],
                        [plan_content(), findings("E1", "E2"), knowledge_findings("S1"), *responses])
    state = await diagnose(question, config, llm=llm, retriever=ControlledRetriever())
    assert state.counters.mcp_calls == 2 and state.counters.retrievals == 1
    assert state.counters.llm_calls == len(llm.history) <= 7
    return state, llm


@pytest.mark.parametrize("reason,information", [
    ("No further investigation is required.", "Which hostname should be checked?"),
    ("More details needed.", "The local DNS configuration is missing nameservers."),
    ("Check the resolver.", "Please confirm that E1 has no nameservers."),
])
async def test_recoverable_clarification_uses_one_correction(reason, information):
    first = fault_report()
    first.decision = supervised("clarify", information=information).decision
    first.decision.reason = reason
    state, llm = await fault_workflow(first, fault_report())
    assert state.status == "complete" and state.investigation_complete
    assert len(state.reports) == 2 and state.counters.llm_calls == 7
    assert not state.routing[0].valid and state.routing[0].request == first.decision
    assert state.routing[1].action == "finish" and state.routing[1].valid
    assert state.reports[0].validation_status == "complete"
    assert state.reports[1].report.confidence == "moderate"
    prompt = json.loads(llm.history[-1][1][-1]["content"])
    assert "decision." in prompt["correction"] and "finish" in prompt["correction"]


async def test_invalid_clarification_is_not_automatic_success():
    first = fault_report()
    first.decision = supervised("clarify", information="The nameserver list is empty.").decision
    state, _ = await fault_workflow(first, first.model_copy(deep=True))
    assert state.status == "incomplete" and state.investigation_complete
    assert len(state.reports) == 2 and not state.routing[-1].valid
    assert state.reports[-1].report.likely_diagnosis is None
    assert state.reports[-1].original_report.likely_diagnosis


async def test_real_operator_question_remains_a_clarification():
    report = fault_report()
    report.decision = supervised("clarify", information="Which application is affected?").decision
    state, _ = await fault_workflow(report)
    assert len(state.reports) == 1 and state.routing[-1].valid
    assert state.status == "incomplete" and not state.investigation_complete
    assert "Which application" in state.termination


async def test_dns_confidence_and_decision_share_one_retry():
    first = fault_report()
    first.confidence = "high"
    first.likely_diagnosis.text = "Missing resolver configuration caused the inability to reach external DNS servers."
    first.decision = supervised("clarify", information="The local DNS configuration is missing nameservers.").decision
    first.decision.reason = "No further investigation is required."
    state, llm = await fault_workflow(first, fault_report())
    assert state.reports[0].validation_status == "incomplete"
    assert state.reports[0].original_report.confidence == "high"
    assert state.reports[0].report.likely_diagnosis is None
    assert state.reports[-1].report.likely_diagnosis == fault_report().likely_diagnosis
    assert state.status == "complete" and state.counters.llm_calls == 7
    feedback = json.loads(llm.history[-1][1][-1]["content"])["correction"]
    assert "confidence" in feedback and "server unreachability" in feedback and "decision.action" in feedback


async def test_high_confidence_dns_is_not_accepted_by_label_validation():
    report = fault_report()
    report.confidence = "high"
    state, _ = await fault_workflow(report, report.model_copy(deep=True))
    assert state.investigation_complete and state.status == "incomplete"
    assert not state.reports[-1].citations.invalid and state.reports[-1].validation_status == "incomplete"
    assert state.reports[-1].report.likely_diagnosis is None


@pytest.mark.parametrize("correct_field", [True, False])
async def test_tcp_correction_must_change_the_offending_field(correct_field):
    first = fault_report(tcp=True)
    first.likely_diagnosis = Claim(text="The service on the target host is explicitly rejecting the connection.",
                                 references=["E2", "S1"])
    second = first.model_copy(deep=True)
    second.limitations = ["The refusal does not prove which device rejected the connection."]
    if correct_field:
        second.likely_diagnosis = None
    state, llm = await fault_workflow(first, second, tcp=True)
    feedback = json.loads(llm.history[-1][1][-1]["content"])["correction"]
    assert "Rewrite likely_diagnosis itself" in feedback and "caveat elsewhere is insufficient" in feedback
    assert state.investigation_complete and state.counters.llm_calls == 7
    assert state.reports[0].original_report.likely_diagnosis == first.likely_diagnosis
    assert state.reports[-1].report.likely_diagnosis is None
    assert state.status == ("complete" if correct_field else "incomplete")
    assert state.reports[-1].validation_status == state.status
    assert state.routing[-1].action == ("finish" if correct_field else "blocked")


async def test_inconclusive_report_and_placeholder_normalization():
    report = fault_report(tcp=True)
    report.next_steps = ["None", " null ", "Check whether none of the listeners are bound."]
    report.additional_information = ["NULL", "The result is not null."]
    report.limitations = ["none", "The rejecting device is unknown."]
    state, _ = await fault_workflow(report, tcp=True)
    final = state.reports[-1]
    assert state.status == "complete" and state.investigation_complete and not final.report.likely_diagnosis
    assert final.report.next_steps == [report.next_steps[-1]]
    assert final.report.additional_information == ["The result is not null."]
    assert final.report.limitations == ["The rejecting device is unknown."]
    assert final.original_report.next_steps == report.next_steps
    assert final.report.confirmed_observations == report.confirmed_observations
    assert final.report.technical_interpretation == report.technical_interpretation
    assert state.counters.llm_calls == 6


async def test_placeholder_alone_cannot_supply_a_limit():
    report = fault_report(tcp=True)
    report.limitations = ["None"]
    state, _ = await fault_workflow(report, report.model_copy(deep=True), tcp=True)
    assert state.status == "incomplete" and "relevant limitation" in state.termination
    assert state.reports[-1].original_report.limitations == ["None"]


async def test_required_missing_dns_configuration_is_incomplete_even_with_null_diagnosis():
    response = fault_report()
    response.likely_diagnosis = None
    response.confirmed_observations = [Claim(text="The lookup timed out.", references=["E1"])]
    llm = ControlledLLM([calls(DNS_CHECKS[1]), DONE],
                        [plan_content(), findings("E1"), knowledge_findings("S1"), response])
    state = await diagnose(DNS_QUESTION, WorkflowConfig(DiagnosticConfig(scenario="dns_failure")),
                           llm=llm, retriever=ControlledRetriever())
    assert state.status == "incomplete" and not state.investigation_complete
    assert "get_dns_configuration" in state.termination and state.counters.llm_calls == 6


async def test_correction_does_not_exceed_remaining_invocations():
    from agents.workflow import Resources, synthesis
    from langgraph.runtime import Runtime
    saved, _ = await fault_workflow(fault_report())
    saved.reports, saved.routing = [], []
    saved.counters.llm_calls = saved.counters.llm_limit - 1
    invalid = fault_report()
    invalid.confidence = "high"
    llm = ControlledLLM(structured=[invalid])
    runtime = Runtime(context=Resources(WorkflowConfig(DiagnosticConfig(scenario="dns_failure")),
                                        llm, None, None, None))
    update = await synthesis(saved, runtime)
    assert update["counters"].llm_calls == 18 and len(llm.history) == 1
    assert update["status"] == "incomplete" and len(update["reports"]) == 1


@pytest.mark.parametrize("reason,information", [
    ("To proceed with fixing the resolution failure we need a resolver.", "Which nameservers should be configured?"),
    ("To proceed with a definitive diagnosis we need the expected settings.", "What is the expected DNS configuration?"),
])
async def test_clarification_for_repair_or_certainty_is_not_essential(reason, information):
    from agents.policy import validate_decision
    proposal = supervised("clarify", information=information).decision
    proposal.reason = reason
    with pytest.raises(ValueError, match="repair details or certainty"):
        validate_decision(proposal, set())


async def test_native_fault_schema_requires_a_limitation_only_for_troubleshooting():
    from agents.models import SupervisedReport
    from jsonschema import Draft202012Validator

    report = fault_report()
    report.limitations = []
    contents = report.model_dump()
    assert not Draft202012Validator(SupervisedReport.for_tools((), require_limit=True).model_json_schema()
                                    ).is_valid(contents)
    assert Draft202012Validator(SupervisedReport.for_tools(()).model_json_schema()).is_valid(contents)
    report.limitations = ["The query path is unverified."]
    assert Draft202012Validator(SupervisedReport.for_tools((), require_limit=True).model_json_schema()
                                ).is_valid(report.model_dump())


async def test_service_alternatives_do_not_attribute_rejection_to_the_service():
    first = fault_report(tcp=True)
    first.likely_diagnosis = Claim(text="The service on the target host is explicitly rejecting the connection.",
                                  references=["E2", "S1"])
    corrected = first.model_copy(deep=True)
    corrected.likely_diagnosis.text = (
        "The TCP connection to port 443 was refused, which suggests either no service is listening "
        "on that port at the resolved address or an intermediary device is actively rejecting the connection.")
    result, _ = await fault_workflow(first, corrected, tcp=True)
    assert result.reports[0].validation_status == "incomplete"
    assert result.status == "complete" and result.reports[1].report.likely_diagnosis == corrected.likely_diagnosis
    assert result.counters.llm_calls == 7



# Stage 5B final maintenance. The controlled responses exercise the actual
# synthesis node and its single correction, without a live model.
@pytest.mark.parametrize("text,refs", [
    ("null", ["null"]), ("  NoNe ", [" NULL ", "none", "  "]), (" ", [" None "]),
])
async def test_placeholder_diagnosis_is_audited_and_normalized_once(text, refs):
    generated = fault_report(tcp=True)
    generated.likely_diagnosis = Claim(text=text, references=refs)
    state, _ = await fault_workflow(generated, tcp=True)
    result = state.reports[0]
    assert state.status == "complete" and state.counters.llm_calls == 6
    assert result.original_report.likely_diagnosis == generated.likely_diagnosis
    assert result.report.likely_diagnosis is None and result.report.confidence == generated.confidence
    assert not result.citations.invalid and not result.citations.unsupported
    assert "Normalized a placeholder-only likely_diagnosis to null." in result.execution.trace
    assert not state.warnings
    assert json.loads(result.model_dump_json())["report"]["likely_diagnosis"] is None


async def test_null_and_real_diagnosis_are_unchanged():
    from agents.troubleshooting import normalize_optional_lists
    for response in (fault_report(tcp=True), fault_report()):
        before = response.model_copy(deep=True)
        normalize_optional_lists(response)
        assert response == before
    # Claim requires at least one reference in the input schema.
    with pytest.raises(ValidationError):
        Claim(text="null", references=[])


@pytest.mark.parametrize("text,refs", [
    ("The refusal may indicate filtering.", ["null"]), ("none", ["E1", "S1"]),
    ("null", ["E2", "none"]), ("An issue with the listener is possible.", ["E2", "null"]),
])
async def test_mixed_placeholder_object_is_still_validated(text, refs):
    generated = fault_report(tcp=True)
    generated.likely_diagnosis = Claim(text=text, references=refs)
    state, _ = await fault_workflow(generated, generated.model_copy(deep=True), tcp=True)
    assert state.status == "incomplete" and state.counters.llm_calls == 7
    for result in state.reports:
        assert result.original_report.likely_diagnosis == generated.likely_diagnosis
        assert result.errors and result.report.likely_diagnosis is None
        assert not any("Normalized a placeholder" in step for step in result.execution.trace)


async def test_placeholder_cleanup_cannot_hide_an_unrelated_error():
    generated = fault_report(tcp=True)
    generated.likely_diagnosis = Claim(text="null", references=["null"])
    generated.technical_interpretation[0].references = ["S99"]
    state, _ = await fault_workflow(generated, generated.model_copy(deep=True), tcp=True)
    assert state.status == "incomplete" and len(state.reports) == 2
    assert state.reports[-1].citations.invalid == ["S99"]


def clarification_pair(information="Please confirm that E1 has no nameservers."):
    first = fault_report()
    first.likely_diagnosis.references = ["E1", "E2"]
    second = fault_report()
    second.decision = supervised("clarify", information=information).decision
    return first, second


@pytest.mark.parametrize("repair,inconclusive", [(False, False), (False, True), (True, False)])
async def test_bounded_answer_survives_rejected_clarification(repair, inconclusive):
    first, second = clarification_pair()
    if repair:
        second.decision.reason = "To configure the system, operator input is required."
        second.decision.information = "Which nameservers should be configured?"
    if inconclusive:
        second.likely_diagnosis = None
    state, _ = await fault_workflow(first, second)
    assert state.status == "complete" and state.investigation_complete
    assert state.counters.llm_calls == 7 and len(state.reports) == 2
    assert state.routing[0].action == "blocked" and state.reports[0].validation_status == "incomplete"
    assert state.reports[1].validation_status == "complete"
    route = state.routing[-1]
    assert route.request == second.decision and route.request.action == "clarify"
    assert not route.valid and route.action == "finish"
    assert route.warning in state.warnings and route.warning in state.trace
    assert "independently validated" in state.termination
    assert state.reports[-1].report.likely_diagnosis == second.likely_diagnosis
    assert state.reports[-1].report.confidence == "moderate"
    assert WorkflowState.model_validate_json(state.model_dump_json()) == state


@pytest.mark.parametrize("fault", ["invalid reference", "high", "unqualified", "unknown input",
                                   "missing fact", "contradiction", "mixed request"])
async def test_unsupported_answer_cannot_override_clarification(fault):
    first, second = clarification_pair()
    if fault == "invalid reference":
        second.technical_interpretation[0].references = ["S99"]
    elif fault == "high":
        second.confidence = "high"
    elif fault == "unqualified":
        second.likely_diagnosis.text = "Missing nameservers prevented the query, which resulted in a timeout."
    elif fault == "unknown input":
        second.decision.information = "Which application is affected?"
    elif fault == "mixed request":
        second.decision.information = "Confirm E1 and tell me which application is affected."
    elif fault == "contradiction":
        second.confirmed_observations[1].text = "The hostname lookup succeeded."
    else:
        second.confirmed_observations.pop()
    state, _ = await fault_workflow(first, second)
    assert state.status == "incomplete" and state.routing[-1].action != "finish"
    assert state.reports[-1].report.likely_diagnosis is None and state.counters.llm_calls == 7
    if fault == "unqualified":
        assert state.reports[-1].validation_status == "complete"
        assert "causal claim" in state.termination
    if fault == "unknown input":
        assert state.routing[-1].valid and not state.investigation_complete


async def test_no_termination_override_for_ambiguous_scope_or_unresolved_evidence():
    from agents.workflow import route
    first, second = clarification_pair()
    state, _ = await fault_workflow(first, second)
    config = DiagnosticConfig(scenario="dns_failure", allowed_tools=tuple(state.allowed_tools))
    report = state.reports[-1]
    assert route(state, config, report, corrected=True)[0].action == "finish"
    for case in ("ambiguous", "missing", "error", "pending", "bad knowledge", "wrong target"):
        changed = state.model_copy(deep=True)
        if case == "ambiguous":
            changed.problem = "Investigate a network problem."
        elif case == "missing":
            changed.evidence.pop()
        elif case == "error":
            changed.diagnostics[0].requests[0].error = "Unresolved diagnostic failure"
        elif case == "pending":
            changed.focus = ("resolve_hostname", {"host": "example.com"})
        elif case == "bad knowledge":
            changed.knowledge[0].status = "incomplete"
        else:
            changed.diagnostics[0].requests[1].arguments["host"] = "example.org"
        actual, _ = route(changed, config, report, corrected=True)
        assert actual.action == "clarify" and not actual.valid, case

