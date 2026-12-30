"""Controlled UI tests. No model inference, external probes or index access."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from streamlit.testing.v1 import AppTest

from agents.models import EvidenceDelivery, Invocation, ToolAttempt, TroubleshootingReport
from agents.state import Routing, WorkflowConfig, WorkflowState
from config import SCENARIOS, TOOLS
from diagnostics.models import evidence
from test_agents import handoffs, interface_record, plan_content, report_content
from ui import runner, views
from ui.settings import EXAMPLES, build_config, snapshot


def app():
    page = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=20).run()
    assert not page.exception
    return page


def sample(*, live=False, incomplete=False):
    """A small typed handoff, independent of private records in data/."""
    mode = "live" if live else "simulation"
    question = EXAMPLES["Live inspection" if live else "DNS failure"][0]
    config = build_config(mode=mode, confirmed=live, scenario=None if live else "dns_failure")
    state = WorkflowState.initial(question, config)
    diagnostic, knowledge = handoffs(mode)
    diagnostic.task_type = state.task_type
    if live:
        diagnostic.evidence = [interface_record()]
        diagnostic.evidence[0].observation["mode"] = "live"
        route = diagnostic.evidence[0].model_copy(deep=True, update={"id": "E2"})
        route.observation = evidence("get_routing_table", "live", "ok",
                                     {"routes": [{"dst": "default", "dev": "eth0", "metric": 100}]})
        diagnostic.evidence.append(route)
    diagnostic.requests = [ToolAttempt(name=item.observation["tool"], status="returned",
                                       arguments={}, evidence_id=item.id) for item in diagnostic.evidence]
    diagnostic.execution.invocations = [Invocation(phase="tool round 1", model=state.model, seconds=0.25,
                                                   prompt_tokens=250, generated_tokens=14,
                                                   estimated_prompt_tokens=500, generation_limit=512,
                                                   context_limit=4096)]
    diagnostic.execution.evidence_delivery = [EvidenceDelivery(
        phase="tool round 1", representation="full", original_bytes=200, model_bytes=200,
        full_estimate=500, estimated_prompt_tokens=500, context_limit=4096, generation_limit=512)]
    diagnostic.execution.llm_invocations = 1
    state = state.model_copy(update={**state.collect(diagnostic), **state.retrieve(knowledge)})
    from agents.models import TroubleshootingPlan, SupervisorDecision
    state.plan = TroubleshootingPlan(model=state.model, problem=question, plan=plan_content(), status="complete")
    content = report_content(likely=False, confidence="low")
    content.confirmed_observations[0].text = "Observed timeout." if not live else "eth0 UP"
    content.technical_interpretation[0].text = "Technical note <script>demo</script>"
    decision = SupervisorDecision(action="clarify", reason="Input repeats E1", information="Confirm E1")
    report = TroubleshootingReport(model=state.model, task_type=state.task_type, mode=mode,
                                   scenario=state.scenario, problem=question, status="complete",
                                   validation_status="complete", report=content,
                                   original_report=content.model_copy(deep=True), decision=decision,
                                   evidence=state.evidence, sources=state.sources)
    state.reports = [report]
    state.routing = [Routing(action="clarify" if incomplete else "finish", valid=False, request=decision,
                             warning="Rejected clarification", reason="Already checked")]
    state.investigation_complete = None if live else True
    state.status = "incomplete" if incomplete else "complete"
    state.termination = "Further evidence is required." if incomplete else "Checks completed."
    state.warnings = ["Safety warning from the saved run"]
    state.trace = ["Planning started", "Corrective retry after: evidence check", state.termination]
    state.seconds = 12.5
    return state


def upload(page, payload):
    return page.file_uploader[0].upload("record.json", payload, "application/json").run()


def test_startup_and_example_selection():
    page = app()
    assert page.radio(key="presentation").value == "Standard"
    assert page.radio(key="mode").value == "simulation"
    assert page.selectbox(key="scenario").value == "healthy_network"
    assert page.multiselect(key="tools").value == list(TOOLS)
    assert not page.tabs and not page.checkbox(key="show_Planning").value
    assert page.selectbox[1].value == "gemma4:e4b"
    assert len(EXAMPLES) == 7
    page.selectbox(key="example").set_value("Live inspection").run()
    assert page.radio(key="mode").value == "simulation" and not page.text_input
    page.selectbox(key="example").set_value("Service unavailable").run()
    assert page.selectbox(key="scenario").value == "service_unavailable"
    assert page.text_area[0].value == EXAMPLES["Service unavailable"][0]
    assert set(page.multiselect[0].value) == {"resolve_hostname", "check_tcp_port"}
    assert "latest" not in page.session_state


def test_validated_settings_and_authorization():
    default = build_config()
    assert default == WorkflowConfig()
    assert default.llm.context == 4096 and default.llm.max_tokens == 1024
    assert default.diagnostic.tool_tokens == 512 and default.llm.timeout == 600
    for case in SCENARIOS:
        assert build_config(scenario=case).diagnostic.scenario == case
    cfg = build_config(mode="live", confirmed=True, targets="Example.COM, ::1",
                       model="qwen3:4b-instruct", strategy="assisted", top_k=5)
    assert cfg.diagnostic.live.authorize("example.com") == "example.com"
    assert cfg.llm.model == "qwen3:4b-instruct" and cfg.diagnostic.scenario is None
    with pytest.raises(ValueError, match="not approved"):
        cfg.diagnostic.live.authorize("example.org")


@pytest.mark.parametrize("settings", [
    {"mode": "live"}, {"mode": "live", "confirmed": True, "targets": "bad host!"},
    {"mode": "live", "scenario": "dns_failure", "confirmed": True}, {"targets": "example.com"},
    {"allowed_tools": ()}, {"allowed_tools": ("shell",)}, {"max_calls": 7}, {"max_rounds": 4},
    {"max_investigations": 3}, {"tool_tokens": 42}, {"max_tokens": 1025}, {"context": 2047},
    {"llm_timeout": 601}, {"top_k": 6}, {"model": "other"},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        build_config(**settings)


@pytest.mark.parametrize("problem", [" ", "é" * 601])
def test_question_byte_limit(problem):
    with pytest.raises(ValueError):
        snapshot(problem)


def test_run_only_on_click_and_display_does_not_execute(monkeypatch):
    calls = []

    async def controlled(question, config, *, progress):
        calls.append((question, config))
        progress("Planning node entered, task troubleshooting")
        progress("LLM tool round 1 started (estimate 250, reserve 512)")
        return sample()

    monkeypatch.setattr(runner.workflow, "diagnose", controlled)
    page = app()
    page.selectbox(key="example").set_value("DNS failure").run()
    page.selectbox[1].set_value("qwen3:4b-instruct").run()
    assert not calls
    page.button[0].click().run()
    assert not page.exception and len(calls) == 1
    record = page.session_state["latest"]
    assert record.settings == calls[0][1] and record.settings.llm.model == "qwen3:4b-instruct"
    assert len(record.events) == 2 and record.events[0][0] <= record.events[1][0]
    assert not page.tabs and page.download_button
    page.radio(key="presentation").set_value("Educational").run()
    assert [t.label for t in page.tabs] == list(views.TAB_NAMES)
    assert len(page.get("vega_lite_chart")) == 4
    page.checkbox(key="show_Planning").uncheck().run()
    assert "Planning" not in [t.label for t in page.tabs]
    page.radio(key="presentation").set_value("Standard").run()
    assert not page.tabs
    page.checkbox(key="show_Diagnostic evidence").check().run()
    assert [t.label for t in page.tabs] == ["Evidence"]
    page.download_button[0].click().run()
    assert not page.exception and len(calls) == 1
    assert page.session_state["latest"].export() == record.export()
    assert page.session_state["latest"].settings == record.settings
    assert any("Safety warning" in item.value for item in page.text)
    other = app()
    assert other.radio(key="presentation").value == "Standard"
    assert "latest" not in other.session_state and not other.checkbox(key="show_Diagnostic evidence").value


def test_live_approval_is_consumed_and_never_inferred(monkeypatch):
    calls = []

    async def controlled(question, config, *, progress):
        calls.append(config)
        return sample(live=True)

    monkeypatch.setattr(runner.workflow, "diagnose", controlled)
    page = app()
    page.selectbox(key="example").set_value("Live inspection").run()
    page.radio(key="mode").set_value("live").run()
    assert not any(x.label == "Simulation scenario" for x in page.selectbox)
    page.button[0].click().run()
    assert page.error and not calls
    page.checkbox(key="confirm_live").check().run()
    page.text_input(key="targets").set_value("example.org").run()
    assert not page.checkbox(key="confirm_live").value
    page.checkbox(key="confirm_live").check().run()
    page.button[0].click().run()
    assert not page.exception and len(calls) == 1 and not page.checkbox(key="confirm_live").value
    assert calls[0].diagnostic.live.approved_targets == {"example.org"}
    page.button[0].click().run()
    assert page.error and len(calls) == 1
    page.radio(key="mode").set_value("simulation").run()
    page.selectbox(key="example").set_value("Service unavailable").run()
    assert not page.text_input and len(calls) == 1


def test_saved_results_have_no_execution_side_effects(monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError("Saved record viewing must not execute the workflow.")

    monkeypatch.setattr(runner.workflow, "diagnose", forbidden)
    page = app()
    original = sample(incomplete=True)
    upload(page, original.model_dump_json().encode())
    assert not page.exception and not page.tabs
    assert page.session_state["imported"].result == original
    assert any("Further evidence" in item.value for item in page.text)
    page.radio(key="presentation").set_value("Educational").run()
    assert not page.exception and len(page.tabs) == 7
    assert any("Proposed action: clarify" in item.value for item in page.text)
    assert any("Not available" in str(item.value) for item in page.dataframe)
    assert any("<script>demo</script>" in item.value for item in page.text)
    assert any("Safety warning" in item.value for item in page.text)
    assert "latest" not in page.session_state


def test_old_live_inspection_and_export():
    state = sample(live=True)
    payload = state.model_dump(mode="json")
    del payload["investigation_complete"]
    page = upload(app(), json.dumps(payload).encode())
    assert any("Not recorded" in text.value for text in page.text)
    page.radio(key="presentation").set_value("Educational").run()
    assert not page.exception
    assert len(page.dataframe) >= 3
    assert "live-" in page.session_state["imported"].filename
    assert WorkflowState.model_validate_json(page.session_state["imported"].export()) == state


def test_offline_replay_is_separate_from_full_workflow():
    state = sample()
    replay = runner.OfflineReplay(kind="controlled offline replay, no inference", input="not-a-local-file",
                                 status=state.status, termination=state.termination, investigation_complete=True,
                                 responses_consumed=1, new_mcp_calls=0, new_retrievals=0, reports=state.reports,
                                 routing=state.routing, warnings=[], errors=[], trace=[])
    page = upload(app(), replay.model_dump_json().encode())
    page.radio(key="presentation").set_value("Educational").run()
    assert not page.exception and page.session_state["imported"].result == replay
    assert not page.metric and not page.get("vega_lite_chart")
    assert any("Controlled offline" in message.value for message in page.info)


@pytest.mark.parametrize("data", [b"", b"{}", b"not JSON", b'{"status":"complete"}', b" " * (runner.MAX_BYTES + 1)])
def test_bad_input_files(data):
    with pytest.raises(ValueError):
        runner.load_record(data)


def test_bad_import_visible_and_no_result():
    page = upload(app(), b'{"invalid":1}')
    assert page.error and not page.exception and "imported" not in page.session_state


def test_process_lock_and_failure_cleanup(monkeypatch):
    entered, release = Event(), Event()

    async def blocking(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return sample()

    monkeypatch.setattr(runner.workflow, "diagnose", blocking)
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(runner.run, "DNS", build_config(), lambda *_: None)
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(runner.BusyError):
                runner.run("Other", build_config(), lambda *_: None)
        finally:
            release.set()
        assert job.result().result.status == "complete"

    async def failed(*args, **kwargs):
        raise RuntimeError("Simulated failure")

    monkeypatch.setattr(runner.workflow, "diagnose", failed)
    with pytest.raises(RuntimeError):
        runner.run("DNS", build_config(), lambda *_: None)
    monkeypatch.setattr(runner.workflow, "diagnose", blocking)
    assert runner.run("DNS", build_config(), lambda *_: None).result.status == "complete"


def test_displayed_result_selection_and_original_settings(monkeypatch):
    calls = []

    async def controlled(question, config, *, progress):
        calls.append(config)
        return sample()

    monkeypatch.setattr(runner.workflow, "diagnose", controlled)
    page = upload(app(), sample(live=True).model_dump_json().encode())
    page.selectbox(key="example").set_value("DNS failure").run()
    page.button[0].click().run()
    assert page.radio(key="selected").value == "Latest investigation"
    assert any("Underlying cause inconclusive" in item.value for item in page.info)
    page.radio(key="selected").set_value("Saved record").run()
    assert any("Live record" in item.value for item in page.warning)
    page.radio(key="presentation").set_value("Educational").run()
    page.radio(key="selected").set_value("Latest investigation").run()
    assert len(calls) == 1
    assert page.session_state["latest"].settings == calls[0]
    assert page.session_state["imported"].result.mode == "live"


def test_incomplete_record_preserves_evidence_and_hides_unvalidated_diagnosis():
    state = sample(incomplete=True)
    state.reports[0].validation_status = "incomplete"
    state.reports[0].report = report_content(likely=True)
    state.reports[0].errors = ["Unsupported causal claim"]
    page = upload(app(), state.model_dump_json().encode())
    assert not page.exception
    assert any("diagnosis is withheld" in item.value for item in page.warning)
    assert any("Unsupported causal claim" in item.value for item in page.text)
    assert any("E1" in item.value for item in page.text)
    assert not any("Likely diagnosis" in item.value for item in page.markdown)
    assert page.session_state["imported"].result == state


def test_missing_measurements_and_corrective_proposal():
    state = sample(incomplete=True)
    first = state.reports[0].model_copy(deep=True)
    first.validation_status = "incomplete"
    state.reports.insert(0, first)
    state.routing.insert(0, Routing(action="blocked", reason="Missing citation"))
    payload = state.model_dump(mode="json")
    del payload["seconds"], payload["counters"]["llm_calls"]
    page = upload(app(), json.dumps(payload).encode())
    page.radio(key="presentation").set_value("Educational").run()
    assert not page.exception
    metrics = {m.label: m.value for m in page.metric}
    assert metrics["Workflow seconds"] == metrics["LLM invocations"] == "Not available"
    assert metrics["Corrective attempts"] == "1"
    assert any("Correction 2" in e.label for e in page.expander)
    assert any("Executed action: blocked" in item.value for item in page.text)


def test_multiple_visits_use_workflow_level_labels():
    state = sample()
    visit = state.diagnostics[0].model_copy(deep=True)
    second = state.knowledge[0].model_copy(deep=True)
    second.sources[0].chunk = replace(second.sources[0].chunk, id="new-passage")
    second.retrieval.results[0] = second.sources[0].chunk
    state = state.model_copy(update={**state.collect(visit), **state.retrieve(second)})
    page = upload(app(), state.model_dump_json().encode())
    page.radio(key="presentation").set_value("Educational").run()
    assert not page.exception
    assert any("E2" in item.value for item in page.text)
    assert any(e.label.startswith("S2 · Rank") for e in page.expander)
