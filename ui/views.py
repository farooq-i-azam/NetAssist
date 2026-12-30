"""Render saved data without executing tools or interpreting model text as Markdown."""

import json

import streamlit as st

from agents.references import route_facts
from agents.state import WorkflowState
from ui.runner import OfflineReplay, Record
from ui.statistics import performance

SECTIONS = (
    "Detailed agent activity", "Diagnostic evidence", "Retrieved knowledge",
    "Planning", "Supervision and validation", "Performance and context statistics", "Execution trace",
)
TAB_NAMES = ("Activity", "Evidence", "Knowledge", "Planning", "Supervision", "Performance", "Trace")
NA = "Not available"


def phase_name(message: str) -> str:
    """Show only phase labels in the compact progress display."""
    for prefix, label in (
        ("Planning", "Planning"), ("LLM planning", "Planning"), ("Diagnostic node", "Diagnostics"),
        ("LLM tool round", "Selecting tools"), ("LLM diagnostic summary", "Diagnostic summary"),
        ("Knowledge node", "Retrieving knowledge"), ("Retrieved", "Passages retrieved"),
        ("LLM query", "Reformulating query"), ("LLM knowledge", "Interpreting passages"),
        ("Synthesis", "Synthesis"), ("LLM synthesis", "Synthesis"),
        ("Supervisor", "Supervisor decision"), ("Rejected", "Proposal rejected"),
        ("One corrective", "Correcting report"), ("Routing", "Routing decision"), ("Workflow", "Finished"),
    ):
        if message.startswith(prefix):
            return label
    return "Diagnostics"


def event_log(events):
    return "\n".join(f"{seconds:7.1f} s  {message}" for seconds, message in events)


def raw(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    st.code(json.dumps(value, indent=2, ensure_ascii=False), language="json", wrap_lines=True)


def claims(title, rows):
    if rows:
        st.markdown("**" + title + "**")
        for row in rows:
            st.text(f"{row.text}  [{', '.join(row.references)}]")


def lines(title, values):
    if values:
        st.markdown("**" + title + "**")
        for value in values:
            st.text(value)


def summary(record: Record):
    result = record.result
    last = result.reports[-1] if result.reports else None
    report = last.report if last else None
    route = result.routing[-1] if result.routing else None
    offline = isinstance(result, OfflineReplay)
    owner = last if offline else result
    if offline:
        st.info("Saved controlled replay · Synthesis only · No new inference or probes")
    elif record.imported:
        st.info("Saved workflow · Read-only view")
    else:
        st.caption("Latest investigation · Settings below belong to this run")
    st.subheader("Investigation report")
    task = owner.task_type
    scope = "Live" if owner.mode == "live" else f"Simulation · {owner.scenario}"
    st.text(f"{scope}   /   {task.title()}   /   {owner.model}")
    if owner.mode == "live":
        st.warning("Live record. Network addresses may be sensitive. Share the export only with authorized readers.")
    status = result.status
    st.badge(f"Workflow {status}", color={"complete": "green", "incomplete": "orange", "error": "red"}[status])
    if result.investigation_complete is None:
        collection = "Not recorded"
    else:
        collection = "Complete" if result.investigation_complete else "Incomplete"
    validated = last.validation_status if last else None
    st.text(f"Investigation  {collection}    ·    Report  {validated or 'Not recorded'}    ·    "
            f"Routing  {route.action if route else NA}")
    if status != "complete":
        st.warning("Workflow incomplete. The diagnosis is withheld." if status == "incomplete"
                   else "Workflow error. Review the recorded failure below.")
        if result.termination:
            st.text(result.termination)
    if not offline:
        if result.mode == "live":
            approved = sorted({host for visit in result.diagnostics for host in visit.approved_targets})
            if not approved and record.settings and record.settings.diagnostic.live:
                approved = sorted(record.settings.diagnostic.live.approved_targets)
            targets = ", ".join(approved) or ("Loopback only" if result.diagnostics or record.settings else "Not recorded")
            st.text("Approved targets for this run: " + targets)
        with st.expander("Effective configuration"):
            st.text(f"Task  {result.task_type}   ·   Retrieval  {result.strategy}   ·   Passages  {result.top_k}")
            st.text("Permitted tools: " + (", ".join(result.allowed_tools) or "Not recorded"))
            st.text(f"Context  {result.context}   ·   Output  {result.max_tokens}   ·   Tool tokens  {result.tool_tokens}")
            st.text(f"Temperature  {result.temperature}   ·   Inference timeout  {result.llm_timeout} s")
            st.text(f"Investigations  {result.max_investigations}   ·   MCP dispatches  {result.max_calls}   "
                    f"·   Tool rounds  {result.max_rounds}   ·   LLM calls  {result.counters.llm_limit}")
            if result.probe_timeout is not None:
                st.text(f"Live probe timeout  {result.probe_timeout} s")
    warnings = list(result.warnings)
    if route and route.warning:
        warnings.append(route.warning)
    if not offline:
        for _, agent in agents(result):
            warnings.extend(agent.warnings)
    for warning in dict.fromkeys(warnings):
        st.warning("Workflow warning")
        st.text(warning)
    for error in dict.fromkeys([*result.errors, *(last.errors if last else [])]):
        if error != result.termination:
            st.text("Error: " + error)
    if report and validated == "complete":
        st.text(report.problem_summary)
        claims("Confirmed observations", report.confirmed_observations)
        claims("Technical interpretation", report.technical_interpretation)
        if status == "complete" and task == "troubleshooting":
            if report.likely_diagnosis:
                claims("Likely diagnosis", [report.likely_diagnosis])
            else:
                st.info("Underlying cause inconclusive. The observations support a limited answer.")
        claims("Alternative explanations", report.alternatives)
        lines("Next steps", report.next_steps)
        lines("Additional information", report.additional_information)
        lines("Limitations", report.limitations)
        st.text(f"{'Observation' if task == 'inspection' else 'Diagnostic'} confidence: {report.confidence}")
    else:
        st.text(owner.problem)
        st.warning("No validated report is available. The original observations are preserved.")
        for row in owner.evidence:
            obs = row.observation
            st.text(f"{row.id}  {obs['tool']}  ·  {obs['status']}")
            raw(obs["data"])
            if obs["error"]:
                st.text(obs["error"])
    st.download_button("Download full JSON" if not offline else "Download offline replay",
                       record.export(), file_name=record.filename, mime="application/json",
                       on_click="ignore", icon=":material/download:")


def activity(record: Record):
    result = record.result
    if record.events:
        st.text(event_log(record.events))
    elif isinstance(result, WorkflowState):
        for name, agent in agents(result):
            st.markdown("**" + name + "**")
            execution = agent.execution
            elapsed = f"{execution.seconds:.2f} s" if "seconds" in execution.model_fields_set else NA
            calls = execution.llm_invocations if "llm_invocations" in execution.model_fields_set else NA
            st.text(f"{agent.status}  ·  {elapsed}  ·  {calls} model calls")
            lines("Events", agent.execution.trace)
    else:
        st.info("Only the supervisor responses were recorded for this replay.")
        for report in result.reports:
            st.text("\n".join(report.execution.trace))


def agents(state: WorkflowState):
    if state.plan:
        yield "Planning", state.plan
    for i, visit in enumerate(state.diagnostics, 1):
        yield f"Diagnostic Agent · Visit {i}", visit
    for i, visit in enumerate(state.knowledge, 1):
        yield f"Knowledge Agent · Retrieval {i}", visit
    for i, report in enumerate(state.reports, 1):
        yield f"Synthesis · Response {i}", report


def evidence(record: Record):
    result = record.result
    if isinstance(result, WorkflowState):
        rows = result.evidence
        for i, visit in enumerate(result.diagnostics, 1):
            st.markdown(f"**Investigation {i}**")
            mapping = result.evidence_maps[i - 1] if i <= len(result.evidence_maps) else {}
            for attempt in visit.requests:
                ref = mapping.get(attempt.evidence_id, attempt.evidence_id or "—")
                elapsed = f"{attempt.seconds:.3f} s" if "seconds" in attempt.model_fields_set else NA
                st.text(f"{ref}  {attempt.name}  ·  {attempt.status}  ·  {json.dumps(attempt.arguments)}  ·  {elapsed}")
                if attempt.error:
                    st.text(attempt.error)
            if visit.findings:
                with st.expander(f"Diagnostic findings · Visit {i}"):
                    raw(visit.findings)
    else:
        rows = result.reports[-1].evidence
        st.info("Saved evidence from synthesis. Operation history is unavailable in this replay.")
    for record_row in rows:
        obs = record_row.observation
        mode = "Simulated" if obs["mode"] == "simulation" else "Live"
        title = f"{record_row.id} · {obs['tool']} · {mode} · {obs['status']} · {obs['duration_ms']} ms"
        with st.expander(title, expanded=True):
            data = obs["data"]
            if obs["tool"] == "get_network_interfaces" and data.get("interfaces"):
                entries = [{"Interface": row.get("ifname"), "Operational state": row.get("operstate"),
                            "Flags": ", ".join(row.get("flags", [])),
                            "Assigned addresses": ", ".join(
                                a["local"] + (f"/{a['prefixlen']}" if "prefixlen" in a else "")
                                for a in row.get("addr_info", []) if "local" in a),
                            "MTU": row.get("mtu")} for row in data["interfaces"]]
                st.dataframe(entries, hide_index=True)
            elif obs["tool"] == "get_routing_table" and (tables := route_facts([record_row], "")):
                table = tables[0]
                default = "present" if table.default_present else "absent"
                st.text(f"Main IPv4 table · {len(table.entries)} entries · Default route {default}")
                entries = [{"Destination": r.get("dst"), "Gateway": r.get("gateway"),
                            "Interface": r.get("dev"), "Metric": r.get("metric"), "Type": r.get("type")}
                           for r in data["routes"]]
                if entries:
                    st.dataframe(entries, hide_index=True)
            else:
                raw(data)
            if obs["error"]:
                st.text(obs["error"])
            with st.expander("Original evidence JSON"):
                raw(record_row)


def passage(row, label):
    chunk = row.chunk
    with st.expander(f"{label} · Rank {chunk.rank} · Distance {chunk.cosine_distance:.3f}"):
        st.text(f"{chunk.source}  /  {chunk.section}")
        st.text(f"Chunk {chunk.id}")
        st.text(chunk.text)


def knowledge(record: Record):
    result = record.result
    st.caption("Lower cosine distance indicates a closer retrieval match. It is not diagnostic confidence.")
    if isinstance(result, OfflineReplay):
        st.info("Saved passages only. Query and retrieval timings were not recorded.")
        for source in result.reports[-1].sources:
            passage(source, source.id)
        return
    for i, visit in enumerate(result.knowledge, 1):
        st.markdown(f"**Retrieval {i} · {visit.strategy}**")
        if visit.search_query != visit.question:
            st.text("Original question: " + visit.question)
        st.text("Search query: " + visit.search_query)
        if visit.fallback:
            st.text(visit.fallback)
        if visit.retrieval:
            r = visit.retrieval
            st.text(f"Embedding {r.embedding_seconds:.3f} s  ·  Search {r.search_seconds:.3f} s  ·  Total {r.total_seconds:.3f} s")
        mapping = result.source_maps[i - 1] if i <= len(result.source_maps) else {}
        for source in visit.sources:
            passage(source, mapping.get(source.id, source.id))
        if visit.findings:
            with st.expander("Knowledge Agent interpretation"):
                raw(result.knowledge_findings[i - 1] if i <= len(result.knowledge_findings) else visit.findings)


def planning(record: Record):
    result = record.result
    if isinstance(result, OfflineReplay) or not result.plan or not result.plan.plan:
        st.info("No plan recorded in this result.")
        return
    plan = result.plan.plan
    st.text(f"{result.task_type.title()} · {plan.problem_description}")
    lines("Provisional hypotheses", plan.hypotheses)
    lines("Diagnostic objectives", plan.diagnostic_objectives)
    lines("Knowledge objectives", plan.knowledge_objectives)
    lines("Clarifications", plan.clarifications)
    lines("Limitations", plan.limitations)


def supervision(record: Record):
    result = record.result
    if not result.reports:
        st.info("No supervisor response was recorded.")
    for index, report in enumerate(result.reports):
        route = result.routing[index]
        proposal = route.request or report.decision
        previous = result.routing[index - 1] if index else None
        correction = previous and previous.action != "investigate"
        title = f"{'Correction' if correction else 'Synthesis'} {index + 1} · {route.action}"
        with st.expander(title, expanded=True):
            if proposal:
                st.text(f"Proposed action: {proposal.action}  ·  Proposal {'valid' if route.valid else 'rejected'}")
                st.text(proposal.reason)
                if proposal.information:
                    st.text("Operator input: " + proposal.information)
                if proposal.tool:
                    st.text(f"{proposal.tool}  ·  Host {proposal.host or '—'}  ·  Port {proposal.port or '—'}")
            else:
                for call in report.execution.invocations:
                    if call.proposed_decision:
                        st.text("Unparsed proposal")
                        raw(call.proposed_decision)
            st.text(f"Executed action: {route.action}  ·  Report validation: {report.validation_status or 'Not recorded'}")
            st.text(route.reason)
            if route.warning:
                st.text(route.warning)
            lines("Validation errors", report.errors)
            if report.decision_error:
                st.text(report.decision_error)
            for entry in report.execution.trace:
                if "Normalized" in entry:
                    st.text(entry)
            with st.expander("Original output · Unvalidated model text"):
                raw(report.original_report)
            with st.expander("Published report"):
                raw(report.report)
            with st.expander("References and coverage"):
                raw(report.citations)
                if report.interface_coverage:
                    raw(report.interface_coverage)
                if report.route_coverage:
                    raw([row.model_dump() for row in report.route_coverage])


def trace(record: Record):
    if record.events:
        with st.expander("Progress callback events"):
            st.text(event_log(record.events))
    with st.expander("Workflow trace", expanded=True):
        st.text("\n".join(record.result.trace) or NA)


def display(record: Record, visible: set[str]):
    summary(record)
    enabled = [(tab, display) for section, tab, display in zip(
        SECTIONS, TAB_NAMES, (activity, evidence, knowledge, planning, supervision, performance, trace))
        if section in visible]
    if enabled:
        st.subheader("Execution details")
        for tab, (_, render) in zip(st.tabs([name for name, _ in enabled]), enabled):
            with tab:
                render(record)
