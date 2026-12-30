"""Sequential LangGraph coordination of the three independently usable agents."""

import re
from dataclasses import replace
from time import perf_counter

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from agents.diagnostic import DiagnosticAgent, error_leaves
from agents.knowledge import KnowledgeAgent, transport_question
from agents.llm import LLMService, input_text
from agents.state import MAX_LLM_CALLS, Routing, WorkflowConfig, WorkflowState
from agents.troubleshooting import TroubleshootingAgent, differing_observations
from agents.policy import (RedundantClarification, candidates, follow_up, named_checks,
                           outside_scope, restrict, validate_decision)
from config import TOOLS
from mcp_layer.client import connect


class Resources:
    """One set of runtime handles per run, never serialized as graph state."""

    def __init__(self, config, llm, retriever, session, progress):
        self.config = config
        self.session = session
        self.progress = progress
        self.supervisor = TroubleshootingAgent(llm)
        self.diagnostic = DiagnosticAgent(llm)
        self.knowledge = KnowledgeAgent(llm, retriever=retriever)

    def announce(self, text):
        if self.progress:
            self.progress(text)


def stopped(state, errors, reason, *, preserved=False):
    """Keep previously collected data and prevent a provisional diagnosis escaping."""
    return {"status": "incomplete" if preserved or state.evidence or state.sources else "error",
            "termination": reason, "errors": errors or [reason], "focus": None}


def objective(problem, goals):
    """Preserve the entire operator question within the existing input limit."""
    text = problem
    for goal in goals:
        candidate = text + " " + goal
        if len(candidate.encode()) <= 1200:
            text = candidate
    return text


async def planning(state: WorkflowState, runtime: Runtime[Resources]) -> dict:
    runtime.context.announce(f"Planning node entered, task {state.task_type}")
    plan = await runtime.context.supervisor.plan(
        state.problem, task=state.task_type,
        allowed_tools=state.allowed_tools if len(state.allowed_tools) < len(TOOLS) else None)
    update = {**state.record("planning", plan), "plan": plan}
    if plan.status != "complete" or not plan.plan:
        return {**update, **stopped(state, plan.errors, "Planning failed.")}
    goals = plan.plan.diagnostic_objectives
    return {**update, "objective": objective(state.problem, goals)}


async def diagnostic(state: WorkflowState, runtime: Runtime[Resources]) -> dict:
    resources = runtime.context
    remaining = state.counters.remaining_calls
    resources.announce(f"Diagnostic node entered, investigation {len(state.diagnostics)+1} "
                       f"of {state.max_investigations}, {remaining} MCP calls remaining")
    policy = replace(resources.config.diagnostic, max_calls=remaining)
    result = await resources.diagnostic.run(state.objective, policy, focus=state.focus,
                                            session=resources.session, previous=state.evidence,
                                            task=state.task_type)
    update = {**state.record("diagnostic", result), **state.collect(result),
              "warnings": [*state.warnings, *result.warnings]}
    for attempt in result.requests:
        label = update["evidence_maps"][-1].get(attempt.evidence_id, "")
        resources.announce(f"{attempt.name} {attempt.status} {label}".strip())
    for entry in result.execution.evidence_delivery:
        resources.announce(f"{entry.phase}: {entry.representation} evidence, {entry.model_bytes} bytes")
    if not result.evidence or any(row.status == "failed" for row in result.requests):
        return {**update, **stopped(state, result.errors, "Diagnostic execution failed.",
                                    preserved=bool(result.evidence))}
    if any(row.representation == "blocked" for row in result.execution.evidence_delivery):
        return {**update, **stopped(state, result.errors, "Diagnostic context limit reached.", preserved=True)}
    if not result.findings:
        return {**update, **stopped(state, result.errors, "Diagnostic summary failed.", preserved=True)}
    return update


async def knowledge(state: WorkflowState, runtime: Runtime[Resources]) -> dict:
    resources = runtime.context
    if state.knowledge and (not state.routing[-1].request.retrieve or not state.diagnostics[-1].successful_calls):
        resources.announce("Knowledge node entered, reusing earlier passages")
        update = state.record("knowledge", None)
        update["trace"].append("Reused passages without another retrieval.")
        return update
    resources.announce(f"Knowledge node entered, strategy {state.strategy}")
    # The search uses the observed tool and outcome, not a guessed cause.
    # Complete records are passed separately to the interpretation call.
    topics = []
    for row in state.diagnostics[-1].evidence:
        obs = row.observation
        topic = obs["tool"].replace("_", " ")
        if obs["tool"] == "check_tcp_port":
            topic = "TCP connection on port " + str(obs["data"].get("port", ""))
        if obs["data"].get("outcome"):
            topic += " " + str(obs["data"]["outcome"])
        topics.append(topic)
    goals = [*topics, *state.plan.plan.knowledge_objectives]
    question = transport_question(state.diagnostics[-1].evidence) or objective(state.problem, goals)
    result = await runtime.context.knowledge.run(
        question, state.cumulative_diagnostic(), strategy=state.strategy, top_k=state.top_k,
        source_only=True, task=state.task_type)
    update = {**state.record("knowledge", result), **state.retrieve(result),
              "warnings": [*state.warnings, *result.warnings]}
    resources.announce(f"Retrieved {len(result.sources)} passages, {result.status}")
    if result.status != "complete" or not result.sources:
        return {**update, **stopped(state, [*state.cumulative_diagnostic().errors, *result.errors],
                                    "Knowledge handoff incomplete.")}
    return update


def route(state, policy, result, *, corrected=False):
    request = result.decision
    if result.decision_error:
        return Routing(action="blocked", reason=result.decision_error, valid=False), None
    if not request:
        return Routing(action="blocked", reason="Synthesis failed: " + "; ".join(result.errors), valid=False), None
    labels = {row.id for row in [*result.evidence, *result.sources]}
    try:
        validate_decision(request, labels, result.evidence)
    except ValueError as exc:
        # Give the existing correction a chance to resolve a bad proposal.
        # A second clarification on the same unresolved issue is ambiguous.
        if corrected and isinstance(exc, RedundantClarification):
            refusal = clarification_stop_blocker(state, policy, result)
            if not refusal:
                warning = "Rejected clarification: " + str(exc)
                return Routing(action="finish", request=request, valid=False, warning=warning,
                               reason="All requested checks are covered by the independently validated report. "
                                      "No further operator input is needed."), None
            return Routing(action="clarify", reason=f"{exc} Independent termination withheld. {refusal}",
                           request=request, valid=False), None
        return Routing(action="clarify", reason=str(exc), request=request, valid=False), None
    if request.action == "clarify":
        return Routing(action=request.action, reason=request.reason + " Operator input: " + request.information,
                       request=request), None
    if result.status == "complete" and (request.action == "finish" or state.task_type == "inspection"):
        if missing := state.missing_checks():
            return Routing(action="blocked", reason="Missing requested checks: " + ", ".join(sorted(missing)),
                           request=request, valid=False), None
        if request.action == "finish":
            return Routing(action="finish", reason=request.reason, request=request), None
        if named_checks(state.problem) and not result.report.additional_information:
            return Routing(action="clarify", reason="The requested inspection is complete.",
                           request=request, valid=False), None
    if not state.counters.remaining_calls and (request.action == "investigate" or result.status != "complete"):
        return Routing(action="blocked", reason="MCP call budget exhausted.", request=request), None
    if result.status != "complete":
        # Only a returned diagnostic error on the exact requested operation
        # can be resolved by another visit. Never retry transport or model errors.
        failed = [a for a in state.diagnostics[-1].requests if a.status == "returned" and a.error]
        if not (request.action == "investigate" and failed and all(a.name == request.tool for a in failed)
                and state.diagnostics[-1].errors == [f"{a.name}: {a.error}" for a in failed]
                and not result.citations.invalid and not result.citations.unsupported
                and not any(d.representation != "full" for d in result.execution.evidence_delivery)
                and not (result.interface_coverage and result.interface_coverage.missing)
                and not differing_observations(state.cumulative_diagnostic())):
            return Routing(action="blocked", reason="; ".join(result.errors), request=request), None
    if len(state.diagnostics) >= state.max_investigations:
        return Routing(action="blocked", reason="Investigation limit reached.", request=request), None
    try:
        focus = follow_up(state, policy, request)
    except ValueError as exc:
        return Routing(action="clarify", reason=str(exc), request=request, valid=False), None
    if result.status != "complete" and any(a.arguments != focus[1] for a in failed):
        return Routing(action="blocked", reason="Unresolved diagnostic error.", request=request), None
    return Routing(action="investigate", reason=request.reason, request=request), focus


def supported_stop(state, result):
    """A rejected route cannot certify a diagnosis. Require a complete, bounded
    investigation, a qualified report and coverage of every requested check.
    """
    report = result.report
    if result.status != "complete" or not report:
        return False
    checked = {e.observation["tool"] for e in state.evidence if e.observation["status"] != "error"}
    if state.task_type == "inspection":
        requested = named_checks(state.problem)
        return bool(requested) and requested <= checked and not report.likely_diagnosis
    if report.confidence == "high" or not report.limitations or not report.limitations[0].strip():
        return False
    if len(state.allowed_tools) == len(TOOLS):
        return False
    cited = {label for claim in report.confirmed_observations for label in claim.references}
    return (set(state.allowed_tools) <= checked and not state.missing_checks()
            and {e.id for e in state.evidence} <= cited)


def clarification_stop_blocker(state, policy, result) -> str | None:
    """Require positive evidence of a bounded answer for a redundant question.

    A valid reference is not proof of a causal claim. In particular, the
    confidence field cannot qualify an otherwise categorical diagnosis.
    """
    requested = named_checks(state.problem)
    if (not requested or requested != set(policy.allowed_tools)
            or set(state.allowed_tools) != requested or state.focus
            or candidates(state, policy) or not supported_stop(state, result)):
        return "The restricted scope, requested checks or report coverage are insufficient."
    # A confirmation mixed with another question is not demonstrably redundant.
    info = result.decision.information or ""
    if re.search(r"\b(?:and|also|but)\s+(?:please\s+)?(?:tell|provide|specify|what|which|how|when|why)\b",
                 info, re.I):
        return "The clarification also requests information beyond the known observation."
    diagnostic = state.cumulative_diagnostic()
    if (result.validation_status != "complete" or result.errors or state.errors
            or not state.knowledge or state.knowledge[-1].status != "complete"
            or not state.sources or diagnostic.errors or differing_observations(diagnostic)):
        return "An unresolved handoff, contradiction or validation failure remains."
    # Require the actual observations and their supporting handoffs. An
    # error, an omitted record or an unresolved request cannot be waived.
    if (any(row.observation["status"] == "error" for row in state.evidence)
            or any(row.status != "returned" or row.error for row in diagnostic.requests)):
        return "Diagnostic evidence includes an execution error."
    completed = {(row.evidence_id, row.name) for row in diagnostic.requests}
    if any((row.id, row.observation["tool"]) not in completed for row in state.evidence):
        return "The completed requests do not account for the evidence."
    # A returned lookup for another host does not satisfy a named target.
    targets = set(re.findall(r"\b(?:[a-z0-9-]+\.)+[a-z0-9-]+\b", state.problem.lower()))
    for row in diagnostic.requests:
        if "host" in row.arguments and (len(targets) != 1 or row.arguments["host"].lower().rstrip(".") not in targets):
            return "The requested target is ambiguous or has not been checked."
        if "port" in row.arguments and not re.search(rf"\b{row.arguments['port']}\b", state.problem):
            return "The checked port is not established by the request."
    for worker in [*state.diagnostics, *state.knowledge, result]:
        if (worker.status != "complete" or worker.errors or worker.citations.invalid or worker.citations.unsupported
                or any(d.representation != "full" for d in worker.execution.evidence_delivery)):
            return "A worker handoff is incomplete or evidence was reduced."
    report = result.report
    if not report.technical_interpretation or any(
        re.search(r"\?|\b(?:required|needed|missing|provide|specify)\b", text, re.I)
        for text in report.additional_information
    ):
        return "The technical answer or required information is incomplete."
    # A label alone is insufficient when the reported outcome reverses
    # a recorded observation. Check the explicit outcomes of scoped probes.
    for row in state.evidence:
        data = row.observation["data"]
        claims = " ".join(c.text for c in report.confirmed_observations if row.id in c.references)
        if data.get("outcome") in ("timeout", "refused") and re.search(
                r"\b(?:succeeded|successful|connected|resolved successfully|established a session)\b",
                claims, re.I):
            return "A confirmed observation contradicts the recorded probe outcome."
        if data.get("nameservers") == [] and re.search(
                r"\b(?:nameservers?|name servers?) (?:are |were )?(?:present|listed|configured)\b",
                claims, re.I) and not re.search(r"\b(?:no|zero|none|not)\b", claims, re.I):
            return "The report contradicts the empty nameserver list."
    if report.likely_diagnosis:
        text = report.likely_diagnosis.text
        if (not re.search(r"\b(?:may|might|could|likely|possible|plausible|suggests?|appears?|"
                          r"consistent with|compatible with)\b", text, re.I)
                or re.search(r"\b(?:definitely|certainly|proves?|conclusively|uniquely|"
                             r"which resulted in|ruled out|only possible cause)\b", text, re.I)):
            return "The diagnosis does not adequately qualify the causal claim."
    return None


async def synthesis(state: WorkflowState, runtime: Runtime[Resources]) -> dict:
    resources = runtime.context
    resources.announce("Synthesis node entered")
    policy = resources.config.diagnostic
    options = candidates(state, policy)
    if state.task_type == "inspection" and (requested := named_checks(state.problem)):
        options = tuple(name for name in options if name in requested)
    reports, routes, warnings = list(state.reports), list(state.routing), list(state.warnings)
    diagnostic = state.cumulative_diagnostic()
    collected = bool(state.evidence) and diagnostic.status == "complete" and not state.missing_checks()
    feedback = ""
    for attempt in range(2):
        result = await resources.supervisor.synthesize(
            state.problem, diagnostic, state.knowledge[-1], state.plan,
            supervise=True, sources=state.sources, follow_up_tools=options, feedback=feedback,
            task=state.task_type)
        # Only a new redundant clarification after correction is eligible.
        # Repeated requests for input keep the investigation unresolved.
        corrected = (attempt == 1 and routes[-1].action == "blocked"
                     and routes[-1].request is not None and routes[-1].request.action == "finish")
        decision, focus = route(state, policy, result, corrected=corrected)
        request = result.decision
        if request:
            resources.announce(f"Supervisor proposal: {request.action}, tool={request.tool}, "
                               f"host={request.host}, port={request.port}, retrieve={request.retrieve}. "
                               f"Reason: {request.reason}")
            if not decision.valid:
                resources.announce(decision.warning or "Rejected proposal: " + decision.reason)
        reports.append(result)
        warnings.extend(result.warnings)
        if decision.warning:
            warnings.append(decision.warning)
        routes.append(decision)
        if (not decision.valid and (result.decision_error or (request and request.action == "investigate"))
                and supported_stop(state, result)):
            warning = "Rejected proposal: " + decision.reason
            warnings.append(warning)
            decision = Routing(action="finish", reason="Requested checks complete. " + warning,
                               request=request, valid=False, warning=warning)
            routes[-1] = decision
            break
        # A report and a decision can both be wrong. Correct them in the
        # same call. A genuine request for operator input is a terminal route.
        bad_clarification = (collected and request and request.action == "clarify" and not decision.valid
                             and decision.action == "clarify")
        missing_tool = (request and request.action == "investigate" and not request.tool and options)
        can_retry = (result.validation_retryable and collected) or (
            result.status == "complete" and (bad_clarification or missing_tool))
        if attempt == 0 and can_retry and state.counters.llm_calls + result.execution.llm_invocations < state.counters.llm_limit:
            feedback = " ".join(result.errors[:2]) if result.report and result.errors else ""
            if bad_clarification:
                feedback += (" " + decision.reason + " Rewrite decision. If all requested checks are complete, "
                             "select finish. Ask only for essential missing operator input.")
            elif not feedback:
                feedback = decision.reason + " Choose finish if sufficient, clarify with required information, or name a permitted tool."
            feedback = feedback.strip()
            resources.announce("One corrective synthesis retry. " + feedback)
            continue
        break

    if result.report and len(policy.allowed_tools) < len(TOOLS):
        steps = result.report.next_steps
        result.report.next_steps = [step for step in steps if not outside_scope(step, policy.allowed_tools)]
        if len(steps) != len(result.report.next_steps):
            warnings.append("Removed out-of-scope recommendations from the published report.")
    errors = list(result.errors)
    status = result.status
    if decision.action != "finish":
        status = "incomplete"
        if not focus and not errors:
            errors.append(decision.reason)
        if result.report:
            result.report.likely_diagnosis = None
            result.report.confidence = "low"
    update = state.record("synthesis", result)
    for route_record in routes[len(state.routing):]:
        update["trace"].append("Supervisor proposal: " + str(route_record.request))
        if not route_record.valid:
            update["trace"].append(route_record.warning or "Rejected proposal: " + route_record.reason)
    if len(reports) - len(state.reports) == 2:
        first = reports[-2]
        update["counters"].llm_calls += first.execution.llm_invocations
        update["counters"].agent_invocations += 1
        update["trace"].append("Corrective retry after: " + routes[-2].reason)
    message = f"Routing decision: {decision.action}. {decision.reason}"
    resources.announce(message)
    update["trace"].append(message)
    return {**update, "reports": reports, "routing": routes, "warnings": warnings, "focus": focus,
            "investigation_complete": collected and not focus and not (decision.valid and decision.action == "clarify"),
            "objective": f"Only check {focus[0]} with {focus[1]}" if focus else state.objective,
            "status": status, "errors": errors, "termination": "" if focus else decision.reason}


def build_graph():
    graph = StateGraph(WorkflowState, context_schema=Resources)
    graph.add_node("planning", planning)
    graph.add_node("diagnostic", diagnostic)
    graph.add_node("knowledge", knowledge)
    graph.add_node("synthesis", synthesis)
    graph.add_edge(START, "planning")
    for node, successor in (("planning", "diagnostic"), ("diagnostic", "knowledge"), ("knowledge", "synthesis")):
        graph.add_conditional_edges(node, lambda state: "stop" if state.termination else "continue",
                                    {"continue": successor, "stop": END})
    graph.add_conditional_edges("synthesis", lambda state: "follow_up" if state.focus else "stop",
                                {"follow_up": "diagnostic", "stop": END})
    return graph.compile()


async def diagnose(problem: str, config: WorkflowConfig | None = None, *, llm=None, retriever=None,
                   connection=connect, progress=None) -> WorkflowState:
    config = config or WorkflowConfig()
    problem = input_text(problem)
    config = replace(config, diagnostic=restrict(problem, config.diagnostic))
    initial = WorkflowState.initial(problem, config)
    llm = llm or LLMService(config.llm, invocation_limit=MAX_LLM_CALLS, progress=progress)
    if llm.config != config.llm:
        raise ValueError("Workflow and LLM configurations must agree.")
    start = perf_counter()
    result = initial
    policy = config.diagnostic
    try:
        # Enter and exit in the same task. Graph nodes borrow this session.
        async with connection(mode=policy.mode, scenario=policy.scenario, live=policy.live) as session:
            resources = Resources(config, llm, retriever, session, progress)
            graph = build_graph()
            async for output in graph.astream(initial, context=resources, config={"recursion_limit": 10},
                                              stream_mode="values"):
                result = WorkflowState.model_validate(output)
            if not result.termination:
                raise RuntimeError("Graph stopped before a terminal decision.")
    except Exception as exc:
        detail = "; ".join(f"{type(err).__name__}: {err}" for err in error_leaves(exc))
        reason = f"Workflow failed: {detail}"
        result = result.model_copy(update=stopped(result, [*result.errors, reason], reason))
        if result.reports and result.reports[-1].report:
            result.reports[-1].report.likely_diagnosis = None
            result.reports[-1].report.confidence = "low"
    result.seconds = perf_counter() - start
    message = f"Workflow {result.status} in {result.seconds:.2f}s. {result.termination}"
    result.trace.append(message)
    if progress:
        progress(message)
    return result


if __name__ == "__main__":
    # Export the compiled topology without opening a session or creating a model.
    print(build_graph().get_graph().draw_mermaid())
