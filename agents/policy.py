"""Operator restrictions and supervisor validation. Model text cannot grant access."""

import re
from dataclasses import replace

from config import TARGET_TOOLS, TOOLS, normalize_host, validate_port
from agents.models import DiagnosticConfig, SupervisorDecision, TaskOption, TaskType
from agents.references import labels_in


def classify_task(problem: str, task: TaskOption = "auto") -> TaskType:
    """Use the operator's intent, never a tool outcome or generated objective."""
    if task in ("inspection", "troubleshooting"):
        return task
    if task != "auto":
        raise ValueError("Use auto, inspection or troubleshooting.")
    problem = re.sub(r"\b(?:do not|don't)\s+(?:ping|probe|run|use|check|inspect)\b", "", problem, flags=re.I)
    if re.search(r"\b(?:why|troubleshoot|diagnose|investigate|fail(?:ed|s|ure|ing)?|"
                 r"unavailable|unreachable|broken|error|problem|timeout|refused|"
                 r"cannot|can't|unable|stopped|missing|slow|not|no longer|doesn't|"
                 r"disconnected|intermittent|unexpected|but|down)\b", problem, re.I):
        return "troubleshooting"
    if re.search(r"^\s*(?:please\s+)?(?:show|inspect|display|list|report|read|examine|"
                 r"check whether|check if|verify whether|is (?:a |the )?default gateway|"
                 r"(?:check|verify) (?:my |the )?(?:dns configuration|network interfaces?|"
                 r"routing table|ipv4 routing table|tcp port))\b", problem, re.I):
        return "inspection"
    return "troubleshooting"


def prohibited_checks(problem: str) -> set[str]:
    """Recognize direct prohibitions without treating them as required checks."""
    blocked = set()
    for clause in re.findall(r"\b(?:do not|don't|never|no|without)\s+([^.!?;\n]+)", problem, re.I):
        # A prohibition may name several operations, e.g. "no ping or TCP checks".
        blocked.update(check_names(clause))
        if re.search(r"\bping\b", clause, re.I):
            blocked.add("ping_host")
        if re.search(r"\binterfaces?\b", clause, re.I):
            blocked.add("get_network_interfaces")
        if re.search(r"\btcp checks?\b", clause, re.I):
            blocked.add("check_tcp_port")
    return blocked


def check_names(problem: str) -> set[str]:
    # These expressions recognize explicit check names, never infer authorization
    # for a target. They are evaluated on the operator's text before planning.
    requested = {tool for tool in TOOLS if re.search(rf"\b{tool}\b", problem, re.I)}
    for tool, pattern in (
            ("get_dns_configuration", r"\b(?:dns|resolver) (?:configuration|settings)\b"),
            ("resolve_hostname", r"\b(?:resolve|hostname resolution|name resolution|hostname lookup)\b"),
            ("get_routing_table", r"\b(?:routing table|ipv4 routes?|default gateway|default route)\b"),
            ("get_network_interfaces", r"\b(?:network interfaces?|interface inventory|inspect interfaces?|interface status)\b"),
            ("check_tcp_port", r"\b(?:tcp port|tcp connectivity|tcp connection)\b"),
            ("ping_host", r"\b(?:only ping|ping only)\b"),
    ):
        if re.search(pattern, problem, re.I):
            requested.add(tool)
    return requested


def named_checks(problem: str) -> set[str]:
    return check_names(problem) - prohibited_checks(problem)


def restrict(problem: str, policy: DiagnosticConfig) -> DiagnosticConfig:
    """Only narrow the trusted policy. Ambiguous 'only' requests need explicit scope."""
    names = set(policy.allowed_tools) - prohibited_checks(problem)
    if re.search(r"\bonly\b", problem, re.I):
        requested = named_checks(problem)
        if requested:
            names &= requested
        elif policy.allowed_tools == TOOLS:
            raise ValueError("Specify the permitted checks with --allowed-tools.")
    if not names:
        raise ValueError("No tools remain in the requested scope. Check --allowed-tools.")
    return replace(policy, allowed_tools=tuple(t for t in policy.allowed_tools if t in names))


def outside_scope(text: str, allowed: tuple[str, ...]) -> bool:
    """Screen recognizable advisory checks without turning prose into actions."""
    names = check_names(text)
    if re.search(r"\bping\b", text, re.I):
        names.add("ping_host")
    return not names <= set(allowed)


def follow_up(state, policy: DiagnosticConfig, request: SupervisorDecision) -> tuple[str, dict]:
    """One validated operation. Tool arguments must match the requested shape."""
    name = request.tool
    if not name:
        raise ValueError("Missing follow-up tool.")
    if name not in TOOLS:
        raise ValueError("Unsupported follow-up tool.")
    if name not in policy.allowed_tools:
        raise ValueError("Follow-up outside the permitted tool scope.")
    args = {}
    if name in TARGET_TOOLS:
        if not request.host:
            raise ValueError("Follow-up requires a host.")
        host = normalize_host(request.host)
        if policy.live:
            policy.live.authorize(host)
        elif not re.search(r"(?<![\w.-])" + re.escape(host) + r"(?![\w-]|\.\w)", state.problem, re.I):
            raise ValueError("Target needs operator clarification.")
        args["host"] = host
    elif request.host is not None:
        raise ValueError("Unexpected follow-up host.")
    if name == "check_tcp_port":
        validate_port(request.port)
        args["port"] = request.port
    elif request.port is not None:
        raise ValueError("Unexpected follow-up port.")
    if any(row.name == name and row.arguments == args and row.status == "returned" and not row.error
           for visit in state.diagnostics for row in visit.requests):
        raise ValueError("This check already returned evidence.")
    return name, args


def candidates(state, policy: DiagnosticConfig) -> tuple[str, ...]:
    """Narrow the proposal list. The dispatch layer still validates every argument."""
    if not state.counters.remaining_calls or len(state.diagnostics) >= state.max_investigations:
        return ()
    returned = [a for d in state.diagnostics for a in d.requests if a.status == "returned" and not a.error]
    complete = {a.name for a in returned if a.name not in TARGET_TOOLS}
    if len(policy.allowed_tools) < len(TOOLS):
        # Only suppress a repeat when one explicit dotted name was supplied and
        # it matches the completed lookup. Multiple names or ports need the
        # existing exact-argument check. This heuristic never grants access.
        hosts = set(re.findall(r"\b(?:[a-z0-9-]+\.)+[a-z0-9-]+\b", state.problem.lower()))
        if len(hosts) == 1:
            complete.update(a.name for a in returned if a.name in {"resolve_hostname", "ping_host"}
                            and a.arguments.get("host", "").lower().rstrip(".") in hosts)
        if re.search(r"\bonly\b", state.problem, re.I) and len(hosts) <= 1:
            complete.update(a.name for a in returned if a.name == "check_tcp_port")
    return tuple(name for name in policy.allowed_tools if name not in complete)


def validate_decision(request: SupervisorDecision, labels: set[str], evidence=()) -> None:
    """Validate action-specific fields independently of the JSON grammar."""
    if (labels_in(request.reason) | labels_in(request.information or "")) - labels:
        raise ValueError("Unknown citation in supervisory decision.")
    if not request.reason.strip():
        raise ValueError("Decision requires a reason.")
    if request.action != "investigate":
        if any(value is not None for value in (request.tool, request.host, request.port)) or request.retrieve:
            raise ValueError("Only an investigation can request a tool or retrieval.")
        if request.action == "clarify":
            validate_clarification(request, evidence)
        if request.action == "finish" and request.information:
            raise ValueError("A finish decision cannot request operator information.")
    elif not request.tool:
        raise ValueError("Missing follow-up tool.")
    elif request.information:
        raise ValueError("Use clarify for an operator question.")
    elif len(request.reason.split()) < 3:
        raise ValueError("Identify the missing evidence and why it matters.")


class RedundantClarification(ValueError):
    """A known observation or an out-of-scope repair, distinct from a malformed request."""


def validate_clarification(request: SupervisorDecision, evidence) -> None:
    """A clarification must request new operator input, not a repeat measurement."""
    text = (request.information or "").strip()
    if not text:
        raise ValueError("Clarification must identify the required operator information.")
    if re.search(r"\b(?:to (?:proceed with )?(?:fixing|repairing)|to (?:configure|repair|fix)|"
                 r"to (?:proceed with |establish |reach )?a definitive diagnosis)\b", request.reason, re.I):
        raise RedundantClarification("decision.reason asks for repair details or certainty. Ask only for information "
                                     "essential to answering the operator's diagnostic question.")
    if re.search(r"\b(?:no (?:further |additional )?(?:investigation|information|operator input|clarification)"
                 r" (?:is )?(?:needed|required|necessary)|all (?:requested )?checks (?:are |have been )?complete"
                 r"\b.*\bno (?:further |additional )?input)\b", request.reason, re.I):
        raise ValueError("decision.action is clarify but decision.reason says no further input or investigation is needed.")
    for row in evidence:
        observation = row.observation
        if observation["status"] == "error":
            continue
        data = observation["data"]
        known = row.id in labels_in(text) or (
            observation["tool"] == "get_dns_configuration" and data.get("nameservers") == []
            and re.search(r"\b(?:nameservers?|name servers?)\b", text, re.I)
            and re.search(r"\b(?:empty|missing|absence|absent|no|confirm|verify)\b", text, re.I)
        ) or (
            observation["tool"] == "resolve_hostname" and data.get("outcome") == "timeout"
            and re.search(r"\b(?:timeout|timed out)\b", text, re.I)
        ) or (
            observation["tool"] == "get_routing_table" and "routes" in data
            and re.search(r"\bdefault (?:route|gateway)\b", text, re.I)
        )
        if known and re.search(r"\b(?:confirm|verify|whether|is|are|did|was|does|has|missing|absent|empty)\b",
                               text, re.I):
            raise RedundantClarification(f"decision.information repeats an observation already available in {row.id}.")
    if not re.search(
            r"\?|^(?:please\s+)?(?:provide|specify|confirm|identify|clarify|describe|supply|select|"
            r"tell|state|which|what|where|when|whether|how|is|are|can|do|does)\b", text, re.I):
        raise ValueError("Clarification must ask for missing operator input, not restate an observation.")
