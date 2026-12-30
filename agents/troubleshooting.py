"""Independent planning and synthesis. The operator supplies handoff data."""

import json
import re
from time import perf_counter

from agents.context import check_delivery, prepare_messages
from agents.llm import LLMService, LLMValidationError, compact, input_text
from agents.models import (
    DiagnosticResult, KnowledgeResult, PlanContent, ReportContent, TroubleshootingPlan,
    TroubleshootingReport, SupervisedReport, SourceRecord, TaskOption,
)
from agents.policy import classify_task
from agents.prompts import plan_prompt, synthesis_prompt
from agents.references import (check_references, interface_coverage, problematic, route_facts,
                               present_tables, interface_facts, probe_facts)


def attribution_errors(report: ReportContent, evidence) -> list[str]:
    """Flag a few concrete overclaims observed in the local experiments.

    These checks supplement manual review of the cited passages.
    """
    fields = {"confirmed_observations": report.confirmed_observations,
              "technical_interpretation": report.technical_interpretation}
    if report.likely_diagnosis:
        fields["likely_diagnosis"] = [report.likely_diagnosis]
    claims = [claim for group in fields.values() for claim in group]
    errors = []
    dns_only = all(row.observation["tool"] in {"resolve_hostname", "get_dns_configuration"}
                   for row in evidence)
    for row in evidence:
        obs = row.observation
        if obs["tool"] == "get_network_interfaces" and any(
            re.search(r"\boperational state\b[^.!?]{0,45}\b(?:indicated|determined|shown|defined) "
                      r"by (?:the )?flags\b", claim.text, re.I)
            for claim in claims
        ):
            errors.append("Use operstate for operational state. Administrative and link flags are separate.")
        if dns_only and obs["tool"] == "resolve_hostname" and obs["data"].get("outcome") == "timeout":
            if report.likely_diagnosis and report.confidence == "high":
                errors.append("likely_diagnosis and confidence: a DNS timeout cannot establish a unique cause. "
                              "Use moderate or low confidence for a plausible explanation, or null if unsupported.")
            for field, group in fields.items():
                if any(re.search(r"\b(?:inability to reach|cannot reach|unable to reach|cannot contact) "
                                 r"(?:the |external |upstream )*dns servers?\b|"
                                 r"\b(?:dns servers?|resolver) (?:is |are )?unreachable\b|"
                                 r"\b(?:query|request) (?:never|did not) reach (?:the |a )?dns server\b",
                                 claim.text, re.I) for claim in group):
                    errors.append(f"{field}: a lookup timeout does not establish server unreachability "
                                  "or where a query or reply was lost. State only the observed outcome.")
            if any(re.search(r"\b(?:not due to|rules? out|excludes?) (?:a |the )?(?:network|firewall)\b",
                             claim.text, re.I) for claim in claims):
                errors.append("A DNS timeout and resolver configuration do not rule out network or firewall causes.")
        if obs["tool"] == "check_tcp_port" and obs["data"].get("outcome") == "refused":
            if any(re.search(r"\b(?:name|hostname|dns) resolution\b[^.!?]{0,45}"
                             r"\b(?:confirms|proves|establishes)\b[^.!?]{0,35}\b(?:reached|reachability|connectivity)\b",
                             claim.text, re.I) for claim in claims):
                errors.append("Name resolution alone does not establish reachability.")
            if report.likely_diagnosis and report.confidence == "high" and row.id in report.likely_diagnosis.references:
                errors.append("A TCP refusal alone cannot identify the rejecting device with high confidence.")
            # A service can be unavailable even when a middlebox rejects the
            # connection. Check the assertion itself, including moderate reports.
            for field, group in fields.items():
                # Each alternative has its own subject. In "no service is
                # listening ... or an intermediary is actively rejecting",
                # only the second clause describes the rejecting device.
                if any(re.search(r"\b(?:target|endpoint|host|server|service)\b.{0,80}"
                                 r"\b(?:actively |explicitly )(?:reject|refus)|"
                                 r"\b(?:target|endpoint|host|server|service) (?:is |was |has )?"
                                 r"(?:refus|reject)|\b(?:refused|rejected) by (?:the )?(?:target|server|service|host)\b",
                                 clause, re.I) for claim in group
                       for clause in re.split(r"\bor\b|[,;!?\n]", claim.text, flags=re.I)):
                    errors.append(f"{field}: TCP refusal does not establish which device rejected the connection. "
                                  f"Rewrite {field} itself. State the refusal without assigning it to the service. "
                                  "A missing listener or firewall/intermediary rejection is possible. "
                                  "Use null likely_diagnosis if uncertain. A caveat elsewhere is insufficient.")
        if obs["tool"] == "get_routing_table" and any(
            re.search(r"\bdefault (?:gateway|route)(?: \(0\.0\.0\.0/0\))?(?:, which)? "
                      r"(?:is )?(?:necessary|required|essential) for "
                      r"(?:all )?(?:external|internet)|\b(?:all|every) external (?:network|destination)s? "
                      r"(?:is|are) unreachable", text, re.I)
            for text in [*(claim.text for claim in claims), *report.limitations]
        ):
            errors.append("A missing default route does not exclude more specific routes.")
    return errors


PLACEHOLDERS = {"", "null", "none"}


def normalize_optional_lists(report: ReportContent) -> None:
    """Clean only standalone placeholders, after preserving the generated report."""
    for field in ("next_steps", "additional_information", "limitations"):
        values = getattr(report, field)
        setattr(report, field, [v for v in values if v.strip().casefold() not in PLACEHOLDERS])
    diagnosis = report.likely_diagnosis
    if (diagnosis is not None and diagnosis.text.strip().casefold() in PLACEHOLDERS
            and all(ref.strip().casefold() in PLACEHOLDERS for ref in diagnosis.references)):
        report.likely_diagnosis = None


def table_errors(report, tables) -> list[str]:
    """Check explicit claims about the observed table, not unobserved policy tables."""
    if not tables:
        return []
    text = " ".join([*report.limitations, *(claim.text for claim in report.confirmed_observations),
                     *(claim.text for claim in report.technical_interpretation)])
    if report.likely_diagnosis:
        text += " " + report.likely_diagnosis.text
    if re.search(r"\b(?:cannot|can't|does not|unable to|could not) (?:confirm|determine|establish|verify)"
                 r"[^.!?]{0,70}\bdefault (?:route|gateway)\b", text, re.I):
        return ["The observed IPv4 table establishes whether it contains a default route."]
    for table in tables:
        if not table.default_present and re.search(
                r"\bdefault (?:route|gateway) (?:is )?(?:present|configured|exists)\b", text, re.I):
            return ["The observed IPv4 table has no default route."]
        if table.default_present and re.search(
                r"\b(?:no|missing|absent) default (?:route|gateway)\b|"
                r"\bdefault (?:route|gateway) (?:is )?(?:absent|missing|not present)\b", text, re.I):
            return ["The observed IPv4 table contains a default route."]
    return []


def differing_observations(diagnostic: DiagnosticResult) -> list[str]:
    """Flag repeated checks of the same target with differing outcomes or status."""
    prior = {}
    differences = []
    args_by_id = {row.evidence_id: row.arguments for row in diagnostic.requests if row.evidence_id}
    for record in diagnostic.evidence:
        observation = record.observation
        if observation["status"] == "error":
            continue
        data = observation["data"]
        arguments = args_by_id.get(record.id, {k: data[k] for k in ("host", "port") if k in data})
        # Same tool with distinct targets must not be treated as contradictory.
        key = (observation["tool"], json.dumps(arguments, sort_keys=True))
        # Address lifetimes tick down between snapshots. Compare the network
        # configuration, not those counters or the envelope's probe duration.
        if observation["tool"] == "get_network_interfaces":
            data = json.loads(json.dumps(data))
            for interface in data.get("interfaces", []):
                for address in interface.get("addr_info", []):
                    address.pop("valid_life_time", None)
                    address.pop("preferred_life_time", None)
        outcome = (observation["status"], data.get("outcome", json.dumps(data, sort_keys=True)))
        if key in prior and prior[key][1] != outcome:
            differences.append(f"{prior[key][0]} and {record.id} differ for the same check; investigate timing or inconsistency.")
        prior[key] = (record.id, outcome)
    return differences


class TroubleshootingAgent:
    def __init__(self, llm: LLMService):
        self.llm = llm

    async def plan(self, problem: str, *, allowed_tools=None, task: TaskOption = "auto") -> TroubleshootingPlan:
        problem = input_text(problem)
        result = TroubleshootingPlan(model=self.llm.model, problem=problem, task_type=classify_task(problem, task))
        start = perf_counter()
        result.execution.trace.append("Troubleshooting planning started")
        try:
            instructions = plan_prompt(result.task_type)
            if allowed_tools:
                instructions += " Limit diagnostic objectives to: " + ", ".join(allowed_tools)
            result.plan = await self.llm.structured([
                {"role": "system", "content": instructions}, {"role": "user", "content": problem},
            ], result.execution, "planning", PlanContent, retries=1)
            if result.task_type == "inspection":
                result.plan.hypotheses = []
            if not result.plan.diagnostic_objectives or (
                    result.task_type == "troubleshooting" and not result.plan.knowledge_objectives):
                result.errors.append("Plan lacks diagnostic or knowledge objectives.")
            result.status = "incomplete" if result.errors else "complete"
        except Exception as exc:
            result.errors.append(f"{type(exc).__name__}: {exc}")
            result.status = "error"
        finally:
            result.execution.seconds = perf_counter() - start
            result.execution.trace.append(f"Planning finished ({result.status})")
        return result

    async def synthesize(
        self, problem: str, diagnostic: DiagnosticResult, knowledge: KnowledgeResult,
        plan: TroubleshootingPlan | None = None, *, supervise: bool = False,
        sources: list[SourceRecord] | None = None,
        follow_up_tools: tuple[str, ...] | None = None, feedback: str = "",
        task: TaskOption = "auto",
    ) -> TroubleshootingReport:
        problem = input_text(problem)
        # Validate handoffs again, including modes and source/observation mappings.
        diagnostic = DiagnosticResult.model_validate_json(diagnostic.model_dump_json())
        knowledge = KnowledgeResult.model_validate_json(knowledge.model_dump_json())
        if task == "auto" and plan:
            task = plan.task_type
        result = TroubleshootingReport(model=self.llm.model, problem=problem,
                                       task_type=classify_task(problem, task),
                                       mode=diagnostic.mode, scenario=diagnostic.scenario,
                                       evidence=diagnostic.evidence,
                                       sources=knowledge.sources if sources is None else sources)
        schema = SupervisedReport if supervise else ReportContent
        if supervise and follow_up_tools is not None:
            schema = SupervisedReport.for_tools(follow_up_tools, tuple(row.id for row in result.sources),
                                                 require_limit=result.task_type == "troubleshooting")
        start = perf_counter()
        result.execution.trace.append("Troubleshooting synthesis started")
        valid_evidence = {row.id for row in result.evidence if row.observation["status"] != "error"}
        evidence_labels = {row.id for row in result.evidence}
        source_labels = {row.id for row in result.sources}
        differences = differing_observations(diagnostic)
        inspection = result.task_type == "inspection"
        if not valid_evidence:
            result.errors.append("No successful or negative diagnostic observations supplied.")
        if not source_labels:
            result.errors.append("No retrieved knowledge supplied.")
        if diagnostic.status != "complete" or knowledge.status != "complete":
            result.errors.append("One or both handoffs are incomplete.")
            result.errors.extend(f"Diagnostic handoff: {error}" for error in diagnostic.errors)
            result.errors.extend(f"Knowledge handoff: {error}" for error in knowledge.errors)
        result.errors.extend(differences)
        result.route_coverage = route_facts(result.evidence, problem)
        if any(row.observation["tool"] == "get_routing_table" and row.observation["status"] == "ok"
               for row in result.evidence) and not result.route_coverage:
            result.errors.append("Missing or unreadable IPv4 route entries.")
        # A verified table summary is shorter and less ambiguous than a second
        # copy of all its rows. The raw table remains in the evidence payload.
        defaults = {t.evidence_id: t.default_present for t in result.route_coverage}
        objective = problem + " " + diagnostic.objective
        try:
            messages = prepare_messages(
                self.llm.config, result.execution, "synthesis", result.evidence, objective,
                lambda view: [
                {"role": "system", "content": synthesis_prompt(result.task_type, result.evidence, supervise)},
                {"role": "user", "content": compact({
                    "problem": problem, "mode": diagnostic.mode,
                    "evidence": view, "sources": [
                        {"id": row.id, "text": row.chunk.text} for row in result.sources
                    ], "limitations": result.errors,
                    **({"main_ipv4_default_present": defaults} if defaults else {}),
                    **({"permitted_follow_up_tools": follow_up_tools} if follow_up_tools is not None else {}),
                    **({"correction": feedback} if feedback else {}),
                })},
                ], schema=schema,
            )
            check_delivery(result, objective, result.evidence)
            can_correct = not result.errors
            try:
                response = await self.llm.structured(messages, result.execution, "synthesis", schema,
                                                     retries=0 if supervise else 1)
            except LLMValidationError as exc:
                if not supervise or exc.partial_report is None:
                    raise
                result.decision_error = str(exc)
                result.validation_retryable = True
                result.report = exc.partial_report
            else:
                if supervise:
                    result.decision = response.decision
                    result.report = ReportContent.model_validate(response.model_dump(exclude={"decision"}))
                else:
                    result.report = response
            report = result.report
            result.original_report = report.model_copy(deep=True)
            normalize_optional_lists(report)
            if result.original_report.likely_diagnosis is not None and report.likely_diagnosis is None:
                result.execution.trace.append("Normalized a placeholder-only likely_diagnosis to null.")
            if supervise:
                tools = {row.observation["tool"] for row in result.evidence}
                if tools <= {"get_dns_configuration", "resolve_hostname"} and any(
                    "tcp refusal" in line.lower() for line in report.limitations
                ):
                    result.errors.append("A TCP refusal is unrelated to the DNS evidence.")
                result.errors.extend(attribution_errors(report, result.evidence))
            result.errors.extend(table_errors(report, result.route_coverage))
            all_labels = evidence_labels | source_labels
            result.citations = check_references(report, all_labels, [
                (report.confirmed_observations, valid_evidence),
                (report.technical_interpretation, all_labels),
                (report.alternatives, all_labels),
                ([report.likely_diagnosis] if report.likely_diagnosis else [], valid_evidence | source_labels),
            ])
            if inspection and report.likely_diagnosis:
                result.errors.append("Inspection requires a null likely_diagnosis.")
            if inspection:
                report.alternatives = []
                report.next_steps = []
                report.additional_information = []
                # Keep the first relevant principle after validating all
                # original claims. Inventory facts have their own E citations.
                if result.route_coverage or any(
                    row.observation["tool"] == "get_network_interfaces" for row in result.evidence
                ):
                    report.technical_interpretation = report.technical_interpretation[:1]
            elif not report.limitations:
                result.errors.append("Troubleshooting requires a relevant limitation. "
                                     "Put one concrete unresolved uncertainty in limitations itself.")
            if inspection and any(re.search(r"\b(?:lo|loopback)\b.*\bUNKNOWN\b|\bUNKNOWN\b.*\b(?:lo|loopback)\b",
                                            line, re.I) for line in report.limitations):
                result.errors.append("Loopback UNKNOWN alone is not a fault or a limitation.")
            if inspection and any(re.search(r"\b(?:routing functionality|internet (?:access|connectivity)|"
                                            r"gateway reachability) (?:is |has been )?(?:confirmed|verified|present|working)\b",
                                            c.text, re.I) for c in report.technical_interpretation):
                result.errors.append("Configuration alone does not establish connectivity.")
            # Validate generated citations before substituting deterministic
            # inventory rows. Keep every original claim for audit.
            facts = present_tables(result.route_coverage)
            if inspection:
                facts = interface_facts(problem, result.evidence) + facts + probe_facts(result.evidence)
            if facts:
                replaced = {c.references[0] for c in facts}
                report.confirmed_observations = facts + [c for c in report.confirmed_observations
                                                         if not set(c.references) <= replaced]
            result.interface_coverage = interface_coverage(problem, result.evidence, report.confirmed_observations)
            if result.interface_coverage and result.interface_coverage.missing:
                result.errors.append("Incomplete interface findings: " + compact(result.interface_coverage.missing))
            if valid_evidence and not report.confirmed_observations:
                result.errors.append("Generated report omitted available diagnostic observations.")
            if not inspection and source_labels and not report.technical_interpretation:
                result.errors.append("Generated report omitted available technical interpretation.")
            if any(not set(claim.references) & source_labels for claim in report.technical_interpretation):
                result.errors.append("Technical interpretations require a retrieved source reference. "
                                     "Use only S references there. Put E observations only in confirmed_observations.")
            if report.likely_diagnosis:
                if report.likely_diagnosis.text.strip().casefold() in PLACEHOLDERS:
                    result.errors.append("A diagnosis with references must contain a meaningful claim.")
                refs = set(report.likely_diagnosis.references)
                if not refs & valid_evidence or not refs & source_labels:
                    result.errors.append("Likely diagnosis requires both diagnostic and technical references.")
            if not valid_evidence or not source_labels or differences or result.errors:
                if report.likely_diagnosis is not None or report.confidence != "low":
                    result.errors.append("Insufficient or conflicting inputs require low confidence and no likely diagnosis.")
            if problematic(result.citations):
                result.errors.append("Generated synthesis failed reference validation. Use only cited E IDs "
                                     "for observations and S IDs for technical principles.")
            if can_correct and result.errors and supervise:
                result.validation_retryable = True
            if result.errors:
                report.confidence = "low"
                if report.likely_diagnosis is not None:
                    report.likely_diagnosis = None
                    result.errors.append("Withheld the generated diagnosis because validation was incomplete.")
            result.status = "incomplete" if result.errors else "complete"
        except Exception as exc:
            result.validation_retryable = isinstance(exc, LLMValidationError)
            result.errors.append(f"{type(exc).__name__}: {exc}")
            result.status = "incomplete" if result.evidence or result.sources else "error"
        finally:
            result.validation_status = result.status
            result.execution.seconds = perf_counter() - start
            result.execution.trace.append(f"Synthesis finished ({result.status})")
        return result
