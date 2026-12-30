"""Serializable workflow data. Runtime resources and the live allowlist stay outside it."""

from dataclasses import dataclass, field
from typing import Literal

from pydantic import Field

from agents.llm import LLMConfig
from agents.models import (
    AgentResult, Contract, DiagnosticConfig, DiagnosticFindings, DiagnosticResult, EvidenceRecord,
    KnowledgeFindings, KnowledgeResult,
    SourceRecord, Status, SupervisorDecision, TroubleshootingPlan, TroubleshootingReport, TaskOption, TaskType,
)
from config import Mode
from agents.references import LABEL
from agents.policy import classify_task, named_checks

# Planning (2), then twice tool rounds + summary (4), search + interpretation
# (2) and synthesis including a possible validation retry (2).
MAX_LLM_CALLS = 18


@dataclass(frozen=True)
class WorkflowConfig:
    """Trusted operator settings, shared by all visits in one investigation."""
    diagnostic: DiagnosticConfig = field(default_factory=DiagnosticConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    strategy: Literal["direct", "assisted"] = "direct"
    top_k: int = 3
    max_investigations: int = 2
    task: TaskOption = "auto"

    def __post_init__(self):
        if self.task not in ("auto", "inspection", "troubleshooting"):
            raise ValueError("Invalid task selection.")
        if self.strategy not in ("direct", "assisted") or type(self.top_k) is not int or not 1 <= self.top_k <= 5:
            raise ValueError("Use direct or assisted retrieval with top-k 1–5.")
        if type(self.max_investigations) is not int or not 1 <= self.max_investigations <= 2:
            raise ValueError("Use one or two diagnostic investigations.")


class Routing(Contract):
    action: Literal["finish", "investigate", "clarify", "blocked"]
    reason: str
    request: SupervisorDecision | None = None
    valid: bool = True
    warning: str | None = None


class Counters(Contract):
    investigations: int = 0
    mcp_calls: int = 0
    remaining_calls: int = 6
    rejected: int = 0
    agent_invocations: int = 0
    retrievals: int = 0
    llm_calls: int = 0
    llm_limit: int = MAX_LLM_CALLS
    nodes: list[str] = Field(default_factory=list)


def remap_findings(findings, mapping):
    """Map only complete local labels, including inline citations, in a copy."""
    def replace(value):
        if isinstance(value, str):
            return LABEL.sub(lambda match: mapping.get(match.group(), match.group()), value)
        if isinstance(value, list):
            return [replace(item) for item in value]
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        return value

    return type(findings).model_validate(replace(findings.model_dump()))


class WorkflowState(Contract):
    """LangGraph passes this state to nodes. Each node returns just its updates."""
    problem: str
    task_type: TaskType = "troubleshooting"
    model: str
    mode: Mode
    scenario: str | None
    strategy: str
    top_k: int
    context: int
    max_tokens: int
    llm_timeout: int
    temperature: float = 0
    probe_timeout: int | None = None
    max_investigations: int
    max_calls: int
    max_rounds: int
    tool_tokens: int = 128
    allowed_tools: list[str] = Field(default_factory=list)
    counters: Counters
    phase: str = "start"
    objective: str = ""
    focus: tuple[str, dict] | None = None
    routing: list[Routing] = Field(default_factory=list)
    plan: TroubleshootingPlan | None = None
    diagnostics: list[DiagnosticResult] = Field(default_factory=list)
    knowledge: list[KnowledgeResult] = Field(default_factory=list)
    reports: list[TroubleshootingReport] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    sources: list[SourceRecord] = Field(default_factory=list)
    evidence_maps: list[dict[str, str]] = Field(default_factory=list)
    source_maps: list[dict[str, str]] = Field(default_factory=list)
    diagnostic_findings: list[DiagnosticFindings | None] = Field(default_factory=list)
    knowledge_findings: list[KnowledgeFindings | None] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # Old saved runs have no separate assessment of collection completeness.
    investigation_complete: bool | None = None
    status: Status = "incomplete"
    termination: str = ""
    seconds: float = 0.0

    @classmethod
    def initial(cls, problem: str, config: WorkflowConfig):
        diagnostic, llm = config.diagnostic, config.llm
        return cls(problem=problem, task_type=classify_task(problem, config.task),
                   model=llm.model, mode=diagnostic.mode,
                   scenario=diagnostic.scenario, strategy=config.strategy, top_k=config.top_k,
                   context=llm.context, max_tokens=llm.max_tokens, llm_timeout=llm.timeout,
                   temperature=llm.temperature, probe_timeout=diagnostic.live.timeout_seconds if diagnostic.live else None,
                   max_investigations=config.max_investigations, max_calls=diagnostic.max_calls,
                   max_rounds=diagnostic.max_rounds, tool_tokens=diagnostic.tool_tokens,
                   allowed_tools=list(diagnostic.allowed_tools), counters=Counters(remaining_calls=diagnostic.max_calls))

    def record(self, node: str, result: AgentResult | None) -> dict:
        """Count actual calls, including failed dispatches and schema retries."""
        counts = self.counters.model_copy(deep=True)
        counts.nodes.append(node)
        trace = [*self.trace, f"{node} entered"]
        if result:
            counts.agent_invocations += 1
            counts.llm_calls += result.execution.llm_invocations
            trace.extend(result.execution.trace)
            trace.extend(result.errors)
            trace.extend(result.warnings)
        if isinstance(result, DiagnosticResult):
            counts.investigations += 1
            counts.mcp_calls += result.attempted_calls
            counts.remaining_calls -= result.attempted_calls
            counts.rejected += sum(row.status == "rejected" for row in result.requests)
        if isinstance(result, KnowledgeResult):
            counts.retrievals += int(result.retrieval_attempted)
        return {"phase": node, "counters": counts, "trace": trace}

    def collect(self, result: DiagnosticResult) -> dict:
        """Keep each local result intact and append every observation, even repeats."""
        if (result.mode, result.scenario) != (self.mode, self.scenario):
            raise ValueError("Diagnostic mode or scenario mismatch.")
        records, mapping = list(self.evidence), {}
        for row in result.evidence:
            mapping[row.id] = f"E{len(records) + 1}"
            records.append(row.model_copy(update={"id": mapping[row.id]}))
        findings = remap_findings(result.findings, mapping) if result.findings else None
        return {"diagnostics": [*self.diagnostics, result], "evidence": records,
                "evidence_maps": [*self.evidence_maps, mapping],
                "diagnostic_findings": [*self.diagnostic_findings, findings]}

    def retrieve(self, result: KnowledgeResult) -> dict:
        """Reuse unchanged chunks. Per-query ranks and distances stay in knowledge."""
        records, mapping = list(self.sources), {}
        for row in result.sources:
            old = next((s for s in records if s.chunk.id == row.chunk.id and s.chunk.text == row.chunk.text), None)
            if old is None:
                old = row.model_copy(update={"id": f"S{len(records) + 1}"})
                records.append(old)
            mapping[row.id] = old.id
        findings = remap_findings(result.findings, mapping) if result.findings else None
        return {"knowledge": [*self.knowledge, result], "sources": records,
                "source_maps": [*self.source_maps, mapping],
                "knowledge_findings": [*self.knowledge_findings, findings]}

    def missing_checks(self) -> set[str]:
        """An observed negative result counts as a completed check."""
        observed = {row.observation["tool"] for row in self.evidence if row.observation["status"] != "error"}
        return named_checks(self.problem) - observed

    def cumulative_diagnostic(self) -> DiagnosticResult:
        """Reconcile only a failed check explicitly resolved by a later observation."""
        requests, errors = [], []
        for visit, mapping in zip(self.diagnostics, self.evidence_maps):
            requests.extend(row.model_copy(update={"evidence_id": mapping.get(row.evidence_id)})
                            for row in visit.requests)
        for index, visit in enumerate(self.diagnostics):
            unresolved = list(visit.errors)
            for attempt in visit.requests:
                if attempt.status != "returned" or not attempt.error:
                    continue
                if any(check.name == attempt.name and check.arguments == attempt.arguments
                       and check.status == "returned" and not check.error
                       for later in self.diagnostics[index + 1:] for check in later.requests):
                    message = f"{attempt.name}: {attempt.error}"
                    if message in unresolved:
                        unresolved.remove(message)
            errors.extend(unresolved)
        return DiagnosticResult(model=self.model, task_type=self.task_type,
                                objective=self.problem, mode=self.mode, scenario=self.scenario,
                                evidence=self.evidence, requests=requests, errors=errors,
                                status="incomplete" if errors else "complete",
                                attempted_calls=self.counters.mcp_calls,
                                successful_calls=sum(d.successful_calls for d in self.diagnostics))
