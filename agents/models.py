"""JSON-compatible agent contracts, using Pydantic for handoff validation."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agents import DEFAULT_TOOL_TOKENS, TOOL_TOKEN_OPTIONS
from config import DEFAULT_SCENARIO, SCENARIOS, TARGET_TOOLS, TOOLS, LiveConfig, Mode
from diagnostics.models import Evidence, JsonValue
from rag.models import RetrievalResult, RetrievedChunk

Status = Literal["complete", "incomplete", "error"]
TaskType = Literal["inspection", "troubleshooting"]
TaskOption = Literal["auto", "inspection", "troubleshooting"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


@dataclass(frozen=True)
class DiagnosticConfig:
    """Operator-owned policy. No model output can change it."""
    mode: Mode = "simulation"
    scenario: str | None = None
    live: LiveConfig | None = None
    max_rounds: int = 3
    max_calls: int = 6
    tool_tokens: int = DEFAULT_TOOL_TOKENS
    allowed_tools: tuple[str, ...] = TOOLS

    def __post_init__(self):
        if self.live is not None and not isinstance(self.live, LiveConfig):
            raise ValueError("Live settings must be a validated LiveConfig.")
        if self.mode not in ("simulation", "live"):
            raise ValueError("Unknown diagnostic mode.")
        if self.mode == "simulation":
            if self.live is not None or self.scenario not in (None, *SCENARIOS):
                raise ValueError("Invalid simulation configuration.")
            object.__setattr__(self, "scenario", self.scenario or DEFAULT_SCENARIO)
        elif self.scenario is not None:
            raise ValueError("A scenario requires simulation mode.")
        elif self.live is None:
            object.__setattr__(self, "live", LiveConfig())
        if type(self.max_rounds) is not int or not 1 <= self.max_rounds <= 3:
            raise ValueError("Diagnostic rounds must be 1–3.")
        if type(self.max_calls) is not int or not 1 <= self.max_calls <= 6:
            raise ValueError("Diagnostic calls must be 1–6.")
        if type(self.tool_tokens) is not int or self.tool_tokens not in TOOL_TOKEN_OPTIONS:
            raise ValueError("Tool tokens must be 128, 256, 512 or 1024.")
        if (not isinstance(self.allowed_tools, tuple) or not self.allowed_tools
                or any(name not in TOOLS for name in self.allowed_tools)
                or len(set(self.allowed_tools)) != len(self.allowed_tools)):
            raise ValueError("Specify a nonempty list of distinct NetAssist tools.")


class Invocation(Contract):
    phase: str
    model: str
    seconds: float
    estimated_prompt_tokens: int | None = None
    context_limit: int | None = None
    generation_limit: int | None = None
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    load_seconds: float | None = None
    prompt_seconds: float | None = None
    generation_seconds: float | None = None
    generation_rate: float | None = None
    done_reason: str | None = None
    error: str | None = None
    proposed_decision: dict[str, JsonValue] | None = None


class EvidenceDelivery(Contract):
    """Per-request accounting. A blocked request has zero supplied bytes."""
    phase: str
    representation: Literal["full", "compacted", "blocked"]
    original_bytes: int
    model_bytes: int
    full_estimate: int
    estimated_prompt_tokens: int
    context_limit: int
    generation_limit: int
    omitted_fields: list[str] = Field(default_factory=list)


class InterfaceCoverage(Contract):
    """Checks on cited text, independent of the validity of the citation."""
    expected: list[str]
    mentioned: list[str]
    missing: dict[str, list[str]]


class Execution(Contract):
    seconds: float = 0.0
    llm_invocations: int = 0
    invocations: list[Invocation] = Field(default_factory=list)
    evidence_delivery: list[EvidenceDelivery] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)


class Claim(Contract):
    text: str = Field(min_length=1)
    references: list[str] = Field(min_length=1, max_length=6)


class CitationCheck(Contract):
    valid: list[str] = Field(default_factory=list)
    invalid: list[str] = Field(default_factory=list)
    unsupported: list[str] = Field(default_factory=list)
    note: str = "Reference checks establish label existence only. Review factual support separately."


class DiagnosticFindings(Contract):
    findings: list[Claim]
    unresolved: list[str]
    next_steps: list[str]


class KnowledgeFindings(Contract):
    technical_findings: list[Claim]
    possible_explanations: list[Claim]
    alternatives: list[Claim]
    follow_up: list[str]
    limitations: list[str]


class PlanContent(Contract):
    problem_description: str
    hypotheses: list[str]
    diagnostic_objectives: list[str]
    knowledge_objectives: list[str]
    clarifications: list[str]
    limitations: list[str]


class ReportContent(Contract):
    problem_summary: str
    confirmed_observations: list[Claim]
    technical_interpretation: list[Claim]
    likely_diagnosis: Claim | None
    alternatives: list[Claim]
    next_steps: list[str]
    additional_information: list[str]
    limitations: list[str]
    confidence: Literal["low", "moderate", "high"]


class SupervisorDecision(Contract):
    """One possible read-only check. Only the workflow may authorize it."""
    action: Literal["finish", "investigate", "clarify"]
    reason: str = Field(min_length=1, max_length=300)
    tool: str | None = None
    host: str | None = None
    port: int | None = None
    retrieve: bool = False
    information: str | None = None


class SupervisedReport(ReportContent):
    decision: SupervisorDecision

    @classmethod
    def for_tools(cls, names: tuple[str, ...], source_ids: tuple[str, ...] = (), *,
                  require_limit: bool = False) -> type["SupervisedReport"]:
        """Constrain native generation while retaining invalid proposals for audit.

        ChatOllama uses model_json_schema for JSON mode. Python separately checks
        each proposal against the trusted policy, including its argument values.
        """
        class ScopedReport(cls):
            @classmethod
            def model_json_schema(cls, *args, **kwargs):
                schema = super().model_json_schema(*args, **kwargs)
                if require_limit:
                    schema["properties"]["limitations"]["minItems"] = 1
                if source_ids:
                    # Technical content is generated from S passages. Keep
                    # the E/S claim contract for the diagnosis itself.
                    principle = schema["$defs"]["Claim"].copy()
                    fields = principle["properties"].copy()
                    fields["references"] = {**fields["references"], "items": {"enum": list(source_ids)}}
                    principle["properties"] = fields
                    schema["properties"]["technical_interpretation"]["items"] = principle
                # A null tool is valid for finish/clarify only. Use the native
                # schema for generation, then enforce all argument rules in Python.
                # Some JSON grammars compile oneOf branches independently.
                # Each branch must carry the common required fields itself.
                reason = {"type": "string", "minLength": 1, "maxLength": 300}
                branches = [
                    {"type": "object", "properties": {"action": {"const": "finish"},
                     "reason": reason, "tool": {"type": "null"}}, "required": ["action", "reason"]},
                    {"type": "object", "properties": {"action": {"const": "clarify"},
                     "reason": reason, "tool": {"type": "null"}, "information": {"type": "string", "minLength": 1}},
                     "required": ["action", "reason", "information"]},
                ]
                # Group by the MCP argument shape. A hostname lookup must not
                # be generated with a missing host or an unrelated port.
                for arguments, tools in (
                    ({}, [name for name in names if name not in TARGET_TOOLS]),
                    ({"host": {"type": "string", "minLength": 1}},
                     [name for name in names if name in TARGET_TOOLS and name != "check_tcp_port"]),
                    ({"host": {"type": "string", "minLength": 1},
                      "port": {"type": "integer", "minimum": 1, "maximum": 65535}},
                     [name for name in names if name == "check_tcp_port"]),
                ):
                    if tools:
                        branches.append({"type": "object", "properties": {
                            "action": {"const": "investigate"}, "reason": reason,
                            "tool": {"enum": tools}, **arguments, "retrieve": {"type": "boolean"}},
                            "required": ["action", "reason", "tool", *arguments],
                            "additionalProperties": False})
                # Avoid duplicating the parent properties and branch definitions
                # in the context estimate. The Pydantic contract still validates
                # the parsed response, including unknown fields.
                schema["$defs"]["SupervisorDecision"] = {"oneOf": branches}
                return schema

        return ScopedReport


class AgentResult(Contract):
    model: str
    # Older handoffs were all generated under the troubleshooting contract.
    task_type: TaskType = "troubleshooting"
    warnings: list[str] = Field(default_factory=list)
    origin: Literal["agent", "instructor_prepared"] = "agent"
    status: Status = "incomplete"
    errors: list[str] = Field(default_factory=list)
    execution: Execution = Field(default_factory=Execution)


class EvidenceRecord(Contract):
    id: str
    observation: Evidence
    origin: str = "MCP diagnostic result"


class ToolAttempt(Contract):
    name: str
    arguments: dict[str, JsonValue] | str
    status: Literal["returned", "failed", "rejected", "skipped"]
    evidence_id: str | None = None
    error: str | None = None
    seconds: float = 0.0


class DiagnosticResult(AgentResult):
    objective: str
    mode: Mode
    scenario: str | None
    approved_targets: list[str] = Field(default_factory=list)
    probe_timeout: int | None = None
    tool_tokens: int = 128
    allowed_tools: list[str] = Field(default_factory=list)
    requests: list[ToolAttempt] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    attempted_calls: int = 0
    successful_calls: int = 0
    findings: DiagnosticFindings | None = None
    interface_coverage: InterfaceCoverage | None = None
    citations: CitationCheck = Field(default_factory=CitationCheck)

    @model_validator(mode="after")
    def check_evidence(self):
        if (self.mode == "simulation" and self.scenario not in SCENARIOS) or (
            self.mode == "live" and self.scenario is not None
        ):
            raise ValueError("Invalid diagnostic scenario/mode.")
        ids = [record.id for record in self.evidence]
        if ids != [f"E{i}" for i in range(1, len(ids) + 1)]:
            raise ValueError("Evidence IDs must be unique, ordered E labels.")
        if any(record.observation["mode"] != self.mode for record in self.evidence):
            raise ValueError("Evidence mode differs from diagnostic result mode.")
        return self


class SourceRecord(Contract):
    id: str
    chunk: RetrievedChunk


class KnowledgeResult(AgentResult):
    question: str
    diagnostic_context: str | None = None
    strategy: Literal["direct", "assisted"]
    search_query: str
    fallback: str | None = None
    retrieval: RetrievalResult | None = None
    retrieval_attempted: bool = False
    sources: list[SourceRecord] = Field(default_factory=list)
    findings: KnowledgeFindings | None = None
    citations: CitationCheck = Field(default_factory=CitationCheck)

    @model_validator(mode="after")
    def check_sources(self):
        chunks = self.retrieval.results if self.retrieval else []
        if self.sources != [SourceRecord(id=f"S{i}", chunk=chunk)
                            for i, chunk in enumerate(chunks, 1)]:
            raise ValueError("Source mapping must match retrieved chunks.")
        return self


class TroubleshootingPlan(AgentResult):
    problem: str
    plan: PlanContent | None = None


class RouteCoverage(Contract):
    """One verified presentation per successful table, with its original E label."""
    evidence_id: str
    default_present: bool
    entries: list[str]
    presented: int = 0


class TroubleshootingReport(AgentResult):
    problem: str
    mode: Mode
    scenario: str | None
    evidence: list[EvidenceRecord]
    sources: list[SourceRecord]
    report: ReportContent | None = None
    decision: SupervisorDecision | None = None
    decision_error: str | None = None
    original_report: ReportContent | None = None
    validation_status: Status | None = None
    validation_retryable: bool = False
    interface_coverage: InterfaceCoverage | None = None
    route_coverage: list[RouteCoverage] = Field(default_factory=list)
    citations: CitationCheck = Field(default_factory=CitationCheck)
