"""Diagnostic Agent: native model actions, real MCP observations and bounded execution."""

from contextlib import nullcontext
from time import perf_counter

from jsonschema import Draft202012Validator
from langchain_core.messages import AIMessage, ToolMessage

from agents.context import ContextLimitError, check_delivery, prepare_messages
from agents.llm import LLMService, compact, input_text
from agents.models import (
    DiagnosticConfig, DiagnosticFindings, DiagnosticResult, EvidenceRecord, ToolAttempt, TaskOption,
)
from agents.prompts import diagnostic_prompt, summary_prompt
from agents.policy import restrict, classify_task
from agents.references import check_references, interface_checklist, interface_coverage, problematic
from config import TOOLS
from mcp_layer.client import call_diagnostic, connect


def adapt_tools(discovered) -> list[dict]:
    """Translate actual MCP schemas to native ChatOllama function definitions."""
    return [
        {"type": "function", "function": {
            "name": tool.name, "description": tool.description or "",
            "parameters": tool.input_schema,
        }}
        for tool in discovered if tool.name in TOOLS
    ]


def error_leaves(error: BaseException):
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from error_leaves(child)
    else:
        yield error


def tool_messages(history: list, view: list[dict]) -> list:
    """Rebuild correlated tool responses from the selected view for this round."""
    observations = {row["id"]: row for row in view}
    messages = []
    for item in history:
        if isinstance(item, dict) and item["role"] == "user" and "previous" in item:
            previous = [row for row in view if row["id"].startswith("P")]
            messages.append({"role": "user", "content": compact({
                "objective": item["content"], "previous_observations": previous,
            })})
            continue
        if not isinstance(item, tuple):
            messages.append(item)
            continue
        attempt, call_id = item
        payload = {"status": attempt.status, "error": attempt.error}
        if attempt.evidence_id:
            payload["observation"] = observations[attempt.evidence_id]
        messages.append(ToolMessage(content=compact(payload), tool_call_id=call_id, name=attempt.name))
    return messages


class DiagnosticAgent:
    def __init__(self, llm: LLMService, *, connection=connect, call=call_diagnostic):
        self.llm = llm
        self.connection = connection
        self.call = call

    async def run(self, objective: str, config: DiagnosticConfig | None = None, *,
                  focus: tuple[str, dict] | None = None, session=None,
                  previous: list[EvidenceRecord] | None = None, task: TaskOption = "auto") -> DiagnosticResult:
        objective = input_text(objective)
        config = config or DiagnosticConfig()
        if session is None:
            config = restrict(objective, config)
        result = DiagnosticResult(
            model=self.llm.model, task_type=classify_task(objective, task),
            objective=objective, mode=config.mode, scenario=config.scenario,
            approved_targets=sorted(config.live.approved_targets) if config.live else [],
            probe_timeout=config.live.timeout_seconds if config.live else None,
            tool_tokens=config.tool_tokens, allowed_tools=list(config.allowed_tools),
        )
        start = perf_counter()
        result.execution.trace.append("Diagnostic Agent started")
        mode = {"mode": config.mode, "approved_targets": result.approved_targets}
        if len(config.allowed_tools) < len(TOOLS):
            mode["allowed_tools"] = result.allowed_tools
        history = [{"role": "system", "content": diagnostic_prompt(result.task_type)},
                    {"role": "user", "content": compact({"objective": objective, **mode})}]
        # Local E labels restart each visit. Prior observations use a separate
        # namespace and are included in the same budget as the tool history.
        prior = [row.model_copy(update={"id": f"P{i}"}) for i, row in enumerate(previous or [], 1)]
        if prior:
            history[1]["previous"] = True
        limited = False
        malformed_retried = False
        try:
            connection = nullcontext(session) if session is not None else self.connection(
                mode=config.mode, scenario=config.scenario, live=config.live)
            async with connection as client:
                tools = adapt_tools([t for t in (await client.list_tools()).tools if t.name in config.allowed_tools])
                if focus:
                    tools = [tool for tool in tools if tool["function"]["name"] == focus[0]]
                schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
                if not schemas:
                    raise RuntimeError("No NetAssist diagnostic tools discovered.")
                result.execution.trace.append("Discovered: " + ", ".join(schemas))
                for round_number in range(1, config.max_rounds + 1):
                    phase = f"tool round {round_number}"
                    try:
                        messages = prepare_messages(
                            self.llm.config, result.execution, phase, [*prior, *result.evidence], objective,
                            lambda view: tool_messages(history, view), tools=tools, budget=config.tool_tokens,
                        )
                    except ContextLimitError as exc:
                        # The shorter, tool-free summary can still fit without history.
                        result.errors.append(str(exc))
                        break
                    response = await self.llm.invoke(messages, result.execution, phase, tools=tools,
                                                     budget=config.tool_tokens)
                    invalid = response.invalid_tool_calls
                    for call in invalid:
                        result.requests.append(ToolAttempt(
                            name=call.get("name") or "(invalid)", arguments=call.get("args") or "",
                            status="rejected", error="Malformed native tool call.",
                        ))
                        result.errors.append("Malformed native tool call.")
                    ids = [call.get("id") for call in response.tool_calls]
                    bad_ids = any(not identifier for identifier in ids) or len(ids) != len(set(ids))
                    if bad_ids:
                        for call in response.tool_calls:
                            result.requests.append(ToolAttempt(name=call["name"], arguments=call["args"],
                                status="rejected", error="Missing or duplicate tool call ID."))
                        result.errors.append("Missing or duplicate tool call ID.")
                    if not response.tool_calls or bad_ids:
                        if (invalid or bad_ids) and not malformed_retried and round_number < config.max_rounds:
                            malformed_retried = True
                            history.append({"role": "user", "content":
                                             "Malformed tool request. Use valid native tool arguments."})
                            continue
                        break
                    # Preserve assistant tool IDs so tool messages correlate correctly.
                    history.append(AIMessage(content=response.content, tool_calls=response.tool_calls))
                    for call in response.tool_calls:
                        attempt = await self._execute(client, call, schemas, config, result, focus)
                        history.append((attempt, call["id"]))
                        if attempt.status == "failed":
                            break
                    if attempt.status == "failed":
                        break
                    # A focused visit has only one approved operation.
                    if focus and result.attempted_calls:
                        break
                    if result.attempted_calls >= config.max_calls or round_number == config.max_rounds:
                        limited = True
                        result.errors.append("Diagnostic execution budget reached.")
                        break
            if not result.evidence:
                result.errors.append("No diagnostic evidence returned.")
            else:
                checklist = interface_checklist(objective, result.evidence)
                instructions = summary_prompt(result.task_type, result.evidence, bool(checklist))
                summary_messages = prepare_messages(
                    self.llm.config, result.execution, "diagnostic summary", result.evidence, objective,
                    lambda view: [
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": compact({
                            "objective": objective, "mode": config.mode, "evidence": view,
                            "errors": result.errors, "budget_reached": limited,
                            "copy_each_line_into_findings": checklist,
                        })},
                    ], schema=DiagnosticFindings,
                )
                result.findings = await self.llm.structured(
                    summary_messages, result.execution, "diagnostic summary", DiagnosticFindings,
                )
                result.interface_coverage = interface_coverage(objective, result.evidence, result.findings.findings)
                if result.interface_coverage and result.interface_coverage.missing:
                    result.errors.append("Incomplete interface findings: " + compact(result.interface_coverage.missing))
                allowed = {record.id for record in result.evidence}
                result.citations = check_references(result.findings, allowed,
                                                    [(result.findings.findings, allowed)])
                if problematic(result.citations) or not result.findings.findings:
                    result.errors.append("Generated findings failed evidence reference validation.")
            check_delivery(result, objective, [*prior, *result.evidence])
            result.status = "incomplete" if result.errors else "complete"
        except Exception as exc:
            # The MCP context closes even on transport or inference failures.
            if isinstance(exc, BaseExceptionGroup):
                result.errors.extend(str(error) for error in error_leaves(exc))
            else:
                result.errors.append(f"{type(exc).__name__}: {exc}")
            result.status = "incomplete" if result.evidence else "error"
        finally:
            result.execution.seconds = perf_counter() - start
            result.execution.trace.append(f"Diagnostic Agent finished ({result.status})")
        return result

    async def _execute(self, client, call, schemas: dict, config: DiagnosticConfig,
                       result: DiagnosticResult, focus: tuple[str, dict] | None) -> ToolAttempt:
        name, arguments = call["name"], call["args"]
        attempt = ToolAttempt(name=name, arguments=arguments, status="rejected")
        result.requests.append(attempt)
        start = perf_counter()
        try:
            if result.attempted_calls >= config.max_calls:
                attempt.status, attempt.error = "skipped", "Tool-call budget exhausted."
            elif focus and (result.attempted_calls or (name, arguments) != focus):
                attempt.error = "Request outside the approved follow-up."
            elif name not in schemas:
                attempt.error = "Unknown or undiscovered diagnostic tool."
            else:
                # Validate the discovered schema, then let the server enforce
                # its own validation and immutable live target allowlist.
                schema = {**schemas[name], "additionalProperties": False}
                failures = list(Draft202012Validator(schema).iter_errors(arguments))
                if failures:
                    attempt.error = "Invalid arguments for discovered schema: " + failures[0].message
                else:
                    result.attempted_calls += 1
                    attempt.status = "failed"
                    observation = await self.call(client, name, arguments)
                    if observation["mode"] != config.mode:
                        raise RuntimeError("MCP observation mode mismatch.")
                    record = EvidenceRecord(id=f"E{len(result.evidence) + 1}", observation=observation)
                    result.evidence.append(record)
                    attempt.status, attempt.evidence_id = "returned", record.id
                    if observation["status"] == "error":
                        attempt.error = observation["error"] or "Diagnostic execution error."
                    else:
                        result.successful_calls += 1
            if attempt.error:
                result.errors.append(f"{name}: {attempt.error}")
        except Exception as exc:
            attempt.error = f"{type(exc).__name__}: {exc}"
            result.errors.append(f"{name}: {attempt.error}")
        finally:
            attempt.seconds = perf_counter() - start
            result.execution.trace.append(f"{name}: {attempt.status}" +
                                          (f" ({attempt.evidence_id})" if attempt.evidence_id else ""))
        return attempt
