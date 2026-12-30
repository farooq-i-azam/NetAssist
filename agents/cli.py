"""Command-line boundary for independent agents and the LangGraph workflow."""

import argparse
import json
import sys
from pathlib import Path

from agents import DEFAULT_LLM_TIMEOUT, DEFAULT_REPORT_TOKENS, DEFAULT_TOOL_TOKENS, TOOL_TOKEN_OPTIONS
from config import SCENARIOS, LiveConfig


def add_commands(commands):
    agent = commands.add_parser("agent", help="run one independent specialized agent")
    roles = agent.add_subparsers(dest="role", required=True)
    diagnostic = roles.add_parser("diagnostic")
    knowledge = roles.add_parser("knowledge")
    troubleshooting = roles.add_parser("troubleshooting")
    stages = troubleshooting.add_subparsers(dest="operation", required=True)
    plan = stages.add_parser("plan")
    synthesize = stages.add_parser("synthesize")
    workflow = commands.add_parser("diagnose", help="run the LangGraph troubleshooting workflow")
    workflow.set_defaults(role="workflow")
    workflow.add_argument("--max-investigations", type=int, choices=(1, 2), default=2)
    for parser in (diagnostic, knowledge, plan, synthesize, workflow):
        parser.add_argument("question")
        parser.add_argument("--task", choices=("auto", "inspection", "troubleshooting"), default="auto")
        parser.add_argument("--model", choices=("gemma4:e4b", "qwen3:4b-instruct"))
        parser.add_argument("--max-tokens", type=int, default=DEFAULT_REPORT_TOKENS,
                            help="structured response ceiling (default: %(default)s)")
        parser.add_argument("--llm-timeout", type=int, default=DEFAULT_LLM_TIMEOUT)
        parser.add_argument("--context", type=int, default=4096)
        parser.add_argument("--temperature", type=float, default=0)
        parser.add_argument("--ollama-url")
        parser.add_argument("--output", type=Path, help="save full structured result as JSON")
        parser.add_argument("--format", choices=("json", "human"), default="json")
        parser.add_argument("--trace", action="store_true", help="print action trace to stderr")
    for parser in (diagnostic, workflow):
        parser.add_argument("--tool-tokens", type=int, choices=TOOL_TOKEN_OPTIONS, default=DEFAULT_TOOL_TOKENS,
                            help="independent tool-selection ceiling (default: %(default)s)")
        parser.add_argument("--allowed-tools", type=lambda names: tuple(n.strip() for n in names.split(",")),
                            help="comma-separated diagnostic tool names")
        parser.add_argument("--mode", choices=("simulation", "live"), default="simulation")
        parser.add_argument("--scenario", choices=SCENARIOS)
        parser.add_argument("--approve-target", action="append", default=[])
        parser.add_argument("--timeout", type=int, help="live probe timeout (seconds)")
        parser.add_argument("--max-rounds", type=int, default=3)
        parser.add_argument("--max-calls", type=int, default=6, help="total MCP dispatch limit")
    for parser in (knowledge, workflow):
        parser.add_argument("--strategy", choices=("direct", "assisted"), default="direct")
        parser.add_argument("--top-k", type=int, default=3)
    knowledge.add_argument("--diagnostic", type=Path, help="optional diagnostic result JSON")
    synthesize.add_argument("--diagnostic", type=Path, required=True)
    synthesize.add_argument("--knowledge", type=Path, required=True)
    synthesize.add_argument("--plan", type=Path)


async def run(args: argparse.Namespace):
    # Heavy model and MCP imports are confined to the agent branch.
    from agents.diagnostic import DiagnosticAgent
    from agents.knowledge import KnowledgeAgent
    from agents.llm import LLMConfig, LLMService
    from agents.models import DiagnosticConfig, DiagnosticResult, KnowledgeResult, TroubleshootingPlan
    from agents.troubleshooting import TroubleshootingAgent

    config = LLMConfig(
        **({"model": args.model} if args.model else {}),
        **({"url": args.ollama_url} if args.ollama_url else {}),
        context=args.context, temperature=args.temperature, max_tokens=args.max_tokens,
        timeout=args.llm_timeout,
    )
    if args.role in ("diagnostic", "workflow"):
        live = None
        if args.mode == "live":
            live = LiveConfig(frozenset(args.approve_target), 3 if args.timeout is None else args.timeout)
        elif args.approve_target or args.timeout is not None:
            raise ValueError("Target approval and probe timeout require live mode.")
        scope = {"allowed_tools": args.allowed_tools} if args.allowed_tools is not None else {}
        policy = DiagnosticConfig(args.mode, args.scenario, live, args.max_rounds, args.max_calls,
                                  tool_tokens=args.tool_tokens, **scope)
        if args.role == "workflow":
            from agents.workflow import diagnose
            from agents.state import WorkflowConfig

            settings = WorkflowConfig(policy, config, args.strategy, args.top_k, args.max_investigations, args.task)
            progress = (lambda message: print(message, file=sys.stderr, flush=True)) if args.trace else None
            return await diagnose(args.question, settings, progress=progress)
        return await DiagnosticAgent(LLMService(config)).run(args.question, policy, task=args.task)
    llm = LLMService(config)
    if args.role == "knowledge":
        diagnostic = DiagnosticResult.model_validate_json(args.diagnostic.read_text()) if args.diagnostic else None
        return await KnowledgeAgent(llm).run(args.question, diagnostic,
                                             strategy=args.strategy, top_k=args.top_k, task=args.task)
    troubleshooting = TroubleshootingAgent(llm)
    if args.operation == "plan":
        return await troubleshooting.plan(args.question, task=args.task)
    diagnostic = DiagnosticResult.model_validate_json(args.diagnostic.read_text())
    knowledge = KnowledgeResult.model_validate_json(args.knowledge.read_text())
    plan = TroubleshootingPlan.model_validate_json(args.plan.read_text()) if args.plan else None
    return await troubleshooting.synthesize(args.question, diagnostic, knowledge, plan, task=args.task)


def show_workflow(result):
    print(f"Workflow {result.status} | {result.task_type} | {result.mode} | {result.model} | {result.seconds:.2f}s")
    print(result.problem)
    if result.scenario:
        print(f"Simulation fixture: {result.scenario}")
    for row in result.evidence:
        observation = row.observation
        print(f"{row.id} {observation['tool']} ({observation['status']})")
    for source in result.sources:
        print(f"{source.id} {source.chunk.source} / {source.chunk.section}")
    if result.reports and result.reports[-1].report:
        report = result.reports[-1].report
        print(report.model_dump_json(indent=2))
    for error in result.errors:
        print(f"Limitation: {error}")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    counts = result.counters
    print(f"Agent invocations {counts.agent_invocations}, investigations {counts.investigations}, "
          f"MCP calls {counts.mcp_calls}, "
          f"retrievals {counts.retrievals}, LLM calls {counts.llm_calls}")
    print(f"Termination: {result.termination}")


def main(args: argparse.Namespace) -> int:
    import uvloop

    try:
        result = uvloop.run(run(args))
        payload = result.model_dump_json(indent=2)
        if args.output:
            if args.role == "workflow":
                args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
        if args.format == "json":
            print(payload)
        elif args.role == "workflow":
            show_workflow(result)
        else:
            print(f"Agent status: {result.status}; model: {result.model}")
            data = result.model_dump(mode="json")
            for key in ("task_type", "mode", "scenario", "objective", "question", "problem", "warnings",
                        "search_query", "fallback", "evidence", "sources", "findings",
                        "plan", "report", "errors", "citations", "interface_coverage"):
                if key in data and data[key] is not None:
                    print(f"\n{key.replace('_', ' ').title()}:")
                    print(data[key] if isinstance(data[key], str) else
                          json.dumps(data[key], ensure_ascii=False, indent=2))
            print(f"Elapsed {result.execution.seconds:.2f} s, LLM calls {result.execution.llm_invocations}")
        if args.trace and args.role != "workflow":
            for event in result.execution.trace:
                print(event, file=sys.stderr)
            for call in result.execution.invocations:
                print(f"{call.phase}: estimated {call.estimated_prompt_tokens}, "
                      f"actual prompt {call.prompt_tokens}, generated {call.generated_tokens}, "
                      f"limit {call.generation_limit}, context {call.context_limit}, "
                      f"{call.seconds:.2f} s, {call.done_reason or call.error}", file=sys.stderr)
        return {"complete": 0, "incomplete": 2, "error": 1}[result.status]
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Agent request failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
