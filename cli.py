"""Run a diagnostic directly or through the NetAssist MCP server."""

import argparse
import json
import sys
from collections.abc import Iterator

from config import DEFAULT_SCENARIO, SCENARIOS, TARGET_TOOLS, TOOLS, LiveConfig
from diagnostics.models import JsonValue
from diagnostics import network_tools
from diagnostics.simulator import simulate


def _json_object(value: str) -> dict[str, JsonValue]:
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a JSON object.") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object.")
    return parsed


def _add_mcp_commands(commands) -> argparse.ArgumentParser:
    mcp = commands.add_parser("mcp", help="discover and use the stdio MCP server")
    mcp.add_argument("--mode", choices=("simulation", "live"), default="simulation")
    mcp.add_argument("--scenario", choices=SCENARIOS)
    mcp.add_argument("--approve-target", action="append", default=[], metavar="HOST")
    mcp.add_argument("--timeout", type=int, metavar="SECONDS")
    actions = mcp.add_subparsers(dest="action", required=True)
    actions.add_parser("list-tools", help="list MCP tools")
    actions.add_parser("inspect-tool", help="show a tool description and schemas").add_argument("name")
    call = actions.add_parser("call", help="call one diagnostic tool")
    call.add_argument("name")
    call.add_argument("--arguments", type=_json_object, metavar="JSON")
    actions.add_parser("list-resources", help="list MCP resources")
    actions.add_parser("read-resource", help="read an MCP resource").add_argument("uri")
    actions.add_parser("list-prompts", help="list MCP prompts")
    prompt = actions.add_parser("get-prompt", help="render an MCP prompt")
    prompt.add_argument("name")
    prompt.add_argument("--arguments", type=_json_object, metavar="JSON")
    return mcp


async def _run_mcp(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from mcp import MCPError

    from mcp_layer.client import ToolCallError, call_diagnostic, connect, inspect_tool

    try:
        live = None
        if args.approve_target or args.timeout is not None:
            live = LiveConfig(
                frozenset(args.approve_target),
                network_tools.DEFAULT_CONFIG.timeout_seconds if args.timeout is None else args.timeout,
            )
        if args.action == "get-prompt" and any(
            not isinstance(value, str) for value in (args.arguments or {}).values()
        ):
            raise ValueError("Prompt argument values must be strings.")
        connection = connect(mode=args.mode, scenario=args.scenario, live=live)
    except ValueError as exc:
        parser.error(str(exc))

    failed = False
    try:
        # One connection per invocation. All operations inside it use MCP.
        async with connection as client:
            match args.action:
                case "list-tools":
                    tools = (await client.list_tools()).tools
                    result = {"tools": [{"name": tool.name, "description": tool.description} for tool in tools]}
                case "inspect-tool":
                    result = await inspect_tool(client, args.name)
                case "call":
                    result = await call_diagnostic(client, args.name, args.arguments)
                case "list-resources":
                    result = await client.list_resources()
                case "read-resource":
                    result = await client.read_resource(args.uri)
                case "list-prompts":
                    result = await client.list_prompts()
                case "get-prompt":
                    result = await client.get_prompt(args.name, args.arguments)
    except* (MCPError, ToolCallError, OSError, TimeoutError) as errors:
        # Transport task groups can wrap errors raised during startup or a call.
        for error in _leaf_errors(errors):
            print(f"MCP error: {error}", file=sys.stderr)
        failed = True

    if failed:
        return 1
    payload = result if isinstance(result, dict) else result.model_dump(mode="json", by_alias=True, exclude_none=True)
    print(json.dumps(payload, indent=2))
    return 1 if payload.get("status") == "error" else 0


def _leaf_errors(group: BaseExceptionGroup) -> Iterator[BaseException]:
    for error in group.exceptions:
        if isinstance(error, BaseExceptionGroup):
            yield from _leaf_errors(error)
        else:
            yield error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    diagnostic = commands.add_parser("diagnostics", help="run one diagnostic")
    diagnostic.add_argument("tool", choices=TOOLS)
    diagnostic.add_argument("--mode", choices=("simulation", "live"), default="simulation")
    diagnostic.add_argument("--scenario", choices=SCENARIOS)
    diagnostic.add_argument("--host")
    diagnostic.add_argument("--port", type=int)
    diagnostic.add_argument("--approve-target", action="append", default=[], metavar="HOST")
    diagnostic.add_argument("--timeout", type=int, metavar="SECONDS")
    mcp = _add_mcp_commands(commands)
    from rag.cli import add_commands, run as run_rag

    rag_commands = add_commands(commands)
    from agents.cli import add_commands as add_agent_commands

    add_agent_commands(commands)
    args = parser.parse_args(argv)

    if args.command in ("agent", "diagnose"):
        from agents.cli import main as run_agent

        return run_agent(args)

    if args.command in rag_commands:
        return run_rag(args)

    if args.command == "mcp":
        import uvloop

        try:
            return uvloop.run(_run_mcp(args, mcp))
        except KeyboardInterrupt:
            return 130

    if (args.tool in TARGET_TOOLS) != (args.host is not None):
        diagnostic.error("--host is required for ping, lookup and TCP, and forbidden for other tools.")
    if (args.tool == "check_tcp_port") != (args.port is not None):
        diagnostic.error("--port is required for the TCP check only.")

    if args.mode == "simulation":
        if args.approve_target or args.timeout is not None:
            diagnostic.error("--approve-target and --timeout require live mode.")
        result = simulate(args.scenario or DEFAULT_SCENARIO, args.tool, args.host, args.port)
    else:
        if args.scenario is not None:
            diagnostic.error("--scenario requires simulation mode.")
        try:
            config = LiveConfig(
                frozenset(args.approve_target),
                LiveConfig().timeout_seconds if args.timeout is None else args.timeout,
            )
        except ValueError as exc:
            diagnostic.error(str(exc))

        match args.tool:
            case "get_network_interfaces":
                result = network_tools.get_network_interfaces(config)
            case "get_routing_table":
                result = network_tools.get_routing_table(config)
            case "get_dns_configuration":
                result = network_tools.get_dns_configuration(config)
            case "ping_host":
                result = network_tools.ping_host(args.host, config)
            case "resolve_hostname":
                result = network_tools.resolve_hostname(args.host, config)
            case "check_tcp_port":
                result = network_tools.check_tcp_port(args.host, args.port, config)

    print(json.dumps(result, indent=2))
    return 1 if result["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
