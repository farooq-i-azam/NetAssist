"""Real MCP integration tests over pipes to a separate NetAssist process."""

import asyncio
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import MCPError

from config import TOOLS, LiveConfig
from diagnostics.simulator import simulate
from mcp_layer.client import ToolCallError, call_diagnostic, connect, inspect_tool

pytestmark = pytest.mark.asyncio(loop_factories=["uvloop"])

ARGUMENTS = {
    "ping_host": {"host": "198.51.100.20"},
    "resolve_hostname": {"host": "example.com"},
    "check_tcp_port": {"host": "example.com", "port": 443},
}


def _server_pid() -> int:
    # Linux exposes subprocess identity without accessing SDK internals.
    parent = os.getpid()
    children = Path(f"/proc/{parent}/task/{parent}/children").read_text().split()
    matches = []
    for child in children:
        command = Path(f"/proc/{child}/cmdline")
        try:
            if b"mcp_layer.server" in command.read_bytes().split(b"\0"):
                matches.append(int(child))
        except FileNotFoundError:
            continue
    assert len(matches) == 1
    return matches[0]


async def test_discovery_schemas_and_clean_shutdown():
    async with connect() as client:
        pid = _server_pid()
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == set(TOOLS)
        for name, tool in tools.items():
            assert tool.description
            assert tool.annotations.read_only_hint is True
            assert tool.input_schema.get("properties", {}).keys() == ARGUMENTS.get(name, {}).keys()
            assert set(tool.input_schema.get("required", [])) == set(ARGUMENTS.get(name, {}))
            assert set(tool.output_schema["required"]) == {
                "tool", "mode", "status", "data", "error", "duration_ms",
            }
        tcp = await inspect_tool(client, "check_tcp_port")
        properties = tcp.input_schema["properties"]
        assert properties["host"]["type"] == "string"
        assert properties["port"]["type"] == "integer"
        assert (properties["port"]["minimum"], properties["port"]["maximum"]) == (1, 65535)
    assert not Path(f"/proc/{pid}").exists()


@pytest.mark.parametrize("scenario, ping, dns, tcp", [
    ("healthy_network", "reply", "resolved", "connected"),
    ("dns_failure", "reply", "timeout", "no_address"),
    ("missing_gateway", "no_route", "resolved", "connected"),
    ("disconnected_interface", "link_down", "timeout", "no_address"),
    ("service_unavailable", "reply", "resolved", "refused"),
])
async def test_all_tools_match_direct_stage_one(scenario, ping, dns, tcp):
    async with connect(scenario=scenario) as client:
        results = {}
        for name in TOOLS:
            arguments = ARGUMENTS.get(name, {})
            result = await call_diagnostic(client, name, arguments)
            assert result == simulate(scenario, name, **arguments)
            assert result["mode"] == "simulation"
            results[name] = result
        assert results["ping_host"]["data"]["outcome"] == ping
        assert results["resolve_hostname"]["data"]["outcome"] == dns
        assert results["check_tcp_port"]["data"]["outcome"] == tcp


async def test_invalid_arguments_and_structured_diagnostic_error():
    async with connect() as client:
        for arguments in (
            {"host": "example.com"}, {"host": "example.com", "port": 0},
            {"host": "example.com", "port": "443"}, {"host": "example.com", "port": True},
        ):
            reply = await client.call_tool("check_tcp_port", arguments)
            assert reply.is_error
            assert reply.structured_content is None
        with pytest.raises(ToolCallError, match="check_tcp_port"):
            await call_diagnostic(client, "check_tcp_port", {"host": "example.com"})

        invalid_host = await call_diagnostic(client, "resolve_hostname", {"host": "--help"})
        assert invalid_host["status"] == "error"
        assert "hostname" in invalid_host["error"]

        unsupported = await call_diagnostic(client, "ping_host", {"host": "localhost"})
        assert unsupported["status"] == "error"
        assert "No fixture evidence" in unsupported["error"]


async def test_live_authorization_is_fixed_at_launch():
    # A literal-IP lookup exercises authorization without issuing network traffic.
    async with connect(mode="live", live=LiveConfig(frozenset({"127.0.0.2"}))) as client:
        for host in ("127.0.0.1", "127.0.0.2"):
            allowed = await call_diagnostic(client, "resolve_hostname", {"host": host})
            assert allowed["mode"] == "live"
            assert allowed["data"]["addresses"] == [host]
        denied = await call_diagnostic(client, "resolve_hostname", {"host": "127.0.0.3"})
        assert denied["error"] == "Live target is not approved."

        reply = await client.call_tool("resolve_hostname", {
            "host": "127.0.0.3", "approved_targets": ["127.0.0.3"],
        })
        assert reply.is_error or reply.structured_content["error"] == "Live target is not approved."


async def test_resource_and_prompt_discovery_and_retrieval():
    async with connect(scenario="dns_failure") as client:
        resource, = (await client.list_resources()).resources
        assert str(resource.uri) == "network://configuration"
        assert resource.description
        item, = (await client.read_resource(str(resource.uri))).contents
        assert item.mime_type == "application/json"
        snapshot = json.loads(item.text)
        assert snapshot["mode"] == "simulation"
        for key, tool in [("interfaces", "get_network_interfaces"),
                          ("routes", "get_routing_table"), ("dns", "get_dns_configuration")]:
            assert snapshot[key] == await call_diagnostic(client, tool)

        prompt, = (await client.list_prompts()).prompts
        assert prompt.name == "diagnose_dns" and prompt.description
        assert [(arg.name, arg.required) for arg in prompt.arguments] == [("host", True)]
        message, = (await client.get_prompt(prompt.name, {"host": "example.com"})).messages
        assert "example.com" in message.content.text
        assert "resolve_hostname" in message.content.text


async def test_request_timeout_and_cleanup():
    async with connect() as client:
        pid = _server_pid()
        os.kill(pid, signal.SIGSTOP)
        try:
            with pytest.raises(MCPError, match="timed out"):
                await client.call_tool("get_routing_table", read_timeout_seconds=0.2)
        finally:
            os.kill(pid, signal.SIGCONT)
    assert not Path(f"/proc/{pid}").exists()


async def test_server_exit_surfaces_communication_error():
    async with connect() as client:
        pid = _server_pid()
        os.kill(pid, signal.SIGTERM)
        with pytest.raises(MCPError, match="(?i)clos"):
            async with asyncio.timeout(5):
                await client.list_tools()
    assert not Path(f"/proc/{pid}").exists()


async def test_cli_outputs_same_simulation_evidence():
    # Run the separate CLI entry point; it starts its own stdio MCP server.
    command = [
        sys.executable, "-m", "cli", "mcp", "--scenario", "dns_failure",
        "call", "resolve_hostname", "--arguments", '{"host":"example.com"}',
    ]
    process = await asyncio.to_thread(
        subprocess.run, command, capture_output=True, text=True, timeout=20, check=True,
    )
    assert json.loads(process.stdout) == simulate("dns_failure", "resolve_hostname", "example.com")
