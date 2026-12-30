"""Expose the Stage 1 diagnostics over MCP stdio."""

# TEACHING EDITION — Stage 2: NetAssist MCP server.
# This module exposes existing Stage 1 functions over the MCP protocol.
# It is a separate process, not an LLM and not an autonomous agent.
# The high-level SDK handles JSON-RPC and dispatch to registered functions.
# Six tools execute diagnostics; one resource returns a snapshot; one prompt
# renders instructions. Only comments have been added to the original code.
#
# Standard library: CLI parsing, JSON serialization, logging, stderr and
# Annotated (attaches validation metadata to a type annotation).
import argparse
import json
import logging
import sys
from typing import Annotated

# The Linux event loop used by this project. The MCP server uses it to run
# its asynchronous stdio entry point, as in the tested Stage 2 version.
import uvloop
# Official MCP Python SDK 2.x server class (not the older FastMCP API).
# ToolAnnotations describes tool behavior; Pydantic Field adds constraints
# used for input validation and schema generation.
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

# Import existing Stage 1 interfaces. The server is a thin adapter: live
# probes and simulated results are implemented elsewhere, not duplicated.
# Evidence is the common JSON-compatible TypedDict returned by both modes.
from config import DEFAULT_SCENARIO, SCENARIOS, LiveConfig, Mode, normalize_host
from diagnostics import network_tools
from diagnostics.models import Evidence
from diagnostics.simulator import simulate

# A resource URI is a protocol identifier, not an HTTP endpoint. This
# custom URI identifies the network configuration snapshot.
CONFIGURATION_URI = "network://configuration"


# 1. Construct and register the server's capabilities
# mode selects live vs. simulation; scenario selects the fixture; config
# contains immutable live policy (approved targets and timeout).
# This factory registers nested handlers and returns the configured server;
# it does not start listening or reading stdin yet.
def create_server(mode: Mode, scenario: str, config: LiveConfig) -> MCPServer:
    # Construct the named server object. Decorators below register Python
    # callables on this specific instance. Log level limits routine messages.
    server = MCPServer("NetAssist", log_level="WARNING")
    # Publish a read-only hint in the discovered tool metadata. This is a hint,
    # not an authorization mechanism. The actual functions and LiveConfig
    # provide the execution restrictions; probes may still send network traffic.
    read_only = ToolAnnotations(readOnlyHint=True)

    # MCPServer derives the argument schemas from the signatures and publishes
    # Evidence as structuredContent. Mode and approvals are fixed at launch.
    @server.tool(annotations=read_only)
    # 2. Tool 1 — Inspect network interfaces
    # The decorator above registers this callable under its function name.
    # Its docstring supplies a description; parameter annotations supply an
    # input schema; Evidence supplies the structured output contract.
    # The nested function closes over mode, scenario and config (a closure).
    # These settings are fixed by the caller at server startup, not part of
    # the tool's input schema. Other tool handlers follow the same pattern.
    def get_network_interfaces() -> Evidence:
        """Read interface names, link states and assigned addresses."""
        if mode == "simulation":
            # Read the selected fixture through the Stage 1 simulator. No real network
            # probe occurs in this branch.
            return simulate(scenario, "get_network_interfaces")
        # Otherwise delegate to the real Stage 1 interface inspector, which uses
        # Linux ip -j address. Return its Evidence unchanged.
        return network_tools.get_network_interfaces(config)

    @server.tool(annotations=read_only)
    # Tool 2 — Read the main IPv4 routing table (ip -j route in live mode).
    # No tool arguments are needed. A missing default route is an observation,
    # not necessarily a failed command. The agent must interpret the evidence.
    def get_routing_table() -> Evidence:
        """Read the main IPv4 routing table, including any default route."""
        if mode == "simulation":
            return simulate(scenario, "get_routing_table")
        return network_tools.get_routing_table(config)

    @server.tool(annotations=read_only)
    # Tool 3 — Inspect resolver settings. The live backend uses resolvectl
    # status, with a labeled /etc/resolv.conf fallback. This is configuration
    # evidence, not a proof that name resolution works.
    def get_dns_configuration() -> Evidence:
        """Read the system's DNS configuration and identify its source."""
        if mode == "simulation":
            return simulate(scenario, "get_dns_configuration")
        return network_tools.get_dns_configuration(config)

    @server.tool(annotations=read_only)
    # Tool 4 — Test ICMP reachability. host is a required string parameter.
    # The backend validates/authorizes live targets and performs a bounded
    # probe. A missing reply does not alone prove that a host is offline.
    def ping_host(host: str) -> Evidence:
        """Send one ICMP echo to an approved hostname or IP and report whether it replied."""
        if mode == "simulation":
            return simulate(scenario, "ping_host", host)
        return network_tools.ping_host(host, config)

    @server.tool(annotations=read_only)
    # Tool 5 — Resolve a hostname or handle an IP literal. The real backend
    # uses getent ahosts for names; it does not expose DNS response codes.
    # Simulation can distinguish timeout and NXDOMAIN fixture observations.
    def resolve_hostname(host: str) -> Evidence:
        """Look up addresses for an approved hostname or report that no address was found."""
        if mode == "simulation":
            return simulate(scenario, "resolve_hostname", host)
        return network_tools.resolve_hostname(host, config)

    @server.tool(annotations=read_only)
    # Tool 6 — Check one TCP connection attempt.
    # Annotated combines int with Pydantic Field metadata: strict integer,
    # greater than or equal to 1, less than or equal to 65535. The SDK can
    # publish these numeric bounds in the input schema and validate calls.
    # The Stage 1 backend still validates and authorizes the target. A TCP
    # connection result does not verify the application protocol (e.g. HTTPS).
    def check_tcp_port(host: str, port: Annotated[int, Field(strict=True, ge=1, le=65535)]) -> Evidence:
        """Attempt one TCP connection to an approved hostname or IP and port."""
        if mode == "simulation":
            return simulate(scenario, "check_tcp_port", host, port)
        return network_tools.check_tcp_port(host, port, config)

    # A fixed URI returns a snapshot assembled from the same evidence as the tools.
    # 3. Register a resource, not another tool
    # resources/list advertises the fixed URI and media type. resources/read
    # calls the registered resource handler, which returns JSON text. Resource
    # access is explicit: listing tools does not supply this content to an LLM.
    @server.resource(CONFIGURATION_URI, mime_type="application/json")
    # Assemble a snapshot from three existing handlers in the selected mode.
    # These are ordinary in-process Python calls, not three nested MCP requests.
    # Each observation retains its own status, data and error fields. In live
    # mode the read can perform three bounded inspections sequentially.
    def network_configuration() -> str:
        """Current interface, route and DNS configuration evidence."""
        return json.dumps({
            "mode": mode,
            "interfaces": get_network_interfaces(),
            "routes": get_routing_table(),
            "dns": get_dns_configuration(),
        })

    # A prompt renders instructions for the client. Retrieval runs no diagnostics.
    # 4. Register a reusable prompt template
    # prompts/list advertises its name and required host parameter;
    # prompts/get renders the prompt for supplied arguments. The SDK wraps the
    # returned string into a prompt message. No model inference occurs here.
    @server.prompt()
    # Normalize the hostname using Stage 1 validation and interpolate it into
    # a diagnostic checklist. This is not authorization to probe the host.
    # Retrieving a prompt runs zero diagnostics. A host application may later
    # send the rendered instructions to an LLM with the appropriate tools.
    def diagnose_dns(host: str) -> str:
        """Prepare an evidence-based DNS troubleshooting prompt for a hostname."""
        host = normalize_host(host)
        return (
            f"Investigate DNS resolution for {host}. Use resolve_hostname and "
            "get_dns_configuration. If appropriate, compare with reachability to an "
            "already approved IP. Distinguish an observed timeout, a negative DNS answer "
            "and a probe execution error. State what the evidence supports, identify "
            "missing evidence, and propose read-only next steps."
        )

    # Registration is finished. Return this configured MCPServer instance to
    # the caller. The registered closures retain their launch configuration.
    return server


# 5. Server process entry point
# Parse launch settings once, validate their combinations and construct the
# server. In usual operation the MCP client launches this module with
# python -m mcp_layer.server and passes these settings as arguments.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # Default to synthetic evidence. Live mode requires an explicit selection.
    # A scenario selects one of five supported simulation fixtures.
    parser.add_argument("--mode", choices=("simulation", "live"), default="simulation")
    parser.add_argument("--scenario", choices=SCENARIOS)
    # Allow repeated approval flags from the human/calling application when
    # launching a live server. They are not tool parameters and cannot be
    # extended by an LLM-generated tool call.
    parser.add_argument("--approve-target", action="append", default=[])
    parser.add_argument("--timeout", type=int)
    # Parse the arguments, then reject inconsistent combinations. The client
    # also performs checks, but the server must not rely only on the client.
    args = parser.parse_args()
    if args.mode == "simulation" and (args.approve_target or args.timeout is not None):
        parser.error("--approve-target and --timeout require live mode.")
    if args.mode == "live" and args.scenario is not None:
        parser.error("--scenario requires simulation mode.")
    # Create the immutable LiveConfig and validate it before serving requests.
    # frozenset deduplicates approved targets and prevents ordinary mutation.
    # If no timeout was supplied, retain the Stage 1 default. The configuration
    # class normalizes hosts and enforces its allowed timeout range.
    try:
        config = LiveConfig(
            frozenset(args.approve_target),
            network_tools.DEFAULT_CONFIG.timeout_seconds if args.timeout is None else args.timeout,
        )
    # Report invalid launch configuration through argparse and exit before
    # serving MCP requests.
    except ValueError as exc:
        parser.error(str(exc))

    # Stdout carries JSON-RPC messages. All process logging goes to stderr.
    # For stdio MCP, stdout is reserved for protocol messages. Diagnostic
    # logging must go to stderr; ordinary debug print() calls on stdout would
    # risk corrupting the JSON-RPC stream.
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    # Resolve the default scenario (healthy_network) when no scenario was
    # provided; the live-mode handlers do not use a simulation fixture.
    server = create_server(args.mode, args.scenario or DEFAULT_SCENARIO, config)
    # The locked Linux event loop also works with socket-pair writes restricted.
    # 6. Serve requests over stdin/stdout until the connection closes.
    # uvloop.run drives the SDK coroutine. The SDK receives framed requests,
    # dispatches to registered handlers and serializes responses. A manually
    # started stdio server may simply wait for protocol input; it is not a web
    # server listening on an HTTP port. The usual client manages its lifecycle.
    uvloop.run(server.run_stdio_async())


# Module entry guard: importing create_server for tests does not start the
# stdio server. Executing python -m mcp_layer.server invokes main().
if __name__ == "__main__":
    main()
