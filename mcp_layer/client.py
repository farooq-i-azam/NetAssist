"""Connect to a NetAssist subprocess using the MCP v2 high-level client."""

# Stage 2: reusable MCP client adapter.
# This module hides transport and structured result plumbing from cli.py
# and examples/mcp_agent_demo.py. It does not use an LLM or perform network probes.
# The MCP SDK owns protocol framing, server launch and connection cleanup.
# Study connect(), inspect_tool() and call_diagnostic().
import sys
from pathlib import Path

# Current official MCP SDK 2.x high-level client API. Client manages the
# connection; StdioServerParameters describes the subprocess to launch.
from mcp import Client, StdioServerParameters
# Tool represents a discovered tool definition, including its metadata
# and schemas. It is not the Python function registered on the server.
from mcp.types import Tool
# Pydantic performs runtime validation of structured tool results against
# our Evidence type. ValidationError reports a schema mismatch.
from pydantic import TypeAdapter, ValidationError

# Reuse Stage 1 configuration and result contracts rather than defining
# new, incompatible models for MCP.
from config import SCENARIOS, LiveConfig, Mode
from diagnostics.models import Evidence, JsonValue

# Resolve the project root from this file's absolute path. client.py lives
# under mcp_layer/, so parents[1] is NetAssist/. Using an explicit working
# directory helps the subprocess locate config.py and project packages.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Evidence is a TypedDict (not a Pydantic BaseModel). TypeAdapter creates
# an explicit runtime validator for that type, including its required
# fields, allowed status/mode values and JSON-compatible data.
EVIDENCE_ADAPTER = TypeAdapter(Evidence)


# 1. Application-level error type
# Separates invalid/failed MCP calls from legitimate diagnostic results.
# A failed reachability test can be a successful protocol operation.
class ToolCallError(Exception):
    """The MCP call failed or its response did not contain diagnostic evidence."""


# 2. Construct the MCP client
# The * makes the remaining parameters keyword-only. Mode is simulation
# unless explicitly requested; scenario selects a JSON fixture; live holds
# immutable live-mode policy. A None value means the caller omitted it.
# This ordinary function returns a Client; it does not open the connection
# itself. The calling code uses async with connect(...) as client.
def connect(
    *, mode: Mode = "simulation", scenario: str | None = None, live: LiveConfig | None = None,
) -> Client:
    """Return an SDK client to use with async with, one subprocess per context."""
    # Reject incompatible settings at the client boundary, before creating a
    # subprocess. The server independently validates its startup settings.
    if mode not in ("simulation", "live"):
        raise ValueError("Unknown diagnostic mode.")
    if scenario is not None and (mode != "simulation" or scenario not in SCENARIOS):
        raise ValueError("Choose a supported scenario in simulation mode.")
    if live is not None and mode != "live":
        raise ValueError("Live configuration requires live mode.")

    # Build the argument vector for the child process, equivalent to:
    # <current python> -m mcp_layer.server --mode simulation
    # Using a list rather than a shell command avoids shell interpolation.
    args = ["-m", "mcp_layer.server", "--mode", mode]
    # Pass a scenario only when explicitly supplied. Otherwise the server
    # chooses its configured default scenario.
    if scenario is not None:
        args.extend(["--scenario", scenario])
    # Use the caller's validated live policy, or create default settings.
    # The default timeout also determines the client's read timeout.
    config = live or LiveConfig()
    # Pass live timeout and approved targets as server startup arguments, not
    # as model-controlled diagnostic tool arguments. Sorting gives stable
    # argument order; repeated --approve-target flags convey the allowlist.
    if mode == "live":
        args.extend(["--timeout", str(config.timeout_seconds)])
        for target in sorted(config.approved_targets):
            args.extend(["--approve-target", target])

    # The SDK owns the process, stdio framing, handshake and shutdown.
    # A configuration resource read can run three bounded probes in sequence.
    # sys.executable is the Python interpreter running this client (normally
    # NetAssist/.venv/bin/python), so the server uses the same dependencies.
    # The SDK launches the server and uses its stdin/stdout for JSON-RPC.
    # No TCP port or HTTP URL is needed for this MCP stdio transport.
    transport = StdioServerParameters(command=sys.executable, args=args, cwd=PROJECT_ROOT)
    # Return the configured SDK client. The read timeout permits three bounded
    # probes in the configuration resource plus overhead (14 s by default).
    # It is a client read budget, not the LLM inference timeout. Entering the
    # async context establishes the connection; exiting releases it.
    return Client(transport, read_timeout_seconds=3 * config.timeout_seconds + 5)


# 3. Discover and inspect a specific registered tool
# Requires a connected client. await allows the event loop to wait for the
# MCP response without a busy loop. The return type is a metadata object.
async def inspect_tool(client: Client, name: str) -> Tool:
    """Find one tool's description and schemas through MCP discovery."""
    # Issue the protocol tools/list operation. NetAssist's six tools fit on the
    # returned page. A larger paginated server would require cursor handling.
    page = await client.list_tools()
    # Search the returned tool metadata by exact name; do not call the server's
    # Python handler directly. Raise a clear error if discovery lacks the name.
    for tool in page.tools:
        if tool.name == name:
            return tool
    raise ToolCallError(f"Unknown MCP tool: {name}")


# 4. Invoke a diagnostic tool through MCP
# name and arguments are supplied by the CLI user or the LLM-powered host.
# JsonValue defines the allowed JSON-compatible argument types.
# Return Evidence only after the server's response has been validated.
async def call_diagnostic(
    client: Client, name: str, arguments: dict[str, JsonValue] | None = None,
) -> Evidence:
    """Read the typed structured result while preserving diagnostic status."""
    # Send tools/call to the connected server. The SDK serializes the arguments,
    # handles request/response correlation and returns a tool-result object.
    # The server selects the registered handler and runs the actual operation.
    response = await client.call_tool(name, arguments)
    # An MCP tool-level failure (e.g. invalid arguments) is not the same as a
    # negative observation in an otherwise valid diagnostic result. Collect
    # any textual error content and convert it to our ToolCallError.
    if response.is_error:
        detail = " ".join(item.text for item in response.content if item.type == "text")
        raise ToolCallError(detail or f"MCP tool call failed: {name}")
    # Validate the structured content, rather than parsing human-oriented
    # text output. Strict validation avoids accepting unwanted coercions.
    try:
        # The SDK exposes MCP structuredContent as structured_content in Python.
        # Expected fields: tool, mode, status, data, error, duration_ms.
        # A valid result can carry status ok, negative or error.
        result = EVIDENCE_ADAPTER.validate_python(response.structured_content, strict=True)
    # Missing fields, wrong types or invalid values must not be treated as
    # reliable diagnostic evidence. Chain the original exception for debugging.
    except ValidationError as exc:
        raise ToolCallError(f"Invalid structured evidence from MCP tool: {name}") from exc
    # Check that the evidence identifies the tool that was requested. This is
    # an extra application-level consistency check beyond structural validation.
    if result["tool"] != name:
        raise ToolCallError(f"Mismatched structured evidence from MCP tool: {name}")
    # Return the validated dictionary unchanged, preserving its status and
    # other evidence fields. The caller decides how to interpret the result.
    # Transport exceptions may still propagate to the calling application.
    return result
