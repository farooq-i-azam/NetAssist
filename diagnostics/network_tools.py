"""Read-only Linux diagnostics. Each targeted operation checks its live allowlist."""

import ipaddress
import json
import os
import selectors
import socket
import subprocess
import time
from collections.abc import Callable

from config import LiveConfig, Tool, validate_port
from diagnostics.models import Evidence, JsonValue, Status, evidence

DEFAULT_CONFIG = LiveConfig()
OUTPUT_LIMIT = 64 * 1024


class DiagnosticError(Exception):
    """A probe could not be executed or its result could not be interpreted."""


def _command(argv: list[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
    # Read at most one byte beyond the limit. Kill on overflow or timeout.
    # Linux nonblocking pipes allow one deadline for both output and process exit.
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, shell=False, env={**os.environ, "LC_ALL": "C"},
    ) as process:
        assert process.stdout is not None
        output = bytearray()
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired(argv, timeout)
                    chunk = os.read(process.stdout.fileno(), OUTPUT_LIMIT + 1 - len(output))
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > OUTPUT_LIMIT:
                        raise DiagnosticError(f"{argv[0]} output exceeded {OUTPUT_LIMIT} bytes.")
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
        except BaseException:
            process.kill()
            raise
    return subprocess.CompletedProcess(argv, code, bytes(output))


def _observe(
    tool: Tool, operation: Callable[[], tuple[Status, dict[str, JsonValue]]],
) -> Evidence:
    start = time.monotonic()
    try:
        status, data = operation()
        result = evidence(tool, "live", status, data)
    except (TimeoutError, subprocess.TimeoutExpired):
        result = evidence(tool, "live", "error", error="Diagnostic deadline expired.")
    except FileNotFoundError as exc:
        result = evidence(tool, "live", "error", error=f"Command unavailable: {exc.filename}")
    except (DiagnosticError, OSError, ValueError) as exc:
        result = evidence(tool, "live", "error", error=str(exc))
    result["duration_ms"] = round((time.monotonic() - start) * 1000, 3)
    return result


def _ip_json(kind: str, field: str, config: LiveConfig) -> tuple[Status, dict[str, JsonValue]]:
    result = _command(["ip", "-j", kind], config.timeout_seconds)
    if result.returncode:
        raise DiagnosticError(f"ip {kind} exited with status {result.returncode}.")
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise DiagnosticError(f"Unexpected ip {kind} JSON.")
    return "ok", {field: rows}


def get_network_interfaces(config: LiveConfig = DEFAULT_CONFIG) -> Evidence:
    """Read Linux interface addresses and link state."""
    return _observe("get_network_interfaces", lambda: _ip_json("address", "interfaces", config))


def get_routing_table(config: LiveConfig = DEFAULT_CONFIG) -> Evidence:
    """Read the default Linux IPv4 routing table."""
    return _observe("get_routing_table", lambda: _ip_json("route", "routes", config))


def ping_host(host: str, config: LiveConfig = DEFAULT_CONFIG) -> Evidence:
    """Send one ICMP echo request to an approved target."""
    def probe() -> tuple[Status, dict[str, JsonValue]]:
        target = config.authorize(host)
        result = _command(
            ["ping", "-n", "-c", "1", "-W", str(config.timeout_seconds), "--", target],
            config.timeout_seconds + 1,
        )
        if result.returncode not in (0, 1):
            raise DiagnosticError(f"ping exited with status {result.returncode}.")
        received = result.returncode == 0
        return ("ok" if received else "negative"), {
            "host": host, "outcome": "reply" if received else "no_reply",
        }

    return _observe("ping_host", probe)


def _lookup(target: str, timeout: float) -> list[str]:
    try:
        return [str(ipaddress.ip_address(target))]
    except ValueError:
        pass
    result = _command(["getent", "ahosts", target], timeout)
    if result.returncode == 2:
        # NSS does not report DNS response codes or distinguish all lookup failures.
        return []
    if result.returncode:
        raise DiagnosticError(f"getent exited with status {result.returncode}.")
    addresses = [
        str(ipaddress.ip_address(line.split()[0].decode("ascii")))
        for line in result.stdout.splitlines() if line.strip()
    ]
    if not addresses:
        raise DiagnosticError("getent succeeded without returning an address.")
    return list(dict.fromkeys(addresses))


def resolve_hostname(host: str, config: LiveConfig = DEFAULT_CONFIG) -> Evidence:
    """Look up an approved hostname through the system resolver."""
    def probe() -> tuple[Status, dict[str, JsonValue]]:
        addresses = _lookup(config.authorize(host), config.timeout_seconds)
        return ("ok" if addresses else "negative"), {
            "host": host, "addresses": list(addresses),
            "outcome": "resolved" if addresses else "no_address",
        }

    return _observe("resolve_hostname", probe)


def get_dns_configuration(config: LiveConfig = DEFAULT_CONFIG) -> Evidence:
    """Read systemd-resolved status, with a labeled resolv.conf fallback."""
    def probe() -> tuple[Status, dict[str, JsonValue]]:
        try:
            result = _command(["resolvectl", "status"], config.timeout_seconds)
            if result.returncode == 0:
                return "ok", {"source": "resolvectl", "output": result.stdout.decode(errors="replace")}
            reason = f"resolvectl exited with status {result.returncode}"
        except FileNotFoundError:
            reason = "resolvectl unavailable"
        with open("/etc/resolv.conf", "rb") as resolver:
            output = resolver.read(OUTPUT_LIMIT + 1)
        if len(output) > OUTPUT_LIMIT:
            raise DiagnosticError("resolv.conf output exceeded the size limit.")
        nameservers = [
            fields[1] for line in output.decode(errors="replace").splitlines()
            if len(fields := line.split()) >= 2 and fields[0] == "nameserver"
        ]
        return "ok", {"source": "/etc/resolv.conf", "fallback_reason": reason, "nameservers": list(nameservers)}

    return _observe("get_dns_configuration", probe)


def check_tcp_port(host: str, port: int, config: LiveConfig = DEFAULT_CONFIG) -> Evidence:
    """Attempt a TCP connection to the first resolved address of an approved host."""
    def probe() -> tuple[Status, dict[str, JsonValue]]:
        target = config.authorize(host)
        validate_port(port)
        deadline = time.monotonic() + config.timeout_seconds
        addresses = _lookup(target, config.timeout_seconds)
        data: dict[str, JsonValue] = {"host": host, "port": port}
        if not addresses:
            return "negative", {**data, "outcome": "no_address"}

        address = addresses[0]
        data["address"] = address
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as connection:
            connection.settimeout(remaining)
            try:
                connection.connect((address, port))
            except ConnectionRefusedError:
                return "negative", {**data, "outcome": "refused"}
            except TimeoutError:
                return "negative", {**data, "outcome": "connect_timeout"}
        return "ok", {**data, "outcome": "connected"}

    return _observe("check_tcp_port", probe)
