"""Stage 1 input validation and live diagnostic settings."""

import ipaddress
import re
from dataclasses import dataclass
from typing import Literal

type Mode = Literal["live", "simulation"]
type Tool = Literal[
    "get_network_interfaces", "get_routing_table", "ping_host",
    "resolve_hostname", "get_dns_configuration", "check_tcp_port",
]

TOOLS: tuple[Tool, ...] = (
    "get_network_interfaces", "get_routing_table", "ping_host",
    "resolve_hostname", "get_dns_configuration", "check_tcp_port",
)
TARGET_TOOLS = frozenset({"ping_host", "resolve_hostname", "check_tcp_port"})
SCENARIOS = (
    "healthy_network", "dns_failure", "missing_gateway",
    "disconnected_interface", "service_unavailable",
)
DEFAULT_SCENARIO = "healthy_network"
HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.ASCII)


def normalize_host(host: str) -> str:
    if not isinstance(host, str) or not host.isascii() or "%" in host:
        raise ValueError("Expected an IP address or ASCII hostname.")
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    name = host.lower().removesuffix(".")
    labels = name.split(".")
    # Reject ambiguous numeric forms that Linux may interpret as IP literals.
    numeric = all(re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]+)", label) for label in labels)
    if len(name) > 253 or numeric or not all(HOST_LABEL.fullmatch(label) for label in labels):
        raise ValueError("Expected an IP address or ASCII hostname.")
    return name + "." if host.endswith(".") else name


def validate_port(port: int) -> None:
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Port must be an integer from 1 to 65535.")


@dataclass(frozen=True)
class LiveConfig:
    approved_targets: frozenset[str] = frozenset()
    timeout_seconds: int = 3

    def __post_init__(self) -> None:
        normalized = frozenset(normalize_host(host) for host in self.approved_targets)
        object.__setattr__(self, "approved_targets", normalized)
        if type(self.timeout_seconds) is not int or not 1 <= self.timeout_seconds <= 30:
            raise ValueError("Timeout must be an integer from 1 to 30 seconds.")

    def authorize(self, host: str) -> str:
        host = normalize_host(host)
        if host in {"localhost", "localhost."}:
            return "127.0.0.1"
        if host not in {"127.0.0.1", "::1"} and host not in self.approved_targets:
            raise ValueError("Live target is not approved.")
        return host
