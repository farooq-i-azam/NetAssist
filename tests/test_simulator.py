"""Offline fixture coverage and a real subprocess test of the CLI boundary."""

import json
import socket
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from config import SCENARIOS, TOOLS
from diagnostics.simulator import simulate

TARGETS = {
    "ping_host": ("198.51.100.20",),
    "resolve_hostname": ("example.com",),
    "check_tcp_port": ("example.com", 443),
}


@pytest.mark.parametrize("scenario,ping,dns,tcp,link,default_route", [
    ("healthy_network", "reply", "resolved", "connected", "UP", True),
    ("dns_failure", "reply", "timeout", "no_address", "UP", True),
    ("missing_gateway", "no_route", "resolved", "connected", "UP", False),
    ("disconnected_interface", "link_down", "timeout", "no_address", "DOWN", False),
    ("service_unavailable", "reply", "resolved", "refused", "UP", True),
])
def test_scenarios(scenario, ping, dns, tcp, link, default_route, monkeypatch):
    blocked = MagicMock(side_effect=AssertionError("Simulation attempted live I/O"))
    monkeypatch.setattr(subprocess, "Popen", blocked)
    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    reports = {tool: simulate(scenario, tool, *TARGETS.get(tool, ())) for tool in TOOLS}
    assert all(report["mode"] == "simulation" and report["duration_ms"] == 0 for report in reports.values())
    assert reports["ping_host"]["data"]["outcome"] == ping
    assert reports["resolve_hostname"]["data"]["outcome"] == dns
    assert reports["check_tcp_port"]["data"]["outcome"] == tcp
    interface = reports["get_network_interfaces"]["data"]["interfaces"][0]
    assert interface["operstate"] == link
    assert bool(interface["addr_info"]) == (link == "UP")
    routes = reports["get_routing_table"]["data"]["routes"]
    assert any(route["dst"] == "default" for route in routes) == default_route
    assert reports["get_dns_configuration"]["data"]["source"] == "fixture"
    blocked.assert_not_called()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_unsupported_target(scenario):
    assert simulate(scenario, "check_tcp_port", "example.com", 80)["status"] == "error"
    assert simulate(scenario, "ping_host", "localhost")["status"] == "error"


def test_specific_fault_evidence():
    assert simulate("missing_gateway", "ping_host", "192.0.2.1")["status"] == "ok"
    assert simulate("service_unavailable", "ping_host", "example.com")["status"] == "ok"
    assert simulate("dns_failure", "get_dns_configuration")["data"]["nameservers"] == []
    assert simulate("healthy_network", "resolve_hostname", "missing.example.com")["data"]["outcome"] == "nxdomain"
    assert simulate("dns_failure", "resolve_hostname", "missing.example.com")["data"]["outcome"] == "timeout"


def test_cli_outputs_json_for_negative_evidence():
    result = subprocess.run(
        [sys.executable, "-m", "cli", "diagnostics", "check_tcp_port", "--scenario",
         "service_unavailable", "--host", "example.com", "--port", "443"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    assert json.loads(result.stdout) == simulate("service_unavailable", "check_tcp_port", "example.com", 443)
