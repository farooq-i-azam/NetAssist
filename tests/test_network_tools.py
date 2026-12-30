"""Unit tests use command and socket doubles. Local process tests use no network."""

import errno
import socket
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from config import LiveConfig, normalize_host
from diagnostics import network_tools as tools


@pytest.mark.parametrize("host", ["--help", "a;id", "bad host", "127.1", "0x7f000001", "fe80::1%eth0", "K.test"])
def test_invalid_host(host):
    with pytest.raises(ValueError):
        normalize_host(host)


@pytest.mark.parametrize("port", [0, 65536, True, "443"])
def test_invalid_port(port, monkeypatch):
    monkeypatch.setattr(tools, "_lookup", MagicMock(side_effect=AssertionError))
    assert tools.check_tcp_port("localhost", port)["status"] == "error"


@pytest.mark.parametrize("probe", [tools.ping_host, tools.resolve_hostname])
def test_target_requires_approval(probe, monkeypatch):
    monkeypatch.setattr(tools, "_command", MagicMock(side_effect=AssertionError))
    assert probe("example.com")["error"] == "Live target is not approved."


@pytest.mark.parametrize("probe, command, field", [
    (tools.get_network_interfaces, "address", "interfaces"),
    (tools.get_routing_table, "route", "routes"),
])
def test_ip_json(probe, command, field, monkeypatch):
    run = MagicMock(return_value=subprocess.CompletedProcess([], 0, b'[{"dev":"eth0"}]'))
    monkeypatch.setattr(tools, "_command", run)
    assert probe()["data"] == {field: [{"dev": "eth0"}]}
    run.assert_called_once_with(["ip", "-j", command], 3)


@pytest.mark.parametrize("side_effect, message", [
    (FileNotFoundError(errno.ENOENT, "missing", "ip"), "Command unavailable: ip"),
    (subprocess.TimeoutExpired("ip", 3), "Diagnostic deadline expired."),
])
def test_command_error(side_effect, message, monkeypatch):
    monkeypatch.setattr(tools, "_command", MagicMock(side_effect=side_effect))
    result = tools.get_network_interfaces()
    assert result["status"] == "error"
    assert result["error"] == message


def test_invalid_ip_output(monkeypatch):
    monkeypatch.setattr(tools, "_command", MagicMock(return_value=subprocess.CompletedProcess([], 0, b'{}')))
    assert tools.get_routing_table()["status"] == "error"


@pytest.mark.parametrize("code, status", [(0, "ok"), (1, "negative"), (2, "error")])
def test_ping_exit_codes(code, status, monkeypatch):
    run = MagicMock(return_value=subprocess.CompletedProcess([], code, b""))
    monkeypatch.setattr(tools, "_command", run)
    assert tools.ping_host("localhost")["status"] == status
    run.assert_called_once_with(["ping", "-n", "-c", "1", "-W", "3", "--", "127.0.0.1"], 4)


@pytest.mark.parametrize("code, output, outcome", [
    (0, b"192.0.2.25 STREAM example.com\n192.0.2.25 DGRAM\n", "resolved"),
    (2, b"", "no_address"),
])
def test_lookup(code, output, outcome, monkeypatch):
    run = MagicMock(return_value=subprocess.CompletedProcess([], code, output))
    monkeypatch.setattr(tools, "_command", run)
    result = tools.resolve_hostname("EXAMPLE.COM", LiveConfig(frozenset({"example.com"})))
    assert result["data"]["outcome"] == outcome
    assert result["data"]["addresses"] == (["192.0.2.25"] if code == 0 else [])
    run.assert_called_once_with(["getent", "ahosts", "example.com"], 3)


def test_dns_configuration_fallback(monkeypatch, tmp_path):
    resolver = tmp_path / "resolv.conf"
    resolver.write_text("# comment\nnameserver 192.0.2.53\n")
    monkeypatch.setattr(tools, "open", lambda path, mode: resolver.open(mode), raising=False)
    monkeypatch.setattr(tools, "_command", MagicMock(side_effect=FileNotFoundError))
    assert tools.get_dns_configuration()["data"] == {
        "source": "/etc/resolv.conf", "fallback_reason": "resolvectl unavailable",
        "nameservers": ["192.0.2.53"],
    }


@pytest.mark.parametrize("failure, outcome", [
    (None, "connected"), (ConnectionRefusedError, "refused"), (TimeoutError, "connect_timeout"),
])
def test_tcp_outcomes(failure, outcome, monkeypatch):
    factory = MagicMock()
    connection = factory.return_value.__enter__.return_value
    connection.connect.side_effect = failure
    monkeypatch.setattr(tools.socket, "socket", factory)
    result = tools.check_tcp_port("::1", 443)
    assert result["data"]["outcome"] == outcome
    assert result["status"] == ("negative" if failure else "ok")
    factory.assert_called_once_with(socket.AF_INET6, socket.SOCK_STREAM)
    connection.connect.assert_called_once_with(("::1", 443))
    assert 0 < connection.settimeout.call_args.args[0] <= 3


def test_real_command_output_limit(monkeypatch):
    monkeypatch.setattr(tools, "OUTPUT_LIMIT", 8)
    with pytest.raises(tools.DiagnosticError, match="output exceeded"):
        tools._command([sys.executable, "-c", "print('0123456789')"], 3)


def test_real_command_timeout():
    with pytest.raises(subprocess.TimeoutExpired):
        tools._command([sys.executable, "-c", "import time; time.sleep(5)"], 0.1)
