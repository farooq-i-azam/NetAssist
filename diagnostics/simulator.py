"""Return fixture evidence without invoking any live diagnostics."""

import json
from pathlib import Path

from config import SCENARIOS, TARGET_TOOLS, TOOLS, Tool, normalize_host, validate_port
from diagnostics.models import Evidence, evidence

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "scenarios"


def simulate(
    scenario: str, tool: Tool, host: str | None = None, port: int | None = None,
) -> Evidence:
    """Look up the selected tool and normalized arguments in a named fixture."""
    try:
        if scenario not in SCENARIOS or tool not in TOOLS:
            raise ValueError("Unknown scenario or diagnostic tool.")
        if tool in TARGET_TOOLS:
            if host is None:
                raise ValueError("This tool requires a host.")
            host = normalize_host(host).removesuffix(".")
        elif host is not None:
            raise ValueError("This tool does not accept a host.")
        if tool == "check_tcp_port":
            if port is None:
                raise ValueError("This tool requires a port.")
            validate_port(port)
        elif port is not None:
            raise ValueError("This tool does not accept a port.")
        fixture = json.loads((FIXTURE_DIR / f"{scenario}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return evidence(tool, "simulation", "error", error=str(exc))

    row = fixture[tool]
    if tool == "check_tcp_port":
        row = row.get(host, {}).get(str(port))
    elif tool in TARGET_TOOLS:
        row = row.get(host)
    if row is None:
        return evidence(tool, "simulation", "error", error="No fixture evidence for this target.")

    data = dict(row["data"])
    if host is not None:
        data["host"] = host
    if port is not None:
        data["port"] = port
    return evidence(tool, "simulation", row["status"], data)
