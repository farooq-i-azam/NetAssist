"""Check classroom JSON offline with the application's actual viewer."""
import ipaddress
import json
from pathlib import Path
import re

from config import SCENARIOS
from ui.runner import OfflineReplay, load_record

DEMO = Path("teaching/demo-results")
DOCUMENTATION = [ipaddress.ip_network(cidr) for cidr in
                 ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]
# A conservative screen for this small, reviewed collection. Manual review
# remains necessary for free-form prose and future records.
PRIVATE = re.compile(r"/(?:home|tmp|root|Users|var|mnt|etc)/|\.ssh/|"
                     r"\b(?:password|secret|credential|api[_-]?key|wlp\d|eno\d|wlan\d|enp\d|ens\d)"
                     r"|authorization: bearer|(?:[0-9a-f]{2}:){5}[0-9a-f]{2}|fe80:|::1", re.I)


def check(path):
    payload = path.read_bytes()
    result = load_record(payload).result
    rows = list(result.reports)
    if not isinstance(result, OfflineReplay):
        rows.extend([result, *result.diagnostics])
        if any(visit.approved_targets for visit in result.diagnostics):
            raise ValueError(f"Unexpected approved targets in {path.name}")
    for row in rows:
        if row.mode != "simulation" or row.scenario not in SCENARIOS:
            raise ValueError(f"Unexpected mode or scenario in {path.name}")
        for evidence in row.evidence:
            if evidence.observation["mode"] != "simulation":
                raise ValueError(f"Live data in {path.name}")
    text = payload.decode()
    if PRIVATE.search(text):
        raise ValueError(f"Review identifying text in {path.name}")
    for address in re.findall(r"(?<![0-9.])(?:\d{1,3}\.){3}\d{1,3}(?![0-9.])", text):
        if address in ("0.0.0.0", "127.0.0.1", "127.0.0.53"):
            continue
        if not any(ipaddress.ip_address(address) in net for net in DOCUMENTATION):
            raise ValueError(f"Review address in {path.name}")
    return result.status


def main():
    sources = json.loads((DEMO / "sources.json").read_text())
    if set(sources) != {p.stem for p in DEMO.glob("*.json") if p.name != "sources.json"}:
        raise ValueError("Demo files and source manifest differ.")
    for name, original in sources.items():
        path = DEMO / (name + ".json")
        status = check(path)
        # Historical paths are provenance only. Never open development files.
        if not isinstance(original, str):
            raise ValueError(f"Invalid provenance for {name}")
        print(name, status)


if __name__ == "__main__":
    main()
