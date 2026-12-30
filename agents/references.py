"""Mechanical citation checks shared by all three agents."""

import re

from agents.context import compact, evidence_view
from agents.models import CitationCheck, Claim, EvidenceRecord, InterfaceCoverage, RouteCoverage

LABEL = re.compile(r"\b[ES][0-9]+\b")
BRACKETED_LABEL = re.compile(r"\[([ES][A-Za-z0-9_-]+)\]")
INVENTORY = re.compile(r"\b(interfaces|adapters|network cards|interfaces? inventory)\b", re.I)


def labels_in(text: str) -> set[str]:
    return set(LABEL.findall(text)) | set(BRACKETED_LABEL.findall(text))


def check_references(content, allowed: set[str], groups: list[tuple[list[Claim], set[str]]]) -> CitationCheck:
    """Check identifiers in all fields and required claim references.

    Groups specify the exact labels permitted for a particular claim type.
    An existing label cannot establish that the text is factually supported.
    """
    cited = labels_in(compact(content.model_dump(mode="json")))
    unsupported = []
    invalid = cited - allowed
    for claims, permitted in groups:
        for claim in claims:
            labels = set(claim.references) | labels_in(claim.text)
            invalid.update(labels - allowed)
            if not claim.references or not labels <= permitted:
                unsupported.append(claim.text)
    return CitationCheck(valid=sorted(cited & allowed), invalid=sorted(invalid),
                         unsupported=unsupported)


def problematic(check: CitationCheck) -> bool:
    return bool(check.invalid or check.unsupported)


def interface_requirements(objective: str, records: list[EvidenceRecord]) -> dict[str, dict]:
    """Select the inventory requested by the operator, allowing a named subset."""
    rows = {
        item["ifname"]: item
        for record in records
        if record.observation["tool"] == "get_network_interfaces"
        for item in record.observation["data"].get("interfaces", [])
        if isinstance(item, dict) and item.get("ifname")
    }
    named = {name: item for name, item in rows.items() if mentions(objective, name)}
    if named and not re.search(r"\ball\b", objective, re.I):
        return named
    if INVENTORY.search(objective):
        return rows
    return named


def mentions(text: str, value: str) -> bool:
    """Avoid counting 'eth10' as a mention of 'eth1'."""
    # A colon separates labels from values, except inside an IPv6 address.
    boundary = r"[\w:]" if ":" in value else r"\w"
    return bool(re.search(rf"(?<!{boundary})" + re.escape(value) + rf"(?!{boundary}|\.\d)", text, re.I))


def requested_values(objective: str, item: dict) -> dict[str, str]:
    """Use the same selection for the summary checklist and the coverage check."""
    values = {}
    for field, request in (("operstate", r"state|status|operational|inspect|inventory"),
                           ("mtu", r"\bmtu\b|maximum transmission unit"),
                           ("qdisc", r"qdisc|queue discipline|queuing discipline")):
        if field in item and re.search(request, objective, re.I):
            values[field] = str(item[field])
    # "IPv4 routing table" describes the table, not the requested interface fields.
    address_request = re.search(r"\b(ip|addresses?|addr_info|ipv[46](?!\s+routes?\b|\s+routing\b))\b",
                                objective, re.I)
    if "addr_info" in item and address_request:
        for row in item["addr_info"]:
            if "local" in row and not (row.get("family") == "inet6" and re.search(
                    r"\bIPv4 addresses?\b", objective, re.I) and not re.search(r"\bIPv6\b", objective, re.I)):
                values["IP " + row["local"]] = row["local"]
        if not item["addr_info"]:
            values["no assigned IP"] = "no IP"
    return values


def interface_checklist(objective: str, records: list[EvidenceRecord]) -> list[str]:
    """A short copy guide alongside the full observations, not a generated finding."""
    return [
        " ".join([name, *requested_values(objective, row).values()])
        for name, row in interface_requirements(objective, records).items()
    ]


def route_facts(records: list[EvidenceRecord], objective: str) -> list[RouteCoverage]:
    """Render each main IPv4 table directly. Missing fields have no implied values."""
    tables = []
    for row in records:
        obs = row.observation
        if obs["tool"] != "get_routing_table" or obs["status"] != "ok":
            continue
        routes = obs["data"].get("routes")
        if not isinstance(routes, list) or any(not isinstance(r, dict) or not r.get("dst") for r in routes):
            continue
        entries = []
        for route in routes:
            fields = [("dst", ""), ("gateway", "via "), ("dev", "dev "), ("metric", "metric "),
                      ("type", "type ")]
            for key in ("protocol", "scope", "prefsrc", "flags", "cache"):
                if re.search(rf"\b{key}\b|all (?:fields|details)", objective, re.I):
                    fields.append((key, key + " "))
            entries.append(" ".join(prefix + str(route[key]) for key, prefix in fields
                                    if route.get(key) is not None))
        tables.append(RouteCoverage(evidence_id=row.id, entries=entries,
                      default_present=any(r["dst"] in ("default", "0.0.0.0/0") for r in routes)))
    return tables


def present_tables(tables: list[RouteCoverage]) -> list[Claim]:
    """Count what was actually presented, including an explicitly empty table."""
    claims = []
    for table in tables:
        state = "present" if table.default_present else "absent"
        count = len(table.entries)
        unit = "entry" if count == 1 else "entries"
        claims.append(Claim(text=f"Main IPv4 table: {count} {unit}, default route {state}.",
                            references=[table.evidence_id]))
        for line in table.entries:
            claims.append(Claim(text=line, references=[table.evidence_id]))
        table.presented = len(table.entries)
    return claims


def interface_facts(objective: str, records: list[EvidenceRecord]) -> list[Claim]:
    """Separate flags from operstate. Parse IPs only from addr_info, never the MAC."""
    facts = []
    for row in records:
        if row.observation["tool"] != "get_network_interfaces" or row.observation["status"] != "ok":
            continue
        interfaces = interface_requirements(objective, [row])
        if interfaces:
            facts.append(Claim(text=f"Interfaces shown: {len(interfaces)}.", references=[row.id]))
        for name, item in interfaces.items():
            parts = [name]
            if "operstate" in item:
                parts.append("operstate " + item["operstate"])
            if "flags" in item:
                parts.append("flags " + ", ".join(item["flags"]))
            if "addr_info" in item:
                addresses = [addr["local"] + (f"/{addr['prefixlen']}" if "prefixlen" in addr else "")
                             for addr in item["addr_info"] if "local" in addr]
                parts.append("IP " + ", ".join(addresses) if addresses else "no IP")
            for field in ("mtu", "qdisc", "carrier", "ifindex", "txqlen", "group", "link_type",
                          "broadcast", "address"):
                if field in item and (field in requested_values(objective, item)
                                      or re.search(rf"\b{field}\b|all (?:fields|details)", objective, re.I)):
                    parts.append(f"{field} {item[field]}")
            facts.append(Claim(text=" | ".join(parts), references=[row.id]))
    return facts


def probe_facts(records: list[EvidenceRecord]) -> list[Claim]:
    """Preserve exact probe outcomes, targets and DNS values in a simple inspection."""
    facts = []
    for row in records:
        obs = row.observation
        if obs["status"] == "error":
            continue
        data = obs["data"]
        if obs["tool"] == "get_dns_configuration" and "nameservers" in data:
            text = "Nameservers: " + (", ".join(data["nameservers"]) or "none listed")
        elif obs["tool"] in ("resolve_hostname", "ping_host", "check_tcp_port") and "outcome" in data:
            target = data.get("host", "")
            if "port" in data:
                target += f":{data['port']}"
            text = f"{obs['tool']} {target}: {data['outcome']}"
            if data.get("addresses"):
                text += " " + ", ".join(data["addresses"])
        else:
            continue
        facts.append(Claim(text=text, references=[row.id]))
    return facts


def interface_coverage(objective: str, records: list[EvidenceRecord],
                       claims: list[Claim]) -> InterfaceCoverage | None:
    """Check observable names and requested values in findings citing the right E ID."""
    rows = interface_requirements(objective, records)
    if not rows:
        if INVENTORY.search(objective) and not any(
            record.observation["tool"] == "get_network_interfaces"
            and record.observation["status"] == "ok"
            and "interfaces" in record.observation["data"]
            for record in records
        ):
            return InterfaceCoverage(expected=[], mentioned=[], missing={"inventory": ["interface evidence"]})
        return None
    mentioned, missing = [], {}
    for name, item in rows.items():
        labels = {record.id for record in records if record.observation["tool"] == "get_network_interfaces"
                  and any(row.get("ifname") == name for row in record.observation["data"].get("interfaces", [])
                          if isinstance(row, dict))}
        text = " ".join(claim.text for claim in claims
                        if labels.intersection(claim.references) and mentions(claim.text, name))
        if not text:
            missing[name] = ["interface"]
            continue
        mentioned.append(name)
        absent = []
        for field, value in requested_values(objective, item).items():
            if field == "no assigned IP":
                if not re.search(r"\b(none|unassigned|no (assigned )?(ip|addresses?)|without (an? )?ip)\b", text, re.I):
                    absent.append(field)
            elif not mentions(text, value):
                absent.append(field)
        if absent:
            missing[name] = absent
    return InterfaceCoverage(expected=list(rows), mentioned=mentioned, missing=missing)
