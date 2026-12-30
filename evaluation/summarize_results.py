"""Offline extraction from saved JSON only. Run from the project root.

Read saved keys rather than applying newer schema defaults to older results.
Local metrics stay under data/. The teaching export uses a separate
allowlist of reviewed simulations. No agent, model, MCP or RAG imports.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

NA = "unavailable"
CONFIG = ("model", "mode", "scenario", "strategy", "top_k", "context", "max_tokens", "tool_tokens",
          "temperature", "llm_timeout", "probe_timeout", "max_investigations", "max_calls",
          "max_rounds", "allowed_tools")
MEASURES = ("seconds", "load_seconds", "prompt_seconds", "generation_seconds", "prompt_tokens",
            "generated_tokens", "estimated_prompt_tokens", "generation_limit")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def value(data, key):
    return data.get(key) if data.get(key) is not None else NA


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), restval=NA)
        writer.writeheader()
        writer.writerows(rows)


def stage_of(path):
    if path.parts[0] == "benchmarks":
        return "0"
    if "4a" in path.parts:
        return "4A"
    if "final-patch" in path.parts:
        return "5B patch"
    if "extension" in path.parts:
        return "5B extension"
    if path.parts[1] == "experiments":
        return "local"
    return path.parts[1].removeprefix("stage").upper()


def classify(path, data):
    """Provenance is based on experiment notes and file type, never model name."""
    if path.parts[0] == "benchmarks":
        return "genuine model benchmark", "Ollama API"
    if "controlled-followup" in path.name:
        return "controlled graph", "Python"
    if "counters" in data:
        return "genuine workflow", "Streamlit" if stage_of(path) == "6" else "CLI"
    if data.get("kind") == "controlled offline replay, no inference":
        return "offline replay", "Python"
    if "synthesis_seconds" in data:
        return "genuine synthesis only", "Python"
    if data.get("origin") == "instructor_prepared":
        return "prepared handoff", "Python"
    if "execution" in data:
        if not data["execution"].get("llm_invocations"):
            return "guard stopped before inference", "CLI"
        if "origin" not in data:
            return "genuine query formulation", "Python"
        return "genuine agent call", "CLI"
    if "retrieval" in path.stem or path.stem == "assisted-k5":
        return "retrieval only", "Python"
    return "supporting artifact", NA


def inventory(path, data):
    kind, interface = classify(path, data)
    record = data
    if "reports" in data and "counters" not in data:
        record = data["reports"][-1]
    if kind == "genuine model benchmark":
        record = data["results"][0]
    if kind == "genuine query formulation":
        calls = data["execution"]["invocations"]
        record = {**data, "model": calls[0]["model"]}
    if "counters" in data:
        requests = [request for visit in data["diagnostics"] for request in visit["requests"]]
    else:
        requests = record.get("requests", [])
    operations = [{k: req[k] for k in ("name", "arguments", "status") if k in req} for req in requests]
    evidence = [item["observation"]["tool"] for item in record.get("evidence", [])]
    sources = [item["id"] + "=" + item["chunk"]["id"] for item in record.get("sources", [])]
    if kind in ("retrieval only", "genuine query formulation"):
        if kind == "genuine query formulation":
            searches = [data["direct"], data["assisted"]]
        else:
            searches = [data] if "results" in data else list(data.values())
        sources = [chunk["id"] for hit in searches if isinstance(hit, dict) for chunk in hit.get("results", [])]
    config = {k: data[k] for k in CONFIG if k in data}
    if kind == "genuine model benchmark":
        config = data["options"]
    elif not config:
        config = {k: record[k] for k in CONFIG if k in record}
    elapsed = data.get("seconds", data.get("synthesis_seconds", data.get("execution", {}).get("seconds")))
    if kind == "retrieval only":
        elapsed = data.get("total_seconds")
    report = data.get("reports", [record])[-1] if data.get("reports") else record
    return {"id": str(path.with_suffix("")), "stage": stage_of(path), "kind": kind, "interface": interface,
            "model": value(record, "model"), "task_type": value(record, "task_type"),
            "mode": value(record, "mode"), "scenario": value(record, "scenario"),
            "request": next((record[k] for k in ("problem", "objective", "question", "query") if k in record), NA),
            "configuration": compact(config) if config else NA,
            "operations": compact(operations) if operations else NA,
            "evidence_tools": compact(evidence) if evidence else NA,
            "retrieved_sources": compact(sources) if sources else NA,
            "report_validation": value(report, "validation_status"),
            "investigation_complete": value(data, "investigation_complete"),
            "status": value(data, "status"), "seconds": elapsed if elapsed is not None else NA,
            "source_file": str(path)}


def total(rows, key):
    """A partial sum would understate an unknown cost."""
    vals = [row.get(key) for row in rows]
    return sum(vals) if vals and all(isinstance(v, (float, int)) for v in vals) else NA


def executions(data):
    """Only original agent executions count, never embedded handoffs or reports' evidence copies."""
    agents = [data.get("plan"), *data["diagnostics"], *data["knowledge"], *data["reports"]]
    return [agent["execution"] for agent in agents if agent]


def summarize(data, meta):
    runs = executions(data)
    counts = data["counters"]
    calls = [call for run in runs for call in run.get("invocations", [])]
    delivery = [row for run in runs for row in run.get("evidence_delivery", [])]
    # Pair by phase within the owning execution. A blocked request may have no invocation.
    details = []
    for run in runs:
        remaining = list(run.get("evidence_delivery", []))
        for call in run.get("invocations", []):
            delivery_row = next((item for item in remaining if item["phase"] == call["phase"]), None)
            if delivery_row:
                remaining.remove(delivery_row)
            details.append({"id": meta["id"], "stage": meta["stage"], "scenario": meta["scenario"],
                            "number": len(details) + 1, "phase": call["phase"], "model": call["model"],
                            **{k: value(call, k) for k in (*MEASURES, "generation_rate", "context_limit",
                                                           "done_reason", "error")},
                            **{k: value(delivery_row or {}, k) for k in
                               ("representation", "original_bytes", "model_bytes")}})
    elapsed = total(calls, "seconds")
    consistent = len(calls) == counts.get("llm_calls")
    attempts = [row for visit in data["diagnostics"] for row in visit["requests"]
                if row["status"] in ("returned", "failed")]
    retrievals = [visit["retrieval"] for visit in data["knowledge"] if visit.get("retrieval")]
    mcp = total(attempts, "seconds") if counts.get("mcp_calls") != 0 else 0
    search = total(retrievals, "total_seconds") if counts.get("retrievals") != 0 else 0
    remainder = NA
    if consistent and all(isinstance(v, (float, int)) for v in (elapsed, mcp, search, meta["seconds"])):
        remainder = meta["seconds"] - elapsed - mcp - search
    retries = [event for event in data.get("trace", []) if event.startswith("Corrective retry after:")]
    retries += [event for run in runs for event in run.get("trace", []) if event.startswith("One bounded retry")]
    summary = {k: meta[k] for k in ("id", "stage", "model", "scenario", "mode", "task_type",
                                     "status", "seconds", "interface")}
    summary.update({k: value(counts, k) for k in ("investigations", "agent_invocations", "llm_calls",
                                                  "mcp_calls", "retrievals", "rejected")})
    summary.update(corrective_attempts=len(retries), invocations_recorded=len(calls),
                   llm_seconds=elapsed, mcp_seconds=mcp, retrieval_seconds=search,
                   unclassified_seconds=remainder, original_bytes=total(delivery, "original_bytes"),
                   model_bytes=total(delivery, "model_bytes"),
                   compacted=sum(d["representation"] == "compacted" for d in delivery),
                   blocked=sum(d["representation"] == "blocked" for d in delivery))
    summary.update({k: total(calls, k) if consistent else NA for k in MEASURES[1:]})
    summary["generation_rate"] = (summary["generated_tokens"] / summary["generation_seconds"]
                                  if isinstance(summary["generated_tokens"], int)
                                  and isinstance(summary["generation_seconds"], float)
                                  and summary["generation_seconds"] > 0 else NA)
    return summary, details


def phases(details):
    groups = defaultdict(list)
    for call in details:
        phase = "tool selection" if call["phase"].startswith("tool round") else call["phase"]
        groups[(call["model"], phase)].append(call)
    return [{"model": model, "phase": phase, "calls": len(rows), "seconds": total(rows, "seconds"),
             "median_seconds": median(row["seconds"] for row in rows),
             "generated_tokens": total(rows, "generated_tokens")}
            for (model, phase), rows in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/lab/metrics"))
    parser.add_argument("--teaching", action="store_true", help="use only the reviewed classroom files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(Path("data/experiments").glob("*.json"))
    if args.teaching:
        # The classroom index identifies the original stage even after copying.
        demos = Path("teaching/demo-results")
        origins = json.loads((demos / "sources.json").read_text())
        files = [demos / (name + ".json") for name in origins]
    catalog, results, calls = [], [], []
    for path in files:
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or path.stem.endswith("-messages") or path.stem == "before-raw":
            continue
        origin = Path(origins[path.stem]) if args.teaching else path
        row = inventory(origin, data)
        row["source_file"] = str(path)
        catalog.append(row)
        if row["kind"] == "genuine workflow":
            result, details = summarize(data, row)
            results.append(result)
            calls.extend(details)
    if not catalog:
        parser.error("No local experiment records. Use --teaching for the supplied examples.")
    write_csv(args.output / "inventory.csv", catalog)
    write_csv(args.output / "evaluation.csv", results)
    write_csv(args.output / "invocations.csv", calls)
    write_csv(args.output / "phases.csv", phases(calls))
    print(len(catalog), "records,", len(results), "genuine workflows,", len(calls), "invocations")


if __name__ == "__main__":
    main()
