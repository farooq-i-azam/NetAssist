# Student laboratory guide

Work from the project root. Follow [QuickStart](../QUICKSTART.md). All exercises use simulation or saved simulation records. Save answers in a lab notebook with command, observation, interpretation and limitation. An incomplete result is useful evidence. Keep original files intact.

## 1. Conventional diagnostics

**Goal and prerequisites.** Recognize structured observations using Python 3.12 and the fixtures.

```bash
.venv/bin/python -m cli diagnostics resolve_hostname --scenario healthy_network --host example.com
.venv/bin/python -m cli diagnostics resolve_hostname --scenario dns_failure --host example.com
.venv/bin/python -m cli diagnostics get_network_interfaces --scenario disconnected_interface
.venv/bin/python -m cli diagnostics get_routing_table --scenario missing_gateway
```

**Expected.** A resolved address, a timeout, a down interface with the administrative UP flag and NO-CARRIER, and a connected route without a default. **Questions.** Why can a negative observation be useful? What does an empty address list establish? **Submit** a four-row observation table with one unsupported inference per row.

## 2. MCP client and server

**Goal and prerequisites.** Connect a tool schema to an actual request. Use the installed SDK and the simulation fixtures.

```bash
.venv/bin/python -m cli mcp list-tools
.venv/bin/python -m cli mcp inspect-tool check_tcp_port
.venv/bin/python -m cli mcp --scenario service_unavailable call check_tcp_port --arguments '{"host":"example.com","port":443}'
.venv/bin/python -m cli mcp list-resources
.venv/bin/python -m cli mcp --scenario dns_failure read-resource network://configuration
.venv/bin/python -m cli mcp list-prompts
.venv/bin/python -m cli mcp get-prompt diagnose_dns --arguments '{"host":"example.com"}'
```

**Expected.** Six tools, a bounded integer port, a negative refusal, one configuration resource and one DNS prompt. **Questions.** What does the prompt return? Where is the scope enforced? **Submit** a client/server diagram, the input schema and one evidence object.

## 3. Retrieval and sources

**Goal and prerequisites.** Connect a query to a source passage. Use cached MiniLM and a ready index.

```bash
.venv/bin/python -m cli list-documents
.venv/bin/python -m cli index-info
.venv/bin/python -m cli retrieve "What does a TCP connection refusal indicate?" --top-k 3
.venv/bin/python -m cli retrieve "Why might a website fail when the TCP port is reachable?" --top-k 3
```

**Expected.** Each result carries a source, section, chunk ID and cosine distance. A refusal can have several causes. **Questions.** Which passage addresses the difference between transport and HTTP? How does changing the question affect rank? **Submit** a comparison with two chunk IDs and a claim supported by each.

## 4. Independent agents

**Goal and prerequisites.** Trace explicit handoffs. Use local Gemma, MiniLM and the index, or inspect the corresponding plan, diagnostics, knowledge and reports in the saved HTTPS JSON.

```bash
mkdir -p data/lab
.venv/bin/python -m cli agent troubleshooting plan "Why is HTTPS unavailable?" --output data/lab/plan.json
.venv/bin/python -m cli agent diagnostic "Only resolve example.com and check TCP port 443 using the hostname example.com. Do not ping." --scenario service_unavailable --allowed-tools resolve_hostname,check_tcp_port --output data/lab/diagnostic.json
.venv/bin/python -m cli agent knowledge "What does a TCP connection refusal indicate?" --diagnostic data/lab/diagnostic.json --output data/lab/knowledge.json
.venv/bin/python -m cli agent troubleshooting synthesize "Why is HTTPS unavailable?" --plan data/lab/plan.json --diagnostic data/lab/diagnostic.json --knowledge data/lab/knowledge.json --output data/lab/report.json
```

**Expected.** The plan proposes checks, diagnostics supply E records, retrieval supplies S records and synthesis combines them. Stop and inspect a failed handoff. **Questions.** Which agent can invoke a diagnostic tool? Why should the final report retain the original observations? **Submit** the handoff sequence and an annotated E/S citation pair.

## 5. Graph state and routing

**Goal and prerequisites.** Read graph edges and cumulative labels using an installed environment and the saved record.

```bash
.venv/bin/python -m agents.workflow
.venv/bin/python -m pytest -q tests/test_workflow.py::test_follow_up
.venv/bin/python - <<'PY'
import json
from pathlib import Path
state = json.loads(Path("teaching/demo-results/https.json").read_text())
print(state["counters"]["nodes"])
print(state["evidence_maps"], state["source_maps"])
for route in state["routing"]:
    print(route["request"]["action"], route["valid"], route["action"])
PY
```

**Expected.** Four nodes and a conditional edge. The controlled test exercises two diagnostic visits. The saved HTTPS workflow has one visit and a correction. **Questions.** Which counters change on a new visit? Why can one synthesis node contain two responses? **Submit** a labeled graph and a short trace.

## 6. Validation and reliability

**Goal and prerequisites.** Audit a correction using the saved viewer and the two HTTPS records `https-before-replay.json` and `https-replay.json`.

**Activity.** Compare Supervision and the original and published reports. Open `dns-incomplete.json` and identify its termination reason. **Expected.** The controlled replay normalizes a placeholder-only diagnosis. The DNS workflow collected both checks but withheld a diagnosis. **Questions.** What did the model propose? What did Python execute? What remains unknown? **Submit** a before/after table and one reason why citation validity alone is insufficient.

## 7. Presentation and export

**Goal and prerequisites.** Inspect an existing result without inference. Use Streamlit and `gateway-inspection.json`.

**Activity.** Import the file in Standard, switch to Educational, hide Planning and inspect Evidence. Export the full JSON. **Expected.** The main IPv4 table contains a connected route and no default. Older collection completeness is marked “Not recorded.” **Questions.** Which settings belong to this saved result? Which changes affect only display? **Submit** a short comparison of the two modes and identify the route evidence in the export.

## 8. Compare local models

**Goal and prerequisites.** Evaluate two answers to an identical question. Use the supplied records and [rubric](EvaluationRubric.md). No model service is needed for the comparison.

**Activity.** Read the comparison notes in [the record index](demo-results/README.md). Compare the DNS model pair, then the HTTPS pair where available. Record the actual model, backend stage, tool arguments, source sections, claims, routing and timing. **Expected.** A complete status may coexist with an unsupported claim. **Questions.** Which evidence could rule out a firewall? How does cold loading affect a time comparison? **Submit** two scored reports with linked evidence and a note on sample size.

## 9. Proposed extension

**Goal and prerequisites.** Design a small change after studying the graph and evidence contracts. No implementation is required.

**Activity.** Propose a viewer that compares two saved simulation records by tool, arguments and outcome. Specify how it should handle missing values, conflicting E labels and incompatible modes. **Expected.** A read-only design that preserves both original records and their provenance. **Questions.** Which parts can be deterministic? What should be hidden for privacy? **Submit** a one-page design, a mock data table and three acceptance tests.
