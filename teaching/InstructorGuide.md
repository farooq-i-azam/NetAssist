# Instructor guide

## Before class

Use the [quick start](../QUICKSTART.md) to check the local environment. Plan the core class around saved results. The original Stage 6 HTTPS run lasted 800.32 seconds. A subsequent screenshot attempt ended during planning when Ollama disconnected. Keep the demonstration files ready so a model failure does not interrupt teaching.

Use the [development roadmap](../docs/DevelopmentRoadmap.md) to teach the build sequence. The [teaching index](README.md) maps the eleven modules to the nine labs. This 75-minute session uses the finished system. Begin with Module 01 for setup, then demonstrate Modules 02, 03, 05 and 07–11. Schedule Modules 04 and 06 as optional model-assisted extensions. Earlier presentations use the [historical crosswalk](../docs/DevelopmentRoadmap.md#legacy-lecture-and-development-identifiers).

## A 75-minute sequence

| Time | Demonstration | Instructor prompts |
| --- | --- | --- |
| 0–8 min | Run direct DNS and TCP checks in simulation. | Ask students to distinguish a negative observation from an execution error. The DNS fixture times out. The service fixture refuses TCP. |
| 8–16 min | List MCP tools, inspect the port schema and call the same simulated port check. Read the resource and prompt. | The client starts a separate stdio server. Compare the returned data with direct execution. Ask which component can reject an invalid port. |
| 16–24 min | Retrieve three passages for TCP refusal. | Compare the sections and chunk IDs with the Knowledge tab. Discuss cosine distance and the difference between retrieving a passage and endorsing a diagnosis. |
| 24–33 min | Show the Diagnostic, Knowledge and Troubleshooting contracts. Use the saved HTTPS record for the handoffs. | The supervisor plans and synthesizes. Ask where the raw E labels, S labels and interpretations are stored. |
| 33–41 min | Display the compiled graph. Follow Activity and Trace. | Identify four nodes, the shared state and the conditional edge. A second visit requires a justified, authorized operation. |
| 41–50 min | Compare the two synthesis attempts in Supervision. | The first proposed finish passed decision validation but failed report validation. The correction retained the observations, qualified the refusal and normalized a placeholder diagnosis to null. |
| 50–57 min | Show Standard, Educational and Customize display. | Hide Planning, then restore it. The same report, warnings and export remain available. |
| 57–65 min | Import the incomplete DNS and gateway inspection cases. | Read collection, validation and routing separately. Discuss why missing historical fields should stay unknown. |
| 65–75 min | Compare the model records and apply the rubric. | Check the tools, citations and uncertainty before reading durations. Ask how model load, answer length and a single sample limit the comparison. |

## Commands for the instructor

From the root with the environment set as in QuickStart, these demonstrations work without generative inference.

```bash
.venv/bin/python -m cli diagnostics resolve_hostname --host example.com --scenario dns_failure
.venv/bin/python -m cli diagnostics check_tcp_port --host example.com --port 443 --scenario service_unavailable
.venv/bin/python -m cli mcp list-tools
.venv/bin/python -m cli mcp inspect-tool check_tcp_port
.venv/bin/python -m cli mcp --scenario service_unavailable call check_tcp_port --arguments '{"host":"example.com","port":443}'
.venv/bin/python -m cli mcp --scenario dns_failure read-resource network://configuration
.venv/bin/python -m cli mcp get-prompt diagnose_dns --arguments '{"host":"example.com"}'
.venv/bin/python -m cli retrieve "What does a TCP connection refusal indicate?" --top-k 3
.venv/bin/python -m agents.workflow
```

The first seven commands need only the installed Python environment. Retrieval also needs the cached encoder and index. The graph export requires no active service. For a controlled second visit, run `.venv/bin/python -m pytest -q tests/test_workflow.py::test_follow_up`. This uses real graph and MCP execution with controlled model and retrieval responses.

## Optional local model exercises

For a longer session, use [Module 04](StudentLabGuide.md#optional-extension--module-04--llm-tool-calling-and-single-agent-implementation) after the direct MCP call and [Module 06](StudentLabGuide.md#optional-extension--module-06--retrieval-augmented-generation-with-llms) after semantic retrieval. Lab 2 compares a model-selected call with the direct request. Lab 3 compares two answers to the same question. Both extensions need Ollama and a local generative model. Only the second needs the encoder and index. If time is short, inspect the saved HTTPS workflow's Evidence and Knowledge tabs. The saved workflow illustrates integrated behavior.

## Independent agents and local inference

For a longer laboratory, run the individual agent exercise in the [student guide](StudentLabGuide.md). A full workflow uses the same methods without intermediate files. Show `agents/diagnostic.py` for schema binding, `agents/knowledge.py` for query construction, `agents/workflow.py` for the node sequence and `agents/state.py` for label mappings. A worker's interpretation can be wrong even when its raw evidence is correct.

If the model service fails, check `ollama list`, `ollama ps` and the server terminal. Verify the loopback address, available memory and selected tag. Start the local service using [INSTALL.md](../INSTALL.md) if needed. Keep only one model loaded. A disconnect during planning may leave no observations. Save the failure and move to the saved viewer. Avoid retrying a case to obtain a preferred answer.

## Reading the records

Open the files through **Import saved result**. Use [the record index](demo-results/README.md) to identify provenance. The two historical DNS model runs are useful for showing how a valid reference can support an observation while a causal exclusion remains unjustified. The HTTPS replay is a controlled supervisor exercise. Its original model responses can be compared to the published result without any new network activity.

Keep live JSON and screenshots off the classroom projector. A process-local UI lock does not coordinate other applications or CLI processes. Use simulation for all classroom exercises.

### Reproduce the controlled supervisor exercise

Use the two supplied simulation records and the existing controlled test harness. This only replays original supervisor responses. It needs no model, MCP or vector index.

```bash
PYTHONPATH=. .venv/bin/python tests/replay_stage5b_patch.py --output data/lab/replay
```

Open the resulting service and DNS files in the viewer. HTTPS completes and DNS stays incomplete. Choose a fresh output folder for another exercise. The source records retain their original status.
