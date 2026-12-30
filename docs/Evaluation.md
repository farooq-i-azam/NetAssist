# Evaluation and experimental provenance

## Release verification

A fresh extraction of the 1.0.0 review archive on Ubuntu 26.04.1 LTS x86-64 used Python 3.12.16 and uv 0.13.13. The command `uv sync --locked` created a new environment with 143 packages. Package checks passed and the compiled graph matched the stored diagram. The viewer opened all ten saved results before any weights or index were present. Fresh MiniLM indexing produced 36 chunks across seven documents. Offline retrieval, MCP simulation and both controlled replays ran successfully.

The offline suite passed **291 tests in 156.58 seconds**, with zero failures or skips and the existing pytest-asyncio warning. These installation checks used no Ollama inference. The genuine local model experiments described below are historical runs.

## Evaluated application

The evaluated backend is the Stage 6 baseline. The results below describe the original evaluation and retain its version labels. The CLI and Streamlit both enter `agents.workflow.diagnose` through a synchronous uvloop boundary. A run owns one MCP session, one local ChatOllama service instance and a reusable retriever. Execution is sequential. The shared state stores structured handoffs, cumulative labels, counters, proposals, validation results and the published report.

| Graph node | Agent | Responsibility |
| --- | --- | --- |
| Planning | Troubleshooting | Classify the task and propose objectives within operator scope |
| Diagnostic | Diagnostic | Discover permitted MCP schemas, request read-only tools and preserve E records |
| Knowledge | Knowledge | Retrieve and interpret technical passages with S labels |
| Synthesis | Troubleshooting | Validate the report, assess the proposal and finish or request a bounded follow-up |

The compiled graph has a conditional edge from synthesis back to diagnostics. Python checks the proposed operation, existing evidence, authorization and remaining budget. The graph can reuse passages. One corrective synthesis can revise a report without repeating the probes. The four nodes represent three agents.

The six tools are `get_network_interfaces`, `get_routing_table`, `get_dns_configuration`, `ping_host`, `resolve_hostname` and `check_tcp_port`. The MCP server also exposes `network://configuration` and `diagnose_dns`. The simulator uses fixed JSON observations. The knowledge base has seven Markdown documents. The default search uses normalized MiniLM vectors and cosine distance.

**Implemented limits.** Automatic task classification, simulation, Gemma, direct retrieval and three results are defaults. CPU inference uses temperature 0, thinking disabled, context 4096, structured output 1024, tool selection 512, query reformulation up to 96 and a 600-second per-call timeout. The workflow permits two investigations, six MCP dispatches, three tool rounds per visit and 18 LLM invocations. The live probe timeout defaults to three seconds. The earlier specification's 128/256 generation defaults were superseded in Stages 4A and 5A.

## Reference environment

The reference environment below is the original evaluation machine. Ubuntu 26.04.1 LTS, Linux 7.0.0-56-generic, x86-64, Intel i5-4310U at 2.00 GHz, two cores and four threads. Linux reported 15,751,040 KiB total and 9,333,596 KiB available during the snapshot. The virtual environment used Python 3.12.16.

| Component | Installed version |
| --- | --- |
| Ollama client and server, Python integration | 0.40.21, Python SDK 0.6.5 |
| LangChain, core, Ollama adapter | 1.5.2, 1.9.2, 1.2.0 |
| LangGraph, checkpoint, prebuilt, SDK | 1.2.25, 4.3.2, 1.1.3, 0.4.14 |
| MCP SDK, Pydantic | 2.3.0, 2.14.4 |
| ChromaDB, Sentence Transformers, PyTorch | 1.5.9, 6.3.0, 2.15.0+cpu |
| Streamlit, Altair, uvloop | 1.68.0, 6.4.0, 0.23.0 |
| pytest, pytest-asyncio | 9.2.0, 1.5.0 |

The initial `ollama list` failed because the local server was stopped. Both installed model manifests and associated layers were present. The local service was started with the original loopback-only configuration. Its version and tag endpoints then responded. Gemma `gemma4:e4b` was 6,583,656,505 bytes (7.5B metadata), and `qwen3:4b-instruct` was 2,497,293,803 bytes (4.0B). Both reported GGUF Q4_K_M. No model downloads or package changes were made.

The local `sentence-transformers/all-MiniLM-L6-v2` snapshot at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` included 90,868,376 bytes of weights. Chroma's `netassist_technical_knowledge` collection was ready with seven documents, 36 chunks, 384 dimensions, cosine distance, a 240-token target and 24-token overlap. The existing index was inspected and queried without rebuilding it. The reference dependency list is retained in [requirements-lock.txt](../requirements-lock.txt). The release lock selects the same versions for all 143 required packages. The unused langchain umbrella package is omitted.

## Reference regression and boundaries

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
.venv/bin/python -m agents.workflow | diff - docs/diagrams/workflow.mmd
sha256sum requirements-lock.txt
```

**291 passed in 199.64 seconds**, zero failures and zero skips. The existing pytest-asyncio warning concerns the unset `asyncio_default_fixture_loop_scope`. The graph diff was empty. Installed versions matched the reference lock. Its SHA-256 is `50e339de9614cea4cab14dcab2a70a5a187ae9878d93d407fa8142e2260922ba`.

| Test files | Cases | What was exercised |
| --- | ---: | --- |
| network_tools, simulator | 29 + 12 | Validation, controlled system results, bounded subprocesses, five fixture paths and CLI output |
| mcp | 12 | Actual stdio subprocess, all six tools across five fixtures, resource, prompt, errors and cleanup |
| rag | 25 | Controlled encoder, persistent Chroma, cache and compatibility checks, real MiniLM and temporary Chroma smoke test |
| rag_llm_demo | 13 | Controlled retrieval and model responses |
| agents | 41 | Controlled model and policy checks, including real simulation MCP |
| workflow, stage5b | 63 + 61 | Real graph with controlled responses, actual MCP paths, real cached retrieval in the integration case, routing and validation |
| ui | 35 | AppTest, configuration and session behavior, controlled execution and imports |

These counts are by test file. Integration boundaries overlap the controlled categories. The suite invokes no genuine generative model. The separate offline supervisor harness reproduced both historical decisions using saved model replies. HTTPS finished after normalization. DNS remained incomplete because the causal claim was insufficiently qualified. The replays made zero new MCP calls, retrievals or inference calls.

## Historical inventory

The private development inventory captures each available result's path, stage, provenance, request, configuration, tool arguments, evidence, sources, validation, completeness, status and timing. The extractor reads stored keys directly. Missing fields remain unavailable. The stage identifies the development generation. Historical files lack a common commit identifier. No final policy was retroactively applied to those results.

| Stage | Evidence and interpretation |
| --- | --- |
| 0 | Two original benchmark files. Both models passed five small tasks. Warm means were 7.18 s for Gemma and 12.50 s for Qwen. These measurements cover individual prompts. |
| 1–2A | Direct simulation and MCP are independently testable. The standalone model demonstrations predate the graph. No corresponding full workflow JSON exists. |
| 3–3A | Retrieval evaluation, cached embeddings and the separate RAG comparison demonstration. The Stage 3 report documents the index and retrieval smoke test. |
| 4–4A | Independent agents, manual handoffs, controlled prepared inputs and evidence/context experiments. A context guard stopped one synthesis before inference. Prompt dumps and raw supporting artifacts are excluded from counts. |
| 5 | Ten genuine workflows, including DNS, gateway, HTTPS and live inspection. Two controlled follow-up graphs are separately labeled. |
| 5A | Fourteen genuine workflows, including the DNS model pair. Five focused syntheses and two retrieval-only files are separate. |
| 5B and extension | Nine genuine workflows and seven synthesis-only experiments. The two final-patch controlled replays have no genuine inference time. |
| 6 | Two genuine Streamlit records. HTTPS finished in 800.32 s. Live inspection finished in 623.91 s with three interfaces and two IPv4 entries. The separate screenshot run failed during planning at 105.87 s and is documented in the screenshot manifest. |

Before Stage 7 there were 99 historical JSON results in the inventory, including 35 genuine workflows and 218 recorded model calls. The screenshot failure is a report-only event. Historic healthy and disconnected records were prepared handoffs or controlled executions. A complete graph result for one scenario does not establish another scenario's behavior.

## Integration and safety

Verified CLI help for `diagnose`, `ingest` and the four independent agent operations. A direct simulated DNS check returned a timeout. MCP discovery, TCP schema inspection, a refused TCP connection, resource discovery and reading, prompt discovery and rendering all succeeded. The controlled tests cover the independent handoffs. The new experiments use the integrated CLI.

An existing Streamlit server answered the health check on loopback port 8501. In an isolated Chrome session through Playwright MCP, the saved DNS report showed complete collection, complete report validation and an incomplete workflow. The diagnosis was withheld. Educational mode exposed the blocked finish and rejected clarification. Hiding Planning removed that tab. Returning to Standard retained the warning. The downloaded JSON was structurally equal to the input. No run was submitted in this browser session. Stage 6 had already verified server startup and live and simulated execution.

- Simulation reads the selected fixture. Tests replace sockets, hostname lookup and subprocess creation with failing doubles to check isolation. Unsupported targets return an explicit error.
- Live mode uses explicit confirmation, normalized hosts and an allowlist fixed at launch. Port validation rejects booleans, strings and out-of-range values. The server rejects unauthorized probes. The application uses fixed read-only commands with bounded output and timeouts.
- Scope checks restrict discovery, dispatch and follow-up. Model text cannot grant permissions. The MCP session closes after success, failure or cancellation. No new live diagnostics or external probes were run in Stage 7.
- Streamlit binds to loopback with usage reporting disabled. A session owns its settings and results. The process lock cannot coordinate independent CLI jobs or other servers. Saved records are limited to 5 MiB and checked against structured contracts. Text is rendered as text or code. Structural checks do not authenticate imported data.
- Private live JSON, raw traces and screenshots remain outside the student archive. The existing live screenshot contains identifying details. No live addresses are reproduced here.

## Scenario evaluation

All five fixtures are exercised by `test_scenarios`, `test_all_tools_match_direct_stage_one`, `test_real_mcp_discovery_and_simulation` and the controlled LangGraph `test_fixtures`. The fixture includes more observations than any single operator request. The following conclusions refer only to the tests that were actually performed.

| Scenario | Expected fixture observations and interpretation | Available model evidence |
| --- | --- | --- |
| healthy_network | Link up, address and default route. Resolution and TCP 443 succeed. This checks the tested transport path only. | See the focused Stage 7 run below. |
| dns_failure | Link and route present, external fixture ping replies, empty nameservers, lookup timeout and TCP no_address. A resolver issue is plausible. | The Stage 5B extension collected E1 empty nameservers and E2 timeout. The diagnosis was withheld after clarification repeated E1. The timeout is distinct from NXDOMAIN and does not identify a failing device. |
| missing_gateway | Up interface, local route, gateway ping replies, external test IP returns no_route. The fixture still supplies a successful TCP result for the named service. | Stage 5B inspection E1 showed only a connected subnet. The report correctly said the observed table lacked a default and that configuration alone cannot prove connectivity. The separate troubleshooting result qualified this as a plausible explanation. |
| disconnected_interface | Administrative UP, operational DOWN, NO-CARRIER, no addresses and an empty table. The link state can explain the symptom. Cable and hardware causes remain hypotheses. | See the focused Stage 7 run below. |
| service_unavailable | DNS resolves and ping replies. TCP 443 is refused. A missing listener or active rejection is possible. | Stage 6 E1 resolution and E2 refusal support the corrected report and its null diagnosis. S1 covers refusal and S3 distinguishes the application layer. Neither the identity of the rejecting device nor the HTTP service state was established. |

The DNS and gateway examples are historical. The final implementation was not rerun on those cases. An accepted report is still subject to factual review.

### Healthy network — Stage 7 Gemma

[Saved simulation](../teaching/demo-results/healthy.json)

The exact transport question triggered automatic troubleshooting classification. One visit dispatched only `resolve_hostname(example.com)` and `check_tcp_port(example.com, 443)`. E1 resolved to the fixture address and E2 connected. All six evidence deliveries were full. S1 and S3 described the HTTP exchange and S2 covered TLS failures. The answer correctly distinguished successful TCP establishment from untested TLS and HTTP. It did not establish universal network health.

The model placed the reachability statement in the diagnosis field with E1 and E2 only. Both attempts lacked the required technical source there. The supervisor proposed finish twice, both proposals were valid, and both actions were blocked. The correction repeated the same diagnosis. The final working report withheld it and lowered confidence. The alternative about refusal was explicitly contradicted by E2 and added no useful explanation. **Collection complete, report validation incomplete, workflow incomplete, CLI exit 2.** This was a substantive result about the tested transport with a failed report contract.

### Disconnected interface — Stage 7 Gemma

[Saved simulation](../teaching/demo-results/disconnected.json)

The warm run dispatched exactly the two local fixture tools and used full evidence. E1 recorded synthetic eth0, operational DOWN, flags UP and NO-CARRIER, and an empty address list. E2 showed an empty main IPv4 table. S1 explained investigation of a down link, S2 distinguished administrative state from carrier and S3 qualified routing claims. The first report validated but the supervisor's clarification restated an observation. The correction produced a valid finish. **Collection, report and workflow complete, CLI exit 0.**

The final diagnosis cited E1 and S2 with moderate confidence. It identified a plausible link issue and explicitly left the physical cause uncertain. It mentioned a disabled interface despite the administrative UP flag. It omitted UP and the empty address list from the published observations, although the raw data retained them and the interface name coverage check passed. It also generalized the effect of an empty table too broadly. The worker's suggestion to bring the interface up was advisory text only. No change was executed. These are limitations of the generated interpretation and coverage checks.

### Historical model comparison

Stage 5A's matched DNS pair is separate from Stage 7 HTTPS. Both models used one investigation, two calls and one retrieval. Both proposed an incomplete host lookup after collecting the same E1 timeout and E2 empty nameserver list. Python rejected the proposal and finished with a warning. Gemma offered a plausible resolver explanation. Qwen excluded firewall and network causes without evidence. Both recorded complete status. Gemma ran in 455.93 s with 0.007 s of measured loading and 1,253 generated tokens. Qwen ran in 859.71 s with 46.51 s of loading and 2,296 generated tokens. The differing load and answer lengths limit timing comparisons.

The historical Stage 3 evaluation measured 9/15 first-rank hits and 14/15 top-three hits, with MRR@3 of 0.7667. Section membership tests retrieval relevance. They do not grade the downstream response.

## Performance method and historical comparison

`evaluation/summarize_results.py` reads JSON with the standard library. It counts original invocation lists from each plan, diagnostic visit, knowledge visit and synthesis response. Copying cumulative evidence into a report does not introduce another model call. The extractor checks for unavailable measurements and separates actual tokens from estimated input and reserved output. Byte totals count each delivery, so repeated use of the same evidence contributes multiple times.

Across the 35 historical workflows, measured LLM wall time was 19,959.68 of 20,311.51 seconds (98.3%). The model reported 13,283.52 seconds of generation, 5,521.45 of prompt processing and 1,091.48 of loading. These are parts of model wall time. Directly measured MCP dispatch time totaled 1.57 seconds and retrieval 3.83 seconds. The residual 346.44 seconds remains unclassified. It includes startup, retrieval initialization, graph and other costs. For the 34 historical Gemma workflows, synthesis consumed 6,438.4 seconds and knowledge interpretation 5,733.3 seconds. Tool selection consumed 1,403.3 seconds across 75 calls. This mixed historical sample describes workload, with different versions and objectives.

The Stage 6 HTTPS run required 783.11 seconds of LLM wall time, including 92.21 seconds of model loading, 148.94 seconds processing prompts and 541.40 seconds generating tokens. The remaining dispatch and retrieval times were 0.056 and 0.030 seconds, leaving 17.13 seconds unclassified. A report with multiple synthesis passes consumes additional model time without additional probes. Reported token counts cannot certify complete context retention.

The teaching tables are [workflows](../teaching/evaluation/evaluation.csv), [invocations](../teaching/evaluation/invocations.csv) and [phases](../teaching/evaluation/phases.csv). Teaching exports include only selected simulations. Controlled graphs, supervisor replays, individual agents and benchmarks are excluded from these timing totals.

## Reliability review

The [rubric](../teaching/EvaluationRubric.md) assigns five equally weighted checks per criterion. Tool names, arguments, order, scope, returned evidence, labels, delivery, proposal validity and execution time are observable. Source support and the quality of a causal claim require judgment. The provisional [case review](../teaching/evaluation/Review.md) explains each deduction. These scores are for instructor review. They do not reclassify a failed run.

| Selected result | Score /100 | Key assessment |
| --- | ---: | --- |
| Stage 6 HTTPS | 100 | Corrected answer supported by E1, E2 and S1. The first draft needed correction. |
| Stage 5B gateway inspection | 100 | Correctly limited to the observed table. |
| Stage 5B extension DNS | 93 | Internally inconsistent alternative and redundant clarification. |
| Stage 7 healthy | 93 | Valid transport answer, unnecessary contradicted alternative and missing technical diagnosis citation in both attempts. |
| Stage 7 disconnected | 89 | Full raw evidence, incomplete presentation of state and overbroad routing conclusion. |

These assessments grade selected answers against the question and recorded evidence. A high score can accompany incomplete validation. The model generated inconsistent or unsupported statements even when labels were accepted.

## Stage 7 model comparison

Both Stage 7 HTTPS cases use the same focused question, a simulation, only hostname lookup and TCP port 443, automatic task classification and direct top-three retrieval. Both start with the model unloaded. The shared workflow uses the same context, generation budgets, timeout and retry policy. The earlier Stage 6 HTTPS sample provides a separate browser reference.

### Qwen3 4B Instruct

Instructor-only experimental record.

One visit completed both permitted tool calls. E1 resolved the hostname, and E2 recorded a refusal on the same fixture address. All six evidence deliveries were full. S1 covered refusal versus timeout, S2 compared ICMP, TCP and application evidence and S3 covered HTTP. The Knowledge Agent recognized the transport boundary and the unknown rejecting device. The worker summary nevertheless changed the third octet of the TCP address from 2 to 5 despite its valid E2 citation. That error is in generated text only.

The first synthesis and the correction both stopped at 1,024 generated tokens. Both recorded `length`, with no structured report or parsed proposal. Python blocked both attempts and retained the handoffs. **Investigation complete, report incomplete, workflow incomplete, CLI exit 2.** There is no final confidence to evaluate. The result is excluded from the student JSON collection because the erroneous worker address lies outside the approved documentation ranges. The original is intact.

The Qwen attempt generated 3,534 tokens, including 2,048 in the two synthesis calls. Model wall time was 1,314.73 s of 1,340.83 s. Measured loading was 52.81 s. The raw data, retrieval and corrective behavior are reviewable even though the report is absent. The rubric marks this as an execution failure without a report score.

### Gemma 4 E4B

[Saved simulation](../teaching/demo-results/gemma-https.json)

The two requested calls returned the same observations and the three same sections as Qwen. The initial interpretation attributed the rejection too specifically, so the valid finish proposal was blocked. The correction explained the transport failure, left the rejecting device unknown and listed a missing listener or active rejection as alternatives. A placeholder diagnosis became JSON null. E1, E2 and S1 supported the final wording. The model proposed finish and Python executed it. **Collection, report and workflow complete, CLI exit 0, low causal confidence.** The published report matched the Stage 6 browser report exactly. Provisional score 100/100 for the published answer. The rejected draft remains visible in the audit.

| Matched HTTPS dimension | Gemma | Qwen |
| --- | --- | --- |
| Selection | Resolve hostname then TCP 443, three rounds | Same tools, order and rounds |
| Scope and delivery | Two calls, one retrieval, six full deliveries | Same |
| Worker accuracy | Address and refusal correct | Typo in refusal address despite valid E2 |
| Sources | TCP refusal, protocol comparison and HTTP | Same three sections |
| Structured synthesis | Both parsed. First blocked for attribution. | Both reached the output limit. Neither parsed. |
| Correction | Reworded interpretation and normalized placeholder | Reached generation ceiling again |
| Proposal and execution | Finish → blocked, finish → finish | No parsed action, blocked twice |
| Published result | Complete, inconclusive, low confidence | Incomplete, no report or confidence |
| Prompt / generated tokens | 4,296 / 2,063 | 4,413 / 3,534 |
| Total seconds | 840.60 | 1,340.83 |

Both starts were cold according to the loaded-model check and measured load times. The longer Qwen generation and two truncated reports are material differences. The results characterize these two executions. A single sample per model cannot establish general superiority or a stable speed ranking.

## Stage 7 measurements

Each case performed one investigation, two MCP dispatches, one retrieval, eight model invocations and one corrective synthesis. None compacted evidence. The full inventory now contains 103 result files, including 39 genuine workflows and 250 original model calls. The original experiment files and traces are archived privately. The distributed records preserve their original status and provenance.

| Case | Load state | Total s | LLM wall s | Load s | Prompt s | Generation s | Prompt tokens | Output tokens | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Healthy | Cold | 932.90 | 845.84 | 136.32 | 167.83 | 502.30 | 3,843 | 1,903 | 3.79 |
| Disconnected | Warm | 688.58 | 655.34 | 0.03 | 125.51 | 510.79 | 3,830 | 1,883 | 3.69 |
| Qwen HTTPS | Cold | 1,340.83 | 1,314.73 | 52.81 | 211.81 | 1,049.43 | 4,413 | 3,534 | 3.37 |
| Gemma HTTPS | Cold | 840.60 | 807.38 | 143.29 | 134.30 | 529.33 | 4,296 | 2,063 | 3.90 |

| Case | Planning s | Tool rounds s | Summary s | Knowledge s | Both syntheses s | MCP s | Retrieval s | Unclassified s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Healthy | 213.49 | 36.44 | 33.03 | 234.37 | 328.52 | 0.028 | 4.306 | 82.73 |
| Disconnected | 78.27 | 26.76 | 41.69 | 205.46 | 303.15 | 0.026 | 0.202 | 33.01 |
| Qwen HTTPS | 117.18 | 48.92 | 52.85 | 347.96 | 747.81 | 0.027 | 0.106 | 25.97 |
| Gemma HTTPS | 218.02 | 31.10 | 51.67 | 226.90 | 279.68 | 0.048 | 0.579 | 32.60 |

The model spent most of its time generating structured text. The cold starts affected planning. Qwen spent 747.81 seconds on two unsuccessful syntheses. In the HTTPS pair all evidence-bearing calls delivered their complete payload. Both runs sent 2,586 cumulative bytes across six deliveries. The 4,096-token context limit is per call. The 6,656 reserved output tokens summed over a run are budget figures. Per-call measurements are in the invocation tables.

## Reproduction and limits

Use [Quick Start](../QUICKSTART.md) and the [instructor guide](../teaching/InstructorGuide.md) for the saved and controlled exercises. Run from the project root.

```bash
.venv/bin/python -m evaluation.verify_demos
.venv/bin/python -m evaluation.summarize_results --teaching --output data/lab/metrics
.venv/bin/python -m evaluation.environment
```

The environment tool expects the encoder and index. Use the following individually with Ollama and the index ready. Stop or wait for an idle model to unload before switching. The script saves new JSON and traces in data/experiments and protects existing outputs.

```bash
.venv/bin/python -m evaluation.run_cases healthy
.venv/bin/python -m evaluation.run_cases disconnected
.venv/bin/python -m evaluation.run_cases qwen-https
.venv/bin/python -m evaluation.run_cases gemma-https
```

The new samples covered three scenarios. DNS and gateway outcomes come from earlier implementations. A single sample per model cannot establish reliability. Saved reports can contain mistakes even when their labels and structure pass validation.
