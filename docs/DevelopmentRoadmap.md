# NetAssist Development Roadmap

**A practical guide to building a multi-agent system**

Applies to the NetAssist 1.0.0 teaching release. The module numbers identify a proposed learning sequence. The historical development stages and earlier presentations are mapped at the end.

## Purpose and how to use this guide

NetAssist is a teaching application for Multi-Agent Systems (MAS). Its network troubleshooting domain provides observable facts, reproducible faults and clear boundaries between tool execution and model-generated interpretations. The same engineering process can be adapted to other applications that combine tools, domain knowledge and AI agents.

Build a comparable application in your own project directory. At each step, implement the smallest working component, test its normal and failure paths and keep a reproducible example. Use the finished NetAssist source as a reference. This repository contains one completed implementation, with no separate module snapshots.

Start with [installation](../INSTALL.md), [quick start](../QUICKSTART.md) and the [teaching index](../teaching/README.md). The [architecture](Architecture.md) describes the final system; the [evaluation](Evaluation.md) explains recorded results and limitations. The nine [student labs](../teaching/StudentLabGuide.md) integrate material from one or more modules. The labs stand on their own. Earlier slides are separate from this repository.

For a first project, choose a question with observable outcomes. For example, a simulated TCP refusal gives you a testable observation and several possible explanations. Write down the permitted checks, the evidence each can return and the claims it cannot support. Carry this example from the first function through the final report. The same progression works in other domains where an application can inspect evidence and enforce limits on model requests.

Although NetAssist uses locally hosted large language models through Ollama, the development methodology presented in this roadmap is not restricted to local models, networking applications or a particular technology stack. The same architectural principles, incremental development approach, integration techniques and verification strategies can be applied to multi-agent systems using cloud-based LLM APIs, alternative software frameworks and different application domains.

Choose a mode of study:

- **Saved-result analysis:** install the Python environment, then inspect the supplied simulation JSON records with Streamlit; no model service or retrieval index is required.
- **Component experiments:** execute ordinary diagnostics and MCP operations; prepare the embedding model and index for retrieval exercises. A generative model is unnecessary for those operations.
- **Full execution:** prepare local Ollama, a supported generative model, the embedding model and Chroma index. Run the integrated workflow. The standalone MCP examples and baseline answer need only the Python environment and local Ollama. CPU inference can take many minutes.

## Learning sequence at a glance

| Module | Topic | Capability acquired | Existing lab |
| --- | --- | --- | --- |
| 01 | Environment Preparation and LLM Integration | Start a local model and record timing | Preparation, 4, 8 |
| 02 | Conventional Network Diagnostics and Simulation | Return typed observations from fixtures | 1 |
| 03 | Model Context Protocol: Server and Client | Discover and invoke tools over stdio | 2 |
| 04 | LLM Tool Calling and Single-Agent Implementation | Run a bounded tool loop | 2 (optional) |
| 05 | Technical Knowledge Base, Embeddings and Semantic Retrieval | Rank and identify source passages | 3 |
| 06 | Retrieval-Augmented Generation with LLMs | Compare answers with and without context | 3 (optional) |
| 07 | Specialized Agents and Context Engineering | Exchange structured agent results | 4 |
| 08 | Multi-Agent Orchestration with LangGraph | Route on shared state | 5 |
| 09 | Reliability, Validation and Supervisory Control | Validate claims and control follow-up | 6, 8 |
| 10 | Building an Observable Application with Streamlit | Inspect and export a run | 7 |
| 11 | System Integration, Evaluation and Extension | Evaluate and design an extension | 8, 9 |

Follow the modules in order when building from scratch. The nine labs retain their original numbers. Labs 2 and 3 cover the core protocols and retrieval mechanisms. The standalone examples provide optional model-assisted activities before Lab 4. Learners who have already installed their environment may begin with Module 02. Instructors may also introduce the completed viewer early as a motivating demonstration, then return to it in Module 10.

## Module 01 — Environment Preparation and LLM Integration

**Objective.** Establish a reproducible foundation before introducing agent logic. Understand the difference between a model, its runtime, the Python client and the application.

**Development approach.** Create a Python 3.12 environment, synchronize pinned dependencies, install Ollama, prepare at least one model and test a simple prompt. Measure loading, prompt processing, generation and elapsed time. Avoid comparing cold and warm runs without noting the difference. NetAssist uses Gemma by default, with Qwen as an alternative. The reference deployment uses Linux x86-64 and CPU inference. See the installation guide for platform limitations.

**First build.** Write a small client that sends one fixed question to a loopback model endpoint. Record the model tag, inference settings, elapsed time and any token counts the server reports. Handle a missing service explicitly. Keep this client independent of your network tools. For a reference run, use `.venv/bin/python -m benchmarks.benchmark_models gemma4:e4b --output benchmark_results.json` with Ollama running. This benchmark runs multiple prompts and writes a local file. Use a fresh output path.

**Inspect or exercise:** [INSTALL.md](../INSTALL.md), [project configuration](../pyproject.toml), [dependency lock](../uv.lock), [model benchmark](../benchmarks/benchmark_models.py) and the [evaluation report](Evaluation.md).

**Checkpoint.** A synchronized environment starts successfully. For full execution, a local model responds to a prompt, and timing is recorded. For saved-result-only study, the Python environment is sufficient and the model step can be deferred.

**Transferable lesson.** Establish environment reproducibility and computational constraints before designing agents. Measure performance on the tasks you intend to run.

## Module 02 — Conventional Network Diagnostics and Simulation

**Objective.** Build deterministic application capabilities before adding an LLM.

**Development approach.** Implement read-only operations with explicit arguments and structured observations. In NetAssist these are interface inspection, IPv4 routing-table inspection, DNS configuration, ping, hostname resolution and TCP port checking. Separate valid negative observations (such as connection refusal) from execution errors. Use deterministic fixtures for healthy networking, DNS failure, missing gateway, disconnected interface and unavailable service. Simulation never silently falls back to live execution.

**First build.** Define an observation with a tool name, mode, status, data and error information. Start with hostname resolution. Feed both a successful response and a timeout through the same interface. Add an invalid input case and check that the caller can distinguish it from a timeout. Implement the other operations behind that contract. Keep the fixture reader separate from the live adapter. See the [evidence model](../diagnostics/models.py) and [configuration](../config.py).

**Inspect or exercise:** [diagnostic implementation](../diagnostics/network_tools.py), [simulator](../diagnostics/simulator.py), [scenario fixtures](../scenarios/), [scenario guide](DemoScenarios.md), [diagnostic tests](../tests/test_network_tools.py) and [simulation tests](../tests/test_simulator.py). Complete Lab 1.

**Checkpoint.** Check the structured results across all five fixtures. Confirm that invalid input is rejected and live access requires the defined authorization.

**Transferable lesson.** Tools must be useful and testable without any generative model. Deterministic evidence is the foundation of trustworthy downstream decisions.

## Module 03 — Model Context Protocol: Server and Client

**Objective.** Expose existing application capabilities through a standard tool interface without rewriting their core logic.

**Development approach.** Define tool names, descriptions, input schemas and structured outputs. Implement a server and client communicating over stdio. Discover tools, inspect schemas, call tools and read the provided resource and prompt. Enforce argument validation and authorization in software, not only in natural-language instructions. The MCP prompt supplies guidance; it does not itself perform a diagnostic.

**First build.** Wrap the TCP check in a read-only server method. Discover the method from the client and submit a hostname and integer port. Compare the response data with the direct fixture result. Send a string in place of the integer and confirm rejection. Keep server logs on stderr so stdout remains available for the protocol. Expand to the remaining tools only after this round trip works.

**Inspect or exercise:** [MCP server](../mcp_layer/server.py), [MCP client](../mcp_layer/client.py), [MCP integration tests](../tests/test_mcp.py). Complete Lab 2.

**Checkpoint.** The client discovers six tools and invokes the real stdio server against simulation fixtures. The returned observations agree with direct diagnostic calls, invalid arguments are rejected and the session closes correctly.

**Transferable lesson.** Separate a tool's implementation from its protocol exposure and test both independently. MCP is not an agent framework or a substitute for authorization.

## Module 04 — LLM Tool Calling and Single-Agent Implementation

**Objective.** Understand how a model becomes a tool-using agent before adding multiple roles or a graph framework.

**Development approach.** Give the model discovered tool schemas and a focused task. The model proposes a tool and arguments; Python validates and dispatches the operation through MCP, returns the result in a tool message identified by name, and continues within fixed limits. Produce an evidence-based summary after collecting observations. The LLM never directly executes an arbitrary system command.

**First build.** Save the discovered schemas, the user's question and the assistant's tool request in a short conversation. Reject unknown names and let the server validate arguments. Append each observation as a tool message with its tool name. Stop on a response without calls or when the budget is spent. The standalone demos allow three tool-enabled rounds and six attempts, with a tool-free summary at the limit. Test the loop with a controlled sequence before trying a real model.

**Inspect or exercise:** [standalone examples](../examples/README.md), [MCP agent example](../examples/mcp_agent_demo.py), [dual-mode example](../examples/mcp_agent_demo_dual_mode.py). As a Lab 2 extension, compare a direct TCP check with an LLM-assisted check on the unavailable-service fixture. Use simulation and an explicitly limited tool scope for integrated exercises.

**Checkpoint.** Check whether the model selected an appropriate tool, supplied valid arguments and summarized the returned observation accurately. Record a missed call or an unsupported claim as a failed check. Test the handling of an invalid or unnecessary proposal. A genuine run requires the local model; if it is unavailable, inspect the tool calls in a saved workflow without claiming to have reproduced the standalone agent.

**Transferable lesson.** The model proposes actions; deterministic code controls execution. A single tool-using agent is the simplest useful precursor to a multi-agent architecture.

## Module 05 — Technical Knowledge Base, Embeddings and Semantic Retrieval

**Objective.** Construct and evaluate a knowledge retrieval subsystem independently of answer generation.

**Development approach.** Organize trusted technical documents, split them into meaningful chunks, encode them with an embedding model and persist vectors and metadata in a vector store. Retrieve relevant passages using the same encoder and a defined distance metric. NetAssist uses seven Markdown documents, normalized 384-dimensional MiniLM embeddings and a cosine-distance Chroma collection. The reference corpus produces 36 chunks. Use source and chunk identifiers to trace returned text.

**First build.** Index one document with two clearly separated sections. Preserve the filename, heading and a stable chunk ID alongside each vector. Query a paraphrase and inspect the actual text. Then add the remaining documents and test that a second ingestion leaves unchanged records intact. Check that incompatible encoder settings fail explicitly. In the finished application, inspect the existing index with `.venv/bin/python -m cli index-info`.

**Inspect or exercise:** [knowledge base](../rag/knowledge_base/), [embeddings](../rag/embeddings.py), [ingestion](../rag/ingest.py), [retriever](../rag/retriever.py), [retrieval evaluation](../rag/evaluation.py), [RAG tests](../tests/test_rag.py). Complete Lab 3 after preparing MiniLM and the index.

**Checkpoint.** A fresh index contains the expected documents and chunks. A representative technical query returns relevant passages with stable identifiers for an unchanged index. Distinguish retrieval quality from answer correctness.

**Transferable lesson.** Evaluate the retrieval mechanism before attaching it to a generative model. A vector store is a source of candidate passages, not a guarantee of truth.

## Module 06 — Retrieval-Augmented Generation with LLMs

**Objective.** Incorporate retrieved knowledge into the model's context and evaluate the difference between retrieval and generated interpretation.

**Development approach.** Compare a baseline LLM answer with an answer that receives retrieved technical passages. Preserve source metadata and citations. Distinguish direct retrieval from model-assisted query formulation in the integrated system. Keep the retrieved passages separate from the model's interpretation; a plausible answer must still be checked against its sources.

**First build.** Keep the model and question fixed. Generate a baseline answer, retrieve passages once and send a second request with numbered excerpts. Keep a mapping from each label to its chunk ID. For each answer, mark one claim supported by the text and one claim that needs more evidence. The standalone comparison uses direct retrieval. Query reformulation belongs to the specialized Knowledge Agent.

**Inspect or exercise:** [RAG comparison example](../examples/rag_llm_demo.py), [example instructions](../examples/README.md), [example tests](../tests/test_rag_llm_demo.py). As a Lab 3 extension, compare baseline and RAG answers about TCP refusal. If no generative model is available, use the Knowledge view in a supplied simulation record to inspect retrieved passages and the recorded interpretation.

**Checkpoint.** Check that the second request includes the ranked passages. Compare both answers against the retrieved text. Record retrieval relevance, factual support and limitations separately.

**Transferable lesson.** RAG supplies evidence to a model; it does not automatically eliminate hallucination or ensure that citations support claims.

## Module 07 — Specialized Agents and Context Engineering

**Objective.** Divide a complex task into clear responsibilities and explicit information contracts.

**Development approach.** Implement three specialized agents: a Troubleshooting Agent that plans and synthesizes, a Diagnostic Agent that gathers tool evidence, and a Knowledge Agent that retrieves and interprets technical passages. Use a shared local LLM service and structured outputs. Pass information through typed handoffs rather than informal conversation alone. Retain raw observations and passages, distinguish E (evidence) and S (source) labels and account for full prompt size and reserved output. Compact only when allowed; avoid dropping essential facts.

**First build.** Define a plan, a diagnostic result, a knowledge result and a report. Give each agent only the operations it needs. Test a manual handoff by saving each result as JSON and loading it at the next boundary. Reserve generation space before adding evidence to the request. Test a long input and check whether the system reports compaction or rejects the request. Compare the working view with the complete stored evidence.

**Inspect or exercise:** [diagnostic worker](../agents/diagnostic.py), [knowledge worker](../agents/knowledge.py), [supervisor](../agents/troubleshooting.py), [LLM service](../agents/llm.py), [structured models](../agents/models.py), [context management](../agents/context.py), [agent tests](../tests/test_agents.py). Complete Lab 4 using independent agent commands or corresponding saved handoffs.

**Checkpoint.** Each role runs independently or can be inspected through its explicit handoff. Downstream synthesis can trace claims to original observations and passages. Context overflow is detected rather than silently truncating critical information.

**Transferable lesson.** Multiple agents need not use different models. Specialization follows responsibilities, tool permissions, prompts and information contracts. Do not introduce orchestration until these components are understandable on their own.

## Module 08 — Multi-Agent Orchestration with LangGraph

**Objective.** Compose independently testable agents into a bounded workflow with shared state.

**Development approach.** Define serializable state, graph nodes and transitions. NetAssist has four nodes (planning, diagnostic, knowledge and synthesis) representing three agents. Maintain evidence and source identifiers across visits. Conditional routing may request a bounded follow-up diagnostic visit or stop, including early termination on failure. Keep runtime resources separate from the state, reuse the MCP session during a run and preserve a trace.

**First build.** Start with a single path from planning through diagnostics and knowledge to synthesis. Store the problem, plan, observations, passages, counters and report in state. Keep the model client, retriever and MCP session in runtime context. Then add a conditional return to diagnostics. In a second visit, map the worker's local E1 to a new workflow label and preserve the first visit. Check that the session closes when the graph exits.

**Inspect or exercise:** [workflow](../agents/workflow.py), [state](../agents/state.py), [architecture](Architecture.md), [compiled graph](diagrams/workflow.mmd), [workflow tests](../tests/test_workflow.py). Complete Lab 5.

**Checkpoint.** Inspect the saved HTTPS workflow or execute a simulation with local Ollama and the index. The controlled follow-up test uses real MCP and a test double for the model and retriever. It visits diagnostics twice and reuses the first retrieval. Graph topology and counters enforce the intended bounds; resources close when the workflow stops.

**Transferable lesson.** Orchestration is an explicit state-transition problem. Three agents do not imply three graph nodes, and a conditional loop does not require unbounded autonomy.

## Module 09 — Reliability, Validation and Supervisory Control

**Objective.** Prevent plausible model output from being mistaken for verified evidence or authorization.

**Development approach.** Enforce allowed tools and valid arguments independently of model proposals. Distinguish task types (inspection versus troubleshooting), collection completeness, report validation and overall workflow status. Verify labels, protect essential observations and qualify causal claims. Preserve both proposed and executed decisions. Permit one bounded corrective synthesis without repeating probes. If a report still fails validation, retain evidence and withhold an unsupported diagnosis. A completed investigation can legitimately have an inconclusive diagnosis. Structural validity alone does not prove factual support.

**First build.** Separate report validation from routing. Supply a controlled report that attributes a TCP refusal to the server alone. Check that the validator blocks the conclusion even with valid labels. Offer one correction with the same observations and passages. Then test a request for a prohibited tool and an unresolved report. Record the model proposal, the actual action and the reason for stopping.

**Inspect or exercise:** [policy](../agents/policy.py), [reference checks](../agents/references.py), [prompts](../agents/prompts.py), [reliability tests](../tests/test_stage5b.py), [controlled replay](../tests/replay_stage5b_patch.py), [saved records](../teaching/demo-results/README.md). Complete Lab 6; revisit the assessment in Lab 8.

**Checkpoint.** Demonstrate a blocked finish, a corrected report and an incomplete outcome. Use saved HTTPS and DNS records or the documented replay. A replay uses stored responses without new inference.

**Transferable lesson.** Reliable agentic systems require policy, validation, evidence provenance and failure handling as first-class engineering components. Review factual support independently of the automated checks.

## Module 10 — Building an Observable Application with Streamlit

**Objective.** Expose the same underlying workflow to users while making execution inspectable for teaching and evaluation.

**Development approach.** Build a browser interface around the shared workflow rather than create a second backend. Separate execution configuration from display preferences. Provide Standard and Educational modes, configurable visibility, progress feedback, session state, complete result export and saved-result inspection. Rendering changes must not repeat inference. Protect live authorization and keep important limitations visible. A process-local UI lock serializes runs inside one server, but does not coordinate independent CLI processes.

**First build.** Start with a JSON importer that validates a saved result. Render a report and an evidence table from the same record. Add a display toggle, then check that changing it leaves the exported record intact. Connect the Run button to the existing workflow only after the viewer works. Test a second session and a failed run to check isolation and lock release.

**Inspect or exercise:** [Streamlit entry point](../streamlit_app.py), [workflow runner](../ui/runner.py), [display views](../ui/views.py), [UI tests](../tests/test_ui.py), [quick start](../QUICKSTART.md). Complete Lab 7.

**Checkpoint.** The same saved result appears in both modes and can be exported intact without a running model or a generated index. Controlled UI tests verify rerun behavior, validation and session state. A new investigation is executed only when explicitly requested.

**Transferable lesson.** Observability and presentation are separate concerns from agent reasoning. Retain complete execution records even when the interface hides advanced details.

## Module 11 — System Integration, Evaluation and Extension

**Objective.** Evaluate the completed system and make it reproducible for other developers and learners.

**Development approach.** Combine component and integration tests with genuine model experiments. Distinguish deterministic fixtures, controlled model responses, offline replays and actual inference. Compare models under matched requests, tool scope, context and output limits where feasible. Measure phase times, tokens, evidence coverage, correctness, confidence and termination separately. Document incomplete experiments rather than repeating them until they pass. Prepare a clean source distribution with a pinned installation, documentation, checked examples and appropriate licensing and attribution.

**First build.** Write an acceptance matrix with a scenario, allowed operations, expected observations, unsupported inferences and a stopping condition. For example, a successful TCP connection establishes transport reachability for that attempt. It leaves TLS and HTTP untested. Score the published answer separately from execution status. For your extension, specify one success case, one rejection and one failure that preserves partial evidence.

**Inspect or exercise:** [evaluation report](Evaluation.md), [offline summarizer](../evaluation/summarize_results.py), [packager](../evaluation/package_teaching.py), [teaching metrics](../teaching/evaluation/README.md), [assessment rubric](../teaching/EvaluationRubric.md), [record index](../teaching/demo-results/README.md), [contribution guide](../CONTRIBUTING.md). Complete Labs 8 and 9.

**Checkpoint.** Tests and installation verification are recorded, representative cases include successes and failures, and comparison claims acknowledge the limits of individual experiments. A proposed extension includes responsibilities, safe execution boundaries, evidence contracts and acceptance tests.

**Transferable lesson.** A useful evaluation documents what the system observed, why it stopped and which claims remain unsupported.

## Applying the roadmap to a new domain

When developing a different multi-agent application, begin by defining the user problem, observable evidence, permitted actions and an explicit success criterion. Choose tools and authoritative knowledge appropriate to that domain, then build deterministic functions and representative scenarios. Introduce model capabilities incrementally: tool calling, retrieval augmentation, specialized responsibilities and only then orchestration. Add reliability checks as soon as the relevant capability is introduced, and consolidate them as the system grows. Finally expose the system through an interface, preserve records and evaluate it against the original criteria. Choose MCP, RAG and LangGraph where their capabilities fit the project.

## Legacy lecture and development identifiers

Use this crosswalk to interpret earlier presentations and experimental records. The archived identifiers remain unchanged.

| New module | Previous presentation | Historical development stage(s) |
| --- | --- | --- |
| 01 | Part 0 | 0 |
| 02 | Part I | 1 |
| 03 | Part II | 2 |
| 04 | Part II-A | 2A |
| 05 | Part III | 3 |
| 06 | Part III-A | 3A |
| 07 | Part IV | 4 and 4A |
| 08 | Part V-A | 5, using the final graph implementation |
| 09 | Part V-B | 5A, 5B and subsequent reliability patches |
| 10 | Part VI | 6 |
| 11 | Evaluation and integration presentation (planned) | 7 and release preparation |

Historical stage names in JSON provenance, test filenames, evaluation reports and replay utilities remain unchanged. In particular, a saved Stage 5A result must not be relabeled as a result generated by the final release. The earlier Development Overview covered Stages 0–4. Use the eleven modules for the complete sequence.
