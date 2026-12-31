# NetAssist

NetAssist is an open-source multi-agent network inspection and troubleshooting system that serves as a practical case study in Multi-Agent Systems engineering. It demonstrates the incremental development of an agentic application, from conventional diagnostic functions to tool-using agents, retrieval-augmented generation, multi-agent orchestration, reliability mechanisms and an observable graphical interface.

The reference implementation uses locally hosted large language models through Ollama, together with MCP, RAG, LangGraph and Streamlit. Students, researchers and developers can use NetAssist to study the complete development process, inspect agent interactions, evaluate generated reports and develop comparable multi-agent applications in other domains.

[Installation](INSTALL.md) · [Quick start](QUICKSTART.md) · **[Development roadmap](docs/DevelopmentRoadmap.md)** · [Teaching resources](teaching/README.md) · [Troubleshooting](docs/Troubleshooting.md)

## Run locally

Use Linux x86-64 with glibc 2.28 or later, Python 3.12 and uv. The reference system used Ubuntu and CPU inference. Windows users can use Ubuntu on WSL2. On macOS, use an x86-64 Linux VM. See the installation guide for platform limits and model setup.

From the extracted project root, with uv installed:

```bash
uv sync --locked
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m streamlit run streamlit_app.py \
  --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open [localhost:8501](http://127.0.0.1:8501/) and import [the saved HTTPS investigation](teaching/demo-results/https.json). Switch to **Educational** and select **Supervision**. The original proposal to finish was blocked. The corrected response explains the TCP refusal and leaves its cause open. The viewer works with the full Python environment alone.

To run a new investigation, prepare MiniLM and Chroma and start local Ollama with Gemma or Qwen. The [quick start](QUICKSTART.md) progresses from a single simulated diagnostic to a complete workflow.

## Learn to Build a Multi-Agent System

Follow the **[eleven-module development roadmap](docs/DevelopmentRoadmap.md)** to build a comparable application from scratch. Start with tested diagnostic functions and simulation. Expose them through MCP, add a tool-using agent, then build retrieval and compare answers with and without context. The later modules cover specialized agents, LangGraph routing, validation, Streamlit and evaluation.

Each module gives a build task, source references and a checkpoint. The repository contains the finished implementation. The [nine labs](teaching/StudentLabGuide.md) let you examine its components, with optional local model exercises in Labs 2 and 3.

## What students can inspect

- Six read-only diagnostic tools, five deterministic scenarios and explicit authorization for live targets.
- MCP tool discovery, schemas, a resource and a prompt over an independent stdio subprocess.
- Semantic retrieval from seven networking documents, with ranked passages and source IDs.
- A bounded LangGraph workflow with evidence tracking, conditional follow-up and one corrective synthesis.
- Standard reports, Educational tabs, execution statistics, JSON export and offline record viewing.

![Standard view with simulation selected and the operator request field](docs/images/standard.png)

![Educational evidence view showing hostname resolution and a refused TCP connection](docs/images/evidence.png)

## Architecture

The CLI and Streamlit invoke the same workflow. The Troubleshooting Agent plans and synthesizes. The Diagnostic Agent requests MCP checks. The Knowledge Agent retrieves passages from Chroma using all-MiniLM-L6-v2. Shared state links observations such as E1 to technical sources such as S1. Python enforces the tool scope, budgets and routing policy. Read the [architecture](docs/Architecture.md) and [scenario guide](docs/DemoScenarios.md).

### System overview

This diagram shows component relationships. The [compiled execution graph](docs/Architecture.md#execution) shows the actual node order, conditional edges and stopping paths.

```mermaid
flowchart LR
    CLI[CLI] --> Graph[Shared LangGraph workflow]
    UI[Streamlit] --> Graph
    Graph --> Supervisor[Troubleshooting Agent]
    Graph --> Diagnostic[Diagnostic Agent]
    Graph --> Knowledge[Knowledge Agent]
    Supervisor --> LLM[Shared LLMService]
    Diagnostic --> LLM
    Knowledge --> LLM
    LLM --> Ollama[Local Ollama]
    Diagnostic --> Client[MCP client]
    Client -->|stdio| Server[MCP server]
    Server --> Tools[Read-only diagnostic functions]
    Knowledge --> Retriever[RAG retriever]
    Retriever --> Encoder[MiniLM embedding model]
    Retriever --> Index[Chroma index]
    KB[Markdown knowledge base] --> Ingest[Offline ingestion]
    Ingest --> Encoder
    Ingest --> Index
```

## Teaching and evaluation

[Instructor guide](teaching/InstructorGuide.md) · [Student lab](teaching/StudentLabGuide.md) · [Rubric](teaching/EvaluationRubric.md) · [Examples](examples/README.md) · [Saved results](teaching/demo-results/README.md)

The reference suite passed 291 tests. Four final evaluation runs produced two complete and two incomplete workflows. Both models collected the same HTTPS evidence. Gemma completed after correction. Qwen exhausted its synthesis budget twice. A single pair provides a case study. See [evaluation results](docs/Evaluation.md) for timings, scope and limitations.

## Creator and development

**Project Creator and Maintainer** — Muhammad Farooq-i-Azam conceived the project, set its educational objectives and system requirements, made architectural decisions, supervised the technical work, verified experiments and oversaw the release.

**AI-Assisted Design and Development** — ChatGPT and Codex (OpenAI) supported extensive human-directed software engineering.

- **ChatGPT** assisted with architectural guidance, implementation planning, technical analysis, prompt engineering, evaluation, documentation and instructional materials.
- **Codex** assisted with software implementation, code generation, debugging, automated testing, integration, documentation and release preparation.

These acknowledgements describe the use of AI tools. Human authorship and copyright ownership are distinct from that assistance. OpenAI has no ownership, sponsorship or endorsement role in the project.

## Contributing, citation and licensing

See [Contributing](CONTRIBUTING.md) and [citation metadata](CITATION.cff).

**Recommended citation** — Farooq-i-Azam, Muhammad. *NetAssist: A Multi-Agent Network Inspection and Troubleshooting System*. Version 1.0.0 [software].

Original NetAssist software, documentation, knowledge materials, fixtures and teaching resources are licensed under [Apache-2.0](LICENSE) to the extent the project holds the necessary rights. See [NOTICE](NOTICE) and [third-party terms](docs/ThirdParty.md).
