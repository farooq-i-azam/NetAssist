# Teaching NetAssist

Start with the [development roadmap](../docs/DevelopmentRoadmap.md) to build a comparable system step by step. For a first classroom session, use the [quick start](../QUICKSTART.md) and [installation guide](../INSTALL.md).

| Level | Prerequisites | Activities |
| --- | --- | --- |
| Saved-result viewing | Synchronized Python environment | Import [authentic records](demo-results/README.md), switch presentation modes, audit proposals and export JSON |
| Component experiments | Python environment. Retrieval also needs cached MiniLM and a Chroma index. | Run simulated diagnostics, discover MCP schemas, retrieve passages and replay saved responses without generative inference |
| Model-assisted exercises | Local Ollama with a supported model. RAG also needs MiniLM and Chroma. | Try [standalone examples](../examples/README.md) or run individual agents |
| Complete execution | Local Ollama, one installed model, encoder and index | Run the shared CLI or Streamlit workflow |

Use the [75-minute instructor sequence](InstructorGuide.md), [student exercises](StudentLabGuide.md) and [assessment rubric](EvaluationRubric.md). The [review](evaluation/Review.md) and [metrics](evaluation/README.md) provide worked examples. The [evaluation report](../docs/Evaluation.md) distinguishes historical experiments from installation checks.

## Modules and laboratories

| Learning module | Lab | Learning activity |
| --- | --- | --- |
| [01 — Environment Preparation and LLM Integration](../docs/DevelopmentRoadmap.md#module-01--environment-preparation-and-llm-integration) | Preparation, 4, 8 | Check the environment and compare model timing. |
| [02 — Conventional Network Diagnostics and Simulation](../docs/DevelopmentRoadmap.md#module-02--conventional-network-diagnostics-and-simulation) | 1 | Identify an observation and its limits. |
| [03 — Model Context Protocol: Server and Client](../docs/DevelopmentRoadmap.md#module-03--model-context-protocol-server-and-client) | 2 | Inspect the schema and compare direct and MCP results. |
| [04 — LLM Tool Calling and Single-Agent Implementation](../docs/DevelopmentRoadmap.md#module-04--llm-tool-calling-and-single-agent-implementation) | 2 (optional) | Follow a model request through MCP. |
| [05 — Technical Knowledge Base, Embeddings and Semantic Retrieval](../docs/DevelopmentRoadmap.md#module-05--technical-knowledge-base-embeddings-and-semantic-retrieval) | 3 | Trace a passage to its source. |
| [06 — Retrieval-Augmented Generation with LLMs](../docs/DevelopmentRoadmap.md#module-06--retrieval-augmented-generation-with-llms) | 3 (optional) | Compare two answers to the same question. |
| [07 — Specialized Agents and Context Engineering](../docs/DevelopmentRoadmap.md#module-07--specialized-agents-and-context-engineering) | 4 | Trace the handoffs between agents. |
| [08 — Multi-Agent Orchestration with LangGraph](../docs/DevelopmentRoadmap.md#module-08--multi-agent-orchestration-with-langgraph) | 5 | Read state changes and conditional edges. |
| [09 — Reliability, Validation and Supervisory Control](../docs/DevelopmentRoadmap.md#module-09--reliability-validation-and-supervisory-control) | 6, 8 | Audit supervision, references and corrections. |
| [10 — Building an Observable Application with Streamlit](../docs/DevelopmentRoadmap.md#module-10--building-an-observable-application-with-streamlit) | 7 | Inspect a saved result in two modes. |
| [11 — System Integration, Evaluation and Extension](../docs/DevelopmentRoadmap.md#module-11--system-integration-evaluation-and-extension) | 8, 9 | Score reports and design a new capability. |

The nine lab numbers stay fixed. Modules 04 and 06 extend Labs 2 and 3 when a local model is available. For a time-limited class, use the saved examples. A full CPU run can occupy much of a laboratory period. Earlier slides are separate from the source package. Use the [crosswalk](../docs/DevelopmentRoadmap.md#legacy-lecture-and-development-identifiers) to match their labels to the modules.
