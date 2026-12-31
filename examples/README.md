# Standalone examples

Use the [development roadmap](../docs/DevelopmentRoadmap.md) and [student labs](../teaching/StudentLabGuide.md) to connect these examples to the full system. Run from the project root after [installation](../INSTALL.md). Use the full Python environment and a local Ollama server. These programs illustrate individual patterns. The integrated workflow is described in [Quick Start](../QUICKSTART.md).

## Module 04 — LLM Tool Calling and Single-Agent Implementation

Use the second command for the optional Lab 2 extension. Both examples use the local model and an MCP subprocess. Neither needs the encoder or index.

```bash
.venv/bin/python -m examples.mcp_agent_demo --scenario dns_failure "Resolve example.com and inspect DNS configuration."
.venv/bin/python -m examples.mcp_agent_demo_dual_mode --mode simulation --scenario service_unavailable "Resolve example.com and check TCP port 443."
```

The first example uses simulated MCP tools. The second also accepts explicit live mode. Keep classroom exercises in simulation. Each program uses local native tool calls and has its own command help.

## Module 06 — Retrieval-Augmented Generation with LLMs

For the optional Lab 3 extension, compare answers to the same TCP question with `--mode compare --show-context`. Keep the model fixed.

```bash
.venv/bin/python -m examples.rag_llm_demo --mode baseline "What does a TCP connection refusal indicate?"
.venv/bin/python -m examples.rag_llm_demo --mode rag --show-context "What does a TCP connection refusal indicate?"
.venv/bin/python -m examples.rag_llm_demo --mode compare --show-context "Does a failed ping necessarily mean that a host is offline?"
```

Baseline needs Ollama only. RAG and comparison also need cached MiniLM and the existing index. Comparison retrieves once and makes two separate sequential calls with the same model, baseline first. Compare claims with the actual passages. Labels show which sources were cited. They cannot prove factual support. Cosine distance measures retrieval relevance.

The standalone RAG demonstration uses a 4096-token context, a 256-token ceiling and a 6000-byte input guard. Its timing includes potential warm-up effects. Select `--model qwen3:4b-instruct` for a separate run after the other model unloads. See `--help` for the retrieval options.
