# Quick start

Run from the project root after [installation](INSTALL.md). Use the full synchronized Python environment. The first five steps need neither a model server nor a vector index. Simulation is the default.

For the sequence of build tasks and checkpoints, see the [development roadmap](docs/DevelopmentRoadmap.md).

## 1. Start the saved-result viewer

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m streamlit run streamlit_app.py \
  --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open [NetAssist](http://127.0.0.1:8501/). Leave this terminal open. The viewer starts in Standard mode. Viewing saved files requires no model weights, inference, MCP execution or index creation.

## 2. Import a result

Expand **Import saved result** and choose [https.json](teaching/demo-results/https.json) from `teaching/demo-results/`. The saved workflow shows successful resolution, a refused TCP connection and low confidence about the underlying cause. The sidebar controls apply to a future run. **Effective configuration** describes the displayed result.

## 3. Inspect the same run

Select **Educational**. Open Evidence, Knowledge and Supervision. Compare E1 and E2 with S1, then examine the blocked finish and corrective response. **Customize display** hides individual sections. Return to Standard and use **Download full JSON**. These actions preserve the saved result without running diagnostics.

## 4. Run a conventional diagnostic

In a second terminal, use a fixture.

```bash
.venv/bin/python -m cli diagnostics resolve_hostname --scenario dns_failure --host example.com
```

Expect a negative observation with outcome `timeout`. A successful diagnostic can return a negative observation.

## 5. Discover and invoke an MCP tool

```bash
.venv/bin/python -m cli mcp list-tools
.venv/bin/python -m cli mcp inspect-tool check_tcp_port
.venv/bin/python -m cli mcp --scenario service_unavailable call check_tcp_port --arguments '{"host":"example.com","port":443}'
```

The client starts a stdio server, discovers six tools and returns a refusal for the simulated connection. The port is a JSON integer.

## 6. Retrieve technical knowledge

Prepare the encoder and index as described in [INSTALL.md](INSTALL.md). Keep the model cache offline.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m cli retrieve "What does a TCP connection refusal indicate?" --top-k 3
```

Read the ranked passages and their cosine distances. A missing listener or an active rejection can explain a refusal. The test cannot identify the rejecting device.

## 7. Run the multi-agent workflow

Start the existing local Ollama server with `gemma4:e4b` installed. Check `ollama list`. Use an unused output folder.

```bash
mkdir -p data/lab
.venv/bin/python -m cli diagnose --model gemma4:e4b --scenario service_unavailable \
  --allowed-tools resolve_hostname,check_tcp_port --format human --trace \
  --output data/lab/https.json "Why is HTTPS unavailable? Only resolve example.com and check TCP port 443 using the hostname example.com, not an IP. Do not ping." \
  2>data/lab/https.trace
```

The workflow plans, collects evidence, retrieves passages and synthesizes a report. CPU inference can take minutes. Exit 0 indicates completion, 2 an incomplete result and 1 an error. Keep the evidence even when validation blocks publication.

## 8. Run from Streamlit

Keep the viewer from step 1 open or restart it with the same command. With Ollama and the index ready, select **Service unavailable** using the **Example request** control, confirm **Simulation** and the two permitted tools, then select **Run investigation** once. Check the progress events and final status. If the server disconnects, preserve the result and consult [Troubleshooting](docs/Troubleshooting.md). Keep live records private.
