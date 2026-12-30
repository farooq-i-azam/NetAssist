# Troubleshooting

Use a fresh terminal in the project root. Keep the original error, report and trace. The [installation guide](../INSTALL.md) describes the supported environment.

| Symptom | Check and next step |
| --- | --- |
| Index conflict or missing certifi | Run `uv lock --check` and `uv sync --locked` with the included project files. Remove a user-supplied global PyTorch index override. Only torch belongs on the CPU index. Check PyPI access and institutional mirrors. Keep the pinned versions. |
| Missing Python | Use `uv python list --only-installed` and, during setup, `uv python install 3.12`. Confirm the project interpreter with `.venv/bin/python --version`. |
| No compatible wheel or uvloop failure | Check `uname -m` and `getconf GNU_LIBC_VERSION`. Use Linux x86-64, CPython 3.12 and a compatible glibc. For Windows use WSL2. On macOS use a Linux guest. |
| Live command unavailable | Check `command -v ip ping getent resolvectl`. Request the missing package from your administrator. Use simulation for class work. A resolver fallback may report a local stub. |
| Ollama unavailable | Check `ollama list` and `ollama ps` in the same Linux environment as NetAssist. Check the local endpoint and the server terminal. Use the loopback launch command in INSTALL.md if stopped. |
| Model missing | Verify the exact tag with `ollama list`. During approved setup, pull the missing tag. The program does not substitute a model. |
| Server disconnected | Preserve the incomplete result. Check server logs, RAM and available storage. Close other memory-heavy applications. Keep one loaded model. Use the saved viewer for the class. |
| Insufficient memory | Inspect `free -h` and `ollama ps`. Let another idle model unload and stop concurrent jobs. Use saved results if inference is impractical. |
| Missing embedding cache | Check the pinned revision in `data/model_cache/`. Use the one-time download in INSTALL.md with offline flags unset, then restore them. |
| Missing or incompatible collection | Run `.venv/bin/python -m cli index-info`. Create a missing index with `ingest`. For incompatible settings, inspect the recorded configuration and protect any existing data before deliberately rebuilding the NetAssist collection. |
| Streamlit port in use | Check `ss -ltn sport = :8501`. Use the existing local instance if appropriate or choose another port, for example 8502, in both the launch command and browser URL. Keep the loopback binding. |
| Saved JSON rejected | Use one of the supplied result files under 5 MiB. The metadata index, individual worker handoffs and edited files may fail the viewer contract. |

## Read an incomplete report

Inspect `errors`, `termination`, `investigation_complete`, `routing` and the final report validation. A refusal or timeout is a network observation. An MCP error indicates a check failed to execute. A model can finish collecting evidence yet fail to produce a valid report. If a diagnosis was withheld, compare the original and corrected output in **Supervision**. Do not use a rejected answer as a confirmed diagnosis.

For a controlled replay, follow the [instructor guide](../teaching/InstructorGuide.md). For the limits of the evidence, consult the [scenario guide](DemoScenarios.md).
