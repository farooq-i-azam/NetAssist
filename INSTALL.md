# Installation

NetAssist runs from its source directory. The locked environment targets CPython 3.12 on Linux x86-64 with glibc 2.28 or later. The reference platform was Ubuntu 26.04.1 LTS, Python 3.12.16 and uv 0.13.13. The release uses a fresh project-local environment. Run all commands from the directory containing `pyproject.toml`.

## Choose a setup

| Use | Required |
| --- | --- |
| Saved viewer, conventional simulations, MCP and offline replays | Full Python environment |
| Retrieval and complete regression suite | Python environment, cached MiniLM and a ready Chroma index |
| Agents and integrated investigations | All of the above and local Ollama with a supported tag |

Initial package installation and missing model downloads require internet access. Use approved institutional mirrors where appropriate. Offline use is possible once the needed files are local. Allow about 20 GB of free disk for the full setup and download caches. The reference machine had 16 GB installed RAM. Gemma occupied 6.6 GB on disk, Qwen 2.5 GB and MiniLM weights about 91 MB. These are planning estimates. Actual memory use depends on the loaded model, context and other processes.

## Ubuntu and compatible Linux distributions

Use a recent Ubuntu release or compatible x86-64 Linux distribution with glibc, a working Python 3.12 interpreter or uv-managed Python, and a browser for Streamlit. Check the platform and utilities.

```bash
uname -m
getconf GNU_LIBC_VERSION
command -v curl unzip ip ping getent
command -v resolvectl
```

If missing, ask the system administrator to provide the distribution packages. On Ubuntu the relevant packages are `curl`, `unzip`, `iproute2`, `iputils-ping`, `libc-bin` and optionally `systemd-resolved`. The last four support live diagnostics. DNS configuration falls back to reading `/etc/resolv.conf` when the resolver utility is unavailable. No privileged operation is needed to run the simulation.

Install uv if necessary. Review the official installer before executing it. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
curl -LsSf https://astral.sh/uv/0.13.13/install.sh -o install-uv.sh
less install-uv.sh
sh install-uv.sh
uv --version
```

Open a new terminal if necessary to pick up the installer path. If Python 3.12 is missing, use `uv python install 3.12`. Avoid activating another project's virtual environment.

## Obtain the source

Choose either the versioned ZIP or a Git checkout.

**ZIP.** From the directory containing the archive, run:

```bash
mkdir netassist-1.0.0
unzip NetAssist-v1.0.0.zip -d netassist-1.0.0
cd netassist-1.0.0
```

**Git.** Once the source is published, clone the default branch. Use the ZIP above if the repository is still empty. Verify the version in `pyproject.toml` before proceeding.

```bash
git clone https://github.com/farooq-i-azam/NetAssist.git netassist-1.0.0
cd netassist-1.0.0
```

## Synchronize the Python environment

Run these commands from either source tree.

```bash
uv sync --locked
uv pip check --python .venv/bin/python
.venv/bin/python --version
.venv/bin/python -m cli --help
.venv/bin/python -m evaluation.verify_demos
```

[uv.lock](uv.lock) is the authoritative installation lock. It records resolved versions, sources and artifact hashes. Use `uv sync --locked` to enforce it. [requirements-lock.txt](requirements-lock.txt) records the historical Linux environment for comparing experiments. It includes the unused `langchain` umbrella package and serves as a reference for reproducibility.

The sync creates `.venv` and includes the development test group. The explicit CPU index provides only `torch==2.15.0+cpu`. PyPI supplies `certifi==2026.11.20` and the other packages. The old all-package index command can stop at a registry that has a package name but lacks the pinned version. Use the committed lock. [uv index rules](https://docs.astral.sh/uv/concepts/indexes/) · [PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/) · [Locked sync](https://docs.astral.sh/uv/concepts/projects/sync/)

For a classroom viewer, stop here and follow [Quick Start](QUICKSTART.md). The default Python installation is sufficient for inspecting the supplied records.

## Windows through WSL2

Native Windows is outside the supported environment. The workflow uses uvloop, and Linux commands and process tests require a Linux environment. On a Windows machine that supports WSL2, use the official instructions to enable it and install Ubuntu. This is platform guidance and has not been tested on Windows. [Microsoft WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install)

```powershell
wsl --install -d Ubuntu
wsl --list --verbose
```

Restart if prompted. Confirm Ubuntu uses WSL version 2 and an x86-64 guest. Work inside the Ubuntu filesystem, preferably in the Linux user's home directory. Install uv and follow the Linux instructions within Ubuntu. Run Ollama and Streamlit in the same guest. Open the forwarded localhost interface from the Windows browser where supported. Live diagnostics inspect the WSL environment, including its virtual interfaces and routes.

## macOS

The lock restricts resolution to Linux x86-64. Native macOS has different networking utilities and lacks Linux's `/proc` layout. Even where uvloop works, the live probes and integration tests assume Linux. Use an Ubuntu x86-64 VM with a browser inside the VM and follow the Linux instructions. Apple Silicon requires an x86-64 emulator or an appropriate remote lab machine. Emulation can be slow. These alternatives are untested. The VM reports its guest network configuration. Keep services bound to loopback.

## Prepare semantic retrieval

Download the exact revision once in a terminal without offline flags. This is a setup operation. It installs no additional Python packages.

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    cache_dir="data/model_cache",
    allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
    ignore_patterns=["onnx/*", "openvino/*"],
)
PY
```

Then use offline mode. Build the persistent index once on a fresh installation. Existing users can start with `index-info`.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m cli ingest
.venv/bin/python -m cli index-info
.venv/bin/python -m cli retrieve "What does a TCP connection refusal indicate?" --top-k 3
```

Expect seven documents, 36 chunks, normalized 384-dimensional vectors and cosine search. The cached model lives under `data/model_cache/` and the index under `data/chroma/`. See [Hugging Face download guide](https://huggingface.co/docs/huggingface_hub/guides/download) and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

## Local Ollama for new investigations

Install the Ollama binary using your institution's approved Linux method. The reference version is 0.40.21. Follow the [Linux installation guide](https://docs.ollama.com/linux). If an existing server already listens on loopback, use it. Otherwise, start one in a dedicated terminal. Keep cloud features disabled and allow one loaded model and one request at a time.

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NOPRUNE=true OLLAMA_MAX_LOADED_MODELS=1 \
  OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_KEEP_ALIVE=10m \
  OLLAMA_LOAD_TIMEOUT=10m OLLAMA_NO_CLOUD=true ollama serve
```

In a second terminal, check the service and download only missing tags during setup.

```bash
ollama --version
ollama list
ollama pull gemma4:e4b
# Optional for the comparison exercise
ollama pull qwen3:4b-instruct
ollama list
ollama ps
```

Use the same local server offline after setup. The default endpoint is `http://127.0.0.1:11434`. The application checks the configured endpoint for loopback use. The optional `.env.example` lists shell variables. The application does not automatically load a dotenv file. Use [Quick Start](QUICKSTART.md) for the first run.

## Verify

```bash
uv lock --check
uv pip check --python .venv/bin/python
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
.venv/bin/python -m agents.workflow | diff - docs/diagrams/workflow.mmd
```

The full suite uses the cached encoder and index, a real MCP subprocess and controlled model responses. No Ollama inference is necessary. An empty diagram diff indicates a match. For errors see [Troubleshooting](docs/Troubleshooting.md).
