"""Collect selected versions and local model metadata without sending inference requests."""
import hashlib
import tomllib
import json
import platform
import subprocess
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import httpx

from rag.embeddings import cached_snapshot
from rag.ingest import index_info, load_documents
from rag.models import MODEL_NAME

PACKAGES = ("langchain", "langchain-core", "langgraph", "langgraph-checkpoint", "langgraph-prebuilt",
            "langgraph-sdk", "mcp", "langchain-ollama", "ollama", "chromadb", "sentence-transformers",
            "torch", "streamlit", "altair", "uvloop", "pytest", "pytest-asyncio", "pydantic",
            "langchain-text-splitters", "transformers")


def ollama():
    """Read only the local server version and installed tags. Omit paths and templates."""
    try:
        info = {"client": subprocess.run(["ollama", "--version"], capture_output=True,
                                         text=True, timeout=10).stdout.strip()}
    except FileNotFoundError:
        info = {"client": "not installed"}
    try:
        with httpx.Client(base_url="http://127.0.0.1:11434", trust_env=False, timeout=5) as client:
            info["server"] = client.get("/api/version").raise_for_status().json()["version"]
            tags = client.get("/api/tags").raise_for_status().json()["models"]
        info["models"] = [{"name": m["name"], "bytes": m["size"], "digest": m["digest"],
                           "details": {k: m["details"].get(k) for k in
                                       ("format", "family", "parameter_size", "quantization_level")}}
                          for m in tags]
    except httpx.HTTPError as error:
        info["error"] = type(error).__name__
    return info


def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main():
    cpu = json.loads(subprocess.check_output(["lscpu", "-J"]))["lscpu"]
    fields = {item["field"].rstrip(":"): item["data"] for item in cpu}
    memory = {line.split(":")[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
              if line.startswith(("MemTotal:", "MemAvailable:"))}
    index = index_info()
    index.pop("path")
    snapshot = cached_snapshot()
    weights = snapshot / "model.safetensors"
    lock = Path("uv.lock").read_bytes()
    reference = Path("requirements-lock.txt").read_bytes()
    pins = dict(row.split("==") for row in reference.decode().splitlines() if "==" in row)
    result = {
        "os": platform.freedesktop_os_release()["PRETTY_NAME"], "kernel": platform.release(),
        "architecture": platform.machine(), "cpu": fields["Model name"],
        "physical_cores": int(fields["Core(s) per socket"]) * int(fields["Socket(s)"]),
        "logical_threads": int(fields["CPU(s)"]), "memory_KiB": memory,
        "python": platform.python_version(), "virtual_environment": sys.prefix != sys.base_prefix,
        "versions": {name: installed(name) for name in PACKAGES},
        "lock_sha256": hashlib.sha256(lock).hexdigest(),
        "reference_sha256": hashlib.sha256(reference).hexdigest(),
        "pin_mismatches": [name for name, pin in pins.items() if installed(name) and installed(name) != pin],
        "reference_only": [name for name in pins if not installed(name)],
        "lock_mismatches": [p["name"] for p in tomllib.loads(lock.decode())["package"]
                            if p["name"] != "netassist" and installed(p["name"]) != p["version"]],
        "ollama": ollama(),
        "embedding": {"name": MODEL_NAME, "revision": snapshot.name, "weights_bytes": weights.stat().st_size},
        "knowledge_base_documents": len(load_documents()), "index": index,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
