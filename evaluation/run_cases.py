"""Run one approved, single-use Stage 7 simulation from the project root."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import httpx

HTTPS = ("Why is HTTPS unavailable? Only resolve example.com and check TCP port 443 using the "
         "hostname example.com, not an IP. Do not ping.")
TRANSPORT = "resolve_hostname,check_tcp_port"
CASES = {
    "healthy": ("gemma4:e4b", "healthy_network", TRANSPORT,
                "Does the tested HTTPS endpoint appear reachable at the transport layer? Only resolve "
                "example.com and check TCP port 443 using the hostname example.com. Do not ping."),
    "disconnected": ("gemma4:e4b", "disconnected_interface", "get_network_interfaces,get_routing_table",
                     "Why may the wired network connection not be working? Inspect the network interfaces "
                     "and IPv4 routing table only. Do not ping."),
    "qwen-https": ("qwen3:4b-instruct", "service_unavailable", TRANSPORT, HTTPS),
    "gemma-https": ("gemma4:e4b", "service_unavailable", TRANSPORT, HTTPS),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--directory", type=Path, default=Path("data/experiments"))
    args = parser.parse_args()
    model, scenario, tools, problem = CASES[args.case]
    args.directory.mkdir(parents=True, exist_ok=True)
    path = args.directory / args.case
    result = path.with_suffix(".json")
    trace = path.with_suffix(".trace")
    if result.exists() or trace.exists():
        parser.error("Existing run retained. Choose a new directory for an independent experiment.")
    # Preflight only the existing local server. No pull, download or service launch.
    try:
        with httpx.Client(base_url="http://127.0.0.1:11434", timeout=5, trust_env=False) as client:
            tags = client.get("/api/tags").raise_for_status().json()["models"]
            running = client.get("/api/ps").raise_for_status().json()["models"]
    except httpx.HTTPError:
        parser.error("Local Ollama unavailable. See INSTALL.md.")
    if model not in {m["name"] for m in tags}:
        parser.error(f"Missing local model {model}. See INSTALL.md.")
    if any(m["name"] != model for m in running):
        parser.error("Another model is loaded. Wait for it to unload before running this case.")
    cmd = [sys.executable, "-m", "cli", "diagnose", "--mode", "simulation", "--model", model,
           "--scenario", scenario, "--allowed-tools", tools, "--task", "auto", "--strategy", "direct",
           "--top-k", "3", "--context", "4096", "--max-tokens", "1024", "--tool-tokens", "512",
           "--temperature", "0", "--llm-timeout", "600", "--max-calls", "6", "--max-rounds", "3",
           "--max-investigations", "2", "--ollama-url", "http://127.0.0.1:11434",
           "--format", "human", "--trace", "--output", str(result), problem]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with trace.open("x", encoding="utf-8") as log:
        print("Model already loaded:", bool(running), file=log, flush=True)
        code = subprocess.run(cmd, env=env, stderr=log).returncode
    if result.exists():
        saved = json.loads(result.read_text())
        print(args.case, saved["status"], saved["seconds"], "seconds")
    return code


if __name__ == "__main__":
    sys.exit(main())
