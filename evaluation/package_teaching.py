"""Package the single reviewed NetAssist release. Run from the project root."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import hashlib
import re

from evaluation.verify_demos import main as verify_demos

ARCHIVE = Path("NetAssist-v1.0.0.zip")
ROOT = """README.md INSTALL.md QUICKSTART.md CONTRIBUTING.md LICENSE NOTICE CITATION.cff CHANGELOG.md
.gitignore .env.example .python-version .streamlit/config.toml
pyproject.toml uv.lock requirements-lock.txt cli.py config.py streamlit_app.py
docs/Architecture.md docs/DevelopmentRoadmap.md docs/DemoScenarios.md docs/Evaluation.md docs/Troubleshooting.md docs/ThirdParty.md
docs/diagrams/workflow.mmd docs/images/standard.png docs/images/evidence.png
examples/__init__.py examples/README.md examples/mcp_agent_demo.py
examples/mcp_agent_demo_dual_mode.py examples/rag_llm_demo.py
benchmarks/benchmark_models.py
teaching/README.md teaching/InstructorGuide.md teaching/StudentLabGuide.md teaching/EvaluationRubric.md
teaching/demo-results/README.md teaching/demo-results/sources.json
teaching/evaluation/README.md teaching/evaluation/Review.md teaching/evaluation/evaluation.csv
teaching/evaluation/inventory.csv teaching/evaluation/invocations.csv teaching/evaluation/phases.csv""".split()
MODULES = {
    "agents": "__init__ cli context demo_inputs diagnostic knowledge llm models policy prompts references state troubleshooting workflow",
    "diagnostics": "__init__ models network_tools simulator",
    "mcp_layer": "__init__ client server",
    "rag": "__init__ cli embeddings evaluation ingest models retriever",
    "ui": "__init__ runner settings statistics views",
    "evaluation": "environment package_teaching run_cases summarize_results verify_demos",
    "tests": "conftest replay_stage5b_patch test_agents test_mcp test_network_tools test_rag test_rag_llm_demo test_simulator test_stage5b test_ui test_workflow",
}
SCENARIOS = "disconnected_interface dns_failure healthy_network missing_gateway service_unavailable"
DOCUMENTS = "dns_troubleshooting http_troubleshooting linux_networking networking_fundamentals routing_troubleshooting tcp_udp_troubleshooting troubleshooting_cases"
DEMOS = "disconnected dns-incomplete gateway-inspection gemma-dns-stage5a gemma-https healthy https-before-replay https-replay https qwen-dns-stage5a"
SCREENSHOTS = {
    "docs/images/standard.png": "8cdd3ce928f4d9b50b7ce3bc8c5607cd9938d228c989a049f14accb447069d16",
    "docs/images/evidence.png": "92acd94d926f333ac54f5a4eb98cd607ec8bd10d0618450b9f08cd01e280539c",
}


def files():
    yield from map(Path, ROOT)
    for folder, names in MODULES.items():
        for name in names.split():
            yield Path(folder, name + ".py")
    for folder, names, ext in (("rag/knowledge_base", DOCUMENTS, ".md"),
                               ("scenarios", SCENARIOS, ".json"),
                               ("teaching/demo-results", DEMOS, ".json")):
        for name in names.split():
            yield Path(folder, name + ext)


def main():
    verify_demos()
    paths = sorted(files())
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate member")
    private = re.compile(r"/(?:home|Users|root)/|\b(?:eno\d|wlp\d|enp\d|wlan\d)|"
                         r"\b(?:192\.168\.|172\.(?:1[6-9]|2[0-9]|3[01])\.|10\.)\d+\.\d+\b")
    for path in paths:
        if not path.is_file() or any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError(f"Missing or linked file {path}")
        if path.suffix == ".png":
            if hashlib.sha256(path.read_bytes()).hexdigest() != SCREENSHOTS[path.as_posix()]:
                raise ValueError(f"Review screenshot {path}")
        elif private.search(path.read_text()):
            raise ValueError(f"Review {path} before distributing.")
    with ZipFile(ARCHIVE, "x", compression=ZIP_DEFLATED) as package:
        for path in paths:
            package.write(path, path.as_posix())
    with ZipFile(ARCHIVE) as package:
        if package.testzip() or package.namelist() != [path.as_posix() for path in paths]:
            raise ValueError("Invalid release archive")
        if any(package.read(path.as_posix()) != path.read_bytes() for path in paths):
            raise ValueError("Archive content mismatch")
    print(ARCHIVE, len(paths), "verified files,", ARCHIVE.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
