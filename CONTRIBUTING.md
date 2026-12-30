# Contributing

Contributions should be compatible with the project's [Apache-2.0 license](LICENSE). Submit material you have the right to contribute. Identify third-party sources and preserve applicable copyright notices, license terms and attribution. See [third-party materials](docs/ThirdParty.md).

## Development

Use [INSTALL.md](INSTALL.md) on Linux x86-64. Keep the public API, configuration defaults and simulation fixtures stable. Explain changes in terms of an observable behavior. Submit a minimal test for the affected boundary and a reproduction command. Use simulated data or authorized loopback checks.

```bash
uv lock --check
uv sync --locked
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m pytest -q
.venv/bin/python -m agents.workflow | diff - docs/diagrams/workflow.mmd
.venv/bin/python -m evaluation.verify_demos
```

The full suite needs the cached encoder and a ready index. Tests use controlled responses for generation. Label any actual local inference separately. Preserve the distinction between evidence, interpretation, report validation and routing. Avoid assumptions about exact model wording.

Keep live records, model weights, environments, credentials and generated data outside version control. For new classroom examples, document the source and status, verify the viewer contract and review both structured and free-text content. Update the allowlist in `evaluation/package_teaching.py` and inspect the resulting ZIP.

When changing dependencies, update direct requirements in `pyproject.toml` and regenerate `uv.lock` on the supported platform. Keep PyTorch's index explicit. Record deviations from the reference pins. For a security issue, contact the operator privately with a synthetic reproduction.
