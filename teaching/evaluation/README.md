# Evaluation files

These tables cover the classroom selection. The instructor's full historical inventory includes private live runs and stays on the development machine. The source identifiers point to the original experiments. The source_file column locates the distributed copy. Use the manifest in [demo-results](../demo-results/README.md) to check provenance.

- **inventory.csv** preserves recorded configuration, status and provenance. A missing field is marked unavailable.
- **evaluation.csv** contains only genuine workflows. The controlled replay is excluded from performance analysis.
- **invocations.csv** lists each model invocation once. Read phase alongside the invocation number to distinguish corrective synthesis from an initial pass.
- **phases.csv** groups call durations by model and phase. These are descriptive samples across different tasks and versions.

The extractor counts the original execution blocks in the plan, diagnostic visits, knowledge visits and reports. It never adds the full handoffs nested inside a report. The sum of bytes counts each delivery, including repeated delivery of the same observations. Estimated input and generation limits are budgets. The actual prompt and generated totals come from the model. LLM time is wall time around the call, including the model's own loading, processing and generation. Subtracting LLM wall time, measured dispatch time and retrieval time from total elapsed leaves unclassified time, including initialization and orchestration.

Recreate the tables in a separate directory from the project root.

```bash
.venv/bin/python -m evaluation.summarize_results --teaching --output data/lab/metrics
```

Do not pool historical results into a controlled model ranking. Use [the rubric](../EvaluationRubric.md) to grade report quality separately.
