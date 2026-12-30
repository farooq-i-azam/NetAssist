# Saved simulation records

Import a JSON result through the Streamlit viewer. The [source index](sources.json) maps each teaching name to its original location. Each copy retains the original bytes and status. The viewer can read the controlled replay using its separate replay contract. No inference is needed.

| File | Origin | Classroom use |
| --- | --- | --- |
| `https.json` | Stage 6 Streamlit, Gemma, complete | Successful resolution, TCP refusal, blocked synthesis, corrected finish and inconclusive cause |
| `dns-incomplete.json` | Stage 5B extension, Gemma, incomplete | Empty nameserver list, timeout and rejected clarification. Collection is complete. |
| `gateway-inspection.json` | Stage 5B, Gemma, complete | One connected route, no default in the main table, no claimed fault. The collection flag was absent. |
| `https-before-replay.json` | Stage 5B extension, Gemma, incomplete | Original supervisor responses with a placeholder diagnosis |
| `https-replay.json` | Stage 5B final patch, controlled offline replay, complete | Same responses with placeholder normalization. Zero new inference, tool calls or retrievals. |
| `gemma-dns-stage5a.json` | Stage 5A, Gemma, complete | Historical qualified stop after an incomplete proposed follow-up |
| `qwen-dns-stage5a.json` | Stage 5A, Qwen, complete | Historical example of an unsupported firewall exclusion despite valid identifiers |

All addresses in the simulation observations are documentation values. The loopback stub mentioned in technical passages is a generic example. The name eth0 belongs to the synthetic fixtures. The collection excludes live records, screenshots, message dumps, credentials and private paths. Run `.venv/bin/python -m evaluation.verify_demos` to validate the files. The source index is metadata for verification and should stay outside the viewer.

**Stage 7 healthy.json** is an authentic Gemma transport check. Both requested actions succeeded. The workflow stayed incomplete because both proposed diagnoses omitted a technical reference. Use it to examine the difference between a correct observation and an accepted report.

**Stage 7 disconnected.json** is a completed Gemma workflow with an invalid clarification followed by a valid finish. Compare the raw flags and address list with the shorter published observation. The evidence supports a link issue without proving the physical cause.

The Stage 7 Qwen HTTPS result is documented in the [final report](../../docs/Evaluation.md). Its generated diagnostic summary mistyped an address outside the documentation ranges, so the original JSON remains instructor-only. For a direct two-model exercise, use the Stage 5A DNS pair above.

**Stage 7 gemma-https.json** is the new matching CLI example. The first synthesis was blocked for attribution and the corrected report completed with a null diagnosis. Compare it with the earlier Stage 6 browser record. The published reports match, while the timing records differ.
