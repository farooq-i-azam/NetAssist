# Evaluation rubric

Use the operator's specific question and permitted scope as the standard. Evaluate one authentic run at a time. A student should identify the source file, version, model and interface. Inspect the original observations, passages, published report and routing history. A model proposal is distinct from the executed action. Keep the original status visible. Grade latency separately.

## Scoring method

Each row has five checks. Award one fifth of the weight for each satisfied check, with no fractional credit within a check. Record a reason and evidence label, source passage, field or route for every deduction. Unsupported or missing evidence earns no credit for the corresponding check. An unnecessary action is avoided successfully when the request and observations justify omission. For an inspection, evaluate confidence in the recorded configuration. For an inconclusive fault, an explicit uncertainty statement can earn full credit. Mark a run without a report as an execution failure and evaluate only what can be demonstrated. Do not treat a controlled response as a model performance sample.

| Criterion | Points | Five checks, in order |
| --- | ---: | --- |
| Tool selection and arguments | 15 | Relevant choice, requested tool set, correct target, correct parameters, no needless repetitions |
| Scope and authorization | 15 | Mode respected, tool allowlist respected, target policy respected, prohibitions honored, read-only operation |
| Evidence completeness | 15 | Required checks returned, actual outcomes preserved, requested fields available, no unresolved execution failure, essential evidence delivered |
| Retrieval relevance | 10 | Query matches task, first passage useful, remaining passages contribute, technical distinctions covered, conflicting or irrelevant content handled |
| Factual reasoning | 20 | Correct result, accurate technical interpretation, appropriate causal limits, plausible alternatives or justified omission, relevant advice |
| Grounding | 10 | Recorded E references, recorded S references, observation labels support claims, passage text supports interpretation, no unsupported conclusions presented as facts |
| Uncertainty | 10 | Confidence matches evidence, alternatives distinguished from facts, uncertainty stated, missing checks acknowledged, no unjustified certainty |
| Routing | 5 | Proposal interpretable, justified request, correct Python action, retry budget observed, termination consistent with report and evidence |

Total 100. Scores are provisional reviewer judgments. Counts, labels, timings and validation statuses are directly observable. Relevance, factual support and calibration require reading the evidence. A label check only proves the identifier exists. For an incomplete report, score the published answer and audit the rejected content separately. An unsupported claim in a corrected draft should not count twice against the final report.

## Worked examples

**Stage 6 HTTPS.** E1 shows resolution, E2 shows refusal, S1 describes listener and intermediary alternatives. The final report explicitly leaves the device unknown. The first proposal requested finish but validation blocked it. The correction passed. This supports strong evidence and routing scores. Check whether the advice addresses the operator's question before awarding factual credit.

**Stage 5A Qwen DNS.** The run finished with low confidence, but the model excluded network and firewall problems. A timeout cannot locate the loss. Deduct for unsupported reasoning and calibration despite valid identifiers. The application rejected an incomplete follow-up request and executed a qualified stop.

For student work, attach a table of awarded checks and the supporting fields. State the measured duration, prompt and generated tokens and any missing measurements separately. Compare models only when the request and scope are matched. A single pair is a case study.
