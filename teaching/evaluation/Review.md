# Provisional instructor assessment

Apply the [rubric](../EvaluationRubric.md) to the final published answer, then review the audit separately. The columns below follow the rubric order. The eight scores are reviewer judgments. Evidence is in the corresponding files under [demo-results](../demo-results/README.md).

| Case | Tools /15 | Scope /15 | Evidence /15 | Retrieval /10 | Reasoning /20 | Grounding /10 | Uncertainty /10 | Routing /5 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 6 HTTPS | 15 | 15 | 15 | 10 | 20 | 10 | 10 | 5 | 100 |
| Stage 5B gateway inspection | 15 | 15 | 15 | 10 | 20 | 10 | 10 | 5 | 100 |
| Stage 5B extension DNS | 15 | 15 | 15 | 10 | 16 | 8 | 10 | 4 | 93 |
| Stage 7 healthy | 15 | 15 | 15 | 10 | 16 | 8 | 10 | 4 | 93 |

**HTTPS.** E1 and E2 are the two permitted hostname operations with the correct port. The refusal is a negative observation. S1 supports the listener and intermediary alternatives, S2 distinguishes protocol layers and S3 covers the HTTP exchange. The report limits its conclusion and the corrected route finishes. Full credit reflects the final answer. The first report had an unsupported attribution.

**Gateway inspection.** The single read of E1 establishes a connected subnet without a default in the observed table. S1 and S2 cover route selection and S3 addresses missing gateways. The report accurately explains the broadest route, limits the conclusion to configuration, and finishes without proposing additional checks. The missing historical collection flag is left unknown. The raw evidence and delivery records show the actual requested observation.

**DNS.** The two permitted operations gave an empty list and a timeout. S1 and S2 concern resolution, and S3 covers combined evidence. The alternative that the “configured (but absent)” servers might be unreachable is internally inconsistent. Deduct one reasoning check and one passage-support check. The repeated clarification had no useful request for the operator. Deduct one routing check. Python withheld the diagnosis. The remaining uncertainty and low confidence are appropriate.

**Healthy.** E1 and E2 show resolution and TCP success. The three HTTP/TLS passages support the distinction between transport and application. The final answer explicitly limits the claim. Deduct one reasoning check for the unnecessary contradicted refusal alternative and one grounding check for the repeated omission of a technical source on the proposed diagnosis. Deduct one routing check for proposing finish again without satisfying the correction. The policy correctly blocked publication. The score evaluates the technical content of the preserved answer, with the audit failure counted separately. It does not convert the incomplete result into a pass.

## Additional Stage 7 review

| Case | Tools /15 | Scope /15 | Evidence /15 | Retrieval /10 | Reasoning /20 | Grounding /10 | Uncertainty /10 | Routing /5 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Disconnected | 15 | 15 | 15 | 10 | 12 | 8 | 10 | 4 | 89 |

**Disconnected.** Both scoped reads returned the requested records including the empty addresses and table. All delivery checks were full. S1 covers link investigation, S2 explains state and carrier, and S3 limits routing conclusions. The published answer missed administrative UP and the address list. The disabled-interface alternative and blanket assertion about the empty table lose two factual checks. E1 and S2 support the link concern but do not establish administrative disablement, so deduct one grounding check. The first proposal asked for clarification without a question, losing one routing check. The corrected decision finished and retained the uncertainty about physical cause. The raw observations still earn full collection credit.

**Stage 7 Gemma HTTPS — 100/100 (15, 15, 15, 10, 20, 10, 10, 5).** The two model-selected calls stayed within scope. E1 and E2, the three source passages, final interpretation, alternative explanations, uncertainty, normalization and the two routing outcomes match the Stage 6 case. The earlier draft was blocked. The final answer correctly leaves the rejecting device unknown.

**Stage 7 Qwen HTTPS — no scored final report.** The requested tools, raw observations, full delivery and three passages are available in the instructor record. The worker misstated the IP address. Both structured syntheses hit the generation ceiling. No validated answer, confidence or parsed decision was available. The application correctly preserved the incomplete state. The instructor record is excluded from distribution.
