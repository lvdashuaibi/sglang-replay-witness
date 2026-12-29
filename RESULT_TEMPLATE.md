# SGLang independent replay report

Complete one copy per TP setting. Attach the reviewed JSON, including mismatches or partial results. Leave unknown fields marked unknown.

| Run details | Observation |
| --- | --- |
| Date (UTC), TP size, visible GPU count and GPU model | |
| SGLang commit, local changes and package version | |
| Model revision, verification method and weight SHA-256 | |
| Python, Torch, CUDA runtime, driver and Triton versions | |
| Fixture and script SHA-256 | |
| Differences from the reference setup | |
| Exit code, status, last stage and error type if any | |

| Observation | Round 1 | Round 2 |
| --- | --- | --- |
| Full batch target IDs with source flag omitted | | |
| Full batch target IDs with source flag true | | |
| Full batch source IDs in both arms | | |
| Exact signature match? | | |
| Did the target change after removing row 7? | | |
| Did the target change with only the pair? | | |
| Did explicit false agree with omission? | | |
| Target IDs in isolation | | |

**Conclusion.** Describe which effects repeated and which differed. Distinguish a different token change, identical outputs and an incomplete run. Omit hostnames, private paths, credentials and raw prompts.
