# Standard LoCoMo reader repeatability

The frozen standard GluoMem evidence scored **12/32 in both the original run and the rerun**. The judge agreed on all 32 question scores. Reader text was identical on 19 questions and differed on 13.

| Original to rerun | Questions |
|---|---:|
| Correct to correct | 12 |
| Correct to incorrect | 0 |
| Incorrect to correct | 0 |
| Incorrect to incorrect | 20 |

Before the replay, the script ranked all 150 `conv-47` question IDs by ascending SHA-256 of `gluomem-standard-evidence-rerun:v1:` followed by the full ID. It replayed the first 32. No scores or categories entered selection. Each question got one reader call and one judge call with the original standard evidence bytes, prompts, references, model, temperature zero, and output limits. The OpenRouter route denied data collection. No store or dataset was rewritten. [Reproduction script](locomo-standard-control.py)

All 64 calls settled with 15,072 prompt and 644 completion tokens. The provider reported **$0.0020333905**. Per-call upward rounding in the shared ledger charged $0.002066, with zero unsettled holds. The hard limits were $0.07 for this run and $48 in the shared ledger. The original workspace has `plan.json` and `summary.json` under `../tmp/deepseek-suite-50/locomo-standard-control/`. [Readback and reproducibility code](locomo-standard-control.py)

On this slice, reader text varied even though the binary scores stayed stable. The two passes used the same reader and judge on one conversation. The control does not measure repeatability of the source-enabled arm or of either arm on other users. [Source-enabled replay](LOCOMO_SOURCE_LOOKUP.md)
