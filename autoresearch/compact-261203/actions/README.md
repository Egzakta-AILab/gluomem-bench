# Field-local action verification

The first reader receives verified active excerpts only. It makes an independent decision per argument and returns a literal value with a citation and a longer supporting clause, or marks the argument missing, ambiguous, or in need of a prior edition. A selective second read sees only the unresolved arguments it is asked to verify. An active retry receives active excerpts. A prior-edition retry can see the previously admitted older evidence and can cite only a superseded source. A local reducer verifies normalized literal value and clause, enum, citation membership and source status. It leaves semantic target and applicability judgments to the readers.

The evidence envelope was capped at 4 KiB per dispatch. Serving inputs were the request, requested arguments, optional enums and subject, clocks, and previously approved synthetic source excerpts. Expected values and task labels were used only for evaluation. Both readers used pinned DeepSeek V4.1 Flash with provider data collection denied.

## Development and freeze

The first version completed 95/160 actions with seven unsafe fills in 25 unknown fields. It completed just one of 47 historical requests. A single revision asked the reader to classify the field's temporal intent from the request before inspecting active evidence. The revised selective policy completed 103/160, with seven unsafe fills and zero nonhistorical exposure to older evidence. Retrying missing fields gave the same 103 exact actions at higher token cost. The frozen selection maximized exact actions minus twice the unsafe fills, with exposure and tokens as tie-breakers. The holdout run checked the development policy's exact source hash before dispatch. [Initial development](dev/summary.json) · [Revised development](dev-v2/summary.json) · [Frozen selection](selection-v2.json)

## Held comparison

| Policy | Exact /299 | Fields /491 | Historical /59 | Unsafe /80 | False abstentions | Older evidence on nonhistorical /240 | Tokens | Standalone USD | Pipeline p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Broad history gate | 217 | 372 | 28 | 41 | 18 | 0 | 218,333 | $0.027722 | 2.77 s |
| Gated one-call verifier | 228 | 387 | 22 | 28 | 24 | 0 | 249,390 | $0.031142 | 2.56 s |
| One-call mixed verifier | 238 | 405 | 30 | 28 | 8 | 112 | 157,362 | $0.019251 | 1.36 s |
| Prior draft and repair | 242 | 410 | 35 | 28 | 5 | 112 | 307,905 | $0.038005 | 2.67 s |
| Field-local selective | 190 | 334 | 12 | 32 | 76 | 0 | 221,748 | $0.022772 | 1.89 s |

The selective policy beat the mixed verifier on seven actions and lost 55. Its 16.1 percentage-point exact-action deficit had a history-cluster interval from −19.9 to −12.0 points. It sent older material for 15 historical requests and made a second read for 73 actions. The 372 holdout calls settled for $0.022772. Both development iterations together used 476 calls and cost $0.024186, for **$0.046958 total**. Pipeline p95 adds saved local lookups and observed reader wall times per request. [Held scores and economics](holdout/summary.json) · [Holdout usage](holdout/usage.json)

Against each cited verifier, the new policy corrected five unsafe fills and introduced nine on other unknown fields. The broad gate archive supplies aggregate unsafe counts but does not retain per-field values in the scored rows. No holdout policy exposed a withdrawn source or emitted a listed withdrawn value. The remaining unsafe fills still matter because other eligible records can supply a plausible but inapplicable value. [Field audit](holdout/field-audit.json)

The temporal classifier called 26 historical fields supported from current evidence and marked 29 missing. Only 26 fields were routed to a prior edition. A literal clause does not prove attribution or timing. The measured reduction in exposure came with more unsupported fills than the cited controls and sharply more false abstentions. This policy remains an experiment.
