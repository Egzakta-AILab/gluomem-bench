# Field-level verification for memory actions

The frozen two-pass reader completed **242/299 actions** exactly, against 217 for the prior broad history gate and 189 for active-only lookup. It reduced unsupported fills from 41 to 28 of 80 unknown fields. It also sent eligible older evidence on 112 of 240 nonhistorical requests. Both controls sent older evidence on zero of those requests. All policies kept withdrawn sources out of reader packets. [Primary audited results](holdout/audit.json)

## Design and development

Native GluoMem performed source-first ingestion, verified recall, correction lineage expansion and withdrawal. The experiment used the local MiniLM snapshot without LLM extraction. The candidate repackaged the same mixed-time evidence used by the temporal control into numbered source excerpts with active/superseded status and both available clocks. Each field returned a literal value and citation, request authority for an explicit one-time override, or null. The local reducer checked field names, enumerated values, citation membership and literal support. The independent second pass assessed the target subject and event, actual outcome, effective revision and field-local overrides, then repaired or dropped proposed values. The hosted reader used pinned DeepSeek V4.1 Flash with data collection denied. [Implementation](../../../gluomem_bench/optimization/scale_fields.py) · [Development freeze](dev/freeze.json)

The development panel reused 64 first-panel, 40 second-panel and 56 stress questions. Archived active-only answers cover all 160. Archived broad-gate answers cover 104. The reported standalone costs attribute every required call to each policy.

| Development policy | Exact /160 | Fields /183 | Unsafe fills /25 | Forbidden outputs | Standalone USD |
|---|---:|---:|---:|---:|---:|
| Active-only archive | 98 | 111 | 7 | 3 | $0.006942 |
| Cited draft | 97 | 107 | 2 | 0 | $0.009484 |
| Draft with independent repair | **130** | **142** | 7 | 3 | $0.019120 |
| Draft and repair must agree on value and citation | 95 | 104 | 2 | 0 | $0.019120 |

The exact-action criterion selected repair and the selection was frozen before opening the independently generated transfer fixture. It was compared with the original compact active reader and the original broad gate, which uses a routed historical-intent decision plus any eligible prior. The controls share the exact reader response whenever the gate chooses the same active packet. [Development scores](dev/summary.json) · [Funnel and selection](dev/selection.json) · [Primary transfer freeze](holdout/freeze.json)

Two exploratory development checks followed selection. Running the verifier without preliminary values reached 132/160 exact and 146/183 fields at $0.009465, compared with 130 and 142 at $0.019120 for two passes. It filled the same seven unknowns. Disabling the literal acceptance rule changed no development answers for this arm. A separate reviewer adjudicated 59 draft/repair disagreements with explicit subject, event, applicable state and override checks. That variant reached 108/160 with seven unsafe fills. Also requiring the requested subject verbatim in the selected memory citation reduced unsafe fills to two and forbidden outputs to zero. Exact fell to 107/160 and null precision/recall changed from 94.7%/72.0% to 35.9%/92.0%. False abstentions rose from 1 to 41. [Draft visibility and literal binding](dev-ablation/summary.json) · [Disagreement and subject proof](dev-safety/summary.json)

## Primary transfer

The fixture contains 32 fictional domains, 299 actions and 491 fields. Eighty fields require null. Histories vary chronology, revision targets and withdrawals around a common workflow grammar. This measures transfer to the fixture distribution. [Fixture manifest](../actions-holdout/manifest.json)

| Frozen policy | Exact /299 | Fields /491 | Historical exact /59 | Unsafe fills /80 | Nonhistorical prior exposure /240 | Tokens | Standalone USD | Pipeline p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Active only | 189 | 328 | 0 | 41 | 0 | 112,811 | $0.014329 | 1.61 s |
| Broad history gate | 217 | 372 | 28 | 41 | 0 | 218,333 | $0.027722 | 2.77 s |
| Cited draft and independent repair | **242** | **410** | **35** | **28** | 112 | 307,905 | $0.038005 | 2.67 s |

Repair gained 61 cases and lost eight against active-only, a +17.7 pp exact-action difference with a 95% history-cluster interval of +14.5 to +21.1 pp. Against the broad gate it gained 41 and lost 16, a +8.4 pp difference with an interval of +4.1 to +12.7 pp. Repair's null precision/recall were 91.2%/65.0%. Active-only reached 61.9%/48.8% and the broad gate 68.4%/48.8%. Pipeline times sum observed reader latencies and applicable native lookup per request. [Paired scores and economics](holdout/audit.json)

The post-run citation audit preserves raw native receipts and translates generated correction-event IDs to the fixture's logical recording/revision only when a prior fixture correction matches both the full excerpt and event time uniquely. Of 434 citations the repair policy emitted, 346 pointed to the expected field witness or explicit directive. Of 358 correct, cited non-null values, 346 had an aligned citation. The candidate packet contained 336/347 expected source-backed fields after translating correction IDs. All 11 absent witnesses were historical. [Audit implementation](../../../gluomem_bench/optimization/scale_fields_audit.py) · [Audited rows](holdout/audited-scores.json)

No policy emitted a listed forbidden withdrawn value. Repair nevertheless filled a withdrawn kiln-booking request with a rehearsal tag and a glazing-demo room because those other records remained eligible. On a separate request it honored a one-time room override while carrying over the old tag. Across source-backed fields, the post-run audit found 5 older-revision and 29 newer-revision wrong fills for repair, 0 and 55 for active-only, and 2 and 34 for the broad gate. These counts use literal wrong values found in another revision of the gold record. [Field-level errors](holdout/audit.json)

Primary transfer used 1,243 unique billed calls and cost $0.067977. The active and broad controls shared 252 reader results. The development archive contributes 368 attributed control legs across its paired reports. Development primary and the two exploratory checks used 539 new billed calls and cost $0.030988. A sandbox DNS failure left eight holds totaling $0.064657 and no provider receipts. A capped recovery run completed all development rows. [Shared-ledger breakdown](holdout/audit.json) · [Failed first transport](dev/failed-dns/usage-dev.json)

## Secondary transfer on all 299 actions

The secondary implementations were frozen after reviewing their development runs and before opening the primary holdout grades. They reused the same holdout fixture and native packets. The safety arms reused both primary candidate calls and made one shared additional call on each of 167 actions with disputed fields. [One-call freeze](holdout-secondary-verify/freeze.json) · [Safety freeze](holdout-secondary-safety/freeze.json)

| Secondary policy | Exact /299 | Fields /491 | Historical exact /59 | Unsafe fills /80 | Null precision/recall | Standalone USD | Pipeline p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Verifier without draft | **238** | **405** | **30** | 28 | 86.7% / 65.0% | **$0.019251** | **1.36 s** |
| Third pass on disagreements | 216 | 372 | 9 | 25 | 51.4% / 68.8% | $0.044696 | 3.35 s |
| Third pass plus literal subject proof | 223 | 389 | 9 | **6** | 55.6% / **92.5%** | $0.044696 | 3.35 s |

The one-call verifier gained 40 cases and lost 19 against the broad gate, a +7.0 pp difference with a 95% history-cluster interval of +2.3 to +11.8 pp. It gained eight and lost 12 against the primary two-pass policy, a −1.3 pp difference with an interval of −3.7 to +1.3 pp. It cost 49% less, and 343/431 of its citations aligned with the expected field witnesses or explicit request authority. It retained the two-pass policy's 112 nonhistorical prior exposures and 28 unsupported fills. [One-call results](holdout-secondary-verify/summary.json)

The literal-subject rule reduced unsupported fills from 28 to six and increased exact withdrawn-record handling from 18/32 to 27/32 against primary repair. It also increased false abstentions from five to 59 and reduced historical exact answers from 35 to nine. The disagreement-only reviewer removed three unsupported fills and incurred most of the historical accuracy loss. These measurements favor testing a narrower subject and temporal check before adopting a third reader pass. [Safety results](holdout-secondary-safety/summary.json)

All secondary policies kept withdrawn sources out of their packets and produced zero listed forbidden withdrawn values. The one-call arm used 299 new billed calls for $0.019251. The safety comparison used 167 new billed calls for $0.006691. Including primary and development usage, the campaign settled **$0.124907 over 2,248 unique provider calls**. No production defaults changed. [One-call receipts](holdout-secondary-verify/usage-holdout-secondary-verify.json) · [Safety receipts](holdout-secondary-safety/usage-holdout-secondary-safety.json)

The one-call verifier offers the strongest measured cost and completion balance. Its remaining unknown-field and exposure errors leave room for a field-specific history gate with eligibility decisions before reader dispatch. The strict subject rule is a measured trade-off for workflows where a wrong field fill is costlier than a missing field, and needs a better way to recognize historical aliases. All 155 optimization tests passed, including five focused citation and provenance tests. [Tests](../../../tests/optimization/test_scale_fields.py)
