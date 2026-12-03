# Field verification after the broad history gate

The gated verifier completed **228/299** actions exactly and sent eligible older evidence on **0/240** nonhistorical requests. It completed 10 fewer actions than the mixed-time verifier and 11 more than the broad gate with its compact reader. This is a post-hoc combination on the same synthetic holdout. [Policy freeze](freeze.json) · [Dispatch freeze](dispatch.json)

| Policy | Exact /299 | Correct fields /491 | Historical exact /59 | Unsafe fills /80 | False abstentions | Nonhistorical prior exposure /240 | Standalone USD | Pipeline p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed-time one-call verifier | 238 | 405 | 30 | 28 | 8 | 112 | $0.019251 | 1.36 s |
| Broad gate, compact reader | 217 | 372 | 28 | 41 | 18 | 0 | $0.027722 | 2.77 s |
| Broad gate, one-call verifier | 228 | 387 | 22 | 28 | 24 | 0 | $0.031142 | 2.56 s |

The gated verifier gained two cases and lost 12 against the mixed verifier, a −3.3 pp difference with a 95% history-cluster interval of −6.0 to −1.0 pp. Against the broad gate it gained 31 and lost 20, a +3.7 pp difference with an interval of 0.0 to +7.7 pp. Its 299 answers met the output schema. It produced three wrong values from older revisions and 35 from newer revisions. The mixed verifier produced five and 33, and the compact reader after the gate produced two and 34. Exposure to withdrawn sources and listed forbidden withdrawn outputs both stayed at zero. [Paired scores and economics](summary.json)

The original broad gate opened history on 47 requests. The verifier received the archived mixed-time evidence for those requests and an active-only packet for every other request. The hosted evidence section was at most 1,032 bytes. The simpler legacy local regex made no history selections and agreed with 252/299 archived decisions, so it was evaluated only for route equivalence. [Routing assignments](routing.json)

The replay reused all 299 router results and 175 verifier responses after matching the full reader messages, case identifiers, request keys and settled provider receipts. The remaining **124 new calls cost $0.007259** with 1.43 s provider p95. Standalone economics include the archived calls and sequential router-plus-reader latency, with archived native lookup measurements added. An initial local receipt query failed before network dispatch and was corrected before freezing the executed run. [New provider usage](usage-holdout-gated-verifier.json) · [Case scores](scores.json)
