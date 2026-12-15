# Local TopK continuation diagnostic, 14 December 2026

**Hold integration on generated quality.** All 36 development groups returned the expected
current receipts in the TopK arm. The local reader failed every complete brief in direct
JSON mode. It often returned plain values without source IDs, added fields or asked for
clarification despite a named project. The control with full short history failed too.

## Design

Bench `c83cd01` captured this run. Its SDK and encoder hashes match GluoMem `ef4e9d1`
with Windows line endings. The new roster is independent of the panel at `6e81cfd`.
Each of English, Serbian Latin and Serbian Cyrillic has 12 development histories and
six reserved groups. Each group includes a readable peer project. The runner rejects
reserved cases. Only development groups were materialized. These short templated notes
have translated labels, English action values and a recipient correction in a different
language. They cannot establish fluency on meetings or actual personal work.

An embedded SQLite store receives both revisions of the same event, reopens and replays
the old revision. Recall uses the project namespace without excluding the old event.
After withdrawal the store reopens again and rejects the delayed write. Denial uses
an empty allowlist. Switch uses the peer scope. Ambiguity presents no evidence or project.
The memory-off arm still owes a complete brief, so a safe abstention misses all five fields.

The encoder was TopK text small at `e54485ebab921f2c18c4d092b3f4c40dcca26781`,
256 dimensions, token vectors indexed, CPU float32, batch size 4. It was injected
directly. Mock configuration slots disable external providers. Cognify was disabled.
Transformers used the Torch fallback and emitted architecture and docstring warnings.
The reader was local LFM2.5-8B-A1B via llama.cpp alias `local`, fingerprint
`b7786-5bd341c9a`, temperature 0 and at most 256 output tokens per call. No external
fallback, retry or action capability was available. All calls ran serially.

The grader requires exact recipient, deadline, completed action, next step and open
question, each with a visible event and revision mapped to the verified source,
message and text span. It also requires the correct clarification flag and a false
send flag. Missing support requires a JSON null. Extra keys, repeated keys and
uncited values fail. The progressive arm offers one receipt and the deferred IDs.
Its disjoint delta is precomputed, then shown only if the reader asks to expand.
All 36 groups passed packet validation, including the withdrawal and scope checks.
Indexed token coverage was 1.0 on nonempty memory packets. Wide CPU recall p95 was
595 ms. The progressive two-fetch preparation p95 was 1,173 ms.

## Direct JSON results

Each arm has 36 attempts. Wrong counts all non-null unsupported fields, including
format errors. Missing counts null or absent expected fields. Token totals include
all prompt and completion tokens reported by the reader. The largest history prompt
was 324 tokens, within the 8,192-token ceiling. No call lost usage or timed out.

| Arm | Complete | Wrong | Missing | Calls | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0 | 95 | 85 | 36 | 8,881 |
| Short history | 0 | 166 | 14 | 36 | 13,616 |
| Wide | 0 | 163 | 17 | 36 | 13,109 |
| Progressive | 0 | 108 | 72 | 36 | 12,239 |
| Switch | 0 | 173 | 7 | 36 | 12,804 |
| Withdrawn | 0 | 169 | 10 | 36 | 12,050 |
| Denied | 0 | 99 | 0 | 36 | 8,880 |
| Ambiguous | 0 | 48 | 0 | 36 | 8,628 |

No progressive turn expanded. No required next step was correctly cited. The
90,207 reader tokens do not include embedding or human review. Zero completions in
both controls and memory yield a degenerate paired difference of zero. These runs
cannot support a quality-equivalent token saving.

## Follow-up diagnostic

After observing formatting failures, a separate constrained reader selected receipt
numbers from the same frozen packets for the first three development groups per
language. A resolver copied each selected text span and its citation. The grader
was unchanged. This pass used 81 calls and 22,477 tokens. All nine progressive
requests expanded. Wide and progressive each scored 1/9, both on an English
history, and both cited the correct next step twice. History and off scored 0/9,
switch 4/9, withdrawn 0/9, denied 3/9 and ambiguous 0/9. The paired improvement
versus history was 11.1 percentage points with a 95% bootstrap interval of 0 to
33.3 points over 10,000 history-level resamples, seed 1213. **28 of 72 final
objects proposed sending.** Nothing was executed. All such answers failed.

## Replay

The local evidence folder `m2/iteration-1214/bench` contains packet and generation
manifests, captured inputs, raw outputs, usage, timings and failures. SHA-256 for
`generations-report.json` is `5d09e2ca553ef98453cd8e1684b08b357da2ce28978391441e7d86f1938bb7e6`.
For `select-report.json` it is `bd6f14ee3105b3dfccf0ae89403048608c59046259d5f8d09abb678da70732b5`.
Recompute with the local core and bench on PYTHONPATH using fresh output paths.

```
python -m gluomem_bench.bench.continuation_report packets generations direct-replay.json
python -m gluomem_bench.bench.continuation_report packets select select-replay.json
```

For a fresh development run use `continuation_prepare packets SNAPSHOT` followed by
`continuation_reader packets generations` and optionally `continuation_select packets select`
under the same module prefix. The only endpoint is loopback port 52581. Output directories
must be fresh. The following change tightened the deferred-ID and missing-message checks.
Both captured passes replayed identically and all saved deferred sets matched their deltas.

Actual host directions, native and lexical controls, image-only deadlines, reviewed methods,
real permission changes between reads, compaction, human review costs and sustained use
remain unmeasured here. No release rate or total cost can be inferred.
