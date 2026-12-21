# Held-out service recall

This benchmark measures source retrieval from a 30-candidate scoped pool. It uses
60 public-dataset questions and the exact wording of one annotated source per
question. The freeze is recorded in
[the selection manifest](../benchmarks_data/heldout_recall_v1.json). The
original experiment, published benchmark campaigns and tuned configurations
have their own protocols.

## Generate the frozen input

Place [LongMemEval Oracle](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json)
and [LoCoMo](https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json)
in a local data directory. The generator checks the SHA-256 of both files before
parsing. Run this from the checkout root.

```sh
python -m gluomem_bench.heldout_recall generate \
  --dataset-dir /path/to/datasets --output /tmp/heldout.json
```

The export contains rows of `[group, id, query, source_wording]` with exact
source strings and questions. The SHA-256 must be
`ea4b7b52a7415dd21bf09b897413ed3d15b49bf11ba6d2b05ddbfedeca18f3ae`.

- `preference` is a runner compatibility label. This pool uses LongMemEval
  single-session user questions with one answer-marked user turn. The prior
  exploratory run used all 30 preference questions available in Oracle.
- `dialog` uses LoCoMo category 4 single-hop questions whose sole evidence
  pointer resolves to a dialogue turn. The query and turn text are preserved
  verbatim. The pool does not include speaker metadata or image captions.

Within each group, candidates are considered in SHA-256 order using the fixed
selection string `gluomem-heldout-recall-v1` and candidate ID. Selection
excludes IDs, questions, and sources found in the 90-row exploratory input,
using the digest-only exclusion list in the manifest. Questions and sources
are unique after Unicode NFKC normalization, case folding and punctuation
normalization across both new pools. The gold answer must appear as a contiguous
normalized word sequence in the annotated source and be absent from the other
selected sources. These checks establish exact-text separation from that
exploratory input. Paraphrases, possible overlap with other public evaluations
or model training, and corpus-wide generalization are outside this check.

## Exercise the service and replay observations

Use your GluoMem worker and signed service runner in a scratch scope. Run the
normal ingestion lifecycle for each candidate and wait for all sources to be
queryable. Keep the dataset ID mapped to the service event ID and verified
source reference. For every query send the exact question to
`POST /v1/memories:recall` with the 30 event IDs of its group in
`only_event_ids` and `k` of at least 3. Use `include_sources: true` when
recording attached citations. Keep the evidence field, profile, and request
shape fixed across variants. For paired runs use the same case order,
candidate order, timeouts, and warm-up procedure.

Measure wall-clock latency around each completed lookup or terminal error.
Pass the successful decoded response, wall-clock latency, and a mapping from
source references to dataset IDs to `record_observation` in
`gluomem_bench.heldout_recall`.

The default `source_field="sources"` reads matched citations from
`hits[].sources[].source_ref`. Use `source_field="provenance"` for a signed
service path that exposes the verified source references in
`hits[].frame.provenance[].source_ref`, such as a path with `include_sources`
disabled. The frame list contains matched provenance entries and can omit
citations present in the attached list. Score both variants using the same
field and record which field you used.

The recorder preserves hit order, collapses duplicate dataset IDs, and records
the service's `abstained` flag and total `hit_count`. It emits an opaque marker
for each unknown source reference or hit without evidence in the selected
field. These markers fail the in-scope check. Keep credentials and raw service
responses outside this checkout.

```json
{"group":"preference","id":"c8c3f81d","elapsed_ms":92.1,"ranked_ids":["c8c3f81d"],"abstained":false,"hit_count":1}
```

Use an empty ranking for a successfully completed lookup with zero hits. For
failed lookups add a short nonempty `error` label and leave the ranking empty.
The scorer rejects extra or duplicate observation keys and reports missing rows
against the original denominator.

```sh
python -m gluomem_bench.heldout_recall score \
  --cases /tmp/heldout.json --observations /tmp/recall-observations.jsonl
```

For each pool, divide `first_choice_by_175ms` by its 30 scheduled cases for
the primary metric. The 175 ms deadline is inclusive. `expected_in_top3`
is independent of latency. Any out-of-pool reference fails both measures,
even if the expected source appeared. The report also counts service errors,
missing observations, successful calls without ranked citations, and calls where
the expected source was absent from the response. The nearest-rank p95 uses
all observed wall-clock attempts, including failures with recorded latency.

Record which service and worker revisions actually ran, the search profile,
candidate ingestion and completion counts, and how the runner measured latency
alongside the JSONL. Replay computes the same counters for the same observations.
The JSONL itself carries no attestation of service execution. A runner limited
to one returned choice can measure first-choice recall. A separate service
observation with ranked results is needed to measure top-three recall.

## English and Serbian controls

[The synthetic control cases](../benchmarks_data/heldout_recall_controls.json)
cover abstention, correction, and two-source evidence in each language. Use a
fresh scope for each control. For correction cases ingest the stale fact first
and apply the ordinary update or withdrawal mechanism when adding the current
fact. Keep the stale reference available to identify if it leaks into the
response. Send the exact query in the fixture and use the same observation
format, with the fixture group and case ID.

```sh
python -m gluomem_bench.heldout_recall score \
  --controls benchmarks_data/heldout_recall_controls.json \
  --observations /tmp/control-observations.jsonl
```

A clean abstention requires `abstained: true`, `hit_count: 0`, and an empty
ranking. Older observations without the service metadata can still be replayed,
and only observations with both fields can earn abstention credit. A verified
correction returns the current source first by 175 ms and omits the stale
source from the selected response evidence. A multi-evidence success returns every required source in the first
three ranks. These are source-level smoke cases for documented facts,
correction and multilingual retrieval. Their scope is the service response on
these six examples.
