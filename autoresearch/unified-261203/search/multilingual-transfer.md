# Serbian/English retrieval transfer

The two reported failures reproduced on the current tree in `tests/bench/test_sr_en_fixture.py`. Running the file with `-m "not slow"` returned two failures, three passes, and one deselection. The registered `sr_en_kvark_v1` fixture contains two histories and six probes, including three cross-script probes and two conflict-resolution probes.

| Retrieval check | MockEmbedder | Cached MiniLM |
|---|---:|---:|
| Evidence hit@1 | 1/6 | 4/6 |
| Evidence hit@3 | 3/6 | 4/6 |
| Evidence hit@5 | 4/6 | 5/6 |
| Context substring match@5 | 4/6 | 5/6 |
| Cross-script evidence hit@5 | 2/3 | 3/3 |
| Current evidence ahead of stale evidence at 5 | 1/2 | 1/2 |

The table uses a search limit of five, as in the first failing test. Its MockEmbedder assertion expects 3/6 at rank 1 and measured 1/6, a two-probe shortfall. Two fresh full MockEmbedder replays produced identical receipt digests. The other asserted retrieval targets in that test would also be missed.

The second test sets the search limit to three. Its MockEmbedder result at rank 1 was 2/6 for real queries and 1/6 for gibberish, a margin of 0.167 against the required 0.300. At rank three, the margin was 0.500, from 5/6 versus 2/6. Replay sends the largest requested cutoff to hybrid search, which uses the limit to size its candidate lanes. The rank-1 measurements across the two tests therefore came from different candidate pools. MockEmbedder is a deterministic hash encoder; the first-column scores characterize the fixture and hybrid pipeline under that substitute.

I ran the six unmodified probes once with the same cached `all-MiniLM-L6-v2` snapshot used by the unified benchmark, `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The replay used isolated stores, logical probe times, and reranking disabled. Both Hugging Face offline flags were set and outbound socket connects in the replay process were blocked. There were no model-generation calls, empty retrievals, abstentions, or quarantined events. The MiniLM result covers the three cross-script fixture probes and still misses one of two current-over-stale checks. This is retrieval behavior on a generated six-probe fixture. The zero-lexical-overlap translation fixture has separate coverage and its slow encoder comparison was outside this run.

The [aggregate and per-probe receipts](multilingual-transfer.json) record the fixture hash, encoder fingerprints, requested cutoffs, event IDs, and scores.

