# 4,096-byte cited replay

The two ceilings both retained all 100 shortlisted verified witness rows across all 28 requests. The largest packet used 1,054 bytes. Every rendered input matched its 1,536-byte counterpart exactly, so the replay reused the original reader results.

Exact results remained 15/20 actions, 3/4 known ordinary answers, and 4/4 unrelated questions. The 28 reused responses accounted for 10,470 input tokens and 393 output tokens, or $0.001443 at the original provider receipts. Recorded reader p95 was 1,241.49 ms. Recorded native recall plus local rendering p95 was 20.40 ms. The replay used zero new provider calls and incurred $0 in incremental spend.

The shortlist already fit the smaller ceiling on every case. These observations isolate the renderer's byte ceiling on this panel. They leave native shortlist quality and reader interpretation as separate factors.
