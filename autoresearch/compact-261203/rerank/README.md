# Local MiniLM reranking over full-turn Gemma

A local cross-encoder improved the **2 KiB** Gemma policy from **21 to 25 of 48** answers on conv-44 and tied at **104 of 150** on conv-47. It provided no 4 KiB lift. The **512-WordPiece** reranker improved by two and five answers versus equally capped Gemma. It approached Mem0’s reader cost on conv-47 while answering nine fewer questions correctly.

## Matched answers and serving cost

| Evidence | conv-44 correct / 48 | Reader tokens | Reader cost | Reader p95 | conv-47 correct / 150 | Reader tokens | Reader cost | Reader p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma, 2 KiB | 21 | 33,775 | $0.004019 | 1.400 s | 104 | 106,358 | $0.012218 | 1.220 s |
| Rerank, 2 KiB | 25 | 33,693 | $0.003985 | 1.327 s | 104 | 106,629 | $0.011728 | 1.338 s |
| Gemma, 4 KiB | 30 | 60,396 | $0.006987 | 1.395 s | 110 | 189,856 | $0.019265 | 1.566 s |
| Rerank, 4 KiB | 30 | 60,492 | $0.007453 | 1.709 s | 109 | 189,769 | $0.019940 | 1.402 s |
| Gemma, 512 WordPieces | 22 | 31,133 | $0.003721 | 1.084 s | 101 | 96,938 | $0.010253 | 1.188 s |
| Rerank, 512 WordPieces | 24 | 31,173 | $0.004098 | 1.400 s | 106 | 97,095 | $0.010566 | 1.310 s |
| Native Mem0 | 29 | 22,885 | $0.002752 | 1.671 s | 115 | 90,341 | $0.010612 | 1.613 s |

At matched 2 KiB, the paired difference was +8.33 percentage points on conv-44 (conditional 95% interval +2.08 to +16.67) and 0.00 on conv-47 (−5.33 to +5.33). Conv-44 gained two multi-hop, one open-ended and one temporal answer. Conv-47 gained two single-hop answers and lost two open-ended answers. At 4 KiB, the reranker tied on conv-44 and lost one open-ended answer on conv-47.

At 512 local WordPieces, the paired reranking change was +4.17 points on conv-44 (−6.25 to +14.58) and +3.33 on conv-47 (−1.33 to +8.00). It gained four multi-hop answers and lost two temporal answers on conv-44. It gained three single-hop and two temporal answers on conv-47. Relative to Mem0, the 512-WordPiece arm used 36.22% more reader tokens on conv-44 and 7.48% more on conv-47. It scored five and nine fewer correct answers, respectively. Intervals resample paired questions conditional on the given history.

## Local work and integrity

The pinned MiniLM model ran offline in CUDA. It scored a union of the two 32-turn Gemma shortlists per question, for 8,410 query/turn pairs. All 396 reconstructed Gemma packets were byte-identical to their frozen pre-rerank counterparts. Gemma document encoding took 0.826 s and 0.525 s. The cross-encoder required no document index build. Both models loaded in 8.43 s. Incremental cross scores took 15.55 ms p95 on conv-44 and 13.73 ms on conv-47. Separate base candidate scoring p95 was 1.31 ms and 1.13 ms. Final packing took at most 1.15 ms p95. These are separate per-stage measurements. Full source turns, speaker and observed date retained their original boundaries.

The four challenger conditions covered 792 outcomes, with 36 exact prior reader/judge reuses and two same-stage shared envelopes. All 754 newly metered readers matched the freeze and received usable native grades. No costs or reservations remain outstanding. New reader-plus-judge spend was **$0.074566**. Both histories are previously evaluated fixed panels. Conv-47 continues to use the verified alternative source-preserving reconstruction.

[Protocol and public model checkpoint](protocol.md) · [Matched outcomes and uncertainty](result.json) · [Local cost and exact parity](local-cost.json) · [Frozen plan](freeze.json)
