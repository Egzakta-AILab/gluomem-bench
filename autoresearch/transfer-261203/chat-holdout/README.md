# Prospective synthetic conversation retrieval

The frozen unexpanded turn ranker beat native GluoMem on this small new panel. It improved three of 30 exact grades, lost none and covered one more supporting turn. Adjacent expansion gained one exact grade over unexpanded. That gain disappears when equivalent time wording is accepted. Expansion used about 46% more input tokens than unexpanded.

| Arm | Exact / 30 | Task macro | Supporting turns / 36 | All support / 24 | Reader input / output tokens | Reader cost | Retrieval p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native GluoMem | 21 | 66.67% | 34 | 22 | 31,988 / 265 | $0.004232 | 7.426 / 9.376 ms |
| Unexpanded turns | 24 | 79.17% | 35 | 23 | 19,652 / 252 | $0.002324 | 0.021 / 0.031 ms |
| Adjacent expansion | 25 | 81.25% | 35 | 23 | 28,672 / 256 | $0.002643 | 0.074 / 0.096 ms |
| Empty memory | 6 | 25.00% | 0 | 0 | 3,261 / 180 | $0.000524 | 0 / 0 ms |

| Arm | Ordinary / 6 | Multi-hop / 6 | Temporal / 12 | Unanswerable / 6 |
|---|---:|---:|---:|---:|
| Native GluoMem | 3 | 4 | 10 | 4 |
| Unexpanded turns | 5 | 5 | 10 | 4 |
| Adjacent expansion | 5 | 5 | 11 | 4 |
| Empty memory | 0 | 0 | 0 | 6 |

The unexpanded versus native result was three gains and 27 ties under the frozen exact grade. The expansion versus unexpanded result was one gain and 29 ties. The empty arm abstained on all six unanswerable questions, while each retrieval arm gave a non-null answer on two. One confused a map title with a play title and one wrote out that no price had been chosen instead of returning the required null.

A post-hoc wording audit accepts three transparent aliases, including “11 in the morning” for “eleven in the morning.” Under those aliases, native is 24/30, both turn arms are 26/30 and empty is 6/30. Each turn arm has two gains and no losses against native. The fixed JSON null requirement remains in effect for this sensitivity. See [wording sensitivity](wording-sensitivity.json).

## Method and cost

The six wholly invented histories have four sessions and 20 turns each, with 4,941–5,082 raw content bytes per history. All 30 questions follow their own history's last eligible turn. The independent author froze serving text, answers and supporting-turn labels before consulting either candidate's implementation. The panel has 30 questions clustered in six histories, and its relatively short input favors a high support-coverage ceiling. Treat the outcome as synthetic transfer evidence with limited precision.

Native used the frozen 2,100-byte page writer, cached MiniLM, an isolated store per history and source-first hybrid retrieval with extraction and cognify disabled. The two turn arms reconstructed the same pages with the frozen index and packed up to 4,096 UTF-8 bytes. Native median packet bytes were 3,779, unexpanded 2,235 and expanded 3,865. Coverage required a full normalized witness-turn substring, which can miss a supporting excerpt.

Each request used the same public pilot seed instruction plus a shared JSON answer-format requirement. The pinned DeepSeek route denied collection. Prompts contained only the synthetic packet, time and question. The deterministic scorer saw the answer and reference without arm labels or evidence. There were 120 unique completed reader calls across the four arms with $0.009723 settled and no pending holds. Median reader latency was 736 ms native, 656 ms unexpanded, 652 ms expanded and 581 ms empty. Retrieval timings exclude the reader and one-time setup. Across histories, median native page writing was 86.8 ms and median turn-index build was 0.715 ms. The native packet run used the existing GluoMem Python environment because the benchmark environment's Transformers and Hugging Face Hub versions were incompatible.

[Serving corpus](holdout.json) · [Evaluator gold](holdout-gold.json) · [Corpus freeze](manifest.json) · [Request plan](plan.json) · [Packets and timings](packets.json) · [Results](results.json) · [Reproduction script](study.py)
