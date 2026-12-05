# Phase 1a Offline 4-Model Late-Interaction Bake-Off ($0 Hosted Spend)

Local RTX 4080 SUPER BF16 comparison across LoCoMo-8 (1,255 Qs), LoCoMo conv-44/47 (198 Qs), PersonaMem-v2 (55 held personas), QMSum-val (35 unseen meetings), and Serbian/English cross-script (`sr_en_kvark_v1`, 6 probes) + pure zero-anchor translation (`sr_en_translation_v1`, 16 probes).

## Summary Table (4 KiB Hybrid w=0.65 unless noted)

| Model | LoCoMo-8 All-Sup | LoCoMo-8 Turn-Rec | LoCoMo-8 Temporal | LoCoMo-8 Multi-Hop | PersonaMem-55 Any | QMSum-Val Turn-Rec | SR-Kvark Hit@1 | SR-Trans Hit@1 | VRAM (MiB) | Turns/s | Bytes/Turn (fp16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `topk_small_d128` | 74.20% | 80.48% | 80.53% | 26.09% | 44.75% | 26.54% | 3/6 | 16/16 | 5699.7 | 154.7 | 13,910 |
| `topk_small_d128` (2-stage top-64) | 71.34% | 77.93% | 79.39% | 23.91% | 38.52% | 27.41% | same | same | 5699.7 | 154.7 | stage-1 only |
| `topk_small_d256` | 74.92% | 81.18% | 82.44% | 26.52% | 42.80% | 26.82% | 3/6 | 16/16 | 5699.7 | 154.7 | 27,820 |
| `topk_small_d256` (2-stage top-64) | 71.97% | 78.82% | 79.39% | 24.78% | 40.08% | 27.59% | same | same | 5699.7 | 154.7 | stage-1 only |
