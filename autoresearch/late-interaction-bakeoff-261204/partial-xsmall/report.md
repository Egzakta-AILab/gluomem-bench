# Phase 1a Offline 4-Model Late-Interaction Bake-Off ($0 Hosted Spend)

Local RTX 4080 SUPER BF16 comparison across LoCoMo-8 (1,255 Qs), LoCoMo conv-44/47 (198 Qs), PersonaMem-v2 (55 held personas), QMSum-val (35 unseen meetings), and Serbian/English cross-script (`sr_en_kvark_v1`, 6 probes) + pure zero-anchor translation (`sr_en_translation_v1`, 16 probes).

## Summary Table (4 KiB Hybrid w=0.65 unless noted)

| Model | LoCoMo-8 All-Sup | LoCoMo-8 Turn-Rec | LoCoMo-8 Temporal | LoCoMo-8 Multi-Hop | PersonaMem-55 Any | QMSum-Val Turn-Rec | SR-Kvark Hit@1 | SR-Trans Hit@1 | VRAM (MiB) | Turns/s | Bytes/Turn (fp16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `topk_xsmall_d128` | 72.93% | 79.12% | 80.92% | 23.48% | 43.19% | 25.64% | 3/6 | 14/16 | 3396.3 | 217.1 | 13,910 |
| `topk_xsmall_d128` (2-stage top-64) | 69.67% | 76.01% | 77.86% | 25.22% | 34.63% | 27.45% | same | same | 3396.3 | 217.1 | stage-1 only |
| `topk_xsmall_d256` | 73.41% | 79.54% | 80.92% | 25.65% | 44.36% | 26.06% | 3/6 | 15/16 | 3396.3 | 217.1 | 27,820 |
| `topk_xsmall_d256` (2-stage top-64) | 70.06% | 76.45% | 78.63% | 24.78% | 36.58% | 27.82% | same | same | 3396.3 | 217.1 | stage-1 only |
