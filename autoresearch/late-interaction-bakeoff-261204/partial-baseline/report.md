# Phase 1a Offline 4-Model Late-Interaction Bake-Off ($0 Hosted Spend)

Local RTX 4080 SUPER BF16 comparison across LoCoMo-8 (1,255 Qs), LoCoMo conv-44/47 (198 Qs), PersonaMem-v2 (55 held personas), QMSum-val (35 unseen meetings), and Serbian/English cross-script (`sr_en_kvark_v1`, 6 probes) + pure zero-anchor translation (`sr_en_translation_v1`, 16 probes).

## Summary Table (4 KiB Hybrid w=0.65 unless noted)

| Model | LoCoMo-8 All-Sup | LoCoMo-8 Turn-Rec | LoCoMo-8 Temporal | LoCoMo-8 Multi-Hop | PersonaMem-55 Any | QMSum-Val Turn-Rec | SR-Kvark Hit@1 | SR-Trans Hit@1 | VRAM (MiB) | Turns/s | Bytes/Turn (fp16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_adj` | 66.08% | 72.16% | 76.72% | 19.13% | 24.90% | 24.35% | 2/6 | 0/16 | 0.0 | - | 0 |
| `gemma2` | 68.71% | 75.05% | 74.43% | 18.70% | 32.68% | 26.41% | 3/6 | 15/16 | 4391.5 | 629.8 | 1,536 |
