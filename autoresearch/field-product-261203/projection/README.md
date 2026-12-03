# Citation projection of native recall

The projection reuses the native source-first lookup receipts for all 54
questions. Every active and superseded witness is in its original shortlist
order, up to the requested UTF-8 context budget. The 193 verified witnesses,
including six superseded passages, all matched the corresponding companion
witness receipts. The source-first receipts contain zero stored frame-only
hits. The replay also accepts and marks such hits if present.

| Context per question | Original | 4 KiB citation projection | 1.5 KiB citation projection |
| --- | ---: | ---: | ---: |
| Mean rendered bytes | 1,245.09 | 924.04 | 766.80 |
| Retained witnesses across 54 questions | 193 | 193 | 179 |

The 4 KiB projection changes the rendering with the same evidence. The
1.5 KiB projection skips 14 witnesses to fit the smaller budget. Byte counts
cover only the model-visible context. Citation references are kept separately.
The logged native lookup averaged 15.33 ms and includes its original renderer.
The local citation projection averaged about 0.014 ms. No model calls or
answer grades were used for this projection.

The [projection recipe](../project_citations.py) reads the immutable question
and witness receipts. They retain event, revision, message, speaker, role,
clock and quote fields. They omit source references, offsets and scope, which
cannot be recovered in this replay. Fresh product lookups retain the full
original citation object. See the [4 KiB manifest](../projection-4k/manifest.json)
and the [1.5 KiB manifest](manifest.json).
