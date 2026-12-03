# Compact verified source context

The opt-in GluoMem renderer reduced estimated source-context tokens by 27.5% at the same `k=10` and restored the standard rendering byte for byte on all 18 reads. Both arms used the same verified source passages in the same order.

| Read checkpoints | Exact reconstruction | Standard bytes | Compact bytes | Standard estimate | Compact estimate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original and revised | 12/12 | 30,290 | 21,818 | 7,577 | 5,458 |
| After source retraction | 6/6 | 13,994 | 10,298 | 3,500 | 2,576 |
| All reads | 18/18 | 44,284 | 32,116 | 11,077 | 8,034 |

The format lists the field names once and emits a JSON array for each passage. Each row carries the event ID and revision, message ID, speaker, role, observation time, event date and exact quote. The date determines its precision in the standard rendering. Escaping preserves embedded field markers, quotes, line breaks and Unicode. Empty and single-source contexts use the standard format. The renderer also returns the standard format if it is shorter.

A consumer can apply the renderer to the verified sources returned by a single authorized SDK recall. The product retains the established rendering for existing callers. The formatter uses only the supplied public evidence fields and event date.

```python
from gluomem.context.source_evidence import expand_source_context, render_source_context

recall = client.recall(query, k=10, include_sources=True)
context = render_source_context(
    (source, hit.frame.event_time)
    for hit in recall.hits
    for source in hit.sources
)
standard = expand_source_context(context)
```

The replay used the same six invented chronological histories as the scoped recall experiment, including revised and retracted sources. It measures context bytes and GluoMem's UTF-8 token estimate. Answer quality and provider token counts are outside this local rendering receipt. [Scoped experiment](SCOPED_PRODUCT_RECALL.md) · [Per-read receipt](compact-product-source-context.json)

Run from the parent workspace with the GluoMem virtual environment.

```powershell
GluoMem/.venv/Scripts/python.exe -B gluomem-bench/docs/research/scoped-product-recall.py `
  --output gluomem-bench/docs/research/scoped-product-recall.json `
  --compact-output gluomem-bench/docs/research/compact-product-source-context.json
```
