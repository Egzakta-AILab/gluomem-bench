# Annotated source coverage in SDK semantic packets

We matched official LoCoMo evidence IDs to unique dated, speaker-tagged turns in the admitted source. Each turn counted only if its complete text matched the reader-visible packet at line boundaries after whitespace normalization. Partial coverage means at least one but fewer than all annotated turns appeared intact. One conv-47 question had an unresolved turn ID and is excluded from both cap conditions. All 394 included answers had settled binary grades.

| History and cap | Resolved questions | Annotated turns found | Complete correct / wrong | Partial correct / wrong | No intact turn correct / wrong |
|---|---:|---:|---:|---:|---:|
| conv-44, 2 KiB | 48/48 | 24/97 | 16 / 0 | 2 / 4 | 4 / 22 |
| conv-44, 4 KiB | 48/48 | 33/97 | 21 / 0 | 4 / 6 | 4 / 13 |
| conv-47, 2 KiB | 149/150 | 130/200 | 94 / 8 | 4 / 4 | 6 / 33 |
| conv-47, 4 KiB | 149/150 | 147/200 | 105 / 6 | 2 / 9 | 2 / 25 |

Of 130 wrong answers with resolved annotations, 14 had every annotated turn visible. Those cases merit reader or judge review. The other 116 lacked at least one intact annotated turn, which identifies a possible retrieval gap. The annotations can omit alternative evidence or include turns whose contents are insufficient in isolation. These counts do not establish why an answer failed. [Per-case packet hashes and joint counts](source-diagnostic.json)

Run the offline audit against the retained local SDK packets and settled scores:

```powershell
gluomem-bench/.venv/Scripts/python.exe gluomem-bench/autoresearch/compact-261203/semantic-product/source-diagnostic.py
```
