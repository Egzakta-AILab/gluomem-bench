# Contiguous evidence packing on unseen PersonaMem-v2 personas

Bundling each frozen random-fusion anchor with its next two turns increased complete publisher-snippet retrieval from **14 to 21 of 192** unseen requests under the same 4,096-byte cap. The gain came with lower coverage of partial evidence. The packer recovered a smaller fraction of designated source turns overall.

| Policy | Full snippet | Persona-macro full snippet | Mean source-turn fraction | Mean packet bytes |
|---|---:|---:|---:|---:|
| Frozen BM25 | 6/192 (3.1%) | 2.7% | 14.8% | 4,078 |
| Frozen random fusion and packing | 14/192 (7.3%) | 6.3% | 21.1% | 4,073 |
| Random fusion with forward bundles | 21/192 (10.9%) | 9.5% | 14.5% | 4,027 |

The frozen bundle policy gained 12 complete snippets and lost 5 relative to the unmodified random-fusion packet. It gained 16 and lost 1 relative to BM25. Its persona-macro selection score on the unseen panel was .101 versus .087 for frozen random fusion and .048 for BM25. Three snippets were too large to fit in 4 KiB on their own.

The development panel was the 193 requests from 40 personas in the earlier transfer study. Eight candidate configurations combined two fixed rank sources with four local windows. Development selected the random-fusion rank with forward three-turn bundles by weighting persona-macro full-snippet recall at 80% and the mean fraction of designated turns at 20%. The held-out run evaluated only the winner and the two fixed controls. The two panels share no personas or dialogue files. The new 192 requests span 42 personas in the publisher's text benchmark split. Both use published 32K histories and exact unique alignments to the publisher's annotated related conversation snippets. [Protocol](./PERSONAMEM_SPAN_PACKING_PROTOCOL.md) · [Parent benchmark and licensing details](./PERSONAMEM_V2_TRANSFER.md)

The result applies to a benchmark with contiguous publisher snippets. It does not establish that packing adjacent turns improves answer quality or protects coverage of evidence scattered across conversations. No model APIs or product defaults were involved.

Use the local CSV and original 40 histories from the parent study. Run the script with --list-downloads and --data to obtain only the 42 extra history URLs, then save those files in the same ignored directory under their original basenames. From the benchmark repository:

    .\.venv\Scripts\python.exe docs/research/personamem-span-packing.py --data ../tmp/personamem-v2-transfer --frozen-policies autoresearch/scaled-search-261203/live/outcomes-manifest.json --out ../tmp/personamem-span-packing

[Offline adapter](./personamem-span-packing.py) · [Development and freeze receipt](./personamem-span-packing-freeze.json) · [Unseen aggregate results and history hashes](./personamem-span-packing-results.json)
