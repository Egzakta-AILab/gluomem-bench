# Synthetic transfer holdout

Twelve independently authored fictional histories cover mending, ferry travel, ceramics, terrarium care, pantry logistics, path counts, a film swap, a seed library, a soup exchange, a bicycle co-op, a porch book exchange, and a craft market. Each history has seven chronological questions across ordinary recall and structured actions.

Use `holdout.json` as the serving input. Keep `holdout-gold.json` for scoring only. `manifest.json` records file hashes and counts. Ask IDs are globally unique. Step timestamps indicate when the system received a message or question. Text can describe a different effective occasion.

Gold values are exact decoded strings or JSON null. Numeric labels and measurements are represented as strings. `witness_ids` lists intended source IDs for an answer or a documented ambiguity. `witness_revisions` binds those IDs to the intended version, with the original version numbered 1. Empty witness lists occur for supported abstention by absence, including withdrawn information. A historical question can use a superseded revision for the time it explicitly asks about. Follow-ups draw their referents from earlier written turns.

The source texts and questions were written without candidate access, prior outcome inspection, or model calls. Apparent tool results are fictional messages in the serving stream. Answer and witness labels were checked against the history prefix at each ask. No result-dependent replacement or selection was used.
