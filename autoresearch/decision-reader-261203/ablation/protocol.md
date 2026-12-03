# Isolated decision reader ablations

Freeze this protocol, the runner, corpora, native acquisition packets, and shared reader contract before dispatch. Both ablations use the unchanged incumbent reader, DeepSeek Flash, 128 maximum output tokens, temperature zero, reasoning disabled, denied provider data collection, and the existing synthetic matched corpus and frozen fresh corpus. Both ablations share one USD 0.90 ledger cap and at most three concurrent calls. Reuse all identical case-and-payload receipts. Match the 54 original cases against the archived incumbent and the 84 fresh cases against the contemporary incumbent.

## Delete one sentence

Delete exactly the sentence “Use the exact stored value when known.” and its following space. Leave the system prompt, user message, original evidence packet and all other request settings identical. Evaluate all 54 matched and 84 fresh cases. Report exact gains and losses separately for current overrides. A recovery isolated to this change supports a wording contribution. Other baseline override failures or new failures constrain what it explains.

## Gate one second native lookup

Evaluate all 84 fresh cases. Gate before calling the reader. Trigger one lookup only on an empty or whitespace-only first packet, or a request with at least two declared JSON fields. Use the already-acquired original-time native verified response for that lookup. Preserve the complete original packet byte-for-byte and append new complete lines in second-lookup order if they fit within 4,096 UTF-8 bytes. Exclude identical rendered lines and duplicates of source ID, observation time, and raw passage. Ignore ephemeral correction UUIDs. Reuse the incumbent response for byte-identical payloads and account for the lookup latency on every triggered case.

Report exact cases and slots, unsafe filled unknowns, forbidden outputs, tokens and p95 lookup, reader and combined wall latency. Distinguish gate rate, changed prompts and observed hosted calls. Use matched history as the bootstrap unit. Reused calls count towards standalone-equivalent arm tokens and reader latency, and zero additional campaign spend.
