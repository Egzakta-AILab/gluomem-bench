# Bounded follow-up arm

Freeze this extension before reading any result answers. Use the unchanged corpus hash and the same written GluoMem stores as the baseline and verified source arms.

1. Run the same lookup as verified source lookup. Present its capped packet and the original dated request to the common model.
2. Make one planner call at temperature zero with at most 128 completion tokens. It returns one JSON object with a single `query` string. An empty string means stop. A nonempty query can differ from the original question and be at most 256 characters without newlines. A failed or malformed plan falls back to the initial packet and is counted.
3. Search the same scoped store at the original question date at most once more. Interleave newly retrieved and initial units, second-search unit first, deduplicate exact units, and cap the combined list at ten frame units and the reader packet at the same 8,192 bytes. Keep each formatted source line immediately after its frame. A failed follow-up falls back to the initial packet and is counted.
4. Call the unchanged forced-choice reader once. Use the same exact-letter score and keep every task in the denominator. Attribute planning to read cost and include every model round and search in request latency.
