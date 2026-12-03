# Frozen retrieval policies on PersonaMem-v2

On 193 independent preference queries, the frozen random-search nominee packed a complete publisher-designated snippet 13 times. GEPA packed 8, BM25 packed 7, and AdaEvolve packed 2. AdaEvolve surfaced more complete snippets among its first 20 candidates, but packed fewer whole snippets in the fixed 4 KiB budget. Packet completeness was low across all four policies.

| Frozen policy | Any source turn in first 20 | Complete snippet in first 20 | Any source turn in packet | Complete snippet in packet | Complete packet gains / losses vs BM25 |
|---|---:|---:|---:|---:|---:|
| BM25 | 44.0% | 5.7% | 25.9% | 7/193 (3.6%) | 0 / 0 |
| Random-search nominee | 43.0% | 8.3% | 33.7% | 13/193 (6.7%) | 7 / 1 |
| GEPA nominee | 42.0% | 5.7% | 33.2% | 8/193 (4.1%) | 4 / 3 |
| AdaEvolve nominee | 36.3% | 13.5% | 39.9% | 2/193 (1.0%) | 1 / 6 |

Equal-persona complete packet rates were 4.0%, 7.2%, 4.6%, and 1.7%, respectively. Four of the 193 publisher snippets exceeded 4 KiB even without other text. The aggregate receipt also reports results restricted to the 189 snippets that can fit.

## Dataset and evaluation

PersonaMem-v2's official text benchmark release has 5,000 benchmark rows and separate persona-disjoint training and validation files. This check used only the benchmark split and its publisher-provided 32K chat histories. It selected all rows marked non-sensitive within each benchmark persona in deterministic hashed persona order, stopping after the first whole persona that brought the roster to at least 192 rows. The selected roster has 193 rows across 40 personas and uses 40 histories. The data revision is dd8ebd2fbb2bbb099bba942e6adaba495232a86f. The current publisher dataset card specifies CC BY 4.0. The adapter pins the input index and campaign-policy manifest by SHA-256. The receipt records the hashes of all 40 histories. [Official dataset card](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2) · [Paper](https://arxiv.org/abs/2512.06688)

The publisher's related conversation snippet is an ordered list of role-and-content pairs. All 193 snippets aligned exactly and uniquely with a contiguous sequence in the matching published history file. Each eligible nonempty user or assistant message was one retrieval unit. The final user query was the only search text. System messages, answer choices, expected answers, and preference labels were outside the search input. Full coverage required all publisher-designated turns. Some snippet turns may provide context without being necessary to infer the preference, and other turns could also provide evidence. The check measures exact source recognition and retention under a byte budget. The upstream benchmark evaluates personalized answers against alternatives given long dialogue context.

The four rank policies were taken from the previous campaign's frozen outcome manifest before measurement. No search, fitting, prompt evaluation, or hosted inference ran on PersonaMem-v2. The results are descriptive for this roster. They do not measure preference-following, answer accuracy, or task success.

## Reproduction

Save the [pinned benchmark CSV](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/dd8ebd2fbb2bbb099bba942e6adaba495232a86f/benchmark/text/benchmark.csv) as benchmark.csv in an ignored local directory. Run the adapter with --list-downloads and --data pointing to that directory to get the 40 exact URLs. Save each file under its basename in the same directory. Then run the adapter from the benchmark repository:

    .\.venv\Scripts\python.exe docs/research/personamem-v2-transfer.py --data ../tmp/personamem-v2-transfer --frozen-policies autoresearch/scaled-search-261203/live/outcomes-manifest.json --out ../tmp/personamem-v2-transfer-results.json

[Offline adapter](./personamem-v2-transfer.py) · [Aggregate results and SHA-256 receipts](./personamem-v2-transfer-results.json)
