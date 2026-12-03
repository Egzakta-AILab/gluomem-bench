# Offline MiniLM training comparison

The panel contains 120 questions from the frozen native-turn-support training proxy, 40 each for LoCoMo, BEAM and LongMemEval-S. It spans 52 source groups. MemoryAgentBench did not supply native turn labels for the proxy.

| Ranker | All support at 5 | All support at 20 | Complete 4 KiB packet | Recall in 4 KiB packet |
| --- | ---: | ---: | ---: | ---: |
| Word BM25 | 52.5% | 65.0% | 58.8% | 67.3% |
| Character BM25 | 54.6% | 63.3% | 55.0% | 63.6% |
| Word and character RRF | 54.6% | 63.1% | 56.0% | 64.1% |
| MiniLM | 49.8% | 73.5% | 62.5% | 71.4% |
| MiniLM and lexical RRF | 51.3% | 76.0% | 56.3% | 66.4% |

Each metric weights source groups equally. MiniLM packed completeness increased by 17.5 points for LoCoMo and 15 points for BEAM against word BM25, and tied for LongMemEval-S. The group counts were 4, 8 and 40 respectively. These are training retrieval results. The probe did not grade generated answers.

MiniLM reranks the union of the first 40 word BM25 and first 40 character BM25 candidates. It applies cosine similarity to mean-pooled, normalized MiniLM embeddings. It uses lexical RRF order to break ties and to order candidates beyond the shortlist. The existing packer fills the 4 KiB packet. The probe scored 6,788 candidate slots and encoded 4,949 distinct full-text SHA-256 hashes including queries, with model inputs capped at 256 tokens. The repeat run spent 41.5 seconds encoding on four CPU threads, and 45.9 seconds on model load, shortlist preparation and encoding.

The opt-in implementation is `MiniLMReranker` in `gluomem_bench.optimization.scaled_dense`. Instantiate it with the local snapshot path, call `rank_many(cases, lexical=cache)`, and take `packet()` from each returned ranking. The method deduplicates embeddings across the given batch. The default campaign policies do not import Transformers or use this ranker.

## Reproduction

Use the pinned local `all-MiniLM-L6-v2` snapshot and the Python package versions in `results.json`. For the existing Transformers 5.19.0 bench environment, prepend compatible cached Hugging Face Hub 1.33.0, Tokenizers 0.23.3 and hf-xet 1.8.0 package directories to the process-local `PYTHONPATH`. This leaves the shared bench environment unchanged. Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `TOKENIZERS_PARALLELISM=false`.

Run `probe.py --snapshot SNAPSHOT --panel-audit ../audit.json --output results.json` with one `--data-dir` argument for each of the four pinned corpus roots. The receipt records per-question support metrics, the roster, model and tokenizer hashes, package versions, and timing. The probe and the opt-in implementation produced identical aggregate scores in separate runs.
