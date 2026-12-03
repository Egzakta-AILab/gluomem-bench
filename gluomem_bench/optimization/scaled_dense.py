"""Opt-in local MiniLM reranking of a lexical shortlist."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from .scaled_rank import BASE, RankCache, _History, _pack, _Ranking

if TYPE_CHECKING:
    from .multitask_data import MemorySample
    from .multitask_search import RetrievedEvidence

CHANNEL_DEPTH = 40
MAX_TOKENS = 256
_CHAR = {**BASE, "ranker": "char"}
_FUSION = {**BASE, "ranker": "word_char"}


def _hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DenseRanking:
    """Lexical tail and dense reranking of the same lexical shortlist."""

    history: _History
    lexical_shortlist: tuple[int, ...]
    dense_shortlist: tuple[int, ...]
    lexical_tail: tuple[int, ...]

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(
            self.history.units[index].id for index in (*self.dense_shortlist, *self.lexical_tail)
        )

    def packet(self) -> RetrievedEvidence:
        reranked = (*self.dense_shortlist, *self.lexical_tail)
        ranking = _Ranking.from_hits((index, 1.0) for index in reranked)
        return _pack(self.history, (ranking,), BASE)


class MiniLMReranker:
    """Use an on-disk MiniLM sentence-transformer snapshot with CPU inference.

    Supply a runtime with compatible PyTorch, Transformers, Hugging Face Hub,
    Tokenizers and Safetensors. Loading requires local tokenizer and safetensors
    files, and inference never fetches the model or transmits any history.
    """

    def __init__(self, snapshot: Path | str, *, cpu_threads: int | None = None):
        import torch
        from transformers import AutoTokenizer, BertModel

        path = Path(snapshot).resolve(strict=True)
        if not all((path / name).is_file() for name in ("model.safetensors", "tokenizer.json")):
            raise ValueError("The local MiniLM weights and tokenizer are required")
        if cpu_threads is not None:
            if type(cpu_threads) is not int or cpu_threads < 1:
                raise ValueError("CPU thread count must be a positive integer")
            torch.set_num_threads(cpu_threads)
        self._torch = torch
        self._model = (
            BertModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
            .cpu()
            .eval()
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )

    def _encode(self, texts: dict[str, str]) -> dict:
        # Bucket by approximate token length to reduce padding, without modifying source text.
        ordered = sorted(texts, key=lambda identity: (min(len(texts[identity]), 1024), identity))
        embeddings = {}
        with self._torch.inference_mode():
            for start in range(0, len(ordered), 32):
                identities = ordered[start : start + 32]
                batch = self._tokenizer(
                    [texts[identity] for identity in identities],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                )
                states = self._model(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                normalized = self._torch.nn.functional.normalize(pooled, dim=1)
                embeddings.update(zip(identities, normalized, strict=True))
        return embeddings

    def rank_many(
        self, cases: Iterable[MemorySample], *, lexical: RankCache | None = None
    ) -> tuple[DenseRanking, ...]:
        """Deduplicate query and source encodes by SHA-256 of their full UTF-8 text."""
        rows = tuple(cases)
        cache = lexical if lexical is not None else RankCache(rows)
        texts: dict[str, str] = {}
        prepared = []
        for case in rows:
            history, _ = cache._lookup(case, BASE)
            index_by_id = {unit.id: index for index, unit in enumerate(history.units)}
            candidate_ids = set(cache.candidate_ids(case, BASE, CHANNEL_DEPTH)) | set(
                cache.candidate_ids(case, _CHAR, CHANNEL_DEPTH)
            )
            lexical_ids = cache.candidate_ids(case, _FUSION)
            shortlist = tuple(index_by_id[key] for key in lexical_ids if key in candidate_ids)
            tail = tuple(index_by_id[key] for key in lexical_ids if key not in candidate_ids)
            query_hash = _hash(case.query)
            texts[query_hash] = case.query
            source_hashes = {}
            for index in shortlist:
                text = case.units[index].text
                source_hash = _hash(text)
                source_hashes[index] = source_hash
                texts[source_hash] = text
            prepared.append((history, shortlist, tail, query_hash, source_hashes))

        embeddings = self._encode(texts)
        results = []
        for history, shortlist, tail, query_hash, source_hashes in prepared:
            query = embeddings[query_hash]
            dense = tuple(
                sorted(
                    shortlist, key=lambda index: -float(query @ embeddings[source_hashes[index]])
                )
            )
            results.append(DenseRanking(history, shortlist, dense, tail))
        return tuple(results)
