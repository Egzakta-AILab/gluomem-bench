"""Chronological EmbeddedMemoryClient arms over invented source streams."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from time import perf_counter

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import make_embedder
from gluomem.llm import NullExtractors, make_extractors
from gluomem.search.sources import format_source_evidence, load_recall_sources
from gluomem.storage.scope import MemoryScope
from gluomem.timeutil import now_utc_iso, parse_utc, utc_key

from . import campaign, metering, scaled_rank
from .multitask_data import ContextUnit, MemorySample

CHAR = {**scaled_rank.BASE, "ranker": "char", "pack": "density"}
BYTE_BUDGET = scaled_rank.BYTE_BUDGET
HISTORICAL_REQUEST = re.compile(
    r"\b(?:original (?:agreement|value)|before (?:the |it )?chang\w*|previously in effect)\b",
    re.I,
)


def build_runtime(mode="fake", *, meter=None):
    """Use ordinary extraction modules with either metered or offline transport."""
    if mode not in {"fake", "none", "live"} or (mode == "live") != (meter is not None):
        raise ValueError("Live extraction requires a metered transport")
    snapshot = (
        Path.home() / ".cache/huggingface/hub"
        / "models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
        / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    )
    snapshot = Path(os.environ.get("CHRONO_MINILM_SNAPSHOT", str(snapshot)))
    if not (snapshot / "model.safetensors").is_file():
        raise FileNotFoundError("Set CHRONO_MINILM_SNAPSHOT to a cached MiniLM model snapshot")
    cfg = load_config(overrides={
        "models.minilm.provider_model": str(snapshot.resolve()),
        "search.rerank.enabled": False,
        "components.allow_fake": mode == "fake",
        "write.extraction_backend": "dspy" if mode == "live" else mode,
        "write.max_concurrent_llm": 1,
        "dspy.model": "deepseek-flash",
    })
    embedder = make_embedder(cfg)
    if mode != "live":
        return cfg, embedder, make_extractors(cfg)

    import dspy
    from gluomem.llm.modules import DspyExtractors
    from gluomem.llm.router import LMRouter

    class MeteredLM(dspy.LM):
        def __call__(self, prompt=None, messages=None, **kwargs):
            if kwargs.get("tools") or kwargs.get("response_format"):
                raise ValueError("Enable the standard DSPy chat extraction adapter")
            if messages is None:
                messages = [{"role": "user", "content": prompt}]
            options = {**self.kwargs, **kwargs}
            return [meter(messages, max_output_tokens=options["max_tokens"])]

    class MeteredRouter(LMRouter):
        def _build_lm(self, entry, *, temperature, max_tokens, timeout=None, lm_type=None):
            return MeteredLM(
                "openrouter/" + metering.STUDENT, temperature=0, cache=False,
                max_tokens=max_tokens or 4096,
            )

    return cfg, embedder, DspyExtractors(cfg, router=MeteredRouter(cfg))


def pack_evidence(items, budget=BYTE_BUDGET):
    """Add whole evidence units until the byte window is filled."""
    parts = []
    used = 0
    for item in items:
        line = item["text"] + "\n"
        size = len(line.encode("utf-8"))
        if used + size <= budget:
            parts.append(line)
            used += size
    return "".join(parts)


class GluoHistory:
    """One fresh database and tenant scope per history; chronology follows caller order."""

    def __init__(self, path, cfg, embedder, extractors, *, history_id):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.scope = MemoryScope("chrono-product", "fictional-operator", history_id)
        self.history_id = history_id
        self.client = EmbeddedMemoryClient.open(
            self.path, cfg=cfg, embedder=embedder, extractors=extractors,
            default_scope=self.scope,
        )
        self._normal_extractors = extractors
        self._versions = {}
        self._active = {}
        self._source_ids = {}
        self._historical_roots = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.client.close()

    def apply(self, event, *, write_policy="incumbent"):
        if write_policy not in {"incumbent", "raw", "review"}:
            raise ValueError(f"Unknown writing policy {write_policy}")
        op = event["op"]
        source = event["source"]
        if op == "write" and source in self._active:
            raise ValueError(f"Duplicate active source {source}")
        if op == "withdraw":
            refs = self._active.pop(source)
            self._historical_roots.pop(source, None)
            return {"retractions": [
                self.client.retract_source(ref).model_dump(mode="json") for ref in sorted(refs)
            ]}
        if op == "correct":
            return self._correct(event, write_policy)
        if op not in {"write", "correct"}:
            raise ValueError(f"Unknown operation {op}")
        revision = self._versions.get(source, 0) + 1
        ref = f"chrono:{self.history_id}:{source}:r{revision}"
        self.client.extractors = NullExtractors() if write_policy == "raw" else self._normal_extractors
        try:
            receipt = self.client.ingest_event(
                event_id=source, revision=revision, source_ref=ref, source_type="chat_turn",
                messages=[dict(message_id=source, role="user", content=event["text"],
                               timestamp=event["time"])],
                event_time=event["time"], require_review=write_policy == "review",
            )
        finally:
            self.client.extractors = self._normal_extractors
        self._active[source] = {ref}
        self._versions[source] = revision
        self._source_ids[ref] = source
        return receipt.model_dump(mode="json")

    def _correct(self, event, write_policy):
        source = event["source"]
        refs = self._active[source]
        frames = list({
            frame.id: frame
            for ref in sorted(refs)
            for frame in self.client.list_memories(source_ref=ref, limit=100).active_frames
        }.values())
        if not frames:
            retractions = [
                self.client.retract_source(ref).model_dump(mode="json") for ref in sorted(refs)
            ]
            del self._active[source]
            return {
                "retractions": retractions,
                "ingest": self.apply({**event, "op": "write"}, write_policy=write_policy),
            }
        results = []
        for frame in frames:
            # A previous correction may also supersede this frame through dependency links.
            if frame.id not in {current.id for current in self.eligible()}:
                continue
            try:
                self.client.extractors = (NullExtractors() if write_policy == "raw"
                                          else self._normal_extractors)
                result = self.client.correct_memory(
                    frame.id, event["text"], retain_history=True, event_time=event["time"],
                )
            finally:
                self.client.extractors = self._normal_extractors
            replacement = result.replacement_frame
            for provenance in replacement.provenance:
                refs.add(provenance.source_ref)
                self._source_ids[provenance.source_ref] = source
            self._historical_roots.setdefault(source, []).append(replacement.id)
            results.append(result.model_dump(mode="json"))
        return {"corrections": results}

    def _historical(self, question):
        if not HISTORICAL_REQUEST.search(question["query"]):
            return []
        old = {}
        for roots in self._historical_roots.values():
            for root in roots:
                for frame in self.client.get_lineage(root):
                    if frame.status == "superseded":
                        old[frame.id] = frame
        witnesses = load_recall_sources(
            self.client.db.backend, list(old), scope=self.scope, historical=True,
            now_key=max(utc_key(question["time"]), utc_key(now_utc_iso())),
        )
        return self._items(
            [(frame, witnesses.get(frame.id, [])) for frame in old.values()],
            verified_only=True, historical=True,
        )
    def eligible(self, question=None):
        frames = []
        cursor = 0
        while cursor is not None:
            listing = self.client.list_memories(
                include_review_queue=False, cursor=cursor, limit=100,
            )
            frames.extend(listing.active_frames)
            cursor = listing.next_cursor
        return frames

    def _items(self, pairs, *, verified_only, historical=False):
        items = []
        seen = set()
        for frame, sources in pairs:
            for source in sources:
                key = (source.source_ref, source.message_id, source.verbatim_span)
                if key in seen:
                    continue
                seen.add(key)
                items.append(dict(
                    uid=f"{frame.id}:{len(items)}",
                    id=self._source_ids[source.source_ref],
                    text=("Superseded historical evidence | " if historical else "")
                    + format_source_evidence(source, event_time=frame.event_time),
                    raw=source.verbatim_span,
                    time=source.observed_at or frame.event_time,
                    frame_id=frame.id,
                    verified=True,
                ))
            if not sources and not verified_only:
                if frame.provenance:
                    ref = next((p.source_ref for p in frame.provenance
                                if any(p.source_ref in refs for refs in self._active.values())), None)
                    if ref is None:
                        continue
                else:
                    continue
                items.append(dict(
                    uid=f"{frame.id}:{len(items)}", id=self._source_ids[ref],
                    text=f"Stored {frame.kind} | {frame.content}", raw=frame.content,
                    time=frame.event_time, frame_id=frame.id, verified=False,
                ))
        return items

    def retrieve(self, question, *, retrieval_policy="incumbent"):
        if retrieval_policy not in {"incumbent", "char", "word", "hybrid_char"}:
            raise ValueError(f"Unknown retrieval policy {retrieval_policy}")
        query = question["query"]
        if retrieval_policy in {"incumbent", "hybrid_char"}:
            result = self.client.recall(query, now_iso=question["time"], include_sources=True)
            pairs = [(hit.frame, hit.sources) for hit in result.hits] if not result.abstained else []
        else:
            frames = self.eligible(question)
            witnesses = load_recall_sources(
                self.client.db.backend, [frame.id for frame in frames],
                scope=self.scope, now_key=max(utc_key(question["time"]), utc_key(now_utc_iso())),
            )
            pairs = [(frame, witnesses.get(frame.id, [])) for frame in frames]
        items = self._items(pairs, verified_only=retrieval_policy != "incumbent")
        items.extend(self._historical(question))
        if retrieval_policy == "incumbent" or not items:
            return items

        units = tuple(ContextUnit(
            item["uid"], item["text"], parse_utc(item["time"]) if item["time"] else None,
            item["id"],
        ) for item in items)
        case = MemorySample(
            "chrono-product", "recall", question["id"], self.history_id, "diagnostic", query, units,
        )
        policy = scaled_rank.BASE if retrieval_policy == "word" else CHAR
        ids = scaled_rank.packet(case, policy).ids
        by_uid = {item["uid"]: item for item in items}
        return [by_uid[uid] for uid in ids]


def evaluate(source, out, *, mode, meter=None, ledger_path=None):
    cfg, embedder, extractors = build_runtime(mode, meter=meter)
    if hasattr(embedder, "_load"):
        embedder._load()
    inputs = json.loads(source.read_text(encoding="utf-8"))
    packet_path = out / f"packets-{source.stem}.jsonl"
    writes_path = out / f"writes-{source.stem}.jsonl"
    with (
        tempfile.TemporaryDirectory(dir=out) as storages,
        packet_path.open("w", encoding="utf-8") as packets,
        writes_path.open("w", encoding="utf-8") as writes,
    ):
        for history in inputs["histories"]:
            hid = history["id"]
            store = Path(storages) / (hid + ".mind")
            with GluoHistory(store, cfg, embedder, extractors, history_id=hid) as replay:
                for step in history["steps"]:
                    if step["op"] != "ask":
                        started = perf_counter()
                        with metering.trace_scope("gluo-write", case_id=hid):
                            result = replay.apply(step)
                        response = dict(
                            history_id=hid, step=step["op"], source=step["source"],
                            time=step["time"], latency_ms=(perf_counter() - started) * 1000,
                            result=result,
                        )
                        print(json.dumps(response, ensure_ascii=False), file=writes, flush=True)
                        continue
                    for arm, policy in (
                        ("gluo_base", "incumbent"), ("gluo_char", "char"),
                        ("gluo_word", "word"), ("gluo_hybrid_char", "hybrid_char"),
                    ):
                        started = perf_counter()
                        try:
                            evidence = replay.retrieve(step, retrieval_policy=policy)
                            text = pack_evidence(evidence)
                            status, error = "ok", None
                        except Exception as exc:
                            evidence, text, status = [], "", "error"
                            error = f"{type(exc).__name__}: {exc}"
                        elapsed = (perf_counter() - started) * 1000
                        row = dict(arm=arm, id=step["id"], text=text, latency_ms=elapsed,
                                   status=status, error=error, evidence=evidence)
                        print(json.dumps(row, ensure_ascii=False), file=packets, flush=True)
            sizes = {path.name: path.stat().st_size for path in store.parent.glob(store.name + "*")}
            print(json.dumps(dict(history_id=hid, store_bytes=sum(sizes.values()), files=sizes)),
                  file=writes, flush=True)
    if meter is not None:
        campaign.write_json(out / f"usage-{source.stem}.json",
                            campaign.budget_report(ledger_path, meter.ledger.run))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", default="live", choices=["live", "fake", "none"])
    parser.add_argument("--ledger", type=Path, default=campaign.DEFAULT_LEDGER)
    parser.add_argument("--cap-usd", type=float, default=0.8)
    parser.add_argument("--run")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meter = None
    if args.mode == "live":
        if not args.run or not args.run.startswith("dec03-chrono-"):
            parser.error("Live execution requires a distinct dec03-chrono- run")
        from dotenv import dotenv_values

        key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
            campaign.HERE.parents[3] / ".env.local"
        ).get("OPENROUTER_API_KEY")
        if not key:
            parser.error("Configure OPENROUTER_API_KEY or the project's parent .env.local")
        os.environ["OPENROUTER_API_KEY"] = key
        fingerprint = hashlib.sha256(args.source.read_bytes()).hexdigest()
        ledger = metering.Ledger(args.ledger, args.run, metering.micros(args.cap_usd), fingerprint)
        meter = metering.MeteredModel(
            role="student", key=key, model=metering.STUDENT, rates=campaign.STUDENT_RATES,
            ledger=ledger, client=metering.post_json,
        )
    evaluate(args.source, args.out, mode=args.mode, meter=meter, ledger_path=args.ledger)


if __name__ == "__main__":
    main()





