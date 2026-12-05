"""One post-freeze transfer corpus with explicit required sentences in different documents."""

import gzip
import json

import pyarrow.parquet as pq
from v7_broad_gate import digest
from v7_broad_histories import OUT, digest_file, rank_lex


def main():
    source = OUT / "hotpot.parquet"
    assert digest_file(source) == "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
    rows = pq.read_table(source).to_pylist()
    assert len(rows) == len({r["id"] for r in rows}) == 7405
    reader_ids = {r["id"] for r in sorted(rows, key=lambda r: digest("v7-broad/" + r["id"]))[:256]}
    with gzip.open(OUT / "hotpot.jsonl.gz", "wt", encoding="utf-8") as out:
        for r in rows:
            ctx = r["context"]
            titles = ctx["title"]
            documents = []
            coordinates = []
            for title, sentences in zip(titles, ctx["sentences"], strict=True):
                body = title + "\n"
                ends = []
                for sentence in sentences:
                    body += sentence
                    ends.append(len(body))
                documents.append(body)
                coordinates.append(ends)
            facts = set(
                zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"], strict=True)
            )
            # Some released supporting coordinates have no matching title/sentence.
            valid = {
                fact
                for fact in facts
                if any(
                    t == fact[0] and 0 <= fact[1] < len(es)
                    for t, es in zip(titles, coordinates, strict=True)
                )
            }
            order = next(rank_lex(documents, [r["question"]]))
            arms = {}
            packets = {}
            for label, n in (("one", 1), ("two", 2), ("wide", len(order))):
                pieces = []
                seen = set()
                room = 2048
                for i in order[:n]:
                    prefix = documents[i].encode()[:room].decode(errors="ignore")
                    if not prefix:
                        break
                    pieces.append(prefix)
                    room -= len(prefix.encode()) + 1
                    seen.update(
                        (titles[i], j) for j, end in enumerate(coordinates[i]) if end <= len(prefix)
                    )
                    if room <= 0:
                        break
                packet = "\n".join(pieces)
                packets[label] = packet
                arms[label] = dict(
                    bytes=len(packet.encode()),
                    hit=facts <= seen if valid == facts else None,
                    recall=len(seen & facts) / len(facts) if valid == facts else None,
                )
            row = dict(
                id=r["id"],
                family="hotpotqa",
                task=r["type"],
                group=r["id"],
                question=r["question"],
                support_count=len(facts),
                arms=arms,
            )
            if r["id"] in reader_ids:
                row.update(packets=packets, free_answer=r["answer"])
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
