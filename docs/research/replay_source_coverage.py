"""Offline diagnostic. Read the December pilot artifacts and print aggregate coverage."""
import argparse
import json
import sqlite3
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def database(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def parse_packet(packet, known):
    """Match whole archived records, including records containing newlines."""
    ordered = []
    while packet:
        header = packet.partition("\n")[0]
        matches = [text for text in known[header] if packet == text or packet.startswith(text + "\n")]
        if not matches:
            raise ValueError("Could not reconstruct an archived reader packet")
        text = max(matches, key=len)
        ordered.append(text)
        packet = packet[len(text):].removeprefix("\n")
    return ordered


def index(texts):
    result = defaultdict(list)
    for text in texts:
        result[text.partition("\n")[0]].append(text)
    return result


def pack(ids, sources):
    kept = []
    size = 0
    for mid in dict.fromkeys(ids):
        line = sources[mid] + "\n"
        size += len(line.encode())
        if size > 8192 or len(kept) == 10:
            break
        kept.append(mid)
    return kept


def replay(root, conversation):
    folder = root / "native-comparison/gluomem" / conversation
    sources = {}
    with database(folder/"locomo/stores"/f"{conversation}.mind") as db:
        for (payload,) in db.execute("SELECT payload_json FROM source_events"):
            for m in json.loads(payload).get("messages", []):
                sources[m["message_id"]] = f"[{m['timestamp']}] {m['role']}: {m['content'].strip()}"
    by_text = {text:mid for mid,text in sources.items()}
    assert len(sources) == len(by_text)
    frames = defaultdict(list)
    with database(folder/"locomo-human/stores"/f"{conversation}.mind") as db:
        rows = db.execute("""
            SELECT f.id, f.content, f.event_time, f.created_at, p.message_id
            FROM memory_frames f LEFT JOIN memory_provenance p
            ON p.frame_id=f.id AND p.span_verified=1
            WHERE f.status='active' ORDER BY f.id, p.id
        """)
        for fid, text, event, created, mid in rows:
            display = f"[{event or 'observed '+created}] {text}"
            if mid in sources and mid not in frames[display]:
                frames[display].append(mid)
            else:
                frames.setdefault(display, [])
        available = {m["message_id"] for payload, in db.execute("SELECT payload_json FROM source_events")
                     for m in json.loads(payload).get("messages", [])}
    assert available <= sources.keys()
    raw_index, frame_index = index(by_text), index(frames)
    raw = {r["id"]:r["evidence"] for r in records(root/"episodic-qa/locomo/inputs.jsonl")
           if r["id"].startswith(conversation+":qa:")}
    claims = {r["id"]:r["evidence"] for r in records(folder/"locomo-human/reader-evidence.jsonl")}
    assert raw.keys()==claims.keys()
    data = next(r for r in json.loads((root/"data/locomo10.json").read_bytes())
                if r["sample_id"]==conversation)
    scores = defaultdict(dict)
    stored_ids = {mid for ids in frames.values() for mid in ids}
    linked = {"annotated_links_in_store": 0, "annotated_links_in_reader_frames": 0,
              "all_linked_in_store": 0, "all_linked_in_reader_frames": 0,
              "multi_hop_questions": 0, "multi_hop_all_in_store": 0,
              "multi_hop_all_in_reader_frames": 0}
    for qid,packet in raw.items():
        raw_ids = [by_text[t] for t in parse_packet(packet,raw_index)]
        # Use the first verified citation of each retrieved claim as its source pointer.
        # Skip other claims and deduplicate. No labels participate in candidate selection.
        shown = parse_packet(claims[qid],frame_index)
        claim_ids = list(dict.fromkeys(frames[t][0] for t in shown if frames[t]))
        alternating = [v for pair in zip_longest(raw_ids,claim_ids) for v in pair if v]
        policies = {"raw":raw_ids, "claim_source":claim_ids, "alternating":alternating,
                    "alternating_surviving": [mid for mid in alternating if mid in available]}
        # Only now consult annotations. Keep all labeled turns in the denominator.
        annotation = data["qa"][int(qid.rsplit(":",1)[1])]
        gold = set(annotation["evidence"])
        if gold:
            visible_ids = {mid for t in shown for mid in frames[t]}
            linked["annotated_links_in_store"] += len(gold & stored_ids)
            linked["annotated_links_in_reader_frames"] += len(gold & visible_ids)
            linked["all_linked_in_store"] += gold <= stored_ids
            linked["all_linked_in_reader_frames"] += gold <= visible_ids
            if int(annotation["category"]) == 1:
                linked["multi_hop_questions"] += 1
                linked["multi_hop_all_in_store"] += gold <= stored_ids
                linked["multi_hop_all_in_reader_frames"] += gold <= visible_ids
            for name,ids in policies.items():
                selected = pack(ids,sources)
                scores[name][qid] = (len(gold.intersection(selected)),len(gold))
    result = {}
    for name,values in scores.items():
        pairs=list(values.values())
        result[name] = dict(questions=len(pairs), source_links_found=sum(n for n,k in pairs),
                            source_links_labeled=sum(k for n,k in pairs),
                            all_sources=sum(n==k for n,k in pairs),
                            macro_recall=sum(n/k for n,k in pairs)/len(pairs),
                            improved_vs_raw=sum(n>scores["raw"][q][0] for q,(n,k) in values.items()),
                            worse_vs_raw=sum(n<scores["raw"][q][0] for q,(n,k) in values.items()))
    return dict(conversation=conversation, archived_source_turns=len(sources),
                surviving_payload_turns=len(available), verified_turn_links=linked, coverage=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_root",type=Path)
    parser.add_argument("--conversation",default="conv-47")
    args=parser.parse_args()
    print(json.dumps(replay(args.campaign_root,args.conversation),indent=2))
