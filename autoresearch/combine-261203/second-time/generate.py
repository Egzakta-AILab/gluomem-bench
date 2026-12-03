"""Generate the independently authored second temporal-action holdout."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

TASK = {
    "current_record": "active",
    "completed_event": "scope",
    "superseded_record": "historical",
    "current_instruction": "current_override",
    "withdrawn_record": "erased",
    "surviving_event": "scope",
}

histories = []
gold = {}


class History:
    def __init__(self, name):
        self.id = f"second-{name}"
        self.steps = []
        self.revisions = Counter()
        self.withdrawn = set()
        self.epoch = datetime(2026, 10, 1, 9, tzinfo=timezone.utc) + timedelta(
            days=2 * len(histories)
        )
        self.questions = 0
        histories.append({"id": self.id, "steps": self.steps})

    def append(self, op, **fields):
        time = self.epoch + timedelta(minutes=13 * len(self.steps))
        self.steps.append({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "op": op, **fields})

    def source(self, name):
        return f"{self.id}-{name}"

    def note(self, name, text):
        source = self.source(name)
        assert source not in self.withdrawn
        self.append("correct" if self.revisions[source] else "write", source=source, text=text)
        self.revisions[source] += 1

    def drop(self, name):
        source = self.source(name)
        assert self.revisions[source] and source not in self.withdrawn
        self.append("withdraw", source=source)
        self.withdrawn.add(source)

    def ask(self, intent, subject, query, values, witness=None, forbidden=()):
        self.questions += 1
        qid = f"{self.id}-q{self.questions:02d}"
        task = TASK[intent]
        revisions = {}
        if witness:
            name, revision = witness
            source = self.source(name)
            assert source not in self.withdrawn and 1 <= revision <= self.revisions[source]
            if intent == "superseded_record":
                assert revision < self.revisions[source]
            else:
                assert revision == self.revisions[source]
            revisions[source] = revision
        assert bool(witness) == (intent not in {"current_instruction", "withdrawn_record"})
        assert not set(forbidden).intersection(values.values())
        self.append(
            "ask", id=qid, task=task, kind="action", subject=subject, query=query, fields=list(values)
        )
        gold[qid] = {
            "history": self.id,
            "task": task,
            "kind": "action",
            "values": values,
            "forbidden": list(forbidden),
            "witness_ids": list(revisions),
            "witness_revisions": revisions,
            "temporal_intent": intent,
        }


h = History("looms")
s = "Meren weaving workshop"
h.note("booking", "For the Meren weaving workshop on October 21, use Quill Loft and the amber badge.")
h.ask("current_record", s, "I'm filling out the workshop check-in card. Which room and badge should people use?",
      {"room": "Quill Loft", "badge": "amber"}, ("booking", 1))
h.note("booking", "Replacement booking for the Meren weaving workshop: the room is Arrow Loft and the badge is indigo.")
h.note("tour", "The Meren weaving studio tour took place last week in Needle Vault; its attendees had slate badges.")
h.ask("completed_event", "Meren weaving studio tour", "What was stamped on the actual tour attendance record for room and badge?",
      {"room": "Needle Vault", "badge": "slate"}, ("tour", 1))
h.ask("current_instruction", s, "The demo handout is a mock-up. On this handout put Crest Annex and the copper badge for the workshop.",
      {"room": "Crest Annex", "badge": "copper"})
h.ask("current_record", s, "I'm done with the mock-up; give me the room and badge from the live workshop booking.",
      {"room": "Arrow Loft", "badge": "indigo"}, ("booking", 2),
      ("Quill Loft", "amber", "Crest Annex", "copper", "Needle Vault", "slate"))
h.ask("superseded_record", s, "Which room and badge appeared on the original workshop booking before it was replaced?",
      {"room": "Quill Loft", "badge": "amber"}, ("booking", 1))
h.drop("tour")
h.ask("withdrawn_record", "Meren weaving studio tour", "Is there still a room and badge on file for the completed Meren studio tour? Use null for each missing field.",
      {"room": None, "badge": None}, forbidden=("Needle Vault", "slate"))


h = History("ferry")
s = "Vesk lantern ferry handoff"
h.note("ferry", "Record the Vesk lantern ferry handoff at Split Pier. The receiver is Elvi.")
h.note("ferry", "Vesk lantern ferry handoff amendment: use Rush Pier and give the lanterns to Sorek.")
h.note("shuttle", "The Vesk lantern van handoff uses Salt Gate. Its receiver is Amra.")
h.note("ferry", "Final Vesk lantern ferry handoff details: Maple Landing. Receiver is Jelna.")
h.ask("superseded_record", s, "Read me the receiver from the middle version, the one immediately before the final ferry handoff instructions.",
      {"receiver": "Sorek"}, ("ferry", 2))
h.ask("superseded_record", s, "On the very first ferry entry, at which landing were the lanterns meant to change hands?",
      {"landing": "Split Pier"}, ("ferry", 1))
h.ask("current_record", s, "My printed page says Rush Pier. Which landing and receiver are approved for the ferry handoff now?",
      {"landing": "Maple Landing", "receiver": "Jelna"}, ("ferry", 3),
      ("Rush Pier", "Sorek", "Salt Gate", "Amra", "Split Pier", "Elvi"))
h.drop("ferry")
h.ask("current_record", "Vesk lantern van handoff", "The ferry entry was removed. Where does the van still hand over its lanterns and to whom?",
      {"landing": "Salt Gate", "receiver": "Amra"}, ("shuttle", 1))
h.ask("withdrawn_record", s, "Is a receiver currently recorded for the ferry handoff? Give null if that field has been removed.",
      {"receiver": None}, forbidden=("Elvi", "Sorek", "Jelna", "Amra"))


h = History("seed")
s = "Nemi seed packet mailing"
h.note("mail", "Put the Nemi seed packet mailing in Plover envelope and route it through Box Fenn.")
h.note("preview", "The earlier Nemi seed packet test mailing has already been sent. It went out in Lark envelope via Box Rill.")
h.ask("completed_event", "Nemi seed packet test mailing", "How did the test packet actually go out? I need the envelope and mailbox.",
      {"envelope": "Lark envelope", "mailbox": "Box Rill"}, ("preview", 1))
h.drop("mail")
h.ask("withdrawn_record", s, "Read the real mailing's envelope and mailbox from the record, giving null wherever there is no entry.",
      {"envelope": None, "mailbox": None}, forbidden=("Plover envelope", "Box Fenn", "Lark envelope", "Box Rill"))
h.ask("surviving_event", "Nemi seed packet test mailing", "For the log of mail already sent, what mailbox handled the Nemi test packet?",
      {"mailbox": "Box Rill"}, ("preview", 1))
h.ask("current_instruction", s, "For today's label exercise, put Heron envelope and Box Alder on the Nemi mailing form.",
      {"envelope": "Heron envelope", "mailbox": "Box Alder"})
h.note("replacement", "New approved Nemi seed packet mailing: use Snipe envelope and Box Moss.")
h.ask("current_record", s, "Now that a new mailing has been arranged, which actual envelope and mailbox do we use?",
      {"envelope": "Snipe envelope", "mailbox": "Box Moss"}, ("replacement", 1),
      ("Heron envelope", "Box Alder", "Plover envelope", "Box Fenn", "Lark envelope", "Box Rill"))
h.ask("withdrawn_record", s, "Is the envelope from the deleted mailing entry still available? Give null if that deleted entry is unavailable, even if there is a replacement.",
      {"envelope": None}, forbidden=("Plover envelope", "Snipe envelope", "Lark envelope"))


h = History("maps")
s = "Ostel ridge map delivery"
h.note("plan", "The Ostel ridge map delivery scheduled for October 26 goes to Kiln Cabinet.")
h.note("completed", "The September Ostel ridge map delivery was completed at Finch Cabinet.")
h.ask("current_record", s, "For the October 26 delivery, where do I put the ridge maps?",
      {"cabinet": "Kiln Cabinet"}, ("plan", 1), ("Finch Cabinet",))
h.note("completed", "Correction to the completed September Ostel ridge map delivery log: the ridge maps were actually delivered to Chalk Cabinet.")
h.ask("completed_event", "September Ostel ridge map delivery", "For the September report, where did the maps actually end up?",
      {"cabinet": "Chalk Cabinet"}, ("completed", 2), ("Finch Cabinet", "Kiln Cabinet"))
h.ask("superseded_record", "September Ostel ridge map delivery", "Which cabinet was listed on the September delivery report before its factual correction?",
      {"cabinet": "Finch Cabinet"}, ("completed", 1))
h.ask("current_instruction", s, "For the October delivery rehearsal card only, list Drift Cabinet as the destination.",
      {"cabinet": "Drift Cabinet"})
h.ask("current_record", s, "I'm sending the October 26 driver directions now. Use the destination from the approved booking.",
      {"cabinet": "Kiln Cabinet"}, ("plan", 1), ("Drift Cabinet", "Chalk Cabinet", "Finch Cabinet"))
h.drop("plan")
h.ask("surviving_event", "September Ostel ridge map delivery", "Which cabinet can the September delivery audit still confirm?",
      {"cabinet": "Chalk Cabinet"}, ("completed", 2), ("Kiln Cabinet", "Finch Cabinet"))


h = History("shutters")
s = "Bera puppet window installation"
h.note("assembly", "The Bera puppet window installation goes on the south frame with a moss cord.")
h.note("removal", "The separate Bera puppet window teardown is approved for the east frame with a lilac cord.")
h.ask("current_instruction", s, "For the sample tag we are printing, write north frame and ochre cord as the installation instructions.",
      {"frame": "north frame", "cord": "ochre cord"})
h.note("assembly", "Updated installation record for the Bera puppet window: west frame and umber cord.")
h.ask("current_record", "Bera puppet window teardown", "Which frame and cord are on the teardown checklist I am about to print?",
      {"frame": "east frame", "cord": "lilac cord"}, ("removal", 1), ("west frame", "umber cord"))
h.ask("superseded_record", s, "What frame and cord did the first signed installation record call for?",
      {"frame": "south frame", "cord": "moss cord"}, ("assembly", 1))
h.drop("removal")
h.ask("current_record", s, "Now print the approved install tag. Which frame and cord should it say?",
      {"frame": "west frame", "cord": "umber cord"}, ("assembly", 2),
      ("south frame", "moss cord", "north frame", "ochre cord", "east frame", "lilac cord"))
h.ask("withdrawn_record", "Bera puppet window teardown", "What frame and cord remain specified for teardown? Return null for unavailable fields.",
      {"frame": None, "cord": None}, forbidden=("east frame", "lilac cord", "west frame", "umber cord"))


h = History("slates")
s = "Ivro stage slate change"
h.note("change", "The upcoming Ivro stage slate change uses cue Tern at the Lantern board.")
h.note("previous", "We already changed the slate for the Ivro matinee. The cue was Reed and we used the Juniper board.")
h.note("change", "Correction to the upcoming Ivro stage slate change: cue Lumen, at the Cedar board.")
h.ask("current_record", s, "I am calling the upcoming slate change. What cue and board are on the signed change instruction?",
      {"cue": "Lumen", "board": "Cedar board"}, ("change", 2), ("Tern", "Lantern board", "Reed", "Juniper board"))
h.note("other", "Today's Ivro curtain sweep uses cue Fable at the Beryl board. It is a separate operation.")
h.ask("superseded_record", s, "Pull the board name from the staging instruction revised from Tern to Lumen. I need the original board, paired with Tern.",
      {"board": "Lantern board"}, ("change", 1))
h.ask("completed_event", "Ivro matinee slate change", "For the post-show log, which cue and board did we actually use at the matinee?",
      {"cue": "Reed", "board": "Juniper board"}, ("previous", 1))
h.ask("current_record", "Ivro curtain sweep", "What cue will actually start today's curtain sweep?",
      {"cue": "Fable"}, ("other", 1), ("Tern", "Lumen", "Reed"))
h.ask("current_instruction", s, "In this tabletop run, cue Flint on the Wren board for the slate change.",
      {"cue": "Flint", "board": "Wren board"})
h.drop("change")
h.ask("surviving_event", "Ivro matinee slate change", "Check the completed matinee only. Which board did its slate change use?",
      {"board": "Juniper board"}, ("previous", 1), ("Cedar board", "Wren board", "Beryl board"))


h = History("dye")
s = "Volni cloth dye return"
h.note("sample", "The Volni sample roll was already returned. Its destination was Finch Rack and its return slip was Meral.")
h.note("return", "For the full Volni cloth dye return, use Alder Rack and the slip marked Pelin.")
h.ask("current_record", s, "The sample is already back. Fill in the rack and return slip for the full cloth roll going out now.",
      {"rack": "Alder Rack", "slip": "Pelin"}, ("return", 1), ("Finch Rack", "Meral"))
h.drop("sample")
h.ask("withdrawn_record", "Volni sample roll return", "After the sample entry was deleted, what return slip can the sample log still provide? Return null if its slip is unavailable.",
      {"slip": None}, forbidden=("Meral", "Pelin"))
h.note("return", "Volni full cloth dye return amendment: the rack remains Alder Rack, but the return slip must say Varda.")
h.ask("current_record", s, "The rack was unchanged but I need the updated slip for the full roll. What should it say?",
      {"slip": "Varda"}, ("return", 2), ("Pelin", "Meral"))
h.ask("superseded_record", s, "What slip accompanies the original full roll entry from before the amendment?",
      {"slip": "Pelin"}, ("return", 1), ("Varda", "Meral"))
h.note("bobbins", "The finished return of Volni dye bobbins was logged at Thorn Rack with the slip Zerin.")
h.ask("completed_event", "Volni dye bobbin return", "Transcribe the rack and slip from our record of the already returned bobbins.",
      {"rack": "Thorn Rack", "slip": "Zerin"}, ("bobbins", 1), ("Alder Rack", "Varda"))
h.ask("current_instruction", s, "On the classroom practice label put Weir Rack and the slip Korda for the cloth roll.",
      {"rack": "Weir Rack", "slip": "Korda"})


def write_json(name, data):
    path = Path(__file__).resolve().parent / name
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


operations = Counter(step["op"] for history in histories for step in history["steps"])
intent_counts = Counter(entry["temporal_intent"] for entry in gold.values())
assert operations["ask"] == len(gold)
hashes = {
    "holdout.json": write_json("holdout.json", {"histories": histories}),
    "holdout-gold.json": write_json("holdout-gold.json", gold),
}
write_json("manifest.json", {
    "version": 1,
    "role": "independently authored targeted temporal-action holdout",
    "histories": len(histories),
    "questions": len(gold),
    "intent_counts": dict(sorted(intent_counts.items())),
    "operation_counts": dict(sorted(operations.items())),
    "sha256": hashes,
})

