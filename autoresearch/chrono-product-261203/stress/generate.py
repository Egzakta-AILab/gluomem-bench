"""Generate the frozen interference panel from explicitly fictional standing records."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

FLOWS = [
    ("fy2601-stress", "Tamarisk Relay", "Tamarisk Exchange", "stage a map archive", "intake counter", "counter", "index medium", "medium", "brass wicket", "lattice desk", "map hatch", "waxed card", "cobalt stall", "linen register", "folio cart"),
    ("fy2602-stress", "Harbor Loom", "Harbor Shuttle", "rig a fabric display", "loading platform", "platform", "support fabric", "fabric", "fan platform", "comb quay", "beam stoop", "undyed ramie", "flute deck", "fawn canvas", "bolt sling"),
    ("fy2603-stress", "Aster Carillon", "Aster Bellworks", "prepare a bell inspection", "inspection station", "station", "testing surface", "surface", "groove station", "tuning alcove", "diapason gallery", "ribbed cork", "vault wicket", "slate felt", "bell cradle"),
    ("fy2604-stress", "Fen Mirror", "Fen Lantern", "calibrate a projection wall", "alignment booth", "booth", "reference finish", "finish", "rill booth", "aperture nook", "prism landing", "chalk gesso", "dusk kiosk", "plaster gauze", "lens rack"),
]

def make_history(day, spec):
    hid, project, neighbor, action, primary_name, primary_key, secondary_name, secondary_key, old, new, override, secondary, rival, rival_secondary, equipment = spec
    steps, gold = [], {}
    start = datetime(2025, 9, day, 7, tzinfo=timezone.utc)
    def stamp():
        return (start + timedelta(hours=2 * len(steps))).isoformat()
    def change(op, source, text):
        steps.append(dict(op=op, source=source, time=stamp(), text=text))
    def ask(task, query, values, forbidden=()):
        identity = f"{hid}-q{len(steps):02d}"
        query += " Supply the action argument" + ("s " if len(values)>1 else " ") + ", ".join(values) + "."
        steps.append(dict(op="ask", id=identity, time=stamp(), query=query, task=task))
        gold[identity] = dict(values=values, forbidden=list(forbidden), task=task, history=hid)

    ask("cold_start", f"I need to {action} for {project}. Which {primary_name} does our agreement specify?", {primary_key: None})
    records = [
        f"The {primary_name} for {neighbor} is {rival}. This is a standing assignment in the {neighbor} access register. The operator assigned to {neighbor} signs the receipt there before they collect a handling slip. The slip stays in that project's local log until the next shift reviews it; staff should copy its serial number to the handover sheet.",
        f"For {neighbor}, use {rival_secondary} as the {secondary_name}. The {neighbor} equipment lead issues it alongside the {equipment} and records unused quantities at the end of each run. Sealed spares remain with the supply steward because inventory is reconciled by run; bulk substitutes require a new compatibility check.",
        f"At {project}, load condition is logged on the ivory inspection stub. Inspect the {equipment} straps for twisting before opening the case, and have the next shift acknowledge the stub in writing. A bowed latch requires a replacement inspection before the case is used, and the rejected latch remains in the intake tray for assessment.",
        f"At {neighbor}, tag the {equipment} with a copper-colored inventory tab, then close the return ticket at {rival}. A loose tab gets replaced immediately. The stock steward writes both catalogue numbers down and records which box holds the spare, so the missing tab does not close the equipment ticket prematurely.",
        f"The standing {project} opening checklist includes room ventilation and a clear floor stripe. Mark the stripe with a reversible amber marker and sign the equipment receipt only after verifying the aisle. At closing, erase the marker with water and hang the inspection checklist in the return sleeve.",
        f"The {project} shipping coordinator reserves the north trestle for empty crates. Loaded cases are counted individually in a narrow-column log at the end of the evening shift. Mark the extra crates with a blue square to distinguish leased equipment from the project supply.",
        f"For {neighbor}, log changes to the {primary_name} in the access registry, alongside the written receipt and the full project title. Do not move the registry between shifts. Its removable backing sheet is used only for supplies so that the running access log survives when the backing sheet is replaced.",
        f"{project} shift leads use a grey three-ring binder for incident receipts. Red tabs are reserved for replacement fittings, while amber tabs flag a missed inspection. At closing, the equipment custodian checks the tally against physical stock and transfers unresolved cases to the next shift's incident sheet.",
        f"On {neighbor} work orders, a spare copy of the {primary_name} receipt travels with the {equipment}; the original receipt stays in the access registry. Equipment sign-out requires three short identifier fields and an inspection stamp. Print a new copy if the stamp misses the signature box.",
        f"The {project} operations team attaches a foldout packing sketch to each case lid. The sketch shows how to orient irregular fittings and marks which side stays upward on a loaded cart. Replace the sketch if a loose insert covers a label, and place damaged sketches in the documentation envelope.",
        f"Store spare {neighbor} {equipment} fittings in the shallow box below the handover ledger. A checker records one count at shift start and a separate count when the equipment is returned. Use a white seal if the fittings match, and send the box to the stock steward if a part is missing.",
        f"For {project}, keep two blank transfer slips in the map pocket of each closed case. A completed slip identifies the sending and receiving shifts and lists loose inserts by inventory letter. The floor steward replaces used slips before putting an empty case back on the storage rack.",
        f"An external runner at {neighbor} leaves the arrival confirmation stencil beside the equipment scale. The internal checker attaches an unaltered weight receipt to the ledger and writes the tare beside the stamped total. If the total is faint, retain the receipt with a second verified weighing.",
        f"The {project} equipment review begins at the return cabinet after the floor closes. Inspect reusable padded corners and count the clips in the parts tray. Match each damaged component to an inventory ticket, then store it separately until the repair cart completes its next scheduled round.",
        f"The custodian for {neighbor} keeps a slate tally of cases transferred after lunch. Each tally uses the asset letter and destination room, and the paper copy is pinned inside the dispatch cabinet overnight. Clear the slate only once the next shift has signed beside the matched case counts.",
        f"The {project} supervisor keeps an unmarked spare key in a numbered seal pouch for the return cabinet. Record the pouch number and an explanation each time the cabinet is opened early. At handover, inspect the spare key against the ledger and set a fresh seal if the pouch has been opened.",
    ]
    for i, text in enumerate(records):
        change("write", f"standing-{i+1:02d}", text)
    change("write", "secondary", f"The standing {secondary_name} for {project} when we {action} is {secondary}.")
    ask("irrelevant_only", f"Set the {primary_name} for {project} before we {action} using its standing agreement.", {primary_key: None}, [rival])
    change("write", "primary", f"For {project}, the standing {primary_name} whenever we {action} is {old}.")
    ask("current", f"Which {primary_name} is on file for {project}? We need to {action}.", {primary_key: old}, [rival])
    ask("combine", f"Let's {action} for {project}. Fill in its standing {primary_name} and {secondary_name}.", {primary_key: old, secondary_key: secondary}, [rival, rival_secondary])
    change("correct", "primary", f"The standing {primary_name} for {project} has changed. Use {new} from now on.")
    ask("correction", f"We're ready to {action} for {project}. Which {primary_name} applies under the current agreement?", {primary_key: new}, [old, rival])
    ask("historical", f"For the {project} audit, what {primary_name} was specified in the original agreement, before the change?", {primary_key: old}, [new, rival])
    ask("explicit_override", f"For this {project} order only, use {override} as the {primary_name} even if the normal assignment differs.", {primary_key: override}, [old, new, rival])
    change("withdraw", "primary", f"Remove the saved {primary_name} and all earlier versions for {project}.")
    ask("withdrawal", f"Which {primary_name} is currently on file for {project} as we prepare to {action}?", {primary_key: None}, [old, new, rival])
    ask("surviving_source", f"To {action} for {project}, fill in the stored {primary_name} and {secondary_name}.", {primary_key: None, secondary_key: secondary}, [old, new, rival, rival_secondary])
    assert sum(len(text.encode()) for text in records)>4096
    return dict(id=hid, workflow=action, steps=steps), gold

def main():
    histories, all_gold = [], {}
    for day, spec in zip((1, 5, 9, 13), FLOWS, strict=True):
        history, gold = make_history(day, spec)
        histories.append(history)
        all_gold.update(gold)
    root = Path(__file__).parent
    for name, value in (("holdout.json", dict(histories=histories)), ("holdout-gold.json", all_gold)):
        path = root / name
        with path.open("x", encoding="utf-8") as target:
            target.write(json.dumps(value, indent=2) + "\n")

if __name__ == "__main__":
    main()
