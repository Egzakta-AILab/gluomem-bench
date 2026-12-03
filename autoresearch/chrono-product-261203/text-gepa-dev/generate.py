"""Reserved fresh development histories for a prequalified free-text writer."""

import random
from pathlib import Path

from gluomem_bench.optimization.campaign import write_json
from gluomem_bench.optimization.chrono_actions import _history

if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    rng = random.Random(9487)
    histories, labels = [], {}
    for index, (name, workflow) in enumerate(
        (("Tamarisk", 7), ("Rowan", 4), ("Clover", 2), ("Kestrel", 5))
    ):
        history, cases = _history("text-gepa-dev", index, name, workflow, rng)
        histories.append(history)
        labels.update(cases)
    write_json(out / "holdout.json", {"histories": histories})
    write_json(out / "holdout-gold.json", labels)
