from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

from gluomem_bench.optimization import compact_lexical_adjacent as lexical


def test_lexical_packer_uses_adjacent_scores_only_within_verified_boundaries():
    units = ["Étage", "Shed", "Floor"]
    neighboring = np.array([True, False])
    scores = np.array([0.0, 1.0, 0.0])
    assert lexical.pack(units, neighboring, scores, 12) == "Étage\nShed\n"
    assert lexical.pack(units, neighboring, scores, 11) == "Shed\n"
    assert lexical.pack(units, neighboring, np.zeros(3), 12) == ""


def test_lexical_recall_verifies_requested_scope_and_receipts(monkeypatch):
    verified = []
    product = SimpleNamespace(client=SimpleNamespace(db=SimpleNamespace(backend=object())))
    scope = object()

    def collect(backend, rows, **options):
        verified.append((backend, rows, options["scope"], options["complete"]))
        return {}

    monkeypatch.setattr(lexical, "_read_snapshot", lambda _: nullcontext())
    monkeypatch.setattr(lexical, "load_transcript_sources", collect)
    assert lexical.retrieve(product, "Can I use the shed?", (8,), 2048, scope) == ""
    assert verified == [(product.client.db.backend, (8,), scope, True)]
