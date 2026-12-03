import sqlite3
from contextlib import closing

import pytest

from gluomem_bench.optimization.conversation_transfer import TurnIndex
from gluomem_bench.optimization.disk_turn_trial import DiskTurns
from gluomem_bench.optimization.meeting_passages import MeetingIndex, paired


def test_replacement_and_scope_have_independent_postings_and_excerpts():
    with closing(sqlite3.connect(":memory:")) as db:
        disk = DiskTurns(db)
        disk.replace("a", "Sam booked Cedar.\nLee booked Birch.")
        disk.replace("b", "Someone booked Alder.")
        for budget in (0, 1, 16, 35, 4096):
            packet, _, payload = disk.packet("a", "who booked", budget)
            expected = TurnIndex("Sam booked Cedar.\nLee booked Birch.").packet(
                "who booked", max_bytes=budget, expand=False
            )
            assert packet == expected
            assert payload <= len(packet.encode()) <= budget
        disk.replace("a", "Sam cancelled.\nLee booked Aspen.")
        assert disk.packet("a", "cedar birch")[0] == ""
        assert disk.packet("a", "aspen")[0] == "Lee booked Aspen."
        disk.replace("a", "")
        assert disk.packet("a", "booked") == ("", 0, 0)
        assert "Alder" in disk.packet("b", "booked")[0]


def test_failed_projection_replacement_and_outer_rollback_preserve_the_last_generation():
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        disk = DiskTurns(db)
        disk.replace("mine", "Recorded nutmeg")
        db.execute("""CREATE TRIGGER interrupted BEFORE INSERT ON excerpts
                     WHEN new.excerpt LIKE '%mistake%' BEGIN SELECT RAISE(ABORT, 'fault'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="fault"):
            disk.replace("mine", "Recorded mistake")
        assert disk.packet("mine", "nutmeg")[0] == "Recorded nutmeg"
        assert disk.packet("mine", "mistake")[0] == ""
        db.execute("BEGIN")
        second_client = DiskTurns(db)
        second_client.replace("mine", "Recorded cinnamon")
        assert second_client.packet("mine", "cinnamon")[0] == "Recorded cinnamon"
        db.rollback()
        assert disk.packet("mine", "nutmeg")[0] == "Recorded nutmeg"


def test_meeting_packing_deduplicates_overlaps_and_obeys_unicode_byte_limits():
    lines = [f"speaker: café bridge item {i}\n" for i in range(30)]
    index = MeetingIndex(lines, 140)
    for share in (0, 0.25, 0.50):
        packet = index.packet("which bridge?", share, budget=263)
        positions = [lines.index(t + "\n") for t in packet.splitlines()]
        assert positions == sorted(set(positions))
        assert 0 < len(packet.encode()) <= 263
    assert index.packet("nonesuch", 0) == ""


def test_missing_meeting_reader_uses_fixed_case_denominator():
    rows = [
        {"meeting": 0, "passages": {"grade": 2}, "native": {"grade": None}},
        {"meeting": 1, "passages": {"grade": 3}, "native": {"grade": 4}},
    ]
    assert paired(rows, "native", "grade", True)["delta"] == 0.5
    assert paired(rows, "native", "grade", False)["delta"] == -1
