import pytest

from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample, Split
from gluomem_bench.optimization.multitask_search import (
    BASELINE,
    PROGRAMS,
    Program,
    _History,
    _Request,
    evaluate_frozen,
    evaluate_leave_one_benchmark_out,
    retrieve,
    run_experiment,
)


def unit(id: str, text: str, session_id: str) -> ContextUnit:
    return ContextUnit(id, text, session_id=session_id)


def sample(dataset: str, split: Split, group: str, support_ids: tuple[str, ...]) -> MemorySample:
    units = (
        unit("1", "Red balloon", "A"),
        unit("2", "Floated away", "A"),
        unit("3", "Another topic", "B"),
    )
    return MemorySample(dataset, "single", group, group, split, "balloon", units, support_ids)


def test_bounded_program_round_trips_and_rejects_invalid_values():
    assert len(set(PROGRAMS)) == len(PROGRAMS)
    for program in PROGRAMS:
        assert Program.decode(program.encode()) == program
    with pytest.raises(ValueError):
        Program.decode(Program(window=1).encode())
    with pytest.raises(ValueError):
        Program.decode(Program(neighbors=True).encode())


def test_expansion_respects_utf8_budget_and_session_boundary():
    history = _History((unit("1", "été", "A"), unit("2", "plus", "A"), unit("3", "autre", "B")))
    request = _Request("été", history)
    assert request.select(BASELINE, 5) == (frozenset(), 0)
    expanded = Program(neighbors=1)
    assert request.select(expanded, 10) == (frozenset({"1"}), 6)
    assert request.select(expanded, 100) == (frozenset({"1", "2"}), 11)
    packed = retrieve("été", history.units, expanded, budget_bytes=100)
    assert packed.ids == ("1", "2")
    assert len(packed.text.encode("utf-8")) == packed.bytes_used == 11


def test_grouped_dev_labels_do_not_enter_selection():
    train = [sample(dataset, "train", "history1", ("1",)) for dataset in ("A", "B")]
    dev1 = [sample("A", "dev", "history2", ("1",))]
    dev2 = [sample("A", "dev", "history2", ("3",))]
    diagnostic = [sample("B", "train", "history3", ())]
    sealed = [sample("B", "sealed", "history4", ("nonexistent",))]
    report1 = run_experiment(train + dev1 + diagnostic + sealed, attempts=3)
    report2 = run_experiment(train + dev2, attempts=3)
    assert report1["selection"] == report2["selection"]
    assert report1["train"] == report2["train"]
    assert report1["dev"]["turn"]["fitness"] == 1
    assert report2["dev"]["turn"]["fitness"] == 0


def test_rejects_group_overlap_and_requires_multiple_datasets():
    first = sample("A", "train", "history", ("1",))
    with pytest.raises(ValueError, match="multiple datasets"):
        run_experiment([first], evaluate_dev=False)
    with pytest.raises(ValueError, match="crosses"):
        run_experiment([first, sample("A", "dev", "history", ("1",))])


def test_frozen_evaluation_keeps_diagnostic_support_separate():
    rows = [
        sample("A", "train", "history1", ("1",)),
        sample("B", "train", "history1", ("1",)),
        sample("A", "dev", "history2", ("1",)),
        sample("C", "diagnostic", "history3", ("3",)),
    ]
    selection = run_experiment(rows, attempts=3, evaluate_dev=False)
    comparison = evaluate_frozen(rows, [selection])
    assert comparison["dev"]["sweep_winner"]["fitness"] == 1
    assert comparison["diagnostic"]["sweep_winner"]["fitness"] == 0
    assert comparison["paired_strata"] == [{"dataset": "A", "task": "single"}]


def test_leave_one_benchmark_out_excludes_all_target_variants_from_selection():
    rows = [
        sample("A", "train", "history1", ("1",)),
        sample("A", "dev", "history2", ("1",)),
        sample("B", "train", "history1", ("2",)),
        sample("B", "dev", "history2", ("2",)),
        sample("longmemeval_s_disjoint", "train", "history1", ("1",)),
        sample("longmemeval_s_disjoint", "dev", "history2", ("1",)),
        sample("longmemeval_oracle", "diagnostic", "history3", ("2",)),
    ]
    result = evaluate_leave_one_benchmark_out(rows)
    fold = result["folds"]["longmemeval"]
    assert len(fold["candidate_training_scores"]) == len(PROGRAMS)
    assert {row["dataset"] for row in fold["training_selected"]["strata"]} == {"A", "B"}
    assert {row["dataset"] for row in fold["development_selected"]["strata"]} == {
        "longmemeval_s_disjoint"
    }
    changed = evaluate_leave_one_benchmark_out(
        [
            *rows[:4],
            sample("longmemeval_s_disjoint", "train", "history1", ("3",)),
            sample("longmemeval_s_disjoint", "dev", "history2", ("3",)),
            rows[-1],
        ]
    )["folds"]["longmemeval"]
    assert changed["candidate_training_scores"] == fold["candidate_training_scores"]
    assert changed["selected_index"] == fold["selected_index"]
    assert changed["development_baseline"]["fitness"] != fold["development_baseline"]["fitness"]
