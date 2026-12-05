import pytest

from gluomem_bench.optimization.stage1_skydiscover import SEED_PROGRAM, validate_and_compile


def test_seed_program_compiles_in_sandbox():
    fn = validate_and_compile(SEED_PROGRAM)
    assert callable(fn)


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\ndef select_passages(*a): return []",
        "def select_passages(*a):\n    open('secret.txt')\n    return []",
        "def select_passages(*a):\n    return eval('[]')",
        "def select_passages(*a):\n    return ().__class__.__bases__",
    ],
)
def test_sandbox_rejects_unsafe_candidates(bad_code: str):
    with pytest.raises(ValueError):
        validate_and_compile(bad_code)
