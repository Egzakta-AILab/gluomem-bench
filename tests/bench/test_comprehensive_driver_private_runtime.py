"""Run the synthetic launch tests under the same path checks as a private producer."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_comprehensive_driver_private_runtime(
    tmp_path: Path, private_driver_tests: list[str]
) -> None:
    pytest.importorskip("mem0")
    repo = Path(__file__).resolve().parents[2]
    if not (repo.parent / "GluoMem/gluomem").is_dir():
        pytest.skip("requires sibling ../GluoMem checkout")
    runtime = tmp_path / "runtime"
    bench = runtime / "gluomem-bench"
    core = runtime / "GluoMem"
    for src, dest in (
        (repo / "gluomem_bench", bench / "gluomem_bench"),
        (repo.parent / "GluoMem/gluomem", core / "gluomem"),
        (repo.parent / "GluoMem/artifacts/dspy", core / "artifacts/dspy"),
    ):
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    paths = [f"tests/bench/{name}" for name in private_driver_tests]
    for relative in (
        "pyproject.toml",
        "uv.lock",
        "tests/conftest.py",
        "tests/fixtures/locomo_tiny.json",
        "tests/bench/conftest.py",
        "tests/bench/test_full_runtime_resources.py",
        "tests/bench/test_comprehensive_driver.py",
        *paths,
    ):
        (bench / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / relative, bench / relative)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, (bench, core))),
        PYTHONDONTWRITEBYTECODE="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        HF_HUB_OFFLINE="1",
        PYTEST_ADDOPTS="",
    )
    # pytest's base temp directory must stay outside the protected namespace.
    subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", *paths],
        cwd=bench,
        env=env,
        check=True,
    )
