"""The command that takes a release back, as the Makefile calls it."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "rollback.py"


@pytest.fixture(scope="module")
def rollback() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rollback", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_target_that_does_not_exist_is_refused_before_anything_is_touched(
    rollback: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        rollback.main(["--target", "model", "--to", "1"])

    assert stopped.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_target_and_to_are_both_needed(
    rollback: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        rollback.main(["--target", "prompts"])

    assert stopped.value.code == 2
    assert "--to" in capsys.readouterr().err
