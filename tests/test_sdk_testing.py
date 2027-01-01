"""`spectrafit.sdk.testing` re-exports the sameness check."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import PreparedSignal, RawSignal, SourceFile, hashing, sameness
from spectrafit.project.recipe import PlanStore, Workspace, document_of
from spectrafit.project.store import ObjectStore
from spectrafit.sdk import testing


def test_the_sdk_testing_names_are_the_originals() -> None:
    assert testing.compare_signals is sameness.compare_signals
    assert testing.assert_signal_equal is sameness.assert_signal_equal
    assert testing.SamenessCheck is sameness.SamenessCheck
    assert testing.compare_stored is sameness.compare_stored
    assert testing.MixedEpochsError is sameness.MixedEpochsError


def test_the_names_import_from_the_public_module_and_are_the_whole_surface() -> None:
    from spectrafit.sdk.testing import (  # noqa: PLC0415  # the import is the subject
        SamenessCheck,
        assert_signal_equal,
        compare_signals,
    )

    assert sameness.SamenessCheck is SamenessCheck
    assert sameness.assert_signal_equal is assert_signal_equal
    assert sameness.compare_signals is compare_signals
    assert sorted(testing.__all__) == [
        "MixedEpochsError",
        "SamenessCheck",
        "assert_signal_equal",
        "compare_signals",
        "compare_stored",
    ]


@pytest.mark.structural
def test_the_sdk_package_re_exports_nothing_and_adds_no_contract() -> None:
    package = importlib.import_module("spectrafit.sdk")
    assert not hasattr(package, "__all__")
    assert not [name for name in vars(package) if not name.startswith("_") and name != "testing"]


def test_the_sdk_imports_only_the_sameness_module_of_the_library() -> None:
    code = (
        "import sys\n"
        "import spectrafit.sdk.testing\n"
        "print(sorted(m for m in sys.modules if m.startswith('spectrafit.mcp')"
        " or m.startswith('spectrafit.report') or m.startswith('spectrafit.fitting')))"
    )
    done = subprocess.run(  # noqa: S603  # fixed interpreter and fixed code
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


def test_results_of_two_epochs_are_refused_or_named_unknown_through_the_public_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = ObjectStore(root=tmp_path)
    raw = RawSignal(
        axis=[0.0, 1.0, 2.0, 3.0, 4.0],
        values=[1.0, 3.0, 2.0, 5.0, 4.0],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256="sha256:" + "11" * 32),
    )
    step = Smooth(source=store.put(raw), method=MovingAverage(window=3))
    ids: list[str] = []
    signals: list[PreparedSignal] = []
    for epoch in (hashing.NUMERICS_EPOCH, hashing.NUMERICS_EPOCH + 1):
        monkeypatch.setattr(hashing, "NUMERICS_EPOCH", epoch)
        PlanStore(root=tmp_path).put(step)
        workspace = Workspace(store=store, plans=PlanStore(root=tmp_path))
        made = document_of(workspace.run(step)[1])
        assert isinstance(made, PreparedSignal)
        signals.append(made)
        ids.append(store.put(made))
    fresh = Workspace(store=store, plans=PlanStore(root=tmp_path))
    old, new = signals
    epochs = (fresh.epoch_of(old), fresh.epoch_of(new))
    assert epochs == (hashing.NUMERICS_EPOCH - 1, hashing.NUMERICS_EPOCH)

    with pytest.raises(testing.MixedEpochsError):
        testing.compare_stored(ids[0], ids[1], fresh)
    with pytest.raises(testing.MixedEpochsError):
        testing.compare_signals(old, new, epochs=epochs)
    with pytest.raises(testing.MixedEpochsError):
        testing.assert_signal_equal(old, new, epochs=epochs)

    check = testing.compare_signals(old, new)
    assert (check.same, check.epoch_check) == (True, "unknown")
    testing.assert_signal_equal(old, new)
    assert ["numerics epochs" in record.message for record in caplog.records] == [True]
    caplog.clear()
    testing.assert_signal_equal(old, old)
    testing.assert_signal_equal(raw, raw)
    assert caplog.records == []


@pytest.mark.structural
def test_the_sdk_says_that_it_is_provisional() -> None:
    """The module docstring, the package's page and the user page `docs/sdk.md` all say so."""
    package = importlib.import_module("spectrafit.sdk")
    assert "provisional" in (package.__doc__ or "")
    pages = (
        Path(package.__path__[0]) / "README.md",
        Path(__file__).resolve().parents[1] / "docs" / "sdk.md",
    )
    for page in pages:
        assert "provisional" in page.read_text(encoding="utf-8").lower(), page
