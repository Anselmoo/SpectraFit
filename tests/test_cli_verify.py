"""`sf verify` regenerates every generated signal of a project bit for bit.

A generated signal is kept in a project by the `files` step `save_synthetic`: its commit writes
the `SyntheticSignal` as JSON under ``verification/synthetic/`` and logs its name, spec and
SHA-256. `sf verify` (the bare alias of ``sf report verify``) checks the records the log saved:
a missing, swapped or changed record exits 3 (`EXIT_INPUT_CHANGED`); a record whose spec is not
the logged one or whose generated fields do not regenerate bit for bit exits 4
(`EXIT_LINEAGE_DIFFERS`) and names the signal and the field.
"""

import hashlib
import json
import math
import re
import typing
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.cli import app, run_cli
from spectrafit.fitting.fit_step import Fit
from spectrafit.model.components import (
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.project import hashing
from spectrafit.project.approval import HumanApproval
from spectrafit.project.hashing import recorded_plan_hash
from spectrafit.project.operation_log import operation_of
from spectrafit.project.operations import commit_step, plan_step_writes
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.report import synthetic_steps
from spectrafit.report.synthetic_steps import (
    SYNTHETIC_FOLDER,
    SaveSynthetic,
    Verify,
    _generated_difference,
    first_difference,
)
from spectrafit.report.verify import EXIT_INPUT_CHANGED, EXIT_LINEAGE_DIFFERS, EXIT_VERIFIED
from spectrafit.schema import canonical_json
from spectrafit.steps import VerdictView
from spectrafit.steps.files import PlannedFile
from spectrafit.steps.paths import PathPolicy
from spectrafit.synthetic import SEED_MAX, generate, scenario_spec
from spectrafit.synthetic.gate_cases import CASES, CaseName, case_spec
from spectrafit.synthetic.generate import SyntheticError
from spectrafit.synthetic.scenarios import SCENARIO_NAMES
from spectrafit.synthetic.spec import (
    AR1Noise,
    AxisGrid,
    GaussianNoise,
    HeteroNoise,
    Noise,
    PoissonNoise,
    SyntheticSignal,
    SyntheticSpec,
)

pytestmark = []


def _peak_spec() -> SyntheticSpec:
    return SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=10.0, n=41, unit="eV"),
        model=FitModel(
            components=(
                GaussianPeak(
                    id="p",
                    amplitude=ParameterSpec(value=50.0),
                    center=ParameterSpec(value=5.0),
                    sigma=ParameterSpec(value=0.8),
                ),
                ConstantBackground(id="c", c=ParameterSpec(value=3.0)),
            )
        ),
        noise=PoissonNoise(scale=1.0),
        seed=3,
        value_unit="a.u.",
    )


def _flat_spec() -> SyntheticSpec:
    return SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=1.0, n=7, unit="eV"),
        model=FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),)),
        noise=GaussianNoise(sigma=0.1),
        seed=7,
        value_unit="a.u.",
    )


def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    return root


def _save_by_cli(root: Path, name: str, spec: SyntheticSpec) -> None:
    arguments = ["report", "save-synthetic", "--project", str(root), f"--name={name}"]
    code = run_cli(app, [*arguments, f"--spec={spec.model_dump_json()}", "--yes"])
    assert code == 0


def _tamper(record: Path, index: int) -> None:
    """Move one stored value by one unit in the last place."""
    data = json.loads(record.read_text(encoding="utf-8"))
    data["values"][index] = math.nextafter(data["values"][index], math.inf)
    record.write_text(json.dumps(data), encoding="utf-8")


def test_sf_verify_regenerates_every_generated_signal_bit_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    specs = {
        "peak": _peak_spec(),
        "flat": _flat_spec(),
        "g3": scenario_spec("G3", replicate=1),
    }
    for name, spec in specs.items():
        _save_by_cli(root, name, spec)
    folder = root / SYNTHETIC_FOLDER
    assert sorted(path.name for path in folder.iterdir()) == ["flat.json", "g3.json", "peak.json"]
    for name, spec in specs.items():
        stored = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        assert tuple(stored["values"]) == generate(spec).values
    capsys.readouterr()

    assert run_cli(app, ["verify", "--project", str(root)]) == EXIT_VERIFIED
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "same flat",
        "same g3",
        "same peak",
        "3 generated signals regenerate bit for bit",
    ]

    _tamper(folder / "peak.json", 17)
    assert run_cli(app, ["verify", "--project", str(root)]) == EXIT_LINEAGE_DIFFERS
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert "same flat" in lines
    assert "same g3" in lines
    assert [line for line in lines if line.startswith("differs")] == [
        "differs peak: value 17 of 41 does not regenerate"
    ]
    assert lines[-1] == "1 of 3 generated signals do not regenerate: peak"
    assert run_cli(app, ["report", "verify", "--project", str(root)]) == EXIT_LINEAGE_DIFFERS


def test_a_tampered_spec_also_differs_and_json_carries_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    record = root / SYNTHETIC_FOLDER / "flat.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["spec"]["seed"] = 8
    record.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root), "--json"]) == EXIT_LINEAGE_DIFFERS
    shown = VerdictView.model_validate_json(capsys.readouterr().out)
    assert shown.exit_code == EXIT_LINEAGE_DIFFERS
    assert shown.text.splitlines()[0] == "differs flat: spec is not the one saved"


def test_a_project_without_generated_signals_verifies_with_zero_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    assert run_cli(app, ["verify", "--project", str(root)]) == EXIT_VERIFIED
    assert capsys.readouterr().out.splitlines() == ["0 generated signals regenerate bit for bit"]


def test_verify_needs_a_bound_project(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    assert run_cli(app, ["verify"]) == 78
    assert "bound project" in capsys.readouterr().err


def test_the_save_step_plans_the_library_signal_and_never_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, monkeypatch)
    session = open_project(root, policy=PathPolicy.LOCATE)
    step = SaveSynthetic(name="flat", spec=_flat_spec())
    planned = plan_step_writes(step, project=session, door="library")
    assert [file.path for file in planned.files] == [f"{SYNTHETIC_FOLDER}/flat.json"]
    commit_step(
        step,
        approval=HumanApproval(preview_digest=planned.preview_digest),
        project=session,
        gate=None,
        door="library",
    )
    written = (root / SYNTHETIC_FOLDER / "flat.json").read_bytes()
    assert written == generate(_flat_spec()).model_dump_json().encode()
    (entry,) = session.operations.entries()
    assert entry.kind == "save_synthetic"
    digest = "sha256:" + hashlib.sha256(written).hexdigest()
    path = f"{SYNTHETIC_FOLDER}/flat.json"
    assert entry.files == (PlannedFile(path=path, size=len(written), sha256=digest),)
    with pytest.raises(Exception, match="already exists"):
        plan_step_writes(step, project=session, door="library")
    with pytest.raises(ValueError, match="name"):
        SaveSynthetic.model_validate({"name": "../x", "spec": _flat_spec().model_dump()})


def test_an_unlogged_file_or_link_is_unknown_and_a_logged_record_that_is_a_link_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    folder = root / SYNTHETIC_FOLDER
    folder.mkdir(parents=True)
    (folder / "broken.json").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text(generate(_flat_spec()).model_dump_json(), encoding="utf-8")
    (folder / "linked.json").symlink_to(outside)
    code, lines = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert lines[:2] == [
        "unknown broken: not saved by save_synthetic, and not a generated signal",
        "unknown linked: not saved by save_synthetic, and not a generated signal",
    ]
    (folder / "broken.json").unlink()
    (folder / "linked.json").unlink()
    _save_by_cli(root, "flat", _flat_spec())
    (folder / "flat.json").unlink()
    (folder / "flat.json").symlink_to(outside)
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root)]) == 65
    assert "flat.json" in capsys.readouterr().err


def test_the_verify_step_is_a_view_whose_only_field_is_optional() -> None:
    assert Verify.effect == "view"
    assert Verify().model_dump(mode="json") == {"names": []}
    with pytest.raises(ValueError, match="twice"):
        Verify(names=("a", "a"))


def test_verify_checks_only_the_named_signals_and_refuses_an_unknown_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    _save_by_cli(root, "peak", _peak_spec())
    _tamper(root / SYNTHETIC_FOLDER / "peak.json", 0)
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root), "--names", '["flat"]']) == 0
    assert capsys.readouterr().out.splitlines() == [
        "same flat",
        "1 generated signals regenerate bit for bit",
    ]
    assert run_cli(app, ["verify", "--project", str(root), "--names", '["nope"]']) == 66
    assert "no generated signal nope" in capsys.readouterr().err


@pytest.mark.parametrize("code", [-1, 1, 12])
def test_a_verdict_refuses_a_code_outside_the_verification_codes(code: int) -> None:
    with pytest.raises(ValueError, match="verdict exits"):
        VerdictView(exit_code=code, text="x")
    assert VerdictView(exit_code=11, text="x").exit_code == 11


def test_a_linked_record_folder_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "verification").mkdir()
    (root / SYNTHETIC_FOLDER).symlink_to(elsewhere, target_is_directory=True)
    assert run_cli(app, ["verify", "--project", str(root)]) == 65
    assert "symbolic link" in capsys.readouterr().err


def test_the_first_difference_of_unequal_lengths_is_the_first_missing_value() -> None:
    assert first_difference((1.0, 2.0, 3.0), (1.0, 2.0)) == 2
    assert first_difference((1.0,), (1.0, 2.0)) == 1
    assert first_difference((5.0, 2.0), (1.0,)) == 0


finite = st.floats(allow_nan=False, allow_infinity=False)


@given(values=st.lists(finite, min_size=1, max_size=40), data=st.data())
def test_one_value_moved_by_one_ulp_is_found_at_its_index(
    values: list[float], data: st.DataObject
) -> None:
    stored = tuple(values)
    assert first_difference(stored, tuple(values)) is None
    index = data.draw(st.integers(min_value=0, max_value=len(values) - 1))
    moved = list(values)
    moved[index] = math.nextafter(moved[index], math.inf)
    assert first_difference(stored, tuple(moved)) == index


def _saved_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    _save_by_cli(root, "peak", _peak_spec())
    return root


def _verify(root: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, list[str]]:
    capsys.readouterr()
    code = run_cli(app, ["verify", "--project", str(root)])
    return code, capsys.readouterr().out.splitlines()


def _nudge(record: Path, field: str, index: int) -> None:
    """Move one stored number of a field by one unit in the last place."""
    data = json.loads(record.read_text(encoding="utf-8"))
    if field == "truth":
        data["truth"][index]["value"] = math.nextafter(data["truth"][index]["value"], math.inf)
    else:
        data[field][index] = math.nextafter(data[field][index], math.inf)
    record.write_text(json.dumps(data), encoding="utf-8")


def test_a_deleted_record_is_missing_and_exits_input_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    (root / SYNTHETIC_FOLDER / "peak.json").unlink()
    code, lines = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert lines == [
        "same flat",
        "missing peak: saved by save_synthetic and not on disk",
        "1 of 2 generated signals are not the ones saved: peak",
    ]


def test_a_renamed_record_is_missing_under_its_name_and_unknown_under_the_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    folder = root / SYNTHETIC_FOLDER
    (folder / "peak.json").rename(folder / "other.json")
    code, lines = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert lines == [
        "same flat",
        "unknown other: not saved by save_synthetic",
        "missing peak: saved by save_synthetic and not on disk",
        "2 of 3 generated signals are not the ones saved: other, peak",
    ]


def test_a_record_folder_replaced_by_a_file_misses_every_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    folder = root / SYNTHETIC_FOLDER
    for record in folder.iterdir():
        record.unlink()
    folder.rmdir()
    folder.write_text("{}", encoding="utf-8")
    code, lines = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert lines[-1] == "2 of 2 generated signals are not the ones saved: flat, peak"


def test_a_record_copied_over_another_is_swapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    folder = root / SYNTHETIC_FOLDER
    (folder / "peak.json").write_bytes((folder / "flat.json").read_bytes())
    code, lines = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert lines == [
        "same flat",
        "swapped peak: holds the record saved as flat",
        "1 of 2 generated signals are not the ones saved: peak",
    ]


@pytest.mark.parametrize(
    "case",
    [
        ("sigma", 3, "differs peak: sigma 3 of 41 does not regenerate"),
        ("truth", 1, "differs peak: truth 1 of 4 does not regenerate"),
        ("clean", 0, "differs peak: clean 0 of 41 does not regenerate"),
        ("axis", 40, "differs peak: axis 40 of 41 does not regenerate"),
    ],
)
def test_one_ulp_in_any_generated_field_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: tuple[str, int, str],
) -> None:
    field, index, line = case
    root = _saved_pair(tmp_path, monkeypatch)
    _nudge(root / SYNTHETIC_FOLDER / "peak.json", field, index)
    code, lines = _verify(root, capsys)
    assert code == EXIT_LINEAGE_DIFFERS
    assert lines == ["same flat", line, "1 of 2 generated signals do not regenerate: peak"]


def test_a_changed_spec_digest_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    record = root / SYNTHETIC_FOLDER / "peak.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["provenance"]["spec_digest"] = "sha256:" + "0" * 64
    record.write_text(json.dumps(data), encoding="utf-8")
    code, lines = _verify(root, capsys)
    assert code == EXIT_LINEAGE_DIFFERS
    assert "differs peak: provenance.spec_digest does not regenerate" in lines


def test_a_reformatted_record_whose_fields_regenerate_is_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    record = root / SYNTHETIC_FOLDER / "peak.json"
    record.write_text(json.dumps(json.loads(record.read_text(encoding="utf-8")), indent=1))
    code, lines = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert "changed peak: its bytes are not the ones saved" in lines


def test_a_zero_byte_record_is_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    (root / SYNTHETIC_FOLDER / "peak.json").write_bytes(b"")
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root)]) == 65
    assert "peak.json" in capsys.readouterr().err


def test_a_save_whose_line_recorded_no_digest_is_unrecorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    log = root / ".spectrafit" / "operations.jsonl"
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    lines[1] = {**lines[1], "format": 3, "files": [], "user_asked": None}
    log.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [
        "same flat",
        "unrecorded peak: its save recorded no digest",
        "1 of 2 generated signals are not the ones saved: peak",
    ]


def test_named_verify_ignores_unlogged_records_and_a_bad_log_line_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    folder = root / SYNTHETIC_FOLDER
    (folder / "stray.json").write_bytes((folder / "flat.json").read_bytes())
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root), "--names", '["peak"]']) == 0
    assert capsys.readouterr().out.splitlines() == [
        "same peak",
        "1 generated signals regenerate bit for bit",
    ]
    log = root / ".spectrafit" / "operations.jsonl"
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    lines[0] = {**lines[0], "parameters_json": "{}"}
    log.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert run_cli(app, ["verify", "--project", str(root)]) == EXIT_INPUT_CHANGED
    assert capsys.readouterr().out.splitlines()[0] == _invalid_save(1)


def _negative_zero_spec() -> SyntheticSpec:
    return SyntheticSpec(
        axis=AxisGrid(lo=-0.0, hi=1.0, n=7, unit="eV"),
        model=FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=-0.0)),)),
        noise=GaussianNoise(sigma=0.1),
        seed=7,
        value_unit="a.u.",
    )


def _rewrite_with_digest(root: Path, name: str, index: int, data: dict[str, object]) -> None:
    """Write a record's new JSON and log its digest and size on its save line."""
    written = json.dumps(data).encode()
    (root / SYNTHETIC_FOLDER / f"{name}.json").write_bytes(written)
    lines = _log_lines(root)
    digest = "sha256:" + hashlib.sha256(written).hexdigest()
    path = f"{SYNTHETIC_FOLDER}/{name}.json"
    lines[index]["files"] = [{"path": path, "size": len(written), "sha256": digest}]
    _write_log(root, lines)


def test_a_spec_with_a_negative_zero_is_refused_naming_the_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match=r"spec\.axis\.lo is -0\.0"):
        SaveSynthetic(name="zero", spec=_negative_zero_spec())
    arguments = ["report", "save-synthetic", "--project", str(root), "--name=zero"]
    spec = _negative_zero_spec().model_dump_json()
    assert run_cli(app, [*arguments, f"--spec={spec}", "--yes"]) == 64
    assert "spec.axis.lo is -0.0" in capsys.readouterr().err
    assert not (root / SYNTHETIC_FOLDER / "zero.json").exists()


def _sign(value: float) -> float:
    """Give the sign of a float, telling ``-0.0`` from ``0.0``.

    Returns:
        float: 1.0 or -1.0.
    """
    return math.copysign(1.0, value)


@pytest.mark.parametrize("flip_axis", ["spec only", "spec and axis"])
def test_a_flipped_zero_sign_in_the_spec_with_its_logged_digest_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flip_axis: str,
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    data = json.loads((root / SYNTHETIC_FOLDER / "flat.json").read_text(encoding="utf-8"))
    assert (_sign(data["spec"]["axis"]["lo"]), _sign(data["axis"][0])) == (1.0, 1.0)
    negative_lo = AxisGrid(lo=-0.0, hi=1.0, n=7, unit="eV")
    assert _sign(generate(_flat_spec().model_copy(update={"axis": negative_lo})).axis[0]) == 1.0
    data["spec"]["axis"]["lo"] = -0.0
    if flip_axis == "spec and axis":
        data["axis"][0] = -0.0
    _rewrite_with_digest(root, "flat", 0, data)
    code, lines = _verify(root, capsys)
    assert code == EXIT_LINEAGE_DIFFERS
    assert lines[0] == "differs flat: spec is not the one saved"


_NOISE_WITH_ZEROS: Final[tuple[Noise, ...]] = (
    GaussianNoise(sigma=0.5),
    PoissonNoise(scale=2.0),
    HeteroNoise(a=-0.0, b=0.25),
    HeteroNoise(a=0.25, b=-0.0),
    AR1Noise(sigma=0.5, rho=-0.0),
)
"""One noise model of every kind, with ``-0.0`` in every field that can hold zero."""


def _float_leaves(
    node: object, path: tuple[str | int, ...] = ()
) -> list[tuple[tuple[str | int, ...], float]]:
    """List every float leaf of a JSON tree with its path.

    Returns:
        list[tuple[tuple[str | int, ...], float]]: The keys and indices of each float, and it.
    """
    if isinstance(node, dict):
        return [leaf for key, value in node.items() for leaf in _float_leaves(value, (*path, key))]
    if isinstance(node, list):
        return [leaf for i, value in enumerate(node) for leaf in _float_leaves(value, (*path, i))]
    return [(path, node)] if isinstance(node, float) else []


def _float_paths(node: object) -> list[tuple[str | int, ...]]:
    """List the path of every float leaf of a JSON tree.

    Returns:
        list[tuple[str | int, ...]]: The keys and indices that lead to each float.
    """
    return [path for path, _ in _float_leaves(node)]


def _without_negative_zeros(node: object) -> object:
    """Turn every ``-0.0`` leaf of a JSON tree into ``0.0`` and keep every other value.

    Returns:
        object: The tree with the sign of each zero made positive.
    """
    if isinstance(node, dict):
        return {key: _without_negative_zeros(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_without_negative_zeros(value) for value in node]
    if isinstance(node, float) and node == 0.0:
        return 0.0
    return node


def test_every_shipped_scenario_and_gate_spec_can_be_saved() -> None:
    """No shipped spec holds a negative zero, so the save refusal never blocks one."""
    for name in SCENARIO_NAMES:
        for replicate in range(20):
            SaveSynthetic(name="s", spec=scenario_spec(name, replicate=replicate))
    for case in CASES:
        for replicate in range(5):
            SaveSynthetic(name="c", spec=case_spec(case.name, replicate))


def _with_negative_zeros(spec: SyntheticSpec, chosen: list[int]) -> SyntheticSpec:
    """Put ``-0.0`` into each chosen float field of a spec that still validates with it.

    Returns:
        SyntheticSpec: The spec with a negative zero in every chosen field that takes one.
    """
    tree = json.loads(spec.model_dump_json())
    paths = _float_paths(tree)
    for index in chosen:
        path = paths[index % len(paths)]
        trial = json.loads(json.dumps(tree))
        node = trial
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = -0.0
        try:
            SyntheticSpec.model_validate(trial)
        except ValidationError:
            continue
        tree = trial
    return SyntheticSpec.model_validate(tree)


@given(
    case=st.sampled_from(tuple(case.name for case in CASES)),
    noise=st.one_of(st.none(), st.sampled_from(_NOISE_WITH_ZEROS)),
    chosen=st.lists(st.integers(0, 10_000), max_size=12),
    fields=st.sampled_from(["chosen", "every"]),
)
@settings(deadline=None, max_examples=200)
def test_a_negative_zero_in_any_spec_field_is_refused_and_zero_saves_bit_for_bit(
    case: CaseName, noise: Noise | None, chosen: list[int], fields: str
) -> None:
    base = case_spec(case, 0)
    if noise is not None:
        base = base.model_copy(update={"noise": noise})
    paths = _float_paths(json.loads(base.model_dump_json()))
    spec = _with_negative_zeros(base, list(range(len(paths))) if fields == "every" else chosen)
    leaves = _float_leaves(json.loads(spec.model_dump_json()))
    first = next((path for path, value in leaves if value == 0.0 and _sign(value) < 0), None)
    if first is not None:
        shown = ".".join(str(key) for key in ("spec", *first))
        with pytest.raises(ValueError, match=re.escape(f"{shown} is -0.0")):
            SaveSynthetic(name="p", spec=spec)
    positive = SyntheticSpec.model_validate(
        _without_negative_zeros(json.loads(spec.model_dump_json()))
    )
    positive_leaves = _float_leaves(json.loads(positive.model_dump_json()))
    assert positive_leaves == leaves
    assert all(_sign(value) > 0 for _, value in positive_leaves if value == 0.0)
    step = SaveSynthetic(name="p", spec=positive)
    logged = operation_of(step, operation_id=1, origin="human")
    back = SaveSynthetic.model_validate_json(logged.parameters_json)
    assert back.spec.model_dump_json() == positive.model_dump_json()
    try:
        record = generate(positive)
    except SyntheticError:
        return
    assert _generated_difference(record, back.spec) is None


def test_a_log_normal_centre_of_negative_zero_is_not_the_peak_at_zero() -> None:
    base = case_spec("P5", 0)
    tree = json.loads(base.model_dump_json())
    (index,) = [i for i, c in enumerate(tree["model"]["components"]) if c["kind"] == "log_normal"]
    tree["model"]["components"][index]["center"]["value"] = -0.0
    with pytest.raises(SyntheticError, match="not finite"):
        generate(SyntheticSpec.model_validate(tree))
    tree["model"]["components"][index]["center"]["value"] = 0.0
    assert len(generate(SyntheticSpec.model_validate(tree)).values) == base.axis.n


def test_the_gate_cases_hold_every_component_and_noise_kind() -> None:
    components = {
        cls.model_fields["kind"].default for cls in typing.get_args(ComponentModel.__value__)
    }
    seen = {c.kind for case in CASES for c in case_spec(case.name, 0).model.components}
    noises = {noise.kind for noise in _NOISE_WITH_ZEROS}
    assert (components - seen, noises) == (set(), {"gaussian", "poisson", "hetero", "ar1"})


def test_a_missing_record_outranks_one_that_does_not_regenerate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    (root / SYNTHETIC_FOLDER / "flat.json").unlink()
    _tamper(root / SYNTHETIC_FOLDER / "peak.json", 2)
    code, lines = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert lines == [
        "missing flat: saved by save_synthetic and not on disk",
        "differs peak: value 2 of 41 does not regenerate",
        "1 of 2 generated signals are not the ones saved: flat",
        "1 of 2 generated signals do not regenerate: peak",
    ]


def test_a_record_deleted_and_saved_again_checks_against_its_last_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    (root / SYNTHETIC_FOLDER / "flat.json").unlink()
    _save_by_cli(root, "flat", _peak_spec())
    code, lines = _verify(root, capsys)
    assert (code, lines[0]) == (EXIT_VERIFIED, "same flat")


finite_or_zero = st.one_of(st.just(-0.0), st.floats(-1e6, 1e6, allow_nan=False))


@given(c=finite_or_zero, lo=finite_or_zero, seed=st.integers(0, SEED_MAX))
@settings(deadline=None, max_examples=40)
def test_a_logged_save_reads_back_as_the_spec_that_regenerates_its_record(
    c: float, lo: float, seed: int
) -> None:
    spec = SyntheticSpec(
        axis=AxisGrid(lo=lo, hi=lo + 1.0, n=5, unit="eV"),
        model=FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=c)),)),
        noise=GaussianNoise(sigma=0.1),
        seed=seed,
        value_unit="a.u.",
    )
    if (_sign(c) < 0 and c == 0.0) or (_sign(lo) < 0 and lo == 0.0):
        with pytest.raises(ValueError, match=r"is -0\.0"):
            SaveSynthetic(name="p", spec=spec)
        return
    step = SaveSynthetic(name="p", spec=spec)
    (planned,) = step.run().files
    logged = operation_of(step, operation_id=1, origin="human")
    back = SaveSynthetic.model_validate_json(logged.parameters_json)
    assert back.name == "p"
    assert back.spec.model_dump_json() == step.spec.model_dump_json()
    record = SyntheticSignal.model_validate_json(planned.data)
    assert _generated_difference(record, back.spec) is None


NEXT_STEP = (
    "after a release, move the record aside and save it again under its name; if the line "
    "may be altered, keep the record as evidence and compare the log with version control "
    "before saving again"
)


def _log_lines(root: Path) -> list[dict[str, object]]:
    log = root / ".spectrafit" / "operations.jsonl"
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _write_log(root: Path, lines: list[dict[str, object]]) -> None:
    log = root / ".spectrafit" / "operations.jsonl"
    log.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_a_save_line_whose_spec_and_digest_are_rewritten_with_its_record_is_mismatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    forged = _flat_spec().model_copy(update={"seed": 8})
    data = generate(forged).model_dump_json().encode()
    (root / SYNTHETIC_FOLDER / "flat.json").write_bytes(data)
    lines = _log_lines(root)
    step = SaveSynthetic(name="flat", spec=forged)
    lines[0]["parameters_json"] = canonical_json(step.model_dump(mode="json")).decode()
    path = f"{SYNTHETIC_FOLDER}/flat.json"
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    lines[0]["files"] = [{"path": path, "size": len(data), "sha256": digest}]
    _write_log(root, lines)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [
        (
            "mismatched flat: its save line does not hash to its plan_hash; the numerics "
            "epoch changed since it was saved, or the line was altered; " + NEXT_STEP
        ),
        "same peak",
        "1 of 2 generated signals are not the ones saved: flat",
    ]


def test_a_removed_save_line_and_its_record_leave_a_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    (root / SYNTHETIC_FOLDER / "flat.json").unlink()
    _write_log(root, _log_lines(root)[1:])
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [
        "gap operation log: operation 2 is at position 1; compare the log with version control",
        "same peak",
    ]


def test_a_release_with_another_numerics_epoch_names_the_release_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out[0] == (
        "mismatched flat: its save line does not hash to its plan_hash; the numerics epoch "
        "changed since it was saved, or the line was altered; " + NEXT_STEP
    )


def test_a_save_line_whose_parameters_no_longer_dump_the_same_names_a_changed_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    parameters = json.loads(str(lines[0]["parameters_json"]))
    parameters["spec"]["seed"] = 8
    lines[0]["parameters_json"] = json.dumps(parameters, indent=1)
    _write_log(root, lines)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out[0] == (
        "mismatched flat: its save line does not hash to its plan_hash; a parameter or a "
        "default changed since it was saved, or the line was altered; " + NEXT_STEP
    )


def test_following_the_release_hint_verifies_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    assert _verify(root, capsys)[0] == EXIT_INPUT_CHANGED
    (root / SYNTHETIC_FOLDER / "flat.json").rename(tmp_path / "flat-before-release.json")
    _save_by_cli(root, "flat", _flat_spec())
    code, out = _verify(root, capsys)
    assert (code, out) == (
        EXIT_VERIFIED,
        ["same flat", "1 generated signals regenerate bit for bit"],
    )


def test_a_save_line_from_before_a_defaulted_field_still_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The line is whole, so the field it does not know holds its default."""
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    parameters = json.loads(str(lines[0]["parameters_json"]))
    del parameters["spec"]["x_jitter"]
    recorded = canonical_json(parameters).decode()
    lines[0]["parameters_json"] = recorded
    lines[0]["plan_hash"] = recorded_plan_hash("save_synthetic", recorded)
    _write_log(root, lines)
    assert _verify(root, capsys)[0] == 0


def test_a_save_line_from_before_a_defaulted_field_names_a_changed_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    parameters = json.loads(str(lines[0]["parameters_json"]))
    del parameters["spec"]["x_jitter"]
    lines[0]["parameters_json"] = canonical_json(parameters).decode()
    lines[0]["plan_hash"] = "sha256:" + "1" * 64
    _write_log(root, lines)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out[0] == (
        "mismatched flat: its save line does not hash to its plan_hash; a parameter or a "
        "default changed since it was saved, or the line was altered; " + NEXT_STEP
    )


def _log_mismatch(operation_id: int, kind: str) -> str:
    return (
        f"mismatched operation {operation_id}: its {kind} line does not hash to its plan_hash "
        f"under any numerics epoch from 1 to {hashing.NUMERICS_EPOCH}; the line was altered or "
        "a newer release wrote it; compare the log with version control"
    )


@pytest.mark.parametrize("kind", ["simulate", "no_such_step"])
def test_a_save_line_whose_kind_was_edited_is_mismatched_when_its_record_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    lines[0]["kind"] = kind
    _write_log(root, lines)
    (root / SYNTHETIC_FOLDER / "flat.json").unlink()
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [_log_mismatch(1, kind), "same peak"]


def test_an_edited_line_is_reported_when_verify_names_other_signals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    lines[0]["kind"] = "simulate"
    _write_log(root, lines)
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root), "--names", '["peak"]']) == 3
    out = capsys.readouterr().out.splitlines()
    assert out == [_log_mismatch(1, "simulate"), "same peak"]


def test_a_superseded_save_line_still_has_to_hash_to_its_plan_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    (root / SYNTHETIC_FOLDER / "flat.json").unlink()
    _save_by_cli(root, "flat", _flat_spec())
    lines = _log_lines(root)
    parameters = json.loads(str(lines[0]["parameters_json"]))
    parameters["name"] = "peak"
    lines[0]["parameters_json"] = canonical_json(parameters).decode()
    _write_log(root, lines)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out[0] == _log_mismatch(1, "save_synthetic")
    assert out[1:] == ["same flat", "same peak"]


def _uncompared_rewrite(root: Path) -> None:
    """Rewrite a field verify does not compare and log the new bytes' digest and size."""
    record = root / SYNTHETIC_FOLDER / "peak.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["provenance"]["generator_version"] = "0.0.0-rewritten"
    written = json.dumps(data).encode()
    record.write_bytes(written)
    lines = _log_lines(root)
    digest = "sha256:" + hashlib.sha256(written).hexdigest()
    path = f"{SYNTHETIC_FOLDER}/peak.json"
    lines[1]["files"] = [{"path": path, "size": len(written), "sha256": digest}]
    _write_log(root, lines)


def test_the_documented_limit_a_rewritten_uncompared_field_with_its_logged_digest_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    _uncompared_rewrite(root)
    code, out = _verify(root, capsys)
    assert (code, out) == (
        EXIT_VERIFIED,
        ["same flat", "same peak", "2 generated signals regenerate bit for bit"],
    )
    limit = " ".join(str(synthetic_steps.__doc__).split("Limit:")[1].split())
    assert "binds only the kind, the numerics epoch and the parameters of a line" in limit
    assert "every other field of a log line is unbound" in limit
    assert "a record is checked against its logged spec" in limit
    assert "indistinguishable from a fresh project" in limit


def test_an_unlogged_file_that_is_no_signal_is_unknown_and_the_others_are_still_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    folder = root / SYNTHETIC_FOLDER
    (folder / "stray.json").write_text("{}", encoding="utf-8")
    _tamper(folder / "peak.json", 4)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [
        "same flat",
        "differs peak: value 4 of 41 does not regenerate",
        "unknown stray: not saved by save_synthetic, and not a generated signal",
        "1 of 3 generated signals are not the ones saved: stray",
        "1 of 3 generated signals do not regenerate: peak",
    ]


def test_a_duplicated_line_is_named_by_the_position_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    _write_log(root, [lines[0], lines[0], lines[1]])
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [
        "gap operation log: operation 1 is at position 2; compare the log with version control",
        "same flat",
        "same peak",
    ]


def _fit_step() -> Fit:
    model = FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),))
    return Fit(source="sha256:" + "a" * 64, model=model)


def test_a_line_written_under_an_earlier_numerics_epoch_is_no_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    session = open_project(root, policy=PathPolicy.LOCATE)
    session.operations.append(origin="human", step=_fit_step())
    _save_by_cli(root, "flat", _flat_spec())
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert [line for line in out if line.startswith("mismatched operation")] == []
    assert out[0].startswith("mismatched flat: its save line does not hash to its plan_hash")
    (root / SYNTHETIC_FOLDER / "flat.json").rename(tmp_path / "flat-before-release.json")
    _save_by_cli(root, "flat", _flat_spec())
    assert _verify(root, capsys) == (
        EXIT_VERIFIED,
        ["same flat", "1 generated signals regenerate bit for bit"],
    )


def test_an_altered_fit_line_is_mismatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    session = open_project(root, policy=PathPolicy.LOCATE)
    session.operations.append(origin="human", step=_fit_step())
    lines = _log_lines(root)
    lines[0]["parameters_json"] = str(lines[0]["parameters_json"]).replace("a" * 64, "b" * 64)
    _write_log(root, lines)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out[0] == _log_mismatch(1, "fit")


def test_a_named_signal_whose_save_line_lost_its_kind_exits_input_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    lines[0]["kind"] = "simulate"
    _write_log(root, lines)
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root), "--names", '["flat"]']) == 3
    assert capsys.readouterr().out.splitlines() == [
        _log_mismatch(1, "simulate"),
        "missing flat: no save line names it, and the operation log does not check",
        "1 of 1 generated signals are not the ones saved: flat",
    ]


def test_a_mismatched_save_line_of_a_signal_not_named_is_still_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    lines[0]["plan_hash"] = "sha256:" + "1" * 64
    _write_log(root, lines)
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root), "--names", '["peak"]']) == 3
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("mismatched flat: its save line does not hash to its plan_hash")
    assert out[1:] == ["same peak", "1 of 2 generated signals are not the ones saved: flat"]


def _invalid_save(operation_id: int) -> str:
    return (
        f"mismatched operation {operation_id}: its save_synthetic line holds no valid "
        "save_synthetic step; the line was altered or a newer release wrote it; compare the "
        "log with version control"
    )


@pytest.mark.parametrize("plan_hash", ["kept", "recomputed"])
def test_an_invalid_save_line_is_a_log_finding_and_every_other_record_is_still_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    plan_hash: str,
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    lines[0]["parameters_json"] = "{}"
    if plan_hash == "recomputed":
        lines[0]["plan_hash"] = hashing.recorded_plan_hash("save_synthetic", "{}")
    _write_log(root, lines)
    _tamper(root / SYNTHETIC_FOLDER / "peak.json", 5)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [
        _invalid_save(1),
        "unknown flat: not saved by save_synthetic",
        "differs peak: value 5 of 41 does not regenerate",
        "1 of 2 generated signals are not the ones saved: flat",
        "1 of 2 generated signals do not regenerate: peak",
    ]


def test_an_invalid_superseded_save_line_is_a_log_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    (root / SYNTHETIC_FOLDER / "flat.json").unlink()
    _save_by_cli(root, "flat", _flat_spec())
    lines = _log_lines(root)
    lines[0]["parameters_json"] = '{"name":"flat"}'
    lines[0]["plan_hash"] = hashing.recorded_plan_hash("save_synthetic", '{"name":"flat"}')
    _write_log(root, lines)
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [_invalid_save(1), "same flat", "same peak"]


def test_a_named_signal_whose_save_line_was_renamed_without_its_hash_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    parameters = json.loads(str(lines[0]["parameters_json"]))
    parameters["name"] = "other"
    lines[0]["parameters_json"] = canonical_json(parameters).decode()
    _write_log(root, lines)
    capsys.readouterr()
    code = run_cli(app, ["verify", "--project", str(root), "--names", '["flat"]'])
    assert code == EXIT_INPUT_CHANGED
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "missing flat: no save line names it, and the operation log does not check"
    assert out[1].startswith("mismatched other: its save line does not hash to its plan_hash")
    assert out[2] == "2 of 2 generated signals are not the ones saved: flat, other"


def test_a_torn_last_log_line_is_a_log_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    with (root / ".spectrafit" / "operations.jsonl").open("ab") as handle:
        handle.write(b'{"format":4,"operation_id":3,"ori')
    code, out = _verify(root, capsys)
    assert code == EXIT_INPUT_CHANGED
    assert out == [
        (
            "torn operation log: its last line is incomplete and was left out; compare the "
            "log with version control"
        ),
        "same flat",
        "same peak",
    ]


def test_an_invalid_whole_log_line_is_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    log = root / ".spectrafit" / "operations.jsonl"
    log.write_bytes(log.read_bytes() + b'{"not":"an operation"}\n')
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root)]) == 65
    assert "operation log line 3 is not a valid entry" in capsys.readouterr().err


@pytest.mark.parametrize("names", ['["flat"]', '["flat","peak"]'])
def test_a_save_line_renamed_without_its_hash_is_a_finding_for_any_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], names: str
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    lines = _log_lines(root)
    parameters = json.loads(str(lines[0]["parameters_json"]))
    parameters["name"] = "flot"
    lines[0]["parameters_json"] = canonical_json(parameters).decode()
    _write_log(root, lines)
    capsys.readouterr()
    code = run_cli(app, ["verify", "--project", str(root), "--names", names])
    assert code == EXIT_INPUT_CHANGED
    out = capsys.readouterr().out.splitlines()
    assert "missing flat: no save line names it, and the operation log does not check" in out
    assert any(line.startswith("mismatched flot: its save line does not hash") for line in out)


def test_a_wrong_name_after_a_numerics_epoch_change_reports_the_stale_save_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _saved_pair(tmp_path, monkeypatch)
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    assert _verify(root, capsys)[0] == EXIT_INPUT_CHANGED
    capsys.readouterr()
    code = run_cli(app, ["verify", "--project", str(root), "--names", '["nosuch"]'])
    assert code == EXIT_INPUT_CHANGED
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("mismatched flat: its save line does not hash to its plan_hash")
    assert out[1] == "missing nosuch: no save line names it, and the operation log does not check"
    assert out[2].startswith("mismatched peak: its save line does not hash to its plan_hash")


def test_a_record_folder_that_leaves_the_project_is_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    outside = tmp_path / "outside-verification"
    (root / "verification").rename(outside)
    (root / "verification").symlink_to(outside, target_is_directory=True)
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root)]) == 65
    assert "is a symbolic link or leaves the project" in capsys.readouterr().err


def test_a_logged_record_that_is_no_regular_file_is_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    record = root / SYNTHETIC_FOLDER / "flat.json"
    record.unlink()
    record.mkdir()
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root)]) == 65
    assert "flat.json is a link, no regular file" in capsys.readouterr().err


def test_a_logged_record_larger_than_the_limit_is_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, monkeypatch)
    _save_by_cli(root, "flat", _flat_spec())
    size = (root / SYNTHETIC_FOLDER / "flat.json").stat().st_size
    monkeypatch.setattr(synthetic_steps, "MAX_RECORD_BYTES", size - 1)
    capsys.readouterr()
    assert run_cli(app, ["verify", "--project", str(root)]) == 65
    assert f"larger than {size - 1} bytes" in capsys.readouterr().err
    monkeypatch.setattr(synthetic_steps, "MAX_RECORD_BYTES", size)
    assert run_cli(app, ["verify", "--project", str(root)]) == EXIT_VERIFIED
