"""The golden numerics of a branch are held to those of its merge base.

A stored case deleted by hand and re-added by ``poe golden-renew`` with new values at an
unchanged epoch passes `tools.numerics_golden`, which sees the working tree only. These tests
hold `tools.check_golden_base` to refusing it, to allowing a raised epoch and new cases, and to
its exit codes.
"""

import json
import math
from pathlib import Path

import pytest

from tools import check_golden_base as cgb
from tools import numerics_golden as ng

CLASS_A = "class-a"
CLASS_B = "class-b"


def _case(value: float) -> ng.CaseResult:
    return ng.CaseResult(
        values=(ng.encode_float(value),), sigma=None, floats={}, counts={}, labels={}
    )


def _golden(epoch: int, classes: dict[str, dict[str, float]]) -> ng.NumericsGolden:
    return ng.NumericsGolden(
        numerics_epoch=epoch,
        classes={
            name: {case: _case(value) for case, value in cases.items()}
            for name, cases in classes.items()
        },
    )


def _write(path: Path, golden: ng.NumericsGolden) -> Path:
    path.write_bytes(ng.dump_golden(golden))
    return path


def _run(base: ng.NumericsGolden, head: ng.NumericsGolden, tmp_path: Path) -> int:
    base_path = _write(tmp_path / "base.json", base)
    head_path = _write(tmp_path / "head.json", head)
    return cgb.main(["--base", str(base_path), "--head", str(head_path)])


STORED = {CLASS_A: {"one": 1.0, "two": 2.0}}


def _older_format_golden(epoch: int) -> str:
    """Write a golden of an older format.

    Args:
        epoch (int): The ``numerics_epoch`` it holds.

    Returns:
        str: JSON whose case lacks ``labels`` and holds a key the current model forbids.
    """
    case = json.loads(_case(1.0).model_dump_json())
    del case["labels"]
    case["retired_field"] = 7
    return json.dumps({"numerics_epoch": epoch, "classes": {CLASS_A: {"one": case}}})


def _run_raw_base(base_text: str, head: ng.NumericsGolden, tmp_path: Path) -> int:
    base_path = tmp_path / "base.json"
    base_path.write_text(base_text, encoding="ascii")
    head_path = _write(tmp_path / "head.json", head)
    return cgb.main(["--base", str(base_path), "--head", str(head_path)])


def test_a_case_deleted_and_re_added_with_a_new_value_at_the_same_epoch_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    head = _golden(1, {CLASS_A: {"one": 1.0, "two": 2.5}})
    assert _run(_golden(1, STORED), head, tmp_path) == 1
    out = capsys.readouterr().out
    assert f"changed {CLASS_A} two" in out
    assert "1 finding(s)" in out


def test_only_an_added_case_passes(tmp_path: Path) -> None:
    head = _golden(1, {CLASS_A: {"one": 1.0, "two": 2.0, "three": 3.0}})
    assert _run(_golden(1, STORED), head, tmp_path) == 0


def test_a_new_class_passes(tmp_path: Path) -> None:
    head = _golden(1, {**STORED, CLASS_B: {"one": 1.5}})
    assert _run(_golden(1, STORED), head, tmp_path) == 0


def test_a_class_may_move_to_its_new_key_but_not_change_on_the_way(tmp_path: Path) -> None:
    old = "linux-x86_64-numpy2.5.4-openblas"
    new = f"v2-{old}+py3.13.13+cpu-x86_v3+core0.2.0"
    base = _golden(1, {old: {"one": 1.0}})
    assert _run(base, _golden(1, {new: {"one": 1.0}}), tmp_path) == 0
    assert _run(base, _golden(1, {new: {"one": 1.5}}), tmp_path) == 1
    assert _run(base, _golden(1, {new.replace("2.5.4", "2.5.5"): {"one": 1.0}}), tmp_path) == 1


def test_a_raised_epoch_passes_with_changed_values_and_a_dropped_class(tmp_path: Path) -> None:
    base = _golden(1, {**STORED, CLASS_B: {"one": 1.0}})
    head = _golden(2, {CLASS_A: {"one": 9.0}})
    assert _run(base, head, tmp_path) == 0


@pytest.mark.parametrize(
    ("changed", "code"),
    [(1.0, 0), (math.nextafter(1.0, 2.0), 1), (math.nextafter(1.0, 0.0), 1)],
    ids=["same", "one-ulp-up", "one-ulp-down"],
)
def test_one_ulp_of_a_held_case_needs_a_bump(changed: float, code: int, tmp_path: Path) -> None:
    head = _golden(1, {CLASS_A: {"one": changed, "two": 2.0}})
    assert _run(_golden(1, STORED), head, tmp_path) == code


@pytest.mark.parametrize(
    "cases",
    [{"one": 1.0, "two": 2.0}, {"one": 1.0, "two": 2.0, "three": 3.0}],
    ids=["nothing-changed", "only-an-added-case"],
)
def test_a_bump_without_a_changed_held_case_fails(
    cases: dict[str, float], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(_golden(1, STORED), _golden(2, {CLASS_A: cases}), tmp_path) == 1
    out = capsys.readouterr().out
    assert "epoch: head epoch 2 is above base epoch 1, but no held case" in out
    assert "1 finding(s)" in out


@pytest.mark.parametrize(
    "cases",
    [{"one": 1.0, "two": math.nextafter(2.0, 3.0)}, {"one": 1.0}],
    ids=["one-ulp", "a-case-went-away"],
)
def test_a_bump_that_rests_on_one_held_case_passes(cases: dict[str, float], tmp_path: Path) -> None:
    assert _run(_golden(1, STORED), _golden(2, {CLASS_A: cases}), tmp_path) == 0


@pytest.mark.parametrize(
    ("head", "code"),
    [
        ({CLASS_B: {"one": 1.0, "two": 2.0}}, 1),
        ({CLASS_B: {"one": 1.0, "two": 2.0 * (1.0 + 0.5 * ng.RTOL)}}, 1),
        ({CLASS_B: {"one": 1.0, "two": 2.0 * (1.0 + 2.0 * ng.RTOL)}}, 0),
        ({CLASS_A: {"one": 1.0, "two": 2.0}, CLASS_B: {"one": 9.0, "two": 2.0}}, 1),
        ({}, 1),
    ],
    ids=["same", "within-rtol", "beyond-rtol", "the-shared-class-decides", "no-class"],
)
def test_a_bump_renewed_on_another_class_needs_a_change_beyond_the_cross_class_bound(
    head: dict[str, dict[str, float]], code: int, tmp_path: Path
) -> None:
    assert _run(_golden(1, STORED), _golden(2, head), tmp_path) == code


def test_a_missing_base_file_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    head_path = _write(tmp_path / "head.json", _golden(1, STORED))
    assert cgb.main(["--base", str(tmp_path / "absent.json"), "--head", str(head_path)]) == 0
    assert "no base golden" in capsys.readouterr().out


def test_a_stored_class_removed_at_the_same_epoch_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _golden(1, {**STORED, CLASS_B: {"one": 1.0}})
    assert _run(base, _golden(1, STORED), tmp_path) == 1
    assert f"no_class {CLASS_B}" in capsys.readouterr().out


def test_a_stored_case_removed_at_the_same_epoch_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(_golden(1, STORED), _golden(1, {CLASS_A: {"one": 1.0}}), tmp_path) == 1
    assert f"missing_case {CLASS_A} two" in capsys.readouterr().out


def test_a_missing_head_file_fails_closed(tmp_path: Path) -> None:
    base_path = _write(tmp_path / "base.json", _golden(1, STORED))
    assert cgb.main(["--base", str(base_path), "--head", str(tmp_path / "absent.json")]) == 1


def test_a_missing_base_passes_before_the_head_is_looked_at(tmp_path: Path) -> None:
    absent = tmp_path / "absent.json"
    assert cgb.main(["--base", str(absent), "--head", str(absent)]) == 0


def test_a_lowered_epoch_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(_golden(2, STORED), _golden(1, STORED), tmp_path) == 1
    assert "an epoch never goes back" in capsys.readouterr().out


def test_identical_files_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(_golden(3, STORED), _golden(3, STORED), tmp_path) == 0
    assert "may replace" in capsys.readouterr().out


def test_a_head_that_is_not_a_golden_fails(tmp_path: Path) -> None:
    base_path = _write(tmp_path / "base.json", _golden(1, STORED))
    head_path = tmp_path / "head.json"
    head_path.write_text('{"numerics_epoch": 1}', encoding="ascii")
    assert cgb.main(["--base", str(base_path), "--head", str(head_path)]) == 1


@pytest.mark.parametrize(
    "argv",
    [[], ["--base", "a"], ["--head", "b"], ["--base", "a", "--head"], ["--base", "a", "--other"]],
)
def test_a_wrong_argument_is_a_usage_error(argv: list[str]) -> None:
    assert cgb.main(argv) == 2


def test_the_real_golden_may_replace_itself() -> None:
    real = Path(__file__).resolve().parent / "golden" / "numerics" / "prep.json"
    assert cgb.main(["--base", str(real), "--head", str(real)]) == 0


def test_a_raised_epoch_passes_when_the_base_golden_is_in_an_older_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_text = _older_format_golden(1)
    assert _run_raw_base(base_text, _golden(2, STORED), tmp_path) == 0
    assert "may replace" in capsys.readouterr().out


def test_an_older_format_base_at_the_same_epoch_fails_closed_with_a_format_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_text = _older_format_golden(2)
    assert _run_raw_base(base_text, _golden(2, STORED), tmp_path) == 1
    err = capsys.readouterr().err
    assert "older goldens valid" in err
    assert "epoch 2" in err


def test_an_older_format_base_above_the_head_epoch_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_text = _older_format_golden(3)
    assert _run_raw_base(base_text, _golden(2, STORED), tmp_path) == 1
    assert "an epoch never goes back" in capsys.readouterr().err


@pytest.mark.parametrize(
    "base_text",
    [
        "not json",
        "[]",
        "{}",
        '{"classes": {}}',
        '{"numerics_epoch": 0}',
        '{"numerics_epoch": -1}',
        '{"numerics_epoch": "1"}',
        '{"numerics_epoch": 1.0}',
        '{"numerics_epoch": true}',
        '{"numerics_epoch": null}',
    ],
)
def test_a_base_without_a_readable_epoch_fails_closed(
    base_text: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_raw_base(base_text, _golden(5, STORED), tmp_path) == 1
    assert "no readable numerics_epoch" in capsys.readouterr().err


def test_an_older_format_base_with_an_invalid_head_fails(tmp_path: Path) -> None:
    base_path = tmp_path / "base.json"
    base_path.write_text(_older_format_golden(1), encoding="ascii")
    head_path = tmp_path / "head.json"
    head_path.write_text('{"numerics_epoch": 2}', encoding="ascii")
    assert cgb.main(["--base", str(base_path), "--head", str(head_path)]) == 1


def test_an_older_format_base_with_a_missing_head_fails(tmp_path: Path) -> None:
    base_path = tmp_path / "base.json"
    base_path.write_text(_older_format_golden(1), encoding="ascii")
    assert cgb.main(["--base", str(base_path), "--head", str(tmp_path / "absent.json")]) == 1


def test_an_unreadable_base_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_path = tmp_path / "base.json"
    base_path.mkdir()
    head_path = _write(tmp_path / "head.json", _golden(5, STORED))
    assert cgb.main(["--base", str(base_path), "--head", str(head_path)]) == 1
    assert "cannot read the base golden" in capsys.readouterr().err
