"""``numerics_epoch`` is one constant in ``src``; the golden numerics test holds it to the numbers.

A result of a PrepStep that changes beyond its tolerance class without a bump of `NUMERICS_EPOCH`
fails here; once the constant is bumped and the golden renewed (``uv run poe golden-renew``) it
passes. A bump also changes every operation digest by design, so the golden pins of
``tests/test_operation_digest.py`` fail until their preimages and digests are re-pinned at the new
epoch. The golden is ``tests/golden/numerics/prep.json``, the module ``tools/numerics_golden.py``.
Tolerance classes: bit for bit within the stored platform class; across classes every float within
rtol 1e-12 of the larger magnitude, values included (`RTOL`, stricter than a class in units of
sigma). The tests of that logic here cover PrepStep outputs only; `tests/test_platform_class.py`
tests the comparison of chi-square, parameters and optima.
"""

import ast
import json
import math
import re
import struct
import sys
import types
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import ClassVar, Final, override

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, JsonValue
from tests.step_examples import EXAMPLE_NAME, StepExample

from spectrafit.fitting import FitData
from spectrafit.fitting import types as fitting_types
from spectrafit.prep import smooth as smooth_module
from spectrafit.prep.interpolation import Vector
from spectrafit.prep.smooth import Smooth, Smoother
from spectrafit.project import hashing
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps
from tools import numerics_golden as ng

SRC: Final = Path(__file__).resolve().parent.parent / "src"
NAME: Final = "numerics_epoch"
REAL_GOLDEN: Final = Path(__file__).resolve().parent / "golden" / "numerics" / "prep.json"
HERE: Final = ng.platform_class()
OLD_HERE: Final = HERE.removeprefix("v2-").partition("+")[0]
"""The key of this class in the layout without a version."""
ELSEWHERE: Final = "test-unknown-class"
WITH_SIGMA: Final = "smooth_moving_average"
WITHOUT_SIGMA: Final = "smooth_gaussian"
DEGLITCH: Final = "mask_deglitch"
UNEVEN: Final = "fit_lorentzian_uneven_axis"
NEW_CASE: Final = "mask_planted"
KINDS: Final = frozenset(step.kind for step in registered_steps() if step.unit == "prepare")
WITHIN: Final = 0.1 * ng.RTOL  # a relative move inside the cross-class bound
BEYOND: Final = 10.0 * ng.RTOL  # a relative move outside it
REL_IDS: Final = ("within", "beyond")


def _target_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Attribute):
        return [target.attr]
    if isinstance(target, ast.Tuple | ast.List):
        return [name for element in target.elts for name in _target_names(element)]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


def _definitions(tree: ast.AST) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, line = list(node.targets), node.lineno
        elif isinstance(node, ast.AnnAssign | ast.AugAssign):
            targets, line = [node.target], node.lineno
        else:
            continue
        if any(name.lower() == NAME for target in targets for name in _target_names(target)):
            lines.append(line)
    return sorted(lines)


def test_the_scan_finds_a_planted_definition() -> None:
    planted = ast.parse(
        "class A:\n    numerics_epoch: int\n"
        "def f():\n    NUMERICS_EPOCH = 2\n"
        "x.Numerics_Epoch = 3\n"
        "a, (b, numerics_epoch) = 1, (2, 3)\n"
        "other = 4\n"
    )
    assert _definitions(planted) == [2, 4, 5, 6]


def test_numerics_epoch_is_defined_exactly_once_in_src() -> None:
    found = [
        f"{path.relative_to(SRC)}:{line}"
        for path in sorted(SRC.rglob("*.py"))
        for line in _definitions(ast.parse(path.read_text(encoding="utf-8"), str(path)))
    ]
    assert len(found) == 1, found
    assert found[0].startswith("spectrafit/project/hashing.py:"), found


# ---------------------------------------------------------------- helpers


@pytest.fixture(scope="module")
def results() -> dict[str, ng.CaseResult]:
    return ng.compute_results()


def _golden(results: dict[str, ng.CaseResult], *classes: str) -> ng.NumericsGolden:
    return ng.NumericsGolden(
        numerics_epoch=hashing.NUMERICS_EPOCH, classes=dict.fromkeys(classes or (HERE,), results)
    )


def _with_case(
    results: dict[str, ng.CaseResult], name: str, case: ng.CaseResult
) -> dict[str, ng.CaseResult]:
    return {**results, name: case}


def _relative_value(
    results: dict[str, ng.CaseResult], name: str, index: int, rel: float
) -> dict[str, ng.CaseResult]:
    case = results[name]
    moved = ng.decode_float(case.values[index]) * (1.0 + rel)
    values = (*case.values[:index], ng.encode_float(moved), *case.values[index + 1 :])
    return _with_case(results, name, case.model_copy(update={"values": values}))


def _relative_float(
    results: dict[str, ng.CaseResult], name: str, key: str, rel: float
) -> dict[str, ng.CaseResult]:
    case = results[name]
    numbers = tuple(ng.encode_float(ng.decode_float(x) * (1.0 + rel)) for x in case.floats[key])
    floats = {**case.floats, key: numbers}
    return _with_case(results, name, case.model_copy(update={"floats": floats}))


def _flipped_mask(results: dict[str, ng.CaseResult], name: str) -> dict[str, ng.CaseResult]:
    case = results[name]
    masked = case.counts["masked"]
    assert masked
    counts = {**case.counts, "masked": masked[1:]}
    return _with_case(results, name, case.model_copy(update={"counts": counts}))


def _kinds(findings: list[ng.Finding]) -> set[str]:
    return {finding.kind for finding in findings}


# ---------------------------------------------------------------- the real golden


def test_the_real_golden_matches_this_platform(results: dict[str, ng.CaseResult]) -> None:
    golden = ng.load_golden(REAL_GOLDEN)
    assert golden is not None
    assert ng.check(results, golden, hashing.NUMERICS_EPOCH, HERE) == []


def test_the_real_golden_passes_the_comparator_path_under_a_foreign_class(
    results: dict[str, ng.CaseResult],
) -> None:
    golden = ng.load_golden(REAL_GOLDEN)
    assert golden is not None
    assert ELSEWHERE not in golden.classes
    assert ng.check(results, golden, hashing.NUMERICS_EPOCH, ELSEWHERE) == []


def test_the_real_golden_is_at_the_current_epoch_and_covers_every_runnable_kind() -> None:
    golden = ng.load_golden(REAL_GOLDEN)
    assert golden is not None
    assert golden.numerics_epoch == hashing.NUMERICS_EPOCH
    assert golden.classes
    fits = {"fit_lorentzian", "fit_lorentzian_width_at_bound", UNEVEN}
    for cases in golden.classes.values():
        assert fits <= set(cases)
        prep = set(cases) - fits
        covered = {max(filter(name.startswith, KINDS), key=len, default=name) for name in prep}
        assert covered == KINDS
    smoothers = {name for name in ng.compute_results() if name.startswith("smooth_")}
    assert smoothers == {
        "smooth_moving_average",
        "smooth_savitzky_golay",
        "smooth_gaussian",
        "smooth_short_run_mask",
    }


def test_the_held_case_on_an_uneven_axis_shows_the_step_the_width_bound_counts_in(
    results: dict[str, ng.CaseResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plant is another rule: a tenth of the median step, here a half width of 0.2.

    The line of half width 0.1 is then held at that bound, and this case alone changes.
    """

    def median_step(data: FitData) -> float:
        return median(right - left for left, right in pairwise(data.x))

    width = ng.decode_float(results[UNEVEN].values[2])
    assert width == pytest.approx(0.1, rel=0.05)
    golden = _golden(results)
    monkeypatch.setattr(fitting_types, "_grid_step", median_step)
    planted = ng.compute_results()
    assert ng.decode_float(planted[UNEVEN].values[2]) == 0.2
    findings = ng.check(planted, golden, hashing.NUMERICS_EPOCH, HERE)
    assert {finding.case for finding in findings} == {UNEVEN}


class _PlantedFilter(Smooth):
    """A new filter that is the moving average under another kind."""

    kind: ClassVar[str] = "planted_filter"


class _PlantedView(Step):
    """A prepare step that gives back itself, no prepared signal."""

    unit: ClassVar[Unit] = "prepare"
    kind: ClassVar[str] = "planted_filter"
    summary: ClassVar[str] = "Prepare nothing."
    output_model: ClassVar[type[BaseModel]] = Step

    source: str
    method: dict[str, str | int]

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        return self


def _plant(monkeypatch: pytest.MonkeyPatch, step: type[Step]) -> None:
    """Register a step as ``planted_filter`` with a test module that holds its example.

    Args:
        monkeypatch (pytest.MonkeyPatch): Takes both away again.
        step (type[Step]): The step.
    """
    steps = {known.kind: known for known in registered_steps()}
    monkeypatch.setattr("spectrafit.steps._REGISTRY", {**steps, "planted_filter": step})
    module = types.ModuleType("tests.test_prep_planted_filter")
    call: dict[str, JsonValue] = {
        "source": "@a",
        "method": {"method": "moving_average", "window": 5},
    }
    setattr(module, EXAMPLE_NAME, StepExample(step=call))
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_a_new_kind_gets_the_case_of_its_example(
    results: dict[str, ng.CaseResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ng.new_kind_cases(results) == {}
    _plant(monkeypatch, _PlantedFilter)
    made = ng.new_kind_cases(results)
    written = results["smooth_moving_average"]
    assert set(made) == {"planted_filter"}
    assert made["planted_filter"].values == written.values
    assert made["planted_filter"].sigma == written.sigma
    assert ng.new_kind_cases({**results, "planted_filter_wide": written}) == {}


def test_a_new_kind_that_prepares_nothing_is_refused(
    results: dict[str, ng.CaseResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    _plant(monkeypatch, _PlantedView)
    with pytest.raises(TypeError, match="_PlantedView holds no prepared signal"):
        ng.new_kind_cases(results)


def test_the_real_golden_file_is_written_as_dump_golden_writes_it() -> None:
    golden = ng.load_golden(REAL_GOLDEN)
    assert golden is not None
    assert REAL_GOLDEN.read_bytes() == ng.dump_golden(golden)


def test_the_cases_run_the_prep_code_and_vary(results: dict[str, ng.CaseResult]) -> None:
    deglitch = results[DEGLITCH]
    assert deglitch.counts["masked"] == (5, 12, 50)
    assert dict(zip(deglitch.labels["by_method"], deglitch.counts["by_method"], strict=True)) == {
        "nonfinite": 1,
        "median_deglitch": 2,
    }
    assert ng.decode_float(deglitch.floats["noise_floor"][0]) > 0.0
    assert results["merge_identical"].labels["warnings"] == ("BIRGE_HIGH",)
    assert (
        results["merge_union"].counts["n_contrib_min"]
        != results["merge_union"].counts["n_contrib_max"]
    )
    assert results[WITHOUT_SIGMA].sigma is None
    assert results[WITH_SIGMA].sigma is not None
    assert results["smooth_savitzky_golay"].counts["n_segments"] == (2,)
    assert results["mask_ranges_outside"].counts["masked"] == (*range(16), *range(41, 64))
    short_run = results["smooth_short_run_mask"].counts
    assert short_run["short_runs"] == (31, 34)
    assert short_run["masked"] == (30, 31, 32, 33, 34)
    equal, inverse = results["merge_equal"], results["merge_identical"]
    assert equal.values != inverse.values
    assert equal.floats["birge"] == inverse.floats["birge"]
    assert results["merge_union_step"].floats["axis"] != results["merge_union"].floats["axis"]
    assert results["merge_union_step"].counts["identical_grids"] == (0,)
    explicit_axis = results["merge_uniform_axis"]
    assert ng.decode_float(explicit_axis.floats["axis"][0]) == 7100.17
    assert explicit_axis.floats["axis"] != results["merge_union"].floats["axis"]
    assert explicit_axis.floats["axis"] != results["merge_union_step"].floats["axis"]
    assert explicit_axis.counts["identical_grids"] == (0,)
    ratio = results["combine_ratio_floor"]
    assert ratio.counts["n_masked"] == ratio.counts["n_below_floor"] == (40,)
    assert ratio.labels["covariance_note"] == ("independent_assumed",)
    assert results["combine_difference"].counts["n_masked"] == (0,)
    assert results["combine_difference"].counts["sigma_correlated"] == (1,)
    assert results["combine_sum_scaled"].counts["sigma_correlated"] == (0,)
    short_run = results["derivative_central_short_run"]
    assert short_run.counts["short_runs"] == (31, 33)
    assert short_run.counts["n_segments"] == (2,)
    assert results["derivative_savitzky_golay"].counts["stencil_points"] == (9,)
    assert results["derivative_central_nonuniform"].counts["sigma_correlated"] == (1,)
    for name in ("running_median", "tukey_3rs3r", "robust_whittaker"):
        option = results[f"despike_{name}"]
        assert option.counts["masked"] == (12, 50)
        assert option.counts["n_warnings"] == (1,)
    assert results["despike_hampel"].counts["masked"] == (5, 12, 50)
    assert results["despike_hampel"].counts["n_already_masked"] == (1,)
    assert results["despike_hampel"].counts["n_warnings"] == (0,)


def test_compute_results_is_deterministic_in_process(results: dict[str, ng.CaseResult]) -> None:
    assert ng.compute_results() == results


# ---------------------------------------------------------------- planted changes (meta-test)


def _taps_scaled(factor: float) -> Callable[[Smoother], tuple[Vector, Vector]]:
    original = smooth_module._taps  # noqa: SLF001  # the plant replaces the private kernel builder

    def planted(method: Smoother) -> tuple[Vector, Vector]:
        kernel, edge = original(method)
        return kernel * factor, edge * factor

    return planted


def test_a_planted_change_in_the_smoother_fails_without_a_bump(
    results: dict[str, ng.CaseResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    golden = _golden(results)
    monkeypatch.setattr(smooth_module, "_taps", _taps_scaled(1.0 + 1e-6))
    planted = ng.compute_results()
    findings = ng.check(planted, golden, hashing.NUMERICS_EPOCH, HERE)
    assert _kinds(findings) == {"changed"}
    assert {finding.case for finding in findings} >= {WITH_SIGMA, WITHOUT_SIGMA}
    # CI compares across classes: there too the smoothed values themselves are named
    across = ng.check(planted, golden, hashing.NUMERICS_EPOCH, ELSEWHERE)
    assert _kinds(across) == {"changed"}
    assert {(f.case, f.field) for f in across} >= {
        (WITH_SIGMA, "values"),
        (WITHOUT_SIGMA, "values"),
    }
    with pytest.raises(ng.RenewRefusedError):
        ng.renew(planted, golden, hashing.NUMERICS_EPOCH, HERE)


def test_the_full_cycle_plant_refuse_bump_renew_pass(
    tmp_path: Path, results: dict[str, ng.CaseResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "prep.json"
    argv = ["--golden", str(path)]
    assert ng.main([*argv, "--renew"]) == 0
    first = path.read_bytes()
    assert ng.main(argv) == 0
    assert ng.main([*argv, "--renew"]) == 0  # nothing changed: the same bytes
    assert path.read_bytes() == first

    monkeypatch.setattr(smooth_module, "_taps", _taps_scaled(1.0 + 1e-6))
    assert ng.main(argv) == 1
    assert ng.main([*argv, "--renew"]) == 1  # refused: no bump
    assert path.read_bytes() == first

    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    assert ng.main(argv) == 1  # the golden is behind the constant: renew required
    assert ng.main([*argv, "--renew"]) == 0
    assert ng.main(argv) == 0
    renewed = ng.load_golden(path)
    assert renewed is not None
    assert renewed.numerics_epoch == hashing.NUMERICS_EPOCH
    assert set(renewed.classes) == {HERE}
    assert renewed.classes[HERE] != results


def test_a_renewal_after_a_bump_writes_the_report_of_every_number_it_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "prep.json"
    argv = ["--golden", str(path), "--renew"]
    assert ng.main(argv) == 0
    old = ng.load_golden(path)
    assert old is not None
    epoch = hashing.NUMERICS_EPOCH + 1
    report = tmp_path / f"prep-epoch-{epoch}.diff.json"
    assert not report.exists()
    monkeypatch.setattr(smooth_module, "_taps", _taps_scaled(1.0 + 1e-6))
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", epoch)
    capsys.readouterr()
    assert ng.main(argv) == 0
    assert f"numerics_epoch {epoch - 1} to {epoch}" in capsys.readouterr().out
    new = ng.load_golden(path)
    assert new is not None
    diff = ng.GoldenDiff.model_validate_json(report.read_bytes())
    assert (diff.from_epoch, diff.to_epoch, diff.same_class) == (epoch - 1, epoch, True)
    differ = {name for name, case in old.classes[HERE].items() if new.classes[HERE][name] != case}
    assert {field.case for field in diff.fields} == differ
    assert WITH_SIGMA in differ
    assert set(diff.unchanged) == set(old.classes[HERE]) - differ
    assert (diff.added, diff.removed) == ((), ())
    (values,) = (f for f in diff.fields if (f.case, f.field) == (WITH_SIGMA, "values"))
    was = [ng.decode_float(x) for x in old.classes[HERE][WITH_SIGMA].values]
    now = [ng.decode_float(x) for x in new.classes[HERE][WITH_SIGMA].values]
    sizes = [abs(a - b) / max(abs(a), abs(b)) for a, b in zip(was, now, strict=True)]
    assert values.changed == sum(size > 0.0 for size in sizes)
    assert values.points == len(was)
    assert values.largest_relative == pytest.approx(max(sizes), rel=1e-9)
    assert (float(values.before), float(values.after)) in set(zip(was, now, strict=True))


def test_the_report_of_a_bump_that_moved_nothing_says_the_gate_refuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--golden", str(tmp_path / "prep.json"), "--renew"]
    assert ng.main(argv) == 0
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    assert ng.main(argv) == 0
    assert "tools.check_golden_base refuses this bump" in capsys.readouterr().out
    (report,) = tmp_path.glob("*.diff.json")
    diff = ng.GoldenDiff.model_validate_json(report.read_bytes())
    assert not diff.moved
    assert len(diff.unchanged) == len(ng.compute_results())


def _one_case(**changes: object) -> ng.CaseResult:
    base = {
        "values": ("0x1.0000000000000p+0", "0x1.0000000000000p+1"),
        "sigma": None,
        "floats": {"axis": ("nan",)},
        "counts": {"masked": (1, 2)},
        "labels": {"message": ("a",)},
    }
    return ng.CaseResult.model_validate(base | changes)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {"values": ("0x1.0000000000000p+0", "0x1.0000000000000p+2")},
            ("values", 2, 1, 0.5, "2.0", "4.0"),
        ),
        ({"values": ("0x1.0000000000000p+0",)}, ("values", 2, 2, None, "1.0", "1.0")),
        ({"floats": {"axis": ("0x1.0000000000000p+0",)}}, ("axis", 1, 1, None, "nan", "1.0")),
        ({"floats": {}}, ("axis", 1, 1, None, "nan", "absent")),
        ({"counts": {"masked": (1, 3)}}, ("counts.masked", 2, 1, None, "2", "3")),
        ({"labels": {"message": ("b",)}}, ("labels.message", 1, 1, None, "a", "b")),
        (
            {"counts": {"masked": (1, 2), "new": ()}},
            ("counts.new", 0, 1, None, "absent", "absent"),
        ),
    ],
    ids=["value", "length", "nan", "key-gone", "count", "label", "empty-key-new"],
)
def test_the_report_names_what_one_field_did(
    changes: dict[str, object], expected: tuple[str, int, int, float | None, str, str]
) -> None:
    old = ng.NumericsGolden(numerics_epoch=1, classes={HERE: {"c": _one_case()}})
    new = ng.NumericsGolden(numerics_epoch=2, classes={HERE: {"c": _one_case(**changes)}})
    (found,) = ng.diff_goldens(old, new, HERE).fields
    assert (
        found.field,
        found.points,
        found.changed,
        found.largest_relative,
        found.before,
        found.after,
    ) == expected


def test_a_golden_behind_the_constant_fails_even_with_equal_numbers(
    results: dict[str, ng.CaseResult],
) -> None:
    golden = _golden(results)
    findings = ng.check(results, golden, hashing.NUMERICS_EPOCH + 1, HERE)
    assert [finding.kind for finding in findings] == ["epoch"]
    assert "renew" in findings[0].detail
    assert "re-pin" in findings[0].detail
    assert ng.DIGEST_GOLDENS in findings[0].detail


def test_a_golden_ahead_of_the_constant_fails_and_renew_refuses_to_go_back(
    results: dict[str, ng.CaseResult],
) -> None:
    golden = _golden(results)
    findings = ng.check(results, golden, hashing.NUMERICS_EPOCH - 1, HERE)
    assert _kinds(findings) == {"epoch"}
    assert f"restore NUMERICS_EPOCH to {hashing.NUMERICS_EPOCH}" in findings[0].detail
    assert "renew" not in findings[0].detail
    with pytest.raises(ng.RenewRefusedError, match="lower") as refused:
        ng.renew(results, golden, hashing.NUMERICS_EPOCH - 1, HERE)
    assert f"restore NUMERICS_EPOCH to {hashing.NUMERICS_EPOCH}" in str(refused.value)
    assert "re-pin" not in str(refused.value)


# ---------------------------------------------------------------- tolerance classes


def test_a_relative_change_of_one_value_fails_bitwise_in_the_same_class(
    results: dict[str, ng.CaseResult],
) -> None:
    planted = _relative_value(results, WITH_SIGMA, 10, 1e-6)
    findings = ng.check(planted, _golden(results), hashing.NUMERICS_EPOCH, HERE)
    assert [(f.kind, f.case, f.field) for f in findings] == [("changed", WITH_SIGMA, "values")]


def test_a_flipped_mask_point_fails_in_both_classes(results: dict[str, ng.CaseResult]) -> None:
    planted = _flipped_mask(results, DEGLITCH)
    golden = _golden(results)
    for where in (HERE, ELSEWHERE):
        findings = ng.check(planted, golden, hashing.NUMERICS_EPOCH, where)
        assert [(f.kind, f.case, f.field) for f in findings] == [("changed", DEGLITCH, "masked")]


def test_a_change_within_rtol_passes_across_classes_but_not_bitwise(
    results: dict[str, ng.CaseResult],
) -> None:
    planted = _relative_value(results, WITH_SIGMA, 10, WITHIN)
    assert planted != results  # the move is not lost to rounding
    golden = _golden(results)
    assert ng.check(planted, golden, hashing.NUMERICS_EPOCH, ELSEWHERE) == []
    findings = ng.check(planted, golden, hashing.NUMERICS_EPOCH, HERE)
    assert [(f.kind, f.case, f.field) for f in findings] == [("changed", WITH_SIGMA, "values")]


def test_a_change_beyond_rtol_fails_across_classes(
    results: dict[str, ng.CaseResult],
) -> None:
    planted = _relative_value(results, WITH_SIGMA, 10, BEYOND)
    findings = ng.check(planted, _golden(results), hashing.NUMERICS_EPOCH, ELSEWHERE)
    assert [(f.kind, f.case, f.field) for f in findings] == [("changed", WITH_SIGMA, "values")]
    assert "rtol 1e-12" in findings[0].detail
    assert ELSEWHERE not in findings[0].detail
    assert findings[0].platform_class == HERE


@pytest.mark.parametrize(("rel", "passes"), [(WITHIN, True), (BEYOND, False)], ids=REL_IDS)
@pytest.mark.parametrize("name", [WITH_SIGMA, WITHOUT_SIGMA])
def test_values_with_or_without_sigma_compare_by_rtol_across_classes(
    results: dict[str, ng.CaseResult], name: str, rel: float, *, passes: bool
) -> None:
    planted = _relative_value(results, name, 10, rel)
    findings = ng.check(planted, _golden(results), hashing.NUMERICS_EPOCH, ELSEWHERE)
    assert (findings == []) is passes


@pytest.mark.parametrize(("rel", "passes"), [(WITHIN, True), (BEYOND, False)], ids=REL_IDS)
def test_report_numbers_compare_by_rtol_across_classes(
    results: dict[str, ng.CaseResult], rel: float, *, passes: bool
) -> None:
    planted = _relative_float(results, DEGLITCH, "noise_floor", rel)
    findings = ng.check(planted, _golden(results), hashing.NUMERICS_EPOCH, ELSEWHERE)
    assert (findings == []) is passes


def test_across_classes_every_stored_class_is_compared(
    results: dict[str, ng.CaseResult],
) -> None:
    other = _relative_value(results, WITH_SIGMA, 3, BEYOND)
    golden = ng.NumericsGolden(
        numerics_epoch=hashing.NUMERICS_EPOCH, classes={"class-a": results, "class-b": other}
    )
    findings = ng.check(results, golden, hashing.NUMERICS_EPOCH, ELSEWHERE)
    assert [(f.platform_class, f.case, f.field) for f in findings] == [
        ("class-b", WITH_SIGMA, "values")
    ]


def test_a_class_stored_under_its_old_key_is_still_compared_bit_for_bit(
    results: dict[str, ng.CaseResult], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = _golden(results, OLD_HERE)
    assert ng.check(results, golden, hashing.NUMERICS_EPOCH, HERE) == []
    planted = _relative_value(results, WITH_SIGMA, 10, WITHIN)
    findings = ng.check(planted, golden, hashing.NUMERICS_EPOCH, HERE)
    assert [(f.kind, f.platform_class, f.case, f.field) for f in findings] == [
        ("changed", OLD_HERE, WITH_SIGMA, "values")
    ]
    path = tmp_path / "golden.json"
    path.write_bytes(ng.dump_golden(golden))
    assert ng.main(["--golden", str(path)]) == 0
    out = capsys.readouterr().out
    assert "bit for bit" in out
    assert "worst |a - b|" not in out


def test_renew_moves_a_class_from_its_old_key_to_the_new_one(
    results: dict[str, ng.CaseResult],
) -> None:
    golden = _golden(results, OLD_HERE, "class-a")
    renewed = ng.renew(results, golden, hashing.NUMERICS_EPOCH, HERE)
    assert set(renewed.classes) == {HERE, "class-a"}
    planted = _relative_value(results, WITH_SIGMA, 10, WITHIN)
    with pytest.raises(ng.RenewRefusedError):
        ng.renew(planted, golden, hashing.NUMERICS_EPOCH, HERE)


def test_a_missing_and_an_extra_case_are_findings(results: dict[str, ng.CaseResult]) -> None:
    fewer = {name: case for name, case in results.items() if name != DEGLITCH}
    more = {**results, "planted_case": results[DEGLITCH]}
    golden = _golden(results)
    for where in (HERE, ELSEWHERE):
        assert _kinds(ng.check(fewer, golden, hashing.NUMERICS_EPOCH, where)) == {"missing_case"}
        assert _kinds(ng.check(more, golden, hashing.NUMERICS_EPOCH, where)) == {"extra_case"}


def test_a_changed_length_a_dropped_sigma_or_a_new_key_is_a_shape_finding(
    results: dict[str, ng.CaseResult],
) -> None:
    case = results[WITH_SIGMA]
    golden = _golden(results)
    shorter = case.model_copy(update={"values": case.values[:-1]})
    no_sigma = case.model_copy(update={"sigma": None})
    new_key = case.model_copy(update={"counts": {**case.counts, "planted": (1,)}})
    long_floats = case.model_copy(
        update={"floats": {**case.floats, "axis": case.floats["axis"][:3]}}
    )
    for changed in (shorter, no_sigma, new_key, long_floats):
        for where in (HERE, ELSEWHERE):
            findings = ng.check(
                _with_case(results, WITH_SIGMA, changed), golden, hashing.NUMERICS_EPOCH, where
            )
            assert _kinds(findings) == {"shape"}, (changed, where)


def test_a_nan_against_a_number_and_a_changed_label_fail_across_classes(
    results: dict[str, ng.CaseResult],
) -> None:
    case = results[WITH_SIGMA]
    nan_at_ten = (*case.values[:10], ng.encode_float(math.nan), *case.values[11:])
    planted = _with_case(results, WITH_SIGMA, case.model_copy(update={"values": nan_at_ten}))
    golden = _golden(results)
    assert _kinds(ng.check(planted, golden, hashing.NUMERICS_EPOCH, ELSEWHERE)) == {"changed"}
    assert _kinds(ng.check(results, _golden(planted), hashing.NUMERICS_EPOCH, ELSEWHERE)) == {
        "changed"
    }
    assert ng.check(planted, _golden(planted), hashing.NUMERICS_EPOCH, ELSEWHERE) == []
    merge = results["merge_identical"]
    relabelled = merge.model_copy(update={"labels": {"warnings": ("N_CONTRIB_VARIES",)}})
    findings = ng.check(
        _with_case(results, "merge_identical", relabelled),
        golden,
        hashing.NUMERICS_EPOCH,
        ELSEWHERE,
    )
    assert [(f.kind, f.field) for f in findings] == [("changed", "warnings")]


def test_an_infinity_against_a_number_fails_across_classes(
    results: dict[str, ng.CaseResult],
) -> None:
    case = results["shift_t0"]
    axis = (ng.encode_float(math.inf), *case.floats["axis"][1:])
    planted = case.model_copy(update={"floats": {**case.floats, "axis": axis}})
    findings = ng.check(
        _with_case(results, "shift_t0", planted),
        _golden(results),
        hashing.NUMERICS_EPOCH,
        ELSEWHERE,
    )
    assert [(f.kind, f.field) for f in findings] == [("changed", "axis")]
    assert "inf" in findings[0].detail


def test_a_golden_without_a_class_is_a_finding(results: dict[str, ng.CaseResult]) -> None:
    empty = ng.NumericsGolden(numerics_epoch=hashing.NUMERICS_EPOCH, classes={})
    assert _kinds(ng.check(results, empty, hashing.NUMERICS_EPOCH, HERE)) == {"no_class"}


# ---------------------------------------------------------------- renew


def test_renew_starts_a_golden_from_nothing(results: dict[str, ng.CaseResult]) -> None:
    golden = ng.renew(results, None, 3, HERE)
    assert golden == ng.NumericsGolden(numerics_epoch=3, classes={HERE: results})


def test_renew_without_a_bump_adds_a_new_class_within_the_cross_class_bound(
    results: dict[str, ng.CaseResult],
) -> None:
    near = _relative_value(results, WITH_SIGMA, 10, WITHIN)
    golden = ng.renew(near, _golden(results), hashing.NUMERICS_EPOCH, ELSEWHERE)
    assert golden.classes == {HERE: results, ELSEWHERE: near}
    far = _relative_value(results, WITH_SIGMA, 10, BEYOND)
    with pytest.raises(ng.RenewRefusedError) as refused:
        ng.renew(far, _golden(results), hashing.NUMERICS_EPOCH, ELSEWHERE)
    assert [f.field for f in refused.value.findings] == ["values"]


def test_a_refused_renewal_names_the_epoch_bump_and_the_digest_re_pin(
    results: dict[str, ng.CaseResult],
) -> None:
    far = _relative_value(results, WITH_SIGMA, 10, BEYOND)
    with pytest.raises(ng.RenewRefusedError) as refused:
        ng.renew(far, _golden(results), hashing.NUMERICS_EPOCH, HERE)
    step = refused.value.next_step
    assert "bump NUMERICS_EPOCH" in step
    assert ng.RENEW_COMMAND in step
    assert "re-pin" in step
    assert "tests/test_operation_digest.py" in step


def test_only_a_renewal_after_a_bump_asks_to_re_pin_the_digest_goldens(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = ["--golden", str(tmp_path / "prep.json"), "--renew"]
    assert ng.main(argv) == 0
    first = capsys.readouterr().out
    assert ng.main(argv) == 0
    same = capsys.readouterr().out
    assert "re-pin" not in first + same
    assert ng.DIGEST_GOLDENS not in first + same
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    assert ng.main(argv) == 0
    bumped = capsys.readouterr().out
    assert f"written at numerics_epoch {hashing.NUMERICS_EPOCH}" in bumped
    assert "re-pin" in bumped
    assert ng.DIGEST_GOLDENS in bumped


def test_a_new_class_written_at_the_same_epoch_asks_for_no_re_pin(
    tmp_path: Path, results: dict[str, ng.CaseResult], capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "prep.json"
    path.write_bytes(ng.dump_golden(_golden(results, "class-a")))
    assert ng.main(["--golden", str(path), "--renew"]) == 0
    out = capsys.readouterr().out
    assert f"written at numerics_epoch {hashing.NUMERICS_EPOCH} for {HERE}" in out
    assert "re-pin" not in out
    assert ng.DIGEST_GOLDENS not in out


def _plus_new_case(results: dict[str, ng.CaseResult]) -> dict[str, ng.CaseResult]:
    return {**results, NEW_CASE: results[DEGLITCH]}


def _beyond_in_new_case(more: dict[str, ng.CaseResult]) -> dict[str, ng.CaseResult]:
    return _relative_float(more, NEW_CASE, "noise_floor", BEYOND)


def test_renew_at_the_same_epoch_adds_a_new_case_that_check_then_accepts_everywhere(
    results: dict[str, ng.CaseResult],
) -> None:
    more = _plus_new_case(results)
    renewed = ng.renew(more, _golden(results), hashing.NUMERICS_EPOCH, HERE)
    assert renewed == ng.NumericsGolden(numerics_epoch=hashing.NUMERICS_EPOCH, classes={HERE: more})
    for where in (HERE, ELSEWHERE):
        assert ng.check(more, renewed, hashing.NUMERICS_EPOCH, where) == []
        findings = ng.check(_beyond_in_new_case(more), renewed, hashing.NUMERICS_EPOCH, where)
        assert [(f.kind, f.platform_class, f.case, f.field) for f in findings] == [
            ("changed", HERE, NEW_CASE, "noise_floor")
        ]


def test_a_case_in_no_stored_class_is_one_extra_case_finding(
    results: dict[str, ng.CaseResult],
) -> None:
    golden = _golden(results, "class-a", "class-b")
    for where in ("class-a", ELSEWHERE):
        findings = ng.check(_plus_new_case(results), golden, hashing.NUMERICS_EPOCH, where)
        assert [(f.kind, f.platform_class, f.case) for f in findings] == [
            ("extra_case", None, NEW_CASE)
        ]
        assert ng.RENEW_COMMAND in findings[0].detail


@pytest.mark.parametrize(
    "where", ["class-a", "class-b", ELSEWHERE], ids=["holder", "lacker", "foreign"]
)
def test_a_case_added_to_one_of_two_classes_is_compared_with_that_class_from_every_class(
    results: dict[str, ng.CaseResult], where: str
) -> None:
    more = _plus_new_case(results)
    golden = ng.renew(
        more, _golden(results, "class-a", "class-b"), hashing.NUMERICS_EPOCH, "class-a"
    )
    assert golden.classes == {"class-a": more, "class-b": results}
    assert ng.check(more, golden, hashing.NUMERICS_EPOCH, where) == []
    findings = ng.check(_beyond_in_new_case(more), golden, hashing.NUMERICS_EPOCH, where)
    assert [(f.kind, f.platform_class, f.case, f.field) for f in findings] == [
        ("changed", "class-a", NEW_CASE, "noise_floor")
    ]


def test_renew_on_the_class_that_lacks_a_case_adds_it_there(
    results: dict[str, ng.CaseResult],
) -> None:
    more = _plus_new_case(results)
    golden = ng.NumericsGolden(
        numerics_epoch=hashing.NUMERICS_EPOCH, classes={"class-a": more, "class-b": results}
    )
    renewed = ng.renew(more, golden, hashing.NUMERICS_EPOCH, "class-b")
    assert renewed.classes == {"class-a": more, "class-b": more}


def test_a_case_removed_from_the_results_is_missing_against_every_class_that_has_it(
    results: dict[str, ng.CaseResult],
) -> None:
    golden = ng.NumericsGolden(
        numerics_epoch=hashing.NUMERICS_EPOCH,
        classes={"class-a": _plus_new_case(results), "class-b": results},
    )
    for where in ("class-a", "class-b", ELSEWHERE):
        findings = ng.check(results, golden, hashing.NUMERICS_EPOCH, where)
        assert [(f.kind, f.platform_class, f.case) for f in findings] == [
            ("missing_case", "class-a", NEW_CASE)
        ]
        with pytest.raises(ng.RenewRefusedError) as refused:
            ng.renew(results, golden, hashing.NUMERICS_EPOCH, where)
        assert _kinds(list(refused.value.findings)) == {"missing_case"}


def _new_key(results: dict[str, ng.CaseResult]) -> dict[str, ng.CaseResult]:
    case = results[WITH_SIGMA]
    return _with_case(
        results, WITH_SIGMA, case.model_copy(update={"counts": {**case.counts, "planted": (1,)}})
    )


@pytest.mark.parametrize(
    ("plant", "kind"),
    [
        (lambda results: _relative_value(results, WITH_SIGMA, 10, BEYOND), "changed"),
        (lambda results: {n: c for n, c in results.items() if n != DEGLITCH}, "missing_case"),
        (_new_key, "shape"),
    ],
    ids=["changed", "removed", "new_key"],
)
@pytest.mark.parametrize("where", [HERE, ELSEWHERE], ids=["stored", "foreign"])
def test_renew_at_the_same_epoch_refuses_a_change_to_an_existing_case_even_beside_a_new_one(
    results: dict[str, ng.CaseResult],
    plant: Callable[[dict[str, ng.CaseResult]], dict[str, ng.CaseResult]],
    kind: str,
    where: str,
) -> None:
    for planted in (plant(results), {**plant(results), NEW_CASE: results[DEGLITCH]}):
        with pytest.raises(ng.RenewRefusedError) as refused:
            ng.renew(planted, _golden(results), hashing.NUMERICS_EPOCH, where)
        assert _kinds(list(refused.value.findings)) == {kind}
        assert refused.value.problem.startswith(f"{len(refused.value.findings)} ")
        assert "bump NUMERICS_EPOCH" in refused.value.next_step


def test_renew_with_a_bump_keeps_only_the_current_class(results: dict[str, ng.CaseResult]) -> None:
    changed = _relative_value(results, WITH_SIGMA, 10, 1e-3)
    golden = _golden(results, HERE, "class-a")
    renewed = ng.renew(changed, golden, hashing.NUMERICS_EPOCH + 1, HERE)
    assert renewed == ng.NumericsGolden(
        numerics_epoch=hashing.NUMERICS_EPOCH + 1, classes={HERE: changed}
    )


# ---------------------------------------------------------------- encoding and platform class


@given(st.floats(allow_nan=False))
def test_the_float_encoding_is_bit_exact(value: float) -> None:
    text = ng.encode_float(value)
    assert struct.pack("<d", ng.decode_float(text)) == struct.pack("<d", value)
    assert ng.CaseResult(values=(text,), sigma=None, floats={}, counts={}, labels={})


def test_a_case_needs_one_sigma_per_value() -> None:
    with pytest.raises(ValueError, match="one entry per value"):
        ng.CaseResult(values=("nan",), sigma=(), floats={}, counts={}, labels={})


def test_nan_is_encoded_as_nan() -> None:
    assert ng.encode_float(math.nan) == "nan"
    assert math.isnan(ng.decode_float("nan"))


@pytest.mark.parametrize("text", ["0.5", "0x1.8p+0 ", "NaN", "1e3", ""])
def test_a_float_in_any_other_form_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="pattern"):
        ng.CaseResult(values=(text,), sigma=None, floats={}, counts={}, labels={})


def test_load_golden_returns_none_without_a_file_and_dump_is_sorted_json(
    tmp_path: Path, results: dict[str, ng.CaseResult]
) -> None:
    assert ng.load_golden(tmp_path / "absent.json") is None
    data = ng.dump_golden(_golden(results, "b", "a"))
    assert data.endswith(b"}\n")
    parsed = json.loads(data)
    assert list(parsed["classes"]) == ["a", "b"]
    assert list(parsed["classes"]["a"]) == sorted(results)


@pytest.mark.parametrize(
    ("facts", "key"),
    [
        (
            ng.PlatformFacts(
                system="darwin",
                os_release="27.2.1",
                libc="",
                machine="arm64",
                numpy_version="2.5.4",
                blas_name="accelerate",
                blas_version="unknown",
                python_version="3.13.13",
                cpu_family="x86_v3",
                core_build="0.2.0",
            ),
            "v2-darwin27-arm64-numpy2.5.4-accelerate+py3.13.13+cpu-x86_v3+core0.2.0",
        ),
        (
            ng.PlatformFacts(
                system="linux",
                os_release="6.8.0-1012-azure",
                libc="glibc2.41",
                machine="aarch64",
                numpy_version="2.5.4",
                blas_name="scipy-openblas",
                blas_version="0.3.30",
                python_version="3.13.13",
                cpu_family="x86_v3",
                core_build="0.2.0",
            ),
            "v2-linux-glibc2.41-arm64-numpy2.5.4-scipy-openblas0.3.30+py3.13.13+cpu-x86_v3+core0.2.0",
        ),
        (
            ng.PlatformFacts(
                system="linux",
                os_release="6.1",
                libc="",
                machine="AMD64",
                numpy_version="2.5.4",
                blas_name="scipy-openblas",
                blas_version="0.3.30",
                python_version="3.13.13",
                cpu_family="x86_v3",
                core_build="0.2.0",
            ),
            "v2-linux-x86_64-numpy2.5.4-scipy-openblas0.3.30+py3.13.13+cpu-x86_v3+core0.2.0",
        ),
        (
            ng.PlatformFacts(
                system="win32",
                os_release="11",
                libc="",
                machine="AMD64",
                numpy_version="2.5.4",
                blas_name="scipy-openblas",
                blas_version="0.3.30",
                python_version="3.13.13",
                cpu_family="x86_v3",
                core_build="0.2.0",
            ),
            "v2-win32-x86_64-numpy2.5.4-scipy-openblas0.3.30+py3.13.13+cpu-x86_v3+core0.2.0",
        ),
    ],
)
def test_the_platform_class_key(facts: ng.PlatformFacts, key: str) -> None:
    assert facts.key() == key


def test_this_platform_class_is_a_key_of_its_facts() -> None:
    assert ng.PlatformFacts.current().key() == HERE
    assert " " not in HERE
    assert "numpy" in HERE


def test_render_names_the_known_parts() -> None:
    assert ng.render(ng.Finding(kind="epoch", detail="behind")) == "epoch: behind"
    full = ng.Finding(kind="changed", platform_class="c", case="k", field="f", detail="d")
    assert ng.render(full) == "changed c k.f: d"
    assert ng.render(ng.Finding(kind="shape", platform_class="c", case="k", detail="d")) == (
        "shape c k: d"
    )


def test_main_without_a_golden_fails_and_names_the_renew_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ng.main(["--golden", str(tmp_path / "absent.json")]) == 1
    assert ng.RENEW_COMMAND in capsys.readouterr().out


def test_main_refuses_a_wrong_argument(capsys: pytest.CaptureFixture[str]) -> None:
    assert ng.main(["--bogus"]) == 2
    assert "usage" in capsys.readouterr().err
    assert ng.main(["--golden"]) == 2


def _ratio_line(out: str, case: str, field: str) -> float:
    found = re.findall(
        rf"^  {re.escape(case)}\.{re.escape(field)}: (\S+)(?: at \d+)?$", out, re.MULTILINE
    )
    assert len(found) == 1, out
    return float(found[0])


@pytest.mark.parametrize(("rel", "code"), [(WITHIN, 0), (BEYOND, 1)], ids=REL_IDS)
def test_main_across_classes_prints_the_class_compared_and_the_worst_ratio_per_field(
    tmp_path: Path,
    results: dict[str, ng.CaseResult],
    capsys: pytest.CaptureFixture[str],
    rel: float,
    code: int,
) -> None:
    path = tmp_path / "prep.json"
    stored = _relative_value(results, WITH_SIGMA, 10, rel)
    golden = ng.NumericsGolden(numerics_epoch=hashing.NUMERICS_EPOCH, classes={"class-a": stored})
    path.write_bytes(ng.dump_golden(golden))
    assert ng.main(["--golden", str(path)]) == code
    out = capsys.readouterr().out
    assert f"{HERE} against class-a" in out
    assert f"rtol {ng.RTOL:g}" in out
    ratio = _ratio_line(out, WITH_SIGMA, "values")
    assert ratio == pytest.approx(rel / ng.RTOL, rel=0.05)
    assert f"  {WITH_SIGMA}.values: {ratio:.3g} at 10" in out
    assert _ratio_line(out, WITH_SIGMA, "sigma") == 0.0
    assert _ratio_line(out, DEGLITCH, "noise_floor") == 0.0
    printed = re.findall(r"^  (\S+)\.(\S+): ", out, re.MULTILINE)
    expected = sorted(
        (name, key)
        for name, case in results.items()
        for key in (*(("values", "sigma") if case.sigma is not None else ("values",)), *case.floats)
    )
    assert sorted(printed) == expected


def test_main_in_the_stored_class_prints_no_ratios(
    tmp_path: Path, results: dict[str, ng.CaseResult], capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "prep.json"
    path.write_bytes(ng.dump_golden(_golden(results)))
    assert ng.main(["--golden", str(path)]) == 0
    out = capsys.readouterr().out
    assert "bit for bit" in out
    assert "against" not in out


def test_main_in_a_stored_class_that_lacks_a_case_says_which_cases_matched_across(
    tmp_path: Path, results: dict[str, ng.CaseResult], capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "prep.json"
    fewer = {name: case for name, case in results.items() if name != DEGLITCH}
    golden = ng.NumericsGolden(
        numerics_epoch=hashing.NUMERICS_EPOCH, classes={HERE: fewer, "class-a": results}
    )
    path.write_bytes(ng.dump_golden(golden))
    assert ng.main(["--golden", str(path)]) == 0
    out = capsys.readouterr().out
    assert f"bit for bit, the cases this class lacks across platform classes for {HERE}" in out


def test_margins_give_the_worst_ratio_and_its_point_per_float_field(
    results: dict[str, ng.CaseResult],
) -> None:
    golden = ng.NumericsGolden(numerics_epoch=hashing.NUMERICS_EPOCH, classes={"class-a": results})
    same = ng.margins(results, golden)
    assert same
    assert {(m.ratio, m.index) for m in same} == {(0.0, None)}
    assert len({(m.case, m.field) for m in same}) == len(same)

    moved = ng.margins(_relative_value(results, WITH_SIGMA, 10, BEYOND), golden)
    changed = [m for m in moved if m.ratio > 0.0]
    assert [(m.platform_class, m.case, m.field, m.index) for m in changed] == [
        ("class-a", WITH_SIGMA, "values", 10)
    ]
    assert changed[0].ratio == pytest.approx(BEYOND / ng.RTOL, rel=0.05)

    case = results[WITH_SIGMA]
    nan_at_three = (*case.values[:3], ng.encode_float(math.nan), *case.values[4:])
    planted = _with_case(results, WITH_SIGMA, case.model_copy(update={"values": nan_at_three}))
    worst = {(m.case, m.field): m for m in ng.margins(planted, golden)}
    assert worst[WITH_SIGMA, "values"].ratio == math.inf
    assert worst[WITH_SIGMA, "values"].index == 3

    shorter = _with_case(results, WITH_SIGMA, case.model_copy(update={"values": case.values[:-1]}))
    fewer = {name: result for name, result in shorter.items() if name != DEGLITCH}
    measured = {(m.case, m.field) for m in ng.margins(fewer, golden)}
    assert (WITH_SIGMA, "values") not in measured  # a shape finding, not a ratio
    assert (WITH_SIGMA, "sigma") in measured
    assert not any(name == DEGLITCH for name, _ in measured)


def test_a_merge_without_sigma_records_no_global_birge_ratio() -> None:
    axis, raw, merge = (getattr(ng, name) for name in ("_axis", "_raw", "_merge_case"))
    energy = axis(7100.0, 0.25)
    scans = [raw(energy, seed, with_sigma=False) for seed in (11, 12)]
    case = merge(*scans, weighting="equal")
    assert "birge_global" not in case.floats
    assert "flagged_x_lo" in case.floats


def test_main_across_two_stored_classes_prints_the_ratios_of_each_against_this_class(
    tmp_path: Path, results: dict[str, ng.CaseResult], capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "prep.json"
    golden = ng.NumericsGolden(
        numerics_epoch=hashing.NUMERICS_EPOCH, classes={"class-a": results, "class-b": results}
    )
    path.write_bytes(ng.dump_golden(golden))
    assert ng.main(["--golden", str(path)]) == 0
    out = capsys.readouterr().out
    assert f"{HERE} against class-a" in out
    assert f"{HERE} against class-b" in out
    assert out.count(f"  {WITH_SIGMA}.values: ") == 2
