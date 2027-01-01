"""CSV export without formatted value(sigma), conditions with sigma."""

import csv
import io
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final, assert_type

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.report_fit import (
    AMPLITUDE,
    CENTER,
    INTERCEPT,
    NOISE,
    SEED,
    SIGMA,
    SLOPE,
    TRUTH,
    UNITS,
    gaussian_fit,
    model,
)

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitData, FitRequest, TrfSettings, fit_spectrum
from spectrafit.fitting.run import modelled_result
from spectrafit.fitting.types import FitResult
from spectrafit.project import (
    REGISTRY,
    Condition,
    Covariance,
    ModelledResult,
    ObjectStore,
    OperationRef,
    ParameterValue,
    RawSignal,
    SourceFile,
    content_hash,
    export_parameters_csv,
)
from spectrafit.project.csv_export import CSV_COLUMNS
from spectrafit.project.tiers import ConditionError, with_conditions
from spectrafit.reading import ColumnsOptions, read_columns
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_json
from spectrafit.report.tables import parameters_csv
from spectrafit.schema import dump_body

H0 = "sha256:" + "00" * 32
H1 = "sha256:" + "11" * 32
OPERATION = OperationRef(name="fit", digest=H0)
FORMATTED = re.compile(r"\d\(\d+\)")
TEMPERATURE = Condition(name="temperature", value=295.15, sigma=0.5, unit="K")
POTENTIAL = Condition(name="potential", value=-0.35, unit="V")


def _result(
    parameters: tuple[ParameterValue, ...] | None = None,
    conditions: tuple[Condition, ...] = (),
) -> ModelledResult:
    if parameters is None:
        parameters = (
            ParameterValue(
                name="g1.center",
                value=7112.25,
                sigma=0.05,
                unit="eV",
                sigma_method="engine_covariance",
            ),
            ParameterValue(name="g1.width", value=1.5, unit="eV"),
        )
    return ModelledResult(
        parents=(H1,), parameters=parameters, operation=OPERATION, conditions=conditions
    )


def _raw(conditions: tuple[Condition, ...] = ()) -> RawSignal:
    return RawSignal(
        axis=[1.0, 2.0, 3.0],
        values=[0.1, 0.25, 0.5],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256=H1),
        conditions=conditions,
    )


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text, newline="")))


# ---------------------------------------------------------------- the export


def test_export_is_a_long_table_with_a_sigma_method_column() -> None:
    text = export_parameters_csv(_result())
    assert text.splitlines()[0] == (
        "record,name,value,sigma,sigma_method,unit,provenance,sigma_withheld,conditional_on"
    )
    assert tuple(text.splitlines()[0].split(",")) == CSV_COLUMNS
    rows = _rows(text)
    assert [(r["record"], r["name"]) for r in rows] == [
        ("parameter", "g1.center"),
        ("parameter", "g1.width"),
    ]
    assert rows[0]["sigma_method"] == "engine_covariance"
    assert (rows[0]["value"], rows[0]["sigma"], rows[0]["unit"]) == ("7112.25", "0.05", "eV")


def test_the_export_carries_the_withheld_reason_and_the_conditional_mark() -> None:
    marked = ParameterValue(
        name="p1",
        value=1.0,
        sigma=0.5,
        unit="eV",
        sigma_method="engine_covariance",
        conditional_on=("p2", "p3"),
    )
    withheld = ParameterValue(name="p2", value=2.0, unit="eV", sigma_withheld="rank_deficient")
    rows = _rows(export_parameters_csv(_result(parameters=(marked, withheld))))
    assert [(r["sigma_withheld"], r["conditional_on"]) for r in rows] == [
        ("", "p2;p3"),
        ("rank_deficient", ""),
    ]
    old_reader = [line.split(",")[:7] for line in export_parameters_csv(_result()).splitlines()]
    assert old_reader[0] == [
        "record",
        "name",
        "value",
        "sigma",
        "sigma_method",
        "unit",
        "provenance",
    ]


def test_an_absent_sigma_and_method_are_empty_cells_not_zero_or_nan() -> None:
    row = _rows(export_parameters_csv(_result()))[1]
    assert row["sigma"] == ""
    assert row["sigma_method"] == ""


def test_every_row_names_the_result_it_comes_from() -> None:
    result = _result(conditions=(TEMPERATURE,))
    assert {r["provenance"] for r in _rows(export_parameters_csv(result))} == {content_hash(result)}


def test_the_text_ends_with_one_newline_and_uses_no_carriage_returns() -> None:
    text = export_parameters_csv(_result())
    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    assert "\r" not in text


def test_names_with_separators_survive_quoting() -> None:
    awkward = ParameterValue(name='a,"b"\nc', value=1.0, unit="m,s")
    row = _rows(export_parameters_csv(_result((awkward,))))[0]
    assert (row["name"], row["unit"]) == ('a,"b"\nc', "m,s")


def test_carriage_returns_inside_a_cell_are_kept_not_translated() -> None:
    awkward = ParameterValue(name="a\r\nb\rc", value=1.0, unit="u")
    assert _rows(export_parameters_csv(_result((awkward,))))[0]["name"] == "a\r\nb\rc"


_FLOATS = st.floats(allow_nan=False, allow_infinity=False)
_SIGMAS = st.none() | st.floats(min_value=0.0, allow_nan=False, allow_infinity=False)


@given(value=_FLOATS, sigma=_SIGMAS)
def test_value_and_sigma_keep_full_precision(value: float, sigma: float | None) -> None:
    method = None if sigma is None else "engine_covariance"
    parameter = ParameterValue(name="p", value=value, sigma=sigma, unit="u", sigma_method=method)
    (row,) = _rows(export_parameters_csv(_result((parameter,))))
    assert float(row["value"]) == parameter.value
    assert (None if row["sigma"] == "" else float(row["sigma"])) == parameter.sigma


@given(value=_FLOATS, sigma=_SIGMAS)
def test_no_value_or_sigma_cell_is_a_formatted_value_with_sigma(
    value: float, sigma: float | None
) -> None:
    method = None if sigma is None else "engine_covariance"
    parameter = ParameterValue(name="p", value=value, sigma=sigma, unit="u", sigma_method=method)
    condition = Condition(name="c", value=value, sigma=sigma, unit="u")
    for row in _rows(export_parameters_csv(_result((parameter,), (condition,)))):
        assert FORMATTED.search(row["value"]) is None
        assert FORMATTED.search(row["sigma"]) is None


def test_the_names_are_not_rewritten_even_if_they_look_formatted() -> None:
    odd = ParameterValue(name="0(0)", value=1.0, unit="u")
    assert _rows(export_parameters_csv(_result((odd,))))[0]["name"] == "0(0)"


def test_negative_zero_is_exported_as_zero() -> None:
    parameter = ParameterValue(
        name="p", value=-0.0, sigma=0.0, unit="u", sigma_method="engine_covariance"
    )
    row = _rows(export_parameters_csv(_result((parameter,))))[0]
    assert (row["value"], row["sigma"]) == ("0.0", "0.0")


def test_the_values_do_not_change_with_the_covariance() -> None:
    plain = _result()
    with_cov = ModelledResult(
        parents=plain.parents,
        parameters=plain.parameters,
        operation=plain.operation,
        covariance=Covariance(names=("g1.center",), matrix=((0.0025,),)),
    )
    assert [r["value"] for r in _rows(export_parameters_csv(plain))] == [
        r["value"] for r in _rows(export_parameters_csv(with_cov))
    ]


# ---------------------------------------------------------------- sigma_method


def test_a_sigma_method_needs_a_sigma() -> None:
    with pytest.raises(ValidationError, match="sigma_method"):
        ParameterValue(name="p", value=1.0, unit="u", sigma_method="engine_covariance")


def test_an_unknown_sigma_method_is_refused() -> None:
    with pytest.raises(ValidationError):
        ParameterValue.model_validate(
            {"name": "p", "value": 1.0, "sigma": 0.1, "unit": "u", "sigma_method": "guess"}
        )


def test_a_parameter_without_a_method_stores_no_method_key() -> None:
    parameters = dump_body(_result())["parameters"]
    assert isinstance(parameters, list)
    assert [("sigma_method" in p) for p in parameters if isinstance(p, dict)] == [True, False]


# ---------------------------------------------------------------- conditions


def test_a_condition_may_have_no_sigma_and_never_a_negative_one() -> None:
    assert POTENTIAL.sigma is None
    with pytest.raises(ValidationError):
        Condition(name="t", value=1.0, sigma=-0.1, unit="K")


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_condition_value_must_be_finite(bad: float) -> None:
    with pytest.raises(ValidationError):
        Condition(name="t", value=bad, unit="K")


def test_condition_names_are_unique_within_a_document() -> None:
    with pytest.raises(ValidationError, match="duplicate condition names"):
        _result(conditions=(TEMPERATURE, TEMPERATURE))
    with pytest.raises(ValidationError, match="duplicate condition names"):
        _raw(conditions=(TEMPERATURE, TEMPERATURE))


def test_negative_zero_condition_is_stored_as_zero() -> None:
    condition = Condition(name="t", value=-0.0, sigma=-0.0, unit="K")
    assert (repr(condition.value), repr(condition.sigma)) == ("0.0", "0.0")


@pytest.mark.parametrize(
    "make",
    [
        _raw,
        lambda conditions: _result(conditions=conditions),
    ],
    ids=["raw_signal", "modelled_result"],
)
def test_conditions_with_sigma_survive_the_store(
    tmp_path: Path, make: Callable[[tuple[Condition, ...]], RawSignal | ModelledResult]
) -> None:
    document = make((TEMPERATURE, POTENTIAL))
    store = ObjectStore(root=tmp_path)
    content_id = store.put(document)
    stored = store.get(type(document), content_id, REGISTRY).document
    assert isinstance(stored, RawSignal | ModelledResult)
    assert stored == document
    assert stored.conditions == (TEMPERATURE, POTENTIAL)
    assert stored.conditions[0].sigma == 0.5
    assert content_hash(stored) == content_id


def test_a_document_without_conditions_keeps_its_old_body() -> None:
    assert "conditions" not in dump_body(_raw())
    assert "conditions" not in dump_body(_result())
    assert "covariance" not in dump_body(_result())


def test_conditions_change_the_id() -> None:
    assert content_hash(_raw((TEMPERATURE,))) != content_hash(_raw())
    changed = Condition(name="temperature", value=295.15, sigma=0.6, unit="K")
    assert content_hash(_raw((TEMPERATURE,))) != content_hash(_raw((changed,)))


def test_conditions_are_exported_with_their_sigma_after_the_store(tmp_path: Path) -> None:
    result = _result(conditions=(TEMPERATURE, POTENTIAL))
    store = ObjectStore(root=tmp_path)
    stored = store.get(ModelledResult, store.put(result), REGISTRY).document
    assert isinstance(stored, ModelledResult)
    rows = [r for r in _rows(export_parameters_csv(stored)) if r["record"] == "condition"]
    assert [(r["name"], r["value"], r["sigma"], r["unit"]) for r in rows] == [
        ("temperature", "295.15", "0.5", "K"),
        ("potential", "-0.35", "", "V"),
    ]
    assert all(r["sigma_method"] == "" for r in rows)
    assert export_parameters_csv(stored) == export_parameters_csv(result)


def test_read_time_conditions_follow_the_signal_s_own_and_change_its_id() -> None:
    label = Condition(name="delay", value=1.5, unit="ps")
    signal = _raw((label,))
    given = with_conditions(signal, (TEMPERATURE, POTENTIAL))
    assert isinstance(given, RawSignal)
    assert given.conditions == (label, TEMPERATURE, POTENTIAL)
    assert given.conditions[1].sigma == 0.5
    assert content_hash(given) != content_hash(signal)
    assert given.axis.tolist() == signal.axis.tolist()
    assert given.values.tolist() == signal.values.tolist()
    assert (given.source, given.metadata) == (signal.source, signal.metadata)
    assert given == _raw((label, TEMPERATURE, POTENTIAL))
    assert signal.conditions == (label,)


def test_no_read_time_conditions_keep_the_signal_and_its_id() -> None:
    signal = _raw((TEMPERATURE,))
    assert content_hash(with_conditions(signal, ())) == content_hash(signal)


def test_read_time_conditions_survive_the_store(tmp_path: Path) -> None:
    signal = with_conditions(_raw(), (TEMPERATURE,))
    store = ObjectStore(root=tmp_path)
    stored = store.get(RawSignal, store.put(signal), REGISTRY).document
    assert isinstance(stored, RawSignal)
    assert stored.conditions == (TEMPERATURE,)
    assert stored.conditions[0].sigma == 0.5


@pytest.mark.parametrize(
    ("own", "given"),
    [
        ((TEMPERATURE,), (Condition(name="temperature", value=1.0, unit="K"),)),
        ((), (POTENTIAL, POTENTIAL)),
        ((TEMPERATURE,), (Condition(name="Temperature", value=1.0, unit="K"),)),
        (
            (),
            (
                Condition(name="ﬁeld", value=1.0, unit="T"),
                Condition(name="FIELD", value=2.0, unit="T"),
            ),
        ),
        ((TEMPERATURE,), (Condition(name="\uff34emperature", value=1.0, unit="K"),)),
    ],
    ids=[
        "clash_with_the_reader",
        "twice_in_the_given",
        "case_folded",
        "compatibility_folded",
        "fullwidth_folded",
    ],
)
def test_a_condition_name_given_twice_is_refused_with_a_next_step(
    own: tuple[Condition, ...], given: tuple[Condition, ...]
) -> None:
    signal = _raw(own)
    with pytest.raises(ConditionError, match="Next step: ") as caught:
        with_conditions(signal, given)
    assert given[0].name in str(caught.value)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, ValueError)


@pytest.mark.parametrize(
    "condition",
    [
        Condition(name=" temperature", value=1.0, unit="K"),
        Condition(name="temperature ", value=1.0, unit="K"),
        Condition(name="tem\nperature", value=1.0, unit="K"),
        Condition(name="temperature", value=1.0, unit=" K"),
        Condition(name="temperature", value=1.0, unit="K\t"),
        Condition(name="temperature", value=1.0, unit="K\u200b"),
        Condition(name="temperature", value=1.0, unit="K\u2028"),
        Condition(name="tem\u2028perature", value=1.0, unit="K"),
        Condition(name="tem\u2029perature", value=1.0, unit="K"),
    ],
    ids=[
        "name_lead",
        "name_trail",
        "name_newline",
        "unit_lead",
        "unit_tab",
        "unit_format",
        "unit_line_sep",
        "name_line_sep",
        "name_paragraph_sep",
    ],
)
def test_a_name_or_unit_that_is_not_one_clean_line_is_refused(condition: Condition) -> None:
    with pytest.raises(ConditionError, match="one line") as caught:
        with_conditions(_raw(), (condition,))
    assert "Next step: " in str(caught.value)


def test_an_empty_unit_and_names_differing_beyond_case_are_kept() -> None:
    counts = Condition(name="counts", value=3.0, unit="")
    given = with_conditions(_raw((TEMPERATURE,)), (counts, POTENTIAL))
    assert given.conditions == (TEMPERATURE, counts, POTENTIAL)


def test_a_reader_condition_that_is_not_one_clean_line_is_refused_too() -> None:
    signal = _raw((Condition(name="delay", value=1.0, unit="ps "),))
    with pytest.raises(ConditionError, match="one line"):
        with_conditions(signal, (TEMPERATURE,))


_STRIP: Final = "strip the text and remove control characters"
_ONCE: Final = "give each a full name of its own, such as temperature and time"
_NOT_CLEAN: Final = "is not one line without outer white space or control characters"


@pytest.mark.parametrize(
    ("condition", "problem"),
    [
        (
            Condition(name=" temperature", value=1.0, unit="K"),
            "the condition name ' temperature' " + _NOT_CLEAN,
        ),
        (
            Condition(name="temperature", value=1.0, unit="K\t"),
            "the condition unit 'K\\t' " + _NOT_CLEAN,
        ),
    ],
    ids=["name", "unit"],
)
def test_an_unclean_name_or_unit_is_refused_with_its_exact_text(
    condition: Condition, problem: str
) -> None:
    """The refusal names the field, echoes the text and gives the exact next step."""
    with pytest.raises(ConditionError) as caught:
        with_conditions(_raw(), (condition,))
    assert caught.value.problem == problem
    assert caught.value.next_step == _STRIP
    assert str(caught.value) == f"{problem}. Next step: {_STRIP}."


def test_a_repeated_condition_name_is_refused_with_both_names_and_its_exact_text() -> None:
    """The refusal names the earlier name first, then the repeat, and gives the exact next step."""
    repeat = Condition(name="Temperature", value=1.0, unit="K")
    with pytest.raises(ConditionError) as caught:
        with_conditions(_raw((TEMPERATURE,)), (POTENTIAL, repeat))
    problem = (
        "different names are needed, and upper and lower case do not count: "
        "'temperature' and 'Temperature' are the same"
    )
    assert caught.value.problem == problem
    assert caught.value.next_step == _ONCE
    assert str(caught.value) == f"{problem}. Next step: {_ONCE}."


def test_public_types() -> None:
    assert_type(export_parameters_csv(_result()), str)
    assert_type(TEMPERATURE, Condition)
    assert_type(with_conditions(_raw(), ()), RawSignal)


def test_the_id_of_a_document_with_conditions_is_frozen() -> None:
    # 1-0-1 bodies: a changed id means a changed hash definition or field encoding.
    pinned = "sha256:6592635c54c08d4fac27b081a6a58692dba8e4879b1b9dfe31331783472b7caa"
    assert content_hash(_raw((TEMPERATURE, POTENTIAL))) == pinned


def test_csv_and_json_exports_of_a_fit_keep_full_precision_and_a_sigma_method_column(
    tmp_path: Path,
) -> None:
    """The stored result's CSV, the report CSV and the report JSON of one real fit.

    With the batch table (`spectrafit.fitting.results_csv`, which has the same column; see
    ``test_the_csv_has_a_sigma_method_column_at_full_precision`` in ``test_fit_batch.py``) every
    CSV or JSON a fit leaves has full-precision numbers, no formatted value(sigma) text and
    the ``sigma_method`` of each sigma.
    """
    fit = gaussian_fit()
    fitted = {p.name: p for p in fit.outcome.parameters}
    store = ObjectStore(root=tmp_path)
    result = modelled_result(
        fit, parents=(H1,), operation=OPERATION, units=UNITS, parent_conditions=((),)
    )
    stored = store.get(ModelledResult, store.put(result), REGISTRY).document
    assert isinstance(stored, ModelledResult)
    report = build_report(fit, title="Parameters", units=UNITS)

    for text, columns in (
        (export_parameters_csv(stored), CSV_COLUMNS),
        (parameters_csv(report), (*CSV_COLUMNS, "dependency", "dependency_withheld")),
    ):
        assert tuple(text.splitlines()[0].split(",")) == columns
        rows = [r for r in _rows(text) if r["record"] == "parameter"]
        assert [r["name"] for r in rows] == list(fitted)
        for row in rows:
            parameter = fitted[row["name"]]
            assert row["value"] == repr(parameter.value)
            assert float(row["value"]) == parameter.value
            assert row["sigma"] == repr(parameter.engine_sigma)
            assert row["sigma_method"] == "engine_covariance"
            for cell in row.values():
                assert FORMATTED.search(cell) is None, cell

    rendered = json.loads(render_json(report))
    assert isinstance(rendered, dict)
    exported = rendered["parameters"]
    assert isinstance(exported, list)
    assert [p["name"] for p in exported] == list(fitted)
    for item in exported:
        parameter = fitted[item["name"]]
        assert item["value"] == parameter.value
        assert item["sigma"] == parameter.engine_sigma
        assert item["sigma_method"] == "engine_covariance"


def _read_and_fit() -> tuple[RawSignal, FitResult]:
    """Read a seeded Gaussian table, add a logbook condition with sigma, and fit the signal.

    Returns:
        tuple[RawSignal, FitResult]: The L0 signal with its condition and the fit of its points.
    """
    x = np.linspace(700.0, 720.0, 81)
    t = TRUTH
    y = t[AMPLITUDE] * np.exp(-0.5 * ((x - t[CENTER]) / t[SIGMA]) ** 2)
    y += t[SLOPE] * x + t[INTERCEPT]
    y += np.random.default_rng(SEED).normal(0.0, NOISE, x.size)
    text = "".join(f"{a!r} {b!r} {NOISE!r}\n" for a, b in zip(x.tolist(), y.tolist(), strict=True))
    options = ColumnsOptions(
        value_indices=(1,), sigma_indices=(2,), axis_unit="eV", value_unit="counts"
    )
    read = read_columns(text.encode(), path="raw/a.dat", options=options)
    signal = with_conditions(read.signals[0], (TEMPERATURE, POTENTIAL))
    assert signal.sigma is not None
    data = FitData(
        x=tuple(float(v) for v in signal.axis),
        y=tuple(float(v) for v in signal.values),
        sigma=tuple(float(v) for v in signal.sigma),
        axis_unit=signal.axis_unit,
        value_unit=signal.value_unit,
    )
    fit = fit_spectrum(FitRequest(model=model(), data=data, settings=TrfSettings()))
    return signal, fit


def test_a_condition_with_sigma_survives_read_report_and_export(tmp_path: Path) -> None:
    """A condition with sigma, given at read time, reaches the report and every export.

    The temperature carries sigma 0.5 K from the read through the stored signal and result,
    the report model, the report CSV and JSON, and the stored result's CSV, unchanged to the bit.
    """
    signal, fit = _read_and_fit()
    store = ObjectStore(root=tmp_path)
    stored_signal = store.get(RawSignal, store.put(signal), REGISTRY).document
    assert isinstance(stored_signal, RawSignal)
    assert stored_signal.conditions == (TEMPERATURE, POTENTIAL)
    result = modelled_result(
        fit,
        parents=(content_hash(stored_signal),),
        operation=OPERATION,
        units=UNITS,
        parent_conditions=(stored_signal.conditions,),
    )
    stored = store.get(ModelledResult, store.put(result), REGISTRY).document
    assert isinstance(stored, ModelledResult)
    report = build_report(
        fit,
        title="Parameters",
        units=UNITS,
        conditions=stored.conditions,
        result_hash=content_hash(stored),
    )
    want = [("temperature", 295.15, 0.5, "K"), ("potential", -0.35, None, "V")]
    assert [(c.name, c.value, c.sigma, c.unit) for c in report.conditions] == want
    assert all(c.provenance == content_hash(stored) for c in report.conditions)

    for text in (parameters_csv(report), export_parameters_csv(stored)):
        rows = [r for r in _rows(text) if r["record"] == "condition"]
        assert [(r["name"], r["value"], r["sigma"], r["unit"]) for r in rows] == [
            ("temperature", "295.15", "0.5", "K"),
            ("potential", "-0.35", "", "V"),
        ]
    rendered = json.loads(render_json(report))
    assert isinstance(rendered, dict)
    conditions = rendered["conditions"]
    assert isinstance(conditions, list)
    assert [(c["name"], c["value"], c["sigma"]) for c in conditions] == [
        ("temperature", 295.15, 0.5),
        ("potential", -0.35, None),
    ]
