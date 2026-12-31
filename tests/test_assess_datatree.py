"""The ArviZ DataTree export of an `UncertaintyResult`.

Covered here: the export opens in ArviZ. The export is written
to a netCDF file and read back with ``arviz.from_netcdf``; the values, the NaN positions and
the bound flags must survive. The tests need the ``arviz`` extra, which the dev group installs.
"""

import math
import sys
from pathlib import Path
from statistics import NormalDist

import arviz
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from tests.uncertainty_strategies import example_t0, example_t1, uncertainty_results
from xarray import DataTree

from spectrafit.assess import ArvizExtraMissingError, to_datatree
from spectrafit.errors import SpectraFitError
from spectrafit.project.uncertainty import (
    GATE_LEVELS,
    BootstrapDiagnostics,
    CorrelatedNoiseDiagnostics,
    Covariance,
    Interval,
    NoCovariance,
    NoSigma,
    ProfileDiagnostics,
    Sigma,
    T0Diagnostics,
    UncertaintyError,
    UncertaintyResult,
    Verdict,
    as_interval_estimate,
)

Z_95 = 1.959963984540054
"""The two-sided 95 % normal quantile."""


def _floats(tree: DataTree, group: str, name: str) -> list[float]:
    """Return a float variable of a group, flattened row by row.

    Args:
        tree (DataTree): The export.
        group (str): The group path.
        name (str): The variable name.

    Returns:
        list[float]: The values, NaN for a missing one.
    """
    return [float(v) for v in np.asarray(tree[group].dataset[name].values).ravel()]


def _same(left: list[float], right: list[float]) -> bool:
    """Tell whether two float lists are equal, with NaN equal to NaN.

    Args:
        left (list[float]): One list.
        right (list[float]): The other.

    Returns:
        bool: True if the lengths agree and every pair is equal or both NaN.
    """
    return len(left) == len(right) and all(
        (math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(left, right, strict=True)
    )


def _expected_edges(
    result: UncertaintyResult, level: float
) -> dict[str, tuple[float, float, bool, bool]]:
    """Return the edges and bound flags each parameter should have at a level.

    A result whose intervals cannot all be derived at the level falls back to the intervals it
    stores at exactly that level.

    Args:
        result (UncertaintyResult): The result.
        level (float): The coverage.

    Returns:
        dict[str, tuple[float, float, bool, bool]]: Lower, upper, lower flag and upper flag by
            parameter name; a parameter without edges is NaN, NaN.
    """
    try:
        rows = as_interval_estimate(result, level).parameters
    except UncertaintyError:
        return {
            p.name: (i.lower, i.upper, i.lower_at_bound, i.upper_at_bound)
            for p in result.parameters
            for i in p.intervals
            if i.level == level
        }
    return {
        row.name: (
            math.nan if row.lower is None else row.lower,
            math.nan if row.upper is None else row.upper,
            row.lower_at_bound,
            row.upper_at_bound,
        )
        for row in rows
    }


def _check_uncertainty(tree: DataTree, result: UncertaintyResult) -> None:
    """Assert that the ``/uncertainty`` group holds exactly what the result stores.

    Args:
        tree (DataTree): The export, in memory or read back from a file.
        result (UncertaintyResult): The result it was made from.
    """
    node = tree["uncertainty"].dataset
    names = [p.name for p in result.parameters]
    assert [str(n) for n in node["parameter"].values] == names
    levels = [float(v) for v in node["level"].values]
    assert levels == sorted(levels)
    assert set(GATE_LEVELS) <= set(levels)
    assert _same(_floats(tree, "uncertainty", "estimate"), [p.estimate for p in result.parameters])
    sigma = [p.sigma.value if isinstance(p.sigma, Sigma) else math.nan for p in result.parameters]
    assert _same(_floats(tree, "uncertainty", "sigma"), sigma)
    reasons = [p.sigma.reason if isinstance(p.sigma, NoSigma) else "" for p in result.parameters]
    assert [str(v) for v in node["no_sigma_reason"].values] == reasons
    marks = [",".join(p.conditional_on) for p in result.parameters]
    assert [str(v) for v in node["conditional_on"].values] == marks
    for name in ("lower", "upper", "lower_at_bound", "upper_at_bound"):
        assert node[name].dims == ("level", "parameter")
    for i, level in enumerate(levels):
        expected = _expected_edges(result, level)
        for j, name in enumerate(names):
            lower, upper, lower_at_bound, upper_at_bound = expected.get(
                name, (math.nan, math.nan, False, False)
            )
            assert _same([float(node["lower"].values[i, j])], [lower])
            assert _same([float(node["upper"].values[i, j])], [upper])
            assert bool(node["lower_at_bound"].values[i, j]) is lower_at_bound
            assert bool(node["upper_at_bound"].values[i, j]) is upper_at_bound


def _check_root(tree: DataTree, result: UncertaintyResult) -> None:
    """Assert the root attributes.

    Args:
        tree (DataTree): The export.
        result (UncertaintyResult): The result it was made from.
    """
    attrs = dict(tree.attrs)
    assert attrs["spectrafit_schema"] == "modelled_result/2-0-2"
    assert attrs["datatree_layout"] == "1"
    assert attrs["method"] == result.method
    assert attrs["verdict_status"] == result.verdict.status
    assert attrs["verdict_reasons"] == ",".join(result.verdict.reasons)
    assert attrs["verdict_passed"] == ",".join(result.verdict.passed)
    diagnostics = result.diagnostics
    assert attrs["scaling"] == diagnostics.scaling
    if isinstance(diagnostics, BootstrapDiagnostics):
        assert "quantile" not in attrs
    else:
        assert attrs["quantile"] == diagnostics.quantile
    assert attrs["dof"] == diagnostics.dof
    if isinstance(diagnostics, T0Diagnostics):
        assert attrs["scaling_rule"] == diagnostics.scaling_rule
    else:
        assert "scaling_rule" not in attrs
    assert set(tree.children) == {"uncertainty", "uncertainty_diagnostics"}


def _check_covariance(tree: DataTree, result: UncertaintyResult) -> None:
    """Assert the covariance variable against the stored covariance.

    Args:
        tree (DataTree): The export.
        result (UncertaintyResult): The result it was made from.
    """
    node = tree["uncertainty"].dataset
    covariance = result.covariance
    if not isinstance(covariance, Covariance):
        assert "covariance" not in node
        return
    names = [p.name for p in result.parameters]
    expected: list[float] = []
    for a in names:
        for b in names:
            entry = (
                covariance.matrix[covariance.names.index(a)][covariance.names.index(b)]
                if a in covariance.names and b in covariance.names
                else None
            )
            expected.append(math.nan if entry is None else entry)
    assert node["covariance"].dims == ("parameter", "parameter_b")
    assert _same(_floats(tree, "uncertainty", "covariance"), expected)


def _check_diagnostics(tree: DataTree, result: UncertaintyResult) -> None:
    """Assert the diagnostics group against the stored diagnostics.

    Args:
        tree (DataTree): The export.
        result (UncertaintyResult): The result it was made from.
    """
    node = tree["uncertainty_diagnostics"].dataset
    diagnostics = result.diagnostics
    if isinstance(diagnostics, CorrelatedNoiseDiagnostics):
        assert node.attrs["estimator"] == diagnostics.estimator
        assert node.attrs["at_bound"] == ",".join(diagnostics.at_bound)
        assert node["autocorrelation"].dims == ("lag",)
        assert node["autocorrelation"].values.tolist() == list(diagnostics.autocorrelation)
        steps = len(diagnostics.autocorrelation)
        assert node["lag"].values.tolist() == [k + 1 for k in range(steps)]
        return
    if isinstance(diagnostics, BootstrapDiagnostics):
        expected = diagnostics.model_dump(
            include={"n_resamples", "n_failed_resamples", "seed", "rescaled", "interval_method"}
        )
        if diagnostics.block_length is not None:
            expected["block_length"] = diagnostics.block_length
        assert dict(node.attrs) == expected
        return
    if isinstance(diagnostics, T0Diagnostics):
        assert node.attrs["dof"] == diagnostics.dof
        assert node.attrs["rank"] == diagnostics.rank
        assert node.attrs["rcond"] == diagnostics.rcond
        assert node.attrs["condition_limit"] == diagnostics.condition_limit
        assert node.attrs["column_scaling"] == diagnostics.column_scaling
        assert node.attrs["sandwich_kind"] == diagnostics.sandwich_kind
        assert node.attrs["at_bound"] == ",".join(diagnostics.at_bound)
        assert node.attrs["excluded"] == ",".join(diagnostics.excluded)
        for key in ("chi2", "s2", "chi2_z", "condition_number"):
            stored = getattr(diagnostics, key)
            assert (key in node.attrs) is (stored is not None)
            if stored is not None:
                assert node.attrs[key] == stored
        if isinstance(diagnostics.sandwich, NoCovariance):
            assert "sandwich" not in node
            assert node.attrs["sandwich_no_covariance_reason"] == diagnostics.sandwich.reason
        else:
            assert node["sandwich"].dims == ("parameter", "parameter_b")
        return
    assert node.attrs["max_threshold"] == diagnostics.max_threshold
    assert node.attrs["n_refits"] == diagnostics.n_refits
    assert node.attrs["n_failed_refits"] == diagnostics.n_failed_refits
    if not diagnostics.traces:
        assert "trace_values" not in node
        return
    assert [str(n) for n in node["trace"].values] == [t.name for t in diagnostics.traces]
    for i, trace in enumerate(diagnostics.traces):
        padding = [math.nan] * (node.sizes["point"] - len(trace.values))
        assert _same([float(v) for v in node["trace_values"].values[i]], [*trace.values, *padding])
        assert _same(
            [float(v) for v in node["trace_delta_chi2"].values[i]], [*trace.delta_chi2, *padding]
        )
        minimum = trace.delta_chi2.index(min(trace.delta_chi2))
        assert float(node["trace_reach_lower"].values[i]) == max(trace.delta_chi2[: minimum + 1])
        assert float(node["trace_reach_upper"].values[i]) == max(trace.delta_chi2[minimum:])


def _check_all(tree: DataTree, result: UncertaintyResult) -> None:
    """Assert every group of the export against the result.

    Args:
        tree (DataTree): The export.
        result (UncertaintyResult): The result it was made from.
    """
    _check_root(tree, result)
    _check_uncertainty(tree, result)
    _check_covariance(tree, result)
    _check_diagnostics(tree, result)


def _through_arviz(result: UncertaintyResult, path: Path) -> DataTree:
    """Write the export to netCDF and read it back with the ArviZ loader.

    Args:
        result (UncertaintyResult): The result to export.
        path (Path): The file to write.

    Returns:
        DataTree: The tree as ArviZ loads it, with its values read into memory.
    """
    to_datatree(result).to_netcdf(path, engine="h5netcdf")
    with arviz.from_netcdf(path, engine="h5netcdf") as opened:
        return opened.load()


def _t1_without_traces() -> UncertaintyResult:
    """Return the T1 example with no traces, so a parameter has neither trace nor interval.

    Returns:
        UncertaintyResult: The amplitude has a sigma but no interval at all.
    """
    base = example_t1()
    return UncertaintyResult(
        method=base.method,
        parameters=base.parameters,
        covariance=base.covariance,
        diagnostics=ProfileDiagnostics(
            scaling="absolute",
            quantile="normal",
            dof=40,
            max_threshold=9.0,
            traces=(),
            n_refits=40,
            n_failed_refits=2,
        ),
        verdict=base.verdict,
    )


def _t0_without_covariance() -> UncertaintyResult:
    """Return the T0 example without a covariance and with no sandwich.

    Returns:
        UncertaintyResult: Every parameter has a sigma, the covariance is a typed reason.
    """
    base = example_t0()
    diagnostics = base.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    return UncertaintyResult(
        method=base.method,
        parameters=base.parameters,
        covariance=NoCovariance(reason="rank_deficient"),
        diagnostics=diagnostics.model_copy(
            update={"sandwich": NoCovariance(reason="rank_deficient"), "s2": 1.2}
        ),
        verdict=Verdict.of(("rank_deficient",), base.verdict.passed),
    )


def _t0_for_correlated_noise() -> UncertaintyResult:
    """Return the T0 example with a covariance for noise shared by neighbouring points.

    Returns:
        UncertaintyResult: Correlations at one, two and three steps, the last one exactly 0.
    """
    base = example_t0()
    return UncertaintyResult(
        method="t0_correlated_noise",
        parameters=tuple(
            parameter.model_copy(
                update={"sigma": Sigma(value=0.2, method="correlated_noise_covariance")}
            )
            for parameter in base.parameters
        ),
        covariance=base.covariance,
        diagnostics=CorrelatedNoiseDiagnostics(
            scaling="absolute",
            quantile="normal",
            dof=45,
            estimator="autoregressive",
            autocorrelation=(0.5, -0.25, 0.0),
        ),
        verdict=Verdict.of((), ()),
    )


CASES: dict[str, UncertaintyResult] = {
    "t0_correlated": _t0_for_correlated_noise(),
    "t0": example_t0(),
    "t1": example_t1(),
    "t1_no_traces": _t1_without_traces(),
    "t0_no_covariance": _t0_without_covariance(),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_export_round_trips_in_memory(case: str) -> None:
    result = CASES[case]
    tree = to_datatree(result)
    assert isinstance(tree, DataTree)
    _check_all(tree, result)


@pytest.mark.parametrize("case", sorted(CASES))
def test_export_round_trips_through_netcdf_and_opens_with_the_arviz_loader(
    case: str, tmp_path: Path
) -> None:
    result = CASES[case]
    reloaded = _through_arviz(result, tmp_path / f"{case}.nc")
    _check_all(reloaded, result)


@pytest.mark.parametrize("case", sorted(CASES))
def test_export_has_no_posterior_group(case: str) -> None:
    tree = to_datatree(CASES[case])
    assert "posterior" not in tree.children
    assert "posterior" not in {node.name for node in tree.subtree}
    assert set(tree.children) == {"uncertainty", "uncertainty_diagnostics"}


def test_the_t0_edges_are_the_wald_interval_at_each_level() -> None:
    node = to_datatree(example_t0())["uncertainty"].dataset
    lower, upper = node["lower"].values, node["upper"].values
    assert lower[0, 0] == pytest.approx(10.0 - 0.2)
    assert upper[1, 0] == pytest.approx(10.0 + Z_95 * 0.2)
    assert upper[1, 1] == pytest.approx(5.0 + Z_95 * 0.1)
    assert lower[0, 2] == pytest.approx(1.5 - 0.15)
    assert not node["lower_at_bound"].values.any()


def test_the_t1_edges_are_stored_or_interpolated_and_carry_the_bound_flags() -> None:
    node = to_datatree(example_t1())["uncertainty"].dataset
    lower, upper = node["lower"].values, node["upper"].values
    assert (lower[0, 0], upper[0, 0]) == pytest.approx((9.5, 10.5))
    assert upper[1, 0] == pytest.approx(10.0 + 0.5 * Z_95)
    assert (lower[1, 1], upper[1, 1]) == (4.0264, 5.9736)
    assert bool(node["upper_at_bound"].values[1, 1]) is True
    assert int(node["upper_at_bound"].values.sum()) == 1
    assert not node["lower_at_bound"].values.any()
    assert np.isnan(lower[:, 2]).all()
    assert [str(v) for v in node["no_sigma_reason"].values] == ["", "", "profile_not_closed"]


def test_the_levels_are_the_gate_levels_and_every_stored_level() -> None:
    assert list(to_datatree(example_t0())["uncertainty"].dataset["level"].values) == list(
        GATE_LEVELS
    )
    base = example_t1()
    center = base.parameters[1]
    extra = Interval(level=0.5, lower=4.8, upper=5.2)
    parameters = (
        base.parameters[0],
        center.model_copy(update={"intervals": (extra, *center.intervals)}),
        base.parameters[2],
    )
    result = UncertaintyResult(
        method=base.method,
        parameters=parameters,
        covariance=base.covariance,
        diagnostics=base.diagnostics,
        verdict=base.verdict,
    )
    node = to_datatree(result)["uncertainty"].dataset
    assert list(node["level"].values) == [0.5, *GATE_LEVELS]
    assert (node["lower"].values[0, 1], node["upper"].values[0, 1]) == (4.8, 5.2)
    assert node["lower"].values[0, 0] == pytest.approx(10.0 - 0.5 * NormalDist().inv_cdf(0.75))


def test_a_parameter_without_a_trace_or_interval_keeps_only_what_is_stored() -> None:
    node = to_datatree(_t1_without_traces())["uncertainty"].dataset
    assert np.isnan(node["lower"].values[:, 0]).all()
    assert node["lower"].values[0, 1] == 4.5
    assert node["upper"].values[1, 1] == 5.9736
    assert bool(node["upper_at_bound"].values[1, 1]) is True


def test_a_covariance_of_some_parameters_is_laid_out_on_the_parameter_axis() -> None:
    base = example_t0()
    covariance = Covariance(names=("width", "amplitude"), matrix=((0.0225, None), (-0.001, 0.04)))
    parameters = tuple(
        p.model_copy(update={"sigma": NoSigma(reason="not_estimated")}) if p.name == "center" else p
        for p in base.parameters
    )
    result = UncertaintyResult(
        method=base.method,
        parameters=parameters,
        covariance=covariance,
        diagnostics=base.diagnostics,
        verdict=base.verdict,
    )
    node = to_datatree(result)["uncertainty"].dataset
    matrix = node["covariance"].values
    assert matrix[0, 0] == 0.04
    assert matrix[2, 2] == 0.0225
    assert matrix[0, 2] == -0.001
    assert np.isnan(matrix[2, 0])
    assert np.isnan(matrix[1]).all()
    assert np.isnan(matrix[:, 1]).all()


def test_a_parameter_held_fixed_has_no_edges_and_its_reason() -> None:
    base = example_t0()
    parameters = (
        *base.parameters[:2],
        base.parameters[2].model_copy(update={"sigma": NoSigma(reason="fixed")}),
    )
    covariance = Covariance(names=("amplitude", "center"), matrix=((0.04, 0.002), (0.002, 0.01)))
    result = UncertaintyResult(
        method=base.method,
        parameters=parameters,
        covariance=covariance,
        diagnostics=base.diagnostics,
        verdict=base.verdict,
    )
    node = to_datatree(result)["uncertainty"].dataset
    assert np.isnan(node["lower"].values[:, 2]).all()
    assert np.isnan(node["sigma"].values[2])
    assert node["no_sigma_reason"].values[2] == "fixed"
    assert node["no_sigma_reason"].values[0] == ""


@pytest.mark.parametrize("case", ["t0", "t1", "t0_no_covariance"])
def test_the_verdict_is_exported_as_status_and_joined_reasons(case: str) -> None:
    attrs = to_datatree(CASES[case]).attrs
    verdict = CASES[case].verdict
    assert attrs["verdict_status"] == verdict.status
    assert attrs["verdict_reasons"] == ",".join(verdict.reasons)
    assert (attrs["verdict_reasons"] == "") is (not verdict.reasons)
    assert attrs["verdict_passed"] == ",".join(verdict.passed)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(uncertainty_results())
def test_every_result_exports_and_matches_in_memory(result: UncertaintyResult) -> None:
    _check_all(to_datatree(result), result)


def test_missing_extra_raises_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "xarray", None)
    with pytest.raises(ArvizExtraMissingError) as raised:
        to_datatree(example_t0())
    assert isinstance(raised.value, SpectraFitError)
    assert isinstance(raised.value, ImportError)
    assert "pip install 'spectrafit[arviz]'" in raised.value.next_step
    assert "xarray" in raised.value.problem
    assert "Next step:" in str(raised.value)
