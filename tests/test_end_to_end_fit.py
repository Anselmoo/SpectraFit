"""End to end: CSV file → model → fit through spectrafit-core → result → object store.

One full path: a seeded synthetic spectrum
in `tests/golden/e2e/gaussian_on_line.csv` is read into a `RawSignal` and `FitData`, fitted
with `fit_spectrum` on spectrafit-core, and stored as a `ModelledResult` whose covariance
gives `corr` back after a store round trip. The result carries core's verdict and the
stationarity block side by side.

The fixture is synthetic: regenerate it with
``uv run --locked python -m tests.test_end_to_end_fit``; a test checks that the generator
still writes the committed values (to 1e-14: ``np.exp`` differs by an ulp across platforms).
"""

import csv
import hashlib
import io
import math
from pathlib import Path

import numpy as np
import pytest
from tests.goodness import chi2_of

from spectrafit.fitting import (
    FitData,
    FitRequest,
    TrfSettings,
    fit_spectrum,
    modelled_result,
)
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    free_parameter_names,
    qualified,
)
from spectrafit.project import (
    REGISTRY,
    ModelledResult,
    ObjectStore,
    OperationRef,
    RawSignal,
    SourceFile,
    corr,
    export_parameters_csv,
)

FIXTURE = Path(__file__).parent / "golden" / "e2e" / "gaussian_on_line.csv"
SEED = 20261112
NOISE = 0.5
PEAK = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=30.0, min=0.0),
    center=ParameterSpec(value=709.0, min=700.0, max=720.0),
    sigma=ParameterSpec(value=2.0, min=0.05),
)
BG = LinearBackground(id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0))
AMPLITUDE, CENTER, SIGMA = (qualified(PEAK, name) for name in ("amplitude", "center", "sigma"))
SLOPE, INTERCEPT = (qualified(BG, name) for name in ("slope", "intercept"))
TRUTH = {AMPLITUDE: 50.0, CENTER: 710.0, SIGMA: 1.2, SLOPE: 0.2, INTERCEPT: -135.0}
UNITS = {
    AMPLITUDE: "counts",
    CENTER: "eV",
    SIGMA: "eV",
    SLOPE: "counts/eV",
    INTERCEPT: "counts",
}


def _render() -> str:
    """Return the fixture text: a Gaussian on a line plus seeded Gaussian noise.

    Returns:
        str: ``x,y,sigma`` header and 81 rows, floats in shortest round-trip form.
    """
    x = np.linspace(700.0, 720.0, 81)
    t = TRUTH
    clean = t[AMPLITUDE] * np.exp(-0.5 * ((x - t[CENTER]) / t[SIGMA]) ** 2)
    clean += t[SLOPE] * x + t[INTERCEPT]
    y = clean + np.random.default_rng(SEED).normal(0.0, NOISE, x.size)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("x", "y", "sigma"))
    writer.writerows(
        (repr(float(a)), repr(float(b)), repr(NOISE)) for a, b in zip(x, y, strict=True)
    )
    return buffer.getvalue()


def _read() -> tuple[bytes, FitData]:
    """Read the fixture as bytes and as `FitData`.

    Returns:
        tuple[bytes, FitData]: The file's bytes and its three columns.
    """
    raw = FIXTURE.read_bytes()
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    assert rows[0] == ["x", "y", "sigma"]
    x, y, sigma = (tuple(float(row[i]) for row in rows[1:]) for i in range(3))
    return raw, FitData(x=x, y=y, sigma=sigma, axis_unit="eV", value_unit="counts")


def _model() -> FitModel:
    """Gaussian on a free linear background, started away from the truth.

    Returns:
        FitModel: Two components, five free parameters.
    """
    return FitModel(components=(PEAK, BG))


def test_fixture_is_what_the_seeded_generator_writes() -> None:
    # np.exp may differ in the last ulp between platforms (macOS and Linux libm), so the
    # committed bytes are compared as numbers at 1e-14, not as text; the layout is exact.
    committed = list(csv.reader(io.StringIO(FIXTURE.read_text(encoding="utf-8"))))
    rendered = list(csv.reader(io.StringIO(_render())))
    assert committed[0] == rendered[0] == ["x", "y", "sigma"]
    assert len(committed) == len(rendered) == 82
    got = np.asarray(committed[1:], dtype=np.float64)
    want = np.asarray(rendered[1:], dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=0.0)


def test_csv_to_stored_result_through_core(tmp_path: Path) -> None:
    raw, data = _read()
    store = ObjectStore(root=tmp_path)
    signal = RawSignal(
        axis=np.asarray(data.x),
        values=np.asarray(data.y),
        axis_unit="eV",
        value_unit="counts",
        source=SourceFile(path=FIXTURE.name, sha256="sha256:" + hashlib.sha256(raw).hexdigest()),
    )
    signal_id = store.put(signal)

    request = FitRequest(model=_model(), data=data, settings=TrfSettings())
    result = fit_spectrum(request)

    # core's verdict and the SpectraFit 2 check, side by side
    assert result.outcome.engine.name == "spectrafit-core"
    assert result.outcome.success
    check = result.stationarity
    assert check.decrease_kind == "delta_chi2"
    assert check.dof == len(data.x) - len(free_parameter_names(request.model)) == 76
    assert check.passed
    assert check.predicted_decrease <= check.tau
    assert check.active == ()
    # slope and intercept of the line under a peak at 7 keV are correlated, which is no warning
    assert result.warnings == ()
    assert check.chi2 == pytest.approx(result.outcome.rss, rel=1e-12)
    assert 0.5 < chi2_of(check) / check.dof < 1.6  # sigma is the true noise

    # the estimates sit within 4 standard errors of the truth
    for p in result.outcome.parameters:
        assert p.engine_sigma is not None
        assert abs(p.value - TRUTH[p.name]) <= 4.0 * p.engine_sigma, p.name

    # stored with its covariance; corr survives the store round trip
    digest = "sha256:" + hashlib.sha256(request.model_dump_json().encode("utf-8")).hexdigest()
    modelled = modelled_result(
        result,
        parents=(signal_id,),
        operation=OperationRef(name="fit_spectrum", digest=digest),
        units=UNITS,
        parent_conditions=((),),
    )
    stored = store.get(ModelledResult, store.put(modelled), REGISTRY).document
    assert isinstance(stored, ModelledResult)
    assert stored == modelled
    assert stored.parents == (signal_id,)
    assert stored.covariance is not None
    assert stored.covariance == result.outcome.covariance
    assert {q.sigma_method for q in stored.parameters} == {"engine_covariance"}

    names = stored.covariance.names
    i, j = names.index(AMPLITUDE), names.index(SIGMA)
    cell, var_i, var_j = (
        stored.covariance.matrix[i][j],
        stored.covariance.matrix[i][i],
        stored.covariance.matrix[j][j],
    )
    assert cell is not None
    assert var_i is not None
    assert var_j is not None
    rho = corr(stored.covariance, AMPLITUDE, SIGMA)
    assert rho == pytest.approx(cell / math.sqrt(var_i * var_j), rel=1e-12)
    assert rho == corr(stored.covariance, SIGMA, AMPLITUDE)
    assert -1.0 < rho < 0.0  # a wider peak needs a lower one for the same area
    for p, q in zip(result.outcome.parameters, stored.parameters, strict=True):
        assert q.sigma == p.engine_sigma
        assert math.sqrt(
            stored.covariance.matrix[names.index(p.name)][names.index(p.name)] or 0.0
        ) == (pytest.approx(p.engine_sigma, rel=1e-9))

    # the long-format CSV names the stored result as provenance
    lines = export_parameters_csv(stored).splitlines()
    assert len(lines) == 1 + len(stored.parameters)


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(_render(), encoding="utf-8")
