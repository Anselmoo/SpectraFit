"""Golden numerics of the PrepSteps and of fits, held to `NUMERICS_EPOCH`.

`compute_results` runs every runnable PrepStep kind (shift_t0; mask with ranges inside and outside
and the Hampel median deglitch; smooth with all three smoothers and a masked short run; regrid;
merge with both weightings, on the union grid at the smallest or a given step and on an explicit
axis; combine as a difference, a scaled sum and a ratio masked below its floor; derivative by
central difference on a uniform and a non-uniform axis, with a short masked run, and by
Savitzky-Golay; despike by Hampel and by the three reference options on a signal with two planted
spikes; calibrate_velocity) through its pure step function on fixed synthetic signals built in
process, and keeps only numbers: values, sigma, axis, Birge ratios, masked indices, contribution
counts and the numbers of each step's report. Documents and content ids are not compared, since the
operation digest holds the epoch itself. Three fit cases fit a Lorentzian on a constant with
spectrafit-core: free, with the width held at a lower bound, and with the default lower bound of
the width on an axis with a finely sampled region. They keep the parameter values,
standard errors, residual sum of squares, verdict and message: the PrepSteps never call core, so
without them a core release or a new default bound that moves fit numbers would leave this golden
unchanged.

The inputs are platform-exact: PCG64 uniform doubles (`Generator.random`, an exact bit
stream) shaped with additions, multiplications, divisions and square roots only, which IEEE
754 rounds the same everywhere. So a difference between platforms comes from the step code
(BLAS, LAPACK, libm, SIMD), never from the inputs.

A prepare kind without a case here needs none: `new_kind_cases` runs the example call its own test
module holds, so a new filter edits no file of ``tools/``.

The golden (``tests/golden/numerics/prep.json``) holds `numerics_epoch` and, per platform
class, the results by case name. Floats are stored as `float.hex`, lossless for every float
but the payload and sign of a NaN, which is stored as ``nan``.

Platform class (`PlatformFacts.key`, defined in `spectrafit.project.platform` with `RTOL`, which
the replay verdict shares): the operating system (with the macOS major version on
darwin, whose Accelerate and libm ship with the OS, and the C library and version on Linux,
whose libm is glibc's), the machine architecture (``aarch64`` is written ``arm64``, ``amd64``
``x86_64``), the NumPy version and the BLAS name and version NumPy was built with. A lock
upgrade of NumPy is a new class: it is compared across classes, and its entry is added by
`renew` once it passes.

Tolerance (`check`): a case the golden holds for the current class must be bit for
bit the same. A case the current class lacks (every case, when the class is not
stored) is compared with every stored class that has it: every float, values and sigma
included, passes iff ``|a - b| <= RTOL * max(|a|, |b|)`` (no absolute tolerance, so a number
that should be zero but is not fails), NaN only against NaN, an infinity only against the
same infinity; masked indices, counts and labels exactly. A case some stored class has but
the results lack is a finding against that class; a case no stored class has is one finding;
a changed key or point is a finding. A golden at another epoch than the constant is a finding
before any number is compared. `margins` gives the worst ratio of difference to bound per
float field, which `main` prints when the current class is not stored so a CI log shows how
close a platform came to the bound.

`renew` refuses to change or remove a stored case of the golden file it reads unless
`NUMERICS_EPOCH` was bumped. It does not see the target branch's golden, so a case deleted by
hand returns with new values at the same epoch; `tools.check_golden_base` refuses that by comparing
the branch's golden with the merge base's. After a bump the golden holds the current class only (the
other classes are stale), and the golden pins of ``tests/test_operation_digest.py`` must be
re-pinned, since a bump changes every operation digest by design. The renewal after a bump also
writes a report of every held number it moved (`GoldenDiff`, ``prep-epoch-<N>.diff.json`` beside the
golden), which is committed with the golden. Without a bump `renew` writes the current class's entry
when `check` has no finding but new cases: that is how a new platform class gets its first entry and
how a new case (a new name; a new key in a stored case refuses) is pinned. A case added on one
platform is compared with the class that has it on every other platform until their own `renew` adds
it there.

Fit summaries (`FitGolden`, ``prep-fits.json`` beside the golden): four fits, one of
them from four starts that end in two optima, each kept as chi-square, parameters, standard errors
and the optimum every start reached. Within a class they are bit for bit the same. Across classes
the tolerance is the one for results, not `RTOL`: chi-square within a relative `CHI2_RTOL`,
every parameter within `THETA_SIGMAS` standard errors, and the same optimum for every start. The
first bound is the tighter one: near a minimum with chi-square c a step of d standard errors
raises it by d squared, so at c = 64 the relative 1e-10 is met only within d = 8e-5, which a
converged fit reaches. `main` checks and renews both files.

Core build record: the golden also holds ``core``, the version and
``core_sha`` of the spectrafit-core build the fit cases were last renewed with (`CoreBuild`,
read by `installed_core`). A number change can thus be traced to a core build, and
``tests/test_numerics_core_record.py`` fails when the installed core differs from the record
without a renewal. `renew` writes the installed build; it still refuses changed numbers
without an epoch bump, so a new core build that moves a held case is an epoch question.

Usage: ``python -m tools.numerics_golden [--golden PATH] [--renew]`` (``uv run poe
golden-renew`` renews the real golden).
"""

import json
import math
import sys
from collections.abc import Collection, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from spectrafit_core import _core

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.types import EngineOutcome
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    ParameterSpec,
)
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.prep.combine import Combine, CombineReport, combine_signals
from spectrafit.prep.derivative import (
    CentralDifference,
    Derivative,
    DerivativeReport,
    differentiate,
)
from spectrafit.prep.derivative import SavitzkyGolay as DerivativeSavitzkyGolay
from spectrafit.prep.despike import (
    Despike,
    DespikeMethod,
    DespikeReport,
    Hampel,
    RobustWhittaker,
    RunningMedian,
    Tukey3RS3R,
    despike_signal,
)
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.mask import (
    Mask,
    MaskReport,
    MedianDeglitch,
    NonFinite,
    Ranges,
    ValueRange,
    XRange,
    mask_points,
)
from spectrafit.prep.merge import Merge, MergeReport, UnionGrid, merge_signals
from spectrafit.prep.regrid import BinFactor, Regrid, RegridReport, regrid_signal
from spectrafit.prep.smooth import (
    GaussianKernel,
    MovingAverage,
    SavitzkyGolay,
    Smooth,
    Smoother,
    SmoothReport,
    smooth_signal,
)
from spectrafit.prep.time import ShiftT0, shift_t0
from spectrafit.prep.velocity import CalibrateVelocity
from spectrafit.project import hashing
from spectrafit.project.hashing import content_hash
from spectrafit.project.platform import (
    RTOL,
    PlatformFacts,
    platform_class,
    relative_offence,
    same_class,
)
from spectrafit.project.tiers import (
    OperationRef,
    PreparedSignal,
    RawSignal,
    SourceFile,
    birge_of,
    n_contrib_of,
    sigma_correlated_of,
)
from spectrafit.steps import registered_steps

# Defined in src; the golden tests and tools read them from here.
__all__ = ["RTOL", "PlatformFacts", "platform_class", "relative_offence"]

type HexFloat = Annotated[
    str, StringConstraints(pattern=r"^(?:-?(?:0x[01]\.[0-9a-f]+p[+-][0-9]+|inf)|nan)$")
]
"""A float as `float.hex` writes it: lossless, ``nan`` for every NaN."""

type Vector = npt.NDArray[np.float64]
"""A one-dimensional float64 array: an axis, values or sigma of a case's input or output."""
type FindingKind = Literal["epoch", "no_class", "missing_case", "extra_case", "shape", "changed"]
"""What a `Finding` reports; see `Finding.kind`."""

CHI2_RTOL: Final = 1e-10
"""Across classes chi-square may move this much relative to the larger one."""
THETA_SIGMAS: Final = 1e-3
"""Across classes a parameter may move this many of its standard errors."""
OPTIMUM_SIGMAS: Final = 0.1
"""Two ends of a fit are one optimum if no parameter differs by more standard errors than this."""

GOLDEN_PATH: Final = Path("tests/golden/numerics/prep.json")
"""The real golden, relative to the repository root."""
RENEW_COMMAND: Final = "uv run poe golden-renew"
"""The command that renews the real golden, named in findings and refusals."""
DIGEST_GOLDENS: Final = "tests/test_operation_digest.py"
"""The test file whose hand-written preimages and digests spell the epoch."""
USAGE: Final = "usage: python -m tools.numerics_golden [--golden PATH] [--renew]"
"""The usage line `main` prints on a wrong argument."""

_RE_PIN: Final = (
    f"; then re-pin the golden preimages and digests in {DIGEST_GOLDENS} at the new epoch"
)
_POINTS: Final = 64
_PLACEHOLDER: Final = "sha256:" + "0" * 64  # parent and operation of a prepared input
_SOURCE: Final = SourceFile(path="golden/input.dat", sha256=_PLACEHOLDER)
_INPUT_OPERATION: Final = OperationRef(name="golden_input", digest=_PLACEHOLDER)
_REASON: Final = "golden numerics case"
_PEAK: Final = (7108.0, 1.0)  # centre and half width in eV of every energy scan
_TIME_PEAK: Final = (2.0, 0.5)  # the same in ps for the time axis of shift_t0
_NARROW_PEAK: Final = (7107.5, 0.1)  # in eV, for a grid that is fine around it and coarse beyond


class CaseResult(BaseModel):
    """The numbers one case produced.

    Attributes:
        values (tuple[HexFloat, ...]): The output values, one per point.
        sigma (tuple[HexFloat, ...] | None): The output sigma, one per point, or None.
        floats (dict[str, tuple[HexFloat, ...]]): Every other float by name: ``axis``,
            ``birge`` and the report's numbers.
        counts (dict[str, tuple[int, ...]]): Integers by name: ``masked`` indices,
            ``n_contrib``, ``sigma_correlated`` (0 or 1) and the report's counts.
        labels (dict[str, tuple[str, ...]]): Words by name, e.g. the report's warnings.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    values: tuple[HexFloat, ...]
    sigma: tuple[HexFloat, ...] | None
    floats: dict[str, tuple[HexFloat, ...]]
    counts: dict[str, tuple[int, ...]]
    labels: dict[str, tuple[str, ...]]

    @model_validator(mode="after")
    def _sigma_per_value(self) -> Self:
        if self.sigma is not None and len(self.sigma) != len(self.values):
            message = "sigma needs one entry per value"
            raise ValueError(message)
        return self


class FitSummary(BaseModel):
    """What one fit found, as far as another platform class must find it too.

    Attributes:
        names (tuple[str, ...]): The parameters in model order.
        chi2 (HexFloat): The weighted residual sum of squares of the best optimum.
        theta (tuple[HexFloat, ...]): The parameter values there.
        sigma (tuple[HexFloat, ...]): Their standard errors; ``nan`` for a parameter without one.
        optima (tuple[int, ...]): For each start the optimum it reached, numbered by rising
            chi-square from 0; -1 for a start that did not converge.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    names: tuple[str, ...] = Field(min_length=1)
    chi2: HexFloat
    theta: tuple[HexFloat, ...]
    sigma: tuple[HexFloat, ...]
    optima: tuple[int, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_entry_per_name(self) -> Self:
        if not len(self.names) == len(self.theta) == len(self.sigma):
            message = "a fit summary needs one value and one standard error per name"
            raise ValueError(message)
        return self


class FitGolden(BaseModel):
    """The fit summaries of every platform class that renewed them.

    Attributes:
        numerics_epoch (int): `NUMERICS_EPOCH` they were taken at.
        classes (dict[str, dict[str, FitSummary]]): Platform class key to case name to summary.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerics_epoch: int = Field(ge=1)
    classes: dict[str, dict[str, FitSummary]]


class CoreBuild(BaseModel):
    """The spectrafit-core build behind the fit cases of a golden.

    Attributes:
        version (str): The installed distribution version, e.g. ``0.2.0a1``.
        core_sha (str): The 40-hex commit the core wheel was built from, as
            ``spectrafit_core._core.capabilities()`` reports it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    core_sha: str = Field(pattern=r"^[0-9a-f]{40}$")


class NumericsGolden(BaseModel):
    """The golden file: the epoch it was taken at and the results per platform class.

    Attributes:
        numerics_epoch (int): `NUMERICS_EPOCH` when the golden was renewed.
        classes (dict[str, dict[str, CaseResult]]): Platform class key to case name to result.
        core (CoreBuild | None): The core build of the last renewal; None in a golden that
            predates the record (older goldens stay valid at an unchanged epoch).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerics_epoch: int = Field(ge=1)
    classes: dict[str, dict[str, CaseResult]]
    core: CoreBuild | None = None


class Finding(BaseModel):
    """One way the results differ from the golden.

    Attributes:
        kind (FindingKind): ``epoch``: the golden is at another epoch; ``no_class``: it holds
            no results; ``missing_case`` and ``extra_case``; ``shape``: a field, key or length
            differs; ``changed``: numbers differ beyond the tolerance class.
        platform_class (str | None): The stored class the results were compared with; None
            for ``epoch``, ``no_class`` and an ``extra_case`` no stored class has.
        case (str | None): The case.
        field (str | None): The field or key within the case.
        detail (str): What differs, for a reader.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: FindingKind
    platform_class: str | None = None
    case: str | None = None
    field: str | None = None
    detail: str


class Margin(BaseModel):
    """The worst cross-class difference of one float field, in units of its bound.

    Attributes:
        platform_class (str): The stored class the results were compared with.
        case (str): The case.
        field (str): ``values``, ``sigma`` or a key of `CaseResult.floats`.
        ratio (float): The largest ``|a - b| / (RTOL * max(|a|, |b|))`` of the field; 0 when
            every point is equal, above 1 a finding, inf for NaN against a number or a changed
            infinity.
        index (int | None): The first point with that ratio; None when the ratio is 0.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    platform_class: str
    case: str
    field: str
    ratio: float = Field(ge=0.0)
    index: int | None = Field(default=None, ge=0)


class FieldDiff(BaseModel):
    """What an epoch bump did to one field of one held case.

    Attributes:
        platform_class (str): The class of the old golden the new numbers are compared with.
        case (str): The case.
        field (str): ``values``, ``sigma`` or a key of the case's floats, counts or labels.
        points (int): Entries the field held before the bump.
        changed (int): How many of them differ; every entry when the length changed or the field
            is new or gone.
        largest_relative (float | None): The largest ``|a - b| / max(|a|, |b|)`` of a float field;
            None for counts and labels, for another length, and where a NaN or an infinity stands
            against another number.
        before (str): The entry of the largest change as it was, floats in decimal; ``absent``
            if the field had none.
        after (str): The same entry now.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    platform_class: str
    case: str
    field: str
    points: int = Field(ge=0)
    changed: int = Field(ge=1)
    largest_relative: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    before: str
    after: str


class GoldenDiff(BaseModel):
    """The report a bump of `NUMERICS_EPOCH` ships: every held number it moved.

    Attributes:
        from_epoch (int): The epoch of the old golden.
        to_epoch (int): The epoch it was renewed at.
        platform_class (str): The class the new numbers were computed on.
        same_class (bool): True if the old golden held this class, so every difference counts;
            False if it was compared with other classes, where only one beyond `RTOL` counts.
        from_core (CoreBuild | None): The core build of the old golden.
        to_core (CoreBuild | None): The core build of the new one.
        unchanged (tuple[str, ...]): The held cases that kept their numbers.
        added (tuple[str, ...]): The cases no compared class held; an added case is no change.
        removed (tuple[str, ...]): The held cases that are no longer computed.
        fields (tuple[FieldDiff, ...]): Every changed field, by class, case and field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_epoch: int = Field(ge=1)
    to_epoch: int = Field(ge=1)
    platform_class: str
    same_class: bool
    from_core: CoreBuild | None
    to_core: CoreBuild | None
    unchanged: tuple[str, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    fields: tuple[FieldDiff, ...]

    @property
    def moved(self) -> bool:
        """Tell whether a held case changed or went away, the only reason for a bump.

        Returns:
            bool: False if every held case kept its numbers.
        """
        return bool(self.fields or self.removed)


class RenewRefusedError(SpectraFitError):
    """`renew` would rewrite changed results without a bump of `NUMERICS_EPOCH`.

    Attributes:
        findings (tuple[Finding, ...]): What changed; empty when the constant went down.
    """

    def __init__(
        self, problem: str, findings: Sequence[Finding] = (), next_step: str | None = None
    ) -> None:
        """Store the problem and the findings.

        Args:
            problem (str): Why the golden is not renewed.
            findings (Sequence[Finding]): What changed.
            next_step (str | None): What to do instead; None for the bump advice given when
                results changed.
        """
        super().__init__(
            problem,
            next_step
            or (
                "bump NUMERICS_EPOCH in src/spectrafit/project/hashing.py if the change is "
                f"intended, run {RENEW_COMMAND}, and re-pin the golden preimages and digests in "
                f"{DIGEST_GOLDENS} (a bump changes every operation digest); otherwise fix the "
                "change"
            ),
        )
        self.findings: tuple[Finding, ...] = tuple(findings)


def encode_float(value: float) -> str:
    """Write a float losslessly.

    Args:
        value (float): The float.

    Returns:
        str: `float.hex`; ``nan`` for every NaN.
    """
    return "nan" if math.isnan(value) else float(value).hex()


def decode_float(text: str) -> float:
    """Read a float `encode_float` wrote.

    Args:
        text (str): The text.

    Returns:
        float: The float.
    """
    return float.fromhex(text)


# ---------------------------------------------------------------- inputs and cases


def _encoded(array: Vector) -> tuple[str, ...]:
    return tuple(encode_float(float(x)) for x in array)


def _uniform(seed: int, points: int) -> Vector:
    return np.random.default_rng(seed).random(points)


def _noise(seed: int, points: int) -> Vector:
    # Irwin-Hall of four uniforms at unit variance: only operations IEEE 754 fully specifies
    rng = np.random.default_rng(seed)
    total = rng.random(points) + rng.random(points)
    total = total + rng.random(points)
    total = total + rng.random(points)
    return (total - 2.0) * math.sqrt(3.0)


def _axis(start: float, step: float, points: int = _POINTS) -> Vector:
    return start + step * np.arange(points, dtype=np.float64)


def _peak(axis: Vector, centre: float, width: float) -> Vector:
    # a Lorentzian, not a Gaussian: libm's exp may differ between platforms, division does not
    reduced = (axis - centre) / width
    return 10.0 + 5.0 / (1.0 + reduced * reduced)


def _sigma(seed: int, points: int) -> Vector:
    return 0.04 + 0.02 * _uniform(seed, points)


def _raw(
    axis: Vector, seed: int, *, peak: tuple[float, float] = _PEAK, with_sigma: bool = True
) -> RawSignal:
    sigma = _sigma(seed + 1, axis.size)
    values = _peak(axis, *peak)
    return RawSignal(
        axis=axis,
        values=values + sigma * _noise(seed, axis.size),
        sigma=sigma if with_sigma else None,
        axis_unit="ps" if peak == _TIME_PEAK else "eV",
        value_unit="a.u.",
        source=_SOURCE,
    )


def _prepared(
    raw: RawSignal, masked: tuple[int, ...], *, nan_at: int | None = None
) -> PreparedSignal:
    values = raw.values.copy()
    if nan_at is not None:
        values[nan_at] = math.nan
    return PreparedSignal(
        parents=(_PLACEHOLDER,),
        axis=raw.axis,
        values=values,
        sigma=raw.sigma,
        masked=masked,
        axis_unit=raw.axis_unit,
        value_unit=raw.value_unit,
        operation=_INPUT_OPERATION,
    )


def _velocity_case(axis: Vector) -> CaseResult:
    sample, iron = (_raw(axis, seed).model_copy(update={"axis_unit": "mm/s"}) for seed in (81, 91))
    source, reference = content_hash(sample), content_hash(iron)
    calibration = VelocityCalibration(
        reference=reference,
        gain=1.02,
        offset=0.05,
        gain_sigma=1e-3,
        offset_sigma=2e-3,
        correlation=0.0,
        resolved_lines=6,
    )
    step = CalibrateVelocity(source=source, reference=reference, calibration=calibration)
    return _signal_case(step.run({source: sample, reference: iron}.__getitem__).signal)


def _glitched(raw: RawSignal, spikes: Mapping[int, float]) -> RawSignal:
    values = raw.values.copy()
    for index, height in spikes.items():
        values[index] += height
    return raw.model_copy(update={"values": values})


def _signal_case(
    signal: PreparedSignal,
    floats: Mapping[str, tuple[float, ...]] | None = None,
    counts: Mapping[str, tuple[int, ...]] | None = None,
    labels: Mapping[str, tuple[str, ...]] | None = None,
) -> CaseResult:
    birge = birge_of(signal)
    numbers = {"axis": _encoded(signal.axis)}
    if birge is not None:
        numbers["birge"] = _encoded(birge)
    for name, extra in (floats or {}).items():
        numbers[name] = tuple(encode_float(x) for x in extra)
    return CaseResult(
        values=_encoded(signal.values),
        sigma=None if signal.sigma is None else _encoded(signal.sigma),
        floats=numbers,
        counts={
            "masked": signal.masked,
            "n_contrib": n_contrib_of(signal),
            "sigma_correlated": (int(sigma_correlated_of(signal)),),
            **(counts or {}),
        },
        labels=dict(labels or {}),
    )


def _mask_case(
    signal: RawSignal | PreparedSignal, *methods: Ranges | ValueRange | NonFinite | MedianDeglitch
) -> CaseResult:
    step = Mask(source=content_hash(signal), methods=methods, reason=_REASON)
    prepared, report = mask_points(step, signal)
    return _signal_case(prepared, *_mask_numbers(report))


def _mask_numbers(
    report: MaskReport,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[int, ...]], dict[str, tuple[str, ...]]]:
    floats: dict[str, tuple[float, ...]] = (
        {} if report.noise_floor is None else {"noise_floor": (report.noise_floor,)}
    )
    counts = {
        "n_total": (report.n_total,),
        "n_masked": (report.n_masked,),
        "n_already_masked": (report.n_already_masked,),
        "by_method": tuple(count for _, count in report.by_method),
    }
    return floats, counts, {"by_method": tuple(name for name, _ in report.by_method)}


def _smooth_case(
    signal: RawSignal | PreparedSignal,
    method: Smoother,
    mask_policy: Literal["raise", "per_segment"] = "raise",
    short_run: Literal["copy_unsmoothed", "mask"] = "copy_unsmoothed",
) -> CaseResult:
    step = Smooth(
        source=content_hash(signal), method=method, mask_policy=mask_policy, short_run=short_run
    )
    prepared, report = smooth_signal(step, signal)
    return _signal_case(prepared, *_smooth_numbers(report))


def _smooth_numbers(
    report: SmoothReport,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[int, ...]]]:
    floats = {
        "equivalent_fwhm_points": (report.equivalent_fwhm_points,),
        "equivalent_fwhm": (report.equivalent_fwhm,),
    }
    counts = {
        "n_segments": (report.n_segments,),
        "short_runs": tuple(end for run in report.short_runs for end in run),
    }
    return floats, counts


def _regrid_case(signal: RawSignal | PreparedSignal, step: Regrid) -> CaseResult:
    prepared, report = regrid_signal(step, signal)
    return _signal_case(prepared, *_regrid_numbers(report))


def _regrid_numbers(
    report: RegridReport,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[int, ...]]]:
    ratio = report.empirical_se_ratio
    counts = {
        "n_in": (report.n_in,),
        "n_out": (report.n_out,),
        "n_short_blocks": (report.n_short_blocks,),
        "n_masked_out": (report.n_masked_out,),
    }
    return ({} if ratio is None else {"empirical_se_ratio": (ratio,)}), counts


def _merge_case(
    *scans: RawSignal,
    min_contrib: int = 1,
    weighting: Literal["inverse_variance", "equal"] = "inverse_variance",
    grid: UnionGrid | UniformAxis | None = None,
) -> CaseResult:
    step = Merge(
        sources=tuple(content_hash(scan) for scan in scans),
        min_contrib=min_contrib,
        weighting=weighting,
        grid=grid or UnionGrid(),
    )
    prepared, report = merge_signals(step, scans)
    return _signal_case(prepared, *_merge_numbers(report))


def _combine_case(
    first: RawSignal,
    second: RawSignal,
    operation: Literal["difference", "sum", "ratio"],
    *,
    scale: float = 1.0,
    ratio_floor: float = 1e-9,
) -> CaseResult:
    step = Combine(
        source=content_hash(first),
        other=content_hash(second),
        operation=operation,
        scale=scale,
        ratio_floor=ratio_floor,
    )
    prepared, report = combine_signals(step, first, second)
    return _signal_case(prepared, *_combine_numbers(report))


def _derivative_case(
    signal: RawSignal | PreparedSignal,
    method: CentralDifference | DerivativeSavitzkyGolay,
    mask_policy: Literal["raise", "per_segment"] = "raise",
) -> CaseResult:
    step = Derivative(source=content_hash(signal), method=method, mask_policy=mask_policy)
    prepared, report = differentiate(step, signal)
    return _signal_case(prepared, *_derivative_numbers(report))


def _despike_case(signal: RawSignal | PreparedSignal, method: DespikeMethod) -> CaseResult:
    step = Despike(source=content_hash(signal), method=method)
    prepared, report = despike_signal(step, signal)
    return _signal_case(prepared, *_despike_numbers(report))


def _despike_numbers(
    report: DespikeReport,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[int, ...]]]:
    counts = {
        "n_flagged": (report.n_flagged,),
        "n_masked": (report.n_masked,),
        "n_already_masked": (report.n_already_masked,),
        "n_warnings": (len(report.warnings),),
    }
    return {"noise_floor": (report.noise_floor,)}, counts


def _derivative_numbers(
    report: DerivativeReport,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[int, ...]]]:
    counts = {
        "stencil_points": (report.stencil_points,),
        "n_segments": (report.n_segments,),
        "short_runs": tuple(end for run in report.short_runs for end in run),
    }
    return {}, counts


def _combine_numbers(
    report: CombineReport,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[int, ...]], dict[str, tuple[str, ...]]]:
    floats = {"overlap_lo": (report.overlap_lo,), "overlap_hi": (report.overlap_hi,)}
    counts = {"n_masked": (report.n_masked,), "n_below_floor": (report.n_below_floor,)}
    return floats, counts, {"covariance_note": (report.covariance_note,)}


def _merge_numbers(
    report: MergeReport,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[int, ...]], dict[str, tuple[str, ...]]]:
    regions = report.flagged_regions
    floats = {
        "flagged_x_lo": tuple(region.x_lo for region in regions),
        "flagged_x_hi": tuple(region.x_hi for region in regions),
    }
    if report.birge_global is not None:
        floats["birge_global"] = (report.birge_global,)
    counts = {
        "identical_grids": (int(report.identical_grids),),
        "n_contrib_min": (report.n_contrib_min,),
        "n_contrib_max": (report.n_contrib_max,),
        "flagged_scan": tuple(-1 if region.scan is None else region.scan for region in regions),
    }
    return floats, counts, {"warnings": report.warnings}


def _fitted(raw: RawSignal, peak: LorentzianPeak | GaussianPeak) -> EngineOutcome:
    """Fit one peak on a constant with spectrafit-core.

    Args:
        raw (RawSignal): The signal.
        peak (LorentzianPeak | GaussianPeak): The peak with its start values.

    Returns:
        EngineOutcome: What core found.
    """
    model = FitModel(components=(peak, ConstantBackground(id="bg", c=ParameterSpec(value=9.5))))
    data = FitData(
        x=tuple(raw.axis),
        y=tuple(raw.values),
        sigma=None if raw.sigma is None else tuple(raw.sigma),
        axis_unit=raw.axis_unit,
        value_unit=raw.value_unit,
    )
    return fit_spectrum(FitRequest(model=model, data=data)).outcome


def _uneven_axis() -> Vector:
    """Return an axis with steps of 0.0625 from 7106.75 to 7108.25 between steps of 4.

    Returns:
        Vector: 14 coarse steps on each side of 24 fine ones, so the median step is 4; every
            value is exact.
    """
    coarse = 4.0 * np.arange(1.0, 15.0)
    return np.concatenate([7106.75 - coarse[::-1], _axis(7106.75, 0.0625, 25), 7108.25 + coarse])


def _fit_case(raw: RawSignal, width: ParameterSpec) -> CaseResult:
    """Fit a Lorentzian on a constant with spectrafit-core and keep the numbers of the fit.

    Args:
        raw (RawSignal): The signal; its peak is a Lorentzian, so the model has no ``exp``.
        width (ParameterSpec): The width with its start and bound; without a ``min`` the request
            sets the default one from the axis.

    Returns:
        CaseResult: Parameter values in model order as `values`, their standard errors and
            the residual sum of squares as floats, the verdict as a count and the names and
            core's message as labels.
    """
    peak = LorentzianPeak(
        id="peak",
        amplitude=ParameterSpec(value=12.0, min=0.0),
        center=ParameterSpec(value=7107.6),
        sigma=width,
    )
    outcome = _fitted(raw, peak)
    stderr = tuple(
        math.nan if p.engine_sigma is None else p.engine_sigma for p in outcome.parameters
    )
    return CaseResult(
        values=tuple(encode_float(p.value) for p in outcome.parameters),
        sigma=None,
        floats={
            "stderr": tuple(encode_float(x) for x in stderr),
            "rss": (encode_float(outcome.rss),),
        },
        counts={"success": (int(outcome.success),)},
        labels={
            "names": tuple(p.name for p in outcome.parameters),
            "message": (outcome.message,),
        },
    )


def compute_results() -> dict[str, CaseResult]:
    """Run every case: each runnable PrepStep kind and three fits on fixed synthetic signals.

    Returns:
        dict[str, CaseResult]: The results by case name, sorted by name.
    """
    energy = _axis(7100.0, 0.25)
    raw = _raw(energy, 11)
    shift_input = _raw(_axis(-2.0, 0.125), 21, peak=_TIME_PEAK)
    shifted = shift_t0(ShiftT0(source=content_hash(shift_input), shift_ps=0.37), shift_input)
    third = _raw(energy, 51)
    shifted_run = third.values.copy()
    shifted_run[20:30] += 0.5  # about ten sigma: a run of high Birge ratio, from this scan
    third = third.model_copy(update={"values": shifted_run})
    short = _raw(_axis(7101.1, 0.3, 50), 61)
    cases = {
        "shift_t0": _signal_case(shifted),
        "mask_ranges": _mask_case(
            raw, Ranges(ranges=(XRange(lo=7102.0, hi=7103.0),)), ValueRange(hi=14.0)
        ),
        "mask_ranges_outside": _mask_case(
            raw, Ranges(ranges=(XRange(lo=7104.0, hi=7110.0),), where="outside")
        ),
        "mask_deglitch": _mask_case(
            _prepared(_glitched(raw, {12: 1.5, 50: -1.2}), (5,), nan_at=5),
            NonFinite(),
            MedianDeglitch(window_x=2.0),
        ),
        "smooth_moving_average": _smooth_case(raw, MovingAverage(window=5)),
        "smooth_savitzky_golay": _smooth_case(
            _prepared(raw, (30, 60)), SavitzkyGolay(window=9, polyorder=3), "per_segment"
        ),
        "smooth_short_run_mask": _smooth_case(
            _prepared(raw, (30, 34)),
            SavitzkyGolay(window=9, polyorder=3),
            "per_segment",
            "mask",
        ),
        "smooth_gaussian": _smooth_case(
            _raw(energy, 31, with_sigma=False), GaussianKernel(sigma_points=1.5)
        ),
        "regrid_linear": _regrid_case(
            raw,
            Regrid(
                source=content_hash(raw),
                method="linear",
                target=UniformAxis(start=7100.1, stop=7115.0, step=0.3),
            ),
        ),
        "regrid_bin_mean": _regrid_case(
            prepared := _prepared(raw, (7,)),
            Regrid(
                source=content_hash(prepared),
                method="bin_mean",
                target=BinFactor(factor=(3,)),
                edge="partial",
            ),
        ),
        "regrid_bin_sum": _regrid_case(
            raw,
            Regrid(source=content_hash(raw), method="bin_sum", target=BinFactor(factor=(4,))),
        ),
        "merge_identical": _merge_case(raw, _raw(energy, 41), third),
        "merge_equal": _merge_case(raw, _raw(energy, 41), third, weighting="equal"),
        "merge_union": _merge_case(raw, short, min_contrib=2),
        "merge_union_step": _merge_case(raw, short, grid=UnionGrid(step=0.2)),
        "merge_uniform_axis": _merge_case(
            raw, short, grid=UniformAxis(start=7100.17, stop=7115.6, step=0.2)
        ),
        "combine_difference": _combine_case(raw, short, "difference"),
        "combine_sum_scaled": _combine_case(raw, _raw(energy, 41), "sum", scale=0.5),
        "combine_ratio_floor": _combine_case(short, raw, "ratio", ratio_floor=12.0),
        "derivative_central_nonuniform": _derivative_case(
            _raw(energy + 0.03 * np.sin(7.0 * energy), 71), CentralDifference()
        ),
        "derivative_central_short_run": _derivative_case(
            _prepared(raw, (30, 33)), CentralDifference(), "per_segment"
        ),
        "derivative_savitzky_golay": _derivative_case(
            raw, DerivativeSavitzkyGolay(window=9, polyorder=3)
        ),
        "despike_hampel": _despike_case(
            _prepared(_glitched(raw, {12: 1.5, 50: -1.2}), (5,), nan_at=5), Hampel(window_x=2.0)
        ),
        "despike_running_median": _despike_case(
            _glitched(raw, {12: 1.5, 50: -1.2}), RunningMedian(window_x=1.0)
        ),
        "despike_tukey_3rs3r": _despike_case(_glitched(raw, {12: 1.5, 50: -1.2}), Tukey3RS3R()),
        "despike_robust_whittaker": _despike_case(
            _glitched(raw, {12: 1.5, 50: -1.2}), RobustWhittaker(window_x=1.0)
        ),
        "calibrate_velocity": _velocity_case(energy),
        "fit_lorentzian": _fit_case(raw, ParameterSpec(value=0.8, min=0.05)),
        "fit_lorentzian_width_at_bound": _fit_case(raw, ParameterSpec(value=1.5, min=1.3)),
        "fit_lorentzian_uneven_axis": _fit_case(
            _raw(_uneven_axis(), 111, peak=_NARROW_PEAK), ParameterSpec(value=0.8)
        ),
    }
    return dict(sorted({**cases, **new_kind_cases(cases)}.items()))


def new_kind_cases(written: Collection[str]) -> dict[str, CaseResult]:
    """Run the example call of every registered prepare kind that has no case of its own.

    Args:
        written (Collection[str]): The names of the written cases; each starts with its kind.

    Returns:
        dict[str, CaseResult]: The prepared signal of each example (`tests.step_examples`) by
            kind, on signals of this module; empty while every kind has a written case.

    Raises:
        TypeError: The step prepares no signal, or its test module holds no example.
    """  # noqa: DOC502  # by the helpers of tests.step_examples
    kinds = {step.kind for step in registered_steps() if step.unit == "prepare"}
    covered = {max(filter(name.startswith, kinds), key=len, default=name) for name in written}
    if kinds <= covered:
        return {}
    from tests.step_examples import (  # noqa: PLC0415  only a new kind needs the tests folder
        examples_of_new_kinds,
        signal_of,
        step_of,
    )

    energy = _axis(7100.0, 0.25)
    signals = {
        "a": _raw(energy, 11),
        "b": _raw(energy, 41),
        "k": _raw(_axis(-2.0, 0.125), 21, peak=_TIME_PEAK),
        "sample": _raw(energy, 81).model_copy(update={"axis_unit": "mm/s"}),
        "iron": _raw(energy, 91).model_copy(update={"axis_unit": "mm/s"}),
    }
    ids = {name: content_hash(signal) for name, signal in signals.items()}
    fetch = {ids[name]: signal for name, signal in signals.items()}.__getitem__
    cases: dict[str, CaseResult] = {}
    for kind, example in examples_of_new_kinds(covered).items():
        cases[kind] = _signal_case(signal_of(step_of(kind, example, ids).run(fetch)))
    return cases


def _same_optimum(one: EngineOutcome, other: EngineOutcome) -> bool:
    """Tell whether two ends of a fit are one optimum.

    Args:
        one (EngineOutcome): The end whose standard errors are the scale.
        other (EngineOutcome): Another end of the same model.

    Returns:
        bool: True if every parameter agrees within `OPTIMUM_SIGMAS` standard errors, or to a
            relative 1e-6 where it has none.
    """
    return all(
        abs(a.value - b.value)
        <= (1e-6 * abs(a.value) if a.engine_sigma is None else OPTIMUM_SIGMAS * a.engine_sigma)
        for a, b in zip(one.parameters, other.parameters, strict=True)
    )


def summarise(ends: Sequence[EngineOutcome]) -> FitSummary:
    """Reduce the ends of one fit from several starts to its best optimum and which start found it.

    Args:
        ends (Sequence[EngineOutcome]): One end per start; at least one converged.

    Returns:
        FitSummary: The summary.
    """
    optima: list[EngineOutcome] = []
    reached = [-1] * len(ends)
    converged = [i for i, end in enumerate(ends) if end.success]
    for start in sorted(converged, key=lambda i: ends[i].rss):
        end = ends[start]
        known = (k for k, optimum in enumerate(optima) if _same_optimum(optimum, end))
        reached[start] = next(known, len(optima))
        if reached[start] == len(optima):
            optima.append(end)
    best = optima[0]
    return FitSummary(
        names=tuple(p.name for p in best.parameters),
        chi2=encode_float(best.rss),
        theta=tuple(encode_float(p.value) for p in best.parameters),
        sigma=tuple(
            encode_float(math.nan if p.engine_sigma is None else p.engine_sigma)
            for p in best.parameters
        ),
        optima=tuple(reached),
    )


def _two_peaks(axis: Vector) -> RawSignal:
    """Make a signal with a high and a low peak, on which one fitted peak has two optima.

    Args:
        axis (Vector): The axis, 7100 to 7116 eV.

    Returns:
        RawSignal: Peaks of height 5 at 7104 eV and of height 3 at 7111 eV with noise.
    """
    high = _raw(axis, 101, peak=(7104.0, 0.7))
    low = (_peak(axis, 7111.0, 0.7) - 10.0) * 0.6
    return high.model_copy(update={"values": high.values + low})


def compute_fits() -> dict[str, FitSummary]:
    """Run the fits whose results are compared across platform classes.

    Returns:
        dict[str, FitSummary]: By case name: a free Lorentzian, one with its width held at a
            bound, a Gaussian on Lorentzian data (its ``exp`` is the platform's), and one peak
            fitted from four starts to a signal with two.
    """
    energy = _axis(7100.0, 0.25)
    raw, two = _raw(energy, 11), _two_peaks(energy)
    amplitude, centre = ParameterSpec(value=4.0, min=0.0), ParameterSpec(value=7107.6)
    width, held = ParameterSpec(value=0.8, min=0.05), ParameterSpec(value=1.5, min=1.3)
    free = LorentzianPeak(id="peak", amplitude=amplitude, center=centre, sigma=width)
    gaussian = GaussianPeak(id="peak", amplitude=amplitude, center=centre, sigma=width)
    starts = [
        free.model_copy(update={"center": ParameterSpec(value=value)})
        for value in (7103.6, 7111.4, 7104.4, 7110.6)
    ]
    return {
        "gaussian": summarise([_fitted(raw, gaussian)]),
        "lorentzian": summarise([_fitted(raw, free)]),
        "two_optima": summarise([_fitted(two, start) for start in starts]),
        "width_at_bound": summarise([_fitted(raw, free.model_copy(update={"sigma": held}))]),
    }


# ---------------------------------------------------------------- check and renew


def _float_detail(got: tuple[str, ...], ref: tuple[str, ...], *, bitwise: bool) -> str | None:
    if bitwise:
        differ = [i for i, (a, b) in enumerate(zip(got, ref, strict=True)) if a != b]
        if not differ:
            return None
        first = differ[0]
        return (
            f"{len(differ)} of {len(ref)} not bit for bit equal; first at {first}: "
            f"{got[first]} against {ref[first]}"
        )
    offences = [
        relative_offence(decode_float(a), decode_float(b)) for a, b in zip(got, ref, strict=True)
    ]
    beyond = [i for i, offence in enumerate(offences) if offence > 1.0]
    if not beyond:
        return None
    worst = max(beyond, key=lambda i: offences[i])
    return (
        f"{len(beyond)} of {len(ref)} beyond rtol {RTOL:g}; worst at {worst}: {got[worst]} "
        f"against {ref[worst]} ({offences[worst]:.3g} times the bound)"
    )


def _shape(stored: str, case: str, field: str | None, detail: str) -> Finding:
    return Finding(kind="shape", platform_class=stored, case=case, field=field, detail=detail)


def _same_keys[T](
    stored: str, case: str, got: Mapping[str, T], ref: Mapping[str, T]
) -> list[Finding]:
    if set(got) == set(ref):
        return []
    return [_shape(stored, case, None, f"keys {sorted(got)} against {sorted(ref)}")]


def _compare_floats(
    stored: str,
    case: str,
    got: Mapping[str, tuple[str, ...]],
    ref: Mapping[str, tuple[str, ...]],
    *,
    bitwise: bool,
) -> list[Finding]:
    findings = _same_keys(stored, case, got, ref)
    if findings:
        return findings
    for key in sorted(ref):
        if len(got[key]) != len(ref[key]):
            detail = f"{len(got[key])} entries against {len(ref[key])}"
            findings.append(_shape(stored, case, key, detail))
            continue
        detail = _float_detail(got[key], ref[key], bitwise=bitwise)
        if detail is not None:
            findings.append(
                Finding(kind="changed", platform_class=stored, case=case, field=key, detail=detail)
            )
    return findings


def _compare_exact[T](
    stored: str, case: str, got: Mapping[str, tuple[T, ...]], ref: Mapping[str, tuple[T, ...]]
) -> list[Finding]:
    findings = _same_keys(stored, case, got, ref)
    if findings:
        return findings
    return [
        Finding(
            kind="changed",
            platform_class=stored,
            case=case,
            field=key,
            detail=f"{got[key]} against {ref[key]}",
        )
        for key in sorted(ref)
        if got[key] != ref[key]
    ]


def _main_floats(case: CaseResult) -> dict[str, tuple[str, ...]]:
    return {"values": case.values, **({} if case.sigma is None else {"sigma": case.sigma})}


def _compare_case(
    stored: str, case: str, got: CaseResult, ref: CaseResult, *, bitwise: bool
) -> list[Finding]:
    return [
        *_compare_floats(stored, case, _main_floats(got), _main_floats(ref), bitwise=bitwise),
        *_compare_floats(stored, case, got.floats, ref.floats, bitwise=bitwise),
        *_compare_exact(stored, case, got.counts, ref.counts),
        *_compare_exact(stored, case, got.labels, ref.labels),
    ]


def _missing(results: Mapping[str, CaseResult], golden: NumericsGolden) -> list[Finding]:
    return [
        Finding(kind="missing_case", platform_class=stored, case=name, detail="not computed")
        for stored in sorted(golden.classes)
        for name in sorted(set(golden.classes[stored]) - set(results))
    ]


def _compare_names(
    results: Mapping[str, CaseResult],
    stored: str,
    cases: Mapping[str, CaseResult],
    names: Sequence[str],
    *,
    bitwise: bool,
) -> list[Finding]:
    return [
        finding
        for name in names
        if name in cases
        for finding in _compare_case(stored, name, results[name], cases[name], bitwise=bitwise)
    ]


def _extra(names: Sequence[str], golden: NumericsGolden) -> list[Finding]:
    detail = f"in no stored class; {RENEW_COMMAND} pins a new case without an epoch bump"
    return [
        Finding(kind="extra_case", case=name, detail=detail)
        for name in names
        if not any(name in cases for cases in golden.classes.values())
    ]


def _margin(
    stored: str, case: str, field: str, got: tuple[str, ...], ref: tuple[str, ...]
) -> Margin:
    offences = [
        relative_offence(decode_float(a), decode_float(b)) for a, b in zip(got, ref, strict=True)
    ]
    worst = max(offences, default=0.0)
    index = offences.index(worst) if worst > 0.0 else None
    return Margin(platform_class=stored, case=case, field=field, ratio=worst, index=index)


def margins(results: Mapping[str, CaseResult], golden: NumericsGolden) -> list[Margin]:
    """Return the worst cross-class ratio of every float field against every stored class.

    Only the cases and fields both sides have with the same length are measured; `check`
    reports the others as findings.

    Args:
        results (Mapping[str, CaseResult]): The results, `compute_results`.
        golden (NumericsGolden): The golden.

    Returns:
        list[Margin]: By stored class, case and field, sorted.
    """
    found: list[Margin] = []
    for stored in sorted(golden.classes):
        cases = golden.classes[stored]
        for name in sorted(set(cases) & set(results)):
            got, ref = results[name], cases[name]
            fields = (
                (_main_floats(got), _main_floats(ref)),
                (got.floats, ref.floats),
            )
            for mine, theirs in fields:
                found.extend(
                    _margin(stored, name, key, mine[key], theirs[key])
                    for key in sorted(set(mine) & set(theirs))
                    if len(mine[key]) == len(theirs[key])
                )
    return sorted(found, key=lambda margin: (margin.platform_class, margin.case, margin.field))


def _own_classes(golden: NumericsGolden, platform_class: str) -> list[str]:
    """List the stored keys that name the current class.

    Args:
        golden (NumericsGolden): The golden.
        platform_class (str): The current platform class key.

    Returns:
        list[str]: Sorted; more than one if a key of an older layout stands beside the current
            one (`spectrafit.project.platform.same_class`).
    """
    return [stored for stored in sorted(golden.classes) if same_class(stored, platform_class)]


def check(
    results: Mapping[str, CaseResult], golden: NumericsGolden, epoch: int, platform_class: str
) -> list[Finding]:
    """Compare results with the golden: bit for bit in the class, within `RTOL` across.

    Every case of every stored class must be computed, else ``missing_case`` names that
    class. A computed case the current class has is compared with it bit for bit. A computed
    case the current class lacks, or every case when the current class is not stored, is
    compared within `RTOL` with every stored class that has it: a case `renew` added on one
    platform passes on the others before they store it. A computed case no stored class has
    is one ``extra_case`` finding without a class, until `renew` pins it. A class stored under a
    key of an older layout is the current class if `same_class` says so.

    Args:
        results (Mapping[str, CaseResult]): The results, `compute_results`.
        golden (NumericsGolden): The golden.
        epoch (int): `NUMERICS_EPOCH`.
        platform_class (str): The current platform class key.

    Returns:
        list[Finding]: Empty when the results match; see the module docstring.
    """
    if golden.numerics_epoch != epoch:
        behind = golden.numerics_epoch < epoch
        action = (
            f"renew it with {RENEW_COMMAND}{_RE_PIN}"
            if behind
            else f"restore NUMERICS_EPOCH to {golden.numerics_epoch}; an epoch never goes back"
        )
        detail = (
            f"the golden is at numerics_epoch {golden.numerics_epoch}, "
            f"{'behind' if behind else 'ahead of'} NUMERICS_EPOCH {epoch}: {action}"
        )
        return [Finding(kind="epoch", detail=detail)]
    if not golden.classes:
        return [Finding(kind="no_class", detail=f"no results stored: run {RENEW_COMMAND}")]
    own = _own_classes(golden, platform_class)
    across = sorted(set(results).difference(*(golden.classes[stored] for stored in own)))
    findings = _missing(results, golden)
    for stored in own:
        cases = golden.classes[stored]
        findings += _compare_names(results, stored, cases, sorted(results), bitwise=True)
    for stored in sorted(set(golden.classes) - set(own)):
        findings += _compare_names(results, stored, golden.classes[stored], across, bitwise=False)
    return findings + _extra(across, golden)


def _exact_texts(case: CaseResult) -> dict[str, tuple[str, ...]]:
    return {
        **{f"counts.{key}": tuple(map(str, value)) for key, value in case.counts.items()},
        **{f"labels.{key}": value for key, value in case.labels.items()},
    }


def _entry_diff(
    old: tuple[str, ...], new: tuple[str, ...], *, floats: bool, bitwise: bool
) -> tuple[int, int, float | None] | None:
    """Compare the entries of one field.

    Args:
        old (tuple[str, ...]): The entries before, at least one of them or of ``new`` present.
        new (tuple[str, ...]): The entries now.
        floats (bool): Whether they are encoded floats.
        bitwise (bool): Count every difference; False counts a float only beyond `RTOL`.

    Returns:
        tuple[int, int, float | None] | None: How many differ, the index of the largest change
            and its relative size where it has one; None if none differs.
    """
    if len(old) != len(new):
        return max(len(old), len(new)), 0, None
    if not floats:
        differ = [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
        return (len(differ), differ[0], None) if differ else None
    offences = [
        relative_offence(decode_float(a), decode_float(b)) for a, b in zip(old, new, strict=True)
    ]
    differ = [
        i for i, offence in enumerate(offences) if (old[i] != new[i] if bitwise else offence > 1.0)
    ]
    if not differ:
        return None
    worst = max(differ, key=lambda i: offences[i])
    size = offences[worst] * RTOL
    return len(differ), worst, size if math.isfinite(size) else None


def _entry_text(entries: tuple[str, ...], index: int, *, floats: bool) -> str:
    if index >= len(entries):
        return "absent"
    return repr(decode_float(entries[index])) if floats else entries[index]


def _field_diffs(
    stored: str, name: str, old: CaseResult, new: CaseResult, *, bitwise: bool
) -> list[FieldDiff]:
    found: list[FieldDiff] = []
    sides = (
        (True, _main_floats(old) | old.floats, _main_floats(new) | new.floats),
        (False, _exact_texts(old), _exact_texts(new)),
    )
    for floats, before, after in sides:
        for field in sorted(before.keys() | after.keys()):
            was, now = before.get(field, ()), after.get(field, ())
            entry = _entry_diff(was, now, floats=floats, bitwise=bitwise)
            if entry is None and (field in before) == (field in after):
                continue
            changed, index, size = entry or (1, 0, None)
            found.append(
                FieldDiff(
                    platform_class=stored,
                    case=name,
                    field=field,
                    points=len(was),
                    changed=changed,
                    largest_relative=size,
                    before=_entry_text(was, index, floats=floats),
                    after=_entry_text(now, index, floats=floats),
                )
            )
    return found


def diff_goldens(old: NumericsGolden, new: NumericsGolden, platform_class: str) -> GoldenDiff:
    """Report what the numbers of one class did between two goldens.

    The class is compared with itself bit for bit if the old golden holds it. Otherwise it is
    compared with every class of the old golden, where a float counts as changed only beyond
    `RTOL`, because a smaller difference may be the machine's.

    Args:
        old (NumericsGolden): The golden before.
        new (NumericsGolden): The golden after; it holds ``platform_class``.
        platform_class (str): The class in ``new`` to report on.

    Returns:
        GoldenDiff: The report.
    """
    results = new.classes[platform_class]
    own = _own_classes(old, platform_class)
    compared = own or sorted(old.classes)
    held = {name for stored in compared for name in old.classes[stored]}
    fields = [
        diff
        for stored in compared
        for name, case in sorted(old.classes[stored].items())
        if name in results
        for diff in _field_diffs(stored, name, case, results[name], bitwise=bool(own))
    ]
    changed = {diff.case for diff in fields}
    return GoldenDiff(
        from_epoch=old.numerics_epoch,
        to_epoch=new.numerics_epoch,
        platform_class=platform_class,
        same_class=bool(own),
        from_core=old.core,
        to_core=new.core,
        unchanged=tuple(sorted(held & set(results) - changed)),
        added=tuple(sorted(set(results) - held)),
        removed=tuple(sorted(held - set(results))),
        fields=tuple(fields),
    )


def moved_a_held_case(old: NumericsGolden, new: NumericsGolden) -> bool:
    """Tell whether a bump from one golden to another rests on a changed held case.

    Classes both goldens hold decide alone. If they share none, as after a renewal on another
    platform or core build, every class of the new golden is compared across classes.

    Args:
        old (NumericsGolden): The golden before the bump.
        new (NumericsGolden): The golden after it.

    Returns:
        bool: True if a held case changed or went away in a compared class; an added case is no
            change.
    """
    shared = [key for key in sorted(new.classes) if _own_classes(old, key)]
    return any(diff_goldens(old, new, key).moved for key in shared or sorted(new.classes))


def diff_path(golden: Path, epoch: int) -> Path:
    """Name the report of a bump, beside its golden.

    Args:
        golden (Path): The golden file.
        epoch (int): The epoch it was renewed at.

    Returns:
        Path: E.g. ``prep-epoch-6.diff.json`` beside ``prep.json``.
    """
    return golden.with_name(f"{golden.stem}-epoch-{epoch}.diff.json")


def _theta_detail(got: FitSummary, ref: FitSummary) -> str | None:
    """Judge the parameters of two classes by their standard errors.

    Args:
        got (FitSummary): One summary.
        ref (FitSummary): The other, with the same names.

    Returns:
        str | None: The parameter that moved most, if any moved more than `THETA_SIGMAS` of the
            smaller standard error; one without a standard error on either side is held to a
            relative `CHI2_RTOL`, and one with an error on one side only fails.
    """
    worst, where = 0.0, ""
    for index, name in enumerate(got.names):
        a, b = decode_float(got.theta[index]), decode_float(ref.theta[index])
        sigmas = (decode_float(got.sigma[index]), decode_float(ref.sigma[index]))
        if a == b and math.isnan(sigmas[0]) == math.isnan(sigmas[1]):
            continue
        if all(map(math.isnan, sigmas)):
            bound = CHI2_RTOL * max(abs(a), abs(b))
        else:
            bound = THETA_SIGMAS * min(sigmas) if not any(map(math.isnan, sigmas)) else 0.0
        ratio = abs(a - b) / bound if bound > 0.0 else math.inf
        ratio = math.inf if math.isnan(ratio) else ratio
        if ratio > worst:
            worst = ratio
            where = f"{name}: {a!r} against {b!r} (sigma {sigmas[0]!r}, {sigmas[1]!r})"
    return f"{where}, {worst:.3g} times the bound" if worst > 1.0 else None


def compare_fits(got: FitSummary, ref: FitSummary) -> dict[str, str]:
    """Hold a fit of one platform class to the same fit of another.

    Args:
        got (FitSummary): One summary.
        ref (FitSummary): The other.

    Returns:
        dict[str, str]: What is out of tolerance, by field: ``names``, ``chi2``, ``theta`` and
            ``optima``; empty if the two are one result.
    """
    if got.names != ref.names:
        return {"names": f"{got.names} against {ref.names}"}
    found: dict[str, str] = {}
    a, b = decode_float(got.chi2), decode_float(ref.chi2)
    if a != b and not abs(a - b) <= CHI2_RTOL * max(abs(a), abs(b)):
        found["chi2"] = f"{a!r} against {b!r}, beyond rtol {CHI2_RTOL:g}"
    theta = _theta_detail(got, ref)
    if theta is not None:
        found["theta"] = theta
    if got.optima != ref.optima:
        found["optima"] = f"the starts reached {got.optima} against {ref.optima}"
    return found


def _fit_findings(
    stored: str, name: str, got: FitSummary | None, ref: FitSummary, *, bitwise: bool
) -> list[Finding]:
    if got is None:
        return [
            Finding(kind="missing_case", platform_class=stored, case=name, detail="not computed")
        ]
    if bitwise:
        details = {
            field: f"{getattr(got, field)} against {getattr(ref, field)}, not bit for bit equal"
            for field in FitSummary.model_fields
            if getattr(got, field) != getattr(ref, field)
        }
    else:
        details = compare_fits(got, ref)
    return [
        Finding(kind="changed", platform_class=stored, case=name, field=field, detail=detail)
        for field, detail in details.items()
    ]


def check_fits(
    fits: Mapping[str, FitSummary], golden: FitGolden, epoch: int, platform_class: str
) -> list[Finding]:
    """Compare fits with every stored class: bit for bit in their own, by `compare_fits` else.

    Args:
        fits (Mapping[str, FitSummary]): The summaries, `compute_fits`.
        golden (FitGolden): The stored ones.
        epoch (int): `NUMERICS_EPOCH`.
        platform_class (str): The class the fits were computed on.

    Returns:
        list[Finding]: Empty when the fits match every class.
    """
    if golden.numerics_epoch != epoch:
        detail = (
            f"the fit summaries are at numerics_epoch {golden.numerics_epoch}, not {epoch}: "
            f"renew them with {RENEW_COMMAND}"
        )
        return [Finding(kind="epoch", detail=detail)]
    return [
        finding
        for stored in sorted(golden.classes)
        for name, ref in sorted(golden.classes[stored].items())
        for finding in _fit_findings(
            stored, name, fits.get(name), ref, bitwise=same_class(stored, platform_class)
        )
    ]


def renew_fits(
    fits: Mapping[str, FitSummary], golden: FitGolden | None, epoch: int, platform_class: str
) -> FitGolden:
    """Return the fit summaries with those of the current class, by the rules of `renew`.

    Args:
        fits (Mapping[str, FitSummary]): The summaries, `compute_fits`.
        golden (FitGolden | None): The stored ones; None when there are none yet.
        epoch (int): `NUMERICS_EPOCH`.
        platform_class (str): The class the fits were computed on.

    Returns:
        FitGolden: The current class only after a bump, else every stored class too.

    Raises:
        RenewRefusedError: A stored fit changed or went missing at an unchanged epoch, or ``epoch``
            is below the stored one.
    """
    fresh = {platform_class: dict(sorted(fits.items()))}
    if golden is None or epoch > golden.numerics_epoch:
        return FitGolden(numerics_epoch=epoch, classes=fresh)
    findings = check_fits(fits, golden, epoch, platform_class)
    if findings:
        problem = f"{len(findings)} stored fit summaries do not match at NUMERICS_EPOCH {epoch}"
        raise RenewRefusedError(problem, findings)
    others = {
        stored: cases
        for stored, cases in golden.classes.items()
        if not same_class(stored, platform_class)
    }
    return FitGolden(numerics_epoch=epoch, classes=dict(sorted({**others, **fresh}.items())))


def fits_path(golden: Path) -> Path:
    """Name the file of the fit summaries, beside its golden.

    Args:
        golden (Path): The golden file.

    Returns:
        Path: E.g. ``prep-fits.json`` beside ``prep.json``.
    """
    return golden.with_name(f"{golden.stem}-fits.json")


def load_fits(path: Path) -> FitGolden | None:
    """Read a file of fit summaries.

    Args:
        path (Path): The file.

    Returns:
        FitGolden | None: The summaries; None when the file does not exist.
    """
    return FitGolden.model_validate_json(path.read_bytes()) if path.exists() else None


def installed_core() -> CoreBuild:
    """Read the installed spectrafit-core build.

    Returns:
        CoreBuild: The distribution version and the ``core_sha`` of
            ``spectrafit_core._core.capabilities()``.
    """
    capabilities = json.loads(_core.capabilities())
    return CoreBuild(version=version("spectrafit-core"), core_sha=capabilities["core_sha"])


def renew(
    results: Mapping[str, CaseResult],
    golden: NumericsGolden | None,
    epoch: int,
    platform_class: str,
    core: CoreBuild | None = None,
) -> NumericsGolden:
    """Return the golden renewed with the results of the current class.

    At the golden's epoch a new case is added, but a stored case is never changed or removed:
    every `check` finding but ``extra_case`` refuses. The stored cases have then passed
    `check` (bit for bit in a stored class, within `RTOL` otherwise), so writing the current
    class from ``results`` adds the new cases and keeps the stored numbers in their class. A
    new option branch therefore needs a new case name; a new key inside an existing case is
    a ``shape`` finding and refuses like a changed number.

    Args:
        results (Mapping[str, CaseResult]): The results, `compute_results`.
        golden (NumericsGolden | None): The golden; None when there is none yet.
        epoch (int): `NUMERICS_EPOCH`.
        platform_class (str): The current platform class key.
        core (CoreBuild | None): The core build to record; None keeps the golden's record
            (None without a golden).

    Returns:
        NumericsGolden: At ``epoch``. After a bump, or without a golden, it holds the current
            class only; at the golden's epoch it holds the stored classes with the current
            class set to ``results``, new cases included. An entry of the current class under a
            key of an older layout gives way to the new one, so no class is stored twice.

    Raises:
        RenewRefusedError: ``epoch`` is below the golden's, or it equals it and `check` has a
            finding other than ``extra_case``; its findings are those others.
    """
    fresh = {platform_class: dict(sorted(results.items()))}
    if golden is None or epoch > golden.numerics_epoch:
        return NumericsGolden(numerics_epoch=epoch, classes=fresh, core=core)
    if epoch < golden.numerics_epoch:
        problem = f"NUMERICS_EPOCH {epoch} is lower than the golden's {golden.numerics_epoch}"
        restore = f"restore NUMERICS_EPOCH to {golden.numerics_epoch}; an epoch never goes back"
        raise RenewRefusedError(problem, next_step=restore)
    findings = [
        finding
        for finding in check(results, golden, epoch, platform_class)
        if finding.kind != "extra_case"
    ]
    if findings:
        problem = (
            f"{len(findings)} stored results changed or went missing while NUMERICS_EPOCH "
            f"stayed at {epoch}; only a new case is added without a bump"
        )
        raise RenewRefusedError(problem, findings)
    own = _own_classes(golden, platform_class)
    others = {stored: cases for stored, cases in golden.classes.items() if stored not in own}
    return NumericsGolden(
        numerics_epoch=epoch,
        classes=dict(sorted({**others, **fresh}.items())),
        core=golden.core if core is None else core,
    )


def load_golden(path: Path) -> NumericsGolden | None:
    """Read a golden file.

    Args:
        path (Path): The file.

    Returns:
        NumericsGolden | None: The golden; None when the file does not exist.
    """
    if not path.exists():
        return None
    return NumericsGolden.model_validate_json(path.read_bytes())


def dump_golden(golden: NumericsGolden | FitGolden) -> bytes:
    """Write a golden as JSON with sorted keys, one entry per line, and a final newline.

    Args:
        golden (NumericsGolden | FitGolden): The golden, or the fit summaries beside it.

    Returns:
        bytes: The file's bytes.
    """
    text = json.dumps(golden.model_dump(mode="json"), indent=1, sort_keys=True, ensure_ascii=True)
    return (text + "\n").encode("ascii")


def render(finding: Finding) -> str:
    """Write a finding as one line.

    Args:
        finding (Finding): The finding.

    Returns:
        str: ``<kind> <class> <case>.<field>: <detail>``, the parts that are known.
    """
    where = ".".join(part for part in (finding.case, finding.field) if part is not None)
    parts = [] if finding.platform_class is None else [finding.platform_class]
    place = " ".join([*parts, where] if where else parts)
    return (
        f"{finding.kind} {place}: {finding.detail}"
        if place
        else f"{finding.kind}: {finding.detail}"
    )


def _renew_file(path: Path, results: Mapping[str, CaseResult], epoch: int, here: str) -> int:
    old = load_golden(path)
    try:
        renewed = renew(results, old, epoch, here, installed_core())
    except RenewRefusedError as error:
        print(error, file=sys.stderr)
        for finding in error.findings:
            print(render(finding))
        return 1
    data = dump_golden(renewed)
    if path.exists() and path.read_bytes() == data:
        print(f"{path}: unchanged at numerics_epoch {epoch} for {here}")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    bumped = old is not None and old.numerics_epoch < epoch
    print(f"{path}: written at numerics_epoch {epoch} for {here}{_RE_PIN if bumped else ''}")
    if old is not None and bumped:
        _write_diff(diff_path(path, epoch), diff_goldens(old, renewed, here))
    return 0


def _write_diff(path: Path, diff: GoldenDiff) -> None:
    """Write the report of a bump and say what moved.

    Args:
        path (Path): Where it goes; an earlier report of the same epoch is replaced.
        diff (GoldenDiff): The report.
    """
    path.write_text(diff.model_dump_json(indent=1) + "\n", encoding="utf-8")
    cases = sorted({field.case for field in diff.fields})
    print(
        f"{path}: numerics_epoch {diff.from_epoch} to {diff.to_epoch}, {len(cases)} held cases "
        f"changed ({', '.join(cases) or 'none'}), {len(diff.removed)} removed, "
        f"{len(diff.added)} added; commit it with the golden"
    )
    if not diff.moved:
        print(f"{path}: no held case changed, so tools.check_golden_base refuses this bump")


def _check_file(path: Path, results: Mapping[str, CaseResult], epoch: int, here: str) -> int:
    golden = load_golden(path)
    if golden is None:
        print(f"{path}: no golden; run {RENEW_COMMAND}")
        return 1
    findings = check(results, golden, epoch, here)
    for finding in findings:
        print(render(finding))
    own = [golden.classes[stored] for stored in _own_classes(golden, here)]
    across = golden.numerics_epoch == epoch and not own
    if across:
        _print_margins(margins(results, golden), here)
    if findings:
        return 1
    if across:
        how = "across platform classes"
    elif set(results) <= {name for cases in own for name in cases}:
        how = "bit for bit"
    else:
        how = "bit for bit, the cases this class lacks across platform classes"
    print(f"{path}: {len(results)} cases match {how} for {here}")
    return 0


def _renew_fits_file(path: Path, epoch: int, here: str) -> int:
    try:
        renewed = renew_fits(compute_fits(), load_fits(path), epoch, here)
    except RenewRefusedError as error:
        print(error, file=sys.stderr)
        for finding in error.findings:
            print(render(finding))
        return 1
    path.write_bytes(dump_golden(renewed))
    print(f"{path}: fit summaries of {len(renewed.classes)} classes, {here} renewed")
    return 0


def _check_fits_file(path: Path, epoch: int, here: str) -> int:
    golden = load_fits(path)
    if golden is None:
        print(f"{path}: no fit summaries; {RENEW_COMMAND} writes them")
        return 0
    findings = check_fits(compute_fits(), golden, epoch, here)
    for finding in findings:
        print(render(finding))
    if findings:
        return 1
    print(f"{path}: the fits of {here} match {', '.join(sorted(golden.classes)) or 'no class'}")
    return 0


def _print_margins(found: Sequence[Margin], here: str) -> None:
    for stored in sorted({margin.platform_class for margin in found}):
        print(f"worst |a - b| / (rtol {RTOL:g} max(|a|, |b|)) per field, {here} against {stored}:")
        for margin in found:
            if margin.platform_class == stored:
                at = "" if margin.index is None else f" at {margin.index}"
                print(f"  {margin.case}.{margin.field}: {margin.ratio:.3g}{at}")


def main(argv: Sequence[str]) -> int:
    """Check the golden, or renew it with ``--renew``; print what was found or done.

    The fit summaries beside the golden are checked or renewed with it; a refused golden leaves
    them alone. The epoch is read from `spectrafit.project.hashing` when this runs, not bound at
    import.

    Args:
        argv (Sequence[str]): Optional ``--golden PATH`` (default `GOLDEN_PATH`) and ``--renew``.

    Returns:
        int: 0 when the results match or the golden was renewed, 1 on a finding or a refused
            renewal, 2 on a usage error.
    """
    args, path, write = list(argv), GOLDEN_PATH, False
    while args:
        flag = args.pop(0)
        if flag == "--golden" and args:
            path = Path(args.pop(0))
        elif flag == "--renew" and not write:
            write = True
        else:
            print(USAGE, file=sys.stderr)
            return 2
    epoch, here, results = hashing.NUMERICS_EPOCH, platform_class(), compute_results()
    code = (_renew_file if write else _check_file)(path, results, epoch, here)
    if write and code:
        return code
    return max(
        code, (_renew_fits_file if write else _check_fits_file)(fits_path(path), epoch, here)
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
