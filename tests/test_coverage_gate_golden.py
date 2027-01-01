"""The cross-version theta golden of the coverage gate.

Theta may move by at most ``0.01 sigma`` between releases of the engine. This module holds that
bound to a stored record. It fits replicates 0 to 4 of every case whose bands the gate judges or
reports, with and without sigma, and compares each parameter's theta with
``tests/golden/coverage_gate/theta.json``: ``|theta_now - theta_golden| <= 0.01 sigma_golden``. Five
replicates against a record renewed at each numerics epoch show less than a comparison of every
estimate of an N = 2000 run would.

The fits go through the gate's public path only: `case_request` builds the data, the start and
the settings of a replicate, `fit_one` fits it, and `t0_current` reads the estimate and its
sigma off the result. `run_gate` runs the same three steps per replicate. The rows are rebuilt
here from `METHOD_T0_CURRENT` and the `Scaling` values with the rule that a case without a scaled
row skips it, since the gate keeps its default rows private; a test compares them with the rows
a real `run_gate` call reports. The other sigma methods read the same fits, so their rows add no
theta and are not stored.

The golden holds ``numerics_epoch``, the replicate count and base seed, the platform class that
produced it, and per fit (``<case>/<method_id>/<scaling>/<replicate>``) per free parameter the
theta and sigma as `float.hex`. The platform class is information only: the comparison is
cross-platform by design and never bitwise. Cases added later on another class are named with it in
``added_on``. `check` reports, as findings: an epoch other than
`NUMERICS_EPOCH`, a different set of fits or of parameters, a sigma present on one side only, and
a theta beyond ``0.01 sigma_golden``. A theta whose golden sigma is missing has no scale and must
equal the stored value exactly; no stored parameter is in that case today.

``uv run --locked python -m tests.test_coverage_gate_golden`` checks the real golden, and with
``--renew`` writes it. `renewed` follows `tools.numerics_golden.renew`: it writes a missing
golden or one behind `NUMERICS_EPOCH` and refuses a lower epoch. At the same epoch it adds the fits
of a new case and keeps every stored one as it is; it refuses any other finding.
"""

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, get_args

import pytest
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.project import hashing
from spectrafit.synthetic import (
    BASE_SEED,
    CASES,
    METHOD_T0_CURRENT,
    GateCase,
    MethodRow,
    Scaling,
    case_request,
    fit_one,
    run_gate,
    t0_current,
)
from tools import numerics_golden as ng

GOLDEN_PATH: Final = Path(__file__).resolve().parent / "golden" / "coverage_gate" / "theta.json"
"""The real golden."""
REPLICATES: Final = 5
"""Replicates 0 to REPLICATES - 1 of every case and row are stored."""
SIGMA_FRACTION: Final = 0.01
"""A theta may move by this fraction of the stored sigma."""
RENEW_COMMAND: Final = "uv run --locked python -m tests.test_coverage_gate_golden --renew"
"""The command that writes the golden, named in findings and refusals."""


class Entry(BaseModel):
    """One free parameter of one fit.

    Attributes:
        theta (ng.HexFloat): The estimate theta.
        sigma (ng.HexFloat | None): The square root of its covariance diagonal; None when the
            fit has none.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    theta: ng.HexFloat
    sigma: ng.HexFloat | None


type Fits = dict[str, dict[str, Entry]]
"""Fit key ``<case>/<method_id>/<scaling>/<replicate>`` to parameter name to its entry."""


class ThetaGolden(BaseModel):
    """The golden file.

    Attributes:
        numerics_epoch (int): `NUMERICS_EPOCH` when the golden was written.
        platform_class (str): The platform class that produced it; information only.
        base_seed (int): The base seed of the data and starts.
        replicates (int): How many replicates per case and row.
        fits (Fits): The stored estimates.
        added_on (dict[str, str]): The platform class of each case added at the same epoch by a
            class other than ``platform_class``; information only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerics_epoch: int = Field(ge=1)
    platform_class: str = Field(min_length=1)
    base_seed: int
    replicates: int = Field(ge=1)
    fits: Fits
    added_on: dict[str, str] = Field(default_factory=dict)


class RenewRefusedError(SpectraFitError):
    """`renewed` would change a stored golden without a bump of `NUMERICS_EPOCH`.

    Attributes:
        findings (tuple[str, ...]): What differs; empty when the constant went down.
    """

    def __init__(
        self, problem: str, findings: Sequence[str] = (), next_step: str | None = None
    ) -> None:
        """Store the problem and the findings.

        Args:
            problem (str): Why the golden is not written.
            findings (Sequence[str]): What differs.
            next_step (str | None): What to do instead; None for the bump advice.
        """
        super().__init__(
            problem,
            next_step
            or (
                "bump NUMERICS_EPOCH in src/spectrafit/project/hashing.py if the change is "
                f"intended and run {RENEW_COMMAND}; otherwise fix the change"
            ),
        )
        self.findings: tuple[str, ...] = tuple(findings)


def bands_cases() -> tuple[GateCase, ...]:
    """Return the cases whose bands the gate judges, or reports as for G3 and G7.

    Returns:
        tuple[GateCase, ...]: In report order.
    """
    return tuple(case for case in CASES if case.regime == "bands" or case.reports_bands)


def method_rows(case: GateCase) -> tuple[MethodRow, ...]:
    """Return the method rows the gate runs on a case.

    Args:
        case (GateCase): The case.

    Returns:
        tuple[MethodRow, ...]: ``t0_current`` with each scaling; the scaled row only where the
            case has one.
    """
    return tuple(
        MethodRow(method_id=METHOD_T0_CURRENT, scaling=scaling)
        for scaling in get_args(Scaling.__value__)
        if scaling == "absolute" or case.scaled_applicable
    )


def fit_key(case: GateCase, row: MethodRow, replicate: int) -> str:
    """Return the key of one fit in the golden.

    Args:
        case (GateCase): The case.
        row (MethodRow): The method row.
        replicate (int): The replicate.

    Returns:
        str: ``<case>/<method_id>/<scaling>/<replicate>``.
    """
    return f"{case.name}/{row.key}/{replicate}"


def compute_fits() -> Fits:
    """Fit replicates 0 to `REPLICATES` - 1 of every bands case and row.

    Returns:
        Fits: The estimate and sigma of every free parameter, by fit.
    """
    fits: Fits = {}
    for case in bands_cases():
        for row in method_rows(case):
            for replicate in range(REPLICATES):
                request = case_request(case.name, replicate, row.scaling)
                interval = t0_current(fit_one(request)).estimates[0]
                fits[fit_key(case, row, replicate)] = {
                    p.name: Entry(
                        theta=ng.encode_float(p.estimate),
                        sigma=None if p.sigma is None else ng.encode_float(p.sigma),
                    )
                    for p in interval.parameters
                }
    return fits


def golden_of(fits: Fits, epoch: int, here: str) -> ThetaGolden:
    """Wrap computed fits as a golden.

    Args:
        fits (Fits): `compute_fits`.
        epoch (int): `NUMERICS_EPOCH`.
        here (str): The platform class that produced the fits.

    Returns:
        ThetaGolden: At ``epoch``, with `BASE_SEED` and `REPLICATES`.
    """
    return ThetaGolden(
        numerics_epoch=epoch,
        platform_class=here,
        base_seed=BASE_SEED,
        replicates=REPLICATES,
        fits=dict(sorted(fits.items())),
    )


def _moved(now: Entry, golden: Entry) -> str | None:
    """Judge one theta against its stored entry.

    Args:
        now (Entry): The current entry.
        golden (Entry): The stored entry.

    Returns:
        str | None: A description when theta moved beyond ``SIGMA_FRACTION * sigma_golden``
            (exactly, where the golden has no sigma); None when it did not. A NaN always counts
            as moved.
    """
    theta_now, theta_golden = ng.decode_float(now.theta), ng.decode_float(golden.theta)
    if golden.sigma is None:
        return None if now.theta == golden.theta else f"{now.theta} against {golden.theta}"
    sigma = ng.decode_float(golden.sigma)
    bound = SIGMA_FRACTION * sigma
    moved = abs(theta_now - theta_golden)
    if moved <= bound:
        return None
    return f"moved {moved / sigma:.4g} sigma, bound {SIGMA_FRACTION:g}"


def _compare_parameters(
    key: str, now: Mapping[str, Entry], golden: Mapping[str, Entry]
) -> list[str]:
    """Compare the parameters of one fit.

    Args:
        key (str): The fit key.
        now (Mapping[str, Entry]): The current entries by parameter.
        golden (Mapping[str, Entry]): The stored entries by parameter.

    Returns:
        list[str]: One finding per difference; the parameter sets first, and only when they
            differ nothing else is compared.
    """
    if set(now) != set(golden):
        return [f"{key}: parameters {sorted(now)} against {sorted(golden)}"]
    findings: list[str] = []
    for name in sorted(golden):
        if (now[name].sigma is None) != (golden[name].sigma is None):
            side = "missing now" if now[name].sigma is None else "missing in the golden"
            findings.append(f"{key} {name}: sigma {side}")
            continue
        detail = _moved(now[name], golden[name])
        if detail is not None:
            findings.append(f"{key} {name}: {detail}")
    return findings


def check(now: Fits, golden: ThetaGolden, epoch: int) -> list[str]:
    """Compare current fits with the golden; see the module docstring.

    Args:
        now (Fits): `compute_fits`.
        golden (ThetaGolden): The stored record.
        epoch (int): `NUMERICS_EPOCH`.

    Returns:
        list[str]: One line per finding; empty when every theta is within ``0.01 sigma_golden``
            and the keys, sigma presence and epoch agree. The platform class is not compared.
    """
    if golden.numerics_epoch != epoch:
        behind = (
            f"the golden is at numerics_epoch {golden.numerics_epoch}, NUMERICS_EPOCH is {epoch}"
        )
        return [f"{behind}: run {RENEW_COMMAND} after a bump, or restore the constant"]
    findings = [f"{key}: not stored" for key in sorted(set(now) - set(golden.fits))]
    findings += [f"{key}: not computed" for key in sorted(set(golden.fits) - set(now))]
    for key in sorted(set(now) & set(golden.fits)):
        findings += _compare_parameters(key, now[key], golden.fits[key])
    return findings


def load_golden(path: Path) -> ThetaGolden | None:
    """Read a golden file.

    Args:
        path (Path): The file.

    Returns:
        ThetaGolden | None: The golden; None when the file does not exist.
    """
    if not path.exists():
        return None
    return ThetaGolden.model_validate_json(path.read_bytes())


def dump_golden(golden: ThetaGolden) -> bytes:
    """Write a golden as JSON with sorted keys, one entry per line, and a final newline.

    Args:
        golden (ThetaGolden): The golden.

    Returns:
        bytes: The file's bytes.
    """
    text = json.dumps(golden.model_dump(mode="json"), indent=1, sort_keys=True, ensure_ascii=True)
    return (text + "\n").encode("ascii")


def _extended(old: ThetaGolden, now: Fits, here: str) -> ThetaGolden:
    """Add the fits of new cases to a golden and keep every stored fit.

    Args:
        old (ThetaGolden): The stored golden; its own fits passed `check`.
        now (Fits): `compute_fits`.
        here (str): The platform class of the current run.

    Returns:
        ThetaGolden: ``old`` with the fits it lacked, and their cases in ``added_on`` where the
            class differs from the golden's.
    """
    new = {key: fit for key, fit in now.items() if key not in old.fits}
    cases = {key.split("/")[0] for key in new} if here != old.platform_class else set()
    return old.model_copy(
        update={
            "fits": dict(sorted({**old.fits, **new}.items())),
            "added_on": dict(sorted({**old.added_on, **dict.fromkeys(cases, here)}.items())),
        }
    )


def renewed(old: ThetaGolden | None, now: Fits, epoch: int, here: str) -> ThetaGolden:
    """Return the golden `--renew` leaves in place.

    Args:
        old (ThetaGolden | None): The stored golden; None when there is none.
        now (Fits): `compute_fits`.
        epoch (int): `NUMERICS_EPOCH`.
        here (str): The platform class of the current run.

    Returns:
        ThetaGolden: A new one for ``now`` when ``old`` is missing or behind ``epoch``; ``old``
            with the fits of new cases when it has none of theirs; otherwise ``old`` itself, which
            passed `check`.

    Raises:
        RenewRefusedError: ``epoch`` is below the golden's, or equals it and `check` has a
            finding other than a new case.
    """
    if old is None or epoch > old.numerics_epoch:
        return golden_of(now, epoch, here)
    if epoch < old.numerics_epoch:
        problem = f"NUMERICS_EPOCH {epoch} is lower than the golden's {old.numerics_epoch}"
        restore = f"restore NUMERICS_EPOCH to {old.numerics_epoch}; an epoch never goes back"
        raise RenewRefusedError(problem, next_step=restore)
    stored_cases = {key.split("/")[0] for key in old.fits}
    known = {key: fit for key, fit in now.items() if key.split("/")[0] in stored_cases}
    findings = check(known, old, epoch)
    if findings:
        problem = (
            f"{len(findings)} stored estimates changed or went missing while NUMERICS_EPOCH "
            f"stayed at {epoch}"
        )
        raise RenewRefusedError(problem, findings)
    return old if len(known) == len(now) else _extended(old, now, here)


def main(
    argv: Sequence[str], compute: Callable[[], Fits] = compute_fits, epoch: int | None = None
) -> int:
    """Check the golden, or write it with ``--renew``.

    Args:
        argv (Sequence[str]): Optional ``--golden PATH`` (default `GOLDEN_PATH`) and ``--renew``.
        compute (Callable[[], Fits]): Produces the current fits; the real fits by default.
        epoch (int | None): The epoch to hold the golden to; None reads `NUMERICS_EPOCH` now.

    Returns:
        int: 0 when the golden matches or was written, 1 on a finding or a refused renewal.
    """
    parser = argparse.ArgumentParser(prog="python -m tests.test_coverage_gate_golden")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--renew", action="store_true")
    args = parser.parse_args(list(argv))
    path = Path(args.golden)
    at = hashing.NUMERICS_EPOCH if epoch is None else epoch
    now, here, old = compute(), ng.platform_class(), load_golden(path)
    if not args.renew:
        if old is None:
            sys.stderr.write(f"{path}: no golden; run {RENEW_COMMAND}\n")
            return 1
        findings = check(now, old, at)
        sys.stdout.write("".join(f"{line}\n" for line in findings))
        sys.stdout.write(f"{path}: {len(findings)} findings\n")
        return 1 if findings else 0
    try:
        golden = renewed(old, now, at, here)
    except RenewRefusedError as error:
        sys.stderr.write(f"{error}\n")
        sys.stderr.write("".join(f"{line}\n" for line in error.findings))
        return 1
    if golden is old:
        sys.stdout.write(f"{path}: unchanged at numerics_epoch {at}\n")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dump_golden(golden))
    sys.stdout.write(f"{path}: written at numerics_epoch {at} for {here}\n")
    return 0


@pytest.fixture(scope="module")
def now() -> Fits:
    """Compute the current fits once for the module.

    Returns:
        Fits: `compute_fits`.
    """
    return compute_fits()


@pytest.fixture(scope="module")
def real() -> ThetaGolden:
    """Load the real golden.

    Returns:
        ThetaGolden: The stored record.
    """
    golden = load_golden(GOLDEN_PATH)
    assert golden is not None, f"no golden at {GOLDEN_PATH}: run {RENEW_COMMAND}"
    return golden


def _entry(golden: ThetaGolden, fit: str, name: str) -> Entry:
    return golden.fits[fit][name]


def _with_entry(golden: ThetaGolden, fit: str, name: str, entry: Entry | None) -> ThetaGolden:
    fits = {key: dict(parameters) for key, parameters in golden.fits.items()}
    if entry is None:
        del fits[fit][name]
    else:
        fits[fit][name] = entry
    return golden.model_copy(update={"fits": fits})


def _first(golden: ThetaGolden) -> tuple[str, str]:
    fit = min(golden.fits)
    return fit, min(golden.fits[fit])


def _shifted(golden: ThetaGolden, factor: float) -> ThetaGolden:
    """Return a copy whose first stored theta is moved by ``factor * sigma_golden``."""
    fit, name = _first(golden)
    entry = _entry(golden, fit, name)
    assert entry.sigma is not None
    theta = ng.decode_float(entry.theta) + factor * ng.decode_float(entry.sigma)
    moved = entry.model_copy(update={"theta": ng.encode_float(theta)})
    return _with_entry(golden, fit, name, moved)


def _through_file(golden: ThetaGolden, path: Path) -> ThetaGolden:
    path.write_bytes(dump_golden(golden))
    loaded = load_golden(path)
    assert loaded is not None
    return loaded


def test_theta_matches_the_golden(now: Fits, real: ThetaGolden) -> None:
    assert check(now, real, hashing.NUMERICS_EPOCH) == []


def test_golden_covers_every_fit_and_parameter(now: Fits, real: ThetaGolden) -> None:
    assert real.replicates == REPLICATES
    assert real.base_seed == BASE_SEED
    assert set(real.fits) == set(now)
    assert all(set(real.fits[key]) == set(now[key]) for key in now)
    assert len(now) == sum(len(method_rows(case)) for case in bands_cases()) * REPLICATES


def test_golden_file_is_canonical_hex(real: ThetaGolden) -> None:
    assert GOLDEN_PATH.read_bytes() == dump_golden(real)
    entries = [e for parameters in real.fits.values() for e in parameters.values()]
    assert all(float.hex(float.fromhex(e.theta)) == e.theta for e in entries)
    assert all(e.sigma is None or float.hex(float.fromhex(e.sigma)) == e.sigma for e in entries)


def test_golden_records_a_platform_class(real: ThetaGolden) -> None:
    assert real.platform_class.count("-") >= 2


def test_rows_are_the_rows_the_gate_runs() -> None:
    names = ("G1", "G5")
    result = run_gate(1, cases=list(names))
    for case in (c for c in bands_cases() if c.name in names):
        rows = {c.method_row for c in result.criteria if c.case == case.name}
        seen = {row for row in rows if row.startswith(f"{METHOD_T0_CURRENT}/")}
        assert seen == {row.key for row in method_rows(case)}
    assert {row.scaling for case in bands_cases() for row in method_rows(case)} == {
        "absolute",
        "scaled",
    }


@pytest.mark.parametrize(("factor", "passes"), [(0.005, True), (0.02, False), (-0.02, False)])
def test_a_shifted_theta_is_caught_through_a_file(
    now: Fits, real: ThetaGolden, tmp_path: Path, factor: float, *, passes: bool
) -> None:
    planted = _through_file(_shifted(real, factor), tmp_path / "theta.json")
    findings = check(now, planted, hashing.NUMERICS_EPOCH)
    fit, name = _first(real)
    assert (findings == []) is passes
    if not passes:
        assert len(findings) == 1
        assert findings[0].startswith(f"{fit} {name}: moved")


def test_a_different_platform_class_is_not_a_finding(now: Fits, real: ThetaGolden) -> None:
    other = real.model_copy(update={"platform_class": "elsewhere-x86_64-numpy0-none"})
    assert check(now, other, hashing.NUMERICS_EPOCH) == []


@pytest.mark.parametrize("delta", [-1, 1])
def test_an_epoch_other_than_the_constant_fails(now: Fits, real: ThetaGolden, delta: int) -> None:
    other = real.model_copy(update={"numerics_epoch": real.numerics_epoch + delta})
    findings = check(now, other, hashing.NUMERICS_EPOCH)
    assert len(findings) == 1
    assert "numerics_epoch" in findings[0]


def test_a_sigma_missing_in_the_golden_must_stay_missing(now: Fits, real: ThetaGolden) -> None:
    fit, name = _first(real)
    dropped = _entry(real, fit, name).model_copy(update={"sigma": None})
    findings = check(now, _with_entry(real, fit, name, dropped), hashing.NUMERICS_EPOCH)
    assert findings == [f"{fit} {name}: sigma missing in the golden"]


def test_a_sigma_missing_now_is_a_finding(now: Fits, real: ThetaGolden) -> None:
    fit, name = _first(real)
    lost = {**now, fit: {**now[fit], name: now[fit][name].model_copy(update={"sigma": None})}}
    assert check(lost, real, hashing.NUMERICS_EPOCH) == [f"{fit} {name}: sigma missing now"]


def test_a_theta_without_a_golden_sigma_must_be_equal(now: Fits, real: ThetaGolden) -> None:
    fit, name = _first(real)
    entry = _entry(real, fit, name).model_copy(update={"sigma": None})
    unscaled = _with_entry(real, fit, name, entry)
    lost = {**now, fit: {**now[fit], name: entry}}
    assert check(lost, unscaled, hashing.NUMERICS_EPOCH) == []
    moved = entry.model_copy(update={"theta": ng.encode_float(ng.decode_float(entry.theta) + 1e-9)})
    assert len(check(lost, _with_entry(unscaled, fit, name, moved), hashing.NUMERICS_EPOCH)) == 1


def test_a_nan_theta_is_a_finding(now: Fits, real: ThetaGolden) -> None:
    fit, name = _first(real)
    broken = {**now, fit: {**now[fit], name: now[fit][name].model_copy(update={"theta": "nan"})}}
    assert len(check(broken, real, hashing.NUMERICS_EPOCH)) == 1


def test_fit_and_parameter_key_sets_must_match_exactly(now: Fits, real: ThetaGolden) -> None:
    fit, name = _first(real)
    epoch = hashing.NUMERICS_EPOCH
    extra_fit = {**now, "G9/t0_current/absolute/0": now[fit]}
    assert check(extra_fit, real, epoch) == ["G9/t0_current/absolute/0: not stored"]
    short = {key: value for key, value in now.items() if key != fit}
    assert check(short, real, epoch) == [f"{fit}: not computed"]
    fewer = _with_entry(real, fit, name, None)
    findings = check(now, fewer, epoch)
    assert len(findings) == 1
    assert findings[0].startswith(f"{fit}: parameters")
    extra_parameter = {**now, fit: {**now[fit], "extra": now[fit][name]}}
    assert len(check(extra_parameter, real, epoch)) == 1


def test_renew_writes_a_missing_golden(now: Fits, tmp_path: Path) -> None:
    path = tmp_path / "sub" / "theta.json"
    assert main(["--golden", str(path), "--renew"], compute=lambda: now, epoch=3) == 0
    written = load_golden(path)
    assert written is not None
    assert written.numerics_epoch == 3
    assert written.platform_class == ng.platform_class()
    assert check(now, written, 3) == []


def test_renew_refuses_a_changed_value_at_the_same_epoch(
    now: Fits, real: ThetaGolden, tmp_path: Path
) -> None:
    path = tmp_path / "theta.json"
    path.write_bytes(dump_golden(_shifted(real, 0.02)))
    before = path.read_bytes()
    code = main(["--golden", str(path), "--renew"], compute=lambda: now, epoch=real.numerics_epoch)
    assert code == 1
    assert path.read_bytes() == before


def _without_case(golden: ThetaGolden, case: str) -> ThetaGolden:
    fits = {key: fit for key, fit in golden.fits.items() if not key.startswith(f"{case}/")}
    return golden.model_copy(update={"fits": fits})


def test_renew_adds_a_new_case_and_keeps_every_stored_fit(now: Fits, real: ThetaGolden) -> None:
    old = _without_case(real, "G1").model_copy(update={"added_on": {}})
    epoch = real.numerics_epoch
    other = renewed(old, now, epoch, "other-class-1")
    assert set(other.fits) == set(now)
    assert all(other.fits[key] == fit for key, fit in old.fits.items())
    assert all(other.fits[key] == now[key] for key in now if key.startswith("G1/"))
    assert (other.platform_class, other.added_on) == (old.platform_class, {"G1": "other-class-1"})
    assert renewed(old, now, epoch, old.platform_class).added_on == {}
    assert renewed(other, now, epoch, "third-class-1") is other


def test_renew_refuses_a_new_case_beside_a_changed_or_missing_fit(
    now: Fits, real: ThetaGolden
) -> None:
    epoch = real.numerics_epoch
    shifted = _shifted(_without_case(real, "G1"), 0.02)
    with pytest.raises(RenewRefusedError) as moved:
        renewed(shifted, now, epoch, "other-class-1")
    assert len(moved.value.findings) == 1
    gone = "G2/t0_current/absolute/0"
    fits = {key: fit for key, fit in real.fits.items() if key != gone}
    with pytest.raises(RenewRefusedError) as missing:
        renewed(real.model_copy(update={"fits": fits}), now, epoch, "other-class-1")
    assert missing.value.findings == (f"{gone}: not stored",)


def test_renew_keeps_a_passing_golden_and_its_platform_class(
    now: Fits, real: ThetaGolden, tmp_path: Path
) -> None:
    path = tmp_path / "theta.json"
    path.write_bytes(dump_golden(real))
    code = main(["--golden", str(path), "--renew"], compute=lambda: now, epoch=real.numerics_epoch)
    assert code == 0
    assert path.read_bytes() == dump_golden(real)


def test_renew_rewrites_after_a_bump_and_refuses_a_lower_epoch(
    now: Fits, real: ThetaGolden, tmp_path: Path
) -> None:
    path = tmp_path / "theta.json"
    path.write_bytes(dump_golden(_shifted(real, 0.02)))
    assert (
        main(["--golden", str(path), "--renew"], compute=lambda: now, epoch=real.numerics_epoch + 1)
        == 0
    )
    bumped = load_golden(path)
    assert bumped is not None
    assert bumped.numerics_epoch == real.numerics_epoch + 1
    assert check(now, bumped, real.numerics_epoch + 1) == []
    lower = main(["--golden", str(path), "--renew"], compute=lambda: now, epoch=real.numerics_epoch)
    assert lower == 1
    assert load_golden(path) == bumped


def test_check_mode_reports_a_missing_golden_and_a_finding(
    now: Fits, real: ThetaGolden, tmp_path: Path
) -> None:
    path = tmp_path / "theta.json"
    epoch = real.numerics_epoch
    assert main(["--golden", str(path)], compute=lambda: now, epoch=epoch) == 1
    path.write_bytes(dump_golden(real))
    assert main(["--golden", str(path)], compute=lambda: now, epoch=epoch) == 0
    path.write_bytes(dump_golden(_shifted(real, 0.02)))
    assert main(["--golden", str(path)], compute=lambda: now, epoch=epoch) == 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
