"""NIST StRD certified values through `fit_spectrum`.

Oracle. The NIST Statistical Reference Datasets (StRD): certified parameter values, standard
deviations and residual sums of squares, a US Government work in the public domain. The sixteen
files sit unmodified under ``tests/data/nist`` (bytes as fetched, CRLF line ends). Each file's
SHA-256 and source URL (``https://www.itl.nist.gov/div898/strd/{nls|lls}/data/LINKS/DATA/
<Name>.dat``) are pinned below. The certified values, the starts and the data are parsed from
the files themselves, never copied into this module.

Mapping onto shipped components. Each mapping is exact; none is an approximation:

- Eckerle4 (nls, higher difficulty), ``y = (b1/b2) exp(-((x-b3)/b2)^2/2)``: `GaussianPeak`
  with height A, centre c and width s; b1 = A s, b2 = s, b3 = c.
- Roszman1 (nls, average), ``y = b1 - b2 x - arctan(b3/(x-b4))/pi``: `LinearBackground` plus
  `ArctanStep` with its amplitude fixed at 1; b1 = intercept, b2 = -slope, b3 = step width,
  b4 = step centre.
- Norris (lls, lower), ``y = B0 + B1 x``: `LinearBackground`; B0 = intercept, B1 = slope.
- Pontius (lls, lower), ``y = B0 + B1 x + B2 x^2``: `QuadraticBackground` in vertex form
  ``a (x-h)^2 + k``; B0 = a h^2 + k, B1 = -2 a h, B2 = a.
- MGH09 (nls, higher), ``y = b1 (x^2 + b2 x) / (x^2 + b3 x + b4)``: `Mgh09Rational`; b1 to b4
  are amplitude, num_lin, den_lin, den_const.
- Misra1a (nls, lower) and BoxBOD (nls, higher), ``y = b1 (1 - exp(-b2 x))``:
  `SaturatingExponential`; b1 = amplitude, b2 = rate.
- Misra1b (nls, lower), ``y = b1 (1 - (1 + b2 x/2)^-2)``: `PowerSaturation`; b1 = amplitude,
  b2 = rate.
- Thurber (nls, higher) and Hahn1 (nls, average), cubic over cubic with denominator constant 1:
  `RationalCubic`; b1 to b4 are a0 to a3, b5 to b7 are b1 to b3.
- Kirby2 (nls, average), quadratic over quadratic: `RationalCubic` with a3 and b3 fixed at 0;
  b1 to b3 are a0 to a2, b4 and b5 are b1 and b2.

These seven are the identity map on the free parameters, so their standard errors are the
engine's own. Five more need a reparametrisation, exact as the ones above:

- Misra1d (nls, average), ``y = b1 b2 x / (1 + b2 x)``: `RationalCubic` with a0, a2, a3, b2,
  b3 fixed at 0; b1 = a1 / d, b2 = d, with d the denominator's b1.
- MGH17 (nls, average), ``y = b1 + b2 exp(-b4 x) + b3 exp(-b5 x)``: `ConstantBackground` c
  plus two `SaturatingExponential` (A1, r1), (A2, r2); b1 = c + A1 + A2, b2 = -A1, b3 = -A2,
  b4 = r1, b5 = r2.
- Gauss1, Gauss2 (lower), Gauss3 (average), ``y = b1 exp(-b2 x) + b3 exp(-(x-b4)^2/b5^2) +
  b6 exp(-(x-b7)^2/b8^2)``: `ConstantBackground` tied to ``-A`` by a `RatioTie`, plus a
  `SaturatingExponential` (A, r) and two `GaussianPeak`; b1 = -A, b2 = r, b3 to b5 and b6 to b8
  are height, centre and ``sqrt(2) sigma`` of each Gaussian.

The Model line of every other nonlinear StRD set was read (Bennett5, Chwirut1-2, DanWood,
ENSO, MGH10, Misra1c, Nelson, Rat42, Rat43): none is expressible exactly by the shipped
components, so those still wait. Lanczos1-3, three decays, are expressible as for
Gauss1-3 (one tied constant per decay) but are not vendored: measured once, they miss the bars
(Lanczos1 RSS 1.4e-25 is at rounding level, RSS LRE 2.7 to 4.3; Lanczos2 start2 value LRE 5.7;
Lanczos3 start1 value LRE 5.4, stderr LRE 4.2 to 5.0).

Roszman1 needs ``x - b4 < 0`` and ``b3 > 0`` over the data. Then
``-arctan(b3/(x-b4))/pi = 1/2 + arctan((x-b4)/b3)/pi``, the arctan step with amplitude 1. Both
conditions are asserted at the certified and at the fitted values. Standard errors of a mapped
parameter come from the delta method, ``J C J^T``, with ``J`` the Jacobian of the map. The
delta method is exact for the linearised covariance that NIST certifies.

Settings. Every fit runs with ``sigma=None``, so the engine returns the scaled covariance
``s^2 (J^T J)^-1`` with ``s^2 = RSS/dof``, the quantity NIST certifies. The solver is ``trf``
and ``lm`` (both are asserted), with tolerance ``1e-15`` and at most 1000 iterations. 1e-15 is
the tightest stopping rule, the same value as the scipy oracle's ``ORACLE_TOLERANCE``
(tests/oracle/engine_scipy.py). The StRD certify the optimum, not one solver's default stopping
point. Users run the defaults, so the start2 bars are asserted at ``TrfSettings()`` and
``LmSettings()`` as well, at the end of this module.

Starts. Eckerle4 and Roszman1 use NIST start1 and start2 from the file. Norris and Pontius have
no NIST starts. Norris starts at slope 1, intercept 0, the identity line. Pontius starts at the
certified vertex rounded to one significant figure, (a, h, k) = (-3e-15, 1e8, 40). This is a
stated rule, not a start chosen because it passes. The vertex form is sensitive to the start.
At tolerance 1e-15, the smallest value LRE was 11.4 from the vertex times (1.3, 0.7, 1.3), 6.7
from (1.3, 1.3, 1.3) and 7.3 from (0.7, 0.7, 0.7).

Metric. LRE = -log10(|est - cert| / |cert|), and -log10(|est|) when cert = 0. It is infinite
for an exact match. The bars: values and RSS LRE >= 6, stderr LRE >= 4.

Tolerance class. These are threshold assertions, not bitwise pins, so they hold across platform
classes. Measured on macOS arm64 (macOS 27.2, Python 3.13.12, numpy 2.5.4, scipy 1.18.1,
spectrafit-core 0.1.3), trf and lm identical:

| Set, start | value LRE | stderr LRE | RSS LRE |
|---|---|---|---|
| Eckerle4 start2 | 10.6, 10.7, 11.1 | 10.4, 10.7, 10.6 | 10.7 |
| Eckerle4 start1, s >= 0.1 | 10.5, 11.2, 11.1 | 10.5, 11.1, 11.0 | 10.7 |
| Eckerle4 start1, bound removed | -0.3, -0.3, 11.1 (mirror) | 10.3, 10.3, 10.3 | 10.7 |
| Roszman1 start1 | 10.5, 9.8, 11.0, 10.1 | 12.1, 10.8, 11.1, 10.2 | 12.2 |
| Roszman1 start2 | 11.6, 10.9, 10.9, 12.0 | 11.1, 11.0, 12.7, 10.9 | 12.2 |
| Norris | 11.6, 14.5 | 14.7, 15.4 | 14.9 |
| Pontius | 8.1, 10.8, 9.0 | 7.3, 7.0, 7.0 | 11.1 |

The twelve sets of the NIST kernels, measured on Linux x86-64 (glibc 2.35, Python 3.13.13,
numpy 2.5.5, scipy 1.18.1, spectrafit-core 0.2.0a1), trf and lm identical:

| Set, start | value LRE | stderr LRE | RSS LRE |
|---|---|---|---|
| MGH09 start1 | 9.3, 7.9, 8.5, 8.1 | 8.5, 8.1, 8.2, 8.1 | 11.6 |
| MGH09 start2 | 9.0, 7.7, 8.2, 7.9 | 8.3, 7.8, 7.9, 7.9 | 11.6 |
| Misra1a start1 | 9.5, 9.4 | 9.1, 10.5 | 10.5 |
| Misra1a start2 | 10.7, 10.4 | 10.1, 12.8 | 10.5 |
| Misra1b start1 | 10.0, 10.0 | 9.8, 10.8 | 11.3 |
| Misra1b start2 | 8.1, 8.0 | 7.8, 8.8 | 11.3 |
| BoxBOD start1 | 0.7, -2.3 (plateau) | not given | -0.9 |
| BoxBOD start2 | 9.8, 9.2 | 9.3, 9.1 | 10.4 |
| Thurber start1 | 10.3, 8.9, 8.6, 8.4, 8.7, 8.7, 8.4 | 10.3, 7.7, 7.7, 7.7, 7.7, 7.7, 7.7 | 11.2 |
| Thurber start2 | 10.2, 8.0, 7.7, 7.6, 8.0, 7.9, 7.2 | 8.6, 6.6, 6.6, 6.6, 6.6, 6.6, 6.5 | 11.2 |
| Hahn1 start1 | 10.2,10.3,10.8,10.0,11.5,10.9,10.4 | 11.4,10.7,10.5,11.5,11.1,10.3,11.4 | 10.6 |
| Hahn1 start2 | 10.4,10.5,11.1,10.2,11.8,11.2,10.6 | 12.3,10.6,10.6,12.2,11.3,10.4,11.2 | 10.6 |
| Kirby2 start1 | 9.4, 9.5, 9.7, 9.5, 9.9 | 10.2, 9.9, 9.8, 9.7, 10.0 | 11.6 |
| Kirby2 start2 | 7.4, 7.5, 7.8, 7.5, 8.1 | 8.2, 7.9, 7.8, 7.7, 7.9 | 11.6 |
| Misra1d start1 | 12.6, 12.8 | 11.2, 11.1 | 11.2 |
| Misra1d start2 | 9.4, 9.4 | 9.1, 10.0 | 11.2 |
| MGH17 start1 | 11.2, 10.5, 10.4, 10.9, 10.6 | 10.6, 9.9, 10.1, 10.3, 10.9 | 11.5 |
| MGH17 start2 | 10.2, 8.9, 8.8, 9.4, 9.4 | 10.2, 8.3, 8.3, 8.7, 9.0 | 11.5 |
| Gauss1 start1 | 10.6 (smallest of 8) | 10.6 (smallest of 8) | 11.6 |
| Gauss1 start2 | 10.6 (smallest of 8) | 10.5 (smallest of 8) | 11.6 |
| Gauss2 start1 | 9.9 (smallest of 8) | 9.8 (smallest of 8) | 10.6 |
| Gauss2 start2 | 10.3 (smallest of 8) | 10.5 (smallest of 8) | 10.6 |
| Gauss3 start1 | 10.5 (smallest of 8) | 10.5 (smallest of 8) | 11.0 |
| Gauss3 start2 | 10.4 (smallest of 8) | 10.4 (smallest of 8) | 11.0 |

Finding: from start1 with the width bound removed, Eckerle4 converges to the mirror solution
``(b1, b2) -> (-b1, -b2)``. That is the same curve with a negative width. The engine reports
success and the stationarity check passes; the shown warning ``nonpositive_width`` tells the user.
A width without a stated bound has a default one, and start1 then meets every bar, as
with the scenario width bound ``s >= 0.1``; both are inactive at the certified b2 of about 4.1.

Finding: from start1 ``(1, 1)``, BoxBOD stops where the rate is so large that the model is the
constant mean of the data (RSS 9771.5 against the certified 1168.0). The engine reports success and
the stationarity check passes, since both follow a slope that has vanished. The fit says that it did
not converge: ``stopped_on_plateau`` names the rate, the typed signal of non-convergence. No
bound is added to rescue it, and the fitted values are not changed.
"""

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, Literal, get_args

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    FitSettings,
    LmSettings,
    PlateauWarning,
    TrfSettings,
    fit_spectrum,
)
from spectrafit.fitting.types import Solver
from spectrafit.model.components import (
    ArctanStep,
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    Mgh09Rational,
    ParameterSpec,
    PowerSaturation,
    QuadraticBackground,
    RationalCubic,
    RatioTie,
    SaturatingExponential,
    component_parameters,
    qualified,
)

type Vector = npt.NDArray[np.float64]
type Procedure = Literal["nls", "lls"]
type DatasetName = Literal[
    "Eckerle4",
    "Roszman1",
    "Norris",
    "Pontius",
    "MGH09",
    "Misra1a",
    "Misra1b",
    "BoxBOD",
    "Thurber",
    "Hahn1",
    "Kirby2",
    "Misra1d",
    "MGH17",
    "Gauss1",
    "Gauss2",
    "Gauss3",
]
type Start = Literal["start1", "start2"]
type IdentitySet = Literal["MGH09", "Misra1a", "Misra1b", "BoxBOD", "Thurber", "Hahn1", "Kirby2"]
type GaussSet = Literal["Gauss1", "Gauss2", "Gauss3"]
type CoreSet = IdentitySet | GaussSet | Literal["Misra1d", "MGH17"]

NIST_DIR: Final = Path(__file__).parent / "data" / "nist"
VALUE_LRE: Final = 6.0
RSS_LRE: Final = 6.0
STDERR_LRE: Final = 4.0
TIGHT: Final[dict[Solver, FitSettings]] = {
    "trf": TrfSettings(convergence_tolerance=1e-15, iteration_limit=1000),
    "lm": LmSettings(convergence_tolerance=1e-15, iteration_limit=1000),
}
SOLVERS: Final[tuple[Solver, ...]] = ("trf", "lm")
WIDTH_MIN: Final = 0.1
NORRIS_START: Final = (0.0, 1.0)
PONTIUS_START: Final = (-3e-15, 1e8, 40.0)


class NistFile(BaseModel):
    """One vendored StRD file and where it came from.

    Attributes:
        name (DatasetName): Dataset name, also the file stem.
        procedure (Procedure): ``nls`` (nonlinear) or ``lls`` (linear); the URL directory.
        sha256 (str): SHA-256 of the file bytes as fetched.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: DatasetName
    procedure: Procedure
    sha256: str

    @property
    def url(self) -> str:
        """Give the NIST source URL of the file.

        Returns:
            str: ``https://www.itl.nist.gov/div898/strd/<procedure>/data/LINKS/DATA/<name>.dat``.
        """
        return (
            f"https://www.itl.nist.gov/div898/strd/{self.procedure}/data/LINKS/DATA/{self.name}.dat"
        )

    @property
    def path(self) -> Path:
        """Give the vendored copy.

        Returns:
            Path: ``tests/data/nist/<name>.dat``.
        """
        return NIST_DIR / f"{self.name}.dat"


FILES: Final[dict[DatasetName, NistFile]] = {
    f.name: f
    for f in (
        NistFile(
            name="Eckerle4",
            procedure="nls",
            sha256="8ec2133b29a0a7cecbfccd51f7c61ee432f73c460bf5ce7106d672642e57a61e",
        ),
        NistFile(
            name="Roszman1",
            procedure="nls",
            sha256="fb526231ae6b02929e3de54e072e259b3d87424089abd4b1015ffb946b1e0ab0",
        ),
        NistFile(
            name="Norris",
            procedure="lls",
            sha256="5ab6906c68a9c4b2eb1661c0cd7d2a09f5a469a6d4e05b6b691f190f5f7b944f",
        ),
        NistFile(
            name="Pontius",
            procedure="lls",
            sha256="de60baa5dc66fd804f9316f895bc5aa2b8f791c09d1ecc1ec39f8b199b8c15c7",
        ),
        NistFile(
            name="MGH09",
            procedure="nls",
            sha256="6419da83fd9ab34615769413dc2a6d35b11372f512a9401628a1565067c51d10",
        ),
        NistFile(
            name="Misra1a",
            procedure="nls",
            sha256="9d3194d537d9a6bbf92eb819504070923a1885d0191f40b6b3aaeedd130b98e2",
        ),
        NistFile(
            name="Misra1b",
            procedure="nls",
            sha256="dd27e310f787dcbc2addc50b9f8e5e3b82155f732926898b1858e4d08eead6a8",
        ),
        NistFile(
            name="BoxBOD",
            procedure="nls",
            sha256="fc44fbed04e3be16df6498e722d4c8aedfd0af210110bc396d9f99acecd77e21",
        ),
        NistFile(
            name="Thurber",
            procedure="nls",
            sha256="806b8d00a5365eff907561db796fec3af8a26a5f353297d4311fd46ed5b0146f",
        ),
        NistFile(
            name="Hahn1",
            procedure="nls",
            sha256="7e885af48e18a222033a66cb22b491f0f5bc761b652142c0d9b28132daf63956",
        ),
        NistFile(
            name="Kirby2",
            procedure="nls",
            sha256="cbd288dd9d8586ec97ca408277d1a27ef41b19b543c158d594af189de80ae61c",
        ),
        NistFile(
            name="Misra1d",
            procedure="nls",
            sha256="4dfa39a381a5ffea3e5d9306af1bda9d53bc57226a8e6f0c19af6b9702580481",
        ),
        NistFile(
            name="MGH17",
            procedure="nls",
            sha256="75edb5522ee639794ae1f0d0f4a1e3638e963c6854888b853e1f45cea3c2f4d7",
        ),
        NistFile(
            name="Gauss1",
            procedure="nls",
            sha256="20d0b85ffc73681ce9bdd69c566e53969a65e0e2192c3de16ad4a1dcfdca6c27",
        ),
        NistFile(
            name="Gauss2",
            procedure="nls",
            sha256="24fe86801c35c4f86140cced68894e31d73b6ed5738cf698474144f94bae3640",
        ),
        NistFile(
            name="Gauss3",
            procedure="nls",
            sha256="24842a9e795db59c2c6cbc4c11047f90faedad014f8146faa6b5555259958d6d",
        ),
    )
}


class Certified(BaseModel):
    """The certified results of one dataset, parsed from its file.

    Attributes:
        values (tuple[float, ...]): Certified parameters b1.. (nls) or B0.. (lls), in order.
        stderrs (tuple[float, ...]): Their certified standard deviations.
        rss (float): Certified residual sum of squares.
        start1 (tuple[float, ...] | None): NIST start 1; None for the linear sets.
        start2 (tuple[float, ...] | None): NIST start 2; None for the linear sets.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    values: tuple[float, ...]
    stderrs: tuple[float, ...]
    rss: float
    start1: tuple[float, ...] | None = None
    start2: tuple[float, ...] | None = None


class Estimate(BaseModel):
    """A fit mapped back to NIST's parameters.

    Attributes:
        values (tuple[float, ...]): Parameters in NIST order.
        stderrs (tuple[float, ...]): Standard errors through the delta method.
        rss (float): Residual sum of squares of the fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    values: tuple[float, ...]
    stderrs: tuple[float, ...]
    rss: float


def lre(estimate: float, certified: float) -> float:
    """Return the log relative error, the StRD accuracy measure.

    Args:
        estimate (float): The computed value.
        certified (float): The certified value.

    Returns:
        float: ``-log10(|e - c| / |c|)``; ``-log10(|e|)`` when ``c == 0``; ``inf`` when equal.
    """
    if estimate == certified:
        return math.inf
    error = abs(estimate - certified)
    return -math.log10(error if certified == 0.0 else error / abs(certified))


def _lines(name: DatasetName) -> list[str]:
    """Read a vendored file as ASCII lines without line ends.

    Args:
        name (DatasetName): The dataset.

    Returns:
        list[str]: The lines; line 1 is index 0.
    """
    return FILES[name].path.read_bytes().decode("ascii").splitlines()


def _line_range(lines: Sequence[str], label: str) -> tuple[int, int]:
    """Return the 1-based inclusive line range the file header gives for a block.

    Args:
        lines (Sequence[str]): The file.
        label (str): ``Data``, ``Certified Values`` or ``Starting Values``.

    Returns:
        tuple[int, int]: First and last line.
    """
    pattern = re.compile(rf"^\s+{label}\s+\(lines\s+(\d+)\s+to\s+(\d+)\)\s*$")
    matches = [m for m in (pattern.match(line) for line in lines) if m is not None]
    assert len(matches) == 1, f"{label}: {len(matches)} header lines"
    return int(matches[0][1]), int(matches[0][2])


def read_data(name: DatasetName) -> tuple[Vector, Vector]:
    """Return the predictor and the response of a dataset, from its Data block.

    Args:
        name (DatasetName): The dataset.

    Returns:
        tuple[Vector, Vector]: ``x`` and ``y``; the file's columns are ``y x``.
    """
    lines = _lines(name)
    first, last = _line_range(lines, "Data")
    rows = [line.split() for line in lines[first - 1 : last]]
    assert all(len(row) == 2 for row in rows)
    y = np.array([float(row[0]) for row in rows], dtype=np.float64)
    x = np.array([float(row[1]) for row in rows], dtype=np.float64)
    return x, y


def _observations(lines: Sequence[str]) -> int:
    """Return the number of observations the file header states.

    Args:
        lines (Sequence[str]): The file.

    Returns:
        int: ``N`` from the line ``N Observations``.
    """
    found = {int(m[1]) for m in (re.search(r"(\d+) Observations", line) for line in lines) if m}
    assert len(found) == 1
    return found.pop()


def read_certified(name: DatasetName) -> Certified:
    """Parse the certified values (and starts, for nls) of a dataset from its file.

    Args:
        name (DatasetName): The dataset.

    Returns:
        Certified: Values, standard deviations, RSS and starts.
    """
    lines = _lines(name)
    first, last = _line_range(lines, "Certified Values")
    block = lines[first - 1 : last]
    if FILES[name].procedure == "nls":
        row = re.compile(r"^\s*b(\d+)\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
        rows = [m for m in (row.match(line) for line in block) if m is not None]
        assert [int(m[1]) for m in rows] == list(range(1, len(rows) + 1))
        rss_line = re.compile(r"^Residual Sum of Squares:\s+(\S+)\s*$")
        rss = [float(m[1]) for m in (rss_line.match(line) for line in block) if m is not None]
        assert len(rss) == 1
        return Certified(
            values=tuple(float(m[4]) for m in rows),
            stderrs=tuple(float(m[5]) for m in rows),
            rss=rss[0],
            start1=tuple(float(m[2]) for m in rows),
            start2=tuple(float(m[3]) for m in rows),
        )
    row = re.compile(r"^\s*B(\d+)\s+(\S+)\s+(\S+)\s*$")
    rows = [m for m in (row.match(line) for line in block) if m is not None]
    assert [int(m[1]) for m in rows] == list(range(len(rows)))
    anova = re.compile(r"^Residual\s+(\d+)\s+(\S+)\s+(\S+)\s*$")
    rss = [float(m[2]) for m in (anova.match(line) for line in lines) if m is not None]
    assert len(rss) == 1
    return Certified(
        values=tuple(float(m[2]) for m in rows),
        stderrs=tuple(float(m[3]) for m in rows),
        rss=rss[0],
    )


def _fit(model: FitModel, x: Vector, y: Vector, solver: Solver) -> FitResult:
    """Fit without sigma at the tight settings of this module.

    Args:
        model (FitModel): Model with the start values.
        x (Vector): Predictor.
        y (Vector): Response.
        solver (Solver): ``trf`` or ``lm``.

    Returns:
        FitResult: The fit.
    """
    data = FitData(x=tuple(x.tolist()), y=tuple(y.tolist()), axis_unit="1", value_unit="1")
    return fit_spectrum(FitRequest(model=model, data=data, settings=TIGHT[solver]))


def _block(result: FitResult, names: Sequence[str]) -> tuple[Vector, Vector]:
    """Return the fitted values and the covariance block of some free parameters.

    Args:
        result (FitResult): The fit; its covariance must exist.
        names (Sequence[str]): Qualified names, in the order wanted.

    Returns:
        tuple[Vector, Vector]: Values and the ``len(names)`` square covariance.
    """
    covariance = result.outcome.covariance
    assert covariance is not None
    matrix = np.array(covariance.matrix, dtype=np.float64)
    index = [covariance.names.index(name) for name in names]
    by_name = {p.name: p.value for p in result.outcome.parameters}
    return np.array([by_name[n] for n in names], dtype=np.float64), matrix[np.ix_(index, index)]


def _mapped(values: Vector, jacobian: Vector, covariance: Vector, rss: float) -> Estimate:
    """Return NIST parameters with delta-method standard errors.

    Args:
        values (Vector): Mapped values in NIST order.
        jacobian (Vector): Jacobian of the map at the fitted parameters.
        covariance (Vector): Covariance of the fitted parameters.
        rss (float): Residual sum of squares.

    Returns:
        Estimate: Values, ``sqrt(diag(J C J^T))`` and the RSS.
    """
    mapped = jacobian @ covariance @ jacobian.T
    return Estimate(
        values=tuple(values.tolist()),
        stderrs=tuple(np.sqrt(np.diag(mapped)).tolist()),
        rss=rss,
    )


def _eckerle4_model(start: Sequence[float], *, width_min: float | None) -> FitModel:
    """Build the Gaussian of Eckerle4 from a NIST start (b1, b2, b3).

    Args:
        start (Sequence[float]): b1, b2, b3.
        width_min (float | None): Lower bound of the width, or None.

    Returns:
        FitModel: Height b1/b2, width b2, centre b3.
    """
    b1, b2, b3 = start
    peak = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=b1 / b2),
        center=ParameterSpec(value=b3),
        sigma=ParameterSpec(value=b2, min=width_min),
    )
    return FitModel(components=(peak,))


def _eckerle4(result: FitResult) -> Estimate:
    """Map a Gaussian fit back to Eckerle4's (b1, b2, b3).

    Args:
        result (FitResult): The fit of `_eckerle4_model`.

    Returns:
        Estimate: b1 = A s, b2 = s, b3 = c.
    """
    peak = result.request.model.components[0]
    names = [qualified(peak, p) for p in ("amplitude", "sigma", "center")]
    (height, width, center), covariance = _block(result, names)
    jacobian = np.array([[width, height, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    values = np.array([height * width, width, center])
    return _mapped(values, jacobian, covariance, result.outcome.rss)


def _roszman1_model(start: Sequence[float]) -> FitModel:
    """Build line plus arctan step from a Roszman1 start (b1, b2, b3, b4).

    Args:
        start (Sequence[float]): b1, b2, b3, b4.

    Returns:
        FitModel: Intercept b1, slope -b2, step amplitude 1 (fixed), width b3, centre b4.
    """
    b1, b2, b3, b4 = start
    line = LinearBackground(
        id="bg", slope=ParameterSpec(value=-b2), intercept=ParameterSpec(value=b1)
    )
    step = ArctanStep(
        id="edge",
        amplitude=ParameterSpec(value=1.0, vary=False),
        center=ParameterSpec(value=b4),
        sigma=ParameterSpec(value=b3),
    )
    return FitModel(components=(line, step))


def _roszman1(result: FitResult) -> Estimate:
    """Map a line-plus-step fit back to Roszman1's (b1, b2, b3, b4).

    Args:
        result (FitResult): The fit of `_roszman1_model`.

    Returns:
        Estimate: b1 = intercept, b2 = -slope, b3 = width, b4 = centre.
    """
    line, step = result.request.model.components
    names = [
        qualified(line, "intercept"),
        qualified(line, "slope"),
        qualified(step, "sigma"),
        qualified(step, "center"),
    ]
    values, covariance = _block(result, names)
    jacobian = np.diag([1.0, -1.0, 1.0, 1.0])
    return _mapped(jacobian @ values, jacobian, covariance, result.outcome.rss)


def _norris(result: FitResult) -> Estimate:
    """Map a line fit back to Norris's (B0, B1).

    Args:
        result (FitResult): The line fit.

    Returns:
        Estimate: B0 = intercept, B1 = slope.
    """
    line = result.request.model.components[0]
    names = [qualified(line, "intercept"), qualified(line, "slope")]
    values, covariance = _block(result, names)
    return _mapped(values, np.eye(2), covariance, result.outcome.rss)


def _pontius_model(start: Sequence[float]) -> FitModel:
    """Build the vertex-form parabola of Pontius from a start (a, h, k).

    Args:
        start (Sequence[float]): Curvature, vertex position, vertex value.

    Returns:
        FitModel: ``a (x - h)^2 + k``.
    """
    a, h, k = start
    parabola = QuadraticBackground(
        id="q",
        amplitude=ParameterSpec(value=a),
        center=ParameterSpec(value=h),
        offset=ParameterSpec(value=k),
    )
    return FitModel(components=(parabola,))


def _pontius(result: FitResult) -> Estimate:
    """Map a vertex-form fit back to Pontius's (B0, B1, B2).

    Args:
        result (FitResult): The fit of `_pontius_model`.

    Returns:
        Estimate: B0 = a h^2 + k, B1 = -2 a h, B2 = a, errors through the Jacobian.
    """
    parabola = result.request.model.components[0]
    names = [qualified(parabola, p) for p in ("amplitude", "center", "offset")]
    (a, h, k), covariance = _block(result, names)
    jacobian = np.array(
        [[h * h, 2.0 * a * h, 1.0], [-2.0 * h, -2.0 * a, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    values = np.array([a * h * h + k, -2.0 * a * h, a])
    return _mapped(values, jacobian, covariance, result.outcome.rss)


def _identity_component(name: IdentitySet, start: Sequence[float]) -> ComponentModel:
    """Build the one component whose kernel is a dataset's model, at a NIST start.

    Args:
        name (IdentitySet): The dataset.
        start (Sequence[float]): b1, b2, ... in NIST order.

    Returns:
        ComponentModel: The component, id ``k``; for Kirby2 ``a3`` and ``b3`` fixed at 0.
    """
    spec = [ParameterSpec(value=value) for value in start]
    zero = ParameterSpec(value=0.0, vary=False)
    match name:
        case "MGH09":
            amplitude, num_lin, den_lin, den_const = spec
            return Mgh09Rational(
                id="k",
                amplitude=amplitude,
                num_lin=num_lin,
                den_lin=den_lin,
                den_const=den_const,
            )
        case "Misra1a" | "BoxBOD":
            amplitude, rate = spec
            return SaturatingExponential(id="k", amplitude=amplitude, rate=rate)
        case "Misra1b":
            amplitude, rate = spec
            return PowerSaturation(id="k", amplitude=amplitude, rate=rate)
        case "Thurber" | "Hahn1":
            a0, a1, a2, a3, b1, b2, b3 = spec
            return RationalCubic(id="k", a0=a0, a1=a1, a2=a2, a3=a3, b1=b1, b2=b2, b3=b3)
        case "Kirby2":
            a0, a1, a2, b1, b2 = spec
            return RationalCubic(id="k", a0=a0, a1=a1, a2=a2, a3=zero, b1=b1, b2=b2, b3=zero)


def _identity(result: FitResult) -> Estimate:
    """Map a one-component fit back to NIST's parameters: the identity on the free ones.

    Args:
        result (FitResult): The fit of an `_identity_component` model.

    Returns:
        Estimate: The free parameters in field order, which is NIST order, with their errors.
    """
    component = result.request.model.components[0]
    names = [qualified(component, n) for n, spec in component_parameters(component) if spec.vary]
    values, covariance = _block(result, names)
    return _mapped(values, np.eye(len(names)), covariance, result.outcome.rss)


def _misra1d_model(start: Sequence[float]) -> FitModel:
    """Build Misra1d, ``b1 b2 x / (1 + b2 x)``, as a rational cubic with five fixed zeros.

    Args:
        start (Sequence[float]): b1, b2.

    Returns:
        FitModel: ``a1 x / (1 + b1 x)`` with ``a1 = b1 b2`` and denominator ``b1 = b2``.
    """
    b1, b2 = start
    zero = ParameterSpec(value=0.0, vary=False)
    rational = RationalCubic(
        id="k",
        a0=zero,
        a1=ParameterSpec(value=b1 * b2),
        a2=zero,
        a3=zero,
        b1=ParameterSpec(value=b2),
        b2=zero,
        b3=zero,
    )
    return FitModel(components=(rational,))


def _misra1d(result: FitResult) -> Estimate:
    """Map the rational fit back to Misra1d's (b1, b2).

    Args:
        result (FitResult): The fit of `_misra1d_model`.

    Returns:
        Estimate: b1 = a1 / d, b2 = d, with ``d`` the denominator's ``b1``.
    """
    rational = result.request.model.components[0]
    (a1, d), covariance = _block(result, [qualified(rational, "a1"), qualified(rational, "b1")])
    jacobian = np.array([[1.0 / d, -a1 / (d * d)], [0.0, 1.0]])
    return _mapped(np.array([a1 / d, d]), jacobian, covariance, result.outcome.rss)


def _mgh17_model(start: Sequence[float]) -> FitModel:
    """Build MGH17, ``b1 + b2 exp(-b4 x) + b3 exp(-b5 x)``, as a constant and two saturations.

    ``c + A1 (1 - exp(-r1 x)) + A2 (1 - exp(-r2 x))`` is the same curve with ``A1 = -b2``,
    ``A2 = -b3``, ``c = b1 + b2 + b3``.

    Args:
        start (Sequence[float]): b1 to b5.

    Returns:
        FitModel: Constant ``c`` and saturating exponentials ``e1`` and ``e2``.
    """
    b1, b2, b3, b4, b5 = start
    return FitModel(
        components=(
            ConstantBackground(id="c", c=ParameterSpec(value=b1 + b2 + b3)),
            SaturatingExponential(
                id="e1", amplitude=ParameterSpec(value=-b2), rate=ParameterSpec(value=b4)
            ),
            SaturatingExponential(
                id="e2", amplitude=ParameterSpec(value=-b3), rate=ParameterSpec(value=b5)
            ),
        )
    )


def _mgh17(result: FitResult) -> Estimate:
    """Map the constant-plus-saturations fit back to MGH17's b1 to b5.

    Args:
        result (FitResult): The fit of `_mgh17_model`.

    Returns:
        Estimate: b1 = c + A1 + A2, b2 = -A1, b3 = -A2, b4 = r1, b5 = r2.
    """
    constant, first, second = result.request.model.components
    names = [
        qualified(constant, "c"),
        qualified(first, "amplitude"),
        qualified(second, "amplitude"),
        qualified(first, "rate"),
        qualified(second, "rate"),
    ]
    values, covariance = _block(result, names)
    jacobian = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    return _mapped(jacobian @ values, jacobian, covariance, result.outcome.rss)


def _gauss_model(start: Sequence[float]) -> FitModel:
    """Build Gauss1-3: an exponential decay and two Gaussians.

    ``b1 exp(-b2 x)`` is ``c + A (1 - exp(-r x))`` with ``c`` tied to ``-A`` (a `RatioTie`),
    ``A = -b1``, ``r = b2``. ``b exp(-(x - m)**2 / w**2)`` is a `GaussianPeak` of height ``b``,
    centre ``m`` and ``sigma = w / sqrt 2``.

    Args:
        start (Sequence[float]): b1 to b8.

    Returns:
        FitModel: Constant ``c`` (tied), saturation ``e``, Gaussians ``g1`` and ``g2``.
    """
    b1, b2, b3, b4, b5, b6, b7, b8 = start
    constant = ConstantBackground(id="c", c=ParameterSpec(value=b1, vary=False))
    decay = SaturatingExponential(
        id="e", amplitude=ParameterSpec(value=-b1), rate=ParameterSpec(value=b2)
    )
    first = GaussianPeak(
        id="g1",
        amplitude=ParameterSpec(value=b3),
        center=ParameterSpec(value=b4),
        sigma=ParameterSpec(value=b5 / math.sqrt(2.0)),
    )
    second = GaussianPeak(
        id="g2",
        amplitude=ParameterSpec(value=b6),
        center=ParameterSpec(value=b7),
        sigma=ParameterSpec(value=b8 / math.sqrt(2.0)),
    )
    tie = RatioTie(target=constant.ref.c, source=decay.ref.amplitude, factor=-1.0)
    return FitModel(components=(constant, decay, first, second), ties=(tie,))


def _gauss(result: FitResult) -> Estimate:
    """Map the decay-plus-Gaussians fit back to Gauss1-3's b1 to b8.

    Args:
        result (FitResult): The fit of `_gauss_model`.

    Returns:
        Estimate: b1 = -A, b2 = r, then height, centre and ``sqrt 2 sigma`` of each Gaussian.
    """
    _, decay, first, second = result.request.model.components
    names = [
        qualified(decay, "amplitude"),
        qualified(decay, "rate"),
        *(qualified(peak, p) for peak in (first, second) for p in ("amplitude", "center", "sigma")),
    ]
    values, covariance = _block(result, names)
    root2 = math.sqrt(2.0)
    jacobian = np.diag([-1.0, 1.0, 1.0, 1.0, root2, 1.0, 1.0, root2])
    return _mapped(jacobian @ values, jacobian, covariance, result.outcome.rss)


def _core_set_model(name: CoreSet, start: Sequence[float]) -> FitModel:
    """Build the model of a dataset from the new kernels at a NIST start.

    Args:
        name (CoreSet): The dataset.
        start (Sequence[float]): b1, b2, ... in NIST order.

    Returns:
        FitModel: The model whose parameters `_core_set` maps back to NIST's.
    """
    match name:
        case "Misra1d":
            return _misra1d_model(start)
        case "MGH17":
            return _mgh17_model(start)
        case "Gauss1" | "Gauss2" | "Gauss3":
            return _gauss_model(start)
        case _:
            return FitModel(components=(_identity_component(name, start),))


def _core_set(name: CoreSet, result: FitResult) -> Estimate:
    """Map a fit of `_core_set_model` back to NIST's parameters with delta-method errors.

    Args:
        name (CoreSet): The dataset.
        result (FitResult): The fit.

    Returns:
        Estimate: The parameters in NIST order.
    """
    match name:
        case "Misra1d":
            return _misra1d(result)
        case "MGH17":
            return _mgh17(result)
        case "Gauss1" | "Gauss2" | "Gauss3":
            return _gauss(result)
        case _:
            return _identity(result)


def _core_set_fit(name: CoreSet, start: Start, solver: Solver) -> tuple[Estimate, FitResult]:
    """Fit a dataset from one of its NIST starts at the tight settings and map it back.

    Args:
        name (CoreSet): The dataset.
        start (Start): ``start1`` or ``start2``.
        solver (Solver): ``trf`` or ``lm``.

    Returns:
        tuple[Estimate, FitResult]: The mapped estimate and the fit.
    """
    certified = read_certified(name)
    values = certified.start1 if start == "start1" else certified.start2
    assert values is not None
    x, y = read_data(name)
    result = _fit(_core_set_model(name, values), x, y, solver)
    return _core_set(name, result), result


def _lres(estimate: Estimate, certified: Certified) -> tuple[list[float], list[float], float]:
    """Return the LREs of values, standard errors and RSS.

    Args:
        estimate (Estimate): The mapped fit.
        certified (Certified): The certified results.

    Returns:
        tuple[list[float], list[float], float]: Value LREs, stderr LREs, RSS LRE.
    """
    values = [lre(e, c) for e, c in zip(estimate.values, certified.values, strict=True)]
    stderrs = [lre(e, c) for e, c in zip(estimate.stderrs, certified.stderrs, strict=True)]
    return values, stderrs, lre(estimate.rss, certified.rss)


def _all_at_least(lres: Sequence[float], bar: float) -> bool:
    """Tell whether every LRE is finite and at least ``bar``; a NaN anywhere fails.

    Args:
        lres (Sequence[float]): The LREs.
        bar (float): The bar.

    Returns:
        bool: True when all of them meet it.
    """
    return all(math.isfinite(lre) and lre >= bar for lre in lres)


def _assert_bars(estimate: Estimate, certified: Certified) -> None:
    """Assert the accuracy bars: values and RSS LRE >= 6, stderr LRE >= 4.

    Args:
        estimate (Estimate): The mapped fit.
        certified (Certified): The certified results.
    """
    values, stderrs, rss = _lres(estimate, certified)
    assert _all_at_least(values, VALUE_LRE), values
    assert _all_at_least((rss,), RSS_LRE), rss
    assert _all_at_least(stderrs, STDERR_LRE), stderrs


def _meets_bars(estimate: Estimate, certified: Certified) -> bool:
    """Tell whether the accuracy bars hold.

    Args:
        estimate (Estimate): The mapped fit.
        certified (Certified): The certified results.

    Returns:
        bool: Values and RSS LRE >= 6 and stderr LRE >= 4.
    """
    values, stderrs, rss = _lres(estimate, certified)
    return (
        _all_at_least(values, VALUE_LRE)
        and _all_at_least((rss,), RSS_LRE)
        and _all_at_least(stderrs, STDERR_LRE)
    )


def _signalled(result: FitResult) -> bool:
    """Tell whether a fit carries a typed non-convergence signal.

    An engine warning about identifiability or a bound (``rank_deficient``,
    ``parameter_at_bound``) is a signal too, but not a non-convergence signal, so it does not
    count here.

    Args:
        result (FitResult): The fit.

    Returns:
        bool: The engine reports failure, the stationarity check does not pass, or the fit warns
            that it stopped on a plateau.
    """
    stopped = any(warning.kind == STOPPED for warning in result.warnings)
    return not result.outcome.success or not result.stationarity.passed or stopped


@pytest.mark.parametrize("name", list(FILES))
def test_vendored_file_has_its_pinned_hash_and_names_its_source(name: DatasetName) -> None:
    nist = FILES[name]
    raw = nist.path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == nist.sha256
    assert b"\r\n" in raw
    lines = raw.decode("ascii").splitlines()
    assert re.match(rf"^Dataset Name:\s+{name}\b", lines[1])
    procedure = {"nls": "Nonlinear Least Squares", "lls": "Linear Least Squares"}[nist.procedure]
    assert any(line.startswith(f"Procedure:     {procedure} Regression") for line in lines)
    assert nist.url == (
        f"https://www.itl.nist.gov/div898/strd/{nist.procedure}/data/LINKS/DATA/{name}.dat"
    )


@pytest.mark.parametrize("name", list(FILES))
def test_parsed_data_match_the_stated_number_of_observations(name: DatasetName) -> None:
    x, y = read_data(name)
    assert x.size == y.size == _observations(_lines(name))
    assert np.all(np.isfinite(x))
    assert np.all(np.isfinite(y))


def test_parsed_certified_values_match_the_file_text() -> None:
    eckerle4 = read_certified("Eckerle4")
    assert eckerle4.values == (1.5543827178, 4.0888321754, 451.54121844)
    assert eckerle4.stderrs == (1.5408051163e-02, 4.6803020753e-02, 4.6800518816e-02)
    assert eckerle4.rss == 1.4635887487e-03
    assert eckerle4.start1 == (1.0, 10.0, 500.0)
    assert eckerle4.start2 == (1.5, 5.0, 450.0)
    norris = read_certified("Norris")
    assert norris.values == (-0.262323073774029, 1.00211681802045)
    assert norris.stderrs == (0.232818234301152, 0.429796848199937e-03)
    assert norris.rss == 26.6173985294224
    assert norris.start1 is None
    assert len(read_certified("Roszman1").values) == 4
    assert len(read_certified("Pontius").values) == 3


def test_lre_matches_hand_values() -> None:
    assert lre(123.0, 100.0) == pytest.approx(-math.log10(0.23), abs=1e-12)
    assert lre(-0.75, -1.0) == pytest.approx(-math.log10(0.25), abs=1e-12)
    assert lre(1.0 + 2.0**-20, 1.0) == pytest.approx(20.0 * math.log10(2.0), abs=1e-12)
    assert lre(1e-7, 0.0) == pytest.approx(7.0, abs=1e-12)
    assert lre(4.0888321754, 4.0888321754) == math.inf
    assert lre(-1.5543827178, 1.5543827178) == pytest.approx(-math.log10(2.0), abs=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_eckerle4_from_start2_meets_the_bars(solver: Solver) -> None:
    certified = read_certified("Eckerle4")
    assert certified.start2 is not None
    x, y = read_data("Eckerle4")
    result = _fit(_eckerle4_model(certified.start2, width_min=None), x, y, solver)
    _assert_bars(_eckerle4(result), certified)


@pytest.mark.parametrize("solver", SOLVERS)
def test_eckerle4_from_start1_with_a_width_bound_meets_the_bars_or_signals(solver: Solver) -> None:
    """Eckerle4 start1 under the scenario width bound ``s >= 0.1``: same bars or a typed signal.

    "start1 same or typed non-convergence". The bound is inactive at the certified b2 (about 4.1),
    so the certified problem is unchanged. Measured: every bar holds (LRE >= 10.5), so the signal
    branch is not taken.

    Args:
        solver (Solver): ``trf`` or ``lm``.
    """
    certified = read_certified("Eckerle4")
    assert certified.start1 is not None
    assert certified.values[1] > 10.0 * WIDTH_MIN
    x, y = read_data("Eckerle4")
    result = _fit(_eckerle4_model(certified.start1, width_min=WIDTH_MIN), x, y, solver)
    assert _meets_bars(_eckerle4(result), certified) or _signalled(result)


@pytest.mark.parametrize("solver", SOLVERS)
def test_eckerle4_from_start1_with_no_stated_bound_meets_the_bars(solver: Solver) -> None:
    """The default lower bound of a width keeps start1 off the mirror.

    Args:
        solver (Solver): ``trf`` or ``lm``.
    """
    certified = read_certified("Eckerle4")
    assert certified.start1 is not None
    x, y = read_data("Eckerle4")
    result = _fit(_eckerle4_model(certified.start1, width_min=None), x, y, solver)
    _assert_bars(_eckerle4(result), certified)


@pytest.mark.parametrize("solver", SOLVERS)
def test_eckerle4_start1_with_the_bound_removed_reaches_the_mirror_and_says_so(
    solver: Solver,
) -> None:
    """With ``min`` stated below zero, start1 lands on ``(b1, b2) -> (-b1, -b2)`` with a warning.

    The mirror is the same curve with a negative width. The RSS and the centre meet the bars,
    b1 and b2 have LRE -0.3, the engine reports success and the stationarity check passes, so
    ``nonpositive_width`` is what tells the user.

    Args:
        solver (Solver): ``trf`` or ``lm``.
    """
    certified = read_certified("Eckerle4")
    assert certified.start1 is not None
    x, y = read_data("Eckerle4")
    result = _fit(_eckerle4_model(certified.start1, width_min=-1e6), x, y, solver)
    estimate = _eckerle4(result)
    b1, b2, b3 = estimate.values
    assert b2 < 0.0
    assert lre(-b1, certified.values[0]) >= VALUE_LRE
    assert lre(-b2, certified.values[1]) >= VALUE_LRE
    assert lre(b1, certified.values[0]) < 0.0
    assert lre(b3, certified.values[2]) >= VALUE_LRE
    assert lre(estimate.rss, certified.rss) >= RSS_LRE
    assert result.outcome.success
    assert result.stationarity.passed
    assert "nonpositive_width" in {w.kind for w in result.shown_warnings}


def test_roszman1_branch_condition_holds_over_the_data() -> None:
    certified = read_certified("Roszman1")
    x, _ = read_data("Roszman1")
    assert certified.values[2] > 0.0
    assert float(np.max(x - certified.values[3])) < 0.0


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("start", ["start1", "start2"])
def test_roszman1_meets_the_bars(start: Literal["start1", "start2"], solver: Solver) -> None:
    certified = read_certified("Roszman1")
    values = certified.start1 if start == "start1" else certified.start2
    assert values is not None
    x, y = read_data("Roszman1")
    result = _fit(_roszman1_model(values), x, y, solver)
    estimate = _roszman1(result)
    assert estimate.values[2] > 0.0
    assert float(np.max(x - estimate.values[3])) < 0.0
    _assert_bars(estimate, certified)


@pytest.mark.parametrize("solver", SOLVERS)
def test_norris_meets_the_bars(solver: Solver) -> None:
    certified = read_certified("Norris")
    x, y = read_data("Norris")
    intercept, slope = NORRIS_START
    line = LinearBackground(
        id="bg", slope=ParameterSpec(value=slope), intercept=ParameterSpec(value=intercept)
    )
    result = _fit(FitModel(components=(line,)), x, y, solver)
    _assert_bars(_norris(result), certified)


def test_pontius_start_is_the_certified_vertex_to_one_figure() -> None:
    b0, b1, b2 = read_certified("Pontius").values
    a, h = b2, -b1 / (2.0 * b2)
    vertex = (a, h, b0 - a * h * h)
    rounded = tuple(float(f"{v:.0e}") for v in vertex)
    assert rounded == PONTIUS_START


@pytest.mark.parametrize("solver", SOLVERS)
def test_pontius_vertex_form_meets_the_bars(solver: Solver) -> None:
    certified = read_certified("Pontius")
    x, y = read_data("Pontius")
    result = _fit(_pontius_model(PONTIUS_START), x, y, solver)
    _assert_bars(_pontius(result), certified)


def test_a_nan_lre_anywhere_fails_the_bar() -> None:
    """A NaN after the first LRE must not pass, as ``min()`` would let it."""
    assert not _all_at_least((7.0, math.nan), VALUE_LRE)
    assert not _all_at_least((math.nan, 7.0), VALUE_LRE)
    assert _all_at_least((7.0, 6.0), VALUE_LRE)


CORE_SETS: Final[tuple[CoreSet, ...]] = (
    "MGH09",
    "Misra1a",
    "Misra1b",
    "BoxBOD",
    "Thurber",
    "Hahn1",
    "Kirby2",
    "Misra1d",
    "MGH17",
    "Gauss1",
    "Gauss2",
    "Gauss3",
)
"""The sets the four NIST kernels make exactly expressible."""

STOPPED: Final = "stopped_on_plateau"
"""The warning of a fit that stopped where a parameter no longer changes the curve."""


def test_the_core_sets_name_their_models_in_the_file() -> None:
    """Each mapped set's ``Model:`` block is the formula its component evaluates."""
    formulas = {
        "MGH09": "y = b1*(x**2+x*b2) / (x**2+x*b3+b4)",
        "Misra1a": "y = b1*(1-exp[-b2*x])",
        "Misra1b": "y = b1 * (1-(1+b2*x/2)**(-2))",
        "BoxBOD": "y = b1*(1-exp[-b2*x])",
        "Thurber": "y = (b1 + b2*x + b3*x**2 + b4*x**3) /",
        "Hahn1": "y = (b1+b2*x+b3*x**2+b4*x**3) /",
        "Kirby2": "y = (b1 + b2*x + b3*x**2) /",
        "Misra1d": "y = b1*b2*x*((1+b2*x)**(-1))",
        "MGH17": "y = b1 + b2*exp[-x*b4] + b3*exp[-x*b5]",
        "Gauss1": "y = b1*exp( -b2*x ) + b3*exp( -(x-b4)**2 / b5**2 )",
        "Gauss2": "y = b1*exp( -b2*x ) + b3*exp( -(x-b4)**2 / b5**2 )",
        "Gauss3": "y = b1*exp( -b2*x ) + b3*exp( -(x-b4)**2 / b5**2 )",
    }
    denominators = {
        "Thurber": "(1 + b5*x + b6*x**2 + b7*x**3)",
        "Hahn1": "(1+b5*x+b6*x**2+b7*x**3)",
        "Kirby2": "(1 + b4*x + b5*x**2)",
        "Gauss1": "+ b6*exp( -(x-b7)**2 / b8**2 )",
        "Gauss2": "+ b6*exp( -(x-b7)**2 / b8**2 )",
        "Gauss3": "+ b6*exp( -(x-b7)**2 / b8**2 )",
    }
    for name in CORE_SETS:
        text = [line.strip() for line in _lines(name)]
        assert any(line.startswith(formulas[name]) for line in text), name
        if name in denominators:
            assert any(line.startswith(denominators[name]) for line in text), name


def test_parsed_certified_values_of_the_core_sets_match_the_file_text() -> None:
    mgh09 = read_certified("MGH09")
    assert mgh09.values == (1.9280693458e-01, 1.9128232873e-01, 1.2305650693e-01, 1.3606233068e-01)
    assert mgh09.rss == 3.0750560385e-04
    assert mgh09.start1 == (25.0, 39.0, 41.5, 39.0)
    boxbod = read_certified("BoxBOD")
    assert boxbod.values == (2.1380940889e02, 5.4723748542e-01)
    assert boxbod.stderrs == (1.2354515176e01, 1.0455993237e-01)
    assert boxbod.start1 == (1.0, 1.0)
    assert boxbod.start2 == (100.0, 0.75)
    assert [len(read_certified(n).values) for n in CORE_SETS] == [
        4,
        2,
        2,
        2,
        7,
        7,
        5,
        2,
        5,
        8,
        8,
        8,
    ]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", CORE_SETS)
def test_core_set_from_start2_meets_the_bars(name: CoreSet, solver: Solver) -> None:
    estimate, _ = _core_set_fit(name, "start2", solver)
    _assert_bars(estimate, read_certified(name))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", CORE_SETS)
def test_core_set_from_start1_meets_the_bars_or_signals(name: CoreSet, solver: Solver) -> None:
    """start1: the same bars or a typed signal, and the signal on BoxBOD alone.

    Measured: every bar holds (LRE >= 5.9) but for BoxBOD.

    Args:
        name (CoreSet): The dataset.
        solver (Solver): ``trf`` or ``lm``.
    """
    estimate, result = _core_set_fit(name, "start1", solver)
    assert _meets_bars(estimate, read_certified(name)) is not _signalled(result)
    assert _signalled(result) is (name == "BoxBOD")


@pytest.mark.parametrize("solver", SOLVERS)
def test_boxbod_start1_stops_on_the_plateau_and_says_so(
    solver: Solver,
) -> None:
    """BoxBOD from start1 ``(1, 1)`` fits the mean of the data and warns ``stopped_on_plateau``.

    The rate runs to about 115, where ``1 - exp(-rate x)`` is 1 at every data point (the
    smallest ``x`` is 1), so the curve is the constant ``b1`` = the mean of ``y``, 172.5, with
    the RSS of the mean, 9771.5, against the certified 1168.0. The rate's column of the
    Jacobian is zero to the last bit, so the solver has no slope and the stationarity check, which
    reads the same slope, passes. The engine names the rate rank deficient and both standard errors
    are withheld (NaN). The warning is what says that nothing confirms the fit.

    Args:
        solver (Solver): ``trf`` or ``lm``.
    """
    estimate, result = _core_set_fit("BoxBOD", "start1", solver)
    certified = read_certified("BoxBOD")
    x, y = read_data("BoxBOD")
    b1, b2 = estimate.values
    assert lre(b1, float(np.mean(y))) >= VALUE_LRE
    assert lre(b1, certified.values[0]) < 1.0
    assert b2 > 50.0
    assert np.array_equal(b1 * (1.0 - np.exp(-b2 * x)), np.full(y.size, b1))
    assert all(math.isnan(stderr) for stderr in estimate.stderrs)
    assert lre(estimate.rss, float(np.sum((y - np.mean(y)) ** 2))) >= RSS_LRE
    assert not _meets_bars(estimate, certified)
    assert result.outcome.success
    assert result.stationarity.passed
    assert _signalled(result)
    assert certified.start1 is not None
    (component,) = _core_set_model("BoxBOD", certified.start1).components
    rate = (qualified(component, "rate"),)
    assert [(w.kind, w.parameters) for w in result.outcome.warnings] == [("rank_deficient", rate)]
    (stopped,) = result.warnings[len(result.outcome.warnings) :]
    assert isinstance(stopped, PlateauWarning)
    assert stopped.parameters == rate


DEFAULT_SETTINGS: Final[dict[Solver, FitSettings]] = {"trf": TrfSettings(), "lm": LmSettings()}
LOOSE_TOLERANCE: Final = 1e-8
"""A tolerance looser than the default."""


def _start2(name: DatasetName) -> tuple[float, ...]:
    start = read_certified(name).start2
    assert start is not None
    return start


def _eckerle4_start2(solver: Solver) -> Estimate:
    model = _eckerle4_model(_start2("Eckerle4"), width_min=None)
    return _eckerle4(_fit(model, *read_data("Eckerle4"), solver))


def _roszman1_start2(solver: Solver) -> Estimate:
    model = _roszman1_model(_start2("Roszman1"))
    return _roszman1(_fit(model, *read_data("Roszman1"), solver))


def _pontius_start2(solver: Solver) -> Estimate:
    model = _pontius_model(PONTIUS_START)
    return _pontius(_fit(model, *read_data("Pontius"), solver))


OWN_MAPPING: Final[dict[DatasetName, Callable[[Solver], Estimate]]] = {
    "Eckerle4": _eckerle4_start2,
    "Roszman1": _roszman1_start2,
    "Pontius": _pontius_start2,
}


@pytest.fixture
def at_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the fits of this module at the default settings instead of `TIGHT`."""
    for solver, settings in DEFAULT_SETTINGS.items():
        monkeypatch.setitem(TIGHT, solver, settings)


@pytest.mark.usefixtures("at_defaults")
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", OWN_MAPPING)
def test_the_default_settings_meet_the_bars_from_start2(name: DatasetName, solver: Solver) -> None:
    _assert_bars(OWN_MAPPING[name](solver), read_certified(name))


@pytest.mark.usefixtures("at_defaults")
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", CORE_SETS)
def test_the_default_settings_meet_the_bars_on_the_core_sets_from_start2(
    name: CoreSet, solver: Solver
) -> None:
    estimate, _ = _core_set_fit(name, "start2", solver)
    _assert_bars(estimate, read_certified(name))


@pytest.mark.usefixtures("at_defaults")
@pytest.mark.parametrize("solver", SOLVERS)
def test_norris_meets_the_bars_at_the_default_settings(solver: Solver) -> None:
    test_norris_meets_the_bars(solver)


def test_every_vendored_set_and_solver_meets_the_bars_at_the_default_settings() -> None:
    """The three default-settings tests above leave out no vendored file and no shipped solver.

    A file added to ``tests/data/nist`` without a pin or without a fit at the defaults, or a new
    `Solver`, fails here instead of leaving those tests green without it.
    """
    vendored = {path.stem for path in NIST_DIR.glob("*.dat")}
    assert vendored == set(FILES)
    assert vendored == {*OWN_MAPPING, *CORE_SETS, "Norris"}
    assert set(SOLVERS) == set(DEFAULT_SETTINGS) == set(get_args(Solver.__value__))


def test_a_loose_tolerance_misses_the_bar_on_roszman1(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loose tolerance: at 1e-8 b2 of Roszman1 from start2 is below LRE 6."""
    monkeypatch.setitem(TIGHT, "trf", TrfSettings(convergence_tolerance=LOOSE_TOLERANCE))
    assert not _meets_bars(_roszman1_start2("trf"), read_certified("Roszman1"))
