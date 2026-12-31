"""The case table of the coverage gate, pinned field by field.

The table is a literal here: every case with its regime, stream, S/N, floors and start rule;
every model with the true value and bounds of each parameter; the axis, noise and solver
settings. The private builders ``_bands``, ``_warn``, ``_peak``, ``_constant`` and ``_g1_axis``
are called directly, because the module builds `CASES` and the cached case inputs once and a
mutant in a builder would otherwise never run under a test. The start draw is recomputed from
``numpy.random.PCG64`` with one vectorised draw; no value comes from the module under test.
"""

import math
from typing import Final

import numpy as np
import pytest
from scipy import stats

from spectrafit.model.components import (
    AreaRatioTie,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    OffsetTie,
    ParameterSpec,
    ParamRef,
    RatioTie,
    component_parameters,
)
from spectrafit.synthetic import gate_cases
from spectrafit.synthetic.gate_cases import (
    _CASE_BY_NAME,
    CASES,
    CaseInputs,
    CaseName,
    GateCase,
    SignalFloor,
    StartRule,
    _bands,
    _constant,
    _g1_axis,
    _peak,
    _settings,
    _start_model,
    _warn,
    case_request,
    case_spec,
    case_truth,
    floor_count,
)
from spectrafit.synthetic.generate import generate
from spectrafit.synthetic.scenarios import (
    BASE_SEED,
    GAUSS_FWHM,
    ScenarioName,
    replicate_seed,
    scenario_spec,
)
from spectrafit.synthetic.spec import (
    AR1Noise,
    AxisGrid,
    GaussianNoise,
    HeteroNoise,
    Noise,
    ParameterTruth,
    PoissonNoise,
)

type ParamRow = tuple[str, float, float | None, float | None]
type ComponentRow = tuple[str, str, tuple[ParamRow, ...]]

_AXIS_100 = AxisGrid(lo=0.0, hi=100.0, n=401, unit="eV")
_AXIS_G4 = AxisGrid(lo=40.0, hi=60.0, n=81, unit="eV")
_AXIS_S2 = AxisGrid(lo=-50.0, hi=50.0, n=401, unit="eV")
_AXIS_S3 = AxisGrid(lo=0.0, hi=10.0, n=401, unit="eV")
_AXIS_N = AxisGrid(lo=0.0, hi=20.0, n=401, unit="eV")
_CENTRE_KINDS = frozenset(
    {
        "GaussianPeak",
        "LorentzianPeak",
        "ArctanStep",
        "ErfcStep",
        "PseudoVoigtPeak",
        "TrueVoigtPeak",
        "TanhStep",
        "Pearson7Peak",
        "MoffatPeak",
        "StudentsTPeak",
        "SkewedGaussianPeak",
        "ExpGaussianPeak",
        "SplitPearson7Peak",
        "SplitGaussianPeak",
        "LogNormalPeak",
        "FanoResonance",
        "BreitWignerFano",
        "DoniachSunjicPeak",
        "HarmonicOscillatorBand",
        "AsymmetricBand",
    }
)
"""Kinds whose centre draws ``0.1 w z``: ``w`` is ``sigma``, the mean of ``sigma_l`` and
``sigma_r`` of a split peak, or ``center * sigma`` of a log-normal."""


def _peak_row(
    kind: str, cid: str, values: tuple[float, float, float], sigma_min: float = 0.1
) -> ComponentRow:
    amplitude, center, sigma = values
    return (
        kind,
        cid,
        (
            ("amplitude", amplitude, 0.0, None),
            ("center", center, None, None),
            ("sigma", sigma, sigma_min, None),
        ),
    )


def _const_row(level: float) -> ComponentRow:
    return ("ConstantBackground", "bg", (("c", level, None, None),))


def _gauss(cid: str, amplitude: float, center: float, sigma: float) -> ComponentRow:
    return _peak_row("GaussianPeak", cid, (amplitude, center, sigma))


_G1_ROWS = (_const_row(10.0), _gauss("g", 100.0, 50.0, 4.0))
_E1_ROWS: tuple[ComponentRow, ...] = (
    ("LinearBackground", "bg", (("slope", 0.1, None, None), ("intercept", 5.0, None, None))),
    (
        "ArctanStep",
        "edge",
        (
            ("amplitude", 100.0, None, None),
            ("center", 50.0, None, None),
            ("sigma", 2.0, 0.1, None),
        ),
    ),
    _gauss("pre", 60.0, 30.0, 1.5),
)

MODELS: dict[CaseName, tuple[ComponentRow, ...]] = {
    "G1": _G1_ROWS,
    "G2": (
        _const_row(5.0),
        _gauss("g", 80.0, 47.0, 3.0),
        _peak_row("LorentzianPeak", "l", (60.0, 47.0 + 0.75 * GAUSS_FWHM * 3.0, 3.5)),
    ),
    "G3": (_const_row(10.0), _gauss("main", 100.0, 50.0, 4.0), _gauss("shoulder", 3.0, 58.0, 3.0)),
    "G4": (
        _const_row(5.0),
        _peak_row("GaussianPeak", "g", (50.0, 50.0, 0.6), sigma_min=0.5),
    ),
    "G5": (_const_row(2.0), _gauss("g", 15.0, 50.0, 4.0)),
    "G6": _G1_ROWS,
    "G7": _G1_ROWS,
    "G8": (
        _gauss("p1", 60.0, 30.0, 3.0),
        _gauss("p2", 100.0, 42.0, 4.0),
        _gauss("p3", 80.0, 55.0, 3.5),
        _gauss("p4", 70.0, 70.0, 4.0),
    ),
    "E1": _E1_ROWS,
    "Q1": (
        (
            "QuadraticBackground",
            "bowl",
            (
                ("amplitude", 0.01, None, None),
                ("center", 40.0, None, None),
                ("offset", 5.0, None, None),
            ),
        ),
        _peak_row("LorentzianPeak", "l", (80.0, 60.0, 3.0)),
    ),
    "T1": _E1_ROWS,
    "E2": (
        ("LinearBackground", "bg", (("slope", 0.1, None, None), ("intercept", 105.0, None, None))),
        (
            "ErfcStep",
            "edge",
            (
                ("amplitude", -100.0, None, None),
                ("center", 50.0, None, None),
                ("sigma", 2.0, 0.1, None),
            ),
        ),
        _gauss("pre", 60.0, 30.0, 1.5),
    ),
    "V1": (
        _const_row(10.0),
        (
            "PseudoVoigtPeak",
            "pv",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 3.0, 0.1, None),
                ("fraction", 0.4, 0.0, 1.0),
            ),
        ),
    ),
    "V2": (
        _const_row(10.0),
        (
            "TrueVoigtPeak",
            "v",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 2.0, 0.1, None),
                ("gamma", 1.5, 0.0, None),
            ),
        ),
    ),
    "S1": (
        _E1_ROWS[0],
        (
            "TanhStep",
            "edge",
            (
                ("amplitude", 100.0, None, None),
                ("center", 50.0, None, None),
                ("sigma", 2.0, 0.1, None),
            ),
        ),
        _gauss("pre", 60.0, 30.0, 1.5),
    ),
    "S2": (
        _const_row(10.0),
        (
            "GeneralisedLogistic",
            "edge",
            (
                ("amplitude", 100.0, None, None),
                ("shift", 1.0, None, None),
                ("rate", 0.25, 0.01, None),
                ("shape", 1.5, 0.1, None),
            ),
        ),
    ),
    "S3": (
        _const_row(10.0),
        (
            "TaucEdge",
            "edge",
            (
                ("amplitude", 3.0, 0.0, None),
                ("e_gap", 4.0, None, None),
                ("exponent", 2.0, 0.1, None),
            ),
        ),
    ),
    "X1": (
        ("ConstantBackground", "bg", (("c", 5.0, None, None),)),
        (
            "DoubleExponentialDecay",
            "decay",
            (
                ("A1", 100.0, 0.0, None),
                ("lam1", 0.15, 1e-3, None),
                ("A2", 40.0, 0.0, None),
                ("lam2", 0.03, 1e-3, None),
            ),
        ),
    ),
    "X2": (
        ("ConstantBackground", "bg", (("c", 5.0, None, None),)),
        (
            "KwwDecay",
            "kww",
            (
                ("amplitude", 100.0, 0.0, None),
                ("tau", 20.0, 0.1, None),
                ("beta", 0.6, 0.05, 1.0),
            ),
        ),
    ),
    "X3": (
        (
            "PowerLawBackground",
            "bg",
            (
                ("amplitude", 2000.0, None, None),
                ("offset", 10.0, 0.5, None),
                ("shape", 1.0, 0.05, None),
            ),
        ),
        _gauss("g", 100.0, 50.0, 4.0),
    ),
    "X4": (
        ("ConstantBackground", "bg", (("c", 5.0, None, None),)),
        (
            "ExpOverLinear",
            "eol",
            (
                ("rate", 0.03, None, None),
                ("lin_const", 0.01, 1e-4, None),
                ("lin_slope", 0.001, 0.0, None),
            ),
        ),
    ),
    "P1": (
        _const_row(10.0),
        (
            "Pearson7Peak",
            "p7",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 3.0, 0.1, None),
                ("m", 2.0, 0.5, None),
            ),
        ),
    ),
    "P2": (
        _const_row(10.0),
        (
            "SplitPearson7Peak",
            "sp7",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma_l", 2.5, 0.1, None),
                ("sigma_r", 4.0, 0.1, None),
                ("m_l", 1.5, 0.5, None),
                ("m_r", 3.0, 0.5, None),
            ),
        ),
    ),
    "P3": (
        _const_row(10.0),
        (
            "MoffatPeak",
            "mo",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 4.0, 0.1, None),
                ("beta", 1.5, 0.5, None),
            ),
        ),
    ),
    "P4": (
        _const_row(10.0),
        (
            "StudentsTPeak",
            "st",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 3.0, 0.1, None),
                ("nu", 2.0, 0.1, None),
            ),
        ),
    ),
    "P5": (
        _const_row(10.0),
        (
            "LogNormalPeak",
            "ln",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 0.08, 0.001, None),
            ),
        ),
    ),
    "P6": (
        _const_row(10.0),
        (
            "SplitGaussianPeak",
            "sg",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma_l", 2.5, 0.1, None),
                ("sigma_r", 5.0, 0.1, None),
            ),
        ),
    ),
    "P7": (
        _const_row(10.0),
        (
            "SkewedGaussianPeak",
            "sk",
            (
                ("amplitude", 60.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 5.0, 0.1, None),
                ("gamma", 3.0, None, None),
            ),
        ),
    ),
    "P8": (
        _const_row(10.0),
        (
            "ExpGaussianPeak",
            "emg",
            (
                ("amplitude", 700.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 2.0, 0.1, None),
                ("gamma", 0.4, 0.0, None),
            ),
        ),
    ),
    "N1": (
        (
            "Mgh09Rational",
            "k",
            (
                ("amplitude", 100.0, None, None),
                ("num_lin", 2.0, None, None),
                ("den_lin", -2.0, None, None),
                ("den_const", 4.0, None, None),
            ),
        ),
    ),
    "N2": (
        (
            "RationalCubic",
            "k",
            (
                ("a0", 10.0, None, None),
                ("a1", 50.0, None, None),
                ("a2", 5.0, None, None),
                ("a3", 0.0, None, None),
                ("b1", -0.1, None, None),
                ("b2", 0.05, None, None),
                ("b3", 0.0, None, None),
            ),
        ),
    ),
    "N3": (
        _const_row(10.0),
        ("PowerSaturation", "k", (("amplitude", 100.0, None, None), ("rate", 0.3, 0.01, None))),
    ),
    "N4": (
        _const_row(10.0),
        (
            "SaturatingExponential",
            "k",
            (("amplitude", 100.0, None, None), ("rate", 0.3, 0.01, None)),
        ),
    ),
    "R1": (
        (
            "FanoResonance",
            "fano",
            (
                ("amplitude", 20.0, 0.0, None),
                ("center", 50.0, None, None),
                ("gamma", 3.0, 0.1, None),
                ("q", 2.0, None, None),
            ),
        ),
    ),
    "R2": (
        (
            "BreitWignerFano",
            "bwf",
            (
                ("amplitude", 20.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 6.0, 0.1, None),
                ("q", -2.0, None, None),
            ),
        ),
    ),
    "R3": (
        _const_row(10.0),
        (
            "DoniachSunjicPeak",
            "ds",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 2.0, 0.1, None),
                ("gamma", 0.15, 0.0, 1.0),
            ),
        ),
    ),
    "R4": (
        _const_row(10.0),
        (
            "HarmonicOscillatorBand",
            "osc",
            (
                ("amplitude", 9.0e6, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 6.0, 0.1, None),
            ),
        ),
    ),
    "R5": (
        _const_row(10.0),
        (
            "AsymmetricBand",
            "band",
            (
                ("amplitude", 200.0, 0.0, None),
                ("center", 50.0, None, None),
                ("sigma", 4.0, 0.1, None),
                ("k", 0.5, None, None),
            ),
        ),
    ),
    "R6": (
        (
            "CauchyDispersion",
            "n",
            (("a", 1.5, None, None), ("b", 4.0e3, None, None), ("c", 1.0e8, None, None)),
        ),
    ),
    "D1": (_const_row(10.0), _gauss("a", 50.0, 50.0, 4.0), _gauss("b", 50.0, 50.0, 4.0)),
    "D2": (*_G1_ROWS, _gauss("far", 50.0, 300.0, 4.0)),
    "D3": (
        (
            "QuadraticBackground",
            "bowl",
            (
                ("amplitude", 0.0, None, None),
                ("center", 50.0, None, None),
                ("offset", 10.0, None, None),
            ),
        ),
        _gauss("g", 100.0, 60.0, 4.0),
    ),
    "D4": _G1_ROWS,
    "D5": _G1_ROWS,
    "D6": (*_G1_ROWS, _gauss("absent", 0.01, 70.0, 4.0)),
    "D7": (_const_row(10.0), _gauss("a", 50.0, 49.6, 4.0), _gauss("b", 50.0, 50.4, 4.0)),
    "D8": (_const_row(10.0), _gauss("g", 100.0, 10000000000050.0, 3.0)),
    "D9": (
        (
            "SaturatingExponential",
            "k",
            (("amplitude", 100.0, None, None), ("rate", 8.0, 0.01, None)),
        ),
    ),
    "L1": _G1_ROWS,
    "H1": (_const_row(2.0), _gauss("g", 15.0, 50.0, 4.0)),
    "H2": _G1_ROWS,
    "M1": (
        (
            "LorentzianPeak",
            "iron_1",
            (
                ("amplitude", -90000.0, None, None),
                ("center", -5.306553679580353, None, None),
                ("sigma", 0.15, 0.01, None),
            ),
        ),
        (
            "LorentzianPeak",
            "iron_2",
            (
                ("amplitude", -60000.0, None, None),
                ("center", -3.072112399138156, None, None),
                ("sigma", 0.15, None, None),
            ),
        ),
        (
            "LorentzianPeak",
            "iron_3",
            (
                ("amplitude", -30000.0, None, None),
                ("center", -0.8376711186959591, None, None),
                ("sigma", 0.15, None, None),
            ),
        ),
        (
            "LorentzianPeak",
            "iron_4",
            (
                ("amplitude", -30000.0, None, None),
                ("center", 0.8376711186959591, None, None),
                ("sigma", 0.15, None, None),
            ),
        ),
        (
            "LorentzianPeak",
            "iron_5",
            (
                ("amplitude", -60000.0, None, None),
                ("center", 3.072112399138156, None, None),
                ("sigma", 0.15, None, None),
            ),
        ),
        (
            "LorentzianPeak",
            "iron_6",
            (
                ("amplitude", -90000.0, None, None),
                ("center", 5.306553679580353, None, None),
                ("sigma", 0.15, None, None),
            ),
        ),
        ("ConstantBackground", "baseline", (("c", 1000000.0, None, None),)),
    ),
    "M2": (
        (
            "LorentzianPeak",
            "ka_major",
            (
                ("amplitude", 500.0, 0.0, None),
                ("center", 8047.78, 8042.78, 8052.78),
                ("sigma", 1.5, 0.1, 10.0),
            ),
        ),
        (
            "LorentzianPeak",
            "ka_minor",
            (
                ("amplitude", 250.0, None, None),
                ("center", 8027.83, None, None),
                ("sigma", 1.5, None, None),
            ),
        ),
        ("ConstantBackground", "level", (("c", 10.0, None, None),)),
    ),
    "M3": (
        (
            "ArctanStep",
            "edge",
            (
                ("amplitude", 1.0, 0.0, None),
                ("center", 8979.0, 8969.0, 8989.0),
                ("sigma", 1.5, 0.1, 10.0),
            ),
        ),
        (
            "GaussianPeak",
            "white_line",
            (
                ("amplitude", 0.5, 0.0, None),
                ("center", 8995.0, 8985.0, 9010.0),
                ("sigma", 3.0, 0.3, 12.0),
            ),
        ),
        ("ConstantBackground", "level", (("c", 0.0, None, None),)),
    ),
    "M4": (
        (
            "LorentzianPeak",
            "fe_1",
            (
                ("amplitude", -50000.0, None, None),
                ("center", -0.050000000000000044, None, None),
                ("sigma", 0.15, 0.01, None),
            ),
        ),
        (
            "LorentzianPeak",
            "fe_2",
            (
                ("amplitude", -50000.0, None, None),
                ("center", 0.75, None, None),
                ("sigma", 0.15, None, None),
            ),
        ),
        ("ConstantBackground", "baseline", (("c", 1000000.0, None, None),)),
    ),
    "M5": (
        (
            "GaussianPeak",
            "elastic",
            (
                ("amplitude", 100.0, 0.0, None),
                ("center", 0.0, -0.2, 0.2),
                ("sigma", 0.1, 0.005, 0.5),
            ),
        ),
        (
            "GaussianPeak",
            "loss",
            (("amplitude", 50.0, 0.0, None), ("center", 1.0, 0.3, 3.0), ("sigma", 0.2, 0.005, 1.0)),
        ),
        ("ConstantBackground", "level", (("c", 0.0, None, None),)),
    ),
    "M6": (
        (
            "GaussianPeak",
            "ti2p_major",
            (
                ("amplitude", 1.0, 0.0, None),
                ("center", 458.5, 456.5, 460.5),
                ("sigma", 0.6, 0.05, 3.0),
            ),
        ),
        (
            "GaussianPeak",
            "ti2p_minor",
            (
                ("amplitude", 0.5, None, None),
                ("center", 464.2, None, None),
                ("sigma", 0.6, None, None),
            ),
        ),
    ),
}

AXES: dict[CaseName, AxisGrid] = {
    "G1": _AXIS_100,
    "G2": _AXIS_100,
    "G3": _AXIS_100,
    "G4": _AXIS_G4,
    "G5": _AXIS_100,
    "G6": _AXIS_100,
    "G7": _AXIS_100,
    "G8": _AXIS_100,
    "E1": _AXIS_100,
    "Q1": _AXIS_100,
    "T1": _AXIS_100,
    "E2": _AXIS_100,
    "V1": _AXIS_100,
    "V2": _AXIS_100,
    "S1": _AXIS_100,
    "S2": _AXIS_S2,
    "S3": _AXIS_S3,
    "X1": _AXIS_100,
    "X2": _AXIS_100,
    "X3": _AXIS_100,
    "X4": _AXIS_100,
    "P1": _AXIS_100,
    "P2": _AXIS_100,
    "P3": _AXIS_100,
    "P4": _AXIS_100,
    "P5": _AXIS_100,
    "P6": _AXIS_100,
    "P7": _AXIS_100,
    "P8": _AXIS_100,
    "N1": _AXIS_N,
    "N2": _AXIS_N,
    "N3": _AXIS_N,
    "N4": _AXIS_N,
    "R1": _AXIS_100,
    "R2": _AXIS_100,
    "R3": _AXIS_100,
    "R4": _AXIS_100,
    "R5": _AXIS_100,
    "R6": AxisGrid(lo=400.0, hi=1000.0, n=301, unit="nm"),
    "D1": _AXIS_100,
    "D2": _AXIS_100,
    "D3": _AXIS_100,
    "D4": _AXIS_100,
    "D5": _AXIS_100,
    "D6": _AXIS_100,
    "D7": _AXIS_100,
    "D8": AxisGrid(lo=10000000000000.0, hi=10000000000100.0, n=401, unit="s"),
    "D9": AxisGrid(lo=1.0, hi=20.0, n=41, unit="s"),
    "L1": _AXIS_100,
    "M1": AxisGrid(lo=-8.0, hi=8.0, n=401, unit="mm/s"),
    "M2": AxisGrid(lo=8000.0, hi=8080.0, n=401, unit="eV"),
    "M3": AxisGrid(lo=8940.0, hi=9040.0, n=401, unit="eV"),
    "M4": AxisGrid(lo=-4.0, hi=4.0, n=401, unit="mm/s"),
    "M5": AxisGrid(lo=-1.0, hi=4.0, n=401, unit="eV"),
    "M6": AxisGrid(lo=450.0, hi=475.0, n=401, unit="eV"),
    "H1": AxisGrid(lo=0.0, hi=100.0, n=1601, unit="eV"),
    "H2": AxisGrid(lo=0.0, hi=100.0, n=1601, unit="eV"),
}

NOISES: dict[CaseName, Noise] = {
    "G1": GaussianNoise(sigma=1.0),
    "G2": GaussianNoise(sigma=1.0),
    "G3": GaussianNoise(sigma=0.5),
    "G4": GaussianNoise(sigma=1.0),
    "G5": PoissonNoise(scale=1.0),
    "G6": HeteroNoise(a=0.25, b=0.05),
    "G7": AR1Noise(sigma=1.0, rho=0.5),
    "G8": GaussianNoise(sigma=1.0),
    "E1": GaussianNoise(sigma=1.0),
    "Q1": GaussianNoise(sigma=1.0),
    "E2": GaussianNoise(sigma=1.0),
    "V1": GaussianNoise(sigma=1.0),
    "V2": GaussianNoise(sigma=1.0),
    "S1": GaussianNoise(sigma=1.0),
    "S2": GaussianNoise(sigma=1.0),
    "S3": GaussianNoise(sigma=1.0),
    "X1": GaussianNoise(sigma=1.0),
    "X2": GaussianNoise(sigma=1.0),
    "X3": GaussianNoise(sigma=1.0),
    "X4": GaussianNoise(sigma=1.0),
    "P1": GaussianNoise(sigma=1.0),
    "P2": GaussianNoise(sigma=1.0),
    "P3": GaussianNoise(sigma=1.0),
    "P4": GaussianNoise(sigma=1.0),
    "P5": GaussianNoise(sigma=1.0),
    "P6": GaussianNoise(sigma=1.0),
    "P7": GaussianNoise(sigma=1.0),
    "P8": GaussianNoise(sigma=1.0),
    "N1": GaussianNoise(sigma=1.0),
    "N2": GaussianNoise(sigma=1.0),
    "N3": GaussianNoise(sigma=1.0),
    "N4": GaussianNoise(sigma=1.0),
    "R1": GaussianNoise(sigma=1.0),
    "R2": GaussianNoise(sigma=1.0),
    "R3": GaussianNoise(sigma=1.0),
    "R4": GaussianNoise(sigma=1.0),
    "R5": GaussianNoise(sigma=1.0),
    "R6": GaussianNoise(sigma=1.0e-4),
    "D1": GaussianNoise(sigma=1.0),
    "D2": GaussianNoise(sigma=1.0),
    "D3": GaussianNoise(sigma=1.0),
    "D4": GaussianNoise(sigma=1.0),
    "D5": GaussianNoise(sigma=1.0),
    "D6": GaussianNoise(sigma=1.0),
    "D7": GaussianNoise(sigma=1.0),
    "D8": GaussianNoise(sigma=1.0),
    "D9": GaussianNoise(sigma=1.0),
    "L1": GaussianNoise(sigma=1.0),
    "M1": GaussianNoise(sigma=900.0),
    "M2": GaussianNoise(sigma=5.0),
    "M3": GaussianNoise(sigma=0.005),
    "M4": GaussianNoise(sigma=500.0),
    "M5": GaussianNoise(sigma=1.0),
    "M6": GaussianNoise(sigma=0.01),
    "H1": PoissonNoise(scale=1.0),
    "H2": HeteroNoise(a=0.25, b=0.05),
}

_D4_START = StartRule(stream=1104, rel_scale=0.2, center_scale=2.5, max_iterations=1)

EXPECTED_CASES: tuple[GateCase, ...] = (
    GateCase(
        name="G1",
        regime="bands",
        stream=1,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1001),
    ),
    GateCase(
        name="G2",
        regime="bands",
        stream=2,
        scaled_applicable=True,
        snr=80.0,
        start=StartRule(stream=1002),
    ),
    GateCase(
        name="G3",
        regime="warn",
        stream=3,
        scaled_applicable=True,
        snr=200.0,
        signal_floors=(SignalFloor(kind="shifted_estimates", reference_rate=0.998),),
        start=StartRule(stream=1003),
        reports_bands=True,
    ),
    GateCase(
        name="G4",
        regime="bands",
        stream=4,
        scaled_applicable=True,
        snr=50.0,
        start=StartRule(stream=1004),
    ),
    GateCase(
        name="G5",
        regime="bands",
        stream=5,
        scaled_applicable=False,
        snr=4.0,
        start=StartRule(stream=1005),
    ),
    GateCase(
        name="G6",
        regime="bands",
        stream=6,
        scaled_applicable=False,
        snr=42.0,
        start=StartRule(stream=1006),
    ),
    GateCase(
        name="G7",
        regime="warn",
        stream=7,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(SignalFloor(kind="correlated_residuals", reference_rate=0.998),),
        start=StartRule(stream=1007),
        reports_bands=True,
    ),
    GateCase(
        name="G8",
        regime="bands",
        stream=8,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1008),
    ),
    GateCase(
        name="E1",
        regime="bands",
        stream=9,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1009),
    ),
    GateCase(
        name="Q1",
        regime="bands",
        stream=10,
        scaled_applicable=True,
        snr=80.0,
        start=StartRule(stream=1010),
    ),
    GateCase(
        name="T1",
        regime="bands",
        stream=11,
        scaled_applicable=True,
        snr=55.0,
        start=StartRule(stream=1011),
    ),
    GateCase(
        name="E2",
        regime="bands",
        stream=12,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1012),
    ),
    GateCase(
        name="V1",
        regime="bands",
        stream=13,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1013),
    ),
    GateCase(
        name="V2",
        regime="bands",
        stream=14,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1014),
    ),
    *(
        GateCase(
            name=name,
            regime="bands",
            stream=stream,
            scaled_applicable=True,
            snr=100.0,
            start=StartRule(stream=1000 + stream),
        )
        for name, stream in (("S1", 40), ("S2", 41), ("S3", 42))
    ),
    GateCase(
        name="X1",
        regime="bands",
        stream=50,
        scaled_applicable=True,
        snr=140.0,
        start=StartRule(stream=1050),
    ),
    GateCase(
        name="X2",
        regime="bands",
        stream=51,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1051),
    ),
    GateCase(
        name="X3",
        regime="bands",
        stream=52,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1052),
    ),
    GateCase(
        name="X4",
        regime="bands",
        stream=53,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1053),
    ),
    *(
        GateCase(
            name=name,
            regime="bands",
            stream=stream,
            scaled_applicable=True,
            snr=snr,
            start=StartRule(stream=1000 + stream),
        )
        for name, stream, snr in (
            ("P1", 20, 100.0),
            ("P2", 21, 100.0),
            ("P3", 22, 100.0),
            ("P4", 23, 100.0),
            ("P5", 24, 100.0),
            ("P6", 25, 100.0),
            ("P7", 26, 98.9),
            ("P8", 27, 101.7),
        )
    ),
    *(
        GateCase(
            name=name,
            regime="bands",
            stream=stream,
            scaled_applicable=True,
            snr=100.0,
            start=StartRule(stream=1000 + stream),
        )
        for name, stream in (("N1", 60), ("N2", 61), ("N3", 62), ("N4", 63))
    ),
    GateCase(
        name="R1",
        regime="bands",
        stream=30,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1030),
    ),
    GateCase(
        name="R2",
        regime="bands",
        stream=31,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1031),
    ),
    GateCase(
        name="R3",
        regime="bands",
        stream=32,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1032),
    ),
    GateCase(
        name="R4",
        regime="bands",
        stream=33,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1033),
    ),
    GateCase(
        name="R5",
        regime="bands",
        stream=34,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1034),
    ),
    GateCase(
        name="R6",
        regime="bands",
        stream=35,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1035),
    ),
    GateCase(
        name="L1",
        regime="bands",
        stream=15,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1015, solver="lm"),
    ),
    GateCase(
        name="M1",
        regime="bands",
        stream=70,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1070),
        template="alpha_iron_sextet",
    ),
    GateCase(
        name="M2",
        regime="bands",
        stream=71,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1071),
        template="cu_k_alpha",
    ),
    GateCase(
        name="M3",
        regime="bands",
        stream=72,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1072),
        template="cu_k_edge",
    ),
    GateCase(
        name="M4",
        regime="bands",
        stream=73,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1073),
        template="fe57_doublet",
    ),
    GateCase(
        name="M5",
        regime="bands",
        stream=74,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1074),
        template="rixs_loss_cut",
    ),
    GateCase(
        name="M6",
        regime="bands",
        stream=75,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1075),
        template="ti_2p_oxide",
    ),
    GateCase(
        name="H1",
        regime="bands",
        stream=76,
        scaled_applicable=False,
        snr=4.0,
        start=StartRule(stream=1076),
    ),
    GateCase(
        name="H2",
        regime="bands",
        stream=77,
        scaled_applicable=False,
        snr=42.0,
        start=StartRule(stream=1077),
    ),
    GateCase(
        name="D1",
        regime="warn",
        stream=101,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(
            SignalFloor(kind="non_stationary_endpoint", reference_rate=7 / 500),
            SignalFloor(kind="engine_not_converged", reference_rate=3 / 500),
            SignalFloor(kind="no_sigma", reference_rate=9 / 500),
            SignalFloor(kind="rank_deficient", reference_rate=1 / 500),
            SignalFloor(kind="parameter_at_bound", reference_rate=8 / 500),
            SignalFloor(kind="component_not_significant", reference_rate=401 / 500),
            SignalFloor(kind="component_not_required", reference_rate=0.998),
        ),
        start=StartRule(stream=1101),
    ),
    GateCase(
        name="D2",
        regime="warn",
        stream=102,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(
            SignalFloor(kind="no_sigma", reference_rate=1.0),
            SignalFloor(kind="rank_deficient", reference_rate=1.0),
            SignalFloor(kind="component_not_required", reference_rate=1.0),
            SignalFloor(kind="stopped_on_plateau", reference_rate=0.998),
        ),
        start=StartRule(stream=1102),
    ),
    GateCase(
        name="D3",
        regime="warn",
        stream=103,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(
            SignalFloor(kind="non_stationary_endpoint", reference_rate=31 / 500),
            SignalFloor(kind="engine_not_converged", reference_rate=35 / 500),
            SignalFloor(kind="vertex_undefined", reference_rate=499 / 500),
            SignalFloor(kind="parameter_poorly_determined", reference_rate=0.998),
        ),
        start=StartRule(stream=1103),
    ),
    GateCase(
        name="D4",
        regime="warn",
        stream=104,
        scaled_applicable=True,
        snr=100.0,
        conditional_dchi2=1.0,
        signal_floors=(
            SignalFloor(kind="non_stationary_endpoint", reference_rate=338 / 338),
            SignalFloor(kind="engine_not_converged", reference_rate=338 / 338),
            SignalFloor(kind="component_not_required", reference_rate=91 / 338),
        ),
        start=_D4_START,
    ),
    GateCase(
        name="D5",
        regime="warn",
        stream=105,
        scaled_applicable=False,
        snr=100.0,
        signal_floors=(SignalFloor(kind="chi2_inconsistent_with_sigma", reference_rate=1.0),),
        start=StartRule(stream=1105),
        stated_sigma=0.5,
    ),
    GateCase(
        name="D6",
        regime="warn",
        stream=106,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(
            SignalFloor(kind="parameter_at_bound", reference_rate=0.06),
            SignalFloor(kind="component_not_required", reference_rate=0.99),
        ),
        start=StartRule(stream=1106),
    ),
    GateCase(
        name="D7",
        regime="warn",
        stream=107,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(SignalFloor(kind="ill_conditioned", reference_rate=0.1),),
        start=StartRule(stream=1107),
    ),
    GateCase(
        name="D8",
        regime="warn",
        stream=108,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(
            SignalFloor(kind="no_covariance", reference_rate=498 / 500),
            SignalFloor(kind="stationarity_not_checked", reference_rate=0.998),
            SignalFloor(kind="derivative_unresolved", reference_rate=0.998),
        ),
        start=StartRule(stream=1108),
    ),
    GateCase(
        name="D9",
        regime="warn",
        stream=109,
        scaled_applicable=True,
        snr=100.0,
        signal_floors=(
            SignalFloor(kind="profile_not_closed", reference_rate=483 / 500),
            SignalFloor(kind="profile_refit_failed", reference_rate=286 / 500),
        ),
        start=StartRule(stream=1109),
    ),
)

ALL_NAMES: tuple[CaseName, ...] = tuple(case.name for case in EXPECTED_CASES)


def _rows_of(model: FitModel) -> tuple[ComponentRow, ...]:
    return tuple(
        (
            type(component).__name__,
            component.id,
            tuple(
                (name, spec.value, spec.min, spec.max)
                for name, spec in component_parameters(component)
            ),
        )
        for component in model.components
    )


def _vary_flags(model: FitModel) -> list[bool]:
    return [
        spec.vary for component in model.components for _, spec in component_parameters(component)
    ]


def _width_of(kind: str, truth: dict[str, float]) -> float:
    """Return the axis width of a pinned component row, 0 for one without a centre.

    Args:
        kind (str): The class name of the row.
        truth (dict[str, float]): Its true values by parameter name.

    Returns:
        float: The width that scales its centre's draw.
    """
    if "sigma_l" in truth:
        return (truth["sigma_l"] + truth["sigma_r"]) / 2.0
    if kind == "LogNormalPeak":
        return truth["center"] * truth["sigma"]
    return truth.get("sigma", truth.get("gamma", 0.0))


FIXED_FLAGS: Final[dict[CaseName, list[bool]]] = {
    "N2": [True, True, True, False, True, True, False],
    "M1": [
        True,
        True,
        True,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        True,
    ],
    "M2": [True, True, True, False, False, False, True],
    "M4": [True, True, True, False, True, False, True],
    "M6": [True, True, True, False, False, False],
}
"""The vary flags of the cases with a parameter that is fixed or tied: N2 holds ``a3`` and ``b3`` at
0, and M1, M2, M4 and M6 carry the ties of their templates."""


def _expected_start(case: CaseName, replicate: int, base_seed: int) -> list[float]:
    """Recompute the start of a replicate from the pinned table with one vectorised draw.

    One normal per free parameter; a fixed parameter (`FIXED_FLAGS`) keeps its truth.

    Args:
        case (CaseName): The case.
        replicate (int): The replicate.
        base_seed (int): The base seed.

    Returns:
        list[float]: The start values in model order.
    """
    rule = next(c.start for c in EXPECTED_CASES if c.name == case)
    rows = [(kind, params) for kind, _, params in MODELS[case]]
    vary = FIXED_FLAGS.get(case, [True] * sum(len(params) for _, params in rows))
    flags = iter(vary)
    free = vary.count(True)
    rng = np.random.Generator(np.random.PCG64(replicate_seed(base_seed, rule.stream, replicate)))
    z = rng.standard_normal(free)
    values: list[float] = []
    index = 0
    for kind, params in rows:
        width = _width_of(kind, {name: value for name, value, _, _ in params})
        for name, value, lo, hi in params:
            if not next(flags):
                values.append(value)
                continue
            if name == "center" and kind in _CENTRE_KINDS:
                start = value + rule.center_scale * width * float(z[index])
            else:
                start = value * (1.0 + rule.rel_scale * float(z[index]))
            if lo is not None:
                start = max(start, lo)
            if hi is not None:
                start = min(start, hi)
            values.append(start)
            index += 1
    return values


def _start_values(model: FitModel) -> list[float]:
    return [
        spec.value for component in model.components for _, spec in component_parameters(component)
    ]


def test_the_case_order_and_names() -> None:
    assert tuple(case.name for case in CASES) == (
        "G1",
        "G2",
        "G3",
        "G4",
        "G5",
        "G6",
        "G7",
        "G8",
        "E1",
        "Q1",
        "T1",
        "E2",
        "V1",
        "V2",
        "S1",
        "S2",
        "S3",
        "X1",
        "X2",
        "X3",
        "X4",
        "P1",
        "P2",
        "P3",
        "P4",
        "P5",
        "P6",
        "P7",
        "P8",
        "N1",
        "N2",
        "N3",
        "N4",
        "R1",
        "R2",
        "R3",
        "R4",
        "R5",
        "R6",
        "L1",
        *("M1", "M2", "M3", "M4", "M5", "M6", "H1", "H2"),
        *("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9"),
    )
    assert len(CASES) == 57


@pytest.mark.parametrize("want", EXPECTED_CASES, ids=ALL_NAMES)
def test_every_case_matches_the_pre_registered_table(want: GateCase) -> None:
    got = next(case for case in CASES if case.name == want.name)
    assert got.regime == want.regime
    assert got.stream == want.stream
    assert got.scaled_applicable is want.scaled_applicable
    assert got.snr == want.snr
    assert got.conditional_dchi2 == want.conditional_dchi2
    assert got.signal_floors == want.signal_floors
    assert got.start == want.start
    assert got == want


@pytest.mark.parametrize("want", EXPECTED_CASES, ids=ALL_NAMES)
def test_every_start_rule_field_is_pinned(want: GateCase) -> None:
    got = next(case for case in CASES if case.name == want.name).start
    expected_rel, expected_centre, expected_iterations = (
        (0.2, 2.5, 1) if want.name == "D4" else (0.05, 0.1, 200)
    )
    assert got.stream == 1000 + want.stream
    assert got.rel_scale == expected_rel
    assert got.center_scale == expected_centre
    assert got.clip_to_bounds is True
    assert got.max_iterations == expected_iterations
    assert got.tolerance == 1e-12
    assert got.solver == ("lm" if want.name == "L1" else "trf")


@pytest.mark.parametrize("name", [n for n in ALL_NAMES if n != "T1"])
def test_every_case_model_axis_and_noise_are_pinned(name: CaseName) -> None:
    spec = case_spec(name, 0)
    assert _rows_of(spec.model) == MODELS[name]
    assert spec.axis == AXES[name]
    assert spec.noise == NOISES[name]
    assert _vary_flags(spec.model) == FIXED_FLAGS.get(name, [True] * len(_vary_flags(spec.model)))


def test_t1_is_the_fitted_e1_template_at_s_n_55_of_its_peak() -> None:
    spec = case_spec("T1", 0)
    assert spec.axis == _AXIS_100
    rows = _rows_of(spec.model)
    assert [(kind, cid) for kind, cid, _ in rows] == [(kind, cid) for kind, cid, _ in _E1_ROWS]
    for (_, _, got), (_, _, want) in zip(rows, _E1_ROWS, strict=True):
        for (name, value, lo, hi), (want_name, want_value, want_lo, want_hi) in zip(
            got, want, strict=True
        ):
            assert name == want_name
            assert (lo, hi) == (want_lo, want_hi)
            assert value == pytest.approx(want_value, rel=0.1, abs=0.1)
    assert isinstance(spec.noise, GaussianNoise)
    # Closed form: a Gaussian's maximum is its amplitude; the edge is not a peak.
    pre = next(c for c in spec.model.components if c.id == "pre")
    assert isinstance(pre, GaussianPeak)
    assert spec.noise.sigma == pytest.approx(pre.amplitude.value / 55.0, rel=1e-6)
    assert spec.noise.sigma == pytest.approx(1.08801, rel=1e-5)


@pytest.mark.parametrize("name", ALL_NAMES)
def test_case_truth_lists_every_free_parameter_in_model_order(name: CaseName) -> None:
    if name == "T1":
        names = [f"{cid}.{pname}" for _, cid, params in _E1_ROWS for pname, _, _, _ in params]
        assert [t.name for t in case_truth(name)] == names
        return
    every = [
        ParameterTruth(name=f"{cid}.{pname}", value=value)
        for _, cid, params in MODELS[name]
        for pname, value, _, _ in params
    ]
    vary = FIXED_FLAGS.get(name, [True] * len(every))
    expected = tuple(truth for truth, free in zip(every, vary, strict=True) if free)
    assert case_truth(name) == expected


def test_the_axis_of_g1_is_401_points_from_0_to_100_in_steps_of_a_quarter() -> None:
    axis = np.asarray(generate(case_spec("G1", 0)).axis)
    assert axis.shape == (401,)
    assert axis[0] == 0.0
    assert axis[-1] == 100.0
    assert np.diff(axis) == pytest.approx(0.25, abs=1e-12)


def test_the_axis_of_g4_is_81_points_from_40_to_60_in_steps_of_a_quarter() -> None:
    axis = np.asarray(generate(case_spec("G4", 0)).axis)
    assert axis.shape == (81,)
    assert axis[0] == 40.0
    assert axis[-1] == 60.0
    assert np.diff(axis) == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize(
    "name",
    [
        *("E1", "Q1", "E2", "V1", "V2"),
        *("X1", "X2", "X3", "X4"),
        *("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"),
        *("D1", "D2", "D3", "D4", "D5", "D6", "D7", "L1"),
    ],
)
def test_the_new_cases_share_the_401_point_axis(name: CaseName) -> None:
    axis = np.asarray(generate(case_spec(name, 0)).axis)
    assert axis.shape == (401,)
    assert (axis[0], axis[-1]) == (0.0, 100.0)
    assert np.diff(axis) == pytest.approx(0.25, abs=1e-12)


def test_g1_axis_is_the_g1_scenario_axis() -> None:
    assert _g1_axis() == AxisGrid(lo=0.0, hi=100.0, n=401, unit="eV")


def test_constant_is_the_g1_background_at_level_10() -> None:
    assert _constant() == ConstantBackground(id="bg", c=ParameterSpec(value=10.0))
    assert _constant().c.min is None
    assert _constant().c.max is None


def test_peak_builds_a_gaussian_with_amplitude_floor_zero_and_width_floor_one_tenth() -> None:
    peak = _peak(GaussianPeak, "x", 1.5, 2.5, 3.5)
    assert type(peak) is GaussianPeak
    assert peak.id == "x"
    assert peak.amplitude == ParameterSpec(value=1.5, min=0.0)
    assert peak.center == ParameterSpec(value=2.5)
    assert peak.sigma == ParameterSpec(value=3.5, min=0.1)
    assert (peak.amplitude.min, peak.amplitude.max) == (0.0, None)
    assert (peak.center.min, peak.center.max) == (None, None)
    assert (peak.sigma.min, peak.sigma.max) == (0.1, None)


def test_peak_builds_a_lorentzian_the_same_way() -> None:
    peak = _peak(LorentzianPeak, "y", 7.0, -2.0, 0.5)
    assert type(peak) is LorentzianPeak
    assert peak.id == "y"
    assert peak.amplitude == ParameterSpec(value=7.0, min=0.0)
    assert peak.center == ParameterSpec(value=-2.0)
    assert peak.sigma == ParameterSpec(value=0.5, min=0.1)


def test_bands_builds_a_scaled_bands_case_by_default() -> None:
    case = _bands("E1", 9, 33.5)
    assert case == GateCase(
        name="E1",
        regime="bands",
        stream=9,
        scaled_applicable=True,
        snr=33.5,
        start=StartRule(stream=1009),
    )
    assert case.signal_floors == ()
    assert case.conditional_dchi2 is None


def test_bands_can_switch_the_scaled_row_off() -> None:
    case = _bands("G5", 5, 4.0, scaled=False)
    assert case.scaled_applicable is False
    assert (case.name, case.regime, case.stream, case.snr) == ("G5", "bands", 5, 4.0)
    assert case.start == StartRule(stream=1005)


def test_bands_draws_its_start_from_stream_1000_plus_its_own() -> None:
    assert _bands("Q1", 10, 80.0).start.stream == 1010
    assert _bands("G2", 2, 80.0).start.stream == 1002


def test_warn_builds_a_warn_case_on_snr_100_with_the_default_start() -> None:
    case = _warn("D1", 101)
    assert case == GateCase(
        name="D1",
        regime="warn",
        stream=101,
        scaled_applicable=True,
        snr=100.0,
        start=StartRule(stream=1101),
    )
    assert case.conditional_dchi2 is None
    assert case.signal_floors == ()
    assert case.regime == "warn"


def test_warn_passes_floors_the_condition_and_an_explicit_start_through() -> None:
    floors = (SignalFloor(kind="no_sigma", reference_rate=0.25),)
    start = StartRule(stream=7, rel_scale=0.3, center_scale=1.5, max_iterations=3)
    case = _warn("D4", 104, dchi2=2.5, floors=floors, start=start)
    assert case.name == "D4"
    assert case.stream == 104
    assert case.conditional_dchi2 == 2.5
    assert case.signal_floors == floors
    assert case.start == start
    assert case.start.stream == 7
    assert case.scaled_applicable is True
    assert case.snr == 100.0


def test_warn_without_a_start_draws_from_stream_1000_plus_its_own() -> None:
    assert _warn("D2", 102).start == StartRule(stream=1102)
    assert _warn("D3", 103).start.stream == 1103


@pytest.mark.parametrize("name", ["G1", "G3", "G8"])
def test_case_spec_of_a_scenario_honours_the_base_seed(name: ScenarioName) -> None:
    assert case_spec(name, 3, base_seed=77) == scenario_spec(name, replicate=3, base_seed=77)
    assert case_spec(name, 3, base_seed=77) != case_spec(name, 3)


def test_case_spec_of_a_new_case_draws_its_seed_from_its_own_stream() -> None:
    assert case_spec("D1", 2, base_seed=99).seed == replicate_seed(99, 101, 2)
    assert case_spec("E1", 0).seed == replicate_seed(BASE_SEED, 9, 0)
    assert case_spec("D4", 5).seed == replicate_seed(BASE_SEED, 104, 5)


def test_case_request_of_a_scenario_generates_the_data_of_the_base_seed() -> None:
    request = case_request("G1", 2, "absolute", base_seed=77)
    signal = generate(case_spec("G1", 2, base_seed=77))
    assert request.data.y == signal.values
    assert request.data.y != generate(case_spec("G1", 2)).values


def test_case_request_start_follows_the_base_seed() -> None:
    other = _start_values(case_request("G1", 1, "scaled", base_seed=5).model)
    assert other == pytest.approx(_expected_start("G1", 1, 5), rel=1e-12)
    assert other != pytest.approx(_expected_start("G1", 1, BASE_SEED), rel=1e-9)


@pytest.mark.parametrize("name", [n for n in ALL_NAMES if n != "T1"])
@pytest.mark.parametrize("replicate", [0, 3])
def test_the_start_is_one_normal_draw_per_parameter_in_model_order(
    name: CaseName, replicate: int
) -> None:
    got = _start_values(case_request(name, replicate, "absolute").model)
    assert got == pytest.approx(_expected_start(name, replicate, BASE_SEED), rel=1e-12)


def test_the_start_of_g1_and_d4_replicate_zero_are_literal() -> None:
    g1 = _start_values(case_request("G1", 0, "absolute").model)
    assert g1 == pytest.approx(
        [10.496521608562674, 110.12786658614328, 49.47971904549271, 3.9717508874332927], rel=1e-12
    )
    d4 = _start_values(case_request("D4", 0, "absolute").model)
    assert d4 == pytest.approx(
        [11.876193563108808, 114.6898230376425, 55.14646726886829, 3.7841617511683783], rel=1e-12
    )


def test_the_start_keeps_the_truth_bounds_and_components() -> None:
    request = case_request("G8", 1, "absolute")
    truth = case_spec("G8", 1).model
    assert _rows_of(request.model) != _rows_of(truth)
    assert [(k, i) for k, i, _ in _rows_of(request.model)] == [
        (k, i) for k, i, _ in _rows_of(truth)
    ]
    for got, want in zip(request.model.components, truth.components, strict=True):
        for (_, got_spec), (_, want_spec) in zip(
            component_parameters(got), component_parameters(want), strict=True
        ):
            assert (got_spec.min, got_spec.max, got_spec.vary) == (
                want_spec.min,
                want_spec.max,
                want_spec.vary,
            )


def _bounded_inputs(_case: CaseName) -> CaseInputs:
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0, min=9.9, max=10.1)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=100.0, min=0.0, max=100.0),
                center=ParameterSpec(value=50.0, min=49.0, max=51.0),
                sigma=ParameterSpec(value=4.0, min=3.9, max=4.0),
            ),
        )
    )
    return _AXIS_100, model, GaussianNoise(sigma=1.0)


def test_the_start_is_clipped_into_both_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate_cases, "_case_inputs", _bounded_inputs)
    lows = ((9.9, 0.0, 49.0, 3.9), (9.9, 0.0, 49.0, 3.9))
    highs = (10.1, 100.0, 51.0, 4.0)
    rule = next(c.start for c in EXPECTED_CASES if c.name == "G1")
    hit_low = hit_high = False
    for replicate in range(6):
        model = _start_model("G1", replicate, BASE_SEED)
        got = _start_values(model)
        z = np.random.Generator(
            np.random.PCG64(replicate_seed(BASE_SEED, rule.stream, replicate))
        ).standard_normal(4)
        raw = [
            10.0 * (1.0 + 0.05 * float(z[0])),
            100.0 * (1.0 + 0.05 * float(z[1])),
            50.0 + 0.1 * 4.0 * float(z[2]),
            4.0 * (1.0 + 0.05 * float(z[3])),
        ]
        expected = [min(max(r, lo), hi) for r, lo, hi in zip(raw, lows[0], highs, strict=True)]
        assert got == pytest.approx(expected, rel=1e-12)
        hit_low = hit_low or any(g == lo for g, lo in zip(got, lows[0], strict=True))
        hit_high = hit_high or any(g == hi for g, hi in zip(got, highs, strict=True))
    assert hit_low
    assert hit_high


def _tied_inputs(_case: CaseName) -> CaseInputs:
    model = FitModel(
        components=(
            GaussianPeak(
                id="major",
                amplitude=ParameterSpec(value=100.0, min=0.0),
                center=ParameterSpec(value=50.0),
                sigma=ParameterSpec(value=4.0, min=0.1),
            ),
            GaussianPeak(
                id="minor",
                amplitude=ParameterSpec(value=50.0, vary=False),
                center=ParameterSpec(value=55.7, vary=False),
                sigma=ParameterSpec(value=4.0, vary=False),
            ),
        ),
        ties=(
            OffsetTie(
                target=ParamRef(kind="gaussian", id="minor", param="center"),
                source=ParamRef(kind="gaussian", id="major", param="center"),
                delta=5.7,
            ),
            RatioTie(
                target=ParamRef(kind="gaussian", id="minor", param="sigma"),
                source=ParamRef(kind="gaussian", id="major", param="sigma"),
                factor=1.0,
            ),
            AreaRatioTie(target_component="minor", source_component="major", factor=0.5),
        ),
    )
    return _AXIS_100, model, GaussianNoise(sigma=1.0)


def test_a_tied_model_keeps_its_ties_in_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate_cases, "_case_inputs", _tied_inputs)
    truth = _tied_inputs("G1")[1]
    assert len(truth.ties) == 3
    for replicate in range(3):
        start = _start_model("G1", replicate, BASE_SEED)
        assert start.ties == truth.ties
        assert _start_values(start) != _start_values(truth)


def test_the_upper_bound_clips_an_amplitude_start_to_exactly_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate_cases, "_case_inputs", _bounded_inputs)
    seen = [_start_values(_start_model("G1", replicate, BASE_SEED))[1] for replicate in range(8)]
    assert max(seen) == 100.0
    assert all(value <= 100.0 for value in seen)
    assert any(value < 100.0 for value in seen)


def test_settings_carry_solver_iterations_and_tolerance_of_the_start_rule() -> None:
    for name in ALL_NAMES:
        settings = case_request(name, 0, "absolute").settings
        assert settings.kind == ("lm" if name == "L1" else "trf")
        assert settings.iteration_limit == (1 if name == "D4" else 200)
        assert settings.convergence_tolerance == 1e-12


def test_settings_follow_a_custom_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    rule = StartRule(stream=1001, max_iterations=7, tolerance=1e-3, solver="lm")
    custom = GateCase(
        name="G1",
        regime="bands",
        stream=1,
        scaled_applicable=True,
        snr=100.0,
        start=rule,
    )
    monkeypatch.setitem(_CASE_BY_NAME, "G1", custom)
    settings = _settings("G1")
    assert settings.kind == "lm"
    assert settings.iteration_limit == 7
    assert settings.convergence_tolerance == 1e-3
    assert case_request("G1", 0, "absolute").settings == settings


def test_case_request_gives_true_sigma_for_absolute_and_none_for_scaled() -> None:
    signal = generate(case_spec("D2", 1))
    assert case_request("D2", 1, "absolute").data.sigma == signal.sigma
    assert case_request("D2", 1, "scaled").data.sigma is None


@pytest.mark.parametrize(
    ("n", "rate", "alpha", "expected"),
    [
        pytest.param(500, 19 / 500, 1e-4, 5, id="500-19/500-0.0001-5"),
        pytest.param(500, 20 / 500, 1e-4, 6, id="500-20/500-0.0001-6"),
        pytest.param(500, 7 / 500, 1e-4, 0, id="500-7/500-0.0001-0"),
        pytest.param(2000, 7 / 500, 1e-4, 11, id="2000-7/500-0.0001-11"),
        pytest.param(2000, 3 / 500, 1e-4, 2, id="2000-3/500-0.0001-2"),
        (500, 0.5, 1e-4, 209),
        pytest.param(338, 244 / 338, 1e-4, 213, id="338-244/338-0.0001-213"),
        pytest.param(338, 94 / 338, 1e-4, 64, id="338-94/338-0.0001-64"),
        (500, 1.0, 1e-4, 500),
        (1, 1.0, 1e-4, 1),
        (0, 0.5, 1e-4, 0),
        (0, 1.0, 1e-4, 0),
        (-3, 0.5, 1e-4, 0),
        (-3, 1.0, 1e-4, 0),
        (0, 0.0, 1e-4, 0),
    ],
)
def test_floor_count_literals(n: int, rate: float, alpha: float, expected: int) -> None:
    assert floor_count(n, rate, alpha) == expected


def test_floor_count_keeps_the_k_whose_cumulative_probability_equals_alpha() -> None:
    """For n = 1 and rate 1/2 the first partial sum is P(X = 0); alpha equal to it is tolerated."""
    log_p, log_q = math.log(0.5), math.log1p(-0.5)
    alpha = math.exp(math.lgamma(2) - math.lgamma(1) - math.lgamma(2) + 0 * log_p + 1 * log_q)
    assert floor_count(1, 0.5, alpha) == 1
    assert floor_count(1, 0.5, math.nextafter(alpha, 0.0)) == 0


def test_the_d1_drop_one_floor_allows_counting_noise_and_catches_a_lost_warning() -> None:
    """The rate 0.998 gives 494 of 500 and 1987 of 2000; scipy states what that catches."""
    case = next(case for case in CASES if case.name == "D1")
    floor = next(f for f in case.signal_floors if f.kind == "component_not_required")
    assert {n: floor_count(n, floor.reference_rate, floor.alpha) for n in (500, 2000)} == {
        500: 494,
        2000: 1987,
    }
    assert stats.binom.cdf(1986, 2000, 0.998) <= floor.alpha
    assert stats.binom.cdf(1986, 2000, 0.99) >= 0.93
    assert stats.binom.cdf(493, 500, 0.95) >= 0.99999
