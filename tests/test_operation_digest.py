"""The operation digest of a step: preimage layout, goldens and invariances.

The preimage is ``spectrafit/plan/v1``, the step kind, ``numerics_epoch`` and the RFC 8785
canonical JSON of every parameter with its default, joined by newlines, with no newline after
the JSON; the digest is ``sha256:`` plus its lowercase hex SHA-256. The golden preimages below
are written by hand from that layout and RFC 8785 (sorted keys, no whitespace, ES6 numbers:
``0.1``, ``1e-7``, ``1e+21``, ``2.0`` as ``2``), not copied from the function's output; the
golden digests are their SHA-256.

Only the golden pins spell the epoch: they run at `PINNED_EPOCH` and fail with a re-pin
message once `NUMERICS_EPOCH` is bumped, since a bump changes every digest by design. Every
other test here compares computed values and holds at any epoch.
"""

import datetime as dt
import hashlib
import importlib.metadata
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Final, Literal, assert_type

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, JsonValue, ValidationError

import spectrafit
import spectrafit.project
import spectrafit.project.hashing
import spectrafit.steps
from spectrafit.errors import SchemaError
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.prep.background_slot import BackgroundWindow, SubtractBackground
from spectrafit.prep.base import operation_of
from spectrafit.prep.combine import Combine
from spectrafit.prep.derivative import CentralDifference, Derivative
from spectrafit.prep.derivative import SavitzkyGolay as DerivativeSavitzkyGolay
from spectrafit.prep.despike import (
    Despike,
    Hampel,
    RobustWhittaker,
    RunningMedian,
    Tukey3RS3R,
)
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.mask import (
    Mask,
    MaskMethod,
    MedianDeglitch,
    NonFinite,
    Ranges,
    ValueRange,
    XRange,
)
from spectrafit.prep.merge import Merge, UnionGrid
from spectrafit.prep.regrid import BinFactor, Regrid
from spectrafit.prep.smooth import GaussianKernel, MovingAverage, SavitzkyGolay, Smooth, Smoother
from spectrafit.prep.time import ChirpCorrect, ChirpModel, ShiftT0
from spectrafit.prep.union import PREP_STEP, PrepStepSpec, load_step_toml
from spectrafit.prep.velocity import CalibrateVelocity
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.hashing import NUMERICS_EPOCH, plan_hash, plan_preimage
from spectrafit.project.operation_log import OperationLog
from spectrafit.project.operations import commit_step
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.schema import canonical_json, parse_json
from spectrafit.steps import Step, Unit
from spectrafit.steps.paths import PathPolicy

A: Final = "sha256:abababababababababababababababababababababababababababababababab"
B: Final = "sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"
DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}")
SAFE_INT: Final = 2**53 - 1  # the largest integer RFC 8785 writes exactly
PINNED_EPOCH: Final = 6  # the epoch every hand-written preimage below spells


def _epoch() -> int:
    # read at call time, so a monkeypatched bump is seen
    return spectrafit.project.hashing.NUMERICS_EPOCH


def _require_the_pinned_epoch() -> None:
    """Fail a golden pin, with the re-pin step, once ``NUMERICS_EPOCH`` is bumped."""
    epoch = _epoch()
    if epoch != PINNED_EPOCH:
        pytest.fail(
            f"NUMERICS_EPOCH is {epoch} but the golden preimages and digests in "
            f"tests/test_operation_digest.py are pinned at epoch {PINNED_EPOCH}. A bump changes "
            "every operation digest by design: re-pin them (write the new epoch into each "
            'preimage, recompute each digest as "sha256:" + hashlib.sha256(preimage).hexdigest(), '
            "set PINNED_EPOCH).",
            pytrace=False,
        )


def _header(kind: str) -> bytes:
    return b"spectrafit/plan/v1\n" + kind.encode() + b"\n" + str(_epoch()).encode() + b"\n"


def _shift_t0() -> Step:
    return ShiftT0(source=A, shift_ps=1e21)


def _chirp_correct() -> Step:
    # hashed only, never run: ChirpCorrect is a contract slot without numerics in 2.0
    return ChirpCorrect(source=A, model=ChirpModel(reference_nm=500.0, coefficients_ps=(0.1, 1e-7)))


def _mask() -> Step:
    return Mask(
        source=A,
        methods=(NonFinite(), MedianDeglitch(window_x=2.0)),
        reason="glitch at the edge",
    )


def _smooth() -> Step:
    return Smooth(source=A, method=SavitzkyGolay(window=5, polyorder=2))


def _regrid() -> Step:
    return Regrid(source=A, method="linear", target=UniformAxis(start=0.0, stop=10.0, step=0.5))


def _merge() -> Step:
    return Merge(sources=(A, B))


def _combine() -> Step:
    return Combine(source=A, other=B, operation="difference", scale=0.5, ratio_floor=1e-9)


def _derivative() -> Step:
    return Derivative(source=A, method=DerivativeSavitzkyGolay(window=7, polyorder=2))


def _despike() -> Step:
    return Despike(source=A, method=Hampel(window_x=10.0))


def _subtract_background() -> Step:
    # hashed only, never run: a contract slot without methods in 2.0
    return SubtractBackground(
        source=A,
        method="polynomial",
        windows=(BackgroundWindow(lo=7000.0, hi=7050.5),),
        degree=2,
    )


def _calibrate_velocity() -> Step:
    return CalibrateVelocity(
        source=A,
        reference=B,
        calibration=VelocityCalibration(
            reference=B,
            gain=1.02,
            offset=0.05,
            gain_sigma=0.001,
            offset_sigma=0.002,
            correlation=-0.5,
            resolved_lines=6,
        ),
    )


SHIFT_T0_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"shift_t0\n"
    b"6\n"
    b'{"shift_ps":1e+21,'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"shift_t0"}'
)
CHIRP_CORRECT_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"chirp_correct\n"
    b"6\n"
    b'{"model":{"coefficients_ps":[0.1,1e-7],"kind":"polynomial","reference_nm":500},'
    b'"resample":"linear",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"chirp_correct","time_dim":"time","wavelength_dim":"wavelength"}'
)
MASK_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"mask\n"
    b"6\n"
    b'{"methods":[{"method":"nonfinite"},'
    b'{"k_mad":6,"method":"median_deglitch","min_neighbours":3,"window_x":2}],'
    b'"reason":"glitch at the edge",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"mask"}'
)
SMOOTH_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"smooth\n"
    b"6\n"
    b'{"mask_policy":"raise",'
    b'"method":{"method":"savitzky_golay","polyorder":2,"window":5},'
    b'"short_run":"copy_unsmoothed",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"smooth"}'
)
REGRID_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"regrid\n"
    b"6\n"
    b'{"edge":"drop","method":"linear",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"regrid",'
    b'"target":{"kind":"uniform","max_points":1000000,"start":0,"step":0.5,"stop":10}}'
)
MERGE_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"merge\n"
    b"6\n"
    b'{"birge_global_warn":1.5,"birge_warn":2,'
    b'"grid":{"kind":"union","max_points":200000,"step":"smallest_input"},'
    b'"min_contrib":1,'
    b'"sources":["sha256:abababababababababababababababababababababababababababababababab",'
    b'"sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"],'
    b'"step":"merge","weighting":"inverse_variance"}'
)
COMBINE_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"combine\n"
    b"6\n"
    b'{"operation":"difference",'
    b'"other":"sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd",'
    b'"ratio_floor":1e-9,"scale":0.5,'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"combine"}'
)

DERIVATIVE_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"derivative\n"
    b"6\n"
    b'{"mask_policy":"raise",'
    b'"method":{"method":"savitzky_golay","polyorder":2,"window":7},'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"derivative"}'
)

DESPIKE_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"despike\n"
    b"6\n"
    b'{"method":{"k":6,"method":"hampel","window_x":10},'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"despike"}'
)

SUBTRACT_BACKGROUND_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"subtract_background\n"
    b"6\n"
    b'{"degree":2,"method":"polynomial",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"subtract_background","windows":[{"hi":7050.5,"lo":7000}]}'
)

CALIBRATE_VELOCITY_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"calibrate_velocity\n"
    b"6\n"
    b'{"calibration":{"correlation":-0.5,"gain":1.02,"gain_sigma":0.001,"offset":0.05,'
    b'"offset_sigma":0.002,'
    b'"reference":"sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd",'
    b'"resolved_lines":6,"warnings":[]},'
    b'"reference":"sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"calibrate_velocity"}'
)

GOLDEN: Final[tuple[tuple[str, Callable[[], Step], bytes, str], ...]] = (
    (
        "shift_t0",
        _shift_t0,
        SHIFT_T0_PREIMAGE,
        "sha256:7ec29e8e7b28c93b64ba6447c05a2a9866352564ae2585aac8820c3bc275e663",
    ),
    (
        "chirp_correct",
        _chirp_correct,
        CHIRP_CORRECT_PREIMAGE,
        "sha256:3b5e7569445b65877437d5b0b4d9cd5a53341c930ae7f8c391b4d0b32e376669",
    ),
    (
        "mask",
        _mask,
        MASK_PREIMAGE,
        "sha256:f017ce6d30be6d7051ba3945c88cd4afc0a531e90d32656aedf0e8c108f77d3c",
    ),
    (
        "smooth",
        _smooth,
        SMOOTH_PREIMAGE,
        "sha256:aa135744ac8182aefac91049134163e230d8d6a0e1da00d604ba6618c4eba6c3",
    ),
    (
        "regrid",
        _regrid,
        REGRID_PREIMAGE,
        "sha256:61adac9db490577a1682ff40b5c9dec9dff815adc9ad265a47f7842e26eb85dc",
    ),
    (
        "merge",
        _merge,
        MERGE_PREIMAGE,
        "sha256:d4adb41244f0d37e98f267e034b30c97f8adf664cfeee6938a592e1b8bba8b19",
    ),
    (
        "combine",
        _combine,
        COMBINE_PREIMAGE,
        "sha256:18136fe8950f4185ef661139b8a9a4e2ceba2025d3c81f26015828f6173dca10",
    ),
    (
        "derivative",
        _derivative,
        DERIVATIVE_PREIMAGE,
        "sha256:9b2621c90c64fff2b12ba13d25b3024f938ad915b58930a174d22867633a537f",
    ),
    (
        "despike",
        _despike,
        DESPIKE_PREIMAGE,
        "sha256:dd4eff825ecba0ae111763fcd81a0ef8bc2ae336ccfcaad393afbbfa4a0d8530",
    ),
    (
        "subtract_background",
        _subtract_background,
        SUBTRACT_BACKGROUND_PREIMAGE,
        "sha256:0290b12811a06a7a4d99de90404682a69543f0554e3c69486deac85d2ceb66c5",
    ),
    (
        "calibrate_velocity",
        _calibrate_velocity,
        CALIBRATE_VELOCITY_PREIMAGE,
        "sha256:5e8ee4410412726f8a94473a97cce6f05a83dee93e893fd26fa50acd737b912f",
    ),
)
IDS: Final = [kind for kind, _, _, _ in GOLDEN]
TAILS: Final = [(kind, make, preimage.split(b"\n", 3)[3]) for kind, make, preimage, _ in GOLDEN]
"""Kind, step and the hand-written JSON tail of each golden: the tail holds no epoch."""


def test_the_golden_covers_every_prep_step_kind() -> None:
    kinds = {step().kind for _, step, _, _ in GOLDEN}
    union_kinds = {
        member.model_fields["step"].default
        for member in (
            ShiftT0,
            ChirpCorrect,
            Mask,
            Smooth,
            Regrid,
            Merge,
            Combine,
            Derivative,
            Despike,
            SubtractBackground,
            CalibrateVelocity,
        )
    }
    assert kinds == union_kinds == set(IDS)
    assert len(kinds) == 11


@pytest.mark.parametrize(("kind", "make", "preimage", "digest"), GOLDEN, ids=IDS)
def test_the_hand_written_preimage_hashes_to_the_pinned_digest(
    kind: str, make: Callable[[], Step], preimage: bytes, digest: str
) -> None:
    assert make().kind == kind
    assert "sha256:" + hashlib.sha256(preimage).hexdigest() == digest


@pytest.mark.parametrize(("kind", "make", "preimage", "digest"), GOLDEN, ids=IDS)
def test_plan_preimage_and_plan_hash_match_the_golden(
    kind: str, make: Callable[[], Step], preimage: bytes, digest: str
) -> None:
    _require_the_pinned_epoch()
    step = make()
    assert step.kind == kind
    assert plan_preimage(step) == preimage
    assert plan_hash(step) == digest


MASK_EDGE_REASON: Final = "glitch at 7112 eV \u2013 \u00b5"
MASK_EDGE_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"mask\n"
    b"6\n"
    b'{"methods":[{"method":"ranges",'
    b'"ranges":[{"hi":7112.5,"lo":0,"y_hi":null,"y_lo":-1.5}],"where":"inside"},'
    b'{"hi":14,"lo":null,"method":"value_range"}],'
    b'"reason":"glitch at 7112 eV \xe2\x80\x93 \xc2\xb5",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"mask"}'
)


def _mask_edge() -> Step:
    return Mask(
        source=A,
        methods=(
            Ranges(ranges=(XRange(lo=-0.0, hi=7112.5, y_lo=-1.5),)),
            ValueRange(hi=14.0),
        ),
        reason=MASK_EDGE_REASON,
    )


def test_null_negative_zero_and_utf8_text_match_the_hand_written_preimage() -> None:
    r"""A Mask whose JSON holds null, a negative number, -0.0 and non-ASCII text.

    The nulls are ``y_hi`` and the ValueRange's ``lo``; RFC 8785 writes -0.0 as ``0`` (ES6
    Number::toString) and non-ASCII text as raw UTF-8, no ``\u`` escape: EN DASH U+2013 is
    E2 80 93, MICRO SIGN U+00B5 is C2 B5. Keys sort by UTF-16 code units.
    """
    _require_the_pinned_epoch()
    step = _mask_edge()
    assert MASK_EDGE_REASON.encode() == b"glitch at 7112 eV \xe2\x80\x93 \xc2\xb5"
    assert plan_preimage(step) == MASK_EDGE_PREIMAGE
    assert plan_hash(step) == "sha256:" + hashlib.sha256(MASK_EDGE_PREIMAGE).hexdigest()


MASK_ESCAPE_REASON: Final = (
    'quote " backslash \\ newline \n unit separator \x1f delete \x7f'
    " line separator \u2028 emoji \U0001f600"
)
MASK_ESCAPE_PREIMAGE: Final = (
    b"spectrafit/plan/v1\n"
    b"mask\n"
    b"6\n"
    b'{"methods":[{"method":"nonfinite"}],'
    b'"reason":"quote \\" backslash \\\\ newline \\n unit separator \\u001f delete \x7f'
    b' line separator \xe2\x80\xa8 emoji \xf0\x9f\x98\x80",'
    b'"source":"sha256:abababababababababababababababababababababababababababababababab",'
    b'"step":"mask"}'
)
r"""Written from the ECMAScript JSON.stringify string rules RFC 8785 adopts: quote and backslash
take a backslash, U+000A is ``\n``, U+001F is ``\u001f`` in lowercase hex; U+007F, U+2028 and
U+1F600 are not escaped and stay raw UTF-8 (7F, E2 80 A8, F0 9F 98 80)."""


def test_string_escapes_match_the_hand_written_preimage() -> None:
    _require_the_pinned_epoch()
    step = Mask(source=A, methods=(NonFinite(),), reason=MASK_ESCAPE_REASON)
    assert step.reason == MASK_ESCAPE_REASON
    assert {'"', "\\", "\n", "\x1f", "\x7f", "\u2028", "\U0001f600"} <= set(step.reason)
    assert b"\\u001f" in MASK_ESCAPE_PREIMAGE
    assert b"\\u001F" not in MASK_ESCAPE_PREIMAGE
    assert b"\x7f" in MASK_ESCAPE_PREIMAGE
    assert b"\\u007f" not in MASK_ESCAPE_PREIMAGE
    assert b"\\u2028" not in MASK_ESCAPE_PREIMAGE
    assert b"\\ud83d" not in MASK_ESCAPE_PREIMAGE
    assert plan_preimage(step) == MASK_ESCAPE_PREIMAGE
    assert plan_hash(step) == "sha256:" + hashlib.sha256(MASK_ESCAPE_PREIMAGE).hexdigest()


def test_an_integer_beyond_the_rfc_8785_range_validates_but_has_no_digest() -> None:
    step = Merge(sources=(A, B), min_contrib=2**60)
    assert step.min_contrib == 2**60
    with pytest.raises(SchemaError):
        plan_hash(step)
    with pytest.raises(SchemaError):
        plan_preimage(step)


def test_a_dry_run_of_an_unhashable_step_issues_no_token_and_writes_nothing(
    mcp_project: ProjectSession,
) -> None:
    step = Merge(sources=(A, B), min_contrib=2**60)
    gate = ApprovalGate(agent_commits=True)
    with pytest.raises(SchemaError):
        commit_step(step, approval=DryRun(), project=mcp_project, gate=gate, door="mcp")
    assert gate.pending_count == 0
    assert mcp_project.operations.entries() == ()


@pytest.mark.parametrize(("kind", "make", "tail"), TAILS, ids=IDS)
def test_operation_of_and_the_operation_log_store_the_full_digest(
    kind: str, make: Callable[[], Step], tail: bytes, tmp_path: Path
) -> None:
    step = make()
    operation = operation_of(step)
    assert operation.name == kind
    assert operation.digest == plan_hash(step)
    entry = OperationLog(path=tmp_path / "operations.jsonl").append(origin="human", step=step)
    assert entry.plan_hash == plan_hash(step)
    assert entry.parameters_json.encode() == tail
    assert entry.parameters_json.encode() == plan_preimage(step).split(b"\n", 3)[3]


def test_the_digest_lives_only_in_the_project_unit() -> None:
    assert not hasattr(spectrafit.steps, "plan_hash")
    assert spectrafit.project.plan_hash is plan_hash
    assert spectrafit.project.plan_preimage is plan_preimage
    assert spectrafit.project.NUMERICS_EPOCH == NUMERICS_EPOCH


def test_the_public_digest_api_has_its_declared_types() -> None:
    step = _merge()
    assert_type(spectrafit.project.plan_hash(step), str)
    assert_type(spectrafit.project.plan_preimage(step), bytes)
    assert_type(spectrafit.project.NUMERICS_EPOCH, int)


class _ProbeLow(Step):
    """Never registered: a test-local step to vary one default."""

    unit: ClassVar[Unit] = "prepare"
    kind: ClassVar[str] = "default_probe"
    summary: ClassVar[str] = "A probe step for the digest tests."
    output_model: ClassVar[type[BaseModel]] = BaseModel

    level: float = 1.0
    label: str = "probe"


class _ProbeHigh(Step):
    """The same kind and fields as `_ProbeLow`; only the default of ``level`` differs."""

    unit: ClassVar[Unit] = "prepare"
    kind: ClassVar[str] = "default_probe"
    summary: ClassVar[str] = "A probe step for the digest tests."
    output_model: ClassVar[type[BaseModel]] = BaseModel

    level: float = 2.0
    label: str = "probe"


def test_defaults_enter_the_preimage() -> None:
    assert plan_preimage(_ProbeLow()) == _header("default_probe") + b'{"label":"probe","level":1}'


def test_changing_a_default_changes_the_digest() -> None:
    low, high = _ProbeLow(), _ProbeHigh()
    assert low.kind == high.kind
    assert plan_hash(low) != plan_hash(high)
    assert plan_hash(_ProbeLow(level=2.0)) == plan_hash(high)


class _DatedProbe(Step):
    """Never registered: a parameter whose Python value is not a JSON value."""

    unit: ClassVar[Unit] = "prepare"
    kind: ClassVar[str] = "dated_probe"
    summary: ClassVar[str] = "A probe step with a date parameter."
    output_model: ClassVar[type[BaseModel]] = BaseModel

    day: dt.date = dt.date(2026, 11, 15)


def test_parameters_enter_as_json_values(tmp_path: Path) -> None:
    step = _DatedProbe()
    assert plan_preimage(step) == _header("dated_probe") + b'{"day":"2026-11-15"}'
    entry = OperationLog(path=tmp_path / "operations.jsonl").append(origin="agent", step=step)
    assert entry.parameters_json == '{"day":"2026-11-15"}'


def test_changing_numerics_epoch_changes_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    step = _merge()
    epoch = _epoch()
    domain, kind, _, tail = plan_preimage(step).split(b"\n", 3)
    before = plan_hash(step)
    monkeypatch.setattr(spectrafit.project.hashing, "NUMERICS_EPOCH", epoch + 1)
    after = plan_preimage(step)
    assert after.split(b"\n", 3) == [domain, kind, str(epoch + 1).encode(), tail]
    assert plan_hash(step) != before
    assert plan_hash(step) == "sha256:" + hashlib.sha256(after).hexdigest()


def test_the_package_version_does_not_enter_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    def _other_version(_name: str) -> str:
        return "99.0.0"

    steps = [make() for _, make, _, _ in GOLDEN]
    before = [(plan_preimage(step), plan_hash(step)) for step in steps]
    monkeypatch.setattr(importlib.metadata, "version", _other_version)
    monkeypatch.setattr(spectrafit, "__version__", "99.0.0")
    assert [(plan_preimage(step), plan_hash(step)) for step in steps] == before


@pytest.mark.parametrize(
    "make",
    [
        lambda: Merge(sources=(A, B), birge_warn=math.inf),
        lambda: Merge(sources=(A, B), birge_global_warn=math.inf),
        lambda: UnionGrid(step=math.inf),
        lambda: Merge(sources=(A, B), birge_warn=math.nan),
        lambda: UnionGrid(step=-math.inf),
    ],
    ids=["birge_warn", "birge_global_warn", "union_step", "birge_warn_nan", "union_step_neg"],
)
def test_non_finite_merge_thresholds_and_grid_steps_are_refused(
    make: Callable[[], BaseModel],
) -> None:
    with pytest.raises(ValidationError):
        make()


@pytest.mark.parametrize(
    "tail",
    ["birge_warn = inf\n", "birge_global_warn = inf\n", '[grid]\nkind = "union"\nstep = inf\n'],
    ids=["birge_warn", "birge_global_warn", "union_step"],
)
def test_toml_cannot_bring_an_unhashable_infinity(tail: str) -> None:
    head = f'step = "merge"\nsources = ["{A}", "{B}"]\n'
    with pytest.raises(ValidationError):
        load_step_toml(head + tail)


def test_finite_merge_thresholds_and_the_default_grid_step_are_kept() -> None:
    merge = Merge(sources=(A, B), birge_warn=3.0, birge_global_warn=1e300, grid=UnionGrid(step=0.5))
    assert (merge.birge_warn, merge.birge_global_warn) == (3.0, 1e300)
    assert isinstance(merge.grid, UnionGrid)
    assert merge.grid.step == 0.5
    assert UnionGrid().step == "smallest_input"
    assert UnionGrid.model_validate({"step": "smallest_input"}).step == "smallest_input"


# ---------------------------------------------------------------- property tests

_hashes = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64).map(
    lambda digits: "sha256:" + digits
)
_finite = st.floats(allow_nan=False, allow_infinity=False)
_positive = st.floats(min_value=0.0, exclude_min=True, allow_nan=False, allow_infinity=False)
_counts = st.integers(min_value=1, max_value=SAFE_INT)
"""Integers beyond +/-(2^53 - 1) have no RFC 8785 form: they validate but plan_hash refuses them."""
_names = st.text(min_size=1, max_size=12)
"""Pydantic refuses lone surrogates."""
_odd_windows = st.integers(min_value=1, max_value=SAFE_INT // 2 - 1).map(lambda k: 2 * k + 1)


@st.composite
def _x_ranges(draw: st.DrawFn) -> XRange:
    lo, hi = sorted((draw(_finite), draw(_finite)))
    bounds = draw(st.none() | st.tuples(_finite, _finite).map(sorted))
    if bounds is None:
        return XRange(lo=lo, hi=hi)
    return XRange(lo=lo, hi=hi, y_lo=bounds[0], y_hi=bounds[1])


@st.composite
def _value_ranges(draw: st.DrawFn) -> ValueRange:
    lo, hi = sorted((draw(_finite), draw(_finite)))
    which = draw(st.sampled_from(["lo", "hi", "both"]))
    if which == "lo":
        return ValueRange(lo=lo)
    if which == "hi":
        return ValueRange(hi=hi)
    return ValueRange(lo=lo, hi=hi)


_mask_methods: st.SearchStrategy[MaskMethod] = st.one_of(
    st.builds(
        Ranges,
        ranges=st.lists(_x_ranges(), min_size=1, max_size=3).map(tuple),
        where=st.sampled_from(["inside", "outside"]),
    ),
    _value_ranges(),
    st.just(NonFinite()),
    st.builds(
        MedianDeglitch,
        window_x=_positive,
        k_mad=_positive,
        min_neighbours=st.integers(min_value=2, max_value=SAFE_INT),
    ),
)


@st.composite
def _savitzky_golay(draw: st.DrawFn) -> SavitzkyGolay:
    window = draw(st.integers(min_value=1, max_value=50).map(lambda k: 2 * k + 1))
    return SavitzkyGolay(window=window, polyorder=draw(st.integers(0, window - 2)))


_smoothers: st.SearchStrategy[Smoother] = st.one_of(
    st.builds(MovingAverage, window=_odd_windows),
    _savitzky_golay(),
    st.builds(
        GaussianKernel,
        sigma_points=st.floats(min_value=0.5, allow_nan=False, allow_infinity=False),
    ),
)


@st.composite
def _uniform_axes(draw: st.DrawFn) -> UniformAxis:
    start, stop = draw(st.tuples(_finite, _finite).filter(lambda ends: ends[0] != ends[1]))
    start, stop = min(start, stop), max(start, stop)
    return UniformAxis(start=start, stop=stop, step=draw(_positive), max_points=draw(_counts))


_EDGES: Final[tuple[Literal["drop", "partial"], ...]] = ("drop", "partial")
_BINS: Final[tuple[Literal["bin_mean", "bin_sum"], ...]] = ("bin_mean", "bin_sum")


@st.composite
def _regrids(draw: st.DrawFn) -> Regrid:
    source = draw(_hashes)
    edge = draw(st.sampled_from(_EDGES))
    if draw(st.booleans()):
        return Regrid(source=source, method="linear", target=draw(_uniform_axes()), edge=edge)
    target = BinFactor(factor=(draw(_counts),))
    return Regrid(source=source, method=draw(st.sampled_from(_BINS)), target=target, edge=edge)


_shift_t0s: st.SearchStrategy[ShiftT0] = st.builds(ShiftT0, source=_hashes, shift_ps=_finite)
_chirp_corrects: st.SearchStrategy[ChirpCorrect] = st.builds(
    ChirpCorrect,
    source=_hashes,
    time_dim=_names,
    wavelength_dim=_names,
    model=st.builds(
        ChirpModel,
        reference_nm=_positive,
        coefficients_ps=st.lists(_finite, min_size=1, max_size=6).map(tuple),
    ),
    resample=st.sampled_from(("linear", "none")),
)
_masks: st.SearchStrategy[Mask] = st.builds(
    Mask,
    source=_hashes,
    methods=st.lists(_mask_methods, min_size=1, max_size=4).map(tuple),
    reason=st.text(max_size=20).map(lambda text: "r" + text),
)
_smooths: st.SearchStrategy[Smooth] = st.builds(
    Smooth,
    source=_hashes,
    method=_smoothers,
    mask_policy=st.sampled_from(("raise", "per_segment")),
    short_run=st.sampled_from(("copy_unsmoothed", "mask")),
)
_union_grids: st.SearchStrategy[UnionGrid] = st.builds(
    UnionGrid, step=st.just("smallest_input") | _positive, max_points=_counts
)
_merges: st.SearchStrategy[Merge] = st.builds(
    Merge,
    sources=st.lists(_hashes, min_size=2, max_size=4).map(tuple),
    weighting=st.sampled_from(("inverse_variance", "equal")),
    grid=_union_grids | _uniform_axes(),
    min_contrib=_counts,
    birge_warn=_positive,
    birge_global_warn=_positive,
)


@st.composite
def _combines(draw: st.DrawFn) -> Combine:
    operation = draw(st.sampled_from(("difference", "sum", "ratio")))
    return Combine(
        source=draw(_hashes),
        other=draw(_hashes),
        operation=operation,
        scale=1.0 if operation == "ratio" else draw(_finite),
        ratio_floor=draw(_positive),
    )


_derivatives: st.SearchStrategy[Derivative] = st.builds(
    Derivative,
    source=_hashes,
    method=st.one_of(
        st.just(CentralDifference()),
        st.integers(1, 20).flatmap(
            lambda half: st.builds(
                DerivativeSavitzkyGolay,
                window=st.just(2 * half + 1),
                polyorder=st.integers(1, max(1, 2 * half - 1)),
            )
        ),
    ),
    mask_policy=st.sampled_from(("raise", "per_segment")),
)
_window = st.floats(0.5, 500.0, allow_nan=False)
_threshold = st.floats(0.5, 20.0, allow_nan=False)
_despikes: st.SearchStrategy[Despike] = st.builds(
    Despike,
    source=_hashes,
    method=st.one_of(
        st.builds(Hampel, window_x=_window, k=_threshold),
        st.builds(RunningMedian, window_x=_window, k=_threshold),
        st.builds(Tukey3RS3R, k=_threshold),
        st.builds(RobustWhittaker, window_x=_window, k=_threshold),
    ),
)
_calibrations: st.SearchStrategy[CalibrateVelocity] = st.builds(
    CalibrateVelocity,
    source=_hashes,
    reference=_hashes,
    calibration=st.builds(
        VelocityCalibration,
        reference=_hashes,
        gain=_positive,
        offset=_finite,
        gain_sigma=st.none() | _positive,
        offset_sigma=st.none() | _positive,
        correlation=st.floats(-1.0, 1.0),
        resolved_lines=st.integers(0, 6),
        warnings=st.just(()),
    ),
)
_steps = st.one_of(
    st.one_of(_shift_t0s, _chirp_corrects, _masks),
    st.one_of(_smooths, _regrids(), _merges, _combines(), _derivatives, _despikes),
    _calibrations,
)


@given(_steps)
def test_every_valid_step_has_a_well_formed_digest_of_its_preimage(step: PrepStepSpec) -> None:
    digest = plan_hash(step)
    assert DIGEST.fullmatch(digest)
    assert digest == "sha256:" + hashlib.sha256(plan_preimage(step)).hexdigest()


@given(_steps)
def test_the_json_round_trip_keeps_the_digest(step: PrepStepSpec) -> None:
    again = PREP_STEP.validate_json(step.model_dump_json())
    assert again == step
    assert plan_hash(again) == plan_hash(step)


def _assert_the_layout(step: Step) -> None:
    """Assert the preimage's header lines and its JSON tail, at the current epoch."""
    domain, kind, epoch, tail = plan_preimage(step).split(b"\n", 3)
    assert domain == b"spectrafit/plan/v1"
    assert kind == step.kind.encode()
    assert epoch == str(_epoch()).encode()
    parsed: JsonValue = parse_json(tail)
    assert parsed == step.model_dump(mode="json")
    assert canonical_json(parsed) == tail
    assert not tail.endswith(b"\n")


@given(_steps)
def test_the_preimage_header_and_tail_follow_the_layout(step: PrepStepSpec) -> None:
    _assert_the_layout(step)


# ---------------------------------------------------------------- an epoch bump


def test_a_simulated_bump_fails_only_the_golden_pins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(spectrafit.project.hashing, "NUMERICS_EPOCH", PINNED_EPOCH + 1)
    for kind, make, preimage, digest in GOLDEN:
        with pytest.raises(pytest.fail.Exception, match="re-pin"):
            test_plan_preimage_and_plan_hash_match_the_golden(kind, make, preimage, digest)
        test_the_hand_written_preimage_hashes_to_the_pinned_digest(kind, make, preimage, digest)
        _assert_the_layout(make())
    for pin in (
        test_null_negative_zero_and_utf8_text_match_the_hand_written_preimage,
        test_string_escapes_match_the_hand_written_preimage,
    ):
        with pytest.raises(pytest.fail.Exception, match="re-pin") as failed:
            pin()
        assert '"sha256:" + hashlib.sha256(preimage).hexdigest()' in str(failed.value)
    for number, (kind, make, tail) in enumerate(TAILS):
        folder = tmp_path / f"log{number}"
        folder.mkdir()
        test_operation_of_and_the_operation_log_store_the_full_digest(kind, make, tail, folder)
    test_defaults_enter_the_preimage()
    test_changing_a_default_changes_the_digest()
    test_parameters_enter_as_json_values(tmp_path)
    test_an_integer_beyond_the_rfc_8785_range_validates_but_has_no_digest()
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    test_a_dry_run_of_an_unhashable_step_issues_no_token_and_writes_nothing(
        open_project(root, policy=PathPolicy.STRICT)
    )
    test_the_package_version_does_not_enter_the_digest(monkeypatch)
    test_changing_numerics_epoch_changes_the_digest(monkeypatch)
