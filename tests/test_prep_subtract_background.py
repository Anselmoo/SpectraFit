"""SubtractBackground is a contract slot: it parses and hashes, and refuses to run.

The methods arrive in 2.1; until then the step kind is in the
closed union, every method is refused with a typed error and nothing is written.
"""

import math
from pathlib import Path
from typing import Literal, NoReturn, get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.errors import NotYetAvailableError
from spectrafit.prep.background_slot import (
    BackgroundMethod,
    BackgroundWindow,
    SubtractBackground,
)
from spectrafit.prep.union import PREP_STEP, PrepStepSpec, load_step_toml
from spectrafit.project.approval import HumanApproval
from spectrafit.project.hashing import plan_hash
from spectrafit.project.operations import commit_step
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import SubtractionMethodName
from spectrafit.steps import registered_steps

SOURCE = "sha256:" + "ab" * 32
WINDOW = BackgroundWindow(lo=7000.0, hi=7050.0)
METHODS: tuple[BackgroundMethod, ...] = ("linear", "polynomial", "shirley", "tougaard")


def _step(method: BackgroundMethod) -> SubtractBackground:
    """Build a valid step of a method.

    Args:
        method (BackgroundMethod): The method.

    Returns:
        SubtractBackground: The step with exactly the parameters the method takes.
    """
    return SubtractBackground(
        source=SOURCE,
        method=method,
        windows=(WINDOW,) if method in {"linear", "polynomial"} else (),
        degree=2 if method == "polynomial" else None,
    )


def _refuse_to_fetch(content_id: str) -> NoReturn:
    """Fail the test when the slot reads its input.

    Args:
        content_id (str): The id asked for.
    """
    pytest.fail(f"the slot read {content_id}")


def _contents(root: Path) -> dict[Path, bytes | None]:
    """Read everything below a folder.

    Args:
        root (Path): The folder.

    Returns:
        dict[Path, bytes | None]: The bytes of every file and None for every folder, by path.
    """
    return {path: path.read_bytes() if path.is_file() else None for path in root.rglob("*")}


def test_the_slot_is_a_kind_of_the_union_and_its_schema_lists_it() -> None:
    members = get_args(get_args(PrepStepSpec.__value__)[0])
    assert SubtractBackground in members
    mapping = PREP_STEP.json_schema()["discriminator"]["mapping"]
    assert mapping["subtract_background"] == "#/$defs/SubtractBackground"
    assert SubtractBackground.kind == SubtractBackground.model_fields["step"].default


@pytest.mark.parametrize("method", METHODS)
def test_the_slot_refuses_to_run_every_method_and_reads_nothing(method: BackgroundMethod) -> None:
    for fetch in (None, _refuse_to_fetch):
        with pytest.raises(NotYetAvailableError, match="subtract_background is not") as caught:
            _step(method).run(fetch)
        assert caught.value.feature == "subtract_background"
        assert caught.value.planned == "a later release"
        assert caught.value.issue == "static background subtraction"


@pytest.mark.parametrize("method", METHODS)
def test_a_commit_of_the_slot_writes_nothing(
    method: BackgroundMethod, mcp_project: ProjectSession, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    before = _contents(root)
    assert before
    with pytest.raises(NotYetAvailableError):
        commit_step(
            _step(method),
            approval=HumanApproval(preview_digest=None),
            project=mcp_project,
            gate=None,
            door="library",
        )
    assert _contents(root) == before


def test_the_slot_is_not_registered_so_no_door_offers_it() -> None:
    assert "subtract_background" not in {step.kind for step in registered_steps()}


def test_the_slot_names_its_methods_as_a_declared_subtraction_does() -> None:
    assert get_args(BackgroundMethod.__value__) == METHODS
    assert set(METHODS) < set(get_args(SubtractionMethodName.__value__))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("windows", [(), (WINDOW,)], ids=["no_window", "window"])
@pytest.mark.parametrize("degree", [None, 1], ids=["no_degree", "degree"])
def test_the_slot_takes_exactly_the_parameters_of_its_method(
    method: BackgroundMethod, windows: tuple[BackgroundWindow, ...], degree: int | None
) -> None:
    """Every combination of the decision table; the only accepted ones are named here.

    | method | windows | degree | accepted |
    |---|---|---|---|
    | linear | given | none | yes |
    | polynomial | given | given | yes |
    | shirley, tougaard | none | none | yes |
    | every other combination | | | no |
    """
    accepted = {
        ("linear", True, False),
        ("polynomial", True, True),
        ("shirley", False, False),
        ("tougaard", False, False),
    }
    if (method, bool(windows), degree is not None) in accepted:
        step = SubtractBackground(source=SOURCE, method=method, windows=windows, degree=degree)
        assert (step.windows, step.degree) == (windows, degree)
        return
    with pytest.raises(ValidationError, match=r"need background windows|needs a degree"):
        SubtractBackground(source=SOURCE, method=method, windows=windows, degree=degree)


@pytest.mark.parametrize(("degree", "accepted"), [(-1, False), (0, True), (3, True), (4, False)])
def test_the_degree_of_the_slot_is_zero_to_three(degree: int, *, accepted: bool) -> None:
    fields = {"source": SOURCE, "method": "polynomial", "windows": (WINDOW,), "degree": degree}
    if accepted:
        assert SubtractBackground.model_validate(fields).degree == degree
        return
    with pytest.raises(ValidationError, match="degree"):
        SubtractBackground.model_validate(fields)


@pytest.mark.parametrize(
    ("lo", "hi"),
    [
        (1.0, 1.0),
        pytest.param(1.0, math.nextafter(1.0, 0.0), id="just below"),
        (math.nan, 1.0),
        (0.0, math.nan),
        (-math.inf, 1.0),
        (0.0, math.inf),
    ],
)
def test_a_window_without_width_or_not_finite_is_refused(lo: float, hi: float) -> None:
    with pytest.raises(ValidationError):
        BackgroundWindow(lo=lo, hi=hi)


def test_the_narrowest_window_is_one_step_of_the_float_grid() -> None:
    hi = math.nextafter(1.0, 2.0)
    assert BackgroundWindow(lo=1.0, hi=hi).hi == hi


@pytest.mark.parametrize("method", ["asls", "snip", "spline", ""])
def test_a_method_the_slot_does_not_name_is_refused(method: str) -> None:
    with pytest.raises(ValidationError, match="method"):
        PREP_STEP.validate_python(
            {"step": "subtract_background", "source": SOURCE, "method": method}
        )


def test_the_slot_reads_from_toml() -> None:
    text = (
        f'step = "subtract_background"\nsource = "{SOURCE}"\nmethod = "polynomial"\ndegree = 2\n'
        "[[windows]]\nlo = 7000.0\nhi = 7050.0\n"
    )
    step = load_step_toml(text)
    assert step == _step("polynomial")
    assert plan_hash(step) == plan_hash(_step("polynomial"))


@st.composite
def _slots(draw: st.DrawFn) -> SubtractBackground:
    """Draw a valid step of any method.

    Args:
        draw (st.DrawFn): Hypothesis' draw.

    Returns:
        SubtractBackground: The step.
    """
    method = draw(st.sampled_from(METHODS))
    ends = st.lists(
        st.floats(allow_nan=False, allow_infinity=False), min_size=2, max_size=2, unique=True
    )
    pairs = draw(st.lists(ends.map(sorted), min_size=1, max_size=4))
    windows = tuple(BackgroundWindow(lo=lo, hi=hi) for lo, hi in pairs)
    degree: Literal[0, 1, 2, 3] = draw(st.sampled_from((0, 1, 2, 3)))
    return SubtractBackground(
        source=SOURCE,
        method=method,
        windows=windows if method in {"linear", "polynomial"} else (),
        degree=degree if method == "polynomial" else None,
    )


@given(step=_slots())
def test_the_slot_survives_the_json_round_trip_with_its_hash(step: SubtractBackground) -> None:
    again = PREP_STEP.validate_json(step.model_dump_json())
    assert again == step
    assert plan_hash(again) == plan_hash(step)
