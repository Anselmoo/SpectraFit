"""The example call of a new prepare step, written once: in the step's own test module.

The door tests write each shipped kind by hand in every notation, as an expectation of its own.
A kind they do not list is not a row to add in each of them: its test module
``tests/test_prep_<kind>.py`` holds one `StepExample` named ``DOOR_EXAMPLE``, and
`examples_of_new_kinds` finds it for ``test_recipe_doors.py``, ``test_recipe_convert.py``,
``test_mcp_binding.py`` (and through it ``test_undo.py``), ``test_mcp_bounds.py``,
``test_notebook_views.py`` and the numerics golden of ``tools/numerics_golden.py``. The type its
facade function returns is asserted in the same module (``test_api_types_complete.py``). A new step
of another unit has its example in ``tests/test_<tool>.py``, where `examples_of_new_tools` finds it
for ``test_mcp_golden_results.py``. So a new
filter is one module and one test file by hand; the generated files and the recorded snapshots
follow by command.
"""

import importlib
import json
from collections.abc import Collection, Iterable, Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue

import spectrafit as sf
from spectrafit.prep.base import PrepPreview, ReportedPreview
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import PreparedSignal
from spectrafit.steps import UNIT_PREFIX, Step, registered_steps

EXAMPLE_NAME: Final = "DOOR_EXAMPLE"


class StepExample(BaseModel):
    """One valid call of a prepare step.

    Attributes:
        step (dict[str, JsonValue]): The step's arguments as the MCP tool takes them. A string
            ``@<name>`` stands for the content id of a signal every door test has: ``@a`` and
            ``@b``, two scans of 40 points; ``@k``, a scan in picoseconds; ``@sample`` and
            ``@iron``, two scans in mm/s. The bounds test and the golden fill the names with other
            signals of the same units, up to 1e6 points long, so the call must hold for them too.
            A step that is no prepare step also has ``@fit`` and ``@other_fit``, two stored fits of
            ``@a``; ``test_mcp_golden_results.py`` gives it ``@a``, ``@b``, ``@k`` and these two.
        chains (bool): Whether ``@a`` may be the result of any other step; False for a step that
            reads several signals or an axis of a special unit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: dict[str, JsonValue]
    chains: bool = True


def examples_of_new_kinds(written: Collection[str]) -> dict[str, StepExample]:
    """Find the example of every registered prepare kind a test does not write by hand.

    Args:
        written (Collection[str]): The kinds the test writes by hand.

    Returns:
        dict[str, StepExample]: The examples by kind; empty while every kind is written.

    Raises:
        TypeError: If the test module of a kind has no `StepExample` named `EXAMPLE_NAME`.
        ModuleNotFoundError: If a kind has no test module of its name.
    """  # noqa: DOC502  # ModuleNotFoundError by the import
    kinds = {cls.kind for cls in registered_steps() if cls.unit == "prepare"}
    found: dict[str, StepExample] = {}
    for kind in sorted(kinds - set(written)):
        module = importlib.import_module(f"tests.test_prep_{kind}")
        example = getattr(module, EXAMPLE_NAME, None)
        if not isinstance(example, StepExample):
            message = f"tests/test_prep_{kind}.py needs {EXAMPLE_NAME}, a StepExample of {kind}"
            raise TypeError(message)
        found[kind] = example
    return found


def examples_of_new_tools(
    written: Collection[str], steps: Iterable[type[Step]]
) -> dict[str, StepExample]:
    """Find the example of every step, of any unit, whose view tool a test does not write by hand.

    Args:
        written (Collection[str]): The view tools the test writes by hand, ``<prefix>_<kind>``.
        steps (Iterable[type[Step]]): The steps to look at.

    Returns:
        dict[str, StepExample]: The examples by view tool; empty while every tool is written.

    Raises:
        TypeError: If the test module of a step has no `StepExample` named `EXAMPLE_NAME`.
        ModuleNotFoundError: If a step has no test module of the name of its tool.
    """  # noqa: DOC502  # ModuleNotFoundError by the import
    found: dict[str, StepExample] = {}
    for tool in sorted({f"{UNIT_PREFIX[cls.unit]}_{cls.kind}" for cls in steps} - set(written)):
        module = importlib.import_module(f"tests.test_{tool}")
        example = getattr(module, EXAMPLE_NAME, None)
        if not isinstance(example, StepExample):
            message = f"tests/test_{tool}.py needs {EXAMPLE_NAME}, a StepExample of {tool}"
            raise TypeError(message)
        found[tool] = example
    return found


def filled(value: JsonValue, ids: Mapping[str, str]) -> JsonValue:
    """Replace the ``@name`` strings of an argument by content ids.

    Args:
        value (JsonValue): The argument.
        ids (Mapping[str, str]): The content ids by signal name.

    Returns:
        JsonValue: The argument with the ids written in.
    """
    if isinstance(value, str) and value.startswith("@"):
        return ids[value[1:]]
    if isinstance(value, list):
        return [filled(item, ids) for item in value]
    if isinstance(value, dict):
        return {key: filled(item, ids) for key, item in value.items()}
    return value


def step_of(kind: str, example: StepExample, ids: Mapping[str, str]) -> Step:
    """Validate an example as the step of its kind.

    Args:
        kind (str): The step kind.
        example (StepExample): Its example.
        ids (Mapping[str, str]): The content ids by signal name.

    Returns:
        Step: The step.
    """
    (step_class,) = (cls for cls in registered_steps() if cls.kind == kind)
    return step_class.model_validate_json(json.dumps(filled(example.step, ids)))


def notebook_call(
    kind: str, example: StepExample, ids: Mapping[str, str], project: ProjectSession
) -> BaseModel:
    """Run an example as the notebook does: the function of the facade with typed keywords.

    Args:
        kind (str): The step kind.
        example (StepExample): Its example.
        ids (Mapping[str, str]): The content ids by signal name.
        project (ProjectSession): The bound project.

    Returns:
        BaseModel: What the function returned: a `PrepPreview`, or a `ReportedPreview` from a
            filter with a report of its own.
    """
    step = step_of(kind, example, ids)
    made = getattr(sf, kind)(
        **{name: getattr(step, name) for name in example.step}, project=project
    )
    assert isinstance(made, BaseModel)
    signal_of(made)
    return made


def signal_of(made: BaseModel) -> PreparedSignal:
    """Take the prepared signal out of a preview with or without a report.

    Args:
        made (BaseModel): What a prepare step returned.

    Returns:
        PreparedSignal: The signal.

    Raises:
        TypeError: If it is no preview of a prepare step.
    """
    if not isinstance(made, PrepPreview | ReportedPreview):
        message = f"{type(made).__name__} holds no prepared signal"
        raise TypeError(message)
    return made.signal


def toml_table(example: StepExample) -> str:
    """Write an example as the lines of a TOML table, nested tables inline.

    Args:
        example (StepExample): The example; its ``@name`` strings stay as they are.

    Returns:
        str: One ``name = value`` line per argument.
    """
    return "".join(f"{name} = {_toml(value)}\n" for name, value in example.step.items())


def _toml(value: JsonValue) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{name} = {_toml(item)}" for name, item in value.items()) + "}"
    assert value is not None, "TOML has no null: leave the argument out"
    return json.dumps(value)
