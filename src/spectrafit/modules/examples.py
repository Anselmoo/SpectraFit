"""Run the example data of a technique module through its own slots (slot 6).

`run_example` is the dynamic half of the contract test: it writes the example as the file its
reader reads, then reads, prepares, fits and reports it with the entries of the module, by the
same step classes the doors generate their commands from, and runs the example's tests on the
fitted values. `check_example` does the same without the fit when a module is registered. Nothing
is written to disk. A plugin author calls it in a test:
``assert run_example(module, "cu_k_edge").failures == ()``.
"""

import math
from collections.abc import Iterable
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.types import FitRequest, FitResult
from spectrafit.model.components import component_by_id, qualified
from spectrafit.modules.contract import (
    ExampleCheck,
    ExampleData,
    LensReading,
    ModuleContractError,
    ReaderPreset,
    TechniqueModule,
    lens_units,
    read_lens,
)
from spectrafit.modules.recipes import PrepRecipe, bind_step
from spectrafit.prep.base import SignalDocument, read_signal
from spectrafit.prep.units import parameter_units
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.recipe import document_of
from spectrafit.project.tiers import RawSignal
from spectrafit.reading.columns import read_columns
from spectrafit.report.build_step import ReportBuild
from spectrafit.synthetic.generate import generate
from spectrafit.synthetic.spec import SyntheticSignal


class ExampleNotFoundError(SpectraFitError, LookupError):
    """The module has no example of the name."""


class ExampleRun(BaseModel):
    """What came out of an example.

    Attributes:
        content_id (ContentHash): Content id of the signal that was fitted.
        fit (FitResult): The fit, its checks included.
        reading (LensReading | None): The rows the example's lens reads; None without a lens.
        failures (tuple[str, ...]): One sentence per failed test; empty when all pass.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    fit: FitResult
    reading: LensReading | None
    failures: tuple[str, ...]


def _line(cells: Iterable[str], reader: ReaderPreset) -> str:
    """Join the cells of one table line with the delimiter of a reader.

    Args:
        cells (Iterable[str]): The cells.
        reader (ReaderPreset): The reader.

    Returns:
        str: The line; blanks for a reader that splits on white space or decides by the path.
    """
    delimiter = reader.options.table.delimiter
    return (" " if delimiter in {"auto", "whitespace"} else delimiter).join(cells)


def example_table(signal: SyntheticSignal, reader: ReaderPreset) -> bytes:
    """Write a synthetic signal as the column file a reader of the same module reads.

    Every number is written in shortest round-trip form, so reading the file gives the signal's
    axis, values and sigma bit for bit. A column the reader names none of holds 0, and a header
    that would start like a comment of the reader starts with another character.

    Args:
        signal (SyntheticSignal): The generated signal.
        reader (ReaderPreset): A reader of plain columns with exactly one value column, as the
            contract asks of the reader of an example.

    Returns:
        bytes: UTF-8 text, one line per point below the reader's header lines.
    """
    options = reader.options
    columns = {options.axis_index: ("axis", signal.axis)}
    for index in options.value_indices or ():
        columns[index] = ("value", signal.values)
    for index in options.sigma_indices or ():
        columns[index] = ("sigma", signal.sigma)
    width = range(max(columns) + 1)
    header = _line((columns[i][0] if i in columns else "unused" for i in width), reader)
    if header.startswith(options.table.comment_prefix):
        header = f"_{header}"
    lines = [header] * options.table.header_rows
    for point in range(len(signal.axis)):
        cells = (repr(columns[i][1][point]) if i in columns else "0" for i in width)
        lines.append(_line((c.replace(".", options.table.decimal) for c in cells), reader))
    return ("\n".join(lines) + "\n").encode()


def _read_back(module: TechniqueModule, example: ExampleData) -> RawSignal:
    """Generate the data of an example and read it from the file of its reader.

    Args:
        module (TechniqueModule): A module whose slots fit each other.
        example (ExampleData): One of its examples.

    Returns:
        RawSignal: The signal as the reader gives it.

    Raises:
        ModuleContractError: If the reader leaves out or changes a generated number.
    """
    reader = next(item for item in module.readers if item.name == example.reader)
    made = generate(example.spec)
    table = example_table(made, reader)
    (raw,) = read_columns(table, path=example.name, options=reader.options).signals
    sigma = None if raw.sigma is None else tuple(raw.sigma)
    if (tuple(raw.axis), tuple(raw.values)) != (made.axis, made.values) or sigma not in {
        None,
        made.sigma,
    }:
        problem = f"{example.name}: reader {reader.name} does not read back the points written"
        step = "choose a comment_prefix that starts no line of numbers"
        raise ModuleContractError(module.name, "example_data", problem, step)
    return raw


def _prepared(
    raw: SignalDocument, recipe: PrepRecipe | None
) -> tuple[ContentHash, dict[str, BaseModel]]:
    """Apply a recipe of one signal, each step by its own ``run``.

    Args:
        raw (SignalDocument): The raw signal.
        recipe (PrepRecipe | None): The recipe; None leaves the signal as it is.

    Returns:
        tuple[ContentHash, dict[str, BaseModel]]: The content id of the last output, and every
            signal on the way by content id, as the object store of a project holds them.
    """
    root = content_hash(raw)
    known: dict[str, BaseModel] = {root: raw}
    made: list[ContentHash] = []
    for entry in () if recipe is None else recipe.steps:
        step = bind_step(entry, (root,), tuple(made))
        document = document_of(step.run(known.__getitem__))
        made.append(content_hash(document))
        known[made[-1]] = document
    return (made[-1] if made else root), known


def _failures(
    tests: tuple[ExampleCheck, ...], fit: FitResult, recipe: str | None
) -> tuple[str, ...]:
    """Run the tests of an example on a fit.

    Args:
        tests (tuple[ExampleCheck, ...]): The tests.
        fit (FitResult): The fit.
        recipe (str | None): Name of the recipe, for the message.

    Returns:
        tuple[str, ...]: One sentence per failure. An unsuccessful or non-stationary fit is a
            failure of its own, and a value that is not finite fails its test.
    """
    found: list[str] = []
    if not (fit.outcome.success and fit.stationarity.passed):
        found.append(f"the fit after recipe {recipe} did not end at a minimum")
    values = {parameter.name: parameter.value for parameter in fit.outcome.parameters}
    for test in tests:
        name = qualified(
            component_by_id(fit.request.model, test.parameter.id), test.parameter.param
        )
        value = values[name]
        off = abs(value - test.expected)
        if math.isnan(off) or off > test.tolerance:
            found.append(f"{name} is {value!r}, not {test.expected!r} +- {test.tolerance!r}")
    return tuple(found)


def _example(module: TechniqueModule, name: str) -> ExampleData:
    """Find an example of a module.

    Args:
        module (TechniqueModule): The module.
        name (str): The example's name.

    Returns:
        ExampleData: The example.

    Raises:
        ExampleNotFoundError: If the module has none of the name.
    """
    for example in module.example_data:
        if example.name == name:
            return example
    problem = f"module {module.name} has no example {shorten(name)}"
    names = ", ".join(example.name for example in module.example_data)
    raise ExampleNotFoundError(problem, f"use one of: {names}" if names else "use another module")


def _prepared_example(
    module: TechniqueModule, example: ExampleData
) -> tuple[Fit, dict[str, BaseModel]]:
    """Read and prepare the data of an example and set up its fit.

    Args:
        module (TechniqueModule): A module whose slots fit each other.
        example (ExampleData): One of its examples.

    Returns:
        tuple[Fit, dict[str, BaseModel]]: The fit step, not run, and every signal it can read by
            content id.
    """
    template = next(item for item in module.starting_values if item.name == example.template)
    recipe = next((item for item in module.prep_recipes if item.name == example.recipe), None)
    source, known = _prepared(_read_back(module, example), recipe)
    return Fit(source=source, model=template.model), known


def check_example(module: TechniqueModule, example: ExampleData) -> None:
    """Check that the example can be read and prepared and that its lens states true units.

    The units are those of the prepared signal, since a step such as a derivative changes them.
    Nothing is fitted, so a registration stays fast.

    Args:
        module (TechniqueModule): A module for which `slot_problem` finds nothing.
        example (ExampleData): One of its examples.

    Raises:
        ModuleContractError: If the reader refuses the data or loses a point, a step refuses the
            signal, or the lens states another unit than the fit of the example will have.
    """
    try:
        step, known = _prepared_example(module, example)
        signal = read_signal(step, step.source, known.__getitem__)
    except ModuleContractError:
        raise
    except SpectraFitError as error:
        problem = f"{example.name}: {error.problem}"
        raise ModuleContractError(module.name, "example_data", problem, error.next_step) from error
    lens = next((item for item in module.report_lenses if item.name == example.lens), None)
    if lens is None:
        return
    template = next(item for item in module.starting_values if item.name == example.template)
    units = parameter_units(
        template.model, axis_unit=signal.axis_unit, value_unit=signal.value_unit
    )
    for stated in lens_units(lens, template):
        if units[stated.name] != stated.unit:
            problem = (
                f"{lens.name} reads {stated.name} in {shorten(stated.unit)}, example "
                f"{example.name} gives it in {shorten(units[stated.name])}"
            )
            raise ModuleContractError(
                module.name, "report_lenses", problem, "state the unit the data gives"
            )


def run_example(module: TechniqueModule, name: str) -> ExampleRun:
    """Read, prepare, fit, report and test an example of a registered module.

    Args:
        module (TechniqueModule): A module that meets the contract.
        name (str): Name of the example.

    Returns:
        ExampleRun: The fit, the lens rows and the failed tests.

    Raises:
        ExampleNotFoundError: If the module has no example of the name.
        ModuleContractError: If the reader does not read back the generated points.
    """  # noqa: DOC502  # raised by _example and _read_back
    example = _example(module, name)
    template = next(item for item in module.starting_values if item.name == example.template)
    lens = next((item for item in module.report_lenses if item.name == example.lens), None)
    step, known = _prepared_example(module, example)
    fit = step.run(known.__getitem__)
    reading = None
    if lens is not None:
        report = ReportBuild(
            request=FitRequest(model=template.model, data=fit.request.data),
            title=lens.title,
            units=lens_units(lens, template),
        ).run()
        reading = read_lens(lens, template, report)
    return ExampleRun(
        content_id=step.source,
        fit=fit,
        reading=reading,
        failures=_failures(example.tests, fit, example.recipe),
    )
