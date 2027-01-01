"""The contract of a technique module: six slots as typed data.

A `TechniqueModule` fills six slots: kernels (required), readers, prep recipes, starting values
and constraints, report lenses, and example data with tests. Every slot holds values of types
that the activity units already have, never code: a reader is the options of the ``read`` step,
a recipe a list of PrepSteps, starting values are a `Template`, a lens names rows of the one
`Report`, an example is a `SyntheticSpec`. So the six slots reach the CLI, the notebook and MCP
as parameters of the registered steps, and a module adds no door logic of its own.

`slot_problem` is the rule a module must meet before it is registered; `read_lens` picks the
rows of a lens out of a report.

RIXS is a module on 1-D cuts: a plane is stored as one map (`spectrafit.project.maps`), and
`spectrafit.modules.rixs_map` cuts it into the signals the slots take.
"""

from collections.abc import Iterable
from typing import ClassVar, Final, Literal, Self, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    ValidatorFunctionWrapHandler,
    field_validator,
)

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.derived import DERIVED_KINDS
from spectrafit.fitting.types import DerivedKind
from spectrafit.model.catalogue import kernel_catalogue
from spectrafit.model.components import FitModel, ParamRef, component_by_id, qualified
from spectrafit.model.templates import Template
from spectrafit.modules.recipes import PrepRecipe
from spectrafit.reading.columns import ColumnsOptions
from spectrafit.report.build_step import ParameterUnit
from spectrafit.report.model import DerivedRow, ParameterRow, Report
from spectrafit.steps import registered_steps
from spectrafit.synthetic.spec import SyntheticSpec

type Slot = Literal[
    "kernels", "readers", "prep_recipes", "starting_values", "report_lenses", "example_data"
]
"""One of the six slots of a technique module."""

SLOTS: Final[tuple[Slot, ...]] = (
    "kernels",
    "readers",
    "prep_recipes",
    "starting_values",
    "report_lenses",
    "example_data",
)
"""The six slots in their fixed order; each is a field of `TechniqueModule`."""

_NAME: Final = r"^[a-z][a-z0-9_]{0,63}$"


class ModuleContractError(SpectraFitError, ValueError):
    """A module does not meet the contract; nothing is registered.

    Attributes:
        module (str): Name of the module.
        slot (Slot): The slot that is empty or wrong.
    """

    def __init__(self, module: str, slot: Slot, problem: str, next_step: str) -> None:
        """Name the module and the slot in the message.

        Args:
            module (str): Name of the module.
            slot (Slot): The slot.
            problem (str): What is wrong with it.
            next_step (str): What the module author can do.
        """
        self.module: str = module
        self.slot: Slot = slot
        self._detail: str = problem
        super().__init__(f"module {module}, slot {slot}: {problem}", next_step)

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[str, Slot, str, str]]:
        """Pickle by the four constructor arguments.

        Returns:
            tuple[type[Self], tuple[str, Slot, str, str]]: The class and its arguments.
        """
        return type(self), (self.module, self.slot, self._detail, self.next_step)


class LensRowError(SpectraFitError, LookupError):
    """A report lacks a row that a lens reads, or has it in another unit."""


class ReaderPreset(BaseModel):
    """A file layout of the technique, as the options of the ``read`` step (slot 2).

    Attributes:
        name (str): Lower-case ASCII letters, digits and ``_``, starting with a letter.
        summary (str): One sentence: which file it reads.
        options (ColumnsOptions): Passed unchanged as ``options`` of `sf.read`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=_NAME)
    summary: str = Field(min_length=1, max_length=500)
    options: ColumnsOptions


class LensParameter(BaseModel):
    """A fitted parameter the technique reads, with its unit and meaning.

    Attributes:
        parameter (ParamRef): A parameter of the lens's template.
        unit (str): Its unit, e.g. ``eV``; empty for a number without unit.
        meaning (str): What the technique calls it, e.g. ``edge energy``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    parameter: ParamRef
    unit: str
    meaning: str = Field(min_length=1, max_length=200)


class LensDerived(BaseModel):
    """A derived quantity of a peak the technique reads; its unit follows from the data.

    Attributes:
        component (str): Id of a peak of the lens's template.
        quantity (DerivedKind): ``height``, ``area`` or ``fwhm``.
        meaning (str): What the technique calls it, e.g. ``white-line area``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    component: str = Field(min_length=1)
    quantity: DerivedKind
    meaning: str = Field(min_length=1, max_length=200)


class ReportLens(BaseModel):
    """Which rows of a report answer the technique's question (slot 5).

    A lens judges nothing and computes nothing: its numbers are the rows of the one report
    every door builds, with the sigma, or the reason there is none, that the report gives.

    Attributes:
        name (str): Lower-case ASCII letters, digits and ``_``, starting with a letter.
        summary (str): The question it answers, in one sentence.
        title (str): Passed as ``title`` of `sf.build_report`.
        template (str): Name of the template of the same module whose fit it reads.
        parameters (tuple[LensParameter, ...]): The fitted parameters; at least one.
        derived (tuple[LensDerived, ...]): The derived quantities.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=_NAME)
    summary: str = Field(min_length=1, max_length=500)
    title: str = Field(min_length=1, max_length=200)
    template: str = Field(pattern=_NAME)
    parameters: tuple[LensParameter, ...] = Field(min_length=1)
    derived: tuple[LensDerived, ...] = ()


class ExampleCheck(BaseModel):
    """One test of an example: a fitted value and how far it may lie from the expected one.

    Attributes:
        parameter (ParamRef): A parameter of the example's template.
        expected (float): The value the fit must find; finite.
        tolerance (PositiveFloat): Largest accepted absolute difference, in the unit of the
            parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    parameter: ParamRef
    expected: float = Field(allow_inf_nan=False)
    tolerance: PositiveFloat = Field(allow_inf_nan=False)


class ExampleData(BaseModel):
    """Seeded synthetic data with the tests that a fit of it must pass (slot 6).

    Attributes:
        name (str): Lower-case ASCII letters, digits and ``_``, starting with a letter.
        summary (str): One sentence.
        spec (SyntheticSpec): What the data is generated from; passed to `sf.simulate`.
        reader (str): Name of the reader of the same module that reads its file.
        recipe (str | None): Name of the prep recipe applied before the fit; None for none.
        template (str): Name of the template of the same module that is fitted.
        lens (str | None): Name of the report lens that reads the fit; None for none.
        tests (tuple[ExampleCheck, ...]): The tests; at least one.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=_NAME)
    summary: str = Field(min_length=1, max_length=500)
    spec: SyntheticSpec
    reader: str = Field(pattern=_NAME)
    recipe: str | None = Field(default=None, pattern=_NAME)
    template: str = Field(pattern=_NAME)
    lens: str | None = Field(default=None, pattern=_NAME)
    tests: tuple[ExampleCheck, ...] = Field(min_length=1)


class TechniqueModule(BaseModel):
    """A technique (XAS, XES, RIXS, ...) as six slots of typed data.

    An empty slot is the default of every field, so that a module without kernels can be
    written down and is refused by the registry with an error that names the slot.

    Attributes:
        name (str): The technique, e.g. ``xas``; unique in the registry.
        title (str): Its name for a reader, e.g. ``X-ray absorption spectroscopy``.
        kernels (tuple[str, ...]): Component kinds the technique fits with; required.
        readers (tuple[ReaderPreset, ...]): File layouts.
        prep_recipes (tuple[PrepRecipe, ...]): Preparations before the fit.
        starting_values (tuple[Template, ...]): Models with sourced start values, bounds and ties.
        report_lenses (tuple[ReportLens, ...]): What to read in the report.
        example_data (tuple[ExampleData, ...]): Example data with tests.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    name: str = Field(pattern=_NAME)
    title: str = Field(min_length=1, max_length=200)
    kernels: tuple[str, ...] = ()
    readers: tuple[ReaderPreset, ...] = ()
    prep_recipes: tuple[PrepRecipe, ...] = ()
    starting_values: tuple[Template, ...] = ()
    report_lenses: tuple[ReportLens, ...] = ()
    example_data: tuple[ExampleData, ...] = ()

    @field_validator("starting_values", mode="wrap")
    @classmethod
    def _keep_the_templates(cls, value: object, check: ValidatorFunctionWrapHandler) -> object:
        """Keep the given template objects, so that a name resolves to them without a copy.

        Args:
            value (object): What the slot was given.
            check (ValidatorFunctionWrapHandler): The validation of the slot, which copies.

        Returns:
            object: The given tuple of templates when it is valid as it stands, else the one
                that validation made of it.
        """
        checked: object = check(value)
        return value if value == checked else checked


class SlotEntry(BaseModel):
    """One slot of a module in a listing.

    Attributes:
        slot (Slot): The slot.
        entries (tuple[str, ...]): The names in it; empty for a slot the module leaves empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot: Slot
    entries: tuple[str, ...]


def slot_entries(module: TechniqueModule) -> tuple[SlotEntry, ...]:
    """List the six slots of a module, an empty one included.

    Args:
        module (TechniqueModule): The module.

    Returns:
        tuple[SlotEntry, ...]: One entry per slot, in the order of `SLOTS`.
    """
    named: dict[Slot, tuple[str, ...]] = {
        "kernels": module.kernels,
        "readers": tuple(item.name for item in module.readers),
        "prep_recipes": tuple(item.name for item in module.prep_recipes),
        "starting_values": tuple(item.name for item in module.starting_values),
        "report_lenses": tuple(item.name for item in module.report_lenses),
        "example_data": tuple(item.name for item in module.example_data),
    }
    return tuple(SlotEntry(slot=slot, entries=named[slot]) for slot in SLOTS)


class SlotProblem(BaseModel):
    """What keeps a module out of the registry.

    Attributes:
        slot (Slot): The slot.
        problem (str): What is wrong with it.
        next_step (str): What the module author can do.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot: Slot
    problem: str
    next_step: str


def _foreign_kinds(model: FitModel, module: TechniqueModule) -> str:
    """Name the component kinds of a model that the module's kernels slot does not list.

    Args:
        model (FitModel): The model.
        module (TechniqueModule): The module.

    Returns:
        str: The kinds, sorted and joined by commas; empty for none.
    """
    kinds = {component.kind for component in model.components}
    return ", ".join(sorted(kinds - set(module.kernels)))


def _unknown_parameter(model: FitModel, refs: Iterable[ParamRef]) -> str | None:
    """Name the first reference that is no parameter of a model.

    Args:
        model (FitModel): The model.
        refs (Iterable[ParamRef]): The references.

    Returns:
        str | None: The reference as text, or None when the model has them all.
    """
    for ref in refs:
        try:
            component = component_by_id(model, ref.id)
            qualified(component, ref.param)
        except SpectraFitError as error:
            return error.problem
        if component.kind != ref.kind:
            return f"{shorten(ref.id)} is a {component.kind} component, not {shorten(ref.kind)}"
    return None


def _kernel_problem(module: TechniqueModule) -> SlotProblem | None:
    """Check slot 1: at least one kernel, each a component kind of the model unit.

    Args:
        module (TechniqueModule): The module.

    Returns:
        SlotProblem | None: The problem, or None.
    """
    if not module.kernels:
        return SlotProblem(
            slot="kernels",
            problem="it is required and empty",
            next_step="name at least one component kind of spectrafit.model.catalogue",
        )
    known = {entry.kind for entry in kernel_catalogue()}
    unknown = ", ".join(shorten(kind) for kind in module.kernels if kind not in known)
    if unknown:
        return SlotProblem(
            slot="kernels",
            problem=f"{unknown} is no component kind",
            next_step="use the kinds of spectrafit.model.catalogue.kernel_catalogue()",
        )
    return None


def _repeated_name(module: TechniqueModule) -> SlotProblem | None:
    """Check that the names within each slot are distinct.

    Args:
        module (TechniqueModule): The module.

    Returns:
        SlotProblem | None: The problem, or None.
    """
    for entry in slot_entries(module):
        for name in entry.entries:
            if entry.entries.count(name) > 1:
                return SlotProblem(
                    slot=entry.slot,
                    problem=f"{shorten(name)} occurs more than once",
                    next_step="give every entry of a slot its own name",
                )
    return None


def _recipe_problem(module: TechniqueModule) -> SlotProblem | None:
    """Check slot 3: every step has a door, so a recipe never stops at a step only planned.

    Args:
        module (TechniqueModule): The module.

    Returns:
        SlotProblem | None: The problem, or None.
    """
    doors = {step.kind for step in registered_steps()}
    for recipe in module.prep_recipes:
        for entry in recipe.steps:
            if entry.kind not in doors:
                return SlotProblem(
                    slot="prep_recipes",
                    problem=f"{recipe.name} uses {entry.kind}, which no door runs",
                    next_step="use registered PrepSteps only",
                )
    return None


def _template_problem(module: TechniqueModule) -> SlotProblem | None:
    """Check slot 4: the templates use the module's own kernels only.

    Args:
        module (TechniqueModule): The module.

    Returns:
        SlotProblem | None: The problem, or None.
    """
    for template in module.starting_values:
        foreign = _foreign_kinds(template.model, module)
        if foreign:
            return SlotProblem(
                slot="starting_values",
                problem=f"{template.name} uses {foreign}, which the kernels slot does not list",
                next_step="add the kind to the kernels slot",
            )
    return None


def _lens_trouble(lens: ReportLens, templates: dict[str, Template]) -> str | None:
    """Find why a lens cannot read the report of its template.

    Args:
        lens (ReportLens): The lens.
        templates (dict[str, Template]): The module's templates by name.

    Returns:
        str | None: The problem, or None.
    """
    template = templates.get(lens.template)
    if template is None:
        return f"the module has no template {lens.template}"
    unknown = _unknown_parameter(template.model, (row.parameter for row in lens.parameters))
    if unknown is not None:
        return unknown
    if len({row.parameter for row in lens.parameters}) != len(lens.parameters):
        return "it reads one parameter twice"
    peaks = {c.id for c in template.model.components if c.kind in DERIVED_KINDS}
    for row in lens.derived:
        if row.component not in peaks:
            return f"{template.name} has no peak {shorten(row.component)} with a {row.quantity}"
    return None


def _lens_problem(module: TechniqueModule) -> SlotProblem | None:
    """Check slot 5: every row a lens reads is a row of the report of its template.

    Args:
        module (TechniqueModule): The module.

    Returns:
        SlotProblem | None: The problem, or None.
    """
    templates = {template.name: template for template in module.starting_values}
    for lens in module.report_lenses:
        trouble = _lens_trouble(lens, templates)
        if trouble is not None:
            return SlotProblem(
                slot="report_lenses",
                problem=f"{lens.name}: {trouble}",
                next_step="read parameters and peaks of a template of the same module",
            )
    return None


def _reader_trouble(reader: ReaderPreset | None, example: ExampleData) -> str | None:
    """Find why the data of an example cannot be written as a file its reader reads.

    Args:
        reader (ReaderPreset | None): The reader; None when the module has none of the name.
        example (ExampleData): The example.

    Returns:
        str | None: The problem, or None.
    """
    if reader is None:
        return f"the module has no reader {example.reader}"
    options = reader.options
    if options.orientation != "columns" or options.label_index is not None:
        return f"reader {reader.name} reads no plain column file"
    if options.value_indices is None or len(options.value_indices) != 1:
        return f"reader {reader.name} does not name exactly one value column"
    units = (example.spec.axis.unit, example.spec.value_unit)
    if (options.axis_unit, options.value_unit) != units:
        return f"reader {reader.name} reads other units than the data has"
    return None


def _missing_entry(example: ExampleData, module: TechniqueModule) -> str | None:
    """Find the recipe, template or lens an example names and its module does not offer for it.

    Args:
        example (ExampleData): The example.
        module (TechniqueModule): The module.

    Returns:
        str | None: The problem, or None.
    """
    recipes = {item.name for item in module.prep_recipes if item.raw_inputs == 1}
    if example.recipe is not None and example.recipe not in recipes:
        return f"the module has no recipe {example.recipe} of one signal"
    if example.template not in {item.name for item in module.starting_values}:
        return f"the module has no template {example.template}"
    lenses = {item.name for item in module.report_lenses if item.template == example.template}
    if example.lens is not None and example.lens not in lenses:
        return f"the module has no lens {example.lens} of template {example.template}"
    return None


def _example_trouble(example: ExampleData, module: TechniqueModule) -> str | None:
    """Find why an example cannot be read, prepared, fitted and tested with its module.

    Args:
        example (ExampleData): The example.
        module (TechniqueModule): The module.

    Returns:
        str | None: The problem, or None.
    """
    reader = next((item for item in module.readers if item.name == example.reader), None)
    trouble = _reader_trouble(reader, example) or _missing_entry(example, module)
    if trouble is not None:
        return trouble
    foreign = _foreign_kinds(example.spec.model, module)
    if foreign:
        return f"its data uses {foreign}, which the kernels slot does not list"
    template = next(item for item in module.starting_values if item.name == example.template)
    return _unknown_parameter(template.model, (test.parameter for test in example.tests))


def _example_problem(module: TechniqueModule) -> SlotProblem | None:
    """Check slot 6: every example names entries of the other slots that fit it.

    Args:
        module (TechniqueModule): The module.

    Returns:
        SlotProblem | None: The problem, or None.
    """
    for example in module.example_data:
        trouble = _example_trouble(example, module)
        if trouble is not None:
            return SlotProblem(
                slot="example_data",
                problem=f"{example.name}: {trouble}",
                next_step="name a reader, recipe, template and lens of the same module",
            )
    return None


def slot_problem(module: TechniqueModule) -> SlotProblem | None:
    """Find the first slot that keeps a module out of the registry.

    Only the kernels are required; a slot that is filled must hold entries that the steps and
    the other slots can take. No example data is made here: `register_module` also reads and
    prepares it, and `spectrafit.modules.run_example` fits it and runs its tests.

    Args:
        module (TechniqueModule): The module.

    Returns:
        SlotProblem | None: The first problem, slots in the order of `SLOTS` after the check
            for repeated names; None for a module that meets the contract.
    """
    return (
        _kernel_problem(module)
        or _repeated_name(module)
        or _recipe_problem(module)
        or _template_problem(module)
        or _lens_problem(module)
        or _example_problem(module)
    )


def lens_units(lens: ReportLens, template: Template) -> tuple[ParameterUnit, ...]:
    """Give the ``units`` of `sf.build_report` for the parameters a lens reads.

    Args:
        lens (ReportLens): The lens.
        template (Template): Its template.

    Returns:
        tuple[ParameterUnit, ...]: One unit per parameter of the lens.
    """
    return tuple(
        ParameterUnit(
            name=qualified(component_by_id(template.model, row.parameter.id), row.parameter.param),
            unit=row.unit,
        )
        for row in lens.parameters
    )


class LensReading(BaseModel):
    """The rows of a report that a lens reads, unchanged.

    Attributes:
        parameters (tuple[ParameterRow, ...]): In the order of `ReportLens.parameters`.
        derived (tuple[DerivedRow, ...]): In the order of `ReportLens.derived`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    parameters: tuple[ParameterRow, ...]
    derived: tuple[DerivedRow, ...]


def read_lens(lens: ReportLens, template: Template, report: Report) -> LensReading:
    """Pick the rows a lens names out of a report.

    Args:
        lens (ReportLens): The lens.
        template (Template): Its template.
        report (Report): The report of a fit of that template, from any door.

    Returns:
        LensReading: The report's own rows.

    Raises:
        LensRowError: If the report lacks a row the lens reads, or gives it in another unit.
    """
    parameters = {row.name: row for row in report.parameters}
    derived = {(row.name.rpartition(".")[0], row.quantity): row for row in report.derived}
    units = lens_units(lens, template)
    wanted = [unit.name for unit in units]
    quantities = [(row.component, row.quantity) for row in lens.derived]
    missing = [name for name in wanted if name not in parameters]
    missing += [f"{key[1]} of {key[0]}" for key in quantities if key not in derived]
    if missing:
        problem = f"the report has no row {', '.join(missing)}, which lens {lens.name} reads"
        raise LensRowError(problem, f"read the report of a fit of template {template.name}")
    for stated in units:
        unit = parameters[stated.name].unit
        if unit != stated.unit:
            problem = (
                f"the report gives {stated.name} in {shorten(unit)}, not in "
                f"{shorten(stated.unit)}, the unit lens {lens.name} reads"
            )
            raise LensRowError(problem, "fit data in the units of the lens")
    return LensReading(
        parameters=tuple(parameters[name] for name in wanted),
        derived=tuple(derived[key] for key in quantities),
    )
