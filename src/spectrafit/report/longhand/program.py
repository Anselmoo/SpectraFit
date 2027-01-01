"""From a target's lineage to a `Program` of either flavour.

`LonghandPlan` is what a Longhand file needs to know about one ledger target: its input files
with locators and hashes, its preparation steps with the content id each one made, and for a
fit the model, the settings and the stored result. `api_program` writes it with SpectraFit's
public names and compares the ResultDigest; `standalone_program` writes it with NumPy, SciPy
and the standard library only and refuses, with a `LonghandRefusedError` that names the reason,
what it cannot write: a preparation step, a true Voigt, a tie by area, a read option or a
sigma column it has no rendition of, or a varied parameter without a stored uncertainty.
"""

from typing import Final, assert_never

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitSettings
from spectrafit.model.components import (
    AreaRatioTie,
    FitModel,
    LinearTie,
    OffsetTie,
    RatioTie,
    component_parameters,
    parameter_specs,
    qualified,
    tie_terms,
)
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import ContentHash
from spectrafit.project.identities import Digest
from spectrafit.project.recipe import RecipeStep, RootRef, StepRef, step_class
from spectrafit.project.tiers import OperationRef
from spectrafit.project.tiers import ParameterValue as StoredParameter
from spectrafit.reading import ColumnsOptions
from spectrafit.report.longhand.ir import (
    Cell,
    CheckDigest,
    CheckInputs,
    CheckStandalone,
    CodeCell,
    FindRoot,
    FitAndRebuild,
    FixedValue,
    Form,
    FreeValue,
    InputFile,
    IsolateImports,
    LogCell,
    MarkdownCell,
    ParameterValue,
    Program,
    Prose,
    ReadColumnsInput,
    ReadTableInput,
    ReferenceSpec,
    RunStep,
    SolveStandalone,
    Statement,
    StepInput,
    SummedValue,
    Term,
    TiedValue,
)
from spectrafit.report.longhand.references import REFERENCE_EXCEPTIONS, reference_of
from spectrafit.report.longhand.targets import (
    STANDALONE_STEP_REFUSAL,
    StepRefusal,
    TargetKind,
    step_rule,
)
from spectrafit.report.verify import VerificationInput
from spectrafit.schema import StoredName

STANDALONE_RSS_RTOL: Final[float] = 1e-9
"""Check (a) of a standalone file: the RSS at the stored values matches to this."""

STANDALONE_SIGMA_FRACTION: Final[float] = 0.1
"""Check (b) of a standalone file: each refit parameter within this many stored sigmas."""


class LonghandRefusedError(SpectraFitError, ValueError):
    """No Longhand file was made: the target is not committed, or the flavour cannot write it."""


class FitSection(BaseModel):
    """The fit of a `modelled_result` target.

    Attributes:
        model (FitModel): The model with its start values and bounds.
        settings (FitSettings): The solver settings.
        operation (OperationRef): The stored result's operation.
        units (dict[str, str]): Unit per qualified parameter name.
        conditions (tuple[Condition, ...]): The stored result's conditions.
        parameters (tuple[StoredParameter, ...]): The stored values and uncertainties.
        rss (float): The residual sum of squares of the fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: FitModel
    settings: FitSettings
    operation: OperationRef
    units: dict[str, str]
    conditions: tuple[Condition, ...]
    parameters: tuple[StoredParameter, ...] = Field(min_length=1)
    rss: float = Field(ge=0.0, allow_inf_nan=False)


class RawFacts(BaseModel):
    """What the standalone flavour checks of one raw signal.

    Attributes:
        arrays_sha256 (str): Hex sha256 of the little-endian float64 axis, then values.
        has_sigma (bool): True if the raw signal carries a sigma per point.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    arrays_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    has_sigma: bool


class LonghandPlan(BaseModel):
    """Everything a Longhand file of one target is made from.

    Attributes:
        kind (TargetKind): The target kind.
        target (ContentHash): Content id of the target document.
        inputs (tuple[VerificationInput, ...]): The input files, by root position.
        raws (tuple[RawFacts, ...]): Facts of each root's raw signal, by root position.
        steps (tuple[RecipeStep, ...]): The preparation steps, parents first.
        outputs (tuple[ContentHash, ...]): Content id of each step's output, at this code's
            schema: what the file checks.
        names (tuple[StoredName, ...]): As `VerificationPlan.names`: the stored ids the steps
            and the fit result name the signals by, empty when no migration changed one.
        fitted (ContentHash | None): Content id of the fitted signal; None unless a fit.
        fit (FitSection | None): The fit; None unless the target is a fit result.
        expected (Digest): ResultDigest of the target.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: TargetKind
    target: ContentHash
    inputs: tuple[VerificationInput, ...] = Field(min_length=1)
    raws: tuple[RawFacts, ...] = Field(min_length=1)
    steps: tuple[RecipeStep, ...]
    outputs: tuple[ContentHash, ...]
    names: tuple[StoredName, ...] = ()
    fitted: ContentHash | None
    fit: FitSection | None
    expected: Digest


def _renamed(plan: LonghandPlan, position: int) -> ContentHash | None:
    """Give the stored id of a signal of the plan, if it is not the signal's content id.

    Args:
        plan (LonghandPlan): The plan.
        position (int): The signal's position: the inputs, then the steps; -1 for the last one.

    Returns:
        ContentHash | None: The stored id; None where the content id names it.
    """
    if not plan.names:
        return None
    name = plan.names[position]
    return None if name.stored_id == name.view_id else name.stored_id


def _document_names(plan: LonghandPlan) -> tuple[dict[RootRef | StepRef, str], str]:
    """Name the documents in the code and find the one the file checks or fits.

    Args:
        plan (LonghandPlan): The plan.

    Returns:
        tuple[dict[RootRef | StepRef, str], str]: Names by graph position, and the name of
            the target signal (the fitted signal of a fit).

    Raises:
        LonghandRefusedError: If the fitted signal is none of the raw signals and there are no
            steps. A raw target is its own one input, also where its stored id is another one.
    """
    names: dict[RootRef | StepRef, str] = {
        RootRef(root=i): "raw_" + str(i + 1) for i in range(len(plan.inputs))
    }
    names.update({StepRef(step=i): "signal_" + str(i + 1) for i in range(len(plan.steps))})
    if plan.steps:
        return names, "signal_" + str(len(plan.steps))
    if plan.kind == "raw_signal":
        return names, "raw_1"
    wanted = plan.fitted if plan.fitted is not None else plan.target
    for index, entry in enumerate(plan.inputs):
        if entry.content_id == wanted:
            return names, "raw_" + str(index + 1)
    problem = "the target is not one of the raw signals the file reads"
    raise LonghandRefusedError(problem, "export a target from its committed lineage")


def _run_steps(plan: LonghandPlan, names: dict[RootRef | StepRef, str]) -> tuple[RunStep, ...]:
    """Write the preparation steps (api).

    Args:
        plan (LonghandPlan): The plan.
        names (dict[RootRef | StepRef, str]): Document names by graph position.

    Returns:
        tuple[RunStep, ...]: One statement per step.

    Raises:
        LonghandRefusedError: If a step class cannot be imported by its module path.
    """
    statements: list[RunStep] = []
    for index, (recipe_step, output) in enumerate(zip(plan.steps, plan.outputs, strict=True)):
        rule = step_rule(step_class(recipe_step.kind), "api")
        if isinstance(rule, StepRefusal):
            problem = "the step " + recipe_step.kind + " cannot be written: " + rule.reason
            raise LonghandRefusedError(problem, "define the step class at module level")
        inputs = tuple(
            StepInput(
                field=binding.field,
                documents=tuple(names[node] for node in binding.nodes),
                many=binding.many,
            )
            for binding in recipe_step.inputs
        )
        statements.append(
            RunStep(
                index=index + 1,
                module=rule.module,
                class_name=rule.class_name,
                parameters=dict(recipe_step.parameters),
                inputs=inputs,
                content_id=output,
                stored_id=_renamed(plan, len(plan.inputs) + index),
            )
        )
    return tuple(statements)


def _header(file_name: str) -> list[Cell]:
    return [
        MarkdownCell(prose=Prose.TITLE),
        CodeCell(statements=(IsolateImports(),)),
        CodeCell(statements=(FindRoot(file_name=file_name),)),
    ]


def _check_inputs(plan: LonghandPlan) -> list[Cell]:
    inputs = tuple(InputFile(locator=entry.locator, sha256=entry.sha256) for entry in plan.inputs)
    return [MarkdownCell(prose=Prose.INPUTS), CodeCell(statements=(CheckInputs(inputs=inputs),))]


def api_program(plan: LonghandPlan, *, form: Form, file_name: str) -> Program:
    """Write a target with SpectraFit's public names (the `api` flavour).

    Args:
        plan (LonghandPlan): The plan.
        form (Form): Script or notebook.
        file_name (str): The file's own name, which a notebook searches for.

    Returns:
        Program: The program; it exits with 0 when it reproduces the stored ResultDigest.
    """
    names, signal = _document_names(plan)
    reads: tuple[Statement, ...] = tuple(
        ReadColumnsInput(
            input=index + 1,
            source_path=entry.source_path,
            options=entry.options.model_dump(mode="json"),
            signal=entry.signal,
            content_id=entry.content_id,
            stored_id=_renamed(plan, index),
        )
        for index, entry in enumerate(plan.inputs)
    )
    cells: list[Cell] = [
        *_header(file_name),
        *_check_inputs(plan),
        MarkdownCell(prose=Prose.READ),
        CodeCell(statements=reads),
    ]
    if plan.steps:
        cells += [MarkdownCell(prose=Prose.STEPS), CodeCell(statements=_run_steps(plan, names))]
    checked = signal
    match plan.kind:
        case "modelled_result":
            fit = _fit_of(plan)
            statement = FitAndRebuild(
                signal=signal,
                model=fit.model.model_dump(mode="json"),
                settings=fit.settings.model_dump(mode="json"),
                operation=fit.operation.model_dump(mode="json"),
                units=dict(fit.units),
                conditions=tuple(c.model_dump(mode="json") for c in fit.conditions),
                parent=_renamed(plan, -1),
            )
            cells += [MarkdownCell(prose=Prose.FIT), CodeCell(statements=(statement,))]
            checked = "result"
        case "raw_signal" | "prepared_signal":
            pass
        case _:
            assert_never(plan.kind)
    check = CheckDigest(document=checked, expected=plan.expected)
    cells += [MarkdownCell(prose=Prose.CHECK), CodeCell(statements=(check,))]
    return Program(flavour="api", form=form, target=plan.target, cells=tuple(cells))


def with_log(program: Program, lines: tuple[str, ...]) -> Program:
    """End a program with the annotation log of the project.

    Args:
        program (Program): The program.
        lines (tuple[str, ...]): The log as `log_comments` writes it.

    Returns:
        Program: The program with one more cell of comments; the same one for an empty log, so
            the file of a project without annotations keeps its bytes.
    """
    if not lines:
        return program
    return program.model_copy(update={"cells": (*program.cells, LogCell(lines=lines))})


def _fit_of(plan: LonghandPlan) -> FitSection:
    """Give the fit of a fit target.

    Args:
        plan (LonghandPlan): A plan of kind ``modelled_result``.

    Returns:
        FitSection: Its fit.

    Raises:
        LonghandRefusedError: If the plan has no fit.
    """
    if plan.fit is None:
        problem = "the plan of a fit result has no fit"
        raise LonghandRefusedError(problem, "build the plan with the fit result")
    return plan.fit


def _supported_read(options: ColumnsOptions, signal: int) -> tuple[str | None, int]:
    """Check the read options the standalone reader writes and find the value column.

    Args:
        options (ColumnsOptions): The options.
        signal (int): Position of the raw signal among the file's signals.

    Returns:
        tuple[str | None, int]: The delimiter (None for white space) and the value column.

    Raises:
        LonghandRefusedError: For rows orientation, a decimal comma, sigma columns, a label or a
            declared static subtraction, which the standalone report could not flag, or
            values declared as counts, whose sigma is not in the file.
    """
    unsupported = [
        name
        for name, refused in (
            ("orientation", options.orientation != "columns"),
            ("table.decimal", options.table.decimal != "."),
            ("sigma_indices", options.sigma_indices is not None),
            ("label_index", options.label_index is not None),
            ("static_subtraction", options.static_subtraction is not None),
            ("noise", options.noise is not None),
        )
        if refused
    ]
    if unsupported:
        problem = "the standalone reader has no rendition of the read option " + unsupported[0]
        raise LonghandRefusedError(problem, "export the api flavour")
    delimiter = None if options.table.delimiter == "whitespace" else options.table.delimiter
    if options.value_indices is not None:
        return delimiter, options.value_indices[signal]
    return delimiter, signal if signal < options.axis_index else signal + 1


def _references(model: FitModel) -> tuple[ReferenceSpec, ...]:
    """Collect the references a model needs, each once, in first-use order.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[ReferenceSpec, ...]: The references.

    Raises:
        LonghandRefusedError: For a kind without a reference (a true Voigt).
    """
    found: list[ReferenceSpec] = []
    for component in model.components:
        spec = reference_of(component.kind)
        if spec is None:
            reason = REFERENCE_EXCEPTIONS.get(component.kind, "it has no NumPy reference")
            problem = "the standalone flavour cannot write a " + component.kind + ": " + reason
            raise LonghandRefusedError(problem, "export the api flavour, which covers every kind")
        if spec not in found:
            found.append(spec)
    return tuple(found)


def _values(model: FitModel) -> tuple[ParameterValue, ...]:
    """Say where every parameter of the standalone model takes its value from.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[ParameterValue, ...]: Free, fixed or tied, in model order.

    Raises:
        LonghandRefusedError: For a tie by area.
    """
    names = [name for name, _ in parameter_specs(model)]
    tied: dict[str, TiedValue | SummedValue] = {}
    for tie in model.ties:
        terms = tie_terms(model, tie)
        reads = names.index(terms.reads[0])
        match tie:
            case OffsetTie():
                tied[terms.target] = TiedValue(reads=reads, offset=tie.delta, factor=1.0)
            case RatioTie():
                tied[terms.target] = TiedValue(reads=reads, offset=0.0, factor=tie.factor)
            case AreaRatioTie():
                problem = "the standalone flavour has no rendition of a tie by area"
                raise LonghandRefusedError(problem, "export the api flavour")
            case LinearTie():
                tied[terms.target] = SummedValue(
                    reads=tuple(names.index(name) for name in terms.reads),
                    factors=tuple(term.factor for term in tie.terms),
                    offset=tie.offset,
                )
            case _:
                assert_never(tie)
    values: list[ParameterValue] = []
    free = 0
    for name, spec in parameter_specs(model):
        if name in tied:
            values.append(tied[name])
        elif spec.vary:
            values.append(FreeValue(index=free))
            free += 1
        else:
            values.append(FixedValue(value=spec.value))
    return tuple(values)


def _terms(model: FitModel) -> tuple[Term, ...]:
    names = [name for name, _ in parameter_specs(model)]
    return tuple(
        Term(
            kind=component.kind,
            values=tuple(
                names.index(qualified(component, name))
                for name, _ in component_parameters(component)
            ),
        )
        for component in model.components
    )


def _solve(plan: LonghandPlan) -> tuple[SolveStandalone, CheckStandalone]:
    """Write the standalone fit and its check of a fit of a raw signal.

    Args:
        plan (LonghandPlan): The plan.

    Returns:
        tuple[SolveStandalone, CheckStandalone]: The fit and the check.

    Raises:
        LonghandRefusedError: If a varied parameter is not stored or has no stored
            uncertainty.
    """  # the kind and tie refusals are raised by the helpers
    fit = _fit_of(plan)
    model = fit.model
    references = _references(model)
    values = _values(model)
    specs = parameter_specs(model)
    free = [
        (name, spec)
        for (name, spec), value in zip(specs, values, strict=True)
        if isinstance(value, FreeValue)
    ]
    stored = {parameter.name: parameter for parameter in fit.parameters}
    sigmas: list[float] = []
    for name, _ in free:
        if name not in stored:
            problem = "the stored result has no parameter " + name
            raise LonghandRefusedError(problem, "export the fit the stored result was made from")
        sigma = stored[name].sigma
        if sigma is None:
            problem = "the varied parameter " + name + " has no stored standard uncertainty"
            raise LonghandRefusedError(
                problem, "export the api flavour, or fit with an uncertainty"
            )
        sigmas.append(sigma)
    solve = SolveStandalone(
        references=references,
        names=tuple(name for name, _ in specs),
        parameters=values,
        terms=_terms(model),
        start=tuple(spec.value for _, spec in free),
        lower=tuple(spec.min for _, spec in free),
        upper=tuple(spec.max for _, spec in free),
    )
    check = CheckStandalone(
        names=tuple(name for name, _ in free),
        stored=tuple(stored[name].value for name, _ in free),
        sigma=tuple(sigmas),
        rss=fit.rss,
        rss_rtol=STANDALONE_RSS_RTOL,
        sigma_fraction=STANDALONE_SIGMA_FRACTION,
    )
    return solve, check


def standalone_program(plan: LonghandPlan, *, form: Form, file_name: str) -> Program:
    """Write a target with NumPy, SciPy and the standard library.

    A raw signal is read and its arrays are checked; a fit of one raw signal is fitted with
    ``scipy.optimize.least_squares`` from its start values and checked against the stored
    result (`CheckStandalone`).

    Args:
        plan (LonghandPlan): The plan.
        form (Form): Script or notebook.
        file_name (str): The file's own name, which a notebook searches for.

    Returns:
        Program: The program.

    Raises:
        LonghandRefusedError: For a preparation step, more than one input of a fit, a sigma
            column, a read option, a kind or a tie the flavour has no rendition of, or a
            varied parameter without a stored uncertainty.
    """
    if plan.steps:
        raise LonghandRefusedError(STANDALONE_STEP_REFUSAL, "export the api flavour")
    if len(plan.inputs) != 1:
        problem = "the standalone flavour writes a fit of one raw signal"
        raise LonghandRefusedError(problem, "export the api flavour")
    entry = plan.inputs[0]
    facts = plan.raws[0]
    if facts.has_sigma:
        problem = "the standalone flavour has no rendition of a weighted fit (sigma column)"
        raise LonghandRefusedError(problem, "export the api flavour")
    delimiter, column = _supported_read(entry.options, entry.signal)
    read = ReadTableInput(
        input=1,
        delimiter=delimiter,
        comment=entry.options.table.comment_prefix,
        header_rows=entry.options.table.header_rows,
        axis=entry.options.axis_index,
        value=column,
        arrays_sha256=facts.arrays_sha256,
    )
    cells: list[Cell] = [
        *_header(file_name),
        *_check_inputs(plan),
        MarkdownCell(prose=Prose.READ),
        CodeCell(statements=(read,)),
    ]
    match plan.kind:
        case "modelled_result":
            solve, check = _solve(plan)
            cells += [
                MarkdownCell(prose=Prose.FIT),
                CodeCell(statements=(solve,)),
                MarkdownCell(prose=Prose.CHECK),
                CodeCell(statements=(check,)),
            ]
        case "raw_signal":
            pass
        case "prepared_signal":
            raise LonghandRefusedError(STANDALONE_STEP_REFUSAL, "export the api flavour")
        case _:
            assert_never(plan.kind)
    return Program(flavour="standalone", form=form, target=plan.target, cells=tuple(cells))
