"""The typed program IR of a Longhand export.

A Longhand file is a `Program`: a tuple of cells, each a markdown cell of fixed prose or a
code cell of typed statements. `spectrafit.report.longhand.emit` turns every code cell into an
`ast.Module` and renders it with `ast.unparse`; no code is ever built as text. The statements
are frozen Pydantic models named after what the generated code does (find the root, check
the hashes, read a file, run a step, fit, compare the digest), so the program can be checked
before anything is rendered.

User text (file names, component ids, units, step parameters) enters the IR only as typed
values that the emitter writes as `ast.Constant` operands inside code: never as an
identifier, a comment or a markdown cell. The one exception is a `LogCell`, the annotation log
as printable ASCII comment lines. The prose of a markdown cell is a `Prose` member,
fixed text the emitter owns.

Reference line shapes of the `standalone` flavour are expression trees (`Expr`): the same
tree is evaluated with NumPy by `spectrafit.report.longhand.references` and rendered as NumPy
code by the emitter, so the tested body and the emitted body are one.
"""

import keyword
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue

from spectrafit.project.hashing import ContentHash
from spectrafit.project.identities import Digest
from spectrafit.report.verify import FileLocator


def _no_keyword(name: str) -> str:
    """Refuse a Python keyword as a name in generated code.

    Args:
        name (str): The name.

    Returns:
        str: The same name.

    Raises:
        ValueError: If it is a keyword or a soft keyword.
    """
    if keyword.iskeyword(name) or keyword.issoftkeyword(name):
        message = "a name in generated code must not be a Python keyword"
        raise ValueError(message)
    return name


type Identifier = Annotated[
    str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=64), AfterValidator(_no_keyword)
]
"""A Python identifier that is no keyword: the only text that becomes a name in the code."""


type Flavour = Literal["api", "standalone"]
"""What a Longhand file imports: SpectraFit's public names, or only NumPy, SciPy and stdlib."""

type Form = Literal["script", "notebook"]
"""The file a Longhand export is: a jupytext percent script or a Jupyter notebook."""


class Prose(StrEnum):
    """The fixed markdown texts a Longhand file may hold; their text lives in the layout.

    Members:
        TITLE: What the file is and how to run it.
        INPUTS: The input files and their hash check.
        READ: Reading the files.
        STEPS: The preparation steps.
        FIT: The fit and the rebuilt result.
        CHECK: The comparison with the stored result.
    """

    TITLE = "title"
    INPUTS = "inputs"
    READ = "read"
    STEPS = "steps"
    FIT = "fit"
    CHECK = "check"


class XExpr(BaseModel):
    """The axis of a line shape.

    Attributes:
        node (Literal['x']): Discriminator.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    node: Literal["x"] = "x"


class ArgExpr(BaseModel):
    """A parameter of a line shape, by its position among the shape's parameters.

    Attributes:
        node (Literal['arg']): Discriminator.
        index (int): Position in `ReferenceSpec.parameters`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    node: Literal["arg"] = "arg"
    index: int = Field(ge=0)


class ConstExpr(BaseModel):
    """A finite number.

    Attributes:
        node (Literal['const']): Discriminator.
        value (float): The number.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    node: Literal["const"] = "const"
    value: float = Field(allow_inf_nan=False)


type Expr = Annotated[
    XExpr | ArgExpr | ConstExpr | UnaryExpr | BinaryExpr, Field(discriminator="node")
]
"""A NumPy expression of a reference line shape."""


type UnaryOp = Literal["exp", "arctan", "erfc", "tanh", "log1p", "log", "cos"]
"""An elementwise function of one operand; ``log`` is the natural logarithm."""

type BinaryOp = Literal["add", "sub", "mul", "div", "pow_above_zero", "pow", "less"]
"""An elementwise operation of two operands.

``pow_above_zero`` is ``left ** right`` where ``left`` is positive and exactly 0 elsewhere, the
power law of an onset such as the Tauc edge. It is computed as ``exp(right * log(left))``: a
power with a scalar exponent takes fast paths in NumPy (a reciprocal for -1, a square root for
0.5), so the emitted code, whose exponent is a scalar, would not equal the evaluation of the
tree, whose exponent is an array, bit for bit.

``pow`` raises the left operand to the right; ``less`` is 1.0 where the left operand is below
the right and 0.0 elsewhere, the selector of a kernel with a branch: ``s * a + (1 - s) * b``
with ``s`` in {0, 1} is ``a`` or ``b`` exactly when both are finite.
"""


class UnaryExpr(BaseModel):
    """An elementwise function applied to one operand.

    Attributes:
        node (Literal['unary']): Discriminator.
        op (UnaryOp): The function.
        operand (Expr): Its operand.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    node: Literal["unary"] = "unary"
    op: UnaryOp
    operand: Expr


class BinaryExpr(BaseModel):
    """An arithmetic operation, evaluated left operand first.

    Attributes:
        node (Literal['binary']): Discriminator.
        op (BinaryOp): The operation.
        left (Expr): Left operand.
        right (Expr): Right operand.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    node: Literal["binary"] = "binary"
    op: BinaryOp
    left: Expr
    right: Expr


class ReferenceSpec(BaseModel):
    """The NumPy reference of one kernel kind.

    Attributes:
        kind (Identifier): The kernel kind, the core wire string.
        parameters (tuple[Identifier, ...]): Parameter names in kernel operand order.
        body (Expr): The value at the axis.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Identifier
    parameters: tuple[Identifier, ...] = Field(min_length=1)
    body: Expr


class IsolateImports(BaseModel):
    """Drop the file's own folder (a notebook: the working folder) from ``sys.path``.

    Attributes:
        op (Literal['isolate']): Discriminator.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["isolate"] = "isolate"


class FindRoot(BaseModel):
    """Find ``PROJECT_ROOT`` without user input.

    A script takes the parent of its own folder from ``__file__``; a notebook searches from the
    working folder upwards for its own file in a ``longhand`` folder, a notebook whose code cell
    carries the target id in its metadata.

    Attributes:
        op (Literal['find_root']): Discriminator.
        file_name (str): The notebook's own file name; unused by a script.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["find_root"] = "find_root"
    file_name: str = Field(min_length=1)


class InputFile(BaseModel):
    """One input file and the hash its bytes must have.

    Attributes:
        locator (FileLocator): Relative to the project root inside, absolute outside.
        sha256 (ContentHash): Hash of the file's bytes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    locator: FileLocator
    sha256: ContentHash


class CheckInputs(BaseModel):
    """Name every input file and check every hash before any input is read.

    Attributes:
        op (Literal['check_inputs']): Discriminator.
        inputs (tuple[InputFile, ...]): The files, numbered from 1 in the code.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["check_inputs"] = "check_inputs"
    inputs: tuple[InputFile, ...] = Field(min_length=1)


class ReadColumnsInput(BaseModel):
    """Read one input file with `read_columns` and check the raw signal's content id (api).

    Attributes:
        op (Literal['read_columns']): Discriminator.
        input (int): 1-based number of the input file.
        source_path (str): The path the raw signal records, passed to the reader.
        options (dict[str, JsonValue]): The read options as JSON.
        signal (int): Position of the raw signal among the file's signals.
        content_id (ContentHash): Content id of the raw signal.
        stored_id (ContentHash | None): The id the steps name it by; None if it is the same.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["read_columns"] = "read_columns"
    input: int = Field(ge=1)
    source_path: str = Field(min_length=1)
    options: dict[str, JsonValue]
    signal: int = Field(ge=0)
    content_id: ContentHash
    stored_id: ContentHash | None = None


class StepInput(BaseModel):
    """One content-id field of a step and the documents it reads.

    Attributes:
        field (str): The step field.
        documents (tuple[Identifier, ...]): Names of the documents in the code (``raw_1``,
            ``signal_2``), emitter-made, never user text.
        many (bool): True for a tuple field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: str = Field(min_length=1)
    documents: tuple[Identifier, ...] = Field(min_length=1)
    many: bool


class RunStep(BaseModel):
    """Run one preparation step with `run_step` and check its output's content id (api).

    Attributes:
        op (Literal['run_step']): Discriminator.
        index (int): 1-based step number; the output is ``signal_<index>``.
        module (str): Module of the step class.
        class_name (str): The step class.
        parameters (dict[str, JsonValue]): The step's parameters without its input fields.
        inputs (tuple[StepInput, ...]): The input fields.
        content_id (ContentHash): Content id of the step's output document.
        stored_id (ContentHash | None): The id later steps name it by; None if it is the same.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["run_step"] = "run_step"
    index: int = Field(ge=1)
    module: str = Field(pattern=r"^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*$")
    class_name: str = Field(pattern=r"^[A-Z][A-Za-z0-9]*$")
    parameters: dict[str, JsonValue]
    inputs: tuple[StepInput, ...]
    content_id: ContentHash
    stored_id: ContentHash | None = None


class CheckDigest(BaseModel):
    """Compare the ResultDigest of a document with the stored one (exit code 5 when it differs).

    Attributes:
        op (Literal['check_digest']): Discriminator.
        document (Identifier): Name of the document in the code.
        expected (Digest): The stored ResultDigest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["check_digest"] = "check_digest"
    document: Identifier
    expected: Digest


class FitAndRebuild(BaseModel):
    """Fit the signal with `fit_spectrum` and rebuild the `ModelledResult` as ``result`` (api).

    Attributes:
        op (Literal['fit']): Discriminator.
        signal (Identifier): Name of the fitted signal in the code.
        model (dict[str, JsonValue]): The `FitModel` with its start values and bounds, as JSON.
        settings (dict[str, JsonValue]): The `FitSettings`, as JSON.
        operation (dict[str, JsonValue]): The stored result's `OperationRef`, as JSON.
        units (dict[str, str]): Unit per qualified parameter name.
        conditions (tuple[JsonValue, ...]): The stored result's conditions, as JSON.
        parent (ContentHash | None): The id the stored result names the signal by; None if it
            is the signal's content hash.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["fit"] = "fit"
    signal: Identifier
    model: dict[str, JsonValue]
    settings: dict[str, JsonValue]
    operation: dict[str, JsonValue]
    units: dict[str, str]
    conditions: tuple[JsonValue, ...]
    parent: ContentHash | None = None


class ReadTableInput(BaseModel):
    """Read one input file with NumPy and check the hash of its arrays (standalone).

    Attributes:
        op (Literal['read_table']): Discriminator.
        input (int): 1-based number of the input file.
        delimiter (str | None): The cell separator; None splits on white space.
        comment (str): Lines starting with it, after blanks, are skipped like blank lines.
        header_rows (int): Lines skipped after the leading comment and blank lines.
        axis (int): Column of the axis.
        value (int): Column of the values.
        arrays_sha256 (str): Hex sha256 of the little-endian float64 bytes of axis then values.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["read_table"] = "read_table"
    input: int = Field(ge=1)
    delimiter: str | None
    comment: str = Field(min_length=1)
    header_rows: int = Field(ge=0)
    axis: int = Field(ge=0)
    value: int = Field(ge=0)
    arrays_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class FreeValue(BaseModel):
    """A parameter the solver varies, by its index in the parameter vector.

    Attributes:
        source (Literal['free']): Discriminator.
        index (int): Index in the vector.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["free"] = "free"
    index: int = Field(ge=0)


class FixedValue(BaseModel):
    """A parameter held at its value.

    Attributes:
        source (Literal['fixed']): Discriminator.
        value (float): The value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["fixed"] = "fixed"
    value: float = Field(allow_inf_nan=False)


class TiedValue(BaseModel):
    """A parameter set from another by an offset or a ratio tie.

    Attributes:
        source (Literal['tied']): Discriminator.
        reads (int): Position, in the model's parameter order, of the parameter it reads.
        offset (float): Added to the value read; 0 for a ratio tie.
        factor (float): Multiplies the value read; 1 for an offset tie.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["tied"] = "tied"
    reads: int = Field(ge=0)
    offset: float = Field(allow_inf_nan=False)
    factor: float = Field(allow_inf_nan=False)


class SummedValue(BaseModel):
    """A parameter set from a weighted sum of others by a linear tie.

    Attributes:
        source (Literal['summed']): Discriminator.
        reads (tuple[Annotated[int, Field(ge=0)], ...]): Positions, in the model's parameter
            order, of the parameters it reads.
        factors (tuple[float, ...]): The multiplier of each, in the same order.
        offset (float): Added to the sum.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["summed"] = "summed"
    reads: tuple[Annotated[int, Field(ge=0)], ...] = Field(min_length=1)
    factors: tuple[float, ...] = Field(min_length=1)
    offset: float = Field(allow_inf_nan=False)


type ParameterValue = Annotated[
    FreeValue | FixedValue | TiedValue | SummedValue, Field(discriminator="source")
]
"""Where a parameter of the standalone model takes its value from."""


class Term(BaseModel):
    """One component of the standalone model.

    Attributes:
        kind (Identifier): The kernel kind; its reference is emitted once.
        values (tuple[int, ...]): Positions of its parameters in the model's parameter order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Identifier
    values: tuple[int, ...] = Field(min_length=1)


class SolveStandalone(BaseModel):
    """Define the references and the model, then fit with ``scipy.optimize.least_squares``.

    Attributes:
        op (Literal['solve']): Discriminator.
        references (tuple[ReferenceSpec, ...]): The line shapes the model uses, each once.
        names (tuple[str, ...]): Qualified parameter names, model order, as a constant.
        parameters (tuple[ParameterValue, ...]): Where each parameter takes its value from.
        terms (tuple[Term, ...]): The components, summed.
        start (tuple[float, ...]): Start values of the free parameters.
        lower (tuple[float | None, ...]): Lower bounds; None is unbounded.
        upper (tuple[float | None, ...]): Upper bounds; None is unbounded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["solve"] = "solve"
    references: tuple[ReferenceSpec, ...] = Field(min_length=1)
    names: tuple[str, ...] = Field(min_length=1)
    parameters: tuple[ParameterValue, ...] = Field(min_length=1)
    terms: tuple[Term, ...] = Field(min_length=1)
    start: tuple[float, ...] = Field(min_length=1)
    lower: tuple[float | None, ...]
    upper: tuple[float | None, ...]


class CheckStandalone(BaseModel):
    """Check the standalone fit against the stored result.

    (a) The residual sum of squares at the stored values matches the stored one to
    ``rss_rtol``; (b) every free parameter of the refit lies within ``sigma_fraction`` times
    its stored standard uncertainty of its stored value. A failed check exits with code 5.

    Attributes:
        op (Literal['check_standalone']): Discriminator.
        names (tuple[str, ...]): Qualified names of the free parameters, as a constant.
        stored (tuple[float, ...]): Stored values of the free parameters.
        sigma (tuple[float, ...]): Their stored standard uncertainties.
        rss (float): The stored residual sum of squares.
        rss_rtol (float): Relative tolerance of check (a).
        sigma_fraction (float): Fraction of a standard uncertainty of check (b).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal["check_standalone"] = "check_standalone"
    names: tuple[str, ...] = Field(min_length=1)
    stored: tuple[float, ...] = Field(min_length=1)
    sigma: tuple[float, ...] = Field(min_length=1)
    rss: float = Field(ge=0.0, allow_inf_nan=False)
    rss_rtol: float = Field(gt=0.0)
    sigma_fraction: float = Field(gt=0.0)


type Statement = Annotated[
    IsolateImports
    | FindRoot
    | CheckInputs
    | ReadColumnsInput
    | RunStep
    | CheckDigest
    | FitAndRebuild
    | ReadTableInput
    | SolveStandalone
    | CheckStandalone,
    Field(discriminator="op"),
]
"""One statement of a code cell."""


class MarkdownCell(BaseModel):
    """A markdown cell of fixed prose.

    Attributes:
        cell (Literal['markdown']): Discriminator.
        prose (Prose): Which fixed text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: Literal["markdown"] = "markdown"
    prose: Prose


class CodeCell(BaseModel):
    """A code cell.

    Attributes:
        cell (Literal['code']): Discriminator.
        statements (tuple[Statement, ...]): What it does, in order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: Literal["code"] = "code"
    statements: tuple[Statement, ...] = Field(min_length=1)


type CommentLine = Annotated[str, Field(pattern=r"^# [ -~]*$")]
"""A comment line of printable ASCII, without its line end."""


class LogCell(BaseModel):
    """A code cell that holds comment lines only: the annotation log of the project.

    The one place where text of a user stands in a comment. The pattern keeps it there: a line
    is ``# `` and printable ASCII, so it holds no line break and no character that hides text.

    Attributes:
        cell (Literal['log']): Discriminator.
        lines (tuple[CommentLine, ...]): The comment lines, without line ends.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: Literal["log"] = "log"
    lines: tuple[CommentLine, ...] = Field(min_length=1)


type Cell = Annotated[MarkdownCell | CodeCell | LogCell, Field(discriminator="cell")]
"""A cell of a Longhand file."""


class Program(BaseModel):
    """A whole Longhand file before it is rendered.

    Attributes:
        flavour (Flavour): ``api`` or ``standalone``.
        form (Form): Script or notebook.
        target (ContentHash): Content id of the exported target.
        cells (tuple[Cell, ...]): The cells in order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    flavour: Flavour
    form: Form
    target: ContentHash
    cells: tuple[Cell, ...] = Field(min_length=1)
