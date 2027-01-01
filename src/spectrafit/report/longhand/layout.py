"""The layout of a Longhand file: jupytext percent script or nbformat 4.4 notebook.

`render_program` emits every code cell of a `Program` (`spectrafit.report.longhand.emit`) and
joins the cells. A script is the jupytext percent format, written without jupytext:
a code cell starts with the line ``# %%``, a markdown cell with ``# %% [markdown]`` and holds
its prose as comment lines. A notebook is nbformat 4.4 JSON written through the Pydantic
models below, without nbformat; each code cell carries the target id in its
metadata, by which the notebook finds its own file.

The markers and the prose are constants of this module: no user text is ever in a
markdown cell, and in a comment only as a line of a `LogCell`, which holds the annotation log
as printable ASCII and is a code cell of comments in both forms. The fixed text is
ASCII; a notebook is written ASCII-escaped, a script keeps the user text of its string constants
as UTF-8.
"""

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.report.longhand.emit import NOTEBOOK_MARK, emit_cell, render
from spectrafit.report.longhand.ir import CodeCell, LogCell, MarkdownCell, Program, Prose

CODE_MARKER: Final[str] = "# %%"
"""The line that starts a code cell of a percent script."""

MARKDOWN_MARKER: Final[str] = "# %% [markdown]"
"""The line that starts a markdown cell of a percent script."""

PROSE: Final[Mapping[Prose, tuple[str, ...]]] = MappingProxyType(
    {
        Prose.TITLE: (
            "# Longhand export of a SpectraFit result",
            "",
            "A linear script that runs top to bottom without user input: run it with",
            "`python -I <file>`, or run all cells of the notebook from any folder of its",
            "project. It exits with 0 only if it reproduces the stored result. For a",
            "reactive notebook, marimo is the recommended tool.",
        ),
        Prose.INPUTS: (
            "## Input files",
            "",
            "Every input file is named relative to the project root inside the project and",
            "by its absolute path outside it. Its sha256 is checked before any file is read.",
        ),
        Prose.READ: (
            "## Read",
            "",
            "Each file is read with the options it was read with, and the result is checked",
            "against the content id it had.",
        ),
        Prose.STEPS: (
            "## Preparation",
            "",
            "The preparation steps run in their recorded order; each output is checked.",
        ),
        Prose.FIT: (
            "## Fit",
            "",
            "The model is fitted from its start values with the recorded solver settings.",
        ),
        Prose.CHECK: (
            "## Check",
            "",
            "The result is compared with the stored one.",
        ),
    }
)
"""The fixed text of every markdown cell, one entry per line."""


class NotebookMarkdownCell(BaseModel):
    """A markdown cell of a notebook (nbformat 4.4).

    Attributes:
        cell_type (Literal['markdown']): Discriminator.
        metadata (dict[str, str]): Cell metadata; empty.
        source (tuple[str, ...]): The lines, each but the last with its newline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell_type: Literal["markdown"] = "markdown"
    metadata: dict[str, str] = Field(default_factory=dict)
    source: tuple[str, ...]


class NotebookCodeCell(BaseModel):
    """A code cell of a notebook (nbformat 4.4), never run, so without outputs.

    Attributes:
        cell_type (Literal['code']): Discriminator.
        metadata (dict[str, str]): The target id under `NOTEBOOK_MARK`.
        source (tuple[str, ...]): The lines, each but the last with its newline.
        execution_count (None): Not run.
        outputs (tuple[str, ...]): No outputs.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell_type: Literal["code"] = "code"
    metadata: dict[str, str]
    source: tuple[str, ...]
    execution_count: None = None
    outputs: tuple[str, ...] = ()


class NotebookDocument(BaseModel):
    """A notebook document (nbformat 4.4).

    Attributes:
        cells (tuple[NotebookMarkdownCell | NotebookCodeCell, ...]): The cells in order.
        metadata (dict[str, str]): Notebook metadata; empty.
        nbformat (Literal[4]): Major version.
        nbformat_minor (Literal[4]): Minor version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cells: tuple[NotebookMarkdownCell | NotebookCodeCell, ...]
    metadata: dict[str, str] = Field(default_factory=dict)
    nbformat: Literal[4] = 4
    nbformat_minor: Literal[4] = 4


def _source_lines(text: str) -> tuple[str, ...]:
    """Split a cell text into notebook source lines.

    Args:
        text (str): The text, ending in a newline.

    Returns:
        tuple[str, ...]: The lines, each but the last with its newline.
    """
    lines = text.rstrip("\n").split("\n")
    return (*(line + "\n" for line in lines[:-1]), lines[-1])


def code_texts(program: Program) -> tuple[str, ...]:
    """Emit and render every code cell of a program, in order.

    Args:
        program (Program): The program.

    Returns:
        tuple[str, ...]: The source of each code cell.
    """
    ids: dict[str, str] = {}
    return tuple(
        render(emit_cell(cell, form=program.form, target=program.target, ids=ids))
        for cell in program.cells
        if isinstance(cell, CodeCell)
    )


def _script(program: Program) -> str:
    """Join the cells of a program as a jupytext percent script.

    Args:
        program (Program): The program.

    Returns:
        str: The script.
    """
    codes = iter(code_texts(program))
    blocks: list[str] = []
    for cell in program.cells:
        match cell:
            case MarkdownCell():
                lines = (("# " + line).rstrip() for line in PROSE[cell.prose])
                blocks.append("\n".join((MARKDOWN_MARKER, *lines)) + "\n")
            case CodeCell():
                blocks.append(CODE_MARKER + "\n" + next(codes))
            case LogCell():
                blocks.append("\n".join((CODE_MARKER, *cell.lines)) + "\n")
            case _:
                assert_never(cell)
    return "\n".join(blocks)


def _notebook_code(program: Program, text: str) -> NotebookCodeCell:
    """Make a code cell of a notebook, with the mark the notebook finds its own file by.

    Args:
        program (Program): The program.
        text (str): The cell's text.

    Returns:
        NotebookCodeCell: The cell.
    """
    return NotebookCodeCell(metadata={NOTEBOOK_MARK: program.target}, source=_source_lines(text))


def _notebook(program: Program) -> str:
    """Write the cells of a program as nbformat 4.4 JSON.

    Args:
        program (Program): The program.

    Returns:
        str: The notebook, pure ASCII, ending in a newline.
    """
    codes = iter(code_texts(program))
    cells: list[NotebookMarkdownCell | NotebookCodeCell] = []
    for cell in program.cells:
        match cell:
            case MarkdownCell():
                text = "\n".join(PROSE[cell.prose]) + "\n"
                cells.append(NotebookMarkdownCell(source=_source_lines(text)))
            case CodeCell():
                cells.append(_notebook_code(program, next(codes)))
            case LogCell():
                cells.append(_notebook_code(program, "\n".join(cell.lines)))
            case _:
                assert_never(cell)
    document = NotebookDocument(cells=tuple(cells))
    return json.dumps(json.loads(document.model_dump_json()), indent=1, ensure_ascii=True) + "\n"


def render_program(program: Program) -> str:
    """Render a program in its form.

    Args:
        program (Program): The program.

    Returns:
        str: The script or the notebook JSON.
    """
    match program.form:
        case "script":
            return _script(program)
        case "notebook":
            return _notebook(program)
        case _:
            assert_never(program.form)
