"""Hold the types of the names 2.1.0b1 fixes to `pyright --verifytypes`.

`pyright --verifytypes spectrafit --ignoreexternal` reads the package as a user's type checker does
and reports every public symbol. This tool judges two groups of names alone: the
functions in ``__all__`` of `spectrafit` and the names in ``__all__`` of `spectrafit.modules`, both
read from the package that pyright analysed. pyright's own exit code cannot be the gate: it is 1
while any of the 15,000 public symbols is not known.

pyright gives a symbol one of four states, and only ``known`` passes. ``unknown`` and ``partially
unknown`` mean that an annotation is missing, here or in a type the symbol uses. ``ambiguous`` means
that a type is inferred where the checkers could differ; pyright's message calls that "partially
unknown" too. A model makes every name that uses it ambiguous unless its ``model_config`` is
annotated with ``ClassVar[ConfigDict]``.

pyright runs from the locked environment and loads nothing: the wheel of ``pyright`` holds the
checker, ``nodejs-wheel-binaries`` (its ``nodejs`` extra) the Node program. `environment` drops the
``PYRIGHT_PYTHON_*`` variables that would make it fetch another version, and turns off its question
to PyPI for a newer one.

Usage: `python -m tools.check_public_types [--python PATH]`; ``--python`` names the interpreter of
the environment with the package, by default the running one. Exit codes: 0 every name is known, 1 a
name is not or pyright did not report it, 2 pyright gave no report.
"""

import argparse
import ast
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

PACKAGE: Final = "spectrafit"


class Diagnostic(BaseModel):
    """One message of pyright about a symbol.

    Attributes:
        message (str): The text; the first line names the cause.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    message: str


class Symbol(BaseModel):
    """One public symbol of the report.

    Attributes:
        name (str): The full name, for example ``spectrafit.fit``.
        known (bool): Whether the type is known in full.
        ambiguous (bool): Whether the type is known but inferred where checkers could differ.
        diagnostics (tuple[Diagnostic, ...]): The messages about it.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    known: bool = Field(alias="isTypeKnown")
    ambiguous: bool = Field(alias="isTypeAmbiguous")
    diagnostics: tuple[Diagnostic, ...] = ()


class Completeness(BaseModel):
    """The part of the report about the package.

    Attributes:
        root (str): The folder of the package; empty if pyright did not find it.
        symbols (tuple[Symbol, ...]): Every public symbol.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    root: str = Field(alias="packageRootDirectory")
    symbols: tuple[Symbol, ...]


class TypeReport(BaseModel):
    """The JSON document of `pyright --verifytypes`.

    Attributes:
        general (tuple[Diagnostic, ...]): What kept pyright from reading the package.
        completeness (Completeness): The package.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    general: tuple[Diagnostic, ...] = Field(default=(), alias="generalDiagnostics")
    completeness: Completeness = Field(alias="typeCompleteness")


def environment(python: Path, environ: Mapping[str, str]) -> dict[str, str]:
    """Build the environment in which pyright uses the locked files only.

    Args:
        python (Path): The interpreter whose packages pyright reads; it takes the first ``python``
            on PATH, so the folder of this one goes to the front.
        environ (Mapping[str, str]): The environment to start from.

    Returns:
        dict[str, str]: The environment.
    """
    kept = {name: value for name, value in environ.items() if "PYRIGHT_PYTHON_" not in name}
    path = os.pathsep.join([str(python.parent), environ.get("PATH", "")])
    return {**kept, "PATH": path, "PYRIGHT_PYTHON_IGNORE_WARNINGS": "1"}


def run_pyright(
    arguments: Sequence[str], python: Path, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the locked pyright.

    Args:
        arguments (Sequence[str]): Its arguments.
        python (Path): The interpreter whose packages it reads.
        cwd (Path | None): The working directory; None keeps the current one.

    Returns:
        subprocess.CompletedProcess[str]: The finished process.
    """
    return subprocess.run(  # noqa: S603  # this interpreter, no shell
        [sys.executable, "-m", "pyright", *arguments],
        cwd=cwd,
        env=environment(python, os.environ),
        capture_output=True,
        text=True,
        check=False,
    )


def exported(source: str) -> tuple[str, ...]:
    """Read ``__all__`` of a module without importing it.

    Args:
        source (str): The text of the module.

    Returns:
        tuple[str, ...]: Its names without the dunder ones (`spectrafit.__version__` is no function,
        and pyright takes its type as given); empty without a literal ``__all__``.
    """
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
            names: list[str] = [str(name) for name in ast.literal_eval(node.value)]
            return tuple(name for name in names if not name.startswith("__"))
    return ()


def fixed_names(root: Path) -> tuple[str, ...]:
    """List the names 2.1.0b1 fixes.

    Args:
        root (Path): The folder of the package.

    Returns:
        tuple[str, ...]: The full names, in the order of the two ``__all__``.
    """
    return tuple(
        f"{module}.{name}"
        for module, path in (
            (PACKAGE, root / "__init__.py"),
            (f"{PACKAGE}.modules", root / "modules" / "__init__.py"),
        )
        for name in exported(path.read_text(encoding="utf-8"))
    )


def problem(symbol: Symbol | None) -> str | None:
    """Say why a fixed name fails.

    Args:
        symbol (Symbol | None): What pyright reports about it; None if it reports nothing.

    Returns:
        str | None: The state and the first line of each message; None if the name passes.
    """
    if symbol is None:
        return "not in pyright's report"
    if symbol.known:
        return None
    causes = [diagnostic.message.split("\n")[0] for diagnostic in symbol.diagnostics]
    state = "ambiguous" if symbol.ambiguous else "unknown or partially unknown"
    return "; ".join([state, *causes])


def judge(report: TypeReport, names: Sequence[str]) -> tuple[str, ...]:
    """Judge every fixed name.

    Args:
        report (TypeReport): The report of pyright.
        names (Sequence[str]): The fixed names.

    Returns:
        tuple[str, ...]: ``<name>: <why>`` for each name that fails.
    """
    by_name = {symbol.name: symbol for symbol in report.completeness.symbols}
    found = ((name, problem(by_name.get(name))) for name in names)
    return tuple(f"{name}: {why}" for name, why in found if why is not None)


def main(argv: Sequence[str] | None = None) -> int:
    """Run pyright and print every fixed name whose type is not known.

    Args:
        argv (Sequence[str] | None): Arguments without the program name; None reads the real ones.

    Returns:
        int: 0 if every name passes, 1 if one fails, 2 if pyright gave no report of the package.
    """
    parser = argparse.ArgumentParser(prog="check_public_types")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    arguments = ["--verifytypes", PACKAGE, "--ignoreexternal", "--outputjson"]
    done = run_pyright(arguments, parser.parse_args(argv).python)
    try:
        report = TypeReport.model_validate_json(done.stdout)
    except ValidationError:
        print(f"pyright gave no report (exit {done.returncode}): {done.stderr}", file=sys.stderr)
        return 2
    if not report.completeness.root:
        reasons = "; ".join(diagnostic.message for diagnostic in report.general)
        print(f"pyright did not read {PACKAGE}: {reasons}", file=sys.stderr)
        return 2
    names = fixed_names(Path(report.completeness.root))
    problems = judge(report, names)
    for line in problems:
        print(line)
    print(f"{len(names)} fixed names: {len(names) - len(problems)} known, {len(problems)} failed")
    return 1 if problems or not names else 0


if __name__ == "__main__":
    raise SystemExit(main())
