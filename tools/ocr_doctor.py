"""Check that the tesseract OCR program and its language data are installed.

The PDF table reader runs the tesseract program for image-only pages and never bundles it; without
it the OCR checks skip and prove nothing. This doctor makes a missing engine loud: it
prints the program path, the first version line, the language data folder and the languages, and
exits non-zero when the program, a call or a required language is missing.

Usage: ``python -m tools.ocr_doctor [--lang LANG ...]`` (default ``eng``).
Exit codes: 0 every check passed, 1 a missing program, a failed call or a missing language,
2 a usage error.
"""

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

PROGRAM: Final = "tesseract"
DESCRIPTION: Final = "Check that the tesseract OCR program and its language data are installed."
DEFAULT_LANGUAGES: Final = ("eng",)
TIMEOUT_SECONDS: Final = 60
_LANGUAGES: Final = TypeAdapter(tuple[str, ...] | None)
INSTALL_HINT: Final = (
    "macOS: brew install tesseract; Debian/Ubuntu: apt-get install tesseract-ocr tesseract-ocr-eng"
)

type Which = Callable[[str], str | None]
type Runner = Callable[[Sequence[str]], CallResult]


class CallResult(BaseModel):
    """Exit code and combined output of one tesseract call.

    Attributes:
        returncode (int): Exit code; -1 when the call could not be started or timed out.
        output (str): Standard output followed by standard error, decoded as UTF-8.
    """

    model_config = ConfigDict(frozen=True)

    returncode: int
    output: str


class OcrDoctorReport(BaseModel):
    """What the doctor found.

    Attributes:
        path (str | None): The program on PATH, None when it is missing.
        version (str | None): The first line of ``tesseract --version``.
        data_dir (str | None): The language data folder ``--list-langs`` names.
        languages (tuple[str, ...]): The installed languages, in tesseract's order.
        problems (tuple[str, ...]): One sentence per failed check; empty when all passed.
    """

    model_config = ConfigDict(frozen=True)

    path: str | None
    version: str | None
    data_dir: str | None
    languages: tuple[str, ...]
    problems: tuple[str, ...]


def run_tesseract(argv: Sequence[str]) -> CallResult:
    """Run one tesseract call with a timeout and capture its output.

    Args:
        argv (Sequence[str]): The program path and its arguments.

    Returns:
        CallResult: The exit code and output; returncode -1 when the call could not be
            started or did not end within `TIMEOUT_SECONDS`.
    """
    try:
        done = subprocess.run(  # noqa: S603  # resolved program path and fixed flags, no shell
            list(argv), capture_output=True, check=False, timeout=TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return CallResult(returncode=-1, output=str(error))
    text = (done.stdout + done.stderr).decode("utf-8", errors="replace")
    return CallResult(returncode=done.returncode, output=text)


def parse_languages(output: str) -> tuple[str | None, tuple[str, ...]]:
    """Read the data folder and the languages from ``tesseract --list-langs`` output.

    Args:
        output (str): The output, a header line ``List of available languages in "DIR" (N):``
            followed by one language per line.

    Returns:
        tuple[str | None, tuple[str, ...]]: The data folder (None without a quoted folder in
            the header) and the languages.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    header = next((line for line in lines if line.startswith("List of available languages")), None)
    if header is None:
        return None, tuple(lines)
    _, opening, rest = header.partition('"')
    data_dir, closing, _ = rest.partition('"')
    after = lines[lines.index(header) + 1 :]
    return (data_dir if opening and closing else None), tuple(after)


def diagnose(
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    which: Which = shutil.which,
    run: Runner = run_tesseract,
) -> OcrDoctorReport:
    """Check the program, its version, its language data and the required languages.

    Args:
        languages (Sequence[str]): Languages that must be installed.
        which (Which): Looks a program up on PATH, `shutil.which` by default.
        run (Runner): Runs one tesseract call, `run_tesseract` by default.

    Returns:
        OcrDoctorReport: The findings; ``problems`` is empty only when every check passed.
    """
    path = which(PROGRAM)
    if path is None:
        problem = f"{PROGRAM} is not on PATH: install it ({INSTALL_HINT})"
        return OcrDoctorReport(
            path=None, version=None, data_dir=None, languages=(), problems=(problem,)
        )
    problems: list[str] = []
    version_call = run([path, "--version"])
    version_lines = version_call.output.strip().splitlines()
    version = version_lines[0].strip() if version_call.returncode == 0 and version_lines else None
    if version_call.returncode != 0:
        problems.append(f"{PROGRAM} --version failed with exit code {version_call.returncode}")
    elif version is None:
        problems.append(f"{PROGRAM} --version printed nothing")
    langs_call = run([path, "--list-langs"])
    data_dir: str | None = None
    found: tuple[str, ...] = ()
    if langs_call.returncode == 0:
        data_dir, found = parse_languages(langs_call.output)
    else:
        problems.append(f"{PROGRAM} --list-langs failed with exit code {langs_call.returncode}")
    problems.extend(
        f"language data '{language}' is not installed"
        for language in languages
        if language not in found
    )
    return OcrDoctorReport(
        path=path, version=version, data_dir=data_dir, languages=found, problems=tuple(problems)
    )


def render(report: OcrDoctorReport) -> str:
    """Write the findings as ``key: value`` lines, one ``problem:`` line per failed check.

    Args:
        report (OcrDoctorReport): The findings.

    Returns:
        str: The lines, ending with a newline.
    """
    lines = [
        f"program: {report.path or 'missing'}",
        f"version: {report.version or 'unknown'}",
        f"data: {report.data_dir or 'unknown'}",
        f"languages: {', '.join(report.languages) or 'none'}",
        *(f"problem: {problem}" for problem in report.problems),
        f"verdict: {'ok' if not report.problems else 'FAILED'}",
    ]
    return "\n".join(lines) + "\n"


def main(
    argv: Sequence[str] | None = None,
    which: Which = shutil.which,
    run: Runner = run_tesseract,
) -> int:
    """Run the doctor and print its findings.

    Args:
        argv (Sequence[str] | None): Command-line arguments; None reads ``sys.argv``.
        which (Which): Looks a program up on PATH, passed to `diagnose`.
        run (Runner): Runs one tesseract call, passed to `diagnose`.

    Returns:
        int: 0 when every check passed, 1 otherwise (argparse exits 2 on a usage error).
    """
    parser = argparse.ArgumentParser(prog="ocr-doctor", description=DESCRIPTION)
    parser.add_argument(
        "--lang",
        action="append",
        dest="languages",
        metavar="LANG",
        help="a language that must be installed; repeatable (default: eng)",
    )
    args = parser.parse_args(argv)
    chosen = _LANGUAGES.validate_python(args.languages)
    report = diagnose(DEFAULT_LANGUAGES if chosen is None else chosen, which=which, run=run)
    sys.stdout.write(render(report))
    return 1 if report.problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
