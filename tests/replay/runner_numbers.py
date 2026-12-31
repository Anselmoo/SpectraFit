"""Bring the exact numbers of a runner back and store them for its platform class.

A platform class can be written only on a machine of that class. So on each runner
``tests/test_runner_numbers.py`` writes a `RunnerNumbers` to its JUnit report or its log: the golden
numerics set, the fit summaries and the answers of the replay suite, every float as ``float.hex``.

``uv run --locked python -m tests.replay.runner_numbers FILE...`` reads those records from JUnit
files (``*.xml``) or logs. It writes a class to ``tests/golden/numerics/prep.json``,
``prep-fits.json`` and ``tests/golden/replay/digests.json`` only if every runner of that class gave
the same bits, and says how many runners agreed: two or more show equal bits within a class, and the
numbers of a second class allow a comparison across classes. It never changes a stored number, and
it refuses numbers of another `NUMERICS_EPOCH` or of another spectrafit-core build than the golden
names.

Exit codes: 0 the classes are stored; 1 a record is refused, and then nothing is written.
"""

import html
import os
import re
import sys
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field
from tests.replay.digests import (
    ReplayDigests,
    answer_of,
    load_digests,
    stable_cases,
    stored_answers,
    with_answers,
)

from spectrafit.project import hashing
from spectrafit.project.platform import platform_class, same_class
from tools import numerics_golden as ng

GOLDEN: Final = Path(__file__).resolve().parents[1] / "golden"
"""The folder of the committed goldens."""

LABEL: Final = "spectrafit-runner-numbers"
"""The name of the property of the test in the JUnit, and the first word of the log line."""

PARTS: Final = ("results", "fits", "answers")
"""What two runners of one class must agree on bit for bit."""

_PROPERTY: Final = re.compile(rf'<property name="{LABEL}" value="([^"]*)"')


class RunnerNumbers(BaseModel):
    """What one runner computed.

    Attributes:
        runner (str): Its name: ``RUNNER_NAME`` of a GitHub runner, else ``unnamed``. Runners
            without a name count as one.
        platform_class (str): Its platform class key.
        numerics_epoch (int): Its `NUMERICS_EPOCH`.
        core (ng.CoreBuild): Its spectrafit-core build.
        results (dict[str, ng.CaseResult]): The golden numerics set by case name.
        fits (dict[str, ng.FitSummary]): The fit summaries by case name.
        answers (dict[str, str]): The answer digests of the replay suite by case name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    runner: str = Field(min_length=1)
    platform_class: str = Field(min_length=1)
    numerics_epoch: int = Field(ge=1)
    core: ng.CoreBuild
    results: dict[str, ng.CaseResult]
    fits: dict[str, ng.FitSummary]
    answers: dict[str, str]


class Stored(BaseModel):
    """The committed numbers of every class.

    Attributes:
        numerics (ng.NumericsGolden): The golden numerics set.
        fits (ng.FitGolden): The fit summaries.
        answers (ReplayDigests): The answers of the replay suite.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerics: ng.NumericsGolden
    fits: ng.FitGolden
    answers: ReplayDigests


class RefusedError(ValueError):
    """A record cannot be stored; the message says why."""


def measure() -> RunnerNumbers:
    """Compute every number here.

    Returns:
        RunnerNumbers: The numbers of this machine.
    """
    return RunnerNumbers(
        runner=os.environ.get("RUNNER_NAME") or "unnamed",
        platform_class=platform_class(),
        numerics_epoch=hashing.NUMERICS_EPOCH,
        core=ng.installed_core(),
        results=ng.compute_results(),
        fits=ng.compute_fits(),
        answers={case.name: answer_of(case) for case in stable_cases()},
    )


def log_line(numbers: RunnerNumbers) -> str:
    """Write a record as one line of a log.

    Args:
        numbers (RunnerNumbers): The record.

    Returns:
        str: `LABEL`, a space and the record as JSON.
    """
    return f"{LABEL} {numbers.model_dump_json()}"


def read_records(path: Path) -> list[RunnerNumbers]:
    """Read every record of a JUnit file or a log.

    Args:
        path (Path): The file; a JUnit ends in ``.xml``.

    Returns:
        list[RunnerNumbers]: The records in file order.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".xml":
        texts = [html.unescape(value) for value in _PROPERTY.findall(text)]
    else:
        start = f"{LABEL} "
        lines = text.splitlines()
        texts = [line.removeprefix(start) for line in lines if line.startswith(start)]
    return [RunnerNumbers.model_validate_json(one) for one in texts]


def paths(folder: Path) -> tuple[Path, Path, Path]:
    """Name the three files of a golden folder.

    Args:
        folder (Path): The folder, `GOLDEN` or a copy.

    Returns:
        tuple[Path, Path, Path]: The numerics set, the fit summaries and the replay answers.
    """
    numerics = folder / "numerics" / "prep.json"
    return numerics, ng.fits_path(numerics), folder / "replay" / "digests.json"


def load_stored(folder: Path) -> Stored:
    """Read the committed numbers.

    Args:
        folder (Path): The golden folder.

    Returns:
        Stored: What its three files hold.
    """
    numerics, fits, answers = paths(folder)
    return Stored(
        numerics=ng.NumericsGolden.model_validate_json(numerics.read_bytes()),
        fits=ng.FitGolden.model_validate_json(fits.read_bytes()),
        answers=load_digests(answers),
    )


def is_stored(numbers: RunnerNumbers, stored: Stored) -> bool:
    """Tell whether all three files hold numbers of a runner's class.

    Args:
        numbers (RunnerNumbers): The numbers of the runner.
        stored (Stored): The committed numbers.

    Returns:
        bool: True if each of them has the class.
    """
    held = (stored.numerics.classes, stored.fits.classes, stored.answers.classes)
    return all(any(same_class(key, numbers.platform_class) for key in keys) for keys in held)


def findings(numbers: RunnerNumbers, stored: Stored) -> list[str]:
    """Hold the numbers of a runner to the committed ones.

    Args:
        numbers (RunnerNumbers): The numbers of the runner.
        stored (Stored): The committed numbers.

    Returns:
        list[str]: What differs: any bit within the class; across classes what
            `tools.numerics_golden` finds out of tolerance. The replay answers are digests, so
            they are compared within the class only.
    """
    epoch, here = numbers.numerics_epoch, numbers.platform_class
    found = ng.check(numbers.results, stored.numerics, epoch, here)
    found += ng.check_fits(numbers.fits, stored.fits, epoch, here)
    answers = stored_answers(stored.answers, here, epoch)
    differs = answers is not None and answers != numbers.answers
    return [ng.render(one) for one in found] + ["the replay answers differ"] * differs


def _agreeing(records: Sequence[RunnerNumbers]) -> RunnerNumbers:
    """Take the numbers that every runner of one class gave.

    Args:
        records (Sequence[RunnerNumbers]): The records of the class.

    Returns:
        RunnerNumbers: The first record.

    Raises:
        RefusedError: Two runners differ.
    """
    first = records[0]
    for other in records[1:]:
        parts = [part for part in PARTS if getattr(other, part) != getattr(first, part)]
        if parts:
            what = f"{other.runner} differs from {first.runner} in {', '.join(parts)}"
            message = f"{first.platform_class}: {what}"
            raise RefusedError(message)
    return first


def with_runner(stored: Stored, numbers: RunnerNumbers) -> Stored:
    """Add the numbers of a runner to the committed ones.

    Args:
        stored (Stored): The committed numbers.
        numbers (RunnerNumbers): The numbers of the runner.

    Returns:
        Stored: Every stored class and the class of the runner.

    Raises:
        RefusedError: The numbers are of another epoch or core build, or do not match.
    """
    epoch, here = numbers.numerics_epoch, numbers.platform_class
    if not epoch == stored.numerics.numerics_epoch == hashing.NUMERICS_EPOCH:
        message = f"{here}: numerics_epoch {epoch}, not {stored.numerics.numerics_epoch}"
        raise RefusedError(message)
    if numbers.core != stored.numerics.core:
        message = f"{here}: made with spectrafit-core {numbers.core.version}, not the golden's"
        raise RefusedError(message)
    found = findings(numbers, stored)
    if found:
        message = f"{here}: {'; '.join(found)}"
        raise RefusedError(message)
    return Stored(
        numerics=ng.renew(numbers.results, stored.numerics, epoch, here),
        fits=ng.renew_fits(numbers.fits, stored.fits, epoch, here),
        answers=with_answers(stored.answers, numbers.answers, here, epoch),
    )


def store(stored: Stored, folder: Path) -> None:
    """Write the three files in the layout their own tools write.

    Args:
        stored (Stored): The numbers.
        folder (Path): The golden folder.
    """
    numerics, fits, answers = paths(folder)
    numerics.write_bytes(ng.dump_golden(stored.numerics))
    fits.write_bytes(ng.dump_golden(stored.fits))
    answers.write_text(stored.answers.model_dump_json(indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str], folder: Path = GOLDEN) -> int:
    """Store the classes of the given files.

    Args:
        argv (Sequence[str]): The JUnit files and logs.
        folder (Path): The golden folder.

    Returns:
        int: 0 if every class was stored; 1 if one was refused or there was none.
    """
    records = [record for name in argv for record in read_records(Path(name))]
    if not records:
        sys.stdout.write("no numbers of a runner in the given files\n")
        return 1
    stored = load_stored(folder)
    try:
        by_class = sorted(records, key=lambda record: record.platform_class)
        for here, group in groupby(by_class, key=lambda record: record.platform_class):
            same = tuple(group)
            stored = with_runner(stored, _agreeing(same))
            runners = len({record.runner for record in same})
            agree = "1 runner agrees" if runners == 1 else f"{runners} runners agree"
            sys.stdout.write(f"{agree} on {here}\n")
    except RefusedError as error:
        sys.stdout.write(f"refused, nothing written: {error}\n")
        return 1
    store(stored, folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
