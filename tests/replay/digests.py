"""The stored answers of the replay suite, one digest per case and platform class.

A replay in two processes of one machine says nothing about a second runner. So the digest of
every case's answer is committed for the platform class that made it, and a runner of the same
class must reach the same ones. The digest is the ResultDigest of the storable result with fixed
parents, so it changes with a number of the fit, not with the schema of the request.

The ``large`` cases have no stored answer: each one takes about half a minute, so the replays in
fresh processes alone compare them. No answer depends on the number of BLAS threads (measured at 1,
3 and 16 for the other cases).

Write them with ``uv run --locked python -m tests.replay.digests``: on a new class after a green
``poe replay``, and after a bump of `NUMERICS_EPOCH`, which drops the classes of the old epoch.
"""

import sys
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field
from tests.replay.cases import ReplayCase, all_cases, build_request

from spectrafit.fitting import fit_spectrum, modelled_result
from spectrafit.fitting.types import FitResult
from spectrafit.project import OperationRef, hashing
from spectrafit.project.identities import result_digest
from spectrafit.project.platform import platform_class, same_class

DIGESTS_PATH: Final = Path(__file__).resolve().parents[1] / "golden" / "replay" / "digests.json"
_FIXED: Final = "sha256:" + "0" * 64


def stable_cases() -> tuple[ReplayCase, ...]:
    """Name the cases with a stored answer.

    Returns:
        tuple[ReplayCase, ...]: Every case that is not ``large``, in suite order.
    """
    return tuple(case for case in all_cases() if case.family != "large")


class ReplayDigests(BaseModel):
    """The answers of every platform class that wrote them.

    Attributes:
        numerics_epoch (int): `NUMERICS_EPOCH` they were taken at.
        classes (dict[str, dict[str, str]]): Platform class key to case name to digest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerics_epoch: int = Field(ge=1)
    classes: dict[str, dict[str, str]]


def answer_digest(result: FitResult) -> str:
    """Hash the answer of a fit: parameters, covariance, uncertainty and the solver settings.

    Args:
        result (FitResult): The fit.

    Returns:
        str: The ResultDigest of its storable result with fixed parents and operation.
    """
    stored = modelled_result(
        result,
        parents=(_FIXED,),
        operation=OperationRef(name="fit_spectrum", digest=_FIXED),
        parent_conditions=((),),
    )
    return result_digest(stored)


def answer_of(case: ReplayCase) -> str:
    """Fit a case here and hash its answer.

    Args:
        case (ReplayCase): The case.

    Returns:
        str: Its `answer_digest`.
    """
    return answer_digest(fit_spectrum(build_request(case)))


def load_digests(path: Path = DIGESTS_PATH) -> ReplayDigests:
    """Read the stored digests.

    Args:
        path (Path): The file.

    Returns:
        ReplayDigests: What it holds.
    """
    return ReplayDigests.model_validate_json(path.read_bytes())


def stored_answers(
    digests: ReplayDigests, platform_class_here: str, epoch: int
) -> dict[str, str] | None:
    """Give the answers a runner must reach.

    Args:
        digests (ReplayDigests): The stored digests.
        platform_class_here (str): The class of the runner.
        epoch (int): Its `NUMERICS_EPOCH`.

    Returns:
        dict[str, str] | None: Case name to digest; None when no runner of this class wrote any.

    Raises:
        ValueError: The digests are of another epoch, so they say nothing about this one.
    """
    if digests.numerics_epoch != epoch:
        message = (
            f"the replay digests are at numerics_epoch {digests.numerics_epoch}, not {epoch}: "
            "write them with uv run --locked python -m tests.replay.digests"
        )
        raise ValueError(message)
    matching = (c for key, c in digests.classes.items() if same_class(key, platform_class_here))
    return next(matching, None)


def with_answers(
    digests: ReplayDigests | None, answers: dict[str, str], platform_class_here: str, epoch: int
) -> ReplayDigests:
    """Add the answers of one class.

    Args:
        digests (ReplayDigests | None): The stored digests; None when there are none yet.
        answers (dict[str, str]): Case name to digest.
        platform_class_here (str): The class that made them.
        epoch (int): Its `NUMERICS_EPOCH`.

    Returns:
        ReplayDigests: The answers of this class, and those of the others at the same epoch.
    """
    kept = digests.classes if digests is not None and digests.numerics_epoch == epoch else {}
    others = {key: c for key, c in kept.items() if not same_class(key, platform_class_here)}
    classes = dict(sorted({**others, platform_class_here: answers}.items()))
    return ReplayDigests(numerics_epoch=epoch, classes=classes)


def main() -> None:
    """Fit the stable cases and write their digests for the class of this machine."""
    stored = load_digests() if DIGESTS_PATH.exists() else None
    answers = {case.name: answer_of(case) for case in stable_cases()}
    here = platform_class()
    renewed = with_answers(stored, answers, here, hashing.NUMERICS_EPOCH)
    DIGESTS_PATH.parent.mkdir(exist_ok=True)
    DIGESTS_PATH.write_text(renewed.model_dump_json(indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"{DIGESTS_PATH.name}: {len(answers)} cases of {here}\n")


if __name__ == "__main__":
    main()
