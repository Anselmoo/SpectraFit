"""Hold the golden numerics of a branch to those of its merge base.

`tools.numerics_golden.renew` refuses to change or remove a stored case at an unchanged
`NUMERICS_EPOCH`, but it only compares against the working-tree golden. A branch can delete a
stored case by hand and run ``poe golden-renew``: the case is added again with new values at
the same epoch, `check` passes, and nothing compares the branch's golden with the target
branch's. This gate closes that hole by comparing the head golden with the base golden.

Rules, in this order:

1. The base file does not exist: pass, there is nothing to hold the head to.
2. The head file does not exist: fail closed.
3. Head epoch above base epoch: pass if a held case of the base changed or went away, else fail:
   a bump orphans every stored digest, so it needs a number that moved, and an
   added case is none. `renew` writes the current class only after a bump, so a class the
   base holds and the head lacks says nothing; `tools.numerics_golden.moved_a_held_case` compares
   the classes both hold bit for bit, or across classes if they share none. A base in an older
   format cannot be compared: it is held to its integer ``numerics_epoch`` alone and passes if
   that is below the head's. At an unchanged epoch a golden format change must leave
   older goldens valid (new fields optional), so a base that does not validate and is not below
   the head epoch fails, and a base without a readable epoch fails closed.
4. Head epoch below base epoch: fail, an epoch never goes back.
5. Equal epoch: every case of every platform class of the base must be in the head and equal to
   it by canonical JSON (sorted keys, no whitespace). A class the base holds under a key of an
   older layout may stand under its new key (`same_class`). A missing class, a missing case or a
   changed case is a finding naming class and case. New classes and new cases are allowed.

The gate has no baseline of tolerated cases. A bump of `NUMERICS_EPOCH` that rests on one
changed held case frees every stored case to change (rule 3).

Usage: ``python -m tools.check_golden_base --base PATH --head PATH``. Exit codes: 0 pass, 1 a
finding, an unreadable or invalid golden, or a missing head file, 2 a usage error.
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.project.platform import same_class
from tools.numerics_golden import (
    CaseResult,
    Finding,
    NumericsGolden,
    load_golden,
    moved_a_held_case,
    render,
)

USAGE: Final = "usage: python -m tools.check_golden_base --base PATH --head PATH"
"""The usage line `main` prints on a wrong argument."""


class _BaseEpoch(BaseModel):
    """The only thing read of a base golden that does not validate: its epoch.

    Attributes:
        numerics_epoch (int): `NUMERICS_EPOCH` the base golden was renewed at; a strict integer
            of at least 1, so a string, a float, a bool or a missing key is unreadable.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    numerics_epoch: int = Field(ge=1, strict=True)


def _load_base(path: Path) -> NumericsGolden | _BaseEpoch | None:
    """Read the base golden, falling back to its epoch alone when its format is older.

    Args:
        path (Path): The base golden file.

    Returns:
        NumericsGolden | _BaseEpoch | None: The golden; its epoch alone when it does not
            validate against the current model; None when the file does not exist. A file
            with no readable epoch lets pydantic's ``ValidationError`` through.
    """
    try:
        return load_golden(path)
    except ValidationError:
        return _BaseEpoch.model_validate_json(path.read_bytes())


def _older_format_verdict(base: _BaseEpoch, head: NumericsGolden) -> int:
    """Judge a head golden against a base golden known only by its epoch.

    Args:
        base (_BaseEpoch): The epoch of the base golden, which does not validate.
        head (NumericsGolden): The valid golden of the branch.

    Returns:
        int: 0 when the head epoch is above the base epoch, else 1 with the reason on stderr.
    """
    if head.numerics_epoch > base.numerics_epoch:
        print(
            f"golden base check: head epoch {head.numerics_epoch} may replace base epoch "
            f"{base.numerics_epoch} (the base golden is in an older format)"
        )
        return 0
    reason = (
        "an epoch never goes back"
        if head.numerics_epoch < base.numerics_epoch
        else "a format change at an unchanged epoch must keep older goldens valid "
        "(new fields optional)"
    )
    print(
        f"golden base check: the base golden is in an older format and head epoch "
        f"{head.numerics_epoch} is not above base epoch {base.numerics_epoch}: {reason}",
        file=sys.stderr,
    )
    return 1


def _canonical(case: CaseResult) -> str:
    return json.dumps(case.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def compare(base: NumericsGolden, head: NumericsGolden) -> tuple[Finding, ...]:
    """Find what the head golden lost or changed against the base golden.

    Args:
        base (NumericsGolden): The golden of the merge base.
        head (NumericsGolden): The golden of the branch.

    Returns:
        tuple[Finding, ...]: Empty when the head may replace the base. ``epoch`` when the
            head epoch is below the base epoch, or above it without a changed held case; at equal
            epochs ``no_class`` for a stored
            class the head lacks, ``missing_case`` for a stored case it lacks and ``changed``
            for a stored case whose canonical JSON differs.
    """
    if head.numerics_epoch > base.numerics_epoch:
        if moved_a_held_case(base, head):
            return ()
        detail = (
            f"head epoch {head.numerics_epoch} is above base epoch {base.numerics_epoch}, but no "
            "held case of the base changed; take the bump back, or first hold a case that shows "
            "the change in a change set of its own"
        )
        return (Finding(kind="epoch", detail=detail),)
    if head.numerics_epoch < base.numerics_epoch:
        detail = (
            f"head epoch {head.numerics_epoch} is below base epoch {base.numerics_epoch}; "
            "an epoch never goes back"
        )
        return (Finding(kind="epoch", detail=detail),)
    findings: list[Finding] = []
    for platform_class, base_cases in base.classes.items():
        kept_as = (
            platform_class
            if platform_class in head.classes
            else next((key for key in sorted(head.classes) if same_class(platform_class, key)), "")
        )
        head_cases = head.classes.get(kept_as)
        if head_cases is None:
            detail = "the base golden holds this class, the head golden does not"
            findings.append(Finding(kind="no_class", platform_class=platform_class, detail=detail))
            continue
        for case, stored in base_cases.items():
            kept = head_cases.get(case)
            if kept is None:
                detail = "a stored case of the base is missing in the head at an unchanged epoch"
                findings.append(
                    Finding(
                        kind="missing_case", platform_class=platform_class, case=case, detail=detail
                    )
                )
            elif _canonical(kept) != _canonical(stored):
                detail = "a stored case differs from the base at an unchanged epoch"
                findings.append(
                    Finding(kind="changed", platform_class=platform_class, case=case, detail=detail)
                )
    return tuple(findings)


class _Arguments(BaseModel):
    base: Path
    head: Path


def _parse(argv: Sequence[str]) -> _Arguments | None:
    args, base, head = list(argv), None, None
    while args:
        flag = args.pop(0)
        if flag == "--base" and args and base is None:
            base = Path(args.pop(0))
        elif flag == "--head" and args and head is None:
            head = Path(args.pop(0))
        else:
            return None
    if base is None or head is None:
        return None
    return _Arguments(base=base, head=head)


def _judge(
    arguments: _Arguments, base: NumericsGolden | _BaseEpoch | None, head: NumericsGolden | None
) -> int:
    """Apply rules 1 to 5 to two goldens that have been read.

    Args:
        arguments (_Arguments): The two paths, named in messages.
        base (NumericsGolden | _BaseEpoch | None): The base golden, its epoch alone when its
            format is older than the current model, or None when the file does not exist.
        head (NumericsGolden | None): The head golden, or None when the file does not exist.

    Returns:
        int: 0 when the head may replace the base, else 1 with the reason printed.
    """
    if base is None:
        print(f"golden base check: no base golden at {arguments.base}; nothing to compare")
        return 0
    if head is None:
        print(f"golden base check: the head golden {arguments.head} is missing", file=sys.stderr)
        return 1
    if isinstance(base, _BaseEpoch):
        return _older_format_verdict(base, head)
    findings = compare(base, head)
    for finding in findings:
        print(render(finding))
    if findings:
        print(f"golden base check: {len(findings)} finding(s) against the base golden")
        return 1
    print(
        f"golden base check: head epoch {head.numerics_epoch} may replace base epoch "
        f"{base.numerics_epoch}"
    )
    return 0


def main(argv: Sequence[str]) -> int:
    """Compare the head golden with the base golden and print what was found.

    Args:
        argv (Sequence[str]): ``--base PATH --head PATH``.

    Returns:
        int: 0 when the head may replace the base or the base has no golden, 1 on a finding, a
            missing head file, an invalid head golden, a base golden without a readable epoch, or
            an older-format base golden whose epoch the head does not exceed, 2 on a usage error.
    """
    arguments = _parse(argv)
    if arguments is None:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        base = _load_base(arguments.base)
    except ValidationError as error:
        print(
            f"golden base check: the base golden holds no readable numerics_epoch: {error}",
            file=sys.stderr,
        )
        return 1
    except OSError as error:
        print(f"golden base check: cannot read the base golden: {error}", file=sys.stderr)
        return 1
    try:
        head = load_golden(arguments.head)
    except (ValidationError, OSError) as error:
        print(f"golden base check: cannot read the head golden: {error}", file=sys.stderr)
        return 1
    return _judge(arguments, base, head)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
