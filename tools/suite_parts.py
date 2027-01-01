"""Deal the test files to parts of about equal size, so that several machines share one run.

The weight of a file is its number of lines. That is a rough measure of its time, but it needs no
record of an earlier run and is the same on every system, whatever the ends of the lines are. The
heaviest file goes to the lightest part first, so no part is heavier than another by more than the
lines of one file.

Every part works out the whole split for itself from the files that are there. The parts together
hold every test file exactly once.

Usage: ``python -m tools.suite_parts COUNT PART [--tests FOLDER]`` prints the files of one part,
from 1 to COUNT, one per line with forward slashes, so a shell can hand them to pytest. Exit codes:
0 done, 2 a part that does not exist, a folder without tests, or a part that would be empty.
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path


def weights(folder: Path) -> dict[str, int]:
    """Weigh every test file below a folder.

    Args:
        folder (Path): The folder of the tests.

    Returns:
        dict[str, int]: The lines by path with forward slashes, in the order of the paths.
    """
    files = sorted(folder.rglob("test_*.py"))
    return {path.as_posix(): path.read_bytes().count(b"\n") for path in files}


def split(sizes: Mapping[str, int], count: int) -> tuple[tuple[str, ...], ...]:
    """Deal files to parts, the heaviest first, each to the lightest part so far.

    Args:
        sizes (Mapping[str, int]): The weight by file.
        count (int): The number of parts, at least 1.

    Returns:
        tuple[tuple[str, ...], ...]: The files of each part, sorted. Each file is in one part.
    """
    parts: list[list[str]] = [[] for _ in range(count)]
    loads = [0] * count
    for name in sorted(sizes, key=lambda name: (-sizes[name], name)):
        lightest = min(range(count), key=lambda part: (loads[part], len(parts[part]), part))
        parts[lightest].append(name)
        loads[lightest] += sizes[name]
    return tuple(tuple(sorted(part)) for part in parts)


def main(argv: Sequence[str]) -> int:
    """Print the files of one part.

    Args:
        argv (Sequence[str]): The arguments; see the module docstring.

    Returns:
        int: 0 when done, 2 when there is nothing to print.
    """
    parser = argparse.ArgumentParser(prog="python -m tools.suite_parts", description=__doc__)
    parser.add_argument("count", type=int)
    parser.add_argument("part", type=int)
    parser.add_argument("--tests", type=Path, default=Path("tests"))
    options = parser.parse_args(argv)
    sizes = weights(options.tests)
    if not 1 <= options.part <= options.count:
        print(f"there is no part {options.part} of {options.count}", file=sys.stderr)
        return 2
    if len(sizes) < options.count:  # an empty part would make pytest run the whole suite
        print(f"{len(sizes)} test files are too few for {options.count} parts", file=sys.stderr)
        return 2
    print("\n".join(split(sizes, options.count)[options.part - 1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
