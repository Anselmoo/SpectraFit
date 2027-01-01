"""Replay an exported replay artefact in this process and write each document's bytes as hex.

Run as ``python -I tests/replay/artefact_worker.py <freeze dir> <data root>``. Under ``-I``
neither the working directory nor this file's directory is on ``sys.path``, so the file
imports only the installed package and carries its own reader, which is the reader of
`tests.replay_chain.read_entry`. Line 1 is the verdict tag of the replay (`same`, `differs` or
`epoch_differs`). For `differs` and `epoch_differs` one line per mismatch follows, ``part:index``
(``root:0``, ``final:4``). Then one line per step output: the hex of `dump_envelope`.
"""

import sys
from pathlib import Path

from spectrafit.project.replay_artefact import ReplayDiffers, ReplayEpochDiffers, replay_frozen
from spectrafit.project.step_list import RawEntry
from spectrafit.project.tiers import RawSignal
from spectrafit.reading import ColumnsOptions, read_columns
from spectrafit.schema import dump_envelope


def read_entry(entry: RawEntry, data: bytes) -> RawSignal:
    """Read one raw entry with the columns reader.

    Args:
        entry (RawEntry): Names the options, the source path and the signal.
        data (bytes): The verified file bytes.

    Returns:
        RawSignal: The signal the entry selects.
    """
    options = ColumnsOptions.model_validate(entry.options)
    return read_columns(data, path=entry.source_path, options=options).signals[entry.signal]


def main(freeze: Path, data_root: Path) -> str:
    """Replay the artefact: the verdict tag, its mismatches, then every output document as hex.

    Args:
        freeze (Path): The freeze directory.
        data_root (Path): The data root.

    Returns:
        str: The verdict tag, one ``part:index`` line per mismatch the verdict holds, then one
            line per step output, in step order.
    """
    verdict = replay_frozen(freeze, data_root, read_entry)
    mismatches = (
        verdict.mismatches if isinstance(verdict, ReplayDiffers | ReplayEpochDiffers) else ()
    )
    lines = [verdict.verdict]
    lines.extend(f"{mismatch.part}:{mismatch.index}" for mismatch in mismatches)
    lines.extend(dump_envelope(document).hex() for document in verdict.documents)
    return "".join(line + "\n" for line in lines)


if __name__ == "__main__":
    sys.stdout.write(main(Path(sys.argv[1]), Path(sys.argv[2])))
