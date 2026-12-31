"""Fit one replay case in this process and print its exact digests as one JSON line.

Run as ``python -m tests.replay.worker <case name>``; the caller sets ``RAYON_NUM_THREADS``
and ``PYTHONHASHSEED`` in the environment, so they hold before spectrafit-core builds its
thread pool at import.

`exact_text` writes a result as text in which every float is ``float.hex``, so two texts
are equal only if every bit of every number, string and count is equal (inf and nan
included, which JSON cannot carry). The digests are SHA-256 of that text, one per part of
the result, so a mismatch names the part that moved.
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel
from tests.replay.cases import build_request, case_by_name
from tests.replay.digests import answer_digest

from spectrafit.fitting import fit_spectrum, modelled_result
from spectrafit.project import OperationRef
from spectrafit.project.hashing import content_hash


def exact_text(value: object) -> str:
    """Return a canonical text of a value with every float written as ``float.hex``.

    Args:
        value (object): A Pydantic model, a container of them, or a scalar.

    Returns:
        str: Equal for two values exactly when they are bit for bit equal.

    Raises:
        TypeError: For a type it does not know, so nothing is skipped silently.
    """
    if isinstance(value, BaseModel):
        fields = ",".join(
            f"{name}={exact_text(getattr(value, name))}" for name in type(value).model_fields
        )
        return f"{type(value).__name__}({fields})"
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, (int, str)):
        return repr(value)
    if isinstance(value, (tuple, list)):
        return "[" + ",".join(exact_text(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items = sorted((repr(k), exact_text(v)) for k, v in value.items())
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    message = f"no exact text for {type(value).__name__}"
    raise TypeError(message)


def _digest(value: object) -> str:
    return hashlib.sha256(exact_text(value).encode("utf-8")).hexdigest()


def busy_threads() -> int:
    """Count the threads of this process, other than the main thread, that used CPU time.

    spectrafit-core builds its Rayon pool at import, so the pool's threads exist at any
    thread count; they use CPU only when a point loop ran on the pool. Other libraries' pools
    (a multithreaded BLAS) count too, so a caller compares the counts of two runs that differ
    only in ``RAYON_NUM_THREADS``.

    Returns:
        int: The count, or -1 on a platform without a reader here (neither Linux nor macOS).
    """
    if sys.platform == "linux":
        main_id = threading.get_native_id()
        count = 0
        for task in Path("/proc/self/task").iterdir():
            if int(task.name) == main_id:
                continue
            # Fields after the ")" that ends the thread name start at field 3 (state);
            # utime and stime are fields 14 and 15 (proc(5)).
            fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
            count += int(fields[11]) + int(fields[12]) > 0
        return count
    if sys.platform == "darwin":
        listing = subprocess.run(  # noqa: S603 -- fixed argv, no shell
            ["/bin/ps", "-M", "-p", str(os.getpid())], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        # Header, then the main thread (the only line with the command), then one line per
        # other thread ending in its system and user time.
        return sum(line.split()[-2:] != ["0:00.00", "0:00.00"] for line in listing[2:])
    return -1


def main(name: str) -> dict[str, str | float | bool | int]:
    """Fit the case and return its digests.

    Args:
        name (str): The case name.

    Returns:
        dict[str, str | float | bool | int]: Digests per part, the stored result's content
            hash, the digest of its answer, core's and the check's verdicts, the wall time of
            the fit in seconds and the `busy_threads` count after the fit.
    """
    request = build_request(case_by_name(name))
    start = time.perf_counter()
    result = fit_spectrum(request)
    seconds = time.perf_counter() - start
    request_id = "sha256:" + hashlib.sha256(request.model_dump_json().encode("utf-8")).hexdigest()
    stored = modelled_result(
        result,
        parents=(request_id,),
        operation=OperationRef(name="fit_spectrum", digest=request_id),
        parent_conditions=((),),
    )
    return {
        "case": name,
        "outcome": _digest(result.outcome),
        "stationarity": _digest(result.stationarity),
        "warnings": _digest(result.warnings),
        "uncertainty": _digest(result.uncertainty),
        "modelled": _digest(stored),
        "content_hash": content_hash(stored),
        "answer": answer_digest(result),
        "core_success": result.outcome.success,
        "stationary": result.stationarity.passed,
        "seconds": seconds,
        "busy_threads": busy_threads(),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(main(sys.argv[1])) + "\n")
