"""Entry point of the fresh replay process: ``python -I -m spectrafit.project._replay``."""

import sys

from spectrafit.project.replay import main
from spectrafit.schema.io import MAX_OBJECT_BYTES

if __name__ == "__main__":
    code, out, err = main(sys.stdin.buffer.read(MAX_OBJECT_BYTES + 1))
    sys.stdout.write(out)  # the CLI-like process boundary: its result is its output
    sys.stderr.buffer.write(err.encode("utf-8", "backslashreplace"))  # the parent reads UTF-8
    sys.exit(code)
