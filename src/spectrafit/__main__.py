"""`python -m spectrafit` runs the `sf` command line."""

import sys

from spectrafit.cli import main

if __name__ == "__main__":
    sys.exit(main())
