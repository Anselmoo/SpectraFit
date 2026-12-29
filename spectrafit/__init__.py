"""SpectraFit, fast command line tool for fitting data.

!!! info "About Versioning"

    SpectraFit uses [Semantic Versioning](https://semver.org/).

!!! note "SpectraFit 2"

    SpectraFit 2 is a complete rewrite. A first alpha is planned for early 2027.
    Version 1 stays supported until six months after the release of 2.1.0. To
    stay on version 1, pin it: `pip install "spectrafit<2"`.

!!! warning "About Python Versions"

    Currently, SpectraFit only supports Python 3.9 and above. Soon, Python 3.9
    will be deprecated in favor of Python 3.10 and above, see also
    [Release Schedule](https://devguide.python.org/versions/#end-of-life-branches).
"""

from __future__ import annotations

import sys
import warnings

from typing import Literal


PYTHON_END_OF_LIFE: tuple[Literal[3], Literal[9]] = (3, 9)

if sys.version_info[:2] == PYTHON_END_OF_LIFE:
    version_str = f"{PYTHON_END_OF_LIFE[0]}.{PYTHON_END_OF_LIFE[1]}"
    warnings.warn(
        f"Support for Python {version_str} is approaching its end-of-life."
        " Please consider upgrading to Python 3.10 or newer."
        " For more details, see:"
        "https://devguide.python.org/versions/#end-of-life-branches.",
        DeprecationWarning,
        stacklevel=2,
    )

__version__ = "1.5.3"
