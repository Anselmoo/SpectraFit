"""The one door check of every file a person writes: TOML only.

Human-written input files (recipe, project, profile and config) are TOML. JSON is a machine
format (MCP, export) and YAML is not read at all. Every entry point that opens such a file by
path calls `require_toml_name` before it reads a byte, so a `.yaml`, `.yml` or `.json` file is
refused with one typed error that names TOML, whatever the file holds.
"""

from pathlib import Path
from typing import Final

from spectrafit.errors import SpectraFitError

#: The one suffix of a file a person writes.
TOML_SUFFIX: Final = ".toml"

#: The refused suffixes (lower case) and the format each one names.
REFUSED_SUFFIXES: Final[dict[str, str]] = {".yaml": "YAML", ".yml": "YAML", ".json": "JSON"}


class HumanFileFormatError(SpectraFitError, ValueError):
    """A human-written input file is not TOML.

    The message names the file by its name only, the format it looks like and TOML as the one
    accepted format.
    """


def require_toml_name(path: Path) -> None:
    """Refuse a file whose name says YAML or JSON, before it is read.

    Args:
        path (Path): The file a person wrote. Only the end of its name is looked at, case
            insensitively and ignoring trailing spaces and dots, and the file is not opened.

    Raises:
        HumanFileFormatError: The suffix is ``.yaml``, ``.yml`` or ``.json``.

    Examples:
        >>> require_toml_name(Path("recipe.toml"))
        >>> try:
        ...     require_toml_name(Path("recipe.YML"))
        ... except HumanFileFormatError as error:
        ...     print(error.problem)
        recipe.YML is a YAML file, but files you write are TOML only
    """
    name = path.name.rstrip(" .")
    for suffix, named in REFUSED_SUFFIXES.items():
        if name.lower().endswith(suffix):
            problem = f"{name} is a {named} file, but files you write are TOML only"
            fixed = "".join((name[: -len(suffix)] or "input", TOML_SUFFIX))
            raise HumanFileFormatError(
                problem, f"write the same content as TOML and name the file {fixed}"
            )
