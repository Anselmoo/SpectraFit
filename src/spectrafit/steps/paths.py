"""Path values in step fields: `ProjectPath` and the `PathPolicy` that admits it.

A step field that names a file has the type `ProjectPath`, at any depth of the step's input
model. Its schema is one string, the path as the client gave it; nothing else is in the
schema, in `model_dump` or in `plan_hash`. The library runner of `spectrafit.project`
(`resolve_step_paths`) checks every such value against the bound project under the policy the
door chose at binding and hands the step a copy whose values carry the resolved absolute path
and the policy. Those two are private attributes: never set from client input and never
hashed. A step reads ``self.<field>.path``; a value the runner did not resolve raises
`UnresolvedPathError`, a wiring fault.

This module does no I/O and knows no session: `spectrafit.steps` sits below
`spectrafit.project` in the layer table, so a step of any unit can declare the type.
"""

from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_serializer, model_validator
from pydantic.config import JsonDict

from spectrafit.errors import SpectraFitError


class PathPolicy(StrEnum):
    """How the runner admits a path a client gave.

    Attributes:
        STRICT: The MCP door. Only a portable project-relative path is accepted; every
            component below the root is checked with ``lstat``, a symbolic link anywhere is
            refused, and nothing is opened or read before the checks pass.
        LOCATE: The CLI, the notebook facade and a library caller. Absolute and relative
            paths as `ProjectRoot.locate` reads them; a file outside the project gives the
            warning and the copy offer.
    """

    STRICT = "strict"
    LOCATE = "locate"


class UnresolvedPathError(SpectraFitError):
    """A step read a `ProjectPath` that the library runner did not resolve (a wiring fault).

    It lives here, beside `ProjectPath`, because `spectrafit.steps` cannot import
    `spectrafit.project`.
    """


_UNRESOLVED: Final = (
    "a step read a project path that the runner did not resolve",
    "run the step through run_view_step or commit_step, never through Step.run",
)
"""Problem and next step of `UnresolvedPathError`; they name no path."""


def _one_string(schema: JsonDict) -> None:
    """Replace the object schema of `ProjectPath` with the one string it reads and writes.

    Args:
        schema (JsonDict): The generated schema, changed in place.
    """
    schema.clear()
    schema.update(
        {
            "type": "string",
            "minLength": 1,
            "title": "ProjectPath",
            "description": "A path to a file of the bound project, as given.",
        }
    )


class ProjectPath(BaseModel):
    """A path a client gave for a step field; resolved only by the library runner.

    Read and written as one string. Two values with the same string compare equal until
    the runner resolves one of them: a resolved value differs from an unresolved one, so a
    copy the runner made is never mistaken for the given step.

    Attributes:
        given (str): The path as the client wrote it, never rewritten.
        _resolved (Path | None): The admitted absolute path; set only by the runner.
        _policy (PathPolicy | None): The policy that admitted it; set only by the runner.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=_one_string)

    given: str = Field(min_length=1)
    _resolved: Path | None = PrivateAttr(default=None)
    _policy: PathPolicy | None = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, data: object) -> object:
        """Read the one string of the schema; any other input is refused.

        Args:
            data (object): The raw input.

        Returns:
            object: The field mapping of the given string.

        Raises:
            ValueError: If the input is not a string.
        """
        if isinstance(data, str):
            return {"given": data}
        message = "a project path is one string"
        raise ValueError(message)

    @model_serializer
    def _as_string(self) -> str:
        """Write the path as given, never the resolved one.

        Returns:
            str: `given`.
        """
        return self.given

    @property
    def path(self) -> Path:
        """The absolute path the runner resolved and admitted.

        Returns:
            Path: The resolved path.

        Raises:
            UnresolvedPathError: If the runner did not resolve this value.
        """
        if self._resolved is None:
            raise UnresolvedPathError(*_UNRESOLVED)
        return self._resolved

    @property
    def policy(self) -> PathPolicy:
        """The policy that admitted the path; a library function passes it on.

        Returns:
            PathPolicy: The policy of the bound session.

        Raises:
            UnresolvedPathError: If the runner did not resolve this value.
        """
        if self._policy is None:
            raise UnresolvedPathError(*_UNRESOLVED)
        return self._policy
