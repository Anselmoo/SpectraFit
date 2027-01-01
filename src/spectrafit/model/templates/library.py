"""Model templates with a source for every value, found by name.

A `Template` is a named `FitModel` whose every value carries a `ValueSource`: each parameter that
is not tied, each tie constant, and each component marked as taken from the literature. The
library has two places. Templates of modules are Python values listed in `module_templates`,
the shipped ones always and those of another module once it is registered, and resolve without
copying. Templates a user saves are JSON files
``<name>.template.json`` in a user directory, which is an explicit `Path` argument: the default
folder belongs to the user-level folder, not to this module. A template is not a project document: a
fit stores the `FitModel` it was built from, so replay never reads the library.

A name resolves in both places. ``module:<name>`` and ``user:<name>`` pick one; a bare name that
both places hold is refused, never guessed.
"""

import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.model.components import (
    FitModel,
    ParamRef,
    component_by_id,
    parameter_names,
    qualified,
    tie_terms,
)

TEMPLATE_FORMAT: Final = "spectrafit-template/1"
"""The format tag of a template file; a reader refuses any other."""

TEMPLATE_SUFFIX: Final = ".template.json"
"""The suffix of a template file in a user directory."""

MAX_TEMPLATE_BYTES: Final = 1_000_000
"""The largest template file the library reads."""

_NAME_PATTERN: Final = r"^[a-z][a-z0-9_]{0,63}$"

type Origin = Literal["literature", "data"]
"""Where a component's values come from: a publication, or this data."""

type Place = Literal["module", "user"]
"""Where a template lives: shipped with a module, or saved in a user directory."""


class ValueSource(BaseModel):
    """Where a template value comes from.

    Attributes:
        citation (str): The reference: a publication, a database entry, or a sentence that
            says the value is a start value and not taken from a source.
        locator (str | None): Where in the reference: a table, a page, a URL with access date.

    Examples:
        >>> ValueSource(citation="start value, not a literature value").locator is None
        True
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation: str = Field(min_length=1, max_length=500)
    locator: str | None = Field(default=None, min_length=1, max_length=500)


class ParameterSource(BaseModel):
    """The source of the value of one template parameter.

    Attributes:
        parameter (ParamRef): The parameter.
        source (ValueSource): Where its start value and bounds come from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameter: ParamRef
    source: ValueSource


class ComponentOrigin(BaseModel):
    """Whether a component is taken from the literature, and from where.

    Attributes:
        component (str): The component id.
        origin (Origin): ``"literature"`` or ``"data"``.
        source (ValueSource | None): The publication; required for ``"literature"``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    component: str = Field(min_length=1)
    origin: Origin
    source: ValueSource | None = None

    @model_validator(mode="after")
    def _literature_has_source(self) -> Self:
        """Require a source on a literature component.

        Returns:
            Self: The unchanged origin.

        Raises:
            ValueError: If the origin is ``"literature"`` and no source is given.
        """
        if self.origin == "literature" and self.source is None:
            message = f"component {self.component} is taken from the literature but has no source"
            raise ValueError(message)
        return self


def _name_of(model: FitModel, ref: ParamRef) -> str:
    """Give the qualified name of a reference after checking it against a model.

    Args:
        model (FitModel): The model.
        ref (ParamRef): The reference.

    Returns:
        str: ``"<id>.<param>"``, built by `qualified`.

    Raises:
        TemplateError: If the component has another kind than the reference says.
    """
    component = component_by_id(model, ref.id)
    if component.kind != ref.kind:
        problem = f"{shorten(ref.id)} is a {component.kind} component, not {shorten(ref.kind)}"
        raise TemplateError(problem, "name the component with its kind")
    return qualified(component, ref.param)


def _missing_sources(model: FitModel, sources: Sequence[ParameterSource]) -> str | None:
    """Find the first parameter source problem of a template, or None.

    Args:
        model (FitModel): The template model.
        sources (Sequence[ParameterSource]): Its parameter sources.

    Returns:
        str | None: The message; None when every parameter that is not tied has one source and
            no tied parameter has one.
    """
    tied = {tie_terms(model, tie).target for tie in model.ties}
    seen: list[str] = []
    for entry in sources:
        try:
            seen.append(_name_of(model, entry.parameter))
        except SpectraFitError as error:
            return f"a parameter source names no parameter of the model: {error.problem}"
    for name in parameter_names(model):
        count = seen.count(name)
        if name in tied and count:
            return f"{name} is tied: its value comes from the tie, whose source is the tie's"
        if name not in tied and count != 1:
            return f"{name} needs exactly one source, has {count}"
    return None


class Template(BaseModel):
    """A named model with a source for every value.

    Attributes:
        format (Literal['spectrafit-template/1']): The file format tag.
        name (str): Lower-case ASCII letters, digits and ``_``, starting with a letter.
        description (str): One sentence for a listing.
        model (FitModel): The model, ties included; what a fit stores.
        parameter_sources (tuple[ParameterSource, ...]): One per parameter that is not tied.
        tie_sources (tuple[ValueSource, ...]): One per tie, in the order of ``model.ties``.
        origins (tuple[ComponentOrigin, ...]): One per component, in model order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    format: Literal["spectrafit-template/1"] = TEMPLATE_FORMAT
    name: str = Field(pattern=_NAME_PATTERN)
    description: str = Field(min_length=1, max_length=500)
    model: FitModel
    parameter_sources: tuple[ParameterSource, ...]
    tie_sources: tuple[ValueSource, ...]
    origins: tuple[ComponentOrigin, ...]

    @model_validator(mode="after")
    def _every_value_has_a_source(self) -> Self:
        """Require a source for every value and an origin for every component.

        Returns:
            Self: The unchanged template.

        Raises:
            ValueError: If a parameter, a tie or a component lacks its source or origin, or one
                names something the model does not have.
        """
        problem = _missing_sources(self.model, self.parameter_sources)
        if problem is None and len(self.tie_sources) != len(self.model.ties):
            problem = (
                f"{len(self.model.ties)} ties need as many sources, not {len(self.tie_sources)}"
            )
        ids = tuple(component.id for component in self.model.components)
        if problem is None and tuple(origin.component for origin in self.origins) != ids:
            problem = f"origins must name the components in model order: {', '.join(ids)}"
        if problem is not None:
            message = f"template {self.name}: {problem}"
            raise ValueError(message)
        return self

    def source_of(self, ref: ParamRef) -> ValueSource:
        """Give the source of one parameter's value.

        A tied parameter has the source of its tie.

        Args:
            ref (ParamRef): A parameter of the template model.

        Returns:
            ValueSource: Its source.

        Raises:
            TemplateError: If the reference has the wrong kind.
            UnknownComponentError: If the model has no such component.
            UnknownParameterError: If the component has no such parameter.
        """  # noqa: DOC502  # the unknown-name errors are raised by the lookups
        for entry in self.parameter_sources:
            if entry.parameter == ref:
                return entry.source
        name = _name_of(self.model, ref)
        for tie, source in zip(self.model.ties, self.tie_sources, strict=True):
            if tie_terms(self.model, tie).target == name:
                return source
        problem = f"template {self.name} has no source for {shorten(name)}"
        raise TemplateError(problem, "name a parameter of the template model")


class TemplateError(SpectraFitError, ValueError):
    """A template cannot be found, read or saved; the message names the template."""


class TemplateNotFoundError(SpectraFitError, LookupError):
    """No template has the name in the places searched."""


class TemplateNameClashError(SpectraFitError, ValueError):
    """A name stands for two templates: a module and a user one, or those of two modules."""


class TemplateEntry(BaseModel):
    """One template the library can resolve, for a listing.

    Attributes:
        name (str): The template name.
        place (Place): Where it lives.
        qualified (str): ``"<place>:<name>"``, which always resolves to this one.
        description (str): Its description.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    place: Place
    qualified: str
    description: str


_ADDED: Final[dict[str, Template]] = {}
"""The templates of registered modules that SpectraFit does not ship, by name."""


def add_module_templates(templates: Sequence[Template]) -> None:
    """Make the templates of a registered technique module resolvable by name.

    The module registry calls this once per module. A template equal to one that is already
    listed, as a module that reuses a shipped one has, is listed once.

    Args:
        templates (Sequence[Template]): The module's templates, names unique.

    Raises:
        TemplateNameClashError: If another module template has one of the names; none is added.
    """
    listed = {template.name: template for template in module_templates()}
    for template in templates:
        if listed.get(template.name, template) != template:
            problem = f"another module template has the name {template.name}"
            raise TemplateNameClashError(problem, "give the template another name")
    _ADDED.update({t.name: t for t in templates if t.name not in listed})


def module_templates() -> tuple[Template, ...]:
    """Give the templates of the modules: those SpectraFit ships, then those modules added.

    Returns:
        tuple[Template, ...]: The templates, names unique.
    """
    from spectrafit.model.templates.techniques import (  # noqa: PLC0415  # it imports this module
        ALPHA_IRON_SEXTET,
        CU_K_ALPHA,
        CU_K_EDGE,
        FE57_DOUBLET,
        RIXS_LOSS_CUT,
    )
    from spectrafit.model.templates.ti_2p import TI_2P_OXIDE  # noqa: PLC0415  # ti_2p imports this module

    return (
        ALPHA_IRON_SEXTET,
        CU_K_ALPHA,
        CU_K_EDGE,
        FE57_DOUBLET,
        RIXS_LOSS_CUT,
        TI_2P_OXIDE,
        *_ADDED.values(),
    )


def _user_file(user_dir: Path, name: str) -> Path:
    """Give the file of a template name in a user directory, inside it.

    Args:
        user_dir (Path): The user directory.
        name (str): A template name; checked against the name pattern first.

    Returns:
        Path: ``<user_dir>/<name>.template.json``.

    Raises:
        TemplateError: If the name does not match the pattern.
    """
    if not _is_name(name):
        problem = f"{shorten(name)} is not a template name"
        raise TemplateError(problem, "use lower-case letters, digits and _, starting with a letter")
    return user_dir / f"{name}{TEMPLATE_SUFFIX}"


def _is_name(text: str) -> bool:
    """Tell whether a text is a template name.

    Args:
        text (str): The text.

    Returns:
        bool: True when it matches the name pattern.
    """
    head, tail = text[:1], text[1:]
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789_")
    return (
        len(text) <= 64  # noqa: PLR2004  # the pattern's length limit
        and head.isascii()
        and head.isalpha()
        and head.islower()
        and all(char in allowed for char in tail)
    )


def _read_user(user_dir: Path, name: str) -> Template | None:
    """Read a user template, or give None when there is no file for the name.

    The file must be a regular file, not a link, of at most `MAX_TEMPLATE_BYTES`, and hold a
    template of the same name.

    Args:
        user_dir (Path): The user directory.
        name (str): The template name.

    Returns:
        Template | None: The template; None when no file has the name.

    Raises:
        TemplateError: If the file is a link or not a regular file, too large, not a valid
            template, or holds another name.
    """
    path = _user_file(user_dir, name)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        problem = f"the user template {name} is not a regular file"
        raise TemplateError(problem, "replace the link or folder by the template file")
    if info.st_size > MAX_TEMPLATE_BYTES:
        problem = f"the user template {name} is larger than {MAX_TEMPLATE_BYTES} bytes"
        raise TemplateError(problem, "save the template again with save_template")
    try:
        template = Template.model_validate_json(path.read_bytes())
    except ValidationError as error:
        problem = f"the user template {name} is not a valid template ({error.error_count()} errors)"
        raise TemplateError(problem, "save the template again with save_template") from error
    if template.name != name:
        problem = f"the user template file {name} holds the template {template.name}"
        raise TemplateError(problem, "rename the file to the template name")
    return template


def _split(name: str) -> tuple[Place | None, str]:
    """Split ``module:x`` or ``user:x`` into place and name; a bare name has no place.

    Args:
        name (str): The name as given.

    Returns:
        tuple[Place | None, str]: The place, or None, and the bare name.
    """
    if name.startswith("module:"):
        return "module", name.removeprefix("module:")
    if name.startswith("user:"):
        return "user", name.removeprefix("user:")
    return None, name


def resolve_template(name: str, user_dir: Path | None = None) -> Template:
    """Find a template by name in the shipped templates and a user directory.

    Args:
        name (str): A bare name, or ``module:<name>`` or ``user:<name>``.
        user_dir (Path | None): The user directory; None searches the shipped templates only.

    Returns:
        Template: The template; a shipped one is the module's own value, not a copy.

    Raises:
        TemplateNotFoundError: If no searched place has the name.
        TemplateNameClashError: If a bare name is in both places.
        TemplateError: If the name is malformed, or the user file cannot be read.
    """  # noqa: DOC502  # the read errors are raised by _read_user
    place, bare = _split(name)
    _user_file(Path(), bare)  # checks the name before any file is touched
    shipped = next((t for t in module_templates() if t.name == bare), None)
    if place == "module":
        found = shipped
    else:
        user = None if user_dir is None else _read_user(user_dir, bare)
        if place is None and user is not None and shipped is not None:
            problem = f"the template name {bare} is both a module and a user template"
            raise TemplateNameClashError(problem, f"write module:{bare} or user:{bare}")
        found = user if place == "user" else (user or shipped)
    if found is None:
        where = "the shipped templates" if user_dir is None else "the shipped and user templates"
        problem = f"{where} have no template {shorten(bare)}"
        raise TemplateNotFoundError(problem, "list the names with template_entries")
    return found


def template_entries(user_dir: Path | None = None) -> tuple[TemplateEntry, ...]:
    """List the templates that resolve, shipped ones first, each sorted by name.

    Args:
        user_dir (Path | None): The user directory; None lists the shipped templates only.

    Returns:
        tuple[TemplateEntry, ...]: One entry per template; a user file that is not a valid
            template is left out (`resolve_template` names its problem).
    """
    entries = [
        TemplateEntry(
            name=t.name, place="module", qualified=f"module:{t.name}", description=t.description
        )
        for t in sorted(module_templates(), key=lambda t: t.name)
    ]
    if user_dir is not None and user_dir.is_dir():
        names = sorted(
            path.name.removesuffix(TEMPLATE_SUFFIX)
            for path in user_dir.iterdir()
            if path.name.endswith(TEMPLATE_SUFFIX)
        )
        for bare in names:
            if not _is_name(bare):
                continue
            try:
                template = _read_user(user_dir, bare)
            except TemplateError:
                continue
            if template is not None:
                entries.append(
                    TemplateEntry(
                        name=bare,
                        place="user",
                        qualified=f"user:{bare}",
                        description=template.description,
                    )
                )
    return tuple(entries)


def save_template(template: Template, user_dir: Path, *, replace: bool = False) -> Path:
    """Save a template as ``<name>.template.json`` in a user directory.

    The directory must exist. The file is written to a temporary name in the directory and
    renamed into place, so a reader never sees half a file.

    Args:
        template (Template): The template.
        user_dir (Path): The user directory.
        replace (bool): Overwrite a template of the same name.

    Returns:
        Path: The file written.

    Raises:
        TemplateError: If the directory does not exist, or a file of the name exists and
            ``replace`` is False, or that file is a link or not a regular file.
    """
    if not user_dir.is_dir():
        problem = "the user template directory does not exist"
        raise TemplateError(problem, "create the directory first")
    path = _user_file(user_dir, template.name)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        problem = f"the user template {template.name} is not a regular file"
        raise TemplateError(problem, "remove the link or folder first")
    if path.exists() and not replace:
        problem = f"a user template {template.name} exists"
        raise TemplateError(problem, "pass replace=True to overwrite it")
    temporary = user_dir / f"{template.name}-{os.getpid()}-partial"
    temporary.write_bytes(template.model_dump_json(indent=2).encode("utf-8") + b"\n")
    temporary.replace(path)
    return path
