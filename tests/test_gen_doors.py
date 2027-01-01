"""The door caches are generated from the step registry and a stale one fails.

`tools/gen_doors.py` writes `spectrafit/cli/_manifest.py` and `spectrafit/_facade.py`. The
committed files must equal a fresh generation; a planted step makes both stale; the rendered
facade of a planted step runs that step from the notebook door. The members of the closed union
in `spectrafit/prep/union.py` are generated too, so a new filter needs no edit there.
"""

import importlib.util
import math
import sys
import types
import typing
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, cast, override

import pytest
from pydantic import BaseModel, ConfigDict, Field

import spectrafit.prep
from spectrafit.prep.base import ReportedPreview
from spectrafit.prep.smooth import SmoothReport
from spectrafit.project.hashing import ContentHash
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps
from tools import gen_doors
from tools.gen_doors import GenerationError, Mode, Rendered, Target, generated, render_type


class _Seen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    count: int
    ratio: float
    door: Door


class _Inner(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    size: int = 1


class _Plant(Step):
    unit: ClassVar[Unit] = "model"
    kind: ClassVar[str] = "planted_gen"
    summary: ClassVar[str] = "Echo the fields of a planted step for the generator tests."
    output_model: ClassVar[type[BaseModel]] = _Seen

    label: str
    count: int = 2
    ratio: float = Field(default=0.5, gt=0.0)
    inner: _Inner = _Inner()
    tags: tuple[str, ...] = ()

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Seen:
        return _Seen(label=self.label, count=self.count, ratio=self.ratio, door=door)


def _step(kind: str) -> type[Step]:
    return type(
        "_Named",
        (Step,),
        {
            "__module__": __name__,
            "__annotations__": {},
            "unit": "model",
            "kind": kind,
            "summary": "Named.",
            "output_model": _Seen,
        },
    )


@pytest.mark.structural
def test_the_committed_caches_are_current() -> None:
    assert gen_doors.run(("cli", "facade"), Mode.CHECK, registered_steps()) == []
    assert gen_doors.main(["--check"]) == 0
    assert gen_doors.main(["--target", "cli", "--check"]) == 0
    assert gen_doors.main(["--target", "prep", "--check"]) == 0


@pytest.mark.structural
def test_a_planted_step_makes_both_caches_stale() -> None:
    steps = (*registered_steps(), _Plant)
    stale = gen_doors.run(("cli", "facade"), Mode.CHECK, steps)
    assert stale == [
        "src/spectrafit/cli/_manifest.py is stale; run `uv run poe cli-manifest`",
        "src/spectrafit/_facade.py is stale; run `uv run poe facade`",
        "src/spectrafit/__init__.py is stale; run `uv run poe facade`",
    ]


def test_write_creates_the_files_and_then_they_are_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gen_doors, "MANIFEST_PATH", tmp_path / "cli" / "_manifest.py")
    monkeypatch.setattr(gen_doors, "FACADE_PATH", tmp_path / "_facade.py")
    monkeypatch.setattr(gen_doors, "ROOT_PATH", tmp_path / "__init__.py")
    monkeypatch.setattr(gen_doors, "REPO", tmp_path)
    (tmp_path / "cli").mkdir()
    assert gen_doors.run(("cli", "facade"), Mode.WRITE, (_Plant,)) == []
    written = (tmp_path / "_facade.py").read_text(encoding="utf-8")
    assert "def planted_gen(" in written
    root = (tmp_path / "__init__.py").read_text(encoding="utf-8")
    assert "    from spectrafit._facade import planted_gen as planted_gen\n" in root
    assert "    from spectrafit._facade import open_project as open_project\n" in root
    expected = (
        '__all__ = ["__version__", "init_project", "open_project", "planted_gen", "settings"]'
    )
    assert expected in root
    assert gen_doors.run(("cli", "facade"), Mode.CHECK, (_Plant,)) == []
    assert gen_doors.run(("cli", "facade"), Mode.WRITE, (_Plant,)) == []
    assert (tmp_path / "_facade.py").read_text(encoding="utf-8") == written


def test_the_rendered_facade_runs_its_step_from_the_notebook_door() -> None:
    source = gen_doors.formatted(gen_doors.render_facade((_Plant,)), gen_doors.FACADE_PATH)
    module = types.ModuleType("planted_facade")
    exec(compile(source, "planted_facade", "exec"), module.__dict__)  # noqa: S102  our own generated text
    function = module.__dict__["planted_gen"]
    assert function(label="a") == _Seen(label="a", count=2, ratio=0.5, door="notebook")
    assert function(label="b", count=4, ratio=2.0) == _Seen(
        label="b", count=4, ratio=2.0, door="notebook"
    )
    assert module.__dict__["__all__"] == ["init_project", "open_project", "planted_gen", "settings"]
    assert "    inner: _Inner | Unset = UNSET," in source
    assert "    tags: tuple[str, ...] = ()," in source


@pytest.mark.parametrize(
    "kind", ["fitting", "reading", "class", "open_project", "init_project", "settings"]
)
def test_a_kind_that_cannot_be_a_facade_name_is_refused(kind: str) -> None:
    with pytest.raises(GenerationError, match=f"the step kind {kind!r} cannot be a name"):
        gen_doors.render_facade((_step(kind),))


def test_main_reports_a_refused_step(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gen_doors, "registered_steps", lambda: (_step("open_project"),))
    assert gen_doors.main(["--target", "facade", "--check"]) == 1
    assert capsys.readouterr().err.startswith("gen_doors: the step kind 'open_project'")


@pytest.mark.structural
def test_main_reports_each_stale_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gen_doors, "registered_steps", lambda: (*registered_steps(), _Plant))
    assert gen_doors.main(["--check"]) == 1
    assert capsys.readouterr().err.count("is stale") == 3


PLANTED_FILTER: Final = '''\
"""A filter in one new module of the prepare unit."""

from functools import partial
from typing import ClassVar, Literal, override

from pydantic import BaseModel

from spectrafit.prep.base import PrepPreview, preview
from spectrafit.prep.time import ShiftT0
from spectrafit.project.hashing import ContentHash
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

Alias = ShiftT0


@register_step
class PlantedOffset(Step):
    """Add a constant."""

    unit: ClassVar[Unit] = "prepare"
    kind = "planted_offset"
    summary = "Add a constant to a stored signal."
    output_model: ClassVar[type[BaseModel]] = PrepPreview

    step: Literal["planted_offset"] = "planted_offset"
    source: ContentHash
    offset: float

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PrepPreview:
        raise NotImplementedError


class NoStep(BaseModel):
    """A model that is no PrepStep."""
'''


@pytest.fixture
def planted_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put one filter module into the prepare unit and point the generator at copies.

    Args:
        tmp_path (Path): Holds the module and the copies of the generated files.
        monkeypatch (pytest.MonkeyPatch): Takes the module out of the unit and the registry
            again.

    Returns:
        Path: The folder that stands for the repository.
    """
    monkeypatch.setattr("spectrafit.steps._REGISTRY", {s.kind: s for s in registered_steps()})
    unit = tmp_path / "unit"
    unit.mkdir()
    (unit / "planted_offset.py").write_text(PLANTED_FILTER, encoding="utf-8")
    monkeypatch.setattr(spectrafit.prep, "__path__", [*spectrafit.prep.__path__, str(unit)])
    monkeypatch.setitem(sys.modules, "spectrafit.prep.planted_offset", types.ModuleType("gone"))
    monkeypatch.delitem(sys.modules, "spectrafit.prep.planted_offset")
    monkeypatch.setattr(spectrafit.prep, "planted_offset", None, raising=False)
    generated_files = {
        "MANIFEST_PATH": gen_doors.MANIFEST_PATH,
        "FACADE_PATH": gen_doors.FACADE_PATH,
        "ROOT_PATH": gen_doors.ROOT_PATH,
        "UNION_PATH": gen_doors.UNION_PATH,
        "CHAPTER_PATH": gen_doors.CHAPTER_PATH,
    }
    for name, source in generated_files.items():
        copy = tmp_path / source.relative_to(gen_doors.REPO)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(source.read_bytes())
        monkeypatch.setattr(gen_doors, name, copy)
    monkeypatch.setattr(gen_doors, "REPO", tmp_path)
    return tmp_path


def _import_planted() -> None:
    """Import the planted module from the unit's path, without a file name.

    coverage measures every module named ``spectrafit.*``; with a file name it would record a file
    that is gone when the report is made, and the report of the whole run would fail.
    """
    name = "spectrafit.prep.planted_offset"
    spec = importlib.util.find_spec(name)
    assert spec is not None
    assert spec.origin is not None
    module = types.ModuleType(name)
    sys.modules[name] = module
    text = Path(spec.origin).read_text(encoding="utf-8")
    exec(compile(text, "<planted>", "exec"), module.__dict__)  # noqa: S102  our own planted text


@pytest.mark.structural
def test_one_new_module_and_a_run_of_the_generator_put_a_filter_into_every_cache(
    planted_filter: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither the union nor the manual needs an edit by hand."""
    _import_planted()
    assert gen_doors.main(["--check"]) == 1
    assert capsys.readouterr().err.count("is stale") == 5
    assert gen_doors.main([]) == 0
    assert gen_doors.main(["--check"]) == 0
    assert capsys.readouterr().err == ""
    source = planted_filter / "src" / "spectrafit"
    assert "planted_offset" in (source / "cli" / "_manifest.py").read_text(encoding="utf-8")
    assert "def planted_offset(" in (source / "_facade.py").read_text(encoding="utf-8")
    chapter = (planted_filter / "docs" / "manual" / "prepare.md").read_text(encoding="utf-8")
    assert "- `sf prepare planted-offset`: " in chapter

    union = types.ModuleType("planted_union")
    text = (source / "prep" / "union.py").read_text(encoding="utf-8")
    exec(compile(text, "planted_union", "exec"), union.__dict__)  # noqa: S102  our own generated text
    toml = f'source = "sha256:{"ab" * 32}"\n'
    read = union.__dict__["load_step_toml"]
    assert read(f'step = "planted_offset"\noffset = 2.5\n{toml}').offset == 2.5
    assert read(f'step = "shift_t0"\nshift_ps = 0.5\n{toml}').shift_ps == 0.5


def _filter(kind: str, summary: str, unit: Unit = "prepare") -> type[Step]:
    return type("_Filter", (_Plant,), {"kind": kind, "summary": summary, "unit": unit})


CHAPTER: Final = (
    "# Prepare\n\n- `sf prepare gone`: old.\n- `sf prepare mask`: words by hand.\n\nThe end.\n"
)


def test_the_chapter_keeps_its_words_gains_a_new_command_and_loses_a_removed_one() -> None:
    steps = [
        _filter("mask", "Mask points."),
        _filter("level", "Take a level off (constant); more."),
        _filter("smooth_it", "Smooth."),
        _filter("fit", "Fit a signal.", "fit"),
    ]
    assert gen_doors.render_chapter(steps, CHAPTER) == (
        "# Prepare\n\n- `sf prepare level`: take a level off.\n"
        "- `sf prepare mask`: words by hand.\n- `sf prepare smooth-it`: smooth.\n\nThe end.\n"
    )


def test_a_chapter_without_a_command_list_is_refused() -> None:
    with pytest.raises(GenerationError, match="lists no command"):
        gen_doors.render_chapter([_filter("mask", "Mask points.")], "# Prepare\n")


def test_the_union_holds_the_registered_prep_steps_and_the_two_slots() -> None:
    kinds = [step_cls.kind for step_cls in gen_doors.prep_steps()]
    registered = {step_cls.kind for step_cls in registered_steps() if step_cls.unit == "prepare"}
    assert kinds == sorted(registered | {"chirp_correct", "subtract_background"})


def test_the_union_keeps_what_is_not_generated() -> None:
    current = (
        '"""Doc."""\n\nfrom spectrafit.prep.old import Old\nimport os\n\n'
        "type PrepStepSpec = Old\n\n\ndef kept() -> None:\n    pass\n"
    )
    assert gen_doors.render_union((_Plant, _step("other")), current) == (
        f'"""Doc."""\n\nfrom {__name__} import _Plant\nfrom {__name__} import _Named\nimport os\n\n'
        "type PrepStepSpec = Annotated[\n    _Plant\n    | _Named,\n"
        '    Field(discriminator="step"),\n]\n\n\ndef kept() -> None:\n    pass\n'
    )


@pytest.mark.parametrize(
    "current", ["type PrepStepSpec = int\n", "from spectrafit.prep.old import Old\n", ""]
)
def test_a_union_module_without_its_two_places_is_refused(current: str) -> None:
    with pytest.raises(GenerationError, match="no step import or no type alias PrepStepSpec"):
        gen_doors.render_union((_Plant,), current)


def test_two_members_of_one_class_name_are_refused() -> None:
    with pytest.raises(GenerationError, match="have the same class name"):
        gen_doors.render_union((_step("one"), _step("two")), "")


type _Alias = Annotated[str, Field(min_length=1)]


@pytest.mark.parametrize(
    ("annotation", "text", "imports"),
    [
        (str, "str", set()),
        (None, "None", set()),
        (type(None), "None", set()),
        (int | None, "int | None", set()),
        (typing.Optional[float], "float | None", set()),  # noqa: UP045  the typing.Union origin
        (Literal["a", "b"], "Literal['a', 'b']", {("typing", "Literal")}),
        (tuple[int, ...], "tuple[int, ...]", set()),
        (tuple[int, str], "tuple[int, str]", set()),
        (Annotated[int, "meta"], "int", set()),
        (_Alias, "_Alias", {(__name__, "_Alias")}),
        (ContentHash, "ContentHash", {("spectrafit.project.hashing", "ContentHash")}),
        (_Inner, "_Inner", {(__name__, "_Inner")}),
        (
            ReportedPreview[SmoothReport],
            "ReportedPreview[SmoothReport]",
            {
                ("spectrafit.prep.base", "ReportedPreview"),
                ("spectrafit.prep.smooth", "SmoothReport"),
            },
        ),
    ],
    ids=[
        "str",
        "none",
        "none-type",
        "union",
        "optional",
        "literal",
        "tuple-of-any-length",
        "tuple-fixed",
        "annotated",
        "local-alias",
        "content-hash",
        "model",
        "generic-model",
    ],
)
def test_a_type_is_written_with_its_imports(
    annotation: object, text: str, imports: set[tuple[str, str]]
) -> None:
    assert render_type(annotation) == Rendered(text=text, imports=frozenset(imports))


@pytest.mark.parametrize("annotation", [list[int], dict[str, int], "str"], ids=str)
def test_an_unknown_form_is_refused(annotation: object) -> None:
    with pytest.raises(GenerationError, match="cannot write the type"):
        render_type(annotation)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "None"),
        (True, "True"),
        (3, "3"),
        ("s", "'s'"),
        (1.5, "1.5"),
        (math.inf, None),
        (math.nan, None),
        ((), "()"),
        ((1,), None),
        (_Inner(), None),
    ],
    ids=str,
)
def test_only_a_plain_literal_default_is_written(value: object, expected: str | None) -> None:
    assert gen_doors.literal_default(value) == expected


@pytest.mark.parametrize("length", [5, 80, 400])
def test_a_long_string_is_split_into_parts_that_join_to_it(length: int) -> None:
    text = " ".join(f"w{i}" for i in range(length))
    written = gen_doors.string_literal(text, 16)
    assert eval(written) == text  # noqa: S307  our own literal text
    assert all(len(line) <= 100 for line in written.splitlines())
    assert written.startswith("(") == (len(repr(text)) > 96 - 16)


def test_ruff_refusing_the_source_is_a_generation_error() -> None:
    with pytest.raises(GenerationError, match="cannot process the generated"):
        gen_doors.formatted("def (:\n", gen_doors.FACADE_PATH)


def test_a_type_alias_without_a_module_is_refused() -> None:
    namespace: dict[str, object] = {"typing": typing}
    exec("Orphan = typing.TypeAliasType('Orphan', int)", namespace)  # noqa: S102  # no `__name__`: no module
    with pytest.raises(GenerationError, match="the type alias Orphan has no module"):
        render_type(namespace["Orphan"])


def _a_name() -> str:
    """Return a plain string, so that it can be cast to a target.

    Returns:
        A name that is no target.
    """
    return "mcp"


def test_a_target_this_generator_does_not_know_is_refused() -> None:
    unknown = cast("Target", _a_name())
    with pytest.raises(AssertionError):
        generated(unknown, [])
    with pytest.raises(AssertionError):
        gen_doors._task(unknown)  # noqa: SLF001  # the private name of the poe task


def test_a_step_field_named_project_is_refused() -> None:
    clashing = type(
        "_Clash",
        (Step,),
        {
            "__module__": __name__,
            "__annotations__": {"project": str},
            "project": "x",
            "unit": "model",
            "kind": "clashing_project",
            "summary": "Takes the facade keyword as a field.",
            "output_model": _Seen,
        },
    )
    with pytest.raises(GenerationError, match="the field 'project' of clashing_project"):
        gen_doors.render_facade((clashing,))
