"""Porcelain output holds no hash and no ULID.

The identifier pattern is one function, `shows_an_identifier`: a hash-shaped hex run (12 or more
lowercase hex digits holding at least one letter a-f, so a run of plain decimal digits does not
match), a 26-character ULID, or ``sha256:``. The ULID pattern, as written, also
matches a run of 26 or more decimal digits. This file applies it to the CLI human output of a
synthetic project (every command here runs against a real project folder) and shows that a hash
planted in a CLI line makes it fire, while one planted in a notebook view is hidden.

The notebook views of the real result types are swept in `tests/test_notebook_no_hashes.py`.
There is one exception: the notebook promote display and the CLI ``promote-code`` preview show the
proposal's sha256, so that the user can check what they approve. Only the checks of those two
outputs pass the proposal's digest to `shows_an_identifier`; the tests below run both real outputs,
find that they hold the digest and nothing else, and find that the same digest in any other output
still fires.

One more line may name an id: after a recorded fit, the command that stores its result. Its check
takes out exactly that command with the id of that result, and every other id still fires.
"""

import hashlib
import importlib
import io
import json
import re
import sys
from pathlib import Path
from typing import ClassVar, Final, Literal, get_args, override

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError
from tests.prep_signals import raw

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, build_cli, run_cli
from spectrafit.fitting.spectrum_names import short_id
from spectrafit.notebook import Row, View, mime_bundle, register_view
from spectrafit.notebook._render import hdf5_explain_view
from spectrafit.project.approval import HumanApproval
from spectrafit.project.operations import commit_step
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.reading.columns import ColumnsOptions
from spectrafit.reading.nexus import Hdf5Attribute, Hdf5Explain, Hdf5Node
from spectrafit.steps import Door, FetchDocument, Step, Unit
from spectrafit.steps.paths import PathPolicy

HEX: Final = re.compile(r"(?=[0-9]*[a-f])[0-9a-f]{12,}")
ULID: Final = re.compile(r"[0-9A-HJKMNP-TV-Z]{26}")
SHA: Final = re.compile(r"sha256:")
DIGEST: Final = re.compile(r"[0-9a-f]{64}")
SMOOTH: Final = '{"method": "gaussian", "sigma_points": 1.5}'
CODE: Final = "def f(x):\n    return x + 1\n"

PromoteOutput = Literal["promote_display", "promote_code_preview"]
"""The two outputs of the named exception; no other output may name one."""


class PromoteException(BaseModel):
    """The named exception to the no-identifier rule for one promote output.

    Attributes:
        output (PromoteOutput): The promote display or the promote-code preview.
        digest (str): The proposal's sha256 that the output shows, 64 lowercase hex digits.
    """

    output: PromoteOutput
    digest: str


def _without_the_proposal_digest(text: str, digest: str) -> str:
    """Replace a proposal's sha256, with a ``sha256:`` label in front of it, by a marker.

    The label may be separated from the digest by white space or markup tags, as in
    ``sha256: <code>...</code>``; any other ``sha256:`` stays and still fires.

    Args:
        text (str): The output of a promote display or a promote-code preview.
        digest (str): The proposal's sha256, 64 lowercase hex digits.

    Returns:
        str: The text with every occurrence of the digest and its label replaced.

    Raises:
        ValueError: The digest is not 64 lowercase hex digits.
    """
    if DIGEST.fullmatch(digest) is None:
        problem = f"a proposal digest is 64 lowercase hex digits, not {digest!r}"
        raise ValueError(problem)
    return re.sub(rf"(?:sha256:(?:\s|<[^>]*>)*)?{digest}", "<proposal sha256>", text)


def shows_an_identifier(text: str, *, exception: PromoteException | None = None) -> bool:
    """Tell whether a porcelain text matches the identifier pattern.

    Args:
        text (str): The porcelain output.
        exception (PromoteException | None): Given only for the promote display and the
            promote-code preview: the proposal's sha256 that the output may show, which is
            not counted together with its ``sha256:`` label. None for every other
            output.

    Returns:
        bool: True when, apart from the excepted digest, it holds a run of 12 or more lowercase
            hex digits with at least one letter a-f, a 26-character ULID or ``sha256:``.
    """
    if exception is not None:
        text = _without_the_proposal_digest(text, exception.digest)
    return any(pattern.search(text) for pattern in (HEX, ULID, SHA))


def _without_the_commit_line_id(text: str, result_id: str) -> str:
    """Replace the id of a fit's result in the line that stores it by a marker.

    Args:
        text (str): The output of ``sf fit fit`` or ``sf fit joint``.
        result_id (str): The content id of the result the fit gave.

    Returns:
        str: The text; the same id in any other line stays.
    """
    command = "next: sf project commit --target "
    line = rf"^{re.escape(command + result_id)}(?=$| --project )"
    return re.sub(line, f"{command}<result>", text, flags=re.MULTILINE)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """An empty folder named ``project`` for a synthetic project.

    Returns:
        Path: The folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


def _stored(root: Path) -> str:
    init_project(root)
    axis = np.arange(100.0)
    values = 5.0 + 80.0 * np.exp(-0.5 * ((axis - 30.0) / 3.0) ** 2)
    values += 50.0 * np.exp(-0.5 * ((axis - 70.0) / 3.0) ** 2)
    return open_project(root, policy=PathPolicy.LOCATE).store.put(raw(axis, values, np.ones(100)))


def _porcelain(capsys: pytest.CaptureFixture[str], root: Path, *args: str) -> str:
    """Run an `sf` command and return its standard output, the folder's path left out.

    The folder is the user's own path, not an identifier of the record, so it is replaced
    before the patterns are applied.

    Args:
        capsys (pytest.CaptureFixture[str]): Captures the output.
        root (Path): The project folder.
        *args (str): The command line after ``sf``.

    Returns:
        str: Standard output.
    """
    code = run_cli(app, list(args))
    captured = capsys.readouterr()
    assert (code, captured.err) == (codes.OK, "")
    return captured.out.replace(str(root.resolve()), "<project>")


def test_the_cli_porcelain_of_a_synthetic_project_shows_no_hash_and_no_ulid(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _stored(root)
    model = json.dumps(
        {
            "components": [
                {
                    "kind": "gaussian",
                    "id": "p1",
                    "amplitude": {"value": 80.0},
                    "center": {"value": 30.0},
                    "sigma": {"value": 3.0, "min": 0.01},
                }
            ]
        }
    )
    bound = ["--project", str(root)]
    commands = [
        ["project", "show", *bound],
        ["prepare", "smooth", "--source", source, "--method", SMOOTH, *bound, "--dry-run"],
        ["prepare", "smooth", "--source", source, "--method", SMOOTH, *bound, "--yes"],
        ["fit", "seed-peaks", "--source", source, *bound],
        ["fit", "fit", "--source", source, "--model", model, *bound, "--yes"],
        ["model", "expression-check", "--expression", "a + b"],
    ]
    shown = [_porcelain(capsys, root, *command) for command in commands]
    assert all(line.strip() for line in shown)
    result_id = json.loads(_porcelain(capsys, root, *commands[4], "--json"))["result_id"]
    fit = shown[4]
    assert shows_an_identifier(fit)
    assert fit.count(result_id) == 1
    shown[4] = _without_the_commit_line_id(fit, result_id)
    assert [text for text in shown if shows_an_identifier(text)] == []
    assert "committed" in shown[2]
    assert "recorded as operation" in shown[4]


def test_a_joint_fit_names_its_result_only_in_the_line_that_stores_it(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    init_project(root)
    options = ColumnsOptions(axis_unit="eV", value_unit="counts").model_dump_json()
    noise = np.random.default_rng(9)
    ids: list[str] = []
    for name, height in (("a", 80.0), ("b", 60.0)):
        x = np.arange(100.0)
        y = height * np.exp(-0.5 * ((x - 30.0) / 3.0) ** 2) + noise.normal(0.0, 1.0, x.size)
        rows = (f"{e:.1f},{v:.6f}" for e, v in zip(x, y, strict=True))
        (root / f"{name}.csv").write_text("\n".join(["energy,counts", *rows]) + "\n", "utf-8")
        command = ["read", "read", "--path", f"{name}.csv", "--project", str(root)]
        command += ["--options", options]
        read = json.loads(_porcelain(capsys, root, *command, "--yes", "--json"))
        ids += read["planned"]["documents"]
    peak = {
        "kind": "gaussian",
        "id": "p1",
        "amplitude": {"value": 70.0},
        "center": {"value": 30.0},
        "sigma": {"value": 3.0, "min": 0.01},
    }
    model = json.dumps({"components": [peak]})
    command = ["fit", "joint", "--sources", json.dumps(ids), "--model", model]
    command += ["--project", str(root)]
    planned = _porcelain(capsys, root, *command, "--dry-run")
    assert not shows_an_identifier(planned)
    result_id = json.loads(_porcelain(capsys, root, *command, "--yes", "--json"))["result_id"]
    shown = _porcelain(capsys, root, *command, "--yes")
    assert shown.count(result_id) == 1
    assert not shows_an_identifier(_without_the_commit_line_id(shown, result_id))


def test_only_the_line_that_stores_a_fit_may_name_the_id_of_its_result() -> None:
    result_id = "sha256:" + "ab" * 32
    line = f"next: sf project commit --target {result_id}"
    for allowed in (line, f"{line} --project <project>", f"fit fit: recorded\n{line}\n"):
        assert not shows_an_identifier(_without_the_commit_line_id(allowed, result_id))
    other = "sha256:" + "cd" * 32
    for text in (
        f"fit fit: recorded {result_id}",
        f"next: sf show result --target {result_id}",
        f"{line}{'ef' * 4}",
        f"{line}\nsource {result_id}",
        f"next: sf project commit --target {other}",
    ):
        assert shows_an_identifier(_without_the_commit_line_id(text, result_id))


class _PlantedOutput(BaseModel):
    """The output of the planted Step: a class whose name is a run of hex digits."""


_PlantedHex = type("a0123456789abcdef", (_PlantedOutput,), {})


class _PlantedStep(Step):
    unit: ClassVar[Unit] = "model"
    kind: ClassVar[str] = "planted_hash"
    summary: ClassVar[str] = "Return an output whose class name is a hash."
    output_model: ClassVar[type[BaseModel]] = _PlantedHex

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        return _PlantedHex()


def test_a_hash_planted_in_the_cli_porcelain_line_is_found(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(build_cli([_PlantedStep]), ["model", "planted-hash"])
    out = capsys.readouterr().out
    assert code == codes.OK
    assert "a0123456789abcdef" in out
    assert shows_an_identifier(out)


class _PlantedNote(BaseModel):
    """A result whose notebook view is given a hash: the planted violation.

    Attributes:
        digest (str): The planted text.
    """

    digest: str


def _planted_view(note: _PlantedNote) -> View:
    return View(title="note", rows=(Row(label="digest", text=note.digest),))


@pytest.mark.parametrize(
    "planted", ["sha256:" + "ab" * 32, "ab" * 32, "01ARZ3NDEKTSV4RRFFQ69G5FAV"]
)
def test_a_hash_planted_in_a_notebook_view_is_hidden_in_plain_and_html(planted: str) -> None:
    register_view(_PlantedNote, _planted_view)
    bundle = mime_bundle(_PlantedNote(digest=planted))
    assert bundle is not None
    assert shows_an_identifier(planted)
    assert planted not in bundle.plain
    assert planted not in bundle.html
    assert not shows_an_identifier(bundle.plain)
    assert not shows_an_identifier(bundle.html)


def test_the_pattern_passes_a_plain_line() -> None:
    assert not shows_an_identifier("project <project> (from --project)")
    assert not shows_an_identifier("prepare smooth: committed (Report) as operation 1")


@pytest.mark.parametrize(
    "text",
    [
        "wrote 123456789012 bytes",
        "seed 20261210123456789",
        "abcdef01234",
        "123456789012g",
        "deadbeef 1234",
    ],
)
def test_a_decimal_run_or_a_short_hex_run_is_not_hash_shaped(text: str) -> None:
    assert not shows_an_identifier(text)


def test_a_decimal_run_of_any_length_is_not_hash_shaped() -> None:
    assert HEX.search("0" * 64) is None
    assert ULID.search("0" * 26) is not None


@pytest.mark.parametrize(
    "text",
    [
        "a12345678901",
        "12345a678901",
        "12345678901a",
        "wrote 123456789012 bytes to 0123456789abcdef",
        "0123456789012345678f",
    ],
)
def test_twelve_hex_digits_with_one_letter_anywhere_are_hash_shaped(text: str) -> None:
    assert shows_an_identifier(text)


@given(st.text(alphabet="0123456789 ", max_size=200))
def test_text_of_decimal_digits_never_holds_a_hash_shaped_run(text: str) -> None:
    assert HEX.search(text) is None


@given(
    st.text(alphabet="0123456789abcdef", min_size=11, max_size=80),
    st.sampled_from("abcdef"),
    st.integers(min_value=0),
)
def test_a_hex_run_of_twelve_or_more_with_a_letter_always_shows_an_identifier(
    run: str, letter: str, at: int
) -> None:
    cut = at % (len(run) + 1)
    assert shows_an_identifier(f"id {run[:cut]}{letter}{run[cut:]} shown")


def _proposed(project: ProjectSession) -> str:
    """Store a proposal whose code holds no hex run and return its sha256.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        str: The proposal's sha256, computed here from the code.
    """
    step = ProposeCode(code=CODE, missing_kind="probe_reader")
    commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=project,
        gate=None,
        door="library",
    )
    return hashlib.sha256(CODE.encode()).hexdigest()


class _Terminal(io.StringIO):
    """Standard input of a person at a terminal who answers the prompt."""

    @override
    def isatty(self) -> bool:
        return True


def _promote_code_preview(
    project: ProjectSession,
    proposal_id: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> str:
    """Run ``sf project promote-code`` at a pretended terminal, decline, and return its output.

    Args:
        project (ProjectSession): The bound project.
        proposal_id (str): The proposal to show.
        monkeypatch (pytest.MonkeyPatch): Puts a terminal in front of the command.
        capsys (pytest.CaptureFixture[str]): Captures the output.

    Returns:
        str: Standard output: the preview and the prompt; the folder's path left out.
    """
    monkeypatch.setattr(sys, "stdin", _Terminal("n\n"))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    root = project.project.root
    command = ["project", "promote-code", proposal_id, "--to", "helper", "--project", str(root)]
    code = run_cli(app, command)
    captured = capsys.readouterr()
    assert code == codes.NOT_PERMITTED, captured.err
    assert not (root / "procedures" / "helper.py").exists()
    return captured.out.replace(str(root.resolve()), "<project>").replace(str(root), "<project>")


def _promote_display_texts(
    project: ProjectSession, proposal_id: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, ...]:
    """Render the notebook promote display in a pretended kernel and return what it shows.

    Args:
        project (ProjectSession): The bound project.
        proposal_id (str): The proposal to show.
        monkeypatch (pytest.MonkeyPatch): Pretends a running IPython kernel.

    Returns:
        tuple[str, ...]: The ``repr``, the ``text/plain`` and ``text/html`` fallbacks, and the
            synced texts the widget front end shows (target, sha256, numbered lines, command).
    """
    display = importlib.import_module("spectrafit.project.promote_display")
    monkeypatch.setattr(display, "_in_kernel", lambda: True)
    view = display.promote_display(project, proposal_id, "helper")
    bundle = view._repr_mimebundle_()
    assert bundle is not None
    state = view.widget.get_state()
    shown = tuple(str(state[name]) for name in ("target", "sha256", "lines", "cli_command"))
    return (repr(view), str(bundle[0]["text/plain"]), str(bundle[0]["text/html"]), *shown)


def test_the_promote_code_preview_shows_the_proposal_sha256_and_no_other_identifier(
    mcp_project: ProjectSession,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    digest = _proposed(mcp_project)
    out = _promote_code_preview(mcp_project, digest, monkeypatch, capsys)
    excepted = PromoteException(output="promote_code_preview", digest=digest)
    assert digest in out
    assert not shows_an_identifier(out, exception=excepted)
    assert shows_an_identifier(out)
    assert shows_an_identifier(out + "\nrun 0123456789abcdef", exception=excepted)
    assert shows_an_identifier(out + "\n01ARZ3NDEKTSV4RRFFQ69G5FAV", exception=excepted)


def test_the_promote_display_shows_the_proposal_sha256_and_no_other_identifier(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _proposed(mcp_project)
    texts = _promote_display_texts(mcp_project, digest, monkeypatch)
    excepted = PromoteException(output="promote_display", digest=digest)
    assert all(digest in text for text in texts if "sha256" in text)
    assert [text for text in texts if shows_an_identifier(text, exception=excepted)] == []
    assert shows_an_identifier(texts[0])
    assert shows_an_identifier(texts[0] + " sha256: unlabelled", exception=excepted)
    assert shows_an_identifier(texts[2] + "<p>" + "ab" * 6 + "</p>", exception=excepted)


def test_the_proposal_sha256_in_any_other_output_still_fires() -> None:
    digest = hashlib.sha256(CODE.encode()).hexdigest()
    assert shows_an_identifier(f"fit fit: committed, source {digest}")
    assert shows_an_identifier(f"sha256 {digest}")


def test_the_exception_takes_only_a_sha256_and_names_only_the_two_promote_outputs() -> None:
    with pytest.raises(ValueError, match="64 lowercase hex digits"):
        shows_an_identifier("x", exception=PromoteException(output="promote_display", digest="ab"))
    assert set(get_args(PromoteOutput)) == {"promote_display", "promote_code_preview"}
    with pytest.raises(ValidationError, match="promote_display"):
        PromoteException.model_validate({"output": "cli", "digest": "0" * 64})


@pytest.mark.parametrize(
    "quotes", ["``", "\u2018\u2019", "\u201c\u201d", "\u201e\u201c", "\u00ab\u00bb"]
)
@pytest.mark.parametrize(
    "planted", ["sha256:" + "ab" * 32, "ab" * 32, "01JC5Z7V9M3Q8R2T4W6X0Y1ZAB"]
)
def test_an_identifier_in_quotes_stands_alone(quotes: str, planted: str) -> None:
    """The quotes of notes and Markdown delimit an identifier like a blank does."""
    for start in (0, 40, 70):
        text = f"{'w' * start} {quotes[0]}{planted}{quotes[1]} tail"
        node = Hdf5Node(
            path="/entry", kind="group", attributes=(Hdf5Attribute(name="note", value=text),)
        )
        view = hdf5_explain_view(Hdf5Explain(n_bytes=1, nodes=(node,), signals=()))
        assert view.rows[-1].text == f"{'w' * start} {quotes[0]}\u2026{quotes[1]} tail"


@pytest.mark.parametrize("prefix", ["", "sha256:"])
@pytest.mark.parametrize("start", [0, 10, 40, 60, 79, 80, 200])
def test_a_digest_in_a_long_file_attribute_is_hidden_before_the_text_is_cut(
    prefix: str, start: int
) -> None:
    """A cut through a digest must not leave its first 32 to 47 digits in the view."""
    digest = prefix + hashlib.sha256(b"raw").hexdigest()
    text = f"{'w' * start} {digest} {'tail ' * 20}"
    node = Hdf5Node(
        path="/entry", kind="group", attributes=(Hdf5Attribute(name="note", value=text),)
    )
    view = hdf5_explain_view(Hdf5Explain(n_bytes=1, nodes=(node,), signals=()))
    shown = json.dumps([row.text for row in view.rows])
    assert HEX.search(shown) is None
    assert SHA.search(shown) is None


def test_signals_without_a_label_are_named_by_their_place_in_the_command(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    init_project(root)
    store = open_project(root, policy=PathPolicy.LOCATE).store
    x = np.arange(100.0)
    noise = np.random.default_rng(9)
    shape = np.exp(-0.5 * ((x - 30.0) / 3.0) ** 2)
    ids = sorted(
        (
            store.put(raw(x, height * shape + noise.normal(0.0, 1.0, x.size), np.ones(x.size)))
            for height in (80.0, 60.0)
        ),
        reverse=True,
    )
    peak = {
        "kind": "gaussian",
        "id": "p1",
        "amplitude": {"value": 70.0},
        "center": {"value": 30.0},
        "sigma": {"value": 3.0, "min": 0.01},
    }
    command = ["fit", "joint", "--sources", json.dumps(ids), "--project", str(root)]
    command += ["--model", json.dumps({"components": [peak]}), "--yes"]
    result_id = json.loads(_porcelain(capsys, root, *command, "--json"))["result_id"]
    fitted = _porcelain(capsys, root, *command)
    assert "s0 (signal 2 of --sources)" in fitted
    assert "s1 (signal 1 of --sources)" in fitted
    assert not shows_an_identifier(_without_the_commit_line_id(fitted, result_id))
    listed = root / "ids.json"
    listed.write_text(json.dumps(ids), encoding="utf-8")
    command[command.index("--sources") + 1] = f"@{listed}"
    from_a_file = _porcelain(capsys, root, *command)
    for place, signal in enumerate(sorted(ids)):
        assert f"s{place} (content id {short_id(signal)})" in from_a_file
