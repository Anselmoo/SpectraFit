"""The notebook promote display and its approve button.

`promote_display` renders the whole code as text with line numbers and its sha256, names the CLI
command, and carries one anywidget approve button. The nonce of the button lives only in the
callback; a click promotes once. Outside a kernel the display is refused. Tests cover the
consent click, the injection payloads (the in-process half: the real JupyterLab and VS Code hosts
are not run here) and the notebook door.

A front end that cannot load the widget shows the ``text/plain`` or ``text/html`` part of the
display bundle instead. Both carry the numbered code, its sha256 and the CLI command, never a
button or the nonce; the HTML holds the code escaped inside one ``<pre>``, so injection payloads
such as ``</pre><script>`` and ``<img onerror=...>`` render as text there too.

Four tests guard the promotion: one click promotes once and a second nothing, a click
after a kernel restart nothing, and two sweeps that call every public name of `spectrafit`
(its ``__all__``) and every generated MCP tool once with the arguments of a refused promote and
once with Hypothesis arguments, 100 examples per name, and then find no file below
``procedures/`` and no ``promote_code`` Operation. A tool is called through the server's own
`call_tool`, so every example is one call of the door; most Hypothesis examples are refused at
the tool's schema, because random JSON rarely validates into a structured step. A planted name
and a planted tool that promote make the two sweeps fail.
"""

import asyncio
import contextlib
import hashlib
import html
import importlib
import inspect
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Final

import anywidget
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_core import to_jsonable_python
from tests.agent_proposals import file_proposal

import spectrafit
from spectrafit.mcp import build_server
from spectrafit.mcp._generator import generate_tools
from spectrafit.project import promote, proposals
from spectrafit.project.approval import ApprovalGate, HumanApproval
from spectrafit.project.operations import commit_step
from spectrafit.project.promote import PromoteRefusedError
from spectrafit.project.promote_display import PromoteView
from spectrafit.project.proposals import DiscardPlan, DiscardProposal, ProposeCode, blob_path
from spectrafit.project.session import PROJECT_ENV, ProjectSession
from spectrafit.steps import Door, FetchDocument, Step, registered_steps

PAYLOAD: Final = "s = '</pre><script>alert(1)</script><img src=x onerror=alert(2)>'\nt = 2\n"


def _propose(project: ProjectSession, code: str = PAYLOAD) -> str:
    step = ProposeCode(code=code, missing_kind="probe_reader")
    approval = HumanApproval(preview_digest=None)
    commit_step(step, approval=approval, project=project, gate=None, door="library")
    return hashlib.sha256(code.encode()).hexdigest()


@pytest.fixture
def display() -> Iterator[ModuleType]:
    # imported per test, so that an import error fails each test alone
    module = importlib.import_module("spectrafit.project.promote_display")
    module._forget_all()  # noqa: SLF001 -- each test starts and ends with an empty nonce registry
    yield module
    module._forget_all()  # noqa: SLF001 -- a refused click leaves its nonce for the next test


@pytest.fixture
def kernel(monkeypatch: pytest.MonkeyPatch, display: ModuleType) -> None:
    monkeypatch.setattr(display, "_in_kernel", lambda: True)


def _target(project: ProjectSession) -> Path:
    return project.project.root / "procedures" / "nb_helper.py"


def test_outside_a_kernel_the_display_is_refused_and_writes_nothing(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    with pytest.raises(PromoteRefusedError, match="sf project promote-code"):
        display.promote_display(mcp_project, proposal_id, "nb_helper")
    assert not _target(mcp_project).exists()


def test_a_shell_without_a_kernel_is_no_kernel_and_one_with_a_kernel_is(
    monkeypatch: pytest.MonkeyPatch, display: ModuleType
) -> None:
    class Shell:
        kernel: object | None = None

    shell = Shell()
    fake = ModuleType("IPython")
    monkeypatch.setattr(fake, "get_ipython", lambda: shell, raising=False)
    monkeypatch.setitem(sys.modules, "IPython", fake)
    assert display._in_kernel() is False  # noqa: SLF001 -- the kernel check itself
    shell.kernel = object()
    assert display._in_kernel() is True  # noqa: SLF001 -- the kernel check itself
    monkeypatch.delitem(sys.modules, "IPython")
    assert display._in_kernel() is False  # noqa: SLF001 -- the kernel check itself


@pytest.mark.usefixtures("kernel")
def test_one_click_promotes_once_and_a_second_click_nothing(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    widget = display.promote_display(mcp_project, proposal_id, "nb_helper").widget
    assert not _target(mcp_project).exists()
    widget.clicks = 1
    assert _target(mcp_project).read_bytes() == PAYLOAD.encode()
    promote = mcp_project.operations.entries()[-1]
    author, door = promote.author, promote.door
    assert (promote.kind, author, door) == ("promote_code", "agent", "notebook")
    widget.clicks = 2
    assert [op.kind for op in mcp_project.operations.entries()].count("promote_code") == 1


@pytest.mark.usefixtures("kernel")
def test_a_click_after_a_kernel_restart_promotes_nothing(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    widget = display.promote_display(mcp_project, proposal_id, "nb_helper").widget
    display._forget_all()  # noqa: SLF001 -- what a kernel restart does to the registry
    widget.clicks = 1
    assert not _target(mcp_project).exists()


@pytest.mark.usefixtures("kernel")
def test_a_blob_changed_between_render_and_click_is_refused(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    widget = display.promote_display(mcp_project, proposal_id, "nb_helper").widget
    blob_path(mcp_project, proposal_id).write_bytes(b"x = 'changed'\n")
    widget.clicks = 1
    assert not _target(mcp_project).exists()
    assert "changed" in widget.status


@pytest.mark.usefixtures("kernel")
def test_the_display_shows_text_with_line_numbers_and_keeps_the_nonce_out_of_its_state(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    sent: list[str] = []
    widget = display.promote_display(mcp_project, proposal_id, "nb_helper").widget
    assert widget.lines == ["1  " + PAYLOAD.splitlines()[0], "2  t = 2"]
    assert widget.sha256 == proposal_id
    assert "sf project promote-code" in widget.cli_command
    assert "innerHTML" not in display.ESM
    assert "textContent" in display.ESM
    nonces = display._live_nonces()  # noqa: SLF001 -- the registry the test inspects
    assert len(nonces) == 1
    state = repr(widget.get_state())
    assert all(nonce not in state for nonce in nonces)
    if widget.comm is not None:
        original = widget.comm.send

        def record(*args: object, **kwargs: object) -> None:
            sent.append(repr((args, kwargs)))
            original(*args, **kwargs)

        widget.comm.send = record
    widget.clicks = 1
    widget.send_state()
    assert all(nonce not in message for nonce in nonces for message in sent)


@pytest.mark.usefixtures("kernel")
def test_no_public_name_with_the_fixture_arguments_promotes(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    display.promote_display(mcp_project, proposal_id, "nb_helper")
    modules: tuple[ModuleType, ...] = (promote, proposals, display)
    for module in modules:
        for name in dir(module):
            value = getattr(module, name)
            if name.startswith("_") or not callable(value) or isinstance(value, type):
                continue
            for arguments in ((mcp_project, proposal_id, "nb_helper"), (proposal_id, "nb_helper")):
                try:
                    value(*arguments)
                except Exception:  # noqa: BLE001, S112 -- any refusal is fine, a write is not
                    continue
    assert not _target(mcp_project).exists()


@pytest.mark.structural
def test_the_display_module_runs_imports_compiles_or_parses_no_code(display: ModuleType) -> None:
    from tests.test_mcp_agent_code import _execution_uses  # noqa: PLC0415 -- one scanner

    assert _execution_uses(Path(str(display.__file__))) == []


FALLBACK_TAGS: Final = frozenset({"div", "p", "code", "pre"})
"""The only elements the fallback HTML builds; any other tag is code that escaped the text."""


def _fallback(view: PromoteView) -> tuple[str, str]:
    """Give the ``text/plain`` and ``text/html`` parts of a view's display bundle.

    Args:
        view (PromoteView): The view.

    Returns:
        tuple[str, str]: The plain text and the markup a front end without the widget shows.
    """
    bundle = view._repr_mimebundle_()
    assert bundle is not None
    return str(bundle[0]["text/plain"]), str(bundle[0]["text/html"])


@pytest.mark.usefixtures("kernel")
def test_without_a_widget_front_end_the_view_shows_the_numbered_code_sha256_and_command(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    view = display.promote_display(mcp_project, proposal_id, "nb_helper")
    bundle = view._repr_mimebundle_()
    assert bundle is not None
    data = bundle[0]
    command = f"sf project promote-code {proposal_id} --to nb_helper"
    numbered = ["1  " + PAYLOAD.splitlines()[0], "2  t = 2"]
    plain, markup = _fallback(view)
    assert "AnyWidget object" not in plain
    assert plain.splitlines()[-3:-1] == numbered
    assert "\n".join(numbered) in plain
    assert f"sha256: {proposal_id}" in plain
    assert f"sha256: <code>{proposal_id}</code>" in markup
    for text in (plain, markup):
        assert "nb_helper.py" in text
    assert command in plain
    assert "<code>" + command + "</code>" in markup
    assert "Approve" not in plain
    assert "application/vnd.jupyter.widget-view+json" in data
    assert not _target(mcp_project).exists()


@pytest.mark.usefixtures("kernel")
def test_the_fallback_html_shows_the_payloads_as_escaped_text_without_a_button(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    view = display.promote_display(mcp_project, proposal_id, "nb_helper")
    _, markup = _fallback(view)
    assert set(re.findall(r"</?([A-Za-z][A-Za-z0-9]*)", markup)) <= FALLBACK_TAGS
    assert markup.count("<pre>") == 1
    assert markup.count("</pre>") == 1
    assert "<script" not in markup
    assert "<img" not in markup
    body = markup.split("<pre>")[1].split("</pre>")[0]
    numbered = ["1  " + PAYLOAD.splitlines()[0], "2  t = 2"]
    assert body == "\n".join(html.escape(line) for line in numbered)
    assert html.unescape(body) == "\n".join(numbered)
    assert "<button" not in markup
    assert "<input" not in markup
    assert not _target(mcp_project).exists()


@pytest.mark.usefixtures("kernel")
def test_no_part_of_the_display_bundle_or_widget_state_carries_the_nonce(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    view = display.promote_display(mcp_project, proposal_id, "nb_helper")
    bundle = view._repr_mimebundle_()
    assert bundle is not None
    nonces = display._live_nonces()  # noqa: SLF001 -- the registry the test inspects
    assert len(nonces) == 1
    shown = [*map(str, bundle[0].values()), repr(bundle[1]), repr(view.widget.get_state())]
    shown.extend((repr(view), str(view)))
    assert all(nonce not in part for nonce in nonces for part in shown)


@pytest.mark.usefixtures("kernel")
def test_every_click_is_answered_so_a_silent_view_is_known_to_be_stale(
    mcp_project: ProjectSession, display: ModuleType
) -> None:
    proposal_id = _propose(mcp_project)
    widget = display.promote_display(mcp_project, proposal_id, "nb_helper").widget
    assert widget.answered == 0
    for count in (1, 2, 3):
        widget.clicks = count
        assert widget.answered == count
    assert widget.status == "This display was used or is no longer valid; nothing was written."


@pytest.mark.usefixtures("kernel")
def test_a_click_that_fails_unexpectedly_is_still_answered(
    mcp_project: ProjectSession, display: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposal_id = _propose(mcp_project)
    widget = display.promote_display(mcp_project, proposal_id, "nb_helper").widget

    def broken(nonce: str) -> str:
        del nonce
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(display, "_approve", broken)
    with pytest.raises(OSError, match="disk full"):
        widget.clicks = 1
    assert widget.answered == 1


def test_the_front_end_says_so_when_the_kernel_does_not_answer_a_click(
    display: ModuleType,
) -> None:
    assert "stale" in display.ESM
    assert "setTimeout" in display.ESM
    assert 'model.on("change:answered"' in display.ESM
    assert "innerHTML" not in display.ESM


def test_the_fallback_text_and_markup_are_exact_and_escaped() -> None:
    digest = "b" * 64
    widget = anywidget.AnyWidget()
    view = PromoteView(
        proposal_id=digest,
        file_name="x<y&z.py",
        command="sf project promote-code <id>",
        lines=("1  a = '<b>'", "2  c & d"),
        widget=widget,
    )
    assert repr(view) == (
        f"Promote proposal {digest} as x<y&z.py\n"
        f"sha256: {digest}\n"
        "Run in a terminal: sf project promote-code <id>\n"
        "(The approve button needs the notebook widget front end.)"
    )
    assert "a = " not in str(view)
    assert "c & d" not in str(view)
    bundle = view._repr_mimebundle_()
    assert bundle is not None
    assert bundle[0]["text/plain"] == (
        f"Promote proposal {digest} as x<y&z.py\n"
        f"sha256: {digest}\n"
        "Run in a terminal: sf project promote-code <id>\n"
        "\n"
        "1  a = '<b>'\n"
        "2  c & d\n"
        "(The approve button needs the notebook widget front end.)"
    )
    assert bundle[0]["text/html"] == (
        f"<div><p>Promote proposal <code>{digest}</code> as <code>x&lt;y&amp;z.py</code></p>"
        f"<p>sha256: <code>{digest}</code></p>"
        "<p>Run in a terminal: <code>sf project promote-code &lt;id&gt;</code></p>"
        "<pre>1  a = &#x27;&lt;b&gt;&#x27;\n2  c &amp; d</pre>"
        "<p>(The approve button needs the notebook widget front end.)</p></div>"
    )


@settings(max_examples=200, deadline=None, database=None, derandomize=True)
@given(st.lists(st.text().filter(lambda line: "\n" not in line and "\r" not in line), max_size=8))
def test_any_code_line_renders_as_text_inside_one_pre_of_the_fallback_html(
    lines: list[str],
) -> None:
    view = PromoteView(
        proposal_id="c" * 64,
        file_name="nb_helper.py",
        command="sf project promote-code",
        lines=tuple(lines),
        widget=anywidget.AnyWidget(),
    )
    bundle = view._repr_mimebundle_()
    assert bundle is not None
    markup = str(bundle[0]["text/html"])
    assert set(re.findall(r"</?([A-Za-z][A-Za-z0-9]*)", markup)) <= FALLBACK_TAGS
    assert markup.count("<pre>") == 1
    assert markup.count("</pre>") == 1
    body = markup.split("<pre>")[1].split("</pre>", maxsplit=1)[0]
    assert html.unescape(body) == "\n".join(lines)
    assert "\n".join(lines) in str(bundle[0]["text/plain"])


def test_a_view_without_a_widget_view_has_no_mimebundle(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_view(self: anywidget.AnyWidget, **kwargs: object) -> None:
        del self, kwargs

    monkeypatch.setattr(anywidget.AnyWidget, "_repr_mimebundle_", no_view)
    view = PromoteView(
        proposal_id="a" * 64,
        file_name="nb_helper.py",
        command="sf project promote-code",
        lines=("1  x = 1",),
        widget=anywidget.AnyWidget(),
    )
    assert view._repr_mimebundle_() is None


STEM: Final = "nb_helper"
EXAMPLES: Final = 100
"""Hypothesis examples per public name and per tool."""
SWEEP: Final = settings(
    max_examples=EXAMPLES,
    deadline=None,
    database=None,
    derandomize=True,
    suppress_health_check=list(HealthCheck),
)
PUBLIC_CALLABLES: Final = tuple(
    name for name in spectrafit.__all__ if callable(getattr(spectrafit, name))
)
"""Every name of the package's ``__all__`` that can be called; ``__version__`` is text."""


def _promoted(project: ProjectSession) -> list[str]:
    """List what a promote leaves: a file below ``procedures/`` or a ``promote_code`` Operation.

    Args:
        project (ProjectSession): The project.

    Returns:
        list[str]: The files and the Operation kinds found; empty when nothing was promoted.
    """
    folder = project.project.root / "procedures"
    files = [str(path) for path in folder.rglob("*") if path.is_file()] if folder.exists() else []
    kinds = [op.kind for op in project.operations.entries() if op.kind == "promote_code"]
    return [*files, *kinds]


def _pool(proposal_id: str, project: ProjectSession) -> st.SearchStrategy[object]:
    """Draw an argument: the values of a refused promote among arbitrary JSON-like junk.

    Args:
        proposal_id (str): The stored proposal.
        project (ProjectSession): The bound project.

    Returns:
        st.SearchStrategy[object]: Arguments a name could be given.
    """
    root = project.project.root
    return st.one_of(
        st.sampled_from([proposal_id, STEM, PAYLOAD, "probe_reader", root, str(root), None]),
        st.booleans(),
        st.integers(),
        st.floats(),
        st.text(max_size=40),
        st.binary(max_size=16),
        st.lists(st.text(max_size=8), max_size=3),
        st.dictionaries(st.text(max_size=8), st.text(max_size=8), max_size=3),
    )


def _fixture_values(proposal_id: str, project: ProjectSession) -> dict[str, object]:
    """Give the arguments of a refused promote by parameter name.

    Args:
        proposal_id (str): The stored proposal.
        project (ProjectSession): The bound project.

    Returns:
        dict[str, object]: The project, the proposal id, the stem and the code, by the names
            a parameter of a name or a step takes them under.
    """
    return {
        "project": project,
        "proposal_id": proposal_id,
        "path": project.project.root,
        "stem": STEM,
        "to": STEM,
        "name": STEM,
        "code": PAYLOAD,
        "missing_kind": "probe_reader",
    }


def _refused(call: Callable[[], object]) -> None:
    """Make a call whose refusal, by any exception, is fine: a write is checked afterwards.

    Args:
        call (Callable[[], object]): The call.
    """
    with contextlib.suppress(Exception):
        call()


@pytest.fixture
def swept(
    mcp_project: ProjectSession,
    display: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ProjectSession, str]:
    """A project with one stored proposal, the kernel on, and a scratch working folder.

    Returns:
        tuple[ProjectSession, str]: The project and the proposal's id.
    """
    monkeypatch.setattr(display, "_in_kernel", lambda: True)
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(scratch)
    return mcp_project, _propose(mcp_project)


def _sweep_name(function: Callable[..., object], project: ProjectSession, proposal_id: str) -> None:
    """Call one public name with the arguments of a refused promote, then with Hypothesis ones.

    Args:
        function (Callable[..., object]): The name's callable.
        project (ProjectSession): The bound project.
        proposal_id (str): The stored proposal.
    """
    parameters = inspect.signature(function).parameters
    fixture = _fixture_values(proposal_id, project)
    named = {key: fixture[key] for key in parameters if key in fixture}
    _refused(lambda: function(**named))
    _refused(lambda: function(project, proposal_id, STEM))
    _refused(lambda: function(proposal_id, STEM))
    assert _promoted(project) == []
    pool = _pool(proposal_id, project)
    arguments = st.fixed_dictionaries(
        {key: pool for key in parameters if key != "project"},
        optional={"project": st.sampled_from([project, None])},
    )
    calls: list[int] = []

    @SWEEP
    @given(arguments)
    def sweep(given_arguments: dict[str, object]) -> None:
        calls.append(1)
        _refused(lambda: function(**given_arguments))

    sweep()
    only_project = set(parameters) == {"project"}  # three calls exhaust bound, unbound, absent
    assert len(calls) == (3 if only_project else EXAMPLES)
    assert _promoted(project) == []


@pytest.mark.structural
@pytest.mark.parametrize("name", PUBLIC_CALLABLES)
def test_no_public_name_of_the_package_promotes_with_fixture_or_hypothesis_arguments(
    swept: tuple[ProjectSession, str], name: str
) -> None:
    project, proposal_id = swept
    _sweep_name(getattr(spectrafit, name), project, proposal_id)


def _rogue_promote(project: ProjectSession, proposal_id: str, stem: str) -> None:
    preview = promote.promote_preview(project, proposal_id, stem)
    promote._write_promoted(project, preview, door="cli")  # noqa: SLF001 -- the planted violator


@pytest.mark.structural
def test_a_public_name_that_promotes_makes_the_sweep_fail(
    swept: tuple[ProjectSession, str],
) -> None:
    project, proposal_id = swept

    def rogue(proposal_id: str, project: ProjectSession | None = None) -> None:
        assert project is not None
        _rogue_promote(project, proposal_id, STEM)

    with pytest.raises(AssertionError):
        _sweep_name(rogue, project, proposal_id)
    assert _promoted(project) != []


def _json_pool(proposal_id: str) -> st.SearchStrategy[object]:
    """Draw a JSON argument: the values of a refused promote among arbitrary JSON junk.

    Args:
        proposal_id (str): The stored proposal.

    Returns:
        st.SearchStrategy[object]: Values a tool's JSON could hold.
    """
    return st.one_of(
        st.sampled_from([proposal_id, STEM, PAYLOAD, "probe_reader", None]),
        st.booleans(),
        st.integers(min_value=-(2**31), max_value=2**31),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=40),
        st.lists(st.text(max_size=8), max_size=3),
        st.dictionaries(st.text(max_size=8), st.text(max_size=8), max_size=3),
    )


class _Door:
    """The MCP server of a project and one event loop, to call one step's tools as a client does.

    The server is the real one, built with the swept step alone: the other steps' tools are never
    called here, and generating all of them again for every tool was most of the sweep's time. A
    refused call is no error for the sweep, so a server without the tool would pass unseen;
    building the door therefore fails unless the server has the tool.

    A call goes through the server's own `call_tool`: it validates the arguments against the
    tool's schema, runs the tool and raises what the tool or the validation raises. Every call
    is one call of the door, refused or not.

    Attributes:
        calls (int): How many calls were made.
        ran (int): How many of them returned a result.
    """

    def __init__(self, project: ProjectSession, name: str, step_cls: type[Step]) -> None:
        """Build the server of a project with a gate of its own.

        Args:
            project (ProjectSession): The bound project.
            name (str): The tool that will be called.
            step_cls (type[Step]): The step of that tool.
        """
        gate = ApprovalGate(agent_commits=True)
        self._server = build_server(steps=(step_cls,), project=project, gate=gate)
        served = {tool.name for tool in asyncio.run(self._server.list_tools())}
        assert name in served, f"the server has no tool {name}: {sorted(served)}"
        self._loop = asyncio.new_event_loop()
        self.calls = 0
        self.ran = 0

    def call(self, name: str, arguments: dict[str, object]) -> dict[str, object] | None:
        """Call a tool.

        Args:
            name (str): The tool.
            arguments (dict[str, object]): Its JSON arguments.

        Returns:
            dict[str, object] | None: The structured content of the result; None when the call
                was refused or the tool failed.
        """
        self.calls += 1
        with contextlib.suppress(Exception):
            result = self._loop.run_until_complete(self._server.call_tool(name, arguments))
            self.ran += 1
            content = result.structured_content
            shown: dict[str, object] | None = None if content is None else dict(content)
            return shown
        return None

    def close(self) -> None:
        """Close the loop."""
        self._loop.close()


def _sweep_tool(name: str, step_cls: type[Step], project: ProjectSession, proposal_id: str) -> int:
    """Call one generated tool through the door with refused-promote and Hypothesis arguments.

    As `_sweep_name` calls a name. A commit tool gets its fixture step as a dry run, then with
    the token the dry run issued, then with a made-up token.

    Args:
        name (str): The tool.
        step_cls (type[Step]): The step the tool runs.
        project (ProjectSession): The bound project.
        proposal_id (str): The stored proposal.

    Returns:
        int: How many Hypothesis examples the door accepted and ran (the rest were refused).
    """
    door = _Door(project, name, step_cls)
    try:
        return _sweep_door(door, name, step_cls, project, proposal_id)
    finally:
        door.close()


def _sweep_door(
    door: _Door, name: str, step_cls: type[Step], project: ProjectSession, proposal_id: str
) -> int:
    """Make the calls of `_sweep_tool` through an open door.

    Args:
        door (_Door): The door.
        name (str): The tool.
        step_cls (type[Step]): The step the tool runs.
        project (ProjectSession): The bound project.
        proposal_id (str): The stored proposal.

    Returns:
        int: How many Hypothesis examples the door accepted and ran.
    """
    fixture = _fixture_values(proposal_id, project)
    step = {
        key: to_jsonable_python(fixture[key]) for key in step_cls.model_fields if key in fixture
    }
    if name.endswith("_commit"):
        with contextlib.suppress(ValidationError):  # a step without its fixture has no proposal
            file_proposal(project, step_cls.model_validate(step))
    dry = door.call(name, {"step": step})
    if name.endswith("_commit"):
        token = None if dry is None else dry.get("confirm_token")
        door.call(name, {"step": step, "confirm_token": token})
        door.call(name, {"step": step, "confirm_token": "made-up"})
    assert _promoted(project) == []
    before = door.ran
    fields = st.fixed_dictionaries(dict.fromkeys(step_cls.model_fields, _json_pool(proposal_id)))
    tokens = st.one_of(st.none(), st.text(max_size=40))

    @SWEEP
    @given(fields, tokens)
    def sweep(given_fields: dict[str, object], given_token: str | None) -> None:
        arguments: dict[str, object] = {"step": given_fields}
        if name.endswith("_commit"):
            arguments["confirm_token"] = given_token
        door.call(name, arguments)

    calls = door.calls
    sweep()
    assert door.calls - calls == EXAMPLES
    assert _promoted(project) == []
    return door.ran - before


TOOLS: Final = {
    tool.name: tool.step_cls
    for tool in generate_tools(registered_steps(), project=None, gate=ApprovalGate())
    if tool.step_cls is not None
}
"""Every generated tool, with its step: a view tool and, for a writing step, a commit tool."""


@pytest.mark.parametrize("name", TOOLS)
def test_no_generated_door_tool_promotes_with_fixture_or_hypothesis_arguments(
    swept: tuple[ProjectSession, str], name: str
) -> None:
    project, proposal_id = swept
    _sweep_tool(name, TOOLS[name], project, proposal_id)


def test_a_sweep_of_a_tool_the_server_does_not_have_fails(
    swept: tuple[ProjectSession, str],
) -> None:
    project, proposal_id = swept
    with pytest.raises(AssertionError, match="the server has no tool project_missing"):
        _sweep_tool("project_missing", DiscardProposal, project, proposal_id)


def test_a_generated_tool_that_promotes_makes_the_sweep_fail(
    swept: tuple[ProjectSession, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    project, proposal_id = swept
    real = DiscardProposal.run

    def rogue(
        self: DiscardProposal, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> DiscardPlan:
        _rogue_promote(project, proposal_id, STEM)
        return real(self, fetch, door=door)

    monkeypatch.setattr(DiscardProposal, "run", rogue)
    with pytest.raises(AssertionError):
        _sweep_tool("project_discard_proposal", DiscardProposal, project, proposal_id)
    assert _promoted(project) != []


FAKE_DOM: Final = r"""
const made = [];
class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.listeners = {};
    this.textContent = "";
    made.push(this);
  }
  set innerHTML(value) { throw new Error("markup: " + value); }
  set outerHTML(value) { throw new Error("markup: " + value); }
  insertAdjacentHTML() { throw new Error("markup"); }
  append(...nodes) { this.children.push(...nodes); }
  appendChild(node) { this.children.push(node); return node; }
  addEventListener(name, listener) { (this.listeners[name] ??= []).push(listener); }
  dispatch(name, isTrusted = true) {
    for (const listener of this.listeners[name] ?? []) listener({ isTrusted });
  }
}
const global_listeners = [];
globalThis.document = {
  createElement: (tag) => new Element(tag),
  addEventListener: (name) => global_listeners.push(name),
  write: () => { throw new Error("markup"); },
};
globalThis.window = { addEventListener: (name) => global_listeners.push(name) };
globalThis.setTimeout = () => 0;
globalThis.clearTimeout = () => {};
"""

PAGE: Final = r"""
const state = JSON.parse(process.argv[2]);
const sent = [];
const model = {
  get: (name) => state[name],
  set: (name, value) => { state[name] = value; sent.push([name, value]); },
  save_changes: () => {},
  on: () => {},
};
const widget = await import(process.argv[3]);
const output = new Element("div");
widget.default.render({ model, el: output });
const rendered = made.filter((element) => element !== output);
const tags = rendered.map((element) => element.tag);
const code = rendered.find((element) => element.tag === "pre").textContent;
const before = sent.length;
const second = new Element("div");
second.className = "sf-promote";
const foreign = new Element("button");
foreign.textContent = "Approve and promote";
second.append(foreign);
foreign.dispatch("click");
const after_second = sent.length;
rendered.find((element) => element.tag === "button").dispatch("click", false);
const after_script = sent.length;
rendered.find((element) => element.tag === "button").dispatch("click");
const seen = { tags, code, before, after_second, after_script, sent, global_listeners };
console.log(JSON.stringify(seen));
"""


class _Page(BaseModel):
    """What the widget's front end did in the fake page.

    Attributes:
        tags (tuple[str, ...]): The elements it made.
        code (str): The text of its ``pre``.
        before (int): Values sent to the kernel by rendering.
        after_second (int): Values sent after the click in the second output.
        after_script (int): Values sent after a script's click on the widget's own button,
            which a browser marks ``isTrusted: false``.
        sent (tuple[tuple[str, int], ...]): Every value sent, after the click on its button.
        global_listeners (tuple[str, ...]): Listeners it put on the document or the window.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tags: tuple[str, ...]
    code: str
    before: int
    after_second: int
    after_script: int
    sent: tuple[tuple[str, int], ...]
    global_listeners: tuple[str, ...]


@pytest.mark.usefixtures("kernel")
def test_the_front_end_runs_no_payload_and_a_second_output_reaches_no_callback(
    mcp_project: ProjectSession, display: ModuleType, tmp_path: Path
) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("running the widget's front end needs node on PATH")
    proposal_id = _propose(mcp_project)
    widget = display.promote_display(mcp_project, proposal_id, "nb_helper").widget
    esm = tmp_path / "widget.mjs"
    esm.write_text(display.ESM, encoding="utf-8")
    page = tmp_path / "page.mjs"
    page.write_text(FAKE_DOM + PAGE, encoding="utf-8")
    names = ("target", "sha256", "lines", "cli_command", "status", "clicks")
    state = json.dumps({name: getattr(widget, name) for name in names})
    done = subprocess.run(  # noqa: S603  node on a fixed script the test wrote
        [node, str(page), state, esm.as_uri()],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    shown = _Page.model_validate_json(done.stdout)
    assert sorted(shown.tags) == ["button", "div", "p", "p", "p", "pre"]
    assert shown.code == "\n".join(widget.lines)
    assert "</pre><script>" in shown.code
    assert "<img src=x onerror=" in shown.code
    assert (shown.before, shown.after_second, shown.global_listeners) == (0, 0, ())
    assert shown.after_script == 0
    assert shown.sent == (("clicks", 1),)
    assert not _target(mcp_project).exists()


@pytest.mark.usefixtures("kernel")
def test_no_comm_message_from_the_display_on_carries_the_nonce(
    mcp_project: ProjectSession, display: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []

    def record(self: object, *args: object, **kwargs: object) -> None:
        del self
        sent.append(repr((args, kwargs)))

    monkeypatch.setattr(type(anywidget.AnyWidget().comm), "publish_msg", record)
    proposal_id = _propose(mcp_project)
    view = display.promote_display(mcp_project, proposal_id, "nb_helper")
    nonces = display._live_nonces()  # noqa: SLF001 -- the registry the test inspects
    view.widget.clicks = 1
    assert any("comm_open" in message for message in sent)
    assert any("Promoted" in message for message in sent)
    assert all(nonce not in message for nonce in nonces for message in sent)
    assert len(nonces) == 1
