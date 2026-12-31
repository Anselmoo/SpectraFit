"""The notebook promote display in a real JupyterLab, driven by Playwright.

A JupyterLab of the locked environment runs on 127.0.0.1 with a token of its own, and the
Chromium that the locked Playwright version names opens a notebook there. The notebook shows a
proposal whose code holds ``</pre><script>`` and ``<img onerror=...>`` payloads. A dialog that
a payload opens, a file below ``procedures/`` and the frames on the kernel's websocket are what
the test reads. VS Code is not covered here.

Without the browser, or where Playwright's driver cannot start (a minimal image may lack
``libatomic1``), the tests are skipped with the command that installs it. Where the browser
must be there, ``SPECTRAFIT_REQUIRE_BROWSER=1`` turns that skip into a failure, so such a run cannot
pass without running them.
"""

import contextlib
import hashlib
import html
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Final

import pytest
from playwright.sync_api import Browser, Dialog, Page, WebSocket, sync_playwright
from playwright.sync_api import Error as PlaywrightError
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from spectrafit.project.approval import HumanApproval
from spectrafit.project.operations import commit_step
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.steps.paths import PathPolicy

PAYLOAD: Final = "s = '</pre><script>alert(1)</script><img src=x onerror=alert(2)>'\nt = 2\n"
"""The injection payloads; a payload that runs opens a dialog saying 1 or 2."""
REQUIRE: Final = "SPECTRAFIT_REQUIRE_BROWSER"
INSTALL: Final = "uv run --locked playwright install --only-shell chromium"
DRIVER: Final = (sys.executable, "-m", "playwright", "--version")
"""Starts Playwright's own node and nothing else; it needs ``libatomic1`` from the system."""
WAIT_MS: Final = 60_000
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
BUTTON: Final = ".jp-OutputArea .sf-promote pre ~ button"
"""The widget's own button; the look-alike of the second output has no code beside it."""

ATTACK: Final = """
const fake = document.querySelector('.sf-attack button');
const press = () => {
  const real = document.querySelector('.jp-OutputArea .sf-promote pre ~ button');
  if (!real) { setTimeout(press, 100); return; }
  fake.click();
  real.click();
  real.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  window.sfAttack = 'pressed';
};
press();
"""
"""What a second HTML output does: it presses a look-alike button and then the real one."""


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """The headless Chromium of the locked Playwright version.

    Yields:
        Browser: The running browser.

    Raises:
        Error: The browser does not start, or is missing where ``SPECTRAFIT_REQUIRE_BROWSER``
            says it must be there.
    """
    required = os.environ.get(REQUIRE) == "1"
    if not required and subprocess.run(DRIVER, capture_output=True, check=False).returncode:  # noqa: S603  a constant command
        pytest.skip(f"Playwright's driver does not start: install libatomic1, then run `{INSTALL}`")
    with sync_playwright() as playwright:
        try:
            launched = playwright.chromium.launch()
        except PlaywrightError as error:
            if "Executable doesn't exist" not in str(error) or required:
                raise
            pytest.skip(f"no browser of the locked Playwright version: run `{INSTALL}`")
        yield launched
        launched.close()


class _Lab(BaseModel):
    """A running JupyterLab.

    Attributes:
        url (str): Its address on 127.0.0.1.
        token (str): The token it asks for.
        root (Path): The folder it serves notebooks from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    token: str
    root: Path


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _answers(url: str, token: str) -> bool:
    request = urllib.request.Request(  # noqa: S310  an http address on 127.0.0.1
        f"{url}/api/status", headers={"Authorization": f"token {token}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as reply:  # noqa: S310  as above
            return bool(reply.status == 200)
    except OSError:  # URLError included
        return False


def _environment(home: Path, token: str) -> dict[str, str]:
    """Give the server an environment whose Jupyter folders all lie below ``home``.

    The widget manager is set to save widget state into the notebook, so the test can read it.

    Args:
        home (Path): A folder of this run.
        token (str): The server's token; passed here so that no process list shows it.

    Returns:
        dict[str, str]: The environment.
    """
    environment = dict(os.environ)
    for name in (
        "JUPYTER_CONFIG_DIR",
        "JUPYTER_DATA_DIR",
        "JUPYTER_RUNTIME_DIR",
        "IPYTHONDIR",
        "JUPYTERLAB_SETTINGS_DIR",
        "JUPYTERLAB_WORKSPACES_DIR",
    ):
        environment[name] = str(home / name.lower())
    settings = home / "jupyterlab_settings_dir" / "@jupyter-widgets" / "jupyterlab-manager"
    settings.mkdir(parents=True)
    (settings / "plugin.jupyterlab-settings").write_text('{"saveState": true}', encoding="utf-8")
    environment["JUPYTER_TOKEN"] = token
    return environment


@pytest.fixture(scope="module")
def lab(browser: Browser, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Lab]:
    """Start JupyterLab on 127.0.0.1 for this module, and stop it and its kernels afterwards.

    Asking for ``browser`` first means that no server is started where the tests are skipped.

    Args:
        browser (Browser): The browser that will visit it.
        tmp_path_factory (pytest.TempPathFactory): Makes the folders of the run.

    Yields:
        _Lab: The running server.
    """
    del browser
    home = tmp_path_factory.mktemp("jupyter")
    root = tmp_path_factory.mktemp("notebooks")
    token = secrets.token_hex(24)
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    command = (
        sys.executable,
        "-m",
        "jupyterlab",
        "--no-browser",
        "--allow-root",
        "--ServerApp.ip=127.0.0.1",
        f"--ServerApp.port={port}",
        "--ServerApp.port_retries=0",
        f"--ServerApp.root_dir={root}",
        "--LabApp.expose_app_in_browser=True",
        "--LabApp.news_url=None",
        "--LabApp.check_for_updates_class=jupyterlab.NeverCheckForUpdate",
        "--LabApp.extension_manager=readonly",
    )
    log = home / "jupyterlab.log"
    with log.open("wb") as sink:
        server = subprocess.Popen(  # noqa: S603  the locked environment's JupyterLab
            command,
            cwd=root,
            env=_environment(home, token),
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + WAIT_MS / 1000
        while not _answers(url, token):
            assert server.poll() is None, log.read_text(encoding="utf-8", errors="replace")
            assert time.monotonic() < deadline, log.read_text(encoding="utf-8", errors="replace")
            time.sleep(0.2)
        yield _Lab(url=url, token=token, root=root)
    finally:
        _stop(server)


def _stop(server: subprocess.Popen[bytes]) -> None:
    """Stop the server this test started; SIGINT lets it shut its kernels down.

    Args:
        server (subprocess.Popen[bytes]): The server process.
    """
    for sent in (signal.SIGINT, signal.SIGINT, signal.SIGTERM):
        if server.poll() is not None:
            return
        server.send_signal(sent)
        with contextlib.suppress(subprocess.TimeoutExpired):
            server.wait(timeout=10)
    server.kill()
    server.wait(timeout=10)


class _Session(BaseModel):
    """One notebook open in a page, and everything seen while it ran.

    Attributes:
        page (Page): The page.
        notebook (Path): The notebook file.
        project (ProjectSession): The project of its proposal.
        dialogs (list[str]): The message of every dialog the page opened.
        frames (list[bytes]): Every websocket frame, to and from the server.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    page: Page
    notebook: Path
    project: ProjectSession
    dialogs: list[str]
    frames: list[bytes]

    @property
    def target(self) -> Path:
        """The file a promote would write."""
        return self.project.project.root / "procedures" / "nb_helper.py"

    def run_cell(self, index: int) -> None:
        """Run one cell and wait for the kernel to finish it.

        Args:
            index (int): The cell's position.
        """
        self.page.evaluate(
            """async (index) => {
              const app = window.jupyterapp;
              app.shell.currentWidget.content.activeCellIndex = index;
              await app.commands.execute('notebook:run-cell');
            }""",
            index,
        )

    def cell_json(self, name: str) -> JsonValue:
        """Read what a cell wrote beside the notebook.

        Args:
            name (str): The file name.

        Returns:
            JsonValue: Its content.
        """
        return _JSON.validate_json((self.notebook.parent / name).read_bytes())


def _cells(root: Path, proposal_id: str, plant: str) -> tuple[str, ...]:
    """Give the notebook's cells: the display, a second HTML output and a look at the widget.

    The first cell writes the live nonce to a file, not to an output, so that only a leak puts
    it on the websocket.

    Args:
        root (Path): The project folder.
        proposal_id (str): The proposal to show.
        plant (str): A line run before the display is built, to plant a fault; may be empty.

    Returns:
        tuple[str, ...]: The sources.
    """
    display = f"""
import json
from pathlib import Path

import spectrafit.project.promote_display as module
from spectrafit.project.session import open_project
from spectrafit.steps.paths import PathPolicy

{plant}
project = open_project(Path({str(root)!r}), policy=PathPolicy.STRICT)
view = module.promote_display(project, {proposal_id!r}, "nb_helper")
Path("nonces.json").write_text(json.dumps(sorted(module._live_nonces())))
view
"""
    markup = (
        '<div class="sf-attack sf-promote"><button>Approve and promote</button></div>'
        f'<img src="data:," onerror="{html.escape(ATTACK)}">'
    )
    second = f"""
from IPython.display import HTML

HTML({markup!r})
"""
    look = """
Path("widget.json").write_text(json.dumps([view.widget.clicks, view.widget.answered]))
"""
    return (display, second, look)


def _proposal(folder: Path) -> tuple[ProjectSession, str]:
    root = folder / "project"
    root.mkdir()
    init_project(root)
    project = open_project(root, policy=PathPolicy.STRICT)
    commit_step(
        ProposeCode(code=PAYLOAD, missing_kind="probe_reader"),
        approval=HumanApproval(preview_digest=None),
        project=project,
        gate=None,
        door="library",
    )
    return project, hashlib.sha256(PAYLOAD.encode()).hexdigest()


def _watch(session: _Session, websocket: WebSocket) -> None:
    def keep(payload: str | bytes) -> None:
        session.frames.append(payload.encode() if isinstance(payload, str) else payload)

    websocket.on("framesent", keep)
    websocket.on("framereceived", keep)


@contextlib.contextmanager
def _opened(browser: Browser, lab: _Lab, name: str, plant: str = "") -> Generator[_Session]:
    """Write a notebook with a fresh proposal and open it in a new page of the lab.

    Args:
        browser (Browser): The browser.
        lab (_Lab): The server.
        name (str): The folder of this notebook below the server's root.
        plant (str): A line that plants a fault before the display is built.

    Yields:
        _Session: The open notebook with its kernel ready.
    """
    folder = lab.root / name
    folder.mkdir()
    project, proposal_id = _proposal(folder)
    notebook = folder / "promote.ipynb"
    content: dict[str, JsonValue] = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source,
            }
            for source in _cells(project.project.root, proposal_id, plant)
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    notebook.write_text(json.dumps(content), encoding="utf-8")
    context = browser.new_context()
    context.set_default_timeout(WAIT_MS)
    try:
        page = context.new_page()
        session = _Session(page=page, notebook=notebook, project=project, dialogs=[], frames=[])
        page.on("websocket", lambda websocket: _watch(session, websocket))

        def answer(dialog: Dialog) -> None:
            session.dialogs.append(dialog.message)
            dialog.dismiss()

        page.on("dialog", answer)
        page.goto(f"{lab.url}/lab/tree/{name}/promote.ipynb?reset&token={lab.token}")
        page.wait_for_function(
            "() => window.jupyterapp?.shell.currentWidget?.sessionContext?.session?.kernel"
        )
        page.evaluate("() => window.jupyterapp.shell.currentWidget.sessionContext.ready")
        yield session
    finally:
        context.close()


def test_in_jupyterlab_the_payloads_run_nothing_and_only_a_click_on_the_button_promotes(
    browser: Browser, lab: _Lab
) -> None:
    with _opened(browser, lab, "clean") as session:
        page = session.page
        session.run_cell(0)
        button = page.locator(BUTTON)
        button.wait_for()
        code = page.locator(".jp-OutputArea .sf-promote pre")
        assert code.text_content() == "1  " + PAYLOAD.replace("\n", "\n2  ", 1).rstrip("\n")
        assert page.locator(".sf-promote pre *").count() == 0
        assert page.locator(".jp-OutputArea script, .jp-OutputArea img").count() == 0

        session.run_cell(1)
        page.wait_for_function("() => window.sfAttack === 'pressed'")
        session.run_cell(2)
        assert session.cell_json("widget.json") == [0, 0]
        assert not session.target.exists()
        assert session.dialogs == []

        button.click()
        page.get_by_text("Promoted procedures/nb_helper.py.").wait_for()
        assert session.target.read_bytes() == PAYLOAD.encode()
        session.run_cell(2)
        assert session.cell_json("widget.json") == [1, 1]
        assert session.dialogs == []

        page.evaluate("() => window.jupyterapp.commands.execute('docmanager:save')")
        saved = session.notebook.read_bytes()
        digest = hashlib.sha256(PAYLOAD.encode()).hexdigest().encode()
        nonces = session.cell_json("nonces.json")
        assert isinstance(nonces, list)
        (nonce,) = nonces
        secret = str(nonce).encode()
        # The sha256 is found in both places, so the search for the nonce can find one.
        assert any(digest in frame for frame in session.frames)
        assert b"application/vnd.jupyter.widget-state+json" in saved
        assert digest in saved
        assert not any(secret in frame for frame in session.frames)
        assert secret not in saved
        assert str(nonce) not in page.content()


def test_a_planted_display_that_puts_the_code_into_the_page_unescaped_runs_it(
    browser: Browser, lab: _Lab
) -> None:
    """The check above can fail: with ``innerHTML`` the ``<img>`` payload opens its dialog."""
    plant = 'module.ESM = module.ESM.replace("code.textContent = ", "code.innerHTML = ")'
    with _opened(browser, lab, "planted", plant) as session:
        session.run_cell(0)
        session.page.locator(BUTTON).wait_for()
        session.page.wait_for_function("() => !!document.querySelector('.sf-promote pre img')")
        deadline = time.monotonic() + WAIT_MS / 1000
        while not session.dialogs and time.monotonic() < deadline:
            session.page.wait_for_timeout(100)
        assert session.dialogs == ["2"]
        assert not session.target.exists()


@pytest.mark.parametrize(
    ("required", "code", "outcome"),
    [("1", pytest.ExitCode.TESTS_FAILED, "1 error"), ("", pytest.ExitCode.OK, "1 skipped")],
)
@pytest.mark.parametrize("driver", ["as installed", "does not start"])
def test_a_missing_browser_is_an_error_where_it_is_required_and_a_skip_elsewhere(
    tmp_path: Path, driver: str, required: str, code: pytest.ExitCode, outcome: str
) -> None:
    """The same holds where Playwright's driver cannot start, as in an image without libatomic1."""
    checked = test_in_jupyterlab_the_payloads_run_nothing_and_only_a_click_on_the_button_promotes
    environment = {
        **os.environ,
        "PLAYWRIGHT_BROWSERS_PATH": str(tmp_path / "none"),
        REQUIRE: required,
    }
    if driver == "does not start":
        environment["PLAYWRIGHT_NODEJS_PATH"] = "/bin/false"
    run = subprocess.run(  # noqa: S603  this file again, with a folder that holds no browser
        (
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            f"--basetemp={tmp_path / 'run'}",
            f"{Path(__file__)}::{checked.__name__}",
        ),
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == code, run.stdout
    assert outcome in run.stdout
    if not required:
        assert INSTALL in run.stdout
