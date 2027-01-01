"""The notebook promote display and its approve button.

`promote_display`, called in an IPython kernel, checks the promote by its dry run and gives an
anywidget display with the whole code as text, with line numbers, its sha256, the CLI command a
human may run instead, and one approve button built with anywidget. At render a one-time
nonce is drawn and registered, bound to the shown preview, in a registry private to this
module; only the button's callback holds it. The nonce never enters a trait, the widget state
or a message to the frontend: the frontend sends nothing but the click count. A click consumes
the registry entry and hands the preview to the internal promote, which re-reads the blob and
requires the sha256 shown, so a second click, a click after a kernel restart or a blob changed
since the display promotes nothing. A front end that cannot load the widget (a saved notebook
reopened without a kernel, the widget extension or manager disabled) shows the plain-text or HTML
part of the display bundle instead: the file name, the sha256, the CLI command and the whole code
with line numbers, with no button and no nonce. The HTML part escapes every line and holds the
code in one ``<pre>``, so markup in the code renders as text there too. A click
the kernel does not answer within a few seconds (a busy, restarted or closed kernel) shows that
nothing has been written so far and that a view of a restarted kernel is stale. Outside a kernel
the display is refused and writes nothing.
The code is set with ``textContent`` only, never as markup, and nothing here runs, imports or
compiles it. A click that a script makes on the button is ignored.
"""

import html
import secrets
import sys
from typing import Final, override

import anywidget
import traitlets
from pydantic import BaseModel, ConfigDict, Field

from spectrafit._design_tokens import (
    BORDER_STRONG,
    BORDER_SUBTLE,
    FONT_MONO,
    RADIUS_MD,
    SPACE_2,
    SPACE_3,
    SURFACE_CARD,
    SURFACE_PAGE,
    TEXT_PRIMARY,
)
from spectrafit.project.promote import CLI_COMMAND, PromotePreview, _write_promoted, promote_preview
from spectrafit.project.proposals import PromoteRefusedError
from spectrafit.project.session import ProjectSession

__all__ = ["CSS", "ESM", "PromoteView", "promote_display"]

ESM: Final = """
function render({ model, el }) {
  const box = document.createElement("div");
  const head = document.createElement("p");
  const code = document.createElement("pre");
  const cli = document.createElement("p");
  const button = document.createElement("button");
  const status = document.createElement("p");
  let timer = null;
  head.textContent = `${model.get("target")}: sha256 ${model.get("sha256")}`;
  code.textContent = model.get("lines").join("\\n");
  cli.textContent = `Or run in a terminal: ${model.get("cli_command")}`;
  button.textContent = "Approve and promote";
  status.textContent = model.get("status");
  button.addEventListener("click", (event) => {
    if (event.isTrusted === false) return;
    status.textContent = "Waiting for the kernel ...";
    clearTimeout(timer);
    timer = setTimeout(() => {
      status.textContent = "No answer yet: the kernel is busy, restarted or closed. "
        + "Nothing has been written so far. "
        + "If it restarted, this view is stale: run the cell again.";
    }, 5000);
    model.set("clicks", model.get("clicks") + 1);
    model.save_changes();
  });
  model.on("change:status", () => {
    status.textContent = model.get("status");
  });
  model.on("change:answered", () => {
    clearTimeout(timer);
    status.textContent = model.get("status");
  });
  box.className = "sf-promote";
  box.append(head, code, cli, button, status);
  el.appendChild(box);
}
export default { render };
"""
"""The widget's front end: every text is set with ``textContent``, never as markup.

A click that a script makes (``button.click()`` or ``dispatchEvent``, as from another output
of the same notebook) arrives with ``isTrusted`` false and sends nothing to the kernel, so only
a user's own click approves. It is no wall against a script that drives the
front end or the kernel by other means; that stays a known limit.
"""


def _themed(vscode: str, jupyter: str, fallback: str) -> str:
    """Give a CSS value that follows the front end's theme, with a fallback from the colour tokens.

    VS Code sets its ``--vscode-*`` variables in the notebook output and JupyterLab its
    ``--jp-*`` ones; a page with neither gets the fallback.

    Args:
        vscode (str): The VS Code theme variable, without the ``--vscode-`` prefix.
        jupyter (str): The JupyterLab theme variable, without the ``--jp-`` prefix.
        fallback (str): The token value for a page without theme variables.

    Returns:
        str: ``var(--vscode-…, var(--jp-…, <fallback>))``.

    Examples:
        >>> _themed("editor-foreground", "ui-font-color1", "#000000")
        'var(--vscode-editor-foreground, var(--jp-ui-font-color1, #000000))'
    """
    return f"var(--vscode-{vscode}, var(--jp-{jupyter}, {fallback}))"


_BORDER: Final = _themed("panel-border", "border-color1", BORDER_SUBTLE.light)
CSS: Final = f"""
.sf-promote {{
  background: {_themed("editor-background", "layout-color0", SURFACE_CARD.light)};
  color: {_themed("editor-foreground", "ui-font-color1", TEXT_PRIMARY.light)};
  border: 1px solid {_BORDER};
  border-radius: {RADIUS_MD};
  padding: 0 {SPACE_3};
}}
.sf-promote pre {{
  background: {_themed("textCodeBlock-background", "cell-editor-background", SURFACE_PAGE.light)};
  color: {_themed("editor-foreground", "content-font-color1", TEXT_PRIMARY.light)};
  border: 1px solid {_BORDER};
  font-family: var(--vscode-editor-font-family, var(--jp-code-font-family, {FONT_MONO}));
  padding: {SPACE_2};
  overflow-x: auto;
}}
.sf-promote button {{
  background: {_themed("button-background", "brand-color1", TEXT_PRIMARY.light)};
  color: {_themed("button-foreground", "ui-inverse-font-color1", SURFACE_CARD.light)};
  border: 1px solid {_themed("button-border", "border-color1", BORDER_STRONG.light)};
  border-radius: {RADIUS_MD};
  padding: 4px {SPACE_3};
  cursor: pointer;
}}
"""
"""The widget's style sheet: every colour follows the front end's theme.

The root, the code block and the button each set their background, text colour and border together,
so no part themes its text without its background; the fallbacks are the light colour tokens.
Every rule is scoped below ``.sf-promote``, the class the ESM gives its root, so nothing else on
the page is restyled.
"""

_NONCE_BYTES: Final = 32
_WIDGET_NOTE: Final = "(The approve button needs the notebook widget front end.)"
_REGISTRY: dict[str, tuple[ProjectSession, PromotePreview]] = {}
"""Live nonces, each bound to the project and the preview it was drawn for."""


def _in_kernel() -> bool:
    # sys.modules, not an import: a script must not load IPython just to learn it has no kernel
    shell_module = sys.modules.get("IPython")
    get_shell = getattr(shell_module, "get_ipython", None)
    if not callable(get_shell):
        return False
    shell: object = get_shell()
    return getattr(shell, "kernel", None) is not None


def _live_nonces() -> frozenset[str]:
    return frozenset(_REGISTRY)


def _forget_all() -> None:
    # what a kernel restart does: no display rendered before it can promote
    _REGISTRY.clear()


def _approve(nonce: str) -> str:
    entry = _REGISTRY.pop(nonce, None)
    if entry is None:
        return "This display was used or is no longer valid; nothing was written."
    project, preview = entry
    try:
        _write_promoted(project, preview, door="notebook")
    except PromoteRefusedError as error:
        return f"Refused: {error}"
    return f"Promoted {preview.target}."


class PromoteView(BaseModel):
    """The promote widget with a text fallback for a front end that cannot load the widget.

    The fallback is the ``text/plain`` and ``text/html`` part of the display bundle, which a
    front end shows when it cannot render the widget. It names the file, the sha256 and the CLI
    command and shows the whole code with line numbers, so the user can check what would be
    promoted and promote it from a terminal. It has no button and never holds the nonce, which
    lives only in the widget's click callback.

    Attributes:
        proposal_id (str): The proposal the view shows, 64 lowercase hex digits.
        file_name (str): The file the proposal would be promoted to, the stem with ``.py``.
        command (str): The CLI command a human may run instead.
        lines (tuple[str, ...]): The code's lines as ``"<n>  <line>"``, the same text the
            widget shows; left out of ``str()`` and ``repr()``, so a log line never holds them.
        widget (anywidget.AnyWidget): The approve widget; its synced traits are listed at
            `promote_display`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    proposal_id: str
    file_name: str
    command: str
    lines: tuple[str, ...] = Field(repr=False)
    widget: anywidget.AnyWidget

    @override
    def __repr__(self) -> str:
        """Return the facts of the view without the code, for logs and error messages.

        Returns:
            str: Proposal id, file name, sha256 and the CLI command; no code and no nonce.
        """
        return f"{self._facts()}\n{_WIDGET_NOTE}"

    def _facts(self) -> str:
        """Give the file name, the sha256 and the CLI command as plain text lines.

        Returns:
            str: Three lines, without a trailing newline.
        """
        return (
            f"Promote proposal {self.proposal_id} as {self.file_name}\n"
            f"sha256: {self.proposal_id}\n"
            f"Run in a terminal: {self.command}"
        )

    def _fallback_text(self) -> str:
        """Give the ``text/plain`` fallback: the facts, a blank line, the numbered code, a note.

        Returns:
            str: The text a front end without the widget shows.
        """
        return "\n".join((self._facts(), "", *self.lines, _WIDGET_NOTE))

    def _fallback_html(self) -> str:
        """Give the ``text/html`` fallback: the same as the text, every value escaped.

        Returns:
            str: One ``<div>`` of paragraphs and one ``<pre>`` with the escaped numbered code.
        """
        fields = (self.proposal_id, self.file_name, self.proposal_id, self.command)
        proposal, file_name, digest, command = (html.escape(field) for field in fields)
        code = "\n".join(html.escape(line) for line in self.lines)
        return (
            f"<div><p>Promote proposal <code>{proposal}</code> as <code>{file_name}</code></p>"
            f"<p>sha256: <code>{digest}</code></p>"
            f"<p>Run in a terminal: <code>{command}</code></p>"
            f"<pre>{code}</pre>"
            f"<p>{html.escape(_WIDGET_NOTE)}</p></div>"
        )

    def _repr_mimebundle_(
        self, **kwargs: object
    ) -> tuple[dict[str, object], dict[str, object]] | None:
        """Add a ``text/plain`` and a ``text/html`` fallback to the widget's own bundle.

        Args:
            **kwargs (object): The include and exclude lists of the display machinery; unused.

        Returns:
            tuple[dict[str, object], dict[str, object]] | None: The widget bundle with the
                fallback of `_fallback_text` and `_fallback_html` added. None when the widget
                has no view.
        """
        del kwargs
        bundle = self.widget._repr_mimebundle_()
        if bundle is None:
            return None
        data: dict[str, object] = dict(bundle[0])
        metadata: dict[str, object] = dict(bundle[1])
        data["text/plain"] = self._fallback_text()
        data["text/html"] = self._fallback_html()
        return data, metadata


def promote_display(project: ProjectSession, proposal_id: str, stem: str) -> PromoteView:
    """Show a proposal in a notebook with one approve button; write nothing until a click.

    Args:
        project (ProjectSession): The bound project.
        proposal_id (str): The proposal, 64 lowercase hex digits.
        stem (str): The file name without ``.py``.

    Returns:
        PromoteView: The display; the synced traits of its widget are `target`, `sha256`, `lines`
            (the numbered lines as text), `cli_command`, `status` (what the last click did),
            `answered` (how many clicks the kernel has answered) and `clicks` (the only value
            the frontend sends). A click promotes once.

    Raises:
        PromoteRefusedError: Not in an IPython kernel, or the dry run refuses the promote.
    """
    command = CLI_COMMAND.format(proposal_id=proposal_id, stem=stem)
    if not _in_kernel():
        problem = "the notebook promote display needs a running IPython kernel"
        raise PromoteRefusedError(problem, f"run `{command}` yourself in a terminal")
    preview = promote_preview(project, proposal_id, stem)
    nonce = secrets.token_hex(_NONCE_BYTES)
    lines = preview.numbered()
    widget = anywidget.AnyWidget(_esm=ESM)
    widget.add_traits(
        _css=traitlets.Unicode(CSS).tag(sync=True),
        target=traitlets.Unicode(preview.target).tag(sync=True),
        sha256=traitlets.Unicode(preview.proposal_id).tag(sync=True),
        lines=traitlets.List(traitlets.Unicode(), list(lines)).tag(sync=True),
        cli_command=traitlets.Unicode(command).tag(sync=True),
        status=traitlets.Unicode("").tag(sync=True),
        clicks=traitlets.Int(0).tag(sync=True),
        answered=traitlets.Int(0).tag(sync=True),
    )
    _REGISTRY[nonce] = (project, preview)

    answered = 0

    def on_click(change: traitlets.Bunch) -> None:
        nonlocal answered
        del change
        try:
            widget.set_trait("status", _approve(nonce))
        finally:
            answered += 1
            widget.set_trait("answered", answered)

    widget.observe(on_click, names="clicks")
    return PromoteView(
        proposal_id=proposal_id,
        file_name=f"{stem}.py",
        command=command,
        lines=lines,
        widget=widget,
    )
