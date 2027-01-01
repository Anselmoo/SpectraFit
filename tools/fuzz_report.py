"""Print the report of a failed fuzz test at once, not only at the end of the session.

pytest prints its failures when the session ends. A long fuzz run that is killed before, as by the
time limit of its CI job, takes the failing input with it. This pytest plugin (loaded by name with
``-p tools.fuzz_report``, as `poe fuzz` does, or with ``PYTEST_PLUGINS``) writes the full report of
a failed test marked ``fuzz``, with the captured sections, to the terminal as soon as pytest has
the report, and flushes. For a Hypothesis test that is after the input was made smaller; a session
killed while Hypothesis still does that shows nothing.

Everything else stays as it is: the summary at the end repeats the failure, and the result file and
the exit code do not change. Under ``pytest-xdist`` with ``-n`` the controller collects no test and
a worker has no terminal, so nothing is added.
"""

import contextlib
import logging
import sys
from typing import Final

import pytest

LOGGER: Final = logging.getLogger(__name__)

MARKER: Final = "fuzz"
"""The mark of the tests that are reported at once."""


def write_report(terminal: pytest.TerminalReporter, report: pytest.TestReport) -> None:
    """Write one report with its captured sections to the terminal and flush.

    All sections are written, whatever ``--show-capture`` says: the run may not live to repeat it.

    Args:
        terminal (pytest.TerminalReporter): The terminal of the session.
        report (pytest.TestReport): The report of a failed phase.
    """
    writer = terminal.config.get_terminal_writer()
    terminal.ensure_newline()
    if writer.width_of_current_line:
        writer.line()
    title = f"failed fuzz test, reported at once: {report.nodeid} ({report.when})"
    writer.sep("=", title, red=True)
    report.toterminal(writer)
    for name, content in report.sections:
        writer.sep("-", name)
        writer.line(content.rstrip("\n"))
    writer.sep("=", "end of the early report")
    terminal.flush()


class FuzzReports:
    """The hooks of one session.

    Attributes:
        config (pytest.Config): The configuration of the session.
        marked (frozenset[str]): The node ids of the selected tests marked `MARKER`. The keywords
            of a report do not tell a mark from a folder or an attribute of the same name.
    """

    def __init__(self, config: pytest.Config) -> None:
        """Start without a test.

        Args:
            config (pytest.Config): The configuration of the session.
        """
        self.config = config
        self.marked: frozenset[str] = frozenset()

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Note the marked tests.

        Args:
            session (pytest.Session): The session with its selected tests.
        """
        self.marked = frozenset(
            item.nodeid for item in session.items if item.get_closest_marker(MARKER) is not None
        )

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Write the report of a failed marked test, after every other plugin has recorded it.

        An error in here would end the session as an internal error of pytest and lose the results
        of the tests, so it is logged and the session goes on. pytest shows no log record made
        between two tests, so one line goes to the standard error as well. Without a terminal
        (``-p no:terminal``) there is nothing to write to.

        Args:
            report (pytest.TestReport): The report of one phase: setup, call or teardown.
        """
        if not report.failed or report.nodeid not in self.marked:
            return
        terminal = self.config.pluginmanager.get_plugin("terminalreporter")
        if not isinstance(terminal, pytest.TerminalReporter):
            return
        try:
            write_report(terminal, report)
        except Exception as error:
            LOGGER.exception("no early report of %s; the summary has it", report.nodeid)
            with contextlib.suppress(OSError, ValueError):
                sys.stderr.write(f"\nno early report of {report.nodeid}: {error!r}\n")
                sys.stderr.flush()


def pytest_configure(config: pytest.Config) -> None:
    """Add the hooks to the session.

    Args:
        config (pytest.Config): The configuration of the session.
    """
    config.pluginmanager.register(FuzzReports(config), "fuzz-report")
