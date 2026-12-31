"""A pytest plugin that records which readers each test enters.

Loaded with ``-p tests.reader_probe`` in a run of its own, never in the gate's own run. The
environment variable `REQUEST` holds a `Request`; at the end of the run the answer, a mapping of
``<file name>::<function>`` to the readers that test entered, is written to `Request.answer`. The
cases of a parametrised test count together. Only the test's call is watched, not the import of
its module, and only this process: a reader that runs in a child is not seen.

`sys.monitoring` reports the start of the watched functions alone, so the run costs hardly more
than without the plugin.
"""

import importlib
import inspect
import json
import os
import sys
from collections.abc import Generator
from functools import cached_property
from pathlib import Path
from types import CodeType, FunctionType
from typing import Final

import pytest
from hypothesis import settings
from pydantic import BaseModel, ConfigDict, Field

REQUEST: Final = "SPECTRAFIT_READER_PROBE"
_TOOL: Final = 4
"""A tool id that neither coverage nor a debugger nor a profiler takes."""


class Request(BaseModel):
    """What to watch and where to put the answer.

    Attributes:
        readers (tuple[str, ...]): ``<file under src/spectrafit>::<qualified name>`` each.
        answer (Path): Takes the JSON answer.
        examples (int): The examples of a Hypothesis test; drawn the same in every run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    readers: tuple[str, ...]
    answer: Path
    examples: int = Field(ge=1)


def code_of(reader: str) -> CodeType:
    """Find the code that runs when a reader is entered.

    Args:
        reader (str): ``<file under src/spectrafit>::<qualified name>``.

    Returns:
        CodeType: The code of the function behind its decorators.
    """
    file, _, qualified = reader.partition("::")
    module = "spectrafit." + file.removesuffix(".py").replace("/", ".")
    found = importlib.import_module(module)
    for part in qualified.split("."):
        found = inspect.getattr_static(found, part)
    if isinstance(found, classmethod | staticmethod):
        found = found.__func__
    elif isinstance(found, cached_property):
        found = found.func
    elif isinstance(found, property):
        found = found.fget
    assert callable(found), reader
    function = inspect.unwrap(found)
    assert isinstance(function, FunctionType), reader
    return function.__code__


class _Probe:
    """The plugin of one run.

    Attributes:
        answer (Path): As `Request.answer`.
    """

    def __init__(self, request: Request) -> None:
        self.answer = request.answer
        self._names = {code_of(reader): reader for reader in request.readers}
        self._entered: dict[str, set[str]] = {}
        self._running: set[str] | None = None
        sys.monitoring.use_tool_id(_TOOL, "reader_probe")
        sys.monitoring.register_callback(_TOOL, sys.monitoring.events.PY_START, self._start)
        for code in self._names:
            sys.monitoring.set_local_events(_TOOL, code, sys.monitoring.events.PY_START)

    def _start(self, code: CodeType, _offset: int) -> None:
        if self._running is not None:
            self._running.add(self._names[code])

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Generator[None]:
        name = getattr(item, "originalname", item.name)
        self._running = self._entered.setdefault(f"{item.path.name}::{name}", set())
        try:
            yield
        finally:
            self._running = None

    def pytest_sessionfinish(self) -> None:
        found = {node: sorted(readers) for node, readers in self._entered.items()}
        self.answer.write_text(json.dumps(found), encoding="utf-8")


def pytest_configure(config: pytest.Config) -> None:
    request = Request.model_validate_json(os.environ[REQUEST])
    settings.register_profile(
        "reader-probe", max_examples=request.examples, derandomize=True, deadline=None
    )
    settings.load_profile("reader-probe")
    config.pluginmanager.register(_Probe(request), "reader-probe-run")
