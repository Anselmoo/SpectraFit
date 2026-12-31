"""The install hint of a missing plugin stays one safe command for any referenced name.

The name comes from a step or a spec, so it may hold anything. The hint is meant to be pasted into
a shell: split as a shell splits it, it must be ``pip install <one word>`` and nothing more, and
that word is the name itself when the name is printable. No name may bring a line break or a
terminal control sequence into the one-line message.
"""

import shlex
from typing import Final

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from spectrafit.steps.plugins import PluginNotInstalledError, plugin_installed, require_plugin

_BEFORE: Final = "install it yourself with: "
_AFTER: Final = " (SpectraFit never installs one)"


def _command(plugin: str) -> list[str]:
    """Split the install command of the error as a POSIX shell does.

    Args:
        plugin (str): The referenced name.

    Returns:
        list[str]: The words of the command.
    """
    hint = PluginNotInstalledError(plugin).next_step
    return shlex.split(hint.removeprefix(_BEFORE).removesuffix(_AFTER))


_PRINTABLE: Final = st.text(st.characters(exclude_categories=("C", "Z"), include_characters=" "))


@given(plugin=_PRINTABLE)
@example(plugin="a'$(touch x)")
@example(plugin="a b; rm -r c")
@example(plugin="")
def test_the_hint_installs_exactly_the_referenced_name(plugin: str) -> None:
    assert _command(plugin) == ["pip", "install", plugin]


@given(plugin=st.text())
@example(plugin="a\nb\x1b[2J")
@example(plugin="a'\n$(touch x)")
def test_no_name_puts_a_control_character_in_the_message(plugin: str) -> None:
    assert str(PluginNotInstalledError(plugin)).isprintable()


@given(plugin=st.text())
@example(plugin="a'\n$(touch x)")
def test_the_command_has_three_words_for_any_name(plugin: str) -> None:
    assert _command(plugin)[:2] == ["pip", "install"]
    assert len(_command(plugin)) == 3


@pytest.mark.parametrize("plugin", ["spectrafit-planted", "spectrafit_planted.x", "name[extra]"])
def test_a_distribution_name_is_quoted_in_the_hint(plugin: str) -> None:
    assert f"pip install '{plugin}' " in PluginNotInstalledError(plugin).next_step


def test_an_empty_name_is_a_missing_plugin_not_a_crash() -> None:
    assert not plugin_installed("")
    with pytest.raises(PluginNotInstalledError):
        require_plugin("")
