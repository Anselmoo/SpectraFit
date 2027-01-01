"""A referenced plugin that is not installed warns and stops, in every door.

A step or a spec that names a plugin calls `require_plugin` before it uses it. The one typed
error `PluginNotInstalledError` names the plugin and the install command; the library, the CLI
and the MCP door all show its text unchanged. Lookup reads the metadata of the installed
distributions only: it starts no process and never calls `pip`, `uv` or `ensurepip`, because a
plugin is never installed for the user.
"""

import shlex
from importlib.metadata import PackageNotFoundError, distribution
from typing import Self, override

from spectrafit.errors import SpectraFitError


class PluginNotInstalledError(SpectraFitError, ImportError):
    """A plugin that a step or spec refers to is not installed.

    Attributes:
        plugin (str): The distribution name of the plugin, as referenced.
    """

    def __init__(self, plugin: str) -> None:
        """Build the message from the plugin name.

        Args:
            plugin (str): The distribution name of the missing plugin.
        """
        super().__init__(
            f"the plugin {plugin!r} is not installed",
            f"install it yourself with: pip install {_shell_word(plugin)} "
            "(SpectraFit never installs one)",
        )
        self.plugin: str = plugin

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[str]]:
        """Pickle by the plugin name, so the error survives a process boundary.

        Returns:
            tuple[type[Self], tuple[str]]: The class and its one argument.
        """
        return (type(self), (self.plugin,))


def _shell_word(plugin: str) -> str:
    """Quote a referenced name so that a shell reads it back as one word, unchanged.

    The install hint is made to be pasted, and the name comes from a step or a spec. A name a
    shell reads as it stands is put in single quotes all the same, so that brackets of an extra
    are never expanded and every distribution name reads alike. A name with a character that is
    not printable is written escaped, so the one-line message holds no line break and no terminal
    control sequence; such a name is no distribution name, so nothing is lost by not installing it.

    Args:
        plugin (str): The referenced name, any text.

    Returns:
        str: The quoted word.
    """
    shown = plugin if plugin.isprintable() else plugin.encode("unicode_escape").decode("ascii")
    quoted = shlex.quote(shown)
    return f"'{shown}'" if quoted == shown else quoted


def plugin_installed(plugin: str) -> bool:
    """Tell whether a plugin distribution is installed, by its metadata alone.

    Args:
        plugin (str): The distribution name.

    Returns:
        bool: True when the metadata of the distribution is found; False for an empty name,
            which `importlib.metadata` refuses with a plain `ValueError`.
    """
    if not plugin:
        return False
    try:
        distribution(plugin)
    except PackageNotFoundError:
        return False
    return True


def require_plugin(plugin: str) -> None:
    """Stop with the typed error when a referenced plugin is not installed.

    Args:
        plugin (str): The distribution name the step or spec refers to.

    Raises:
        PluginNotInstalledError: The distribution is not installed. Nothing is installed.
    """
    if not plugin_installed(plugin):
        raise PluginNotInstalledError(plugin)
