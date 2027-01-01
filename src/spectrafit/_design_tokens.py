"""Colours and fonts used by reports, plots and the terminal.

The CLI theme (``cli/_theme.py``), the report style (``report/_style.py``) and the plot styles
(``show/style.py``) take their colours from here, so a value lives in one place; the report also
takes its font stacks and scales. The module sits beside
``errors.py``: the CLI must not import ``spectrafit.report`` (``sf --help`` loads no unit),
and the report must not import the CLI door. It is plain data on pydantic and the
standard library.

``warning`` is a sand colour, not orange: ``oklch(0.50 0.09 78)`` = ``#7f5c1d`` light and
``oklch(0.75 0.09 78)`` = ``#cda76b`` dark; ``warning-soft`` is that sand at the alphas .10 light
and .16 dark.
"""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

type Theme = Literal["light", "dark"]
"""The two themes."""


class Token(BaseModel):
    """One colour token in both themes.

    Attributes:
        name (str): The token name, without the ``--sf-`` prefix of its CSS variable.
        light (str): The light value: ``#rrggbb`` or ``rgba(r,g,b,a)``.
        dark (str): The dark value, same forms.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    light: str
    dark: str

    def value(self, theme: Theme) -> str:
        """Give the value in one theme.

        Args:
            theme (Theme): ``light`` or ``dark``.

        Returns:
            str: The CSS colour.

        Examples:
            >>> SURFACE_PAGE.value("light")
            '#f2f2f7'
        """
        return self.light if theme == "light" else self.dark


SURFACE_PAGE: Final = Token(name="surface-page", light="#f2f2f7", dark="#000000")
SURFACE_CARD: Final = Token(name="surface-card", light="#ffffff", dark="#1c1c1e")
BORDER_SUBTLE: Final = Token(
    name="border-subtle", light="rgba(60,60,67,.29)", dark="rgba(84,84,88,.65)"
)
BORDER_STRONG: Final = Token(name="border-strong", light="#c7c7cc", dark="#48484a")
TEXT_PRIMARY: Final = Token(name="text-primary", light="#000000", dark="#ffffff")
TEXT_SECONDARY: Final = Token(
    name="text-secondary", light="rgba(60,60,67,.60)", dark="rgba(235,235,245,.60)"
)
SUCCESS: Final = Token(name="success", light="#34c759", dark="#30d158")
"""``success`` = ``system-green``."""
WARNING: Final = Token(name="warning", light="#7f5c1d", dark="#cda76b")
"""``warning``: sand, not orange."""
WARNING_SOFT: Final = Token(
    name="warning-soft", light="rgba(127,92,29,.10)", dark="rgba(205,167,107,.16)"
)
"""``warning-soft``: the sand of `WARNING` at soft alphas."""
DANGER: Final = Token(name="danger", light="#ff3b30", dark="#ff453a")
"""``danger`` = ``system-red``."""

FONT_BODY: Final = "'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif"
"""``--font-body`` and ``--font-display``."""

FONT_MONO: Final = "'JetBrains Mono','IBM Plex Mono',ui-monospace,'SFMono-Regular',monospace"
"""``--font-mono``."""

SPACE_2: Final = "8px"
SPACE_3: Final = "12px"
SPACE_4: Final = "16px"
SPACE_5: Final = "24px"
SPACE_6: Final = "32px"
RADIUS_MD: Final = "10px"
RADIUS_LG: Final = "16px"
RADIUS_FULL: Final = "999px"
TEXT_XS: Final = "0.75rem"
TEXT_SM: Final = "0.8125rem"
TEXT_BASE: Final = "1rem"
TEXT_2XL: Final = "1.875rem"
LEADING_TIGHT: Final = "1.1"
LEADING_NORMAL: Final = "1.55"
TRACKING_TIGHT: Final = "-0.02em"
TRACKING_WIDE: Final = "0.04em"
WEIGHT_REGULAR: Final = "400"
WEIGHT_SEMIBOLD: Final = "600"
LAYOUT_CONTENT: Final = "1120px"
SHADOW_SM: Final = "0 1px 3px hsl(0 0% 0% / 0.08),0 1px 2px hsl(0 0% 0% / 0.05)"
"""``--shadow-sm``, the shadow of the Card component."""
