r"""Check an expression string: ASCII only, within the limits, no LaTeX, and list its names.

The step reads the text as the string door does, in its order: the character limit, which bounds
what a refusal can list, the ASCII check, the lexical stage (LaTeX input is not native, so
``\frac{a}{b}`` is refused with the string door's error), then the full parse, whose tree limits
refuse with the text of `spectrafit.model.ir.limits`, as in the string and Python doors. The step
has no model context: every bare name it reads is taken as an axis, so only the grammar and the
limits refuse, never an undeclared name.
"""

import re
from typing import Annotated, Final, override

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from spectrafit.model.ascii_names import require_ascii
from spectrafit.model.ir.limits import MAX_CHARACTERS, check_length
from spectrafit.model.ir.nodes import RESERVED_NAMES
from spectrafit.model.ir.text import parse, require_tokens
from spectrafit.steps import Door, FetchDocument, Step, register_step

MAX_EXPRESSION_LENGTH: Final = MAX_CHARACTERS
"""Most characters of an expression text: `spectrafit.model.ir.limits.MAX_CHARACTERS`."""

type TokenExpression = Annotated[
    str, AfterValidator(check_length), AfterValidator(require_ascii), AfterValidator(require_tokens)
]
"""An ASCII expression string within the character limit that the string door can read."""

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ExpressionReport(BaseModel):
    """Result of checking an expression.

    Attributes:
        expression (str): The checked expression, unchanged.
        length (int): Number of characters.
        names (tuple[str, ...]): Distinct identifiers used, sorted.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    expression: str
    length: int
    names: tuple[str, ...]


def check_expression(expression: str) -> ExpressionReport:
    r"""List the identifiers of an expression.

    A character that the string door cannot read, as the ``\`` of ``\frac{a}{b}``, is refused
    with the string door's `ExpressionSyntaxError`: LaTeX input is not native.

    Args:
        expression (str): The expression text.

    Returns:
        ExpressionReport: The expression, its length and its sorted distinct names.
    """
    require_tokens(check_length(expression))
    names = tuple(sorted(set(_NAME.findall(expression))))
    return ExpressionReport(expression=expression, length=len(expression), names=names)


@register_step
class ExpressionCheckStep(Step):
    """Check that an expression is plain ASCII and list the names in it.

    The summary spells a power ``x**2``: ``**`` is the only power spelling.

    Attributes:
        expression (TokenExpression): The expression text.
    """

    unit = "model"
    kind = "expression_check"
    summary = (
        "Check an expression string (plain ASCII only: use mu, sigma, lambda_, *, /, -, "
        "sqrt(x), x**2) and list the names it uses."
    )
    output_model = ExpressionReport

    expression: TokenExpression = Field(min_length=1)

    @field_validator("expression")
    @classmethod
    def _within_limits(cls, expression: str) -> str:
        """Parse the text, which refuses it over a tree limit or against the grammar.

        Args:
            expression (str): The plain ASCII expression text, within the character limit.

        Returns:
            str: The text, unchanged.
        """
        names = set(_NAME.findall(expression)) - RESERVED_NAMES
        parse(expression, axes=tuple(sorted(names)))
        return expression

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ExpressionReport:
        """List the identifiers of the expression.

        Args:
            fetch (FetchDocument | None): Unused: the step reads no stored document.
            door (Door): Unused: the output records no door.

        Returns:
            ExpressionReport: Length and sorted distinct names.
        """
        return check_expression(self.expression)
