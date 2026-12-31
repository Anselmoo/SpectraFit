"""The one writer of JSON for a door: a non-finite number is ``null``, never a token.

JSON has no ``NaN``, ``Infinity`` or ``-Infinity``; a strict parser refuses all three. Pydantic
writes a non-finite float as ``null`` unless a model's configuration asks for the tokens
(``ser_json_inf_nan="constants"``). `strict_json` is the writer of the CLI ``--json`` output and
of the report JSON: it dumps a model and refuses, instead of passing on, a text that a strict
parser would not read. A masked point (``null`` on disk) is the same encoding.
"""

import json

from pydantic import BaseModel

from spectrafit.errors import OutputWriteError


def strict_json(model: BaseModel, *, indent: int | None = None) -> str:
    """Dump a model as JSON that a strict parser reads: a non-finite number is ``null``.

    Args:
        model (BaseModel): The output.
        indent (int | None): Spaces of one indent level; None for one line.

    Returns:
        str: The model's JSON, exactly what `BaseModel.model_dump_json` writes.

    Raises:
        OutputWriteError: The text holds a ``NaN``, ``Infinity`` or ``-Infinity`` token, as
            a model configured with ``ser_json_inf_nan="constants"`` writes it.

    Examples:
        >>> from pydantic import BaseModel
        >>> class Cell(BaseModel):
        ...     value: float
        >>> strict_json(Cell.model_construct(value=float("nan")))
        '{"value":null}'
    """
    text = model.model_dump_json(indent=indent)
    tokens: list[str] = []
    json.loads(text, parse_constant=tokens.append)
    if tokens:
        problem = (
            f"the output {type(model).__name__} holds the token {tokens[0]}, which is not JSON"
        )
        raise OutputWriteError(
            problem, "write the number as null: drop ser_json_inf_nan='constants' from the model"
        )
    return text
