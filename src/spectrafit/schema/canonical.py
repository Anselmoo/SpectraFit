"""Canonical JSON for content identity: RFC 8785 (JCS) writer and its matching reader."""

import json
import math
from typing import Final, cast

import rfc8785
from pydantic import JsonValue

from spectrafit.errors import SchemaError, describe, shorten

_SAFE_INTEGER: Final = 2**53 - 1
_WRITE_NEXT: Final = (
    "write only finite floats, integers within plus or minus (2^53 - 1) and valid Unicode"
)
_READ_NEXT: Final = "pass UTF-8 JSON with unique keys and finite numbers"
_DEPTH_NEXT: Final = "nest the value less deeply"


def canonical_json(value: JsonValue) -> bytes:
    """Serialise a JSON value to its RFC 8785 (JCS) canonical UTF-8 bytes.

    Args:
        value (JsonValue): The JSON-shaped value to serialise.

    Returns:
        bytes: Canonical bytes: sorted keys, no whitespace, shortest number form.

    Raises:
        SchemaError: If ``value`` holds a non-finite float, an integer outside plus or
            minus (2^53 - 1) or a string with a lone surrogate; the message names the
            offending value. Also if it is nested deeper than the interpreter's recursion
            limit (the ``RecursionError`` is chained), the limit ``parse_json`` applies
            when reading.
    """
    try:
        return rfc8785.dumps(value)
    except ValueError as error:  # CanonicalizationError, or UnicodeEncodeError for a surrogate
        problem = f"value cannot be written as canonical JSON: {describe(error)}"
        raise SchemaError(problem, _WRITE_NEXT) from error
    except RecursionError as error:
        problem = "value is nested too deeply to write as canonical JSON"
        raise SchemaError(problem, _DEPTH_NEXT) from error


def _finite(number: float) -> float:
    if not math.isfinite(number):  # float("1e999") is inf, not an error
        message = "number literal overflows a double"
        raise ValueError(message)
    return number


def _parse_int(text: str) -> int | float:
    number = int(text)
    if -_SAFE_INTEGER <= number <= _SAFE_INTEGER:
        return number
    return _finite(float(text))


def _parse_float(text: str) -> float:
    return _finite(float(text))


def _reject_constant(text: str) -> float:
    message = f"{text} is not JSON and never appears in a stored document"
    raise ValueError(message)


def _reject_duplicates(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            message = f"duplicate key {shorten(key)} in stored JSON object"
            raise ValueError(message)
        result[key] = value
    return result


def normalised(value: JsonValue) -> JsonValue:
    """Return a value as canonical JSON reads it back (``1.0`` is then ``1``).

    Args:
        value (JsonValue): A value this code made; nothing is read from outside.

    Returns:
        JsonValue: The value that `parse_json` gives for its canonical bytes.

    Raises:
        SchemaError: If `canonical_json` cannot write the value.
    """  # noqa: DOC502  # raised by canonical_json
    return parse_json(canonical_json(value))


def canonical_bytes(own: bytes) -> bytes:
    """Return JSON text that this code has just written in its canonical form.

    Args:
        own (bytes): The output of a serialiser, such as ``model_dump_json``.

    Returns:
        bytes: The RFC 8785 form of the same value.

    Raises:
        SchemaError: If the text is no JSON or `canonical_json` cannot write its value.
    """  # noqa: DOC502  # raised by parse_json and canonical_json
    return canonical_json(parse_json(own))


def parse_json(data: bytes) -> JsonValue:
    """Read stored JSON so that canonical bytes re-hash to themselves.

    JCS writes a float of 2^53 or more as plain digits (``1e20`` becomes
    ``100000000000000000000``). Read as ``int`` it would fall outside the integer
    domain and could not be written again, so integers beyond plus or minus
    (2^53 - 1) are read back as the float they were written from. Conversely a
    whole-valued float below that limit is written without a fraction and read back
    as ``int`` (``7000.0`` becomes ``7000``): a reader takes number types, and array
    dtypes, from the schema, never from the parsed JSON.

    Args:
        data (bytes): UTF-8 JSON text.

    Returns:
        JsonValue: The parsed value; safe integers are ``int``, larger ones ``float``.

    Raises:
        SchemaError: If ``data`` is not valid UTF-8 (UTF-16 and UTF-32 are refused), is
            not valid JSON, contains ``NaN``, ``Infinity`` or ``-Infinity`` or a number
            literal that overflows a double (``1e999``), has an object with a duplicate
            key, or is nested deeper than the interpreter's recursion limit. The cause
            (``UnicodeDecodeError``, ``JSONDecodeError``, ``RecursionError`` or the
            ``ValueError`` of a hook) is chained and the problem is its first line.
    """
    try:
        text = data.decode("utf-8")  # strict: json.loads would sniff UTF-16 and UTF-32
        # json.loads yields only JSON types, so the cast is exact.
        return cast(
            "JsonValue",
            json.loads(
                text,
                parse_int=_parse_int,
                parse_float=_parse_float,
                parse_constant=_reject_constant,
                object_pairs_hook=_reject_duplicates,
            ),
        )
    except ValueError as error:  # UnicodeDecodeError, JSONDecodeError or a hook's error
        raise SchemaError(describe(error), _READ_NEXT) from error
    except RecursionError as error:
        problem = "JSON nested too deeply"
        raise SchemaError(problem, _DEPTH_NEXT) from error
