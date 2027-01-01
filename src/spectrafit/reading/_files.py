"""What every reader of the read unit shares: the file hash and the error types.

A reader takes the bytes of a file, never a filesystem path, so a door decides where bytes come
from and the readers stay free of path handling.
"""

import hashlib

from spectrafit.errors import SpectraFitError


class ReadError(SpectraFitError, ValueError):
    """A file's bytes cannot be read as the reader's options describe.

    The message is client-safe like every `SpectraFitError`: it names the line or point at
    fault, never an absolute path or a raw OS error text.
    """


class FrameOverCapError(SpectraFitError, ValueError):
    """A frame from a reader's child announces more bytes than its cap; its payload is not read.

    The one error a child exchange catches besides the reply's own `ValidationError`: any other
    ``ValueError`` there is a bug in our code and propagates.
    """


def file_hash(raw: bytes) -> str:
    """Return the content hash of a file's bytes, in the form `SourceFile.sha256` stores.

    Args:
        raw (bytes): The file's bytes, exactly as read.

    Returns:
        str: ``"sha256:"`` followed by 64 lowercase hex digits.

    Examples:
        >>> file_hash(b"")
        'sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
    """
    return "sha256:" + hashlib.sha256(raw).hexdigest()
