"""One interpreter that parses many PDFs, so that a fuzz test runs its full profile.

A read of a PDF starts a child that costs about 0.35 s per file: 10 000 examples of one test would
take an hour. The program here runs what the two children of `read_pdf_tables` run on the bytes
(`_pdf_text.answer`, then `_pdf_render._render` of the first page) for one file after another in
`tests.hdf5_worker.Hdf5Worker`, about a millisecond for most files. The page is rendered only when
the guarded text layer was read, as the product renders only pages it has checked. An interpreter
that loops is killed after `DEADLINE_S`, which stays a known outcome, as the product kills its
child at the read's deadline.
"""

from typing import Final

from spectrafit.reading import PdfTableOptions

DEADLINE_S: Final = 4.0
"""Seconds one file may take before the interpreter is killed."""

_PROGRAM: Final = """
import contextlib, json, os, sys, tempfile, traceback
with contextlib.suppress(ImportError, ValueError, OSError):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))
import pdfplumber.display
import spectrafit.reading._pdf_guard
from spectrafit.reading import PdfTableOptions
from spectrafit.reading._pdf_render import RenderRequest, _render
from spectrafit.reading._pdf_text import TextRequest, answer

options = PdfTableOptions.model_validate_json(__OPTIONS__)
page = RenderRequest(page=0, resolution=options.resolution, max_pixels=options.max_pixels)
home = os.getcwd()
sys.stdout.write("ready\\n")
sys.stdout.flush()
while line := sys.stdin.buffer.readline():
    job = json.loads(line)
    data = sys.stdin.buffer.read(job["size"])
    os.chdir(job["work"])
    tempfile.tempdir = os.environ["TMPDIR"] = job["temp"]
    failure = ""
    try:
        head = answer(TextRequest(options=options, seconds=options.deadline_s), data)[0]
        reply = json.loads(head)
        if reply["status"] == "read" and reply["pages"]:
            _render(data, page)
    except MemoryError:
        pass
    except BaseException:
        failure = traceback.format_exc()
    os.chdir(home)
    sys.stdout.write(json.dumps(failure) + "\\n")
    sys.stdout.flush()
"""


def pdf_program(options: PdfTableOptions) -> str:
    """Give the program of a worker that parses PDFs.

    Args:
        options (PdfTableOptions): The caps, deadline and resolution of every read.

    Returns:
        str: The program for `tests.hdf5_worker.Hdf5Worker`.
    """
    return _PROGRAM.replace("__OPTIONS__", repr(options.model_dump_json()))
