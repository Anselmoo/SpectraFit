"""`python -m spectrafit.mcp` starts the stdio server; library warnings go to standard error."""

from spectrafit.errors import warnings_on_stderr
from spectrafit.mcp import serve

if __name__ == "__main__":
    with warnings_on_stderr():
        serve()
