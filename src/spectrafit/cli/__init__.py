"""The `sf` command-line door: Typer, generated from the registered steps.

Only `spectrafit.cli._adapter` imports Typer (import-linter contract `typer-adapter-only`);
`import spectrafit` never imports this package. The console script `sf` is `main`, which runs
the Typer application `app` with the exit codes of `spectrafit.cli._exit_codes`.
"""

from spectrafit.cli._adapter import app, build_cli, exit_code, main, run_cli

__all__ = ["app", "build_cli", "exit_code", "main", "run_cli"]
