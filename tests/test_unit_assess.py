"""The `assess` package is an activity unit and holds only its own steps."""

import importlib

from spectrafit.steps import UNIT_PACKAGE, registered_steps

PACKAGE = "spectrafit.assess"


def test_the_package_belongs_to_a_unit() -> None:
    assert "assess" in UNIT_PACKAGE.values()
    doc = importlib.import_module(PACKAGE).__doc__
    assert doc is not None
    assert doc.strip()


def test_every_step_in_the_package_declares_its_unit() -> None:
    steps = [step for step in registered_steps() if step.__module__.startswith(PACKAGE + ".")]
    assert all(UNIT_PACKAGE[step.unit] == "assess" for step in steps)
