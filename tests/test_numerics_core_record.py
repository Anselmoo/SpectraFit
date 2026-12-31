"""The golden names the spectrafit-core build its fit cases were renewed with.

A change of a fit number must be traceable to a core build: ``tests/golden/numerics/prep.json``
holds ``core`` (version and ``core_sha``). When the installed core differs from the record, the
golden was not renewed with it: run ``uv run poe golden-renew``, which writes the installed
build and refuses changed numbers without a bump of `NUMERICS_EPOCH`.
"""

import json
from pathlib import Path
from typing import Final

import pytest

from tools import numerics_golden as ng

REAL_GOLDEN: Final = Path(__file__).resolve().parent / "golden" / "numerics" / "prep.json"
SHA: Final = "0123456789abcdef0123456789abcdef01234567"


def test_the_golden_records_the_installed_core_build() -> None:
    golden = ng.load_golden(REAL_GOLDEN)
    assert golden is not None
    assert golden.core == ng.installed_core(), (
        "the installed spectrafit-core differs from the build recorded in the golden: "
        f"renew it with {ng.RENEW_COMMAND}"
    )


def test_installed_core_reads_version_and_sha() -> None:
    from importlib.metadata import version  # noqa: PLC0415 - only this test needs it

    from spectrafit_core import _core  # noqa: PLC0415 - same

    build = ng.installed_core()
    assert build.version == version("spectrafit-core")
    assert build.core_sha == json.loads(_core.capabilities())["core_sha"]


def test_core_record_must_be_a_full_commit_sha() -> None:
    with pytest.raises(ValueError, match="core_sha"):
        ng.CoreBuild(version="0.1.4", core_sha="0123456")


def _golden(core: ng.CoreBuild | None) -> ng.NumericsGolden:
    return ng.NumericsGolden(numerics_epoch=1, classes={}, core=core)


def test_renew_records_the_given_core_and_keeps_it_otherwise() -> None:
    old, new = ng.CoreBuild(version="1", core_sha=SHA), ng.CoreBuild(version="2", core_sha=SHA)
    results = ng.compute_results()
    here = ng.platform_class()
    base = ng.renew(results, None, 1, here, old)
    assert base.core == old
    assert ng.renew(results, base, 1, here).core == old
    assert ng.renew(results, base, 1, here, new).core == new


def test_a_golden_without_a_record_stays_valid() -> None:
    assert _golden(None).core is None
