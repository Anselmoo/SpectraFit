"""The numbers a runner brings back for its platform class, and how they are stored.

`test_a_runner_reaches_the_numbers_of_its_class` measures the golden numerics set, the fit summaries
and the replay answers on the runner it is on and writes them, exact, to the JUnit and, if nobody
stored its class, to the log. Its four copies are one test on four runners: in a run split four ways
by the SHA-256 of the test id each lands in another part. The other tests here hold the reader of
`tests.replay.runner_numbers` to its rules, on the committed numbers under a made-up class and in a
temporary folder.
"""

import hashlib
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final
from xml.sax.saxutils import escape

import pytest
from tests.replay import runner_numbers as rn

from spectrafit.project import hashing
from tools import numerics_golden as ng

COPIES: Final = ("a", "b", "e", "h")
"""One id per part of a run split four ways, see `test_the_copies_land_on_four_runners`."""
OTHER: Final = "v2-darwin27-arm64-numpy2.5.5-accelerate+py3.13.13+cpu-neon+core1"


@pytest.mark.replay
@pytest.mark.parametrize("copy", COPIES)
def test_a_runner_reaches_the_numbers_of_its_class(
    copy: str,
    record_property: Callable[[str, object], None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    del copy
    numbers = rn.measure()
    record_property(rn.LABEL, numbers.model_dump_json())
    stored = rn.load_stored(rn.GOLDEN)
    held = rn.is_stored(numbers, stored)
    if not held:
        with capsys.disabled():
            sys.stdout.write(f"\n{rn.log_line(numbers)}\n")
    assert rn.findings(numbers, stored) == []
    if not held:
        pytest.skip(f"no runner of {numbers.platform_class} stored numbers; these are recorded")


@pytest.mark.parametrize(
    ("named", "runner"),
    [("GitHub Actions 7", "GitHub Actions 7"), ("", "unnamed"), (None, "unnamed")],
)
def test_a_record_never_holds_the_name_of_the_host(
    monkeypatch: pytest.MonkeyPatch, named: str | None, runner: str
) -> None:
    """Only a GitHub runner gives its record a name."""
    monkeypatch.setattr(platform, "node", lambda: "planted-host")
    monkeypatch.setattr(ng, "compute_results", dict)
    monkeypatch.setattr(ng, "compute_fits", dict)
    monkeypatch.setattr(rn, "stable_cases", tuple)
    if named is None:
        monkeypatch.delenv("RUNNER_NAME", raising=False)
    else:
        monkeypatch.setenv("RUNNER_NAME", named)
    numbers = rn.measure()
    assert numbers.runner == runner
    assert "planted-host" not in rn.log_line(numbers)


@pytest.mark.replay
def test_the_record_reaches_the_junit_of_a_run_with_workers(tmp_path: Path) -> None:
    """A property of the test suite is lost in a pytest-xdist worker, one of the test is not."""
    name = test_a_runner_reaches_the_numbers_of_its_class.__name__
    junit = tmp_path / "junit.xml"
    options = ("-q", "--no-cov", "-p", "no:cacheprovider", "-n", "1", f"--junitxml={junit}")
    basetemp = f"--basetemp={tmp_path / 'inner'}"
    done = subprocess.run(  # noqa: S603  # fixed argv, the interpreter of the tests
        [sys.executable, "-m", "pytest", *options, basetemp, f"{Path(__file__)}::{name}[a]"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout
    assert len(rn.read_records(junit)) == 1


def test_the_copies_land_on_four_runners() -> None:
    name = test_a_runner_reaches_the_numbers_of_its_class.__name__
    ids = [f"tests/{Path(__file__).name}::{name}[{copy}]" for copy in COPIES]
    shards = {int(hashlib.sha256(one.encode()).hexdigest(), 16) % 4 for one in ids}
    assert shards == {0, 1, 2, 3}


@pytest.fixture
def golden(tmp_path: Path) -> Path:
    """Copy the committed numbers into a folder.

    Args:
        tmp_path (Path): The folder.

    Returns:
        Path: Its golden folder.
    """
    for path in rn.paths(rn.GOLDEN):
        copy = tmp_path / path.relative_to(rn.GOLDEN)
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(path.read_bytes())
    return tmp_path


def _numbers(runner: str = "one", platform_class: str = OTHER) -> rn.RunnerNumbers:
    stored = rn.load_stored(rn.GOLDEN)
    assert stored.numerics.core is not None
    key = next(iter(stored.numerics.classes))
    return rn.RunnerNumbers(
        runner=runner,
        platform_class=platform_class,
        numerics_epoch=hashing.NUMERICS_EPOCH,
        core=stored.numerics.core,
        results=stored.numerics.classes[key],
        fits=stored.fits.classes[key],
        answers=stored.answers.classes[key],
    )


def _nudged(numbers: rn.RunnerNumbers, part: str) -> rn.RunnerNumbers:
    """Change the last bit of one number, or one digest.

    Args:
        numbers (rn.RunnerNumbers): The numbers.
        part (str): ``results``, ``fits`` or ``answers``.

    Returns:
        rn.RunnerNumbers: Its copy with the change.
    """
    if part == "answers":
        name = min(numbers.answers)
        return numbers.model_copy(update={part: numbers.answers | {name: "sha256:" + "1" * 64}})
    if part == "fits":
        fit = numbers.fits["gaussian"]
        chi2 = ng.encode_float(ng.decode_float(fit.chi2) * (1 + 2**-52))
        moved = fit.model_copy(update={"chi2": chi2})
        return numbers.model_copy(update={part: numbers.fits | {"gaussian": moved}})
    case = numbers.results["fit_lorentzian"]
    first = ng.encode_float(ng.decode_float(case.values[0]) * (1 + 2**-52))
    held = case.model_copy(update={"values": (first, *case.values[1:])})
    return numbers.model_copy(update={part: numbers.results | {"fit_lorentzian": held}})


def _junit(path: Path, *records: rn.RunnerNumbers) -> Path:
    quoted = [escape(record.model_dump_json(), {'"': "&quot;"}) for record in records]
    held = "".join(f'<property name="{rn.LABEL}" value="{one}" />' for one in quoted)
    text = f"<testsuites><testsuite><properties>{held}</properties></testsuite></testsuites>"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_numbers_come_back_exact_from_a_junit_and_from_a_log(tmp_path: Path) -> None:
    one, two = _numbers("one"), _numbers("two")
    junit = _junit(tmp_path / "junit.xml", one, two)
    log = tmp_path / "gate.log"
    log.write_text(f"3 passed\n{rn.log_line(one)}\nother text\n", encoding="utf-8")
    assert rn.read_records(junit) == [one, two]
    assert rn.read_records(log) == [one]


@pytest.mark.parametrize("part", ["results", "fits", "answers"])
def test_one_bit_in_the_own_class_is_a_finding(part: str) -> None:
    stored = rn.load_stored(rn.GOLDEN)
    here = _numbers(platform_class=next(iter(stored.numerics.classes)))
    assert rn.is_stored(here, stored)
    assert rn.findings(here, stored) == []
    assert len(rn.findings(_nudged(here, part), stored)) == 1


def test_a_class_nobody_stored_is_held_to_the_tolerance_across_classes() -> None:
    stored, there = rn.load_stored(rn.GOLDEN), _numbers()
    assert not rn.is_stored(there, stored)
    assert rn.findings(_nudged(_nudged(there, "answers"), "fits"), stored) == []
    fit = there.fits["gaussian"]
    far = fit.model_copy(
        update={"chi2": ng.encode_float(ng.decode_float(fit.chi2) * (1 + 1.1e-10))}
    )
    found = rn.findings(there.model_copy(update={"fits": there.fits | {"gaussian": far}}), stored)
    assert len(found) == len(stored.fits.classes) >= 1, "one finding per stored class"
    assert all("gaussian.chi2" in one for one in found)


def test_two_runners_that_agree_add_their_class_to_the_three_files(
    golden: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, junit = rn.load_stored(golden), _junit(golden / "j.xml", _numbers(), _numbers("two"))
    assert rn.main([str(junit)], golden) == 0
    assert f"2 runners agree on {OTHER}" in capsys.readouterr().out
    after = rn.load_stored(golden)
    assert after.numerics.classes == before.numerics.classes | {OTHER: _numbers().results}
    assert after.numerics.core == before.numerics.core
    assert after.fits.classes == before.fits.classes | {OTHER: _numbers().fits}
    assert after.answers.classes == before.answers.classes | {OTHER: _numbers().answers}
    held = [path.read_bytes() for path in rn.paths(golden)]
    assert rn.main([str(junit)], golden) == 0
    assert [path.read_bytes() for path in rn.paths(golden)] == held


def test_one_runner_twice_counts_once(golden: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert rn.main([str(_junit(golden / "j.xml", _numbers(), _numbers()))], golden) == 0
    assert f"1 runner agrees on {OTHER}" in capsys.readouterr().out


@pytest.mark.parametrize("part", ["results", "fits", "answers"])
def test_two_runners_that_differ_in_one_bit_are_refused(
    golden: Path, part: str, capsys: pytest.CaptureFixture[str]
) -> None:
    held = [path.read_bytes() for path in rn.paths(golden)]
    junit = _junit(golden / "j.xml", _numbers(), _nudged(_numbers("two"), part))
    assert rn.main([str(junit)], golden) == 1
    assert f"{OTHER}: two differs from one in {part}" in capsys.readouterr().out
    assert [path.read_bytes() for path in rn.paths(golden)] == held


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"numerics_epoch": hashing.NUMERICS_EPOCH + 1}, "numerics_epoch"),
        ({"core": ng.CoreBuild(version="0.1.4.dev1", core_sha="0" * 40)}, "spectrafit-core"),
    ],
)
def test_numbers_of_another_epoch_or_core_build_are_refused(
    golden: Path,
    change: dict[str, int | ng.CoreBuild],
    said: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    held = [path.read_bytes() for path in rn.paths(golden)]
    junit = _junit(golden / "j.xml", _numbers().model_copy(update=change))
    assert rn.main([str(junit)], golden) == 1
    assert said in capsys.readouterr().out
    assert [path.read_bytes() for path in rn.paths(golden)] == held


def test_a_file_without_numbers_is_refused(
    golden: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert rn.main([str(_junit(golden / "j.xml"))], golden) == 1
    assert "no numbers of a runner" in capsys.readouterr().out
