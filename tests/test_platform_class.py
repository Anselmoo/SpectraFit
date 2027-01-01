"""The platform class and the cross-class tolerance have one definition, in ``src``.

The replay verdict and the golden numerics (``tools/numerics_golden.py``) share
``spectrafit.project.platform``: one `RTOL`, one `PlatformFacts`, one `platform_class`. The key
of fixed facts is pinned here so that it cannot drift silently, since a stored golden class and
a replay artefact's class are compared by that string.

The second half holds fits to the two tolerance classes: bit for bit within a class,
and across classes chi-square, parameters and optima by `tools.numerics_golden.compare_fits`.
"""

import ast
import itertools
import math
import re
from importlib import metadata
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.project import hashing
from spectrafit.project import platform as platform_module
from tools import numerics_golden as ng

ROOT: Final = Path(__file__).resolve().parent.parent


def _definitions() -> tuple[list[Path], list[Path], list[Path], list[Path], list[Path]]:
    rtol: list[Path] = []
    functions: list[Path] = []
    classes: list[Path] = []
    offence: list[Path] = []
    old_offence: list[Path] = []
    for folder in ("src", "tools"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.FunctionDef) and node.name == "platform_class":
                    functions.append(path)
                elif isinstance(node, ast.FunctionDef) and node.name == "relative_offence":
                    offence.append(path)
                elif isinstance(node, ast.FunctionDef) and node.name == "_offence":
                    old_offence.append(path)
                elif isinstance(node, ast.ClassDef) and node.name == "PlatformFacts":
                    classes.append(path)
                elif isinstance(node, ast.Assign | ast.AnnAssign):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id == "RTOL" for t in targets):
                        rtol.append(path)
    return rtol, functions, classes, offence, old_offence


def test_each_definition_exists_once_in_src_and_tools() -> None:
    home = ROOT / "src" / "spectrafit" / "project" / "platform.py"
    assert _definitions() == ([home], [home], [home], [home], [])


def test_the_golden_tool_re_exports_the_one_definition() -> None:
    assert ng.platform_class is platform_module.platform_class
    assert ng.PlatformFacts is platform_module.PlatformFacts
    assert ng.RTOL is platform_module.RTOL
    assert ng.relative_offence is platform_module.relative_offence
    assert not hasattr(ng, "_offence")


def test_the_key_of_fixed_facts_is_pinned() -> None:
    darwin = platform_module.PlatformFacts(
        system="darwin",
        os_release="27.2.1",
        libc="",
        machine="arm64",
        numpy_version="2.5.4",
        blas_name="accelerate",
        blas_version="unknown",
        python_version="3.13.13",
        cpu_family="x86_v3",
        core_build="0.2.0.abcdef012345",
    )
    linux = platform_module.PlatformFacts(
        system="linux",
        os_release="6.8.0-1012-azure",
        libc="glibc2.41",
        machine="aarch64",
        numpy_version="2.5.4",
        blas_name="scipy-openblas",
        blas_version="0.3.30",
        python_version="3.13.13",
        cpu_family="x86_v3",
        core_build="0.2.0.abcdef012345",
    )
    tail = "+py3.13.13+cpu-x86_v3+core0.2.0.abcdef012345"
    assert darwin.key() == "v2-darwin27-arm64-numpy2.5.4-accelerate" + tail
    assert linux.key() == "v2-linux-glibc2.41-arm64-numpy2.5.4-scipy-openblas0.3.30" + tail
    assert platform_module.RTOL == 1e-12


KEY_FORMAT: Final = re.compile(
    r"^v2-(darwin[0-9]+|linux-[a-z]+[0-9.]+|linux|[a-z0-9]+)-(arm64|x86_64|[a-z0-9_]+)"
    r"-numpy[0-9][0-9a-z.]*-[a-z0-9._-]+"
    r"\+py3\.[0-9]+\.[0-9a-z.]+\+cpu-[a-z0-9_.]+\+core[0-9][0-9a-z.]*$"
)


def test_the_key_of_this_machine_has_the_documented_shape() -> None:
    here = platform_module.platform_class()
    assert KEY_FORMAT.fullmatch(here) is not None, here
    assert here == platform_module.PlatformFacts.current().key()
    assert here.count("-numpy") == 1


class _Sys:
    def __init__(self, name: str) -> None:
        self.platform = name


class _Stdlib:
    """The few `platform` functions `PlatformFacts.current` reads, with fixed answers."""

    @staticmethod
    def mac_ver() -> tuple[str, tuple[str, str, str], str]:
        return ("27.2.1", ("", "", ""), "arm64")

    @staticmethod
    def release() -> str:
        return "6.8.0-1012-azure"

    @staticmethod
    def libc_ver() -> tuple[str, str]:
        return ("glibc", "2.41")

    @staticmethod
    def machine() -> str:
        return "x86_64"

    @staticmethod
    def python_version() -> str:
        return "3.15.0a1+"


@pytest.mark.parametrize(
    ("system", "release"),
    [("darwin", "27.2.1"), ("linux", "6.8.0-1012-azure"), ("win32", "6.8.0-1012-azure")],
)
def test_the_current_facts_take_the_macos_version_only_on_darwin(
    monkeypatch: pytest.MonkeyPatch, system: str, release: str
) -> None:
    monkeypatch.setattr(platform_module, "sys", _Sys(system))
    monkeypatch.setattr(platform_module, "platform", _Stdlib)
    facts = platform_module.PlatformFacts.current()
    assert facts.system == system
    assert facts.os_release == release
    assert facts.libc == "glibc2.41"
    assert facts.machine == "x86_64"
    assert facts.numpy_version == platform_module.np.__version__
    assert facts.python_version == "3.15.0a1."


@pytest.mark.parametrize(
    ("system", "libc", "system_part"),
    [("win32", "", "win32"), ("linux", "", "linux"), ("freebsd14", "glibc2.41", "freebsd14")],
)
def test_the_key_names_the_system_alone_off_darwin_and_without_a_linux_libc(
    system: str, libc: str, system_part: str
) -> None:
    facts = platform_module.PlatformFacts(
        system=system,
        os_release="10",
        libc=libc,
        machine="AMD64",
        numpy_version="2.5.4",
        blas_name="openblas",
        blas_version="unknown",
        python_version="3.13.13",
        cpu_family="x86_v3",
        core_build="0.2.0.abcdef012345",
    )
    tail = "+py3.13.13+cpu-x86_v3+core0.2.0.abcdef012345"
    assert facts.key() == f"v2-{system_part}-x86_64-numpy2.5.4-openblas{tail}"


def _show_config_with_blas_text(mode: str) -> dict[str, dict[str, str]]:
    """Answer `numpy.show_config` with a BLAS section that is text, not a mapping.

    Args:
        mode (str): The requested mode, unused.

    Returns:
        dict[str, dict[str, str]]: A build report with ``blas`` as text.
    """
    del mode
    return {"Build Dependencies": {"blas": "none"}}


def test_a_numpy_build_report_whose_blas_section_is_no_mapping_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform_module.np, "show_config", _show_config_with_blas_text)
    with pytest.raises(ValidationError, match="blas"):
        platform_module.PlatformFacts.current()


FACTS: Final = platform_module.PlatformFacts(
    system="linux",
    os_release="6.8",
    libc="glibc2.35",
    machine="x86_64",
    numpy_version="2.5.5",
    blas_name="scipy-openblas",
    blas_version="0.3.34",
    python_version="3.13.13",
    cpu_family="x86_v3",
    core_build="0.2.0.abcdef012345",
)
UNVERSIONED: Final = "linux-glibc2.35-x86_64-numpy2.5.5-scipy-openblas0.3.34"
"""The key that a release before the key version stored for `FACTS`."""

CHANGES: Final = [
    ("python_version", "3.14.0"),
    ("core_build", "0.2.0.0123456789ab"),
    ("cpu_family", "x86_v3.x86_v4"),
]


@pytest.mark.parametrize(("fact", "value"), CHANGES)
def test_key_version_2_tells_python_core_build_and_cpu_family_apart(fact: str, value: str) -> None:
    """Two runs that differ in one of the facts that make up the key are two classes."""
    other = FACTS.model_copy(update={fact: value})
    assert other.key() != FACTS.key()
    assert not platform_module.same_class(FACTS.key(), other.key())
    assert not platform_module.same_class(other.key(), FACTS.key())


@pytest.mark.parametrize(("fact", "value"), [("python_version", FACTS.python_version), *CHANGES])
def test_a_stored_key_without_the_key_version_reads_by_the_facts_it_names(
    fact: str, value: str
) -> None:
    """An old key is of the class of today whatever the three facts it does not name."""
    assert platform_module.same_class(UNVERSIONED, FACTS.model_copy(update={fact: value}).key())


@pytest.mark.parametrize(
    "stored",
    [
        "linux-glibc2.35-x86_64-numpy2.5.4-scipy-openblas0.3.34",
        UNVERSIONED[:-1],
        UNVERSIONED + "0",
        "",
        "v2-" + UNVERSIONED,
        FACTS.key().replace("v2-", "v3-", 1),
        FACTS.key() + "x",
    ],
    ids=["numpy", "shorter", "longer", "empty", "no-tail", "newer-key-version", "longer-tail"],
)
def test_a_stored_key_version_or_fact_that_differs_is_another_class(stored: str) -> None:
    assert not platform_module.same_class(stored, FACTS.key())


def test_two_keys_without_a_key_version_are_compared_as_text() -> None:
    assert platform_module.same_class(UNVERSIONED, UNVERSIONED)
    assert not platform_module.same_class(FACTS.key(), UNVERSIONED)


def test_the_key_version_2_facts_of_this_machine_come_from_the_installed_packages() -> None:
    facts = platform_module.PlatformFacts.current()
    distribution = metadata.distribution("spectrafit-core")
    assert facts.core_build.startswith(distribution.version.replace("+", "."))
    simd = platform_module.np.show_config(mode="dicts")["SIMD Extensions"]
    assert facts.cpu_family == (".".join(simd.get("found", [])).lower() or "baseline")


class _Wheel:
    """A distribution whose metadata has a local version and the given project links."""

    version = "0.2.0+local"

    def __init__(self, links: list[str] | None) -> None:
        self._links = links
        self.metadata = self

    def get_all(self, name: str) -> list[str] | None:
        assert name == "Project-URL"
        return self._links


@pytest.mark.parametrize(
    ("links", "build"),
    [
        (None, "0.2.0.local"),
        (["Homepage, https://example.org/" + "a" * 40], "0.2.0.local"),
        (["Source-Commit, https://example.org/commit/" + "ab" * 20], "0.2.0.local.abababababab"),
        (["Source-Commit, https://example.org/commit/abc"], "0.2.0.local"),
    ],
    ids=["no-links", "another-link", "commit", "short-commit"],
)
def test_the_core_build_is_the_version_and_the_commit_of_the_wheel(
    monkeypatch: pytest.MonkeyPatch, links: list[str] | None, build: str
) -> None:
    def installed(name: str) -> _Wheel:
        assert name == "spectrafit-core"
        return _Wheel(links)

    monkeypatch.setattr(platform_module.metadata, "distribution", installed)
    facts = platform_module.PlatformFacts.current()
    assert facts.core_build == build
    assert platform_module.same_class(facts.key(), facts.key())


def _show_config_without_simd(mode: str) -> dict[str, dict[str, dict[str, str]]]:
    """Answer `numpy.show_config` without the section on instruction sets.

    Args:
        mode (str): The requested mode, unused.

    Returns:
        dict[str, dict[str, dict[str, str]]]: A build report with a BLAS only.
    """
    del mode
    return {"Build Dependencies": {"blas": {"name": "openblas", "version": "1"}}}


def test_a_numpy_build_report_without_instruction_sets_is_the_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform_module.np, "show_config", _show_config_without_simd)
    assert platform_module.PlatformFacts.current().cpu_family == "baseline"


FITS: Final = ROOT / "tests" / "golden" / "numerics" / "prep-fits.json"
SUMMARY: Final = ng.FitSummary(
    names=("a", "b"),
    chi2=ng.encode_float(64.0),
    theta=(ng.encode_float(5.0), ng.encode_float(0.0)),
    sigma=(ng.encode_float(0.5), ng.encode_float(0.25)),
    optima=(0, 1, 0),
)


def _stored_fits() -> ng.FitGolden:
    golden = ng.load_fits(FITS)
    assert golden is not None
    return golden


def test_cross_class_goldens_meet_the_tolerance_class() -> None:
    classes = _stored_fits().classes
    linux = [cases for key, cases in classes.items() if "-linux-" in key and "-x86_64-" in key]
    macos = [cases for key, cases in classes.items() if "-darwin" in key and "-arm64-" in key]
    if not linux or not macos:
        pytest.skip("needs the fit summaries of linux-x86_64 and of macos-arm64")
    for one, other in itertools.combinations(classes.values(), 2):
        assert one.keys() == other.keys()
        found = {name: ng.compare_fits(one[name], other[name]) for name in one}
        assert [name for name, details in found.items() if details] == []


def test_the_fits_of_this_machine_match_every_stored_class() -> None:
    fits, golden = ng.compute_fits(), _stored_fits()
    assert (
        ng.check_fits(fits, golden, hashing.NUMERICS_EPOCH, platform_module.platform_class()) == []
    )
    assert ng.compute_fits() == fits
    assert fits["two_optima"].optima == (0, 1, 0, 1)
    held = fits["width_at_bound"]
    assert [math.isnan(ng.decode_float(sigma)) for sigma in held.sigma] == [
        name.endswith("sigma") for name in held.names
    ]


@pytest.mark.parametrize(
    ("field", "value", "found"),
    [
        pytest.param("chi2", 64.0 * (1 + 0.9e-10), [], id="chi2-inside"),
        pytest.param("chi2", 64.0 * (1 + 1.1e-10), ["chi2"], id="chi2-beyond"),
        ("chi2", math.nan, ["chi2"]),
        ("theta", (5.0 + 0.9e-3 * 0.5, 0.0), []),
        ("theta", (5.0 - 1.1e-3 * 0.5, 0.0), ["theta"]),
        ("theta", (5.0, 0.9e-3 * 0.25), []),
        ("theta", (5.0, 1.1e-3 * 0.25), ["theta"]),
        ("theta", (math.nan, 0.0), ["theta"]),
        ("sigma", (0.5, math.nan), ["theta"]),
        ("sigma", (0.6, 0.25), []),
        ("optima", (0, 0, 0), ["optima"]),
        ("optima", (0, 1, -1), ["optima"]),
        ("names", ("a", "c"), ["names"]),
    ],
)
def test_a_planted_difference_is_judged_at_the_bounds(
    field: str, value: float | tuple[float | str, ...], found: list[str]
) -> None:
    values = value if isinstance(value, tuple) else (value,)
    planted = tuple(ng.encode_float(v) if isinstance(v, float) else v for v in values)
    other = SUMMARY.model_copy(update={field: planted if isinstance(value, tuple) else planted[0]})
    assert list(ng.compare_fits(other, SUMMARY)) == found


@given(
    step=st.floats(-1e-2, 1e-2),
    scale=st.floats(1e-3, 1e3),
    sigmas=st.tuples(st.floats(1e-3, 10.0), st.floats(1e-3, 10.0)),
)
def test_the_judgement_has_no_side_and_no_unit(
    step: float, scale: float, sigmas: tuple[float, float]
) -> None:
    def summary(theta: float, sigma: float) -> ng.FitSummary:
        return ng.FitSummary(
            names=("a",),
            chi2=ng.encode_float(1.0),
            theta=(ng.encode_float(theta * scale),),
            sigma=(ng.encode_float(sigma * scale),),
            optima=(0,),
        )

    one, other = summary(0.0, sigmas[0]), summary(step, sigmas[1])
    assert list(ng.compare_fits(one, other)) == list(ng.compare_fits(other, one))
    assert ng.compare_fits(one, one) == {}
    if not math.isclose(abs(step), 1e-3 * min(sigmas), rel_tol=1e-9):
        assert (ng.compare_fits(one, other) == {}) == (abs(step) < 1e-3 * min(sigmas))


def test_fit_summaries_are_exact_in_their_class_and_tolerant_across() -> None:
    here, foreign = platform_module.platform_class(), "v2-darwin27-arm64-numpy1-x+py3+cpu-x+core1"
    nudged = SUMMARY.model_copy(update={"theta": (ng.encode_float(5.0 + 1e-6), SUMMARY.theta[1])})
    own = ng.renew_fits({"c": SUMMARY}, None, 5, here)
    assert ng.check_fits({"c": SUMMARY}, own, 5, here) == []
    assert [f.field for f in ng.check_fits({"c": nudged}, own, 5, here)] == ["theta"]
    other = ng.renew_fits({"c": SUMMARY}, None, 5, foreign)
    assert ng.check_fits({"c": nudged}, other, 5, here) == []
    assert [f.kind for f in ng.check_fits({}, own, 5, here)] == ["missing_case"]
    assert [f.kind for f in ng.check_fits({"c": SUMMARY}, own, 6, here)] == ["epoch"]
    assert set(ng.renew_fits({"c": nudged}, other, 5, here).classes) == {here, foreign}
    with pytest.raises(ng.RenewRefusedError, match="1 stored fit summaries do not match"):
        ng.renew_fits({"c": nudged}, own, 5, here)
    with pytest.raises(ng.RenewRefusedError):
        ng.renew_fits({"c": SUMMARY}, own, 4, here)
    assert ng.renew_fits({"c": nudged}, other, 6, here).classes == {here: {"c": nudged}}


def test_a_summary_needs_one_value_and_one_error_per_name() -> None:
    with pytest.raises(ValidationError, match="one value and one standard error per name"):
        ng.FitSummary.model_validate(SUMMARY.model_dump() | {"sigma": SUMMARY.sigma[:1]})


def test_the_tool_checks_and_renews_the_summaries_beside_the_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = tmp_path / "prep.json"
    golden.write_bytes((FITS.parent / "prep.json").read_bytes())
    monkeypatch.setattr(ng, "compute_fits", lambda: {"c": SUMMARY})
    assert ng.main(["--golden", str(golden)]) == 0
    assert "no fit summaries" in capsys.readouterr().out
    assert ng.main(["--golden", str(golden), "--renew"]) == 0
    assert ng.main(["--golden", str(golden)]) == 0
    moved = SUMMARY.model_copy(update={"optima": (0, 0, 0)})
    monkeypatch.setattr(ng, "compute_fits", lambda: {"c": moved})
    assert ng.main(["--golden", str(golden)]) == 1
    assert "optima" in capsys.readouterr().out
    before = ng.fits_path(golden).read_bytes()
    assert ng.main(["--golden", str(golden), "--renew"]) == 1
    assert ng.fits_path(golden).read_bytes() == before
