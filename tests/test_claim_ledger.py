"""The claim ledger: claims with a falsification rule and the verdicts between them.

Two claims are about one spectrum, a noisy parabola: ``line`` says a straight line is enough,
``curve`` that it needs a curvature. The oracle of every criterion is `numpy.linalg.lstsq` on the
same numbers and the formulas of the criteria written out here; the stored verdict is read from the
operation log as plain JSON. The recomputation runs in a new Python process.
"""

import functools
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, JsonValue, ValidationError
from tests.agent_proposals import file_tool_proposal
from tests.prep_signals import raw

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.types import TrfSettings
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    ParamRef,
    QuadraticBackground,
    RatioTie,
)
from spectrafit.notebook.views import mime_bundle
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.project import claim_ledger
from spectrafit.project import commit as commit_module
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.claim_ledger import (
    ClaimVerdict,
    FalsificationRule,
    NewClaim,
    SelectClaim,
    criterion_value,
    recomputed_verdict,
)
from spectrafit.project.claims import ClaimError, ScopeRule
from spectrafit.project.operations import commit_step
from spectrafit.project.replay import replay_fresh, replay_recipe
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.staleness import StaleAtBirth
from spectrafit.project.working_copy import WorkingCopy
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]

N: Final = 40
X: Final = np.linspace(-2.0, 2.0, N)
Y: Final = 1.0 + 0.5 * X + 0.3 * X**2 + np.random.default_rng(37).normal(0.0, 0.1, N)
SIGMA: Final = np.full(N, 0.1)
AIC: Final = FalsificationRule(criterion="aic", margin=10.0)
LINE: Final = FitModel(
    components=(
        LinearBackground(
            id="b", slope=ParameterSpec(value=0.1), intercept=ParameterSpec(value=0.1)
        ),
    )
)
CURVE: Final = FitModel(
    components=(
        QuadraticBackground(
            id="b",
            amplitude=ParameterSpec(value=0.2),
            center=ParameterSpec(value=-0.5),
            offset=ParameterSpec(value=0.5),
        ),
    )
)
LEVEL: Final = FitModel(components=(ConstantBackground(id="b", c=ParameterSpec(value=1.0)),))


class Runs(BaseModel):
    """A project folder and the ids of its spectra and stored runs.

    Attributes:
        root (Path): The folder.
        bare (str): The spectrum without a sigma.
        weighted (str): The same spectrum with a sigma.
        line (str): The straight line on ``bare``.
        curve (str): The parabola on ``bare``.
        level (str): The constant on ``bare``.
        weighted_line (str): The straight line on ``weighted``.
        weighted_curve (str): The parabola on ``weighted``.
    """

    root: Path
    bare: str
    weighted: str
    line: str
    curve: str
    level: str
    weighted_line: str
    weighted_curve: str

    def open(self) -> ProjectSession:
        """Open the project as another process does.

        Returns:
            ProjectSession: A new session.
        """
        return sf.open_project(self.root)

    def strict(self) -> ProjectSession:
        """Open the project as the MCP server does.

        Returns:
            ProjectSession: A new session.
        """
        return open_project(self.root, policy=PathPolicy.STRICT)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _stored(project: ProjectSession, source: str, model: FitModel) -> str:
    """Fit and commit a run that a test needs to begin with.

    Returns:
        str: The content id of the stored result.
    """
    made = sf.fit(source=source, model=model, project=project).result_id
    assert made is not None
    sf.commit(target=made, project=project)
    return made


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Runs:
    root = tmp_path_factory.mktemp("claims") / "project"
    root.mkdir()
    init_project(root)
    project = sf.open_project(root)
    bare, weighted = project.store.put(raw(X, Y)), project.store.put(raw(X, Y, SIGMA))
    return Runs(
        root=root,
        bare=bare,
        weighted=weighted,
        line=_stored(project, bare, LINE),
        curve=_stored(project, bare, CURVE),
        level=_stored(project, bare, LEVEL),
        weighted_line=_stored(project, weighted, LINE),
        weighted_curve=_stored(project, weighted, CURVE),
    )


def _replay_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay the commits of a test in this process; those of `template` had a new process each.

    The runs are what a verdict is made from, and a new interpreter per run took more time than
    everything else here. The replay itself still runs and must give the same bytes. Each fixture
    that calls this needs `template`, so a commit that fails in a new process fails every test
    that needs a run. Those runs have no mask and no tie; `replayed_in_a_new_process` is for a test
    that stores such a run.
    """
    monkeypatch.setattr(commit_module, "replay_fresh", replay_recipe)


@pytest.fixture
def runs(template: Runs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Runs:
    _replay_in_process(monkeypatch)
    root = tmp_path / "project"
    shutil.copytree(template.root, root)
    return template.model_copy(update={"root": root})


@pytest.fixture
def replayed_in_a_new_process(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> Runs:
    """Give the project of `runs`, whose commits are replayed in a new process, as for a user.

    Returns:
        Runs: The project of the test.
    """
    monkeypatch.setattr(commit_module, "replay_fresh", replay_fresh)
    return runs


def _register(
    project: ProjectSession,
    scope: tuple[str, ...],
    rule: FalsificationRule = AIC,
    names: tuple[str, ...] = ("line", "curve"),
) -> None:
    for name in names:
        sf.new_claim(
            name=name,
            statement=f"the spectrum needs a {name}",
            falsification=rule,
            scope=scope,
            project=project,
        )


def _log(root: Path) -> list[dict[str, JsonValue]]:
    text = (root / ".spectrafit" / "operations.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _run_ids(root: Path) -> dict[str, str]:
    """Map the content id of each stored result to the id of its run.

    Returns:
        dict[str, str]: The run ids, read from the run ledger as plain JSON.
    """
    text = (root / ".spectrafit" / "runs.jsonl").read_text(encoding="utf-8")
    entries = [json.loads(line) for line in text.splitlines()]
    return {e["content_id"]: e["run_id"] for e in entries if e["status"] == "stored"}


def _rss(degree: int, sigma: float = 1.0) -> float:
    """Fit a polynomial with numpy alone.

    Returns:
        float: The residual sum of squares, in units of ``sigma`` squared.
    """
    columns = np.vander(X, degree + 1)
    solution, *_ = np.linalg.lstsq(columns, Y, rcond=None)
    return float(np.sum(((Y - columns @ solution) / sigma) ** 2))


def _by_hand(criterion: str, degree: int, *, weighted: bool) -> float:
    """Write out the formulas of the criteria.

    Returns:
        float: AIC or AICc, or BIC, of a polynomial.
    """
    k = degree + 1
    chi2 = _rss(degree, 0.1 if weighted else 1.0)
    fit = chi2 if weighted else N * math.log(chi2 / N)
    if criterion == "bic":
        return fit + k * math.log(N)
    if weighted:
        return fit + 2 * k
    return fit + 2 * (k + 1) + 2 * (k + 1) * (k + 2) / (N - (k + 1) - 1)


# a claim needs a falsification rule


async def test_a_claim_without_a_falsification_rule_is_refused_at_every_door(
    runs: Runs, capsys: pytest.CaptureFixture[str]
) -> None:
    project = runs.open()
    before = project.operations.path.read_bytes()
    message = "the claim 'line' has no falsification rule"
    with pytest.raises(ClaimError, match=message):
        sf.new_claim(name="line", statement="a line", scope=(runs.bare,), project=project)
    step = NewClaim(name="line", statement="a line", scope=(runs.bare,))
    with pytest.raises(ClaimError, match=message):
        commit_step(step, approval=DryRun(), project=project, gate=None, door="cli")
    command = ["project", "new-claim", "--name", "line", "--statement", "a line"]
    command += ["--scope", json.dumps([runs.bare]), "--project", str(runs.root), "--yes"]
    assert run_cli(app, command) == codes.DATA
    assert message in capsys.readouterr().err
    async with Client(build_server(project=runs.strict())) as client:
        answer = await client.call_tool(
            "project_new_claim",
            {"step": json.loads(step.model_dump_json())},
            raise_on_error=False,
        )
    assert answer.is_error
    assert message in str(answer.content)
    assert project.operations.path.read_bytes() == before
    assert sf.list_claims(project=project).claims == ()

    sf.new_claim(
        name="line", statement="a line", falsification=AIC, scope=(runs.bare,), project=project
    )
    assert sf.list_claims(project=project).named("line").falsification == AIC


@pytest.mark.parametrize(
    "fields",
    [
        {"criterion": "aic"},
        {"margin": 1.0},
        {"criterion": "aic", "margin": -1e-9},
        {"criterion": "aic", "margin": math.inf},
        {"criterion": "aic", "margin": math.nan},
        {"criterion": "p_value", "margin": 1.0},
    ],
)
def test_an_incomplete_rule_is_no_rule(fields: dict[str, str | float]) -> None:
    with pytest.raises(ValidationError):
        FalsificationRule.model_validate(fields)


def test_the_rule_of_a_claim_cannot_change(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,), names=("line",))
    looser = FalsificationRule(criterion="aic", margin=1000.0)
    with pytest.raises(ClaimError, match="already has a claim 'line', and its rule cannot change"):
        _register(runs.open(), (runs.bare,), looser, names=("line",))
    assert sf.list_claims(project=project).named("line").falsification == AIC


def test_a_claim_is_about_spectra_the_project_holds(runs: Runs) -> None:
    project = runs.open()
    with pytest.raises(ClaimError, match="is no spectrum"):
        _register(project, (runs.line,))
    _register(project, (runs.bare,), names=("one",))
    with pytest.raises(ClaimError, match="already has a claim 'one'"):
        _register(project, (runs.bare,), names=("ONE",))
    with pytest.raises(ClaimError, match="is neither stored in the project nor made by"):
        _register(project, ("sha256:" + "0" * 64,))
    with pytest.raises(ClaimError, match="the project has no claim 'line'"):
        sf.list_claims(project=project).named("line")


# the verdict


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("criterion", ["aic", "bic"])
def test_a_selection_stores_winner_loser_criterion_values_and_run_ids(
    runs: Runs, criterion: str, *, weighted: bool
) -> None:
    project = runs.open()
    member = runs.weighted if weighted else runs.bare
    line = runs.weighted_line if weighted else runs.line
    curve = runs.weighted_curve if weighted else runs.curve
    rule = FalsificationRule.model_validate({"criterion": criterion, "margin": 10.0})
    _register(project, (member,), rule)
    shown = sf.select_claim(claims=("line", "curve"), runs=(line, curve), project=project)

    recorded = _log(runs.root)[-1]
    assert recorded["kind"] == "select_claim"
    stored = json.loads(str(recorded["parameters_json"]))["verdict"]
    assert ClaimVerdict.model_validate(stored) == shown
    assert (stored["winner"]["claim"], stored["loser"]["claim"]) == ("curve", "line")
    assert (stored["winner"]["outcome"], stored["loser"]["outcome"]) == ("supported", "refuted")
    assert stored["criterion"] == criterion
    assert stored["form"] == ("bic" if criterion == "bic" else "aic" if weighted else "aicc")
    expected = [_by_hand(criterion, degree, weighted=weighted) for degree in (2, 1)]
    values = [stored["winner"]["value"], stored["loser"]["value"]]
    np.testing.assert_allclose(values, expected, rtol=1e-9)
    assert stored["difference"] == values[1] - values[0]
    assert (stored["n_points"], stored["member"]) == (N, member)
    assert [stored[side]["n_free"] for side in ("winner", "loser")] == [3, 2]
    assert [stored[side]["run"] for side in ("winner", "loser")] == [curve, line]
    of_run = _run_ids(runs.root)
    assert [stored[side]["run_id"] for side in ("winner", "loser")] == [of_run[curve], of_run[line]]


def test_the_verdict_does_not_depend_on_the_order_of_the_claims(runs: Runs, tmp_path: Path) -> None:
    other = runs.model_copy(update={"root": tmp_path / "other"})
    shutil.copytree(runs.root, other.root)
    verdicts = []
    for at, order in ((runs, 1), (other, -1)):
        project = at.open()
        _register(project, (at.bare,))
        claims, ids = ("line", "curve")[::order], (at.line, at.curve)[::order]
        verdicts.append(sf.select_claim(claims=(claims[0], claims[1]), runs=ids, project=project))
    assert verdicts[0] == verdicts[1]


def test_the_rule_of_the_losing_claim_decides_at_its_margin(runs: Runs, tmp_path: Path) -> None:
    """The same difference, against a margin on either side of what the two fits resolve.

    Without a sigma a converged fit fixes ``n ln(RSS/n)`` to ``n * 1e-3 / dof``; the parabola
    has the fewer degrees of freedom, 37, so it sets the limit.
    """
    difference = _difference(runs, tmp_path / "probe")
    limit = N * 1e-3 / (N - 3)
    expected = {
        difference - 1.01 * limit: ("supported", "refuted"),
        difference - 0.99 * limit: ("unresolved", "unresolved"),
        difference: ("unresolved", "unresolved"),
    }
    for number, (margin, outcomes) in enumerate(expected.items()):
        root = tmp_path / f"at-{number}"
        shutil.copytree(runs.root, root)
        project = sf.open_project(root)
        rule = FalsificationRule(criterion="aic", margin=margin)
        _register(project, (runs.bare,), rule, names=("line",))
        _register(
            project,
            (runs.bare,),
            FalsificationRule(criterion="aic", margin=0.0),
            names=("curve",),
        )
        found = sf.select_claim(
            claims=("line", "curve"), runs=(runs.line, runs.curve), project=project
        )
        assert (found.winner.outcome, found.loser.outcome) == outcomes


@pytest.mark.parametrize(
    ("difference", "margin", "expected"),
    [
        (0.0, 0.0, "tie"),
        (math.nextafter(0.25, 0.0), 0.0, "tie"),
        (0.25, 0.0, "tie"),
        (math.nextafter(0.25, 1.0), 0.0, "refuted"),
        (0.25, 10.0, "tie"),
        (math.nextafter(0.25, 1.0), 10.0, "unresolved"),
        (2.0, 2.0, "unresolved"),
        (math.nextafter(2.25, 0.0), 2.0, "unresolved"),
        (2.25, 2.0, "unresolved"),
        (math.nextafter(2.25, 3.0), 2.0, "refuted"),
    ],
    ids=[
        "no-difference",
        "one-ulp-below-the-limit",
        "at-the-limit",
        "one-ulp-above-the-limit",
        "at-the-limit-with-a-margin",
        "one-ulp-above-with-a-margin",
        "at-the-margin",
        "one-ulp-below-margin-and-limit",
        "at-margin-and-limit",
        "one-ulp-above-margin-and-limit",
    ],
)
def test_a_difference_decides_only_beyond_what_the_fits_resolve(
    difference: float, margin: float, expected: str
) -> None:
    """One ulp below, at and above the limit 0.25, from zero and from the margin."""
    assert claim_ledger.decided(difference, margin=margin, resolution=0.25) == expected


class Twins(BaseModel):
    """A project with two stored fits of one spectrum that end in the same minimum.

    Attributes:
        root (Path): The folder.
        source (str): The spectrum.
        chosen (tuple[str, str]): The two stored runs.
    """

    root: Path
    source: str
    chosen: tuple[str, str]


type TwinsOf = Callable[[int, float, float | None], Twins]
"""Gives the twins of a seed, a noise and a sigma."""


@pytest.fixture(scope="module")
def twin_templates(template: Runs, tmp_path_factory: pytest.TempPathFactory) -> TwinsOf:
    """Fit each spectrum once for all margins it is judged at.

    Seed, noise and sigma are all that the spectrum and its fits depend on.

    Returns:
        TwinsOf: The maker; it remembers what it made, so a caller only reads the project.
    """

    @functools.lru_cache(maxsize=16)
    def make(seed: int, noise: float, sigma: float | None) -> Twins:
        root = tmp_path_factory.mktemp("twins") / "project"
        shutil.copytree(template.root, root)
        return _twins(root, seed, noise, sigma)

    return make


@pytest.fixture
def twins_of(twin_templates: TwinsOf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TwinsOf:
    """Give a test its own copy of the twins it asks for.

    Returns:
        TwinsOf: The maker; the project is in the folder of the test, for one call.
    """
    _replay_in_process(monkeypatch)

    def copied(seed: int, noise: float, sigma: float | None) -> Twins:
        twins = twin_templates(seed, noise, sigma)
        root = tmp_path / "project"
        shutil.copytree(twins.root, root)
        return twins.model_copy(update={"root": root})

    return copied


def _twins(root: Path, seed: int, noise: float, sigma: float | None) -> Twins:
    """Store two fits of one model of two Gaussians, the start values of its peaks swapped.

    Returns:
        Twins: The project in ``root`` with the two runs.
    """
    x = np.linspace(-4.0, 4.0, 80)
    y = 2.0 * np.exp(-((x + 1.0) ** 2) / 0.5) + 1.2 * np.exp(-((x - 1.2) ** 2) / 0.8)
    y += np.random.default_rng(seed).normal(0.0, noise, x.size)
    project = sf.open_project(root)
    source = project.store.put(raw(x, y, None if sigma is None else np.full(x.size, sigma)))
    first, second = (
        _stored(project, source, _two_peaks(*starts)) for starts in ((-1.1, 1.1), (1.3, -0.9))
    )
    return Twins(root=root, source=source, chosen=(first, second))


@pytest.mark.parametrize(("noise", "sigma"), [(0.05, None), (0.05, 0.05), (1e-4, 5e-10)])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("margin", [0.0, 10.0])
def test_two_fits_of_one_minimum_have_no_winner(
    twins_of: TwinsOf, seed: int, margin: float, noise: float, sigma: float | None
) -> None:
    """One model of two Gaussians, fitted with the start values of its peaks swapped.

    The true difference is zero; what is left is the noise of the solver. The last sigma is far
    too small: chi-square is about 2e12 there, and its rounding alone reaches 0.3.
    """
    twins = twins_of(seed, noise, sigma)
    project = sf.open_project(twins.root)
    rule = FalsificationRule(criterion="aic", margin=margin)
    _register(project, (twins.source,), rule, names=("one", "two"))
    before = project.operations.path.read_bytes()
    with pytest.raises(ClaimError, match="so neither claim wins"):
        sf.select_claim(claims=("one", "two"), runs=twins.chosen, project=project)
    assert project.operations.path.read_bytes() == before


def _two_peaks(p: float, q: float) -> FitModel:
    return FitModel(
        components=tuple(
            GaussianPeak(
                id=name,
                amplitude=ParameterSpec(value=1.0),
                center=ParameterSpec(value=center),
                sigma=ParameterSpec(value=0.5, min=0.01),
            )
            for name, center in (("p", p), ("q", q))
        )
    )


def test_a_useless_parameter_loses_by_exactly_its_penalty(runs: Runs) -> None:
    """A redundant model ends at the same chi-square, so its AIC is 2 higher, the margin itself."""
    project = runs.open()
    flat = project.store.put(raw(X, Y - np.polyval(np.polyfit(X, Y, 1), X), SIGMA))
    chosen = (_stored(project, flat, LINE), _stored(project, flat, LEVEL))
    _register(project, (flat,), FalsificationRule(criterion="aic", margin=2.0))
    found = sf.select_claim(claims=("line", "curve"), runs=chosen, project=project)
    assert found.difference == pytest.approx(2.0, abs=1e-9)
    assert (found.loser.claim, found.loser.outcome) == ("line", "unresolved")


def test_the_resolution_follows_the_tolerance_of_the_stationarity_check() -> None:
    assert claim_ledger.CONVERGED_WITHIN == TAU_DEFAULT


def _difference(runs: Runs, root: Path) -> float:
    shutil.copytree(runs.root, root)
    project = sf.open_project(root)
    _register(project, (runs.bare,))
    found = sf.select_claim(claims=("line", "curve"), runs=(runs.line, runs.curve), project=project)
    return found.difference


@pytest.mark.parametrize(
    ("criterion", "chi2", "n", "k", "weighted", "form"),
    [
        ("aic", 12.5, 20, 3, True, "aic"),
        ("aic", 0.7, 20, 3, False, "aicc"),
        ("bic", 12.5, 20, 3, True, "bic"),
        ("bic", 0.7, 20, 3, False, "bic"),
        ("aic", 0.0, 1, 0, True, "aic"),
        ("aic", 2.0, 6, 3, False, "aicc"),  # n - K - 1 = 1, the fewest points AICc takes
    ],
)
def test_the_criterion_is_the_fit_term_plus_its_penalty(  # noqa: PLR0913 -- one column per input
    criterion: str, chi2: float, n: int, k: int, *, weighted: bool, form: str
) -> None:
    fit = chi2 if weighted else n * math.log(chi2 / n)
    penalty = {
        "aic": 2 * k,
        "aicc": 2 * (k + 1) + 2 * (k + 1) * (k + 2) / max(n - k - 2, 1),
        "bic": k * math.log(n),
    }[form]
    named = FalsificationRule.model_validate({"criterion": criterion, "margin": 0}).criterion
    got = criterion_value(named, chi2=chi2, n_points=n, n_free=k, weighted=weighted)
    assert got[0] == form
    assert got[1] == pytest.approx(fit + penalty, rel=1e-13, abs=1e-13)


def test_too_few_points_for_aicc_is_refused_and_bic_still_works() -> None:
    with pytest.raises(ClaimError, match="5 points are too few for the AICc of 3 parameters"):
        criterion_value("aic", chi2=2.0, n_points=5, n_free=3, weighted=False)
    assert criterion_value("bic", chi2=2.0, n_points=5, n_free=3, weighted=False)[0] == "bic"
    assert criterion_value("aic", chi2=2.0, n_points=5, n_free=3, weighted=True)[0] == "aic"


@given(
    chi2=st.floats(1e-12, 1e12),
    more=st.floats(1e-3, 1.0),
    n=st.integers(10, 10_000),
    k=st.integers(0, 6),
    weighted=st.booleans(),
)
def test_a_worse_fit_or_a_further_parameter_costs(
    chi2: float, more: float, n: int, k: int, *, weighted: bool
) -> None:
    for criterion in ("aic", "bic"):
        name = FalsificationRule.model_validate({"criterion": criterion, "margin": 0}).criterion

        def value(at: float, free: int, name: claim_ledger.ClaimCriterion = name) -> float:
            return criterion_value(name, chi2=at, n_points=n, n_free=free, weighted=weighted)[1]

        assert value(chi2 * (1 + more), k) >= value(chi2, k)
        assert value(chi2, k + 1) >= value(chi2, k)


@pytest.mark.parametrize(
    ("claims", "ids", "message"),
    [
        (("line", "curve"), ("line", "weighted_curve"), "the two runs fit two spectra"),
        (("line", "other"), ("line", "curve"), "name two criteria"),
        (("line", "absent"), ("line", "curve"), "the project has no claim 'absent'"),
        (("line", "elsewhere"), ("line", "curve"), "does not cover"),
        (("line", "curve"), ("line", "bare"), "is no stored run"),
    ],
)
def test_claims_that_do_not_compare_are_refused_and_nothing_is_stored(
    runs: Runs, claims: tuple[str, str], ids: tuple[str, str], message: str
) -> None:
    project = runs.open()
    _register(project, (runs.bare, runs.weighted))
    bic = FalsificationRule(criterion="bic", margin=10.0)
    _register(project, (runs.bare,), bic, names=("other",))
    _register(project, (runs.weighted,), names=("elsewhere",))
    before = project.operations.path.read_bytes()
    chosen = runs.model_dump()
    with pytest.raises(ClaimError, match=message):
        sf.select_claim(claims=claims, runs=tuple(chosen[name] for name in ids), project=project)
    assert project.operations.path.read_bytes() == before


def test_a_fit_that_is_not_stored_is_no_run(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,))
    fixed = LinearBackground(
        id="b", slope=ParameterSpec(value=0.5, vary=False), intercept=ParameterSpec(value=1.0)
    )
    made = sf.fit(source=runs.bare, model=FitModel(components=(fixed,)), project=project)
    assert made.result_id is not None
    with pytest.raises(ClaimError, match=f"sf project commit --target {made.result_id}"):
        sf.select_claim(
            claims=("line", "curve"), runs=(made.result_id, runs.curve), project=project
        )
    sf.commit(target=made.result_id, project=project)
    found = sf.select_claim(
        claims=("line", "curve"), runs=(made.result_id, runs.curve), project=project
    )
    assert found.loser.n_free == 1  # the fixed slope does not count


@pytest.mark.parametrize("weighted", [False, True])
def test_masked_points_and_a_tied_parameter_do_not_count(
    replayed_in_a_new_process: Runs, *, weighted: bool
) -> None:
    """Two masked points, one of them far off; the oracle fits the other points with numpy.

    The two runs are the only ones here with a mask or a tie, so each is replayed in a new process.
    """
    project = replayed_in_a_new_process.open()
    y = Y.copy()
    y[5] += 50.0
    source = project.store.put(raw(X, y, SIGMA if weighted else None))
    cut = Ranges(ranges=(XRange(lo=X[5] - 0.01, hi=X[6] + 0.01),))
    sf.mask(source=source, methods=(cut,), reason="glitch", project=project)
    (masked,) = project.operations.entries()[-1].result_ids
    half = ParameterSpec(value=0.1, vary=False)
    parts = (
        LinearBackground(id="b", slope=half, intercept=ParameterSpec(value=0.1)),
        LinearBackground(
            id="a", slope=ParameterSpec(value=0.1), intercept=ParameterSpec(value=0.0, vary=False)
        ),
    )
    tie = RatioTie(
        target=ParamRef(kind="linear", id="b", param="slope"),
        source=ParamRef(kind="linear", id="a", param="slope"),
        factor=1.0,
    )
    tied = FitModel(components=parts, ties=(tie,))  # still a straight line of two free numbers
    chosen = (_stored(project, masked, tied), _stored(project, masked, CURVE))
    _register(project, (masked,))
    found = sf.select_claim(claims=("line", "curve"), runs=chosen, project=project)
    kept = np.delete(np.arange(N), [5, 6])
    assert (found.n_points, found.loser.claim, found.loser.n_free) == (N - 2, "line", 2)
    for side, degree in ((found.winner, 2), (found.loser, 1)):
        columns = np.vander(X[kept], degree + 1)
        solution, *_ = np.linalg.lstsq(columns, Y[kept], rcond=None)
        scale = 0.1 if weighted else 1.0
        chi2 = float(np.sum(((Y[kept] - columns @ solution) / scale) ** 2))
        k, n = degree + 1, N - 2
        aicc = n * math.log(chi2 / n) + 2 * (k + 1) + 2 * (k + 1) * (k + 2) / (n - k - 2)
        assert side.value == pytest.approx(chi2 + 2 * k if weighted else aicc, rel=1e-9)


def test_a_fit_that_did_not_converge_speaks_for_no_claim(runs: Runs) -> None:
    project = runs.open()
    far = FitModel(
        components=(
            GaussianPeak(
                id="p",
                amplitude=ParameterSpec(value=5.0),
                center=ParameterSpec(value=1.5),
                sigma=ParameterSpec(value=0.4, min=0.01),
            ),
        )
    )
    made = sf.fit(
        source=runs.bare,
        model=far,
        settings=TrfSettings(iteration_limit=1),
        project=project,
    )
    assert made.result_id is not None
    assert not made.stationarity.passed
    sf.commit(target=made.result_id, project=project)
    _register(project, (runs.bare,))
    with pytest.raises(ClaimError, match="is not known to have converged"):
        sf.select_claim(
            claims=("line", "curve"), runs=(made.result_id, runs.curve), project=project
        )


def test_an_exact_fit_without_a_sigma_and_equal_runs_have_no_verdict(runs: Runs) -> None:
    project = runs.open()
    exact = project.store.put(raw(X, 1.0 + 0.5 * X))
    first, second = _stored(project, exact, LINE), _stored(project, exact, LEVEL)
    _register(project, (exact,))
    with pytest.raises(ClaimError, match="is zero to rounding"):
        sf.select_claim(claims=("line", "curve"), runs=(first, second), project=project)
    again = LinearBackground(
        id="other", slope=ParameterSpec(value=0.1), intercept=ParameterSpec(value=0.1)
    )
    twin = _stored(project, runs.bare, FitModel(components=(again,)))
    _register(project, (runs.bare,), names=("one", "two"))
    with pytest.raises(ClaimError, match="so neither claim wins"):
        sf.select_claim(claims=("one", "two"), runs=(runs.line, twin), project=project)


def test_a_claim_or_a_run_is_not_compared_with_itself(runs: Runs) -> None:
    with pytest.raises(ValidationError, match="two different claims by two different runs"):
        SelectClaim(claims=("line", "line"), runs=(runs.line, runs.curve))
    with pytest.raises(ValidationError, match="two different claims by two different runs"):
        SelectClaim(claims=("line", "curve"), runs=(runs.line, runs.line))


def test_a_verdict_is_computed_and_never_taken_from_the_caller(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,))
    step = SelectClaim(claims=("line", "curve"), runs=(runs.line, runs.curve))
    true = step.run(project.fetch)
    swapped = true.model_copy(update={"winner": true.loser, "loser": true.winner})
    with pytest.raises(ClaimError, match="is not the one its stored runs give"):
        sf.select_claim(
            claims=("line", "curve"),
            runs=(runs.line, runs.curve),
            verdict=swapped,
            project=project,
        )
    assert sf.list_claims(project=project).verdicts == ()
    given = sf.select_claim(
        claims=("line", "curve"), runs=(runs.line, runs.curve), verdict=true, project=project
    )
    assert given == true


def test_a_spectrum_is_judged_once_per_claim(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,), names=("line", "curve", "level"))
    sf.select_claim(claims=("line", "curve"), runs=(runs.line, runs.curve), project=project)
    with pytest.raises(ClaimError, match="already holds an outcome"):
        sf.select_claim(claims=("level", "curve"), runs=(runs.level, runs.curve), project=project)


def test_the_later_of_two_writers_is_refused_under_the_lock(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process judges the claims between the check and the append."""
    project = runs.open()
    _register(project, (runs.bare,))
    step = SelectClaim(claims=("line", "curve"), runs=(runs.line, runs.curve))
    real = ProjectSession.take_working_copy
    calls: list[str] = []

    def racing(session: ProjectSession) -> WorkingCopy:
        if not calls:
            calls.append("raced")
            other = runs.open()
            sf.select_claim(claims=step.claims, runs=step.runs, project=other)
        return real(session)

    monkeypatch.setattr(ProjectSession, "take_working_copy", racing)
    with pytest.raises(ClaimError, match="already holds an outcome"):
        sf.select_claim(claims=step.claims, runs=step.runs, project=project)
    monkeypatch.undo()
    assert len(sf.list_claims(project=project).verdicts) == 1


# the losing claim stays


def _text_view(model: BaseModel) -> str:
    """Give the text a notebook shows for a model.

    Returns:
        str: The ``text/plain`` entry.
    """
    bundle = mime_bundle(model)
    assert bundle is not None
    return bundle.data()["text/plain"]


async def test_the_losing_claim_stays_as_a_negative_result_in_every_listing(
    runs: Runs, capsys: pytest.CaptureFixture[str]
) -> None:
    _register(runs.open(), (runs.bare,))
    verdict = sf.select_claim(
        claims=("line", "curve"), runs=(runs.line, runs.curve), project=runs.open()
    )
    ledger = sf.list_claims(project=runs.open())
    assert [claim.name for claim in ledger.claims] == ["line", "curve"]
    loser, winner = ledger.claims
    assert loser.statement == "the spectrum needs a line"
    assert loser.negative_results == (verdict,)
    assert winner.negative_results == ()
    assert [m.status for m in loser.status.members] == ["refuted"]
    assert [m.status for m in winner.status.members] == ["supported"]

    command = ["project", "list-claims", "--project", str(runs.root)]
    assert run_cli(app, command) == codes.OK
    shown = capsys.readouterr().out.splitlines()
    lost = (
        f"refuted, lost to curve by {verdict.difference:.6g} "
        f"(aicc {verdict.loser.value:.6g} with 2 free parameters "
        f"against {verdict.winner.value:.6g} with 3)"
    )
    assert shown[1:] == [
        "line: refuted - 'the spectrum needs a line'",
        "  refuted if its aic (aicc without a sigma) is more than 10 above the rival's",
        f"  negative result: {lost}",
        "curve: supported - 'the spectrum needs a curve'",
        "  refuted if its aic (aicc without a sigma) is more than 10 above the rival's",
    ]
    plain = _text_view(ledger)
    assert all(line.strip() in plain for line in shown[1:])
    assert run_cli(app, [*command, "--json"]) == codes.OK
    assert json.loads(capsys.readouterr().out) == json.loads(ledger.model_dump_json())
    async with Client(build_server(project=runs.strict())) as client:
        answer = await client.call_tool("project_list_claims", {"step": {}})
    assert answer.structured_content == json.loads(ledger.model_dump_json())


def test_a_loss_within_the_margin_is_kept_too_and_called_unresolved(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,), FalsificationRule(criterion="aic", margin=1e6))
    sf.select_claim(claims=("line", "curve"), runs=(runs.line, runs.curve), project=project)
    loser = sf.list_claims(project=project).named("line")
    assert [found.loser.outcome for found in loser.negative_results] == ["unresolved"]


def test_the_listing_names_bic_as_it_is_computed(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,), FalsificationRule(criterion="bic", margin=6.0), ("one",))
    (_, rule) = sf.list_claims(project=project).lines()
    assert rule == "  refuted if its bic is more than 6 above the rival's"


def test_a_scope_rule_gives_one_status_over_two_spectra(runs: Runs) -> None:
    project = runs.open()
    rule = ScopeRule(kind="all", over="refuted")
    both = (runs.bare, runs.weighted)
    sf.new_claim(
        name="line",
        statement="a line",
        falsification=AIC,
        scope=both,
        scope_rule=rule,
        project=project,
    )
    _register(project, both, names=("curve",))
    sf.select_claim(claims=("line", "curve"), runs=(runs.line, runs.curve), project=project)
    assert sf.list_claims(project=project).named("line").status.overall == "open"
    sf.select_claim(
        claims=("line", "curve"), runs=(runs.weighted_line, runs.weighted_curve), project=project
    )
    line = sf.list_claims(project=project).named("line")
    assert (line.status.overall, len(line.negative_results)) == ("refuted", 2)


async def test_an_agent_stores_a_verdict_only_through_a_proposal(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,))
    step: dict[str, JsonValue] = {"claims": ["line", "curve"], "runs": [runs.line, runs.curve]}
    file_tool_proposal(project, "project_select_claim_commit", step)
    async with Client(
        build_server(project=runs.strict(), gate=ApprovalGate(agent_commits=True))
    ) as client:
        shown = await client.call_tool("project_select_claim", {"step": step})
        assert sf.list_claims(project=project).verdicts == ()
        dry = await client.call_tool("project_select_claim_commit", {"step": step})
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        await client.call_tool(
            "project_select_claim_commit", {"step": step, "confirm_token": token}
        )
    (kept,) = sf.list_claims(project=project).verdicts
    assert shown.structured_content == json.loads(kept.verdict.model_dump_json())


# the verdict follows from the stored runs

FRESH: Final = """
import sys
from pathlib import Path
import spectrafit as sf
from spectrafit.project.claim_ledger import recomputed_verdict

found = recomputed_verdict(sf.open_project(Path(sys.argv[1])), int(sys.argv[2]))
print(found.winner.claim, found.winner.value.hex(), found.loser.claim, found.loser.value.hex())
"""


@pytest.mark.parametrize("weighted", [False, True])
def test_a_fresh_process_gives_the_same_winner_and_the_same_bits(
    runs: Runs, *, weighted: bool
) -> None:
    """The numbers in the log are then spoiled, so the second answer can come from the runs only."""
    project = runs.open()
    member = runs.weighted if weighted else runs.bare
    ids = (runs.weighted_line, runs.weighted_curve) if weighted else (runs.line, runs.curve)
    _register(project, (member,))
    sf.select_claim(claims=("line", "curve"), runs=ids, project=project)
    line = _log(runs.root)[-1]
    stored = json.loads(str(line["parameters_json"]))["verdict"]
    expected = [
        word
        for side in ("winner", "loser")
        for word in (stored[side]["claim"], float(stored[side]["value"]).hex())
    ]
    assert _in_a_fresh_process(runs.root, line["operation_id"]) == expected
    (found,) = sf.list_claims(project=project).verdicts
    assert (found.check, found.reason) == ("holds", None)

    _spoil(runs.root, stored["loser"]["value"])
    assert _in_a_fresh_process(runs.root, line["operation_id"]) == expected
    (found,) = sf.list_claims(project=runs.open()).verdicts
    assert (found.check, found.reason) == ("broken", "the stored runs give another verdict")


def _in_a_fresh_process(root: Path, operation_id: JsonValue) -> list[str]:
    done = subprocess.run(  # noqa: S603  # this interpreter, our own script
        [sys.executable, "-c", FRESH, str(root), str(operation_id)],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.split()


def _spoil(root: Path, value: float) -> None:
    """Change the last digit of one stored criterion value in the log."""
    path = root / ".spectrafit" / "operations.jsonl"
    text = path.read_text(encoding="utf-8")
    before, after = repr(value), repr(math.nextafter(value, math.inf))
    assert text.count(f'value\\":{before}') == 1
    path.write_text(text.replace(f'value\\":{before}', f'value\\":{after}'), encoding="utf-8")


def test_a_verdict_whose_run_is_gone_is_shown_as_broken(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,))
    sf.select_claim(claims=("line", "curve"), runs=(runs.line, runs.curve), project=project)
    project.store.object_path(runs.line).unlink()
    (found,) = sf.list_claims(project=runs.open()).verdicts
    assert found.check == "broken"
    assert found.reason is not None
    assert f"{runs.line} is no stored run" in found.reason
    with pytest.raises(ClaimError, match="operation 1 is no selection of claims"):
        recomputed_verdict(project, 1)


def test_a_superseded_input_makes_a_verdict_stale_and_blocks_a_new_one(runs: Runs) -> None:
    project = runs.open()
    _register(project, (runs.bare,))
    sf.select_claim(claims=("line", "curve"), runs=(runs.line, runs.curve), project=project)
    _register(project, (runs.bare,), names=("later", "latest"))
    sf.supersede(old=runs.bare, new=runs.weighted, project=project)
    (found,) = sf.list_claims(project=project).verdicts
    assert found.check == "stale"
    (warning,) = sf.list_claims(project=project).warnings()
    assert warning.endswith("is stale; --json says why")
    assert warning in _text_view(sf.list_claims(project=project))
    assert found.reason is not None
    assert "superseded" in found.reason
    with pytest.raises(StaleAtBirth, match="superseded"):
        sf.select_claim(claims=("later", "latest"), runs=(runs.line, runs.curve), project=project)


@pytest.mark.parametrize(
    "spoil",
    [
        lambda p: p.replace('\\"criterion\\":\\"aic\\"', '\\"criterion\\":\\"aix\\"', 1),
        lambda p: p.replace('\\"claims\\":[\\"line\\"', '\\"claims\\":[\\"lime\\"'),
    ],
)
def test_a_damaged_line_is_named_and_the_rest_is_read(
    runs: Runs, spoil: Callable[[str], str]
) -> None:
    project = runs.open()
    _register(project, (runs.bare,))
    sf.select_claim(claims=("line", "curve"), runs=(runs.line, runs.curve), project=project)
    path = project.operations.path
    lines = path.read_text(encoding="utf-8").splitlines()
    changed = spoil(lines[-1])
    assert changed != lines[-1]
    path.write_text("\n".join([*lines[:-1], changed]) + "\n", encoding="utf-8")
    ledger = sf.list_claims(project=runs.open())
    assert ledger.unread_lines == (len(lines),)
    assert [claim.name for claim in ledger.claims] == ["line", "curve"]
    assert ledger.verdicts == ()
