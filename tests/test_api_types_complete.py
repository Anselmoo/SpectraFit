"""Static types of the public names that are fixed from 2.1.0b1, the first beta, on.

ty and pyright check the `assert_type` calls; the functions that hold them are
never run. The names are the functions of `import spectrafit as sf` and the five names
`spectrafit.modules` exports. A prepare kind this file does not name asserts its type in its own
``tests/test_prep_<kind>.py``, as ``assert_type(_returns(sf.<kind>), ...)`` with `_returns` from
here, so a new filter needs no line in this file. The run of
`pyright --verifytypes` is in tests/test_check_public_types.py.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, assert_type

import pytest

import spectrafit as sf
from spectrafit import modules
from spectrafit.assess.audit import ConsistencyAudit
from spectrafit.fitting.seed import SeedProposal
from spectrafit.fitting.types import FitResult, JointFitResult
from spectrafit.model.components import FitModel
from spectrafit.model.expression_check import ExpressionReport
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.modules.contract import TechniqueModule
from spectrafit.modules.examples import ExampleRun
from spectrafit.modules.registry import ModuleEntry
from spectrafit.prep.base import PrepPreview, ReportedPreview
from spectrafit.prep.combine import CombineReport
from spectrafit.prep.derivative import DerivativeReport
from spectrafit.prep.despike import DespikeReport
from spectrafit.prep.mask import MaskReport
from spectrafit.prep.merge import MergeReport
from spectrafit.prep.regrid import RegridReport
from spectrafit.prep.smooth import Smooth, SmoothReport
from spectrafit.project.agent_actions import ActionPlan, RejectPlan
from spectrafit.project.claim_ledger import ClaimLedger, ClaimVerdict, RegisteredClaim
from spectrafit.project.collection_steps import Collection, ProjectCollections
from spectrafit.project.commit_step import CommitCandidate
from spectrafit.project.dataset_revisions import DatasetRevisions
from spectrafit.project.document_index import DocumentSearch
from spectrafit.project.operations import ReadSignals
from spectrafit.project.paths import ProjectRoot
from spectrafit.project.proposals import DiscardPlan, ProposalPlan
from spectrafit.project.replay_step import ReplayPlan
from spectrafit.project.session import ProjectSession
from spectrafit.project.settings import SettingsReport
from spectrafit.project.snapshots import Snapshot
from spectrafit.project.staleness import RunStates, Supersession
from spectrafit.project.undo import UndoPlan
from spectrafit.project.watch import PollResult
from spectrafit.reading.nexus import Hdf5Explain
from spectrafit.report.longhand.export import LonghandText
from spectrafit.report.model import Report
from spectrafit.show.result_step import StoredFit
from spectrafit.steps import TextView, VerdictView, registered_steps
from spectrafit.steps.files import FileContents
from spectrafit.synthetic.spec import SyntheticSignal
from tools.check_public_types import run_pyright

if TYPE_CHECKING:
    from collections.abc import Callable


REPO: Final = Path(__file__).resolve().parents[1]


def _returns[R](function: Callable[..., R]) -> R:
    """Stand for a call of the function: the checker gives it the function's return type.

    Args:
        function (Callable[..., R]): The function.

    Returns:
        R: Nothing at run time.

    Raises:
        NotImplementedError: Always; the typed functions below are never run.
    """
    raise NotImplementedError(function)


def check_the_return_types_up_to_mask() -> None:
    """Hold the return types of the functions of `import spectrafit as sf` up to `mask`."""
    assert_type(sf.__version__, str)
    assert_type(_returns(sf.apply_patch), FitModel)
    assert_type(_returns(sf.audit_consistency), ConsistencyAudit)
    assert_type(_returns(sf.build_report), Report)
    assert_type(_returns(sf.calibrate_velocity), ReportedPreview[VelocityCalibration])
    assert_type(_returns(sf.close_report), FileContents)
    assert_type(_returns(sf.combine), ReportedPreview[CombineReport])
    assert_type(_returns(sf.commit), CommitCandidate)
    assert_type(_returns(sf.dataset_revisions), DatasetRevisions)
    assert_type(_returns(sf.derivative), ReportedPreview[DerivativeReport])
    assert_type(_returns(sf.despike), ReportedPreview[DespikeReport])
    assert_type(_returns(sf.discard_proposal), DiscardPlan)
    assert_type(_returns(sf.explain_hdf5), Hdf5Explain)
    assert_type(_returns(sf.export_longhand), LonghandText)
    assert_type(_returns(sf.expression_check), ExpressionReport)
    assert_type(_returns(sf.find_documents), DocumentSearch)
    assert_type(_returns(sf.fit), FitResult)
    assert_type(_returns(sf.init_project), ProjectRoot)
    assert_type(_returns(sf.joint), JointFitResult)
    assert_type(_returns(sf.list_claims), ClaimLedger)
    assert_type(_returns(sf.list_collections), ProjectCollections)
    assert_type(_returns(sf.mask), ReportedPreview[MaskReport])


def check_the_return_types_from_merge_on() -> None:
    """Hold the return types of the functions of `import spectrafit as sf` from `merge` on."""
    assert_type(_returns(sf.merge), ReportedPreview[MergeReport])
    assert_type(_returns(sf.move_member), Collection)
    assert_type(_returns(sf.new_claim), RegisteredClaim)
    assert_type(_returns(sf.new_collection), Collection)
    assert_type(_returns(sf.open_project), ProjectSession)
    assert_type(_returns(sf.propose_action), ActionPlan)
    assert_type(_returns(sf.propose_code), ProposalPlan)
    assert_type(_returns(sf.read), ReadSignals)
    assert_type(_returns(sf.recipe_export), TextView)
    assert_type(_returns(sf.recipe_show), TextView)
    assert_type(_returns(sf.regrid), ReportedPreview[RegridReport])
    assert_type(_returns(sf.reject_action), RejectPlan)
    assert_type(_returns(sf.replay), ReplayPlan)
    assert_type(_returns(sf.result), StoredFit)
    assert_type(_returns(sf.run_states), RunStates)
    assert_type(_returns(sf.save_synthetic), FileContents)
    assert_type(_returns(sf.seed_peaks), SeedProposal)
    assert_type(_returns(sf.select_claim), ClaimVerdict)
    assert_type(_returns(sf.session_export), TextView)
    assert_type(_returns(sf.settings), SettingsReport)
    assert_type(_returns(sf.shift_t0), PrepPreview)
    assert_type(_returns(sf.show_snapshot), Snapshot)
    assert_type(_returns(sf.simulate), SyntheticSignal)
    assert_type(_returns(sf.smooth), ReportedPreview[SmoothReport])
    assert_type(_returns(sf.snapshot), FileContents)
    assert_type(_returns(sf.supersede), Supersession)
    assert_type(_returns(sf.synthetic_scenario), SyntheticSignal)
    assert_type(_returns(sf.undo), UndoPlan)
    assert_type(_returns(sf.verify), VerdictView)
    assert_type(_returns(sf.write_report), FileContents)
    assert_type(_returns(sf.watch_poll_once), PollResult)


def check_the_module_author_names() -> None:
    """Hold the types of the five names of `spectrafit.modules`."""
    assert_type(_returns(modules.TechniqueModule), TechniqueModule)
    assert_type(_returns(modules.register_module), TechniqueModule)
    assert_type(_returns(modules.module_entries), tuple[ModuleEntry, ...])
    assert_type(_returns(modules.technique_module), TechniqueModule)
    assert_type(_returns(modules.run_example), ExampleRun)


def _asserted(path: Path = Path(__file__)) -> set[str]:
    """Collect the names a test module asserts a type for.

    Args:
        path (Path): The module; by default this one.

    Returns:
        set[str]: ``sf.<name>`` and ``modules.<name>`` of every `assert_type` call.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "assert_type"
    ]
    found: set[str] = set()
    for call in calls:
        subject = call.args[0]
        if isinstance(subject, ast.Call) and ast.unparse(subject.func) == "_returns":
            subject = subject.args[0]
        found.add(ast.unparse(subject))
    return found


def _modules_of_new_kinds(folder: Path = Path(__file__).parent) -> dict[str, Path]:
    """Name the test module that has to assert the type of each prepare kind this file leaves out.

    Args:
        folder (Path): The folder of the test modules.

    Returns:
        dict[str, Path]: ``sf.<kind>`` to ``test_prep_<kind>.py``; empty while this file names
            every kind.
    """
    here = _asserted()
    kinds = [cls.kind for cls in registered_steps() if cls.unit == "prepare"]
    return {f"sf.{k}": folder / f"test_prep_{k}.py" for k in kinds if f"sf.{k}" not in here}


@pytest.mark.structural
def test_every_fixed_name_has_a_type_assertion() -> None:
    public = {f"sf.{name}" for name in sf.__all__}
    public |= {f"modules.{name}" for name in modules.__all__}
    own = {name for name, path in _modules_of_new_kinds().items() if name in _asserted(path)}
    assert _asserted() | own == public


class _NewFilter(Smooth):
    """A new filter: `Smooth` under another kind."""

    kind: ClassVar[str] = "new_filter"


@pytest.mark.structural
@pytest.mark.parametrize("written", ["new_filter", "smooth"])
def test_a_new_kind_asserts_its_type_in_its_own_test_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: str
) -> None:
    """A module that asserts only another function's type leaves its own kind without one."""
    steps = {step.kind: step for step in registered_steps()}
    monkeypatch.setattr("spectrafit.steps._REGISTRY", steps)
    before = _modules_of_new_kinds(tmp_path)
    monkeypatch.setattr("spectrafit.steps._REGISTRY", {**steps, "new_filter": _NewFilter})
    ((name, path),) = _modules_of_new_kinds(tmp_path).items() - before.items()
    assert (name, path) == ("sf.new_filter", tmp_path / "test_prep_new_filter.py")
    path.write_text(f"assert_type(_returns(sf.{written}), int)\n", encoding="utf-8")
    assert (name in _asserted(path)) is (written == "new_filter")


WRONG: Final = """\
from collections.abc import Callable
from typing import TypeVar, assert_type

import spectrafit as sf

assert_type(sf.__version__, int)
R = TypeVar('R')


def returns(function: Callable[..., R]) -> R:
    raise NotImplementedError


assert_type(returns(sf.fit), int)
"""
"""A module with two wrong assertions, for both checkers."""


def _type_test_modules() -> list[str]:
    """List every module that holds the type tests of the public API.

    Returns:
        list[str]: This one, those of read, sdk and signal, and those of new prepare kinds.
    """
    folder = Path(__file__).parent
    named = [folder / f"test_{name}_api_types.py" for name in ("read", "sdk", "signal")]
    return [str(p) for p in (Path(__file__), *named, *_modules_of_new_kinds().values())]


@pytest.mark.structural
def test_pyright_accepts_the_assertions_and_refuses_a_wrong_one(tmp_path: Path) -> None:
    python = Path(sys.executable)
    own = run_pyright(_type_test_modules(), python, REPO)
    assert (own.returncode, own.stdout) == (0, "0 errors, 0 warnings, 0 informations\n")
    (tmp_path / "planted.py").write_text(WRONG, encoding="utf-8")
    wrong = run_pyright(["planted.py"], python, tmp_path)
    assert wrong.returncode == 1
    assert wrong.stdout.count("(reportAssertTypeFailure)") == 2, wrong.stdout


@pytest.mark.structural
def test_ty_accepts_the_assertions_and_refuses_a_wrong_one(tmp_path: Path) -> None:
    ty = [str(Path(sys.executable).parent / "ty"), "check", "--python", sys.prefix]
    own = subprocess.run(  # noqa: S603  fixed argv
        [*ty, *_type_test_modules()],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert own.returncode == 0, own.stdout
    (tmp_path / "planted.py").write_text(WRONG, encoding="utf-8")
    wrong = subprocess.run(  # noqa: S603  fixed argv
        [*ty, "planted.py"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert wrong.returncode != 0
    assert wrong.stdout.count("type-assertion-failure") == 2, wrong.stdout
