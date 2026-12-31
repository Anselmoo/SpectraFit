"""The facts a methods section may cite, from SpectraFit's own record.

No text is generated here and nothing is sampled: the MCP `methods_section` prompt asks the
agent to write from these facts only. The facts are the installed versions, the method ids the
code implements, and what the bound project recorded: the committed step kinds with their
counts and the stored runs. A constant that programs choose differently, such as the one behind a
hyperfine field, is a fact too: a value converted with it can only be compared next to it.
"""

from collections import Counter
from importlib.metadata import version

from pydantic import BaseModel, ConfigDict

from spectrafit.model.mossbauer import FIELD_CONVERSION
from spectrafit.model.mossbauer import METHOD_ID as SITE_LINES
from spectrafit.project.agent_actions import RECORD_KINDS
from spectrafit.project.inventory import own_kind
from spectrafit.project.session import ProjectSession
from spectrafit.report.method_ids import method_ids


class StepCount(BaseModel):
    """How often one step kind was committed.

    Attributes:
        kind (str): The step kind.
        commits (int): Its committed operations.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    commits: int


class MethodConstant(BaseModel):
    """A constant a method converts its numbers with.

    Attributes:
        name (str): What it converts.
        value (float): The number the code uses.
        unit (str): Its unit.
        method_id (str): The method that uses it.
        source (str): Where it comes from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    value: float
    unit: str
    method_id: str
    source: str


class MethodsFacts(BaseModel):
    """What a methods section may state about this analysis.

    Attributes:
        spectrafit_version (str): The installed SpectraFit version.
        core_version (str): The installed spectrafit-core version.
        method_ids (tuple[str, ...]): The method ids the code implements.
        committed_steps (tuple[StepCount, ...]): Committed step kinds, sorted by kind.
        stored_runs (int): Runs the project stored (replayed and equal).
        refused_runs (int): Runs the project refused to store.
        constants (tuple[MethodConstant, ...]): The conversion constants of the methods, to be
            stated next to every value that rests on them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    spectrafit_version: str
    core_version: str
    method_ids: tuple[str, ...]
    committed_steps: tuple[StepCount, ...]
    stored_runs: int
    refused_runs: int
    constants: tuple[MethodConstant, ...] = ()


def methods_facts(project: ProjectSession) -> MethodsFacts:
    """Collect the methods facts of a bound project; reads only.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        MethodsFacts: The facts.
    """
    kinds = Counter(
        e.kind
        for e in project.operations.entries()
        if own_kind(e.kind) and e.kind not in RECORD_KINDS
    )
    runs = project.runs.entries()
    stored = sum(1 for entry in runs if entry.stored)
    return MethodsFacts(
        spectrafit_version=version("SpectraFit"),
        core_version=version("spectrafit-core"),
        method_ids=tuple(entry.method_id for entry in method_ids()),
        committed_steps=tuple(StepCount(kind=k, commits=n) for k, n in sorted(kinds.items())),
        stored_runs=stored,
        refused_runs=len(runs) - stored,
        constants=(
            MethodConstant(
                name="hyperfine field per distance of the outer sextet lines",
                value=FIELD_CONVERSION.tesla_per_mm_s,
                unit="T/(mm/s)",
                method_id=SITE_LINES,
                source=FIELD_CONVERSION.source,
            ),
        ),
    )
