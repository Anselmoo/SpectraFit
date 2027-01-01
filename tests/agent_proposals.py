"""File the proposal an agent's commit needs, for tests about something else.

The record goes straight into the operation log as origin ``human``, also for a planted step
that no registry holds, so `propose_action` could not name it.
"""

import json

from spectrafit.project.agent_actions import (
    RECORD_KINDS,
    Proposal,
    proposal_of,
    resolve_action,
)
from spectrafit.project.hashing import plan_hash
from spectrafit.project.operation_log import Operation
from spectrafit.project.session import ProjectSession
from spectrafit.schema import canonical_json
from spectrafit.steps import Step, registered_steps


def file_proposal(project: ProjectSession, step: Step) -> int:
    """Store an open proposal of a step, or give the one that is open already.

    Args:
        project (ProjectSession): The bound project.
        step (Step): The step an agent will commit.

    Returns:
        int: The proposal's id: the position of its line in the operation log.
    """
    stored = resolve_action(step, project).stored_form()
    found = proposal_of(project.operations.entries(), plan_hash(stored))
    if found is not None and found.state == "open":
        return found.proposal_id
    record = Proposal(
        action=stored.kind,
        parameters_json=canonical_json(stored.model_dump(mode="json")).decode(),
        input_digest=plan_hash(stored),
        rationale="the test commits this step",
        predicted_outcome="the commit is accepted",
    )
    return project.operations.append(origin="human", step=record).operation_id


def file_tool_proposal(project: ProjectSession, tool: str, step: object) -> int:
    """Store an open proposal of the step a commit tool gets.

    Args:
        project (ProjectSession): The bound project.
        tool (str): The tool name, ``<prefix>_<kind>`` with or without ``_commit``.
        step (object): The tool's ``step`` argument.

    Returns:
        int: The proposal's id.
    """
    kind = tool.partition("_")[2].removesuffix("_commit")
    step_cls = next(cls for cls in registered_steps() if cls.kind == kind)
    return file_proposal(project, step_cls.model_validate_json(json.dumps(step)))


def committed(project: ProjectSession) -> tuple[Operation, ...]:
    """List the operations that are no record of a proposal or a rejection.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        tuple[Operation, ...]: The committed steps, in log order.
    """
    return tuple(line for line in project.operations.entries() if line.kind not in RECORD_KINDS)
